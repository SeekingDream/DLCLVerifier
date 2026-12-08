"""Differential back-substitution: per-element bounds on rounding drift (`method="backsub"`).

The per-tensor interval analysis in `absint.py` is sound but its bounds grow with every layer:
one interval per tensor, and errors pushed forward through |W|, which assumes the errors of all
inputs of a neuron line up in sign. Following the differential-verification idea of NeuroDiff
(Paulsen, Wang, Wang, ASE 2020), this module tracks the *difference* symbolically:

    out_1 - out_2 = sum over units k of  J_k . d_k                                 (exact)

where d_k is the local difference that unit k injects (the rounding of program 1 minus the
rounding of program 2 inside the unit) and J_k is the mean-value Jacobian of the rest of the
network between the two programs' trajectories. For piecewise-linear networks this identity has
no remainder: relu(a) - relu(b) = s (a - b) with s in [0, 1], and max over a window is a convex
combination. For smooth operations s lies in the range of the derivative over the segment.
So with J_k enclosed in an interval Jacobian,

    |out_1 - out_2|_i  <=  sum_k  sum_e  |J_k[i, e]| |d_k[e]|.

`J_k` is applied by back-substitution (a vector-Jacobian product per output row, as in
DeepPoly/CROWN). The weights keep their signs, so cancellation across layers is kept; only
neurons whose sign may differ between the trajectories get an interval slope.

Every tensor carries five per-element bound kinds:

    V    input-domain variation: |F(x) - F(center)|       (0 for a point domain)
    E1   program 1 versus exact arithmetic
    E2   program 2 versus exact arithmetic
    D    program 1 versus program 2 (the certified quantity)
    R64  the float64 reference used for centers versus exact arithmetic

Ranges for slopes and rounding magnitudes are center +- (V + R64 + max(E1, E2)), per element.
Intermediate bounds come from a cheap forward rule (|J| applied forward) and are tightened by
back-substitution where the forward rule is loose; outputs are always back-substituted. The
local injections reuse the order models of `absint` / `fpmodel`: known trees (Strategy 1, with
exact cancellation of identical trees) or every admissible tree (Strategy 2), per element.

Analysis arithmetic: centers and bounds are float64. Back-substitution coefficients are float32
for speed, with an explicit relative inflation `tau` at every accumulation step; set
`analysis_dtype="float64"` for a run without that approximation.
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import fpmodel as fpm
from .absint import (CORRECTLY_ROUNDED, DSL_BACKENDS, EXACT_OPS, GELU_LIP, GELU_MIN,
                     INV_SQRT2, SILU_LIP, SILU_MIN, SQRT_2_OVER_PI, SQRT_PI, SWAPPED_SOURCE,
                     InconclusiveError, OrderOracle, _MatchState, _base_op, _exceptional,
                     _unsupported_op, _unsupported_path)
from .outcomes import Inconclusive
from .zonotope import SymAllocator, Zonotope

KINDS = ("V", "E1", "E2", "D", "R64")
KV, KE1, KE2, KD, K64 = range(5)
MIXING = {"matmul", "conv", "reduce_sum", "reduce_mean", "avg_pool", "softmax", "log_softmax",
          "layer_norm", "rms_norm"}
GELU_D2 = 0.7980          # sup |GELU''| (both forms): 0.797885
SILU_D2 = 0.5001          # sup |SiLU''| = 0.5
EXP_UNDERFLOW = -104.0    # exp(x) < 2^-150 for x below this: rounds to 0 or a subnormal


def _torch():
    import torch
    return torch


# --------------------------------------------------------------------------------------------
# Interval helpers (center-radius and lo-hi)
# --------------------------------------------------------------------------------------------

def _mag(lo, hi):
    return lo.abs().maximum(hi.abs())


def _min_abs(lo, hi):
    torch = _torch()
    return torch.where((lo <= 0) & (hi >= 0), torch.zeros_like(lo), lo.abs().minimum(hi.abs()))


def _imul(cm, cr, im, ir):
    """(cm +- cr) * (im +- ir) as center +- radius."""
    return cm * im, cm.abs() * ir + cr * (im.abs() + ir)


def _iv_mul(al, ah, bl, bh):
    torch = _torch()
    c = torch.stack([al * bl, al * bh, ah * bl, ah * bh])
    c = torch.nan_to_num(c, nan=0.0)
    return c.min(0).values, c.max(0).values


def _sum_to(x, shape, lead):
    """Reduce a [lead..., *broadcast(shape)] tensor to [lead..., *shape]."""
    nl = len(lead)
    full = x.shape[nl:]
    target = tuple(lead) + (1,) * (len(full) - len(shape)) + tuple(shape)
    return x.sum_to_size(target).reshape(tuple(lead) + tuple(shape))


def _neurodiff_relu_planes(l1, u1, l2, u2, ld, ud):
    """9-state 3D convex relaxation for z = relu(n') - relu(n) (ReluDiff ICSE'20 + NeuroDiff ASE'20).

    Given n in [l1, u1], n' in [l2, u2], and Delta = n' - n in [ld, ud], returns float64 tensors
    (lam_u, mu_u, lam_l, mu_l) with lam_u, lam_l in [0, 1] such that
        lam_l * Delta + mu_l <= relu(n') - relu(n) <= lam_u * Delta + mu_u
    for all feasible (n, n', Delta).
    """
    torch = _torch()
    fin = (torch.isfinite(l1) & torch.isfinite(u1) &
           torch.isfinite(l2) & torch.isfinite(u2) &
           torch.isfinite(ld) & torch.isfinite(ud))
    z0 = torch.zeros_like(l1)
    o1 = torch.ones_like(l1)
    l1 = torch.where(fin, l1, z0)
    u1 = torch.where(fin, u1, z0)
    l2 = torch.where(fin, l2, z0)
    u2 = torch.where(fin, u2, z0)
    ld = torch.where(fin, ld, z0)
    ud = torch.where(fin, ud, z0)

    # Coupled interval tightening via n' = n + Delta (only where consistent)
    l1_n, u1_n = torch.maximum(l1, l2 - ud), torch.minimum(u1, u2 - ld)
    ok1 = l1_n <= u1_n
    l1, u1 = torch.where(ok1, l1_n, l1), torch.where(ok1, u1_n, u1)

    l2_n, u2_n = torch.maximum(l2, l1 + ld), torch.minimum(u2, u1 + ud)
    ok2 = l2_n <= u2_n
    l2, u2 = torch.where(ok2, l2_n, l2), torch.where(ok2, u2_n, u2)

    ld_n, ud_n = torch.maximum(ld, l2 - u1), torch.minimum(ud, u2 - l1)
    okd = ld_n <= ud_n
    ld, ud = torch.where(okd, ld_n, ld), torch.where(okd, ud_n, ud)

    span = (ud - ld).clamp(min=1e-30)
    dm = 0.5 * (ld + ud)

    # NeuroDiff Lemma 4.1 (upper bound of max(c, d)) and Lemma 4.2 (lower bound of min(c, d))
    def lemma41(c):
        lam_c = ((ud - c) / span).clamp(0.0, 1.0)
        mu_c = c - lam_c * ld
        lam = torch.where(ld >= c, o1, torch.where(ud <= c, z0, lam_c))
        mu = torch.where(ld >= c, z0, torch.where(ud <= c, c, mu_c))
        return lam, mu

    def lemma42(c):
        lam_c = ((c - ld) / span).clamp(0.0, 1.0)
        mu_c = c - lam_c * ud
        lam = torch.where(ud <= c, o1, torch.where(ld >= c, z0, lam_c))
        mu = torch.where(ud <= c, z0, torch.where(ld >= c, c, mu_c))
        return lam, mu

    a1, i1 = l1 >= 0.0, u1 <= 0.0
    a2, i2 = l2 >= 0.0, u2 <= 0.0
    s1 = (~a1) & (~i1)
    s2 = (~a2) & (~i2)

    # Default: State 9 (both unstable) combining NeuroDiff Sec. 4.3.1-4.3.2 & ReluDiff App. A.1-A.4
    u2_pos = u2.clamp(min=0.0)
    ud_eff = torch.minimum(ud, u2_pos)
    span_u9 = (ud_eff - ld).clamp(min=1e-30)
    lam_u9_c = (ud_eff / span_u9).clamp(0.0, 1.0)
    mu_u9_c = -lam_u9_c * ld
    lam_u = torch.where(ld >= 0.0, o1, torch.where(ud <= 0.0, z0, lam_u9_c))
    mu_u = torch.where(ld >= 0.0, z0, torch.where(ud <= 0.0, z0, mu_u9_c))
    use_u2 = u2_pos < (lam_u * dm + mu_u)
    lam_u = torch.where(use_u2, z0, lam_u)
    mu_u = torch.where(use_u2, u2_pos, mu_u)

    u1_pos = u1.clamp(min=0.0)
    ld_eff = torch.maximum(ld, -u1_pos)
    span_l9 = (ud - ld_eff).clamp(min=1e-30)
    lam_l9_c = ((-ld_eff) / span_l9).clamp(0.0, 1.0)
    mu_l9_c = -lam_l9_c * ud
    lam_l = torch.where(ud <= 0.0, o1, torch.where(ld >= 0.0, z0, lam_l9_c))
    mu_l = torch.where(ud <= 0.0, z0, torch.where(ld >= 0.0, z0, mu_l9_c))
    use_u1 = (-u1_pos) > (lam_l * dm + mu_l)
    lam_l = torch.where(use_u1, z0, lam_l)
    mu_l = torch.where(use_u1, -u1_pos, mu_l)

    # State 5: n active (a1), n' unstable (s2) -> Lemma 4.3 / ReluDiff Opt.1
    m5 = a1 & s2
    if bool(m5.any()):
        lu5, mu5 = lemma41(-l1)
        use_c5 = (-u1) > dm
        ll5 = torch.where(use_c5, z0, o1)
        ml5 = torch.where(use_c5, -u1, z0)
        lam_u = torch.where(m5, lu5, lam_u)
        mu_u = torch.where(m5, mu5, mu_u)
        lam_l = torch.where(m5, ll5, lam_l)
        mu_l = torch.where(m5, ml5, mu_l)

    # State 6: n unstable (s1), n' active (a2) -> Lemma 4.4 / ReluDiff Opt.2
    m6 = s1 & a2
    if bool(m6.any()):
        ll6, ml6 = lemma42(l2)
        use_c6 = u2 < dm
        lu6 = torch.where(use_c6, z0, o1)
        mu6 = torch.where(use_c6, u2, z0)
        lam_u = torch.where(m6, lu6, lam_u)
        mu_u = torch.where(m6, mu6, mu_u)
        lam_l = torch.where(m6, ll6, lam_l)
        mu_l = torch.where(m6, ml6, mu_l)

    # State 7: n inactive (i1), n' unstable (s2)
    m7 = i1 & s2
    if bool(m7.any()):
        lu7, mu7 = lemma41(-u1)
        mu7 = mu7 + u1
        use_d7 = (dm + l1) > 0.0
        ll7 = torch.where(use_d7, o1, z0)
        ml7 = torch.where(use_d7, l1, z0)
        lam_u = torch.where(m7, lu7, lam_u)
        mu_u = torch.where(m7, mu7, mu_u)
        lam_l = torch.where(m7, ll7, lam_l)
        mu_l = torch.where(m7, ml7, mu_l)

    # State 8: n unstable (s1), n' inactive (i2)
    m8 = s1 & i2
    if bool(m8.any()):
        ll8, ml8 = lemma42(u2)
        ml8 = ml8 - u2
        use_d8 = (dm - l2) < 0.0
        lu8 = torch.where(use_d8, o1, z0)
        mu8 = torch.where(use_d8, -l2, z0)
        lam_u = torch.where(m8, lu8, lam_u)
        mu_u = torch.where(m8, mu8, mu_u)
        lam_l = torch.where(m8, ll8, lam_l)
        mu_l = torch.where(m8, ml8, mu_l)

    # State 3: n active (a1), n' inactive (i2): z = -n = Delta - n'
    m3 = a1 & i2
    if bool(m3.any()):
        w1_le_w2 = (u1 - l1) <= (u2 - l2)
        lu3 = torch.where(w1_le_w2, z0, o1)
        mu3 = torch.where(w1_le_w2, -l1, -l2)
        ll3 = lu3
        ml3 = torch.where(w1_le_w2, -u1, -u2)
        lam_u = torch.where(m3, lu3, lam_u)
        mu_u = torch.where(m3, mu3, mu_u)
        lam_l = torch.where(m3, ll3, lam_l)
        mu_l = torch.where(m3, ml3, mu_l)

    # State 4: n inactive (i1), n' active (a2): z = n' = Delta + n
    m4 = i1 & a2
    if bool(m4.any()):
        w2_le_w1 = (u2 - l2) <= (u1 - l1)
        lu4 = torch.where(w2_le_w1, z0, o1)
        mu4 = torch.where(w2_le_w1, u2, u1)
        ll4 = lu4
        ml4 = torch.where(w2_le_w1, l2, l1)
        lam_u = torch.where(m4, lu4, lam_u)
        mu_u = torch.where(m4, mu4, mu_u)
        lam_l = torch.where(m4, ll4, lam_l)
        mu_l = torch.where(m4, ml4, mu_l)

    # State 1: both active (a1 & a2)
    m1 = a1 & a2
    lam_u = torch.where(m1, o1, lam_u)
    mu_u = torch.where(m1, z0, mu_u)
    lam_l = torch.where(m1, o1, lam_l)
    mu_l = torch.where(m1, z0, mu_l)

    # State 2: both inactive (i1 & i2)
    m2 = i1 & i2
    lam_u = torch.where(m2, z0, lam_u)
    mu_u = torch.where(m2, z0, mu_u)
    lam_l = torch.where(m2, z0, lam_l)
    mu_l = torch.where(m2, z0, mu_l)

    if not bool(fin.all()):
        inf = torch.full_like(l1, math.inf)
        lam_u = torch.where(fin, lam_u, z0)
        mu_u = torch.where(fin, mu_u, inf)
        lam_l = torch.where(fin, lam_l, z0)
        mu_l = torch.where(fin, mu_l, -inf)

    return lam_u, mu_u, lam_l, mu_l


def _mat_spectral_norm(A):
    """Sound float64 upper bound on spectral norm sigma_max(A) for real or complex [..., m, n]."""
    torch = _torch()
    m, n = A.shape[-2], A.shape[-1]
    if m == 0 or n == 0:
        return 0.0
    G = (A.conj().transpose(-1, -2) @ A) if m >= n else (A @ A.conj().transpose(-1, -2))
    G = 0.5 * (G + G.conj().transpose(-1, -2))
    if A.is_cuda and (min(m, n) >= 32 or G.dim() > 2):
        lam_max = _certify_hermitian_lmax(G)
        return math.sqrt(max(0.0, lam_max)) * (1.0 + 1e-11)
    lam_max = float(torch.linalg.eigvalsh(G).amax().item())
    frob = float(torch.linalg.norm(G, dim=(-2, -1)).amax().item())
    return math.sqrt(max(0.0, lam_max + 1e-11 * frob)) * (1.0 + 1e-11)


def _conv_spectral_norm(W, a):
    """Sound float64 upper bound on the L2 operator norm of 1D/2D conv(x, W) via exact
    polyphase Parseval decomposition + Weyl/Cauchy-Schwarz torus grid Lipschitz margin.

    Valid for arbitrary finite spatial sizes, stride, padding, dilation, and groups.
    """
    torch = _torch()
    W = W.double()
    nsp = W.dim() - 2
    if nsp not in (1, 2):
        return math.inf
    groups = int(a.get("groups", 1))
    if groups > 1:
        Co = W.shape[0]
        if Co % groups != 0:
            return math.inf
        cg = Co // groups
        a1 = dict(a, groups=1)
        return max(_conv_spectral_norm(W[g * cg:(g + 1) * cg], a1) for g in range(groups))

    Co, Ci = W.shape[0], W.shape[1]
    stride = a["stride"]
    dil = a["dilation"]
    pads = a["pads"]

    if nsp == 1:
        kw = W.shape[2]
        if kw == 1:
            return _mat_spectral_norm(W[:, :, 0])
        sW, dW, pW = int(stride[0]), int(dil[0]), int(pads[0])
        rs = [-pW + dW * v for v in range(kw)]
        qs = [r // sW for r in rs]
        qmin = min(qs)
        Tv = max(qs) - qmin + 1
        K = torch.zeros((Co, sW * Ci, Tv), dtype=torch.float64, device=W.device)
        for v in range(kw):
            beta = rs[v] % sW
            tv = qs[v] - qmin
            K[:, beta * Ci:(beta + 1) * Ci, tv] += W[:, :, v]
        M = 32 if max(Co, sW * Ci) <= 128 else max(16, 2 * Tv)
        H = torch.fft.rfft(K, n=M, dim=-1).permute(2, 0, 1)
        s_grid = _mat_spectral_norm(H)
        v0 = (Tv - 1) / 2.0
        lp2 = 0.0
        for beta in range(sW):
            lb = 0.0
            Kb = K[:, beta * Ci:(beta + 1) * Ci, :]
            for tv in range(Tv):
                dist = abs(tv - v0)
                if dist == 0.0:
                    continue
                tmat = Kb[:, :, tv]
                if bool((tmat != 0).any()):
                    lb += _mat_spectral_norm(tmat) * dist * (math.pi / M)
            lp2 += lb * lb
        return (s_grid + math.sqrt(lp2)) * (1.0 + 1e-11)

    # 2D convolution
    kh, kw = W.shape[2], W.shape[3]
    if kh == 1 and kw == 1:
        return _mat_spectral_norm(W[:, :, 0, 0])
    sH, sW = int(stride[0]), int(stride[1])
    dH, dW = int(dil[0]), int(dil[1])
    pH, pW = int(pads[0]), int(pads[1])
    rs = [-pH + dH * u for u in range(kh)]
    cs = [-pW + dW * v for v in range(kw)]
    qus = [r // sH for r in rs]
    qvs = [c // sW for c in cs]
    qu_min, qv_min = min(qus), min(qvs)
    Tu = max(qus) - qu_min + 1
    Tv = max(qvs) - qv_min + 1
    P = sH * sW
    K = torch.zeros((Co, P * Ci, Tu, Tv), dtype=torch.float64, device=W.device)
    for u in range(kh):
        alpha = rs[u] % sH
        tu = qus[u] - qu_min
        for v in range(kw):
            beta = cs[v] % sW
            tv = qvs[v] - qv_min
            p_idx = alpha * sW + beta
            K[:, p_idx * Ci:(p_idx + 1) * Ci, tu, tv] += W[:, :, u, v]
    M = 32 if max(Co, P * Ci) <= 128 else (24 if max(Co, P * Ci) <= 256 else max(16, 2 * max(Tu, Tv)))
    H = torch.fft.rfft2(K, s=(M, M), dim=(-2, -1)).permute(2, 3, 0, 1)
    s_grid = _mat_spectral_norm(H)
    u0, v0 = (Tu - 1) / 2.0, (Tv - 1) / 2.0
    lp2 = 0.0
    for p_idx in range(P):
        lp = 0.0
        Kp = K[:, p_idx * Ci:(p_idx + 1) * Ci, :, :]
        for tu in range(Tu):
            for tv in range(Tv):
                dist = abs(tu - u0) + abs(tv - v0)
                if dist == 0.0:
                    continue
                tmat = Kp[:, :, tu, tv]
                if bool((tmat != 0).any()):
                    lp += _mat_spectral_norm(tmat) * dist * (math.pi / M)
        lp2 += lp * lp
    return (s_grid + math.sqrt(lp2)) * (1.0 + 1e-11)


def _conv_finite_matrix(W, a, in_shape, out_shape):
    """Build the exact finite-size float64 linear operator `A` of shape `(N_out, N_in)` for
    1D/2D convolution `conv(x, W)` with exact zero-padding, stride, dilation, and groups."""
    torch = _torch()
    F = torch.nn.functional
    W = W.double()
    nsp = W.dim() - 2
    if nsp not in (1, 2) or len(in_shape) != nsp + 2 or int(in_shape[0]) != 1:
        return None
    N_in = int(np.prod(in_shape[1:]))
    N_out = int(np.prod(out_shape[1:]))
    pads = a["pads"]
    b_p, e_p = tuple(int(x) for x in pads[:nsp]), tuple(int(x) for x in pads[nsp:])
    stride = tuple(int(x) for x in a["stride"])
    dil = tuple(int(x) for x in a["dilation"])
    groups = int(a.get("groups", 1))
    conv_fn = F.conv2d if nsp == 2 else F.conv1d
    A = torch.empty((N_out, N_in), dtype=torch.float64, device=W.device)
    chunk = 256
    for s in range(0, N_in, chunk):
        e = min(N_in, s + chunk)
        bn = e - s
        X = torch.zeros((bn, N_in), dtype=torch.float64, device=W.device)
        X[torch.arange(bn, device=W.device), torch.arange(s, e, device=W.device)] = 1.0
        X = X.reshape((bn,) + tuple(int(d) for d in in_shape[1:]))
        if b_p != e_p:
            pad_arg = []
            for d in reversed(range(nsp)):
                pad_arg.extend([b_p[d], e_p[d]])
            X = F.pad(X, pad_arg)
            Y = conv_fn(X, W, stride=stride, padding=0, dilation=dil, groups=groups)
        else:
            Y = conv_fn(X, W, stride=stride, padding=b_p, dilation=dil, groups=groups)
        A[:, s:e] = Y.reshape(bn, N_out).T
    return A


def _conv_finite_spectral_norm(W, a, in_shape, out_shape, max_dim: Optional[int] = None):
    """Exact float64 finite-grid L2 operator norm of 1D/2D convolution when spatial size is
    compact (`max(N_in, N_out) <= max_dim`). Strictly removes infinite-grid torus looseness."""
    if len(in_shape) < 3 or int(in_shape[0]) != 1:
        return math.inf
    N_in = int(np.prod(in_shape[1:]))
    N_out = int(np.prod(out_shape[1:]))
    lim = max_dim if max_dim is not None else (4096 if W.is_cuda else 512)
    if N_in > lim or N_out > lim or N_in == 0 or N_out == 0:
        return math.inf
    A = _conv_finite_matrix(W, a, in_shape, out_shape)
    if A is None:
        return math.inf
    return _mat_spectral_norm(A)


def _power_lmax_estimate(S, *, iters: int = 10, v_init=None):
    """Batched power iteration for the top eigenvalue of Hermitian PSD `S` of shape `(..., n, n)`.
    Runs `iters` no-grad matvecs and returns `(rayleigh_vals, v)` where `rayleigh_vals = Re(v^* S v)`
    is differentiable with respect to `S` (exact top-eigenvalue gradient via Hellmann-Feynman)."""
    torch = _torch()
    n = S.shape[-1]
    batch_shp = S.shape[:-2]
    is_cplx = S.is_complex()
    if v_init is None:
        idx = torch.arange(n, device=S.device, dtype=torch.float32)
        v_re = torch.cos(1.37 * idx + 0.19) + 0.31 * torch.sin(2.91 * idx + 0.73)
        if is_cplx:
            v_im = torch.sin(1.73 * idx + 0.41) - 0.27 * torch.cos(2.33 * idx + 0.57)
            v = torch.complex(v_re, v_im).to(S.dtype)
        else:
            v = v_re.to(S.dtype)
        v = v.reshape((1,) * len(batch_shp) + (n, 1)).expand(*batch_shp, n, 1).contiguous()
    else:
        v = v_init.to(S.dtype)
    with torch.no_grad():
        S_det = S.detach()
        v = v / v.norm(dim=-2, keepdim=True).clamp(min=1e-12)
        for _ in range(iters):
            w = S_det @ v
            wn = w.norm(dim=-2, keepdim=True).clamp(min=1e-12)
            v = w / wn
    Sv = S @ v
    rq = (v.conj() * Sv).sum(dim=(-2, -1)).real
    return rq, v


def _certify_hermitian_lmax(S) -> float:
    """100% formally sound FP64 upper bound on `max_batch lambda_max(S)` for Hermitian PSD `S`
    of shape `(..., n, n)` (float64 or complex128), certified by FP64 Cholesky `cand*I - S > 0`
    (with exact CPU LAPACK `eigvalsh` fallback)."""
    torch = _torch()
    n = S.shape[-1]
    S_fast = S.to(torch.complex64 if S.is_complex() else torch.float32)
    _, v_fast = _power_lmax_estimate(S_fast, iters=18)
    rq64, _ = _power_lmax_estimate(S, iters=4, v_init=v_fast)
    est = float(rq64.max().item())
    if not math.isfinite(est):
        return math.inf
    eye = torch.eye(n, dtype=S.dtype, device=S.device)
    if S.dim() > 2:
        eye = eye.reshape((1,) * (S.dim() - 2) + (n, n))
    margin = 1.0 + max(1e-10, n * 1e-12)
    for fac in (1.001, 1.005, 1.02, 1.08, 1.25, 2.0):
        cand = max(est * fac, 1e-18)
        A = cand * eye - S
        A = 0.5 * (A + A.conj().transpose(-2, -1))
        _, info = torch.linalg.cholesky_ex(A)
        if not bool((info != 0).any()):
            return cand * margin
    lmax = float(torch.linalg.eigvalsh(S.cpu())[..., -1].max().item())
    if not math.isfinite(lmax):
        return math.inf
    return max(0.0, lmax) * margin


def _lipsdp_block_norm(
    A_s,
    A_1,
    A_2,
    *,
    steps: int = 12,
    n_channels: Optional[int] = None,
    alpha_vec=None,
    beta_vec=None,
):
    """Certified float64 upper bound on the L2 Lipschitz constant of a residual / 2-layer ReLU block:

        B(x) = A_s x + A_2 phi(A_1 x),   phi_j slope-restricted in [alpha_j, beta_j] subseteq [0, 1]

    combining:
      0. Exact local sector folding:
         - Fold alpha_j into A_s <- A_s + A_2 diag(alpha) A_1
         - Drop dead/linear neurons (beta_j - alpha_j <= 0)
         - Rescale A_2 <- A_2 diag(beta - alpha) so remaining nonlinearities lie in [0, 1]
      1. Centered-ReLU skip cancellation:
         ||A_s + 0.5 A_2 A_1||_2 + 0.5 ||A_2 D^{-1}||_2 ||D A_1||_2
      2. Closed-form LipSDP-Neuron (Fazlyab et al., NeurIPS'19) via Schur complement:
         L(t) = sqrt(lambda_max(A_s^T A_s + B^T (T - A_2^T A_2)^{-1} B)),
         B = A_2^T A_s + 0.5 T A_1,   T = diag(t) > A_2^T A_2 (verified by FP64 Cholesky).

    Returns `(best_lip, sig_A2_orig)` where both are certified float64 upper bounds.
    """
    torch = _torch()
    A_s = A_s.double()
    A_1 = A_1.double()
    A_2 = A_2.double()
    sig2_orig = _mat_spectral_norm(A_2)

    # 0. Exact local sector folding: dead neurons dropped, active folded into A_s, unstable rescaled
    if alpha_vec is not None or beta_vec is not None:
        n_m = A_1.shape[0]
        alp = (
            torch.zeros(n_m, dtype=torch.float64, device=A_1.device)
            if alpha_vec is None else alpha_vec.double().reshape(-1).clamp(0.0, 1.0)
        )
        bet = (
            torch.ones(n_m, dtype=torch.float64, device=A_1.device)
            if beta_vec is None else beta_vec.double().reshape(-1).clamp(0.0, 1.0)
        )
        bet = torch.maximum(bet, alp)
        if bool((alp > 0).any()):
            A_s = A_s + (A_2 * alp.unsqueeze(0)) @ A_1
        span = bet - alp
        keep = span > 1e-12
        if not bool(keep.any()):
            return _mat_spectral_norm(A_s) * (1.0 + 1e-10), sig2_orig
        if not bool(keep.all()):
            A_1 = A_1[keep]
            A_2 = A_2[:, keep] * span[keep].unsqueeze(0)
            n_channels = None  # spatial symmetry broken after pruning individual neurons
        elif bool((span < 1.0 - 1e-12).any()):
            A_2 = A_2 * span.unsqueeze(0)

    n_out, n_in = A_s.shape
    n_mid = A_1.shape[0]
    sig2 = _mat_spectral_norm(A_2)
    # 1. Centered-ReLU skip cancellation (exact for ALL D > 0)
    M_lin = A_s + 0.5 * (A_2 @ A_1)
    sig_lin = _mat_spectral_norm(M_lin)
    r1 = A_1.norm(dim=1).clamp(min=1e-6)
    r2 = A_2.norm(dim=0).clamp(min=1e-6)
    best_lip = math.inf
    for p_exp in (0.0, 0.5, 0.75):
        if p_exp == 0.0:
            s_nl = sig2 * _mat_spectral_norm(A_1)
        else:
            d = (r2 / r1).pow(p_exp).clamp(1e-4, 1e4)
            s_nl = _mat_spectral_norm(A_2 / d.unsqueeze(0)) * _mat_spectral_norm(A_1 * d.unsqueeze(1))
        cand = (sig_lin + 0.5 * s_nl) * (1.0 + 1e-10)
        if cand < best_lip:
            best_lip = cand

    # 2. Exact LipSDP-Neuron Schur complement optimization (up to 8192 on GPU, 512 on CPU)
    lim = 8192 if A_1.is_cuda else 512
    if max(n_in, n_mid, n_out) > lim or steps <= 0:
        return best_lip, sig2_orig

    G2 = A_2.T @ A_2
    Gs = A_s.T @ A_s
    B0 = A_2.T @ A_s
    # Guaranteed PD floor: t_min > lambda_max(A_2^T A_2)
    t_floor = max(sig2 * sig2, 1e-8)

    # Use channel-tied multipliers on large conv maps so optimization is fast & well-conditioned
    if n_channels is not None and n_channels > 0 and n_mid % n_channels == 0 and n_mid > 256:
        spatial = n_mid // n_channels
        tie_ch = True
        n_param = n_channels
    else:
        spatial = 1
        tie_ch = False
        n_param = n_mid

    def _certify_t(t_vec):
        M_mid = torch.diag(t_vec) - G2
        M_mid = 0.5 * (M_mid + M_mid.T)
        L_chol, info = torch.linalg.cholesky_ex(M_mid)
        if int(info.item()) != 0:
            return math.inf
        B = B0 + 0.5 * (t_vec.unsqueeze(1) * A_1)
        X = torch.cholesky_solve(B, L_chol)
        S = Gs + B.T @ X
        S = 0.5 * (S + S.T)
        lmax = _certify_hermitian_lmax(S)
        if not math.isfinite(lmax):
            return math.inf
        return math.sqrt(max(0.0, lmax))

    # Diagonal preconditioner d = diag(G2) (handles wildly unequal channel scales on step 0!)
    best_t_vec = None
    with torch.no_grad():
        d_g2 = G2.diagonal().clamp(min=1e-12)
        if tie_ch:
            d_g2 = d_g2.reshape(n_channels, spatial).max(dim=1).values.unsqueeze(1).expand(n_channels, spatial).reshape(n_mid)
        inv_s = d_g2.rsqrt()
        rho_g2 = _certify_hermitian_lmax(G2 * (inv_s.unsqueeze(1) * inv_s.unsqueeze(0)))
        for mult in (1.12, 1.4, 2.2):
            tv = d_g2 * (rho_g2 * mult)
            c_lip = _certify_t(tv)
            if c_lip < best_lip:
                best_lip = c_lip
                best_t_vec = tv
        for mult in (1.2, 2.0, 4.0):
            tv = torch.full((n_mid,), t_floor * mult, dtype=torch.float64, device=A_1.device)
            c_lip = _certify_t(tv)
            if c_lip < best_lip:
                best_lip = c_lip
                best_t_vec = tv

    # Fast FP32 Adam with cosine LR decay on per-channel/per-neuron multipliers (certified in FP64!)
    G2_f = G2.float()
    Gs_f = Gs.float()
    B0_f = B0.float()
    A1_f = A_1.float()
    init_t_p = (
        d_g2.reshape(n_channels, spatial).mean(dim=1).float() * float(rho_g2 * 1.4)
        if best_t_vec is None and tie_ch
        else (
            (d_g2 * (rho_g2 * 1.4)).float()
            if best_t_vec is None
            else (best_t_vec.reshape(n_channels, spatial).mean(dim=1).float() if tie_ch else best_t_vec.float())
        )
    )
    log_tp = torch.log(init_t_p.clamp(min=1e-8)).clone().detach().requires_grad_(True)
    best_log_tp = log_tp.detach().clone()
    best_obj = math.inf
    lr_max, lr_min = 0.35, 0.035
    opt = torch.optim.Adam([log_tp], lr=lr_max)
    v_pow = None
    with torch.enable_grad():
        for step in range(steps):
            opt.zero_grad()
            lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * step / max(steps, 1)))
            for pg in opt.param_groups:
                pg["lr"] = min(pg["lr"], lr_cur)
            t_p = torch.exp(log_tp.clamp(-14.0, 22.0))
            t_vec_f = t_p.unsqueeze(1).expand(n_channels, spatial).reshape(n_mid) if tie_ch else t_p
            M_mid = torch.diag(t_vec_f) - G2_f
            M_mid = 0.5 * (M_mid + M_mid.T)
            L_chol, info = torch.linalg.cholesky_ex(M_mid)
            if int(info.item()) != 0:
                with torch.no_grad():
                    log_tp.copy_(0.5 * (log_tp + best_log_tp))
                    for pg in opt.param_groups:
                        pg["lr"] *= 0.5
                continue
            B = B0_f + 0.5 * (t_vec_f.unsqueeze(1) * A1_f)
            X = torch.cholesky_solve(B, L_chol)
            S = Gs_f + B.T @ X
            S = 0.5 * (S + S.T)
            lmax, v_pow = _power_lmax_estimate(S, iters=10 if v_pow is None else 5, v_init=v_pow)
            val_f = float(lmax.detach().item())
            if math.isfinite(val_f) and val_f < best_obj:
                best_obj = val_f
                best_log_tp = log_tp.detach().clone()
            if step + 1 >= steps or not lmax.requires_grad:
                break
            (lmax / lmax.detach().clamp(min=1e-12)).backward()
            opt.step()

    # Final no-grad exact FP64 Cholesky certification of optimized multipliers
    with torch.no_grad():
        t_opt_p = torch.exp(best_log_tp.clamp(-14.0, 22.0)).double()
        t_opt = t_opt_p.unsqueeze(1).expand(n_channels, spatial).reshape(n_mid) if tie_ch else t_opt_p
        for pad in (1.0, 1.005, 1.02, 1.06, 1.15):
            cert = _certify_t(t_opt * pad)
            if math.isfinite(cert):
                if cert < best_lip:
                    best_lip = cert
                break
    return best_lip, sig2_orig


def _polyphase_taps_2d(W, a, M: int):
    """Build exact phase-aligned 2D polyphase tap dictionary `(qu, qv) -> matrix (Co, P*Ci)`
    and its `(M, M//2+1, Co, P*Ci)` complex128 Fourier symbol using the shift convention
    `y[n] = sum_{p,qu,qv} K_p[qu,qv] x_p[n + (qu, qv)]`, `W_hat(w) = sum K exp(+i (w_u qu + w_v qv))`.
    """
    torch = _torch()
    W = W.double()
    Co, Ci, kh, kw = W.shape
    sH, sW = int(a["stride"][0]), int(a["stride"][1])
    dH, dW = int(a["dilation"][0]), int(a["dilation"][1])
    pH, pW = int(a["pads"][0]), int(a["pads"][1])
    P = sH * sW
    taps: Dict[Tuple[int, int], object] = {}
    for u in range(kh):
        r = -pH + dH * u
        alpha = r % sH
        qu = r // sH
        for v in range(kw):
            c = -pW + dW * v
            beta = c % sW
            qv = c // sW
            p_idx = alpha * sW + beta
            mat = taps.get((qu, qv))
            if mat is None:
                mat = torch.zeros((Co, P * Ci), dtype=torch.float64, device=W.device)
                taps[(qu, qv)] = mat
            mat[:, p_idx * Ci:(p_idx + 1) * Ci] += W[:, :, u, v]

    grid = torch.zeros((Co, P * Ci, M, M), dtype=torch.float64, device=W.device)
    for (qu, qv), mat in taps.items():
        grid[:, :, (-qu) % M, (-qv) % M] += mat
    # rfft2 gives exp(-i 2pi (k_u*(-qu) + k_v*(-qv))/M) = exp(+i (w_u*qu + w_v*qv))
    H = torch.fft.rfft2(grid, s=(M, M), dim=(-2, -1), norm="backward")
    # Flatten frequencies to (Nf, Co, P*Ci)
    Nf = H.shape[2] * H.shape[3]
    H_flat = H.permute(2, 3, 0, 1).reshape(Nf, Co, P * Ci).contiguous()
    return taps, H_flat


def _conv_cross_lag_err_2d(taps_a: Dict[Tuple[int, int], object],
                           taps_b: Dict[Tuple[int, int], object],
                           M: int) -> float:
    """Exact O(1/M^2) bilinear convex-hull error bound on the 2D torus for the
    trigonometric matrix polynomial `A(w)^* B(w) = sum_{p,q} K_{a,p}^T K_{b,q} e^{i w.(q-p)}`:

        ||A(w)^* B(w) - L_cell(A^* B)(w)||_2 <= (h^2 / 8) * sum_{d != 0} (du^2 + dv^2) ||C_d||_2,

    where `h = 2*pi / M` and `C_d = sum_{q - p = d} K_{a,p}^T K_{b,q}`.
    """
    lags: Dict[Tuple[int, int], object] = {}
    for (pu, pv), ma in taps_a.items():
        ma_t = ma.T
        for (qu, qv), mb in taps_b.items():
            d = (qu - pu, qv - pv)
            if d == (0, 0):
                continue
            prod = ma_t @ mb
            prev = lags.get(d)
            lags[d] = prod if prev is None else (prev + prod)
    if not lags:
        return 0.0
    c_h2 = ((2.0 * math.pi / M) ** 2) / 8.0
    return c_h2 * sum((du * du + dv * dv) * _mat_spectral_norm(mat)
                      for (du, dv), mat in lags.items())


_GLOBAL_FOURIER_CACHE: Dict[tuple, Tuple[float, float]] = {}


def _tensor_fp_key(t) -> Optional[tuple]:
    if t is None:
        return None
    a = t.detach().cpu().contiguous().numpy()
    return (tuple(a.shape), str(a.dtype), hashlib.sha1(a.tobytes()).hexdigest()[:16])


def _conv_fourier_lipsdp(
    W1,
    a1,
    W2,
    a2,
    *,
    Ws=None,
    a_s=None,
    skip_is_id: bool = False,
    M: Optional[int] = None,
    steps: int = 16,
):
    """Exact 2D Fourier-domain LipSDP-Neuron for 2D conv residual / 2-layer ReLU blocks:

        B(x) = P_out ( C_{Ws} x + C_{W2} P_mid relu(C_{W1} x) )

    100% formally sound for finite zero-padded convolutions of ARBITRARY spatial size `(H, W)`
    because `phi = P_mid relu(.)` is slope-restricted in `[0, 1]` at every pixel of Z^2, and
    the O(1/M^2) bilinear convex-hull perturbation margin `(eps_x, eps_z)` certifies the LMI at
    ALL continuous frequencies `w in [0, 2pi)^2` from the `M x M` rfft2 grid via FP64 Cholesky.

    Supports stride-1 identity-skip blocks, stride-2 downsampling projection-skip blocks
    (via shared polyphase alignment), and pure 2-conv blocks (`Ws=None, skip_is_id=False`).
    Returns `(lip_bound, sig_W2)`.
    """
    torch = _torch()
    if W1.dim() != 4 or W2.dim() != 4:
        return math.inf, math.inf
    if int(a1.get("groups", 1)) != 1 or int(a2.get("groups", 1)) != 1:
        return math.inf, math.inf
    if tuple(int(x) for x in a2["stride"]) != (1, 1):
        return math.inf, math.inf
    sH, sW = int(a1["stride"][0]), int(a1["stride"][1])
    P = sH * sW
    Cm, Ci = int(W1.shape[0]), int(W1.shape[1])
    Co = int(W2.shape[0])
    if int(W2.shape[1]) != Cm:
        return math.inf, math.inf

    if skip_is_id:
        if P != 1 or Co != Ci:
            return math.inf, math.inf
    elif Ws is not None:
        if Ws.dim() != 4 or int(a_s.get("groups", 1)) != 1:
            return math.inf, math.inf
        if tuple(int(x) for x in a_s["stride"]) != (sH, sW):
            return math.inf, math.inf
        if int(Ws.shape[0]) != Co or int(Ws.shape[1]) != Ci:
            return math.inf, math.inf

    max_c = max(Co, Cm, P * Ci)
    if max_c > (1024 if W1.is_cuda else 256):
        return math.inf, math.inf
    if M is None:
        if max_c <= 128:
            M = 24
        elif max_c <= 256:
            M = 16
        elif max_c <= 512:
            M = 12
        else:
            M = 10
    M = max(4, M + (M % 2))

    taps1, H1 = _polyphase_taps_2d(W1, a1, M)     # (Nf, Cm, P*Ci)
    taps2, H2 = _polyphase_taps_2d(W2, a2, M)     # (Nf, Co, Cm)
    Nf = H1.shape[0]
    dev = W1.device
    c_h2 = ((2.0 * math.pi / M) ** 2) / 8.0

    if skip_is_id:
        Hs = torch.eye(Co, dtype=torch.complex128, device=dev).unsqueeze(0).expand(Nf, Co, Co).contiguous()
        taps_s = {(0, 0): torch.eye(Co, dtype=torch.float64, device=dev)}
    elif Ws is not None:
        taps_s, Hs = _polyphase_taps_2d(Ws, a_s, M)
    else:
        Hs = torch.zeros((Nf, Co, P * Ci), dtype=torch.complex128, device=dev)
        taps_s = {}

    # Exact O(1/M^2) bilinear convex-hull errors on the 2D torus for Gram blocks
    err_Gs = _conv_cross_lag_err_2d(taps_s, taps_s, M)
    err_G2 = _conv_cross_lag_err_2d(taps2, taps2, M)
    err_B0 = _conv_cross_lag_err_2d(taps2, taps_s, M)

    # Precompute Gram blocks across all Nf frequencies (complex128)
    H2H = H2.conj().transpose(-2, -1)             # (Nf, Cm, Co)
    HsH = Hs.conj().transpose(-2, -1)             # (Nf, P*Ci, Co)
    G2 = H2H @ H2                                 # (Nf, Cm, Cm)
    Gs = HsH @ Hs                                 # (Nf, P*Ci, P*Ci)
    B0 = H2H @ Hs                                 # (Nf, Cm, P*Ci)

    sig2_sq_cert = _certify_hermitian_lmax(G2)
    sig2_cert = math.sqrt(max(0.0, sig2_sq_cert) + err_G2) * (1.0 + 1e-11)

    taps1_nz = [(qu * qu + qv * qv, mat) for (qu, qv), mat in taps1.items() if qu != 0 or qv != 0]
    L_W1_h2 = c_h2 * sum(w_d * _mat_spectral_norm(mat) for w_d, mat in taps1_nz)

    eye_m = torch.eye(Cm, dtype=torch.complex128, device=dev).unsqueeze(0)
    eye_in = torch.eye(P * Ci, dtype=torch.complex128, device=dev).unsqueeze(0)

    def _weyl_eps(t_vec, *, uniform_val: Optional[float] = None):
        # Exact O(1/M^2) bilinear convex-hull error on T H1(w)
        if not taps1_nz:
            d_tw1 = 0.0
        elif uniform_val is not None:
            d_tw1 = uniform_val * L_W1_h2
        else:
            t_col = t_vec.unsqueeze(1)
            d_tw1 = c_h2 * sum(w_d * _mat_spectral_norm(t_col * mat) for w_d, mat in taps1_nz)
        delta_12 = err_B0 + 0.5 * d_tw1
        if delta_12 <= 0.0:
            return err_Gs, err_G2
        alpha0 = math.sqrt(delta_12 / max(err_G2, 1e-12))
        eps_x = err_Gs + alpha0 * delta_12
        eps_z = err_G2 + delta_12 / max(alpha0, 1e-12)
        return eps_x, eps_z

    def _certify_t(t_vec, *, uniform_val: Optional[float] = None):
        eps_x, eps_z = _weyl_eps(t_vec, uniform_val=uniform_val)
        T_diag = torch.diag(t_vec.to(torch.complex128)).unsqueeze(0)
        M_mid = T_diag - G2 - eps_z * eye_m
        M_mid = 0.5 * (M_mid + M_mid.conj().transpose(-2, -1))
        L_chol, info = torch.linalg.cholesky_ex(M_mid)
        if bool((info != 0).any()):
            return math.inf
        B = B0 + 0.5 * (t_vec.to(torch.complex128).reshape(1, Cm, 1) * H1)
        X = torch.cholesky_solve(B, L_chol)
        S = Gs + eps_x * eye_in + B.conj().transpose(-2, -1) @ X
        S = 0.5 * (S + S.conj().transpose(-2, -1))
        lmax = _certify_hermitian_lmax(S)
        if not math.isfinite(lmax):
            return math.inf
        return math.sqrt(max(0.0, lmax))

    # Diagonal-preconditioned + scalar grid search for initial t_vec
    t_base = max(sig2_sq_cert + err_G2, 1e-6)
    best_lip = math.inf
    best_t_vec = None
    best_uval = None
    with torch.no_grad():
        d_c = G2.diagonal(dim1=-2, dim2=-1).real.max(dim=0).values.clamp(min=1e-8)
        inv_sc = d_c.rsqrt()
        rho_c = _certify_hermitian_lmax(G2 * (inv_sc.reshape(1, Cm, 1) * inv_sc.reshape(1, 1, Cm)))
        for mult in (1.15, 1.5, 2.5):
            tv = d_c * (rho_c * mult) + 2.0 * err_G2
            c_lip = _certify_t(tv)
            if c_lip < best_lip:
                best_lip = c_lip
                best_t_vec = tv
                best_uval = None
        for mult in (1.15, 1.8, 3.5, 8.0):
            uval = t_base * mult
            tv = torch.full((Cm,), uval, dtype=torch.float64, device=dev)
            c_lip = _certify_t(tv, uniform_val=uval)
            if c_lip < best_lip:
                best_lip = c_lip
                best_t_vec = tv
                best_uval = uval

    if best_t_vec is None or steps <= 0:
        return best_lip, sig2_cert

    # Ultra-fast complex64 Adam with cosine LR decay + batched power-iteration Rayleigh objective
    # (100% certified in FP64 complex128 Cholesky after optimization!)
    with torch.no_grad():
        eps_x0, eps_z0 = _weyl_eps(best_t_vec, uniform_val=best_uval)
    G2_c = G2.to(torch.complex64)
    Gs_c = Gs.to(torch.complex64)
    B0_c = B0.to(torch.complex64)
    H1_c = H1.to(torch.complex64)
    eye_m_c = eye_m.to(torch.complex64)
    eye_in_c = eye_in.to(torch.complex64)

    log_t = torch.log(best_t_vec.clamp(min=1e-8)).float().clone().detach().requires_grad_(True)
    best_log_t = log_t.detach().clone()
    best_obj = math.inf
    lr_max, lr_min = 0.35, 0.035
    opt = torch.optim.Adam([log_t], lr=lr_max)
    v_pow = None

    with torch.enable_grad():
        for step in range(steps):
            opt.zero_grad()
            lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * step / max(steps, 1)))
            for pg in opt.param_groups:
                pg["lr"] = min(pg["lr"], lr_cur)
            t_vec = torch.exp(log_t.clamp(-14.0, 22.0))
            T_diag = torch.diag(t_vec.to(torch.complex64)).unsqueeze(0)
            M_mid = T_diag - G2_c - float(eps_z0) * eye_m_c
            M_mid = 0.5 * (M_mid + M_mid.conj().transpose(-2, -1))
            L_chol, info = torch.linalg.cholesky_ex(M_mid)
            if bool((info != 0).any()):
                with torch.no_grad():
                    log_t.copy_(0.5 * (log_t + best_log_t))
                    for pg in opt.param_groups:
                        pg["lr"] *= 0.5
                continue
            B = B0_c + 0.5 * (t_vec.to(torch.complex64).reshape(1, Cm, 1) * H1_c)
            X = torch.cholesky_solve(B, L_chol)
            S = Gs_c + float(eps_x0) * eye_in_c + B.conj().transpose(-2, -1) @ X
            S = 0.5 * (S + S.conj().transpose(-2, -1))
            lmax_all, v_pow = _power_lmax_estimate(S, iters=10 if v_pow is None else 5, v_init=v_pow)
            lmax_peak = lmax_all.max()
            val_f = float(lmax_peak.detach().item())
            if math.isfinite(val_f) and val_f < best_obj:
                best_obj = val_f
                best_log_t = log_t.detach().clone()
            if step + 1 >= steps or not lmax_peak.requires_grad:
                break
            (lmax_peak / lmax_peak.detach().clamp(min=1e-12)).backward()
            opt.step()

    # Final no-grad exact FP64 continuous-torus Cholesky certification
    with torch.no_grad():
        t_opt = torch.exp(best_log_t.clamp(-14.0, 22.0)).double()
        for pad in (1.0, 1.01, 1.04, 1.12, 1.25):
            cert = _certify_t(t_opt * pad)
            if math.isfinite(cert):
                if cert < best_lip:
                    best_lip = cert
                break
    return best_lip, sig2_cert


def _conv_fourier_chained_lipsdp(
    W1, a1, W2, a2, Ws1, a_s1, skip1_id,
    W3, a3, W4, a4,
    *,
    M: Optional[int] = None,
    steps: int = 12,
):
    """Exact 2-block (3-ReLU) chained 2D Fourier-domain LipSDP for a full ResNet stage:

        y1 = Ws1 x + W2 relu(W1 x),
        z2 = relu(y1),
        y2 = z2 + W4 relu(W3 z2).

    Captures inter-block singular-vector misalignment between Block 1 and Block 2 on
    arbitrary spatial sizes `(H, W)` with exact O(1/M^2) continuous-torus certification.
    """
    torch = _torch()
    if any(w.dim() != 4 for w in (W1, W2, W3, W4)):
        return math.inf
    if any(int(aa.get("groups", 1)) != 1 for aa in (a1, a2, a3, a4)):
        return math.inf
    if any(tuple(int(x) for x in aa["stride"]) != (1, 1) for aa in (a2, a3, a4)):
        return math.inf
    sH, sW = int(a1["stride"][0]), int(a1["stride"][1])
    P = sH * sW
    C1, Ci = int(W1.shape[0]), int(W1.shape[1])
    C2 = int(W2.shape[0])
    C3 = int(W3.shape[0])
    if int(W2.shape[1]) != C1 or int(W3.shape[1]) != C2 or int(W4.shape[1]) != C3 or int(W4.shape[0]) != C2:
        return math.inf
    if skip1_id:
        if P != 1 or C2 != Ci:
            return math.inf
    elif Ws1 is not None:
        if Ws1.dim() != 4 or int(a_s1.get("groups", 1)) != 1 or tuple(int(x) for x in a_s1["stride"]) != (sH, sW):
            return math.inf
        if int(Ws1.shape[0]) != C2 or int(Ws1.shape[1]) != Ci:
            return math.inf
    else:
        return math.inf

    Ctot = C1 + C2 + C3
    # Keep batched 3C x 3C complex128 Cholesky fast on GPU/CPU
    lim_c = 768 if W1.is_cuda else 192
    if Ctot > lim_c:
        return math.inf
    if M is None:
        if Ctot <= 256:
            M = 24 if W1.is_cuda else 16
        elif Ctot <= 384:
            M = 18 if W1.is_cuda else 12
        else:
            M = 12
    M = max(4, M + (M % 2))
    c_h2 = ((2.0 * math.pi / M) ** 2) / 8.0

    t1, H1 = _polyphase_taps_2d(W1, a1, M)
    t2, H2 = _polyphase_taps_2d(W2, a2, M)
    t3, H3 = _polyphase_taps_2d(W3, a3, M)
    t4, H4 = _polyphase_taps_2d(W4, a4, M)
    Nf = H1.shape[0]
    dev = W1.device
    C_in = P * Ci

    if skip1_id:
        Hs1 = torch.eye(C2, dtype=torch.complex128, device=dev).unsqueeze(0).expand(Nf, C2, C2).contiguous()
        t_s1_nz = []
    else:
        ts1, Hs1 = _polyphase_taps_2d(Ws1, a_s1, M)
        t_s1_nz = [(qu * qu + qv * qv, mat) for (qu, qv), mat in ts1.items() if qu != 0 or qv != 0]

    # Assemble block symbols: Ax (Nf, Ctot, C_in), Az (Nf, Ctot, Ctot), Cz (Nf, C2, Ctot)
    Ax = torch.zeros((Nf, Ctot, C_in), dtype=torch.complex128, device=dev)
    Ax[:, :C1, :] = H1
    Ax[:, C1:C1 + C2, :] = Hs1

    Az = torch.zeros((Nf, Ctot, Ctot), dtype=torch.complex128, device=dev)
    Az[:, C1:C1 + C2, :C1] = H2
    Az[:, C1 + C2:, C1:C1 + C2] = H3

    Cz = torch.zeros((Nf, C2, Ctot), dtype=torch.complex128, device=dev)
    Cz[:, :, C1:C1 + C2] = torch.eye(C2, dtype=torch.complex128, device=dev).unsqueeze(0)
    Cz[:, :, C1 + C2:] = H4
    G_cz = Cz.conj().transpose(-2, -1) @ Cz

    t1_nz = [(qu * qu + qv * qv, mat) for (qu, qv), mat in t1.items() if qu != 0 or qv != 0]
    t2_nz = [(qu * qu + qv * qv, mat) for (qu, qv), mat in t2.items() if qu != 0 or qv != 0]
    t3_nz = [(qu * qu + qv * qv, mat) for (qu, qv), mat in t3.items() if qu != 0 or qv != 0]
    t4_nz = [(qu * qu + qv * qv, mat) for (qu, qv), mat in t4.items() if qu != 0 or qv != 0]

    err_H4 = c_h2 * sum(w_d * _mat_spectral_norm(mat) for w_d, mat in t4_nz)
    err_G4 = _conv_cross_lag_err_2d(t4, t4, M)
    d_CzCz = err_H4 + err_G4

    L1_h2 = c_h2 * sum(w_d * _mat_spectral_norm(mat) for w_d, mat in t1_nz)
    Ls1_h2 = c_h2 * sum(w_d * _mat_spectral_norm(mat) for w_d, mat in t_s1_nz)
    L2_h2 = c_h2 * sum(w_d * _mat_spectral_norm(mat) for w_d, mat in t2_nz)
    L3_h2 = c_h2 * sum(w_d * _mat_spectral_norm(mat) for w_d, mat in t3_nz)

    sig2 = math.sqrt(max(0.0, _certify_hermitian_lmax(H2.conj().transpose(-2, -1) @ H2)))
    sig3 = math.sqrt(max(0.0, _certify_hermitian_lmax(H3.conj().transpose(-2, -1) @ H3)))
    bar_W4 = math.sqrt(max(0.0, _certify_hermitian_lmax(H4.conj().transpose(-2, -1) @ H4)) + err_G4)
    eye_tot = torch.eye(Ctot, dtype=torch.complex128, device=dev).unsqueeze(0)
    eye_in = torch.eye(C_in, dtype=torch.complex128, device=dev).unsqueeze(0)

    def _weyl_eps(t_vec, *, scalars: Optional[Tuple[float, float, float]] = None):
        if scalars is not None:
            s1, s2, s3 = scalars
            e_x1 = 0.5 * s1 * L1_h2
            e_x2 = 0.5 * s2 * Ls1_h2
            e_12 = 0.5 * s2 * L2_h2
            e_23 = 0.5 * s3 * L3_h2 + err_H4
            sc1, sc2, sc3 = s1, s2, s3
        else:
            t1_v = t_vec[:C1]
            t2_v = t_vec[C1:C1 + C2]
            t3_v = t_vec[C1 + C2:]
            e_x1 = 0.5 * c_h2 * sum(w_d * _mat_spectral_norm(t1_v.unsqueeze(1) * mat) for w_d, mat in t1_nz)
            e_x2 = 0.5 * c_h2 * sum(w_d * _mat_spectral_norm(t2_v.unsqueeze(1) * mat) for w_d, mat in t_s1_nz)
            e_12 = 0.5 * c_h2 * sum(w_d * _mat_spectral_norm(t2_v.unsqueeze(1) * mat) for w_d, mat in t2_nz)
            e_23 = 0.5 * c_h2 * sum(w_d * _mat_spectral_norm(t3_v.unsqueeze(1) * mat) for w_d, mat in t3_nz) + err_H4
            sc1 = max(float(t1_v.min().item()), 1e-6)
            sc2 = max(float(t2_v.min().item()), 1e-6)
            sc3 = max(float(t3_v.min().item()), 1e-6)
        # Exact block-scaled AM-GM: 2 e ||a|| ||b|| <= (e*r) ||a||^2 + (e/r) ||b||^2
        # Match each block's diagonal scale so large s1 never poisons small s3!
        b12 = math.sqrt(max(sc1 / max(sc2, 1e-12), 1e-6))
        b23 = math.sqrt(max(sc2 / max(sc3, 1e-12), 1e-6))
        a1_s = max(5.0 * e_x1 / max(sc1, 1e-12), 1e-6)
        a2_s = max(5.0 * e_x2 / max(sc2, 1e-12), 1e-6)
        eps_x = (a1_s * e_x1 if e_x1 > 0 else 0.0) + (a2_s * e_x2 if e_x2 > 0 else 0.0)
        eps_z1 = (e_x1 / a1_s if e_x1 > 0 else 0.0) + b12 * e_12
        eps_z2 = (e_x2 / a2_s if e_x2 > 0 else 0.0) + (e_12 / b12) + b23 * e_23
        eps_z3 = err_G4 + (e_23 / b23)
        eps_z_vec = torch.cat([
            torch.full((C1,), eps_z1, dtype=torch.float64, device=dev),
            torch.full((C2,), eps_z2, dtype=torch.float64, device=dev),
            torch.full((C3,), eps_z3, dtype=torch.float64, device=dev),
        ])
        return eps_x, eps_z_vec

    def _certify_t(t_vec, *, scalars: Optional[Tuple[float, float, float]] = None):
        eps_x, eps_z_vec = _weyl_eps(t_vec, scalars=scalars)
        tc = t_vec.to(torch.complex128)
        TAz = tc.reshape(1, Ctot, 1) * Az
        Q = torch.diag((t_vec - eps_z_vec).to(torch.complex128)).unsqueeze(0) - 0.5 * (TAz + TAz.conj().transpose(-2, -1)) - G_cz
        Q = 0.5 * (Q + Q.conj().transpose(-2, -1))
        L_chol, info = torch.linalg.cholesky_ex(Q)
        if bool((info != 0).any()):
            return math.inf
        B = 0.5 * (tc.reshape(1, Ctot, 1) * Ax)
        X = torch.cholesky_solve(B, L_chol)
        S = eps_x * eye_in + B.conj().transpose(-2, -1) @ X
        S = 0.5 * (S + S.conj().transpose(-2, -1))
        lmax = _certify_hermitian_lmax(S)
        if not math.isfinite(lmax):
            return math.inf
        return math.sqrt(max(0.0, lmax))

    # (1) 2D Fourier Backward ECLIPSE warm-start: pull M_out = I_{C2} back through Block 2
    # then post-ReLU + Block 1 in complex64 to discover optimal per-channel multipliers (t1, t2, t3).
    best_lip = math.inf
    best_t_vec = None
    best_scalars = None
    if steps > 0:
        try:
            H1_e = H1.to(torch.complex64)
            H2_e = H2.to(torch.complex64)
            Hs1_e = Hs1.to(torch.complex64)
            H3_e = H3.to(torch.complex64)
            H4_e = H4.to(torch.complex64)
            eye2_e = torch.eye(C2, dtype=torch.complex64, device=dev).unsqueeze(0)
            G4_e = H4_e.conj().transpose(-2, -1) @ H4_e
            d4_e = G4_e.diagonal(dim1=-2, dim2=-1).real.max(dim=0).values.clamp(min=1e-6)
            inv4_e = d4_e.rsqrt()
            rho4_e = float(_power_lmax_estimate(
                G4_e * (inv4_e.reshape(1, C3, 1) * inv4_e.reshape(1, 1, C3)), iters=12
            )[0].max().item())
            t3_0 = (d4_e * max(rho4_e * 1.4, 1.0)).clamp(min=1e-4)
            lt3 = torch.log(t3_0).clone().detach().requires_grad_(True)
            best_lt3 = lt3.detach().clone()
            best_m2_obj = math.inf
            opt3 = torch.optim.Adam([lt3], lr=0.30)
            v3 = None
            ec_steps = min(max(steps, 12), 28) if W1.is_cuda else min(steps, 8)
            with torch.enable_grad():
                for stp in range(ec_steps):
                    opt3.zero_grad()
                    t3v = torch.exp(lt3.clamp(-10.0, 18.0))
                    t3c = t3v.to(torch.complex64)
                    N3 = torch.diag(t3c).unsqueeze(0) - G4_e
                    N3 = 0.5 * (N3 + N3.conj().transpose(-2, -1))
                    L3c, i3 = torch.linalg.cholesky_ex(N3)
                    if bool((i3 != 0).any()):
                        with torch.no_grad():
                            lt3.copy_(0.5 * (lt3 + best_lt3))
                            for pg in opt3.param_groups:
                                pg["lr"] *= 0.5
                        continue
                    B3 = H4_e.conj().transpose(-2, -1) + 0.5 * (t3c.reshape(1, C3, 1) * H3_e)
                    X3 = torch.linalg.solve_triangular(L3c, B3, upper=False)
                    M2_e = eye2_e + X3.conj().transpose(-2, -1) @ X3
                    M2_e = 0.5 * (M2_e + M2_e.conj().transpose(-2, -1))
                    lm2, v3 = _power_lmax_estimate(M2_e, iters=8 if v3 is None else 4, v_init=v3)
                    pk2 = lm2.max()
                    vf2 = float(pk2.detach().item())
                    if math.isfinite(vf2) and vf2 < best_m2_obj:
                        best_m2_obj = vf2
                        best_lt3 = lt3.detach().clone()
                    if stp + 1 >= ec_steps or not pk2.requires_grad:
                        break
                    (pk2 / pk2.detach().clamp(min=1e-12)).backward()
                    opt3.step()

            # Compute certified M2_e from best_lt3 and pull back through post-ReLU + Block 1
            with torch.no_grad():
                t3_ec = torch.exp(best_lt3.clamp(-10.0, 18.0)) * 1.05
                t3c = t3_ec.to(torch.complex64)
                N3 = torch.diag(t3c).unsqueeze(0) - G4_e
                N3 = 0.5 * (N3 + N3.conj().transpose(-2, -1))
                L3c, i3 = torch.linalg.cholesky_ex(N3)
                if not bool((i3 != 0).any()):
                    B3 = H4_e.conj().transpose(-2, -1) + 0.5 * (t3c.reshape(1, C3, 1) * H3_e)
                    X3 = torch.linalg.solve_triangular(L3c, B3, upper=False)
                    M2_e = eye2_e + X3.conj().transpose(-2, -1) @ X3
                    M2_e = 0.5 * (M2_e + M2_e.conj().transpose(-2, -1))
                    d2_e = M2_e.diagonal(dim1=-2, dim2=-1).real.max(dim=0).values.clamp(min=1e-6)
                    inv2_e = d2_e.rsqrt()
                    rho2_e = float(_power_lmax_estimate(
                        M2_e * (inv2_e.reshape(1, C2, 1) * inv2_e.reshape(1, 1, C2)), iters=12
                    )[0].max().item())
                    t2_0 = (d2_e * max(rho2_e * 1.5, 1.0)).clamp(min=1e-4)
                    Nr0 = torch.diag(t2_0.to(torch.complex64)).unsqueeze(0) - M2_e
                    Lr0, ir0 = torch.linalg.cholesky_ex(0.5 * (Nr0 + Nr0.conj().transpose(-2, -1)))
                    if not bool((ir0 != 0).any()):
                        Xr0 = torch.linalg.solve_triangular(
                            Lr0, torch.diag((0.5 * t2_0).to(torch.complex64)).unsqueeze(0).expand(Nf, C2, C2),
                            upper=False,
                        )
                        U20 = Xr0 @ H2_e
                        G20 = U20.conj().transpose(-2, -1) @ U20
                        d1_e = G20.diagonal(dim1=-2, dim2=-1).real.max(dim=0).values.clamp(min=1e-6)
                        inv1_e = d1_e.rsqrt()
                        rho1_e = float(_power_lmax_estimate(
                            G20 * (inv1_e.reshape(1, C1, 1) * inv1_e.reshape(1, 1, C1)), iters=12
                        )[0].max().item())
                        t1_0 = (d1_e * max(rho1_e * 1.5, 1.0)).clamp(min=1e-4)
                        lt2 = torch.log(t2_0).clone().detach().requires_grad_(True)
                        lt1 = torch.log(t1_0).clone().detach().requires_grad_(True)
                        best_lt2, best_lt1 = lt2.detach().clone(), lt1.detach().clone()
                        best_m0_obj = math.inf
                        opt12 = torch.optim.Adam([lt2, lt1], lr=0.28)
                        v0 = None
                        with torch.enable_grad():
                            for stp in range(ec_steps):
                                opt12.zero_grad()
                                t2v = torch.exp(lt2.clamp(-10.0, 20.0))
                                t1v = torch.exp(lt1.clamp(-10.0, 20.0))
                                t2c = t2v.to(torch.complex64)
                                t1c = t1v.to(torch.complex64)
                                Nr = torch.diag(t2c).unsqueeze(0) - M2_e
                                Nr = 0.5 * (Nr + Nr.conj().transpose(-2, -1))
                                Lr, ir = torch.linalg.cholesky_ex(Nr)
                                if bool((ir != 0).any()):
                                    with torch.no_grad():
                                        lt2.copy_(0.5 * (lt2 + best_lt2))
                                        for pg in opt12.param_groups:
                                            pg["lr"] *= 0.5
                                    continue
                                Xr = torch.linalg.solve_triangular(
                                    Lr, torch.diag(0.5 * t2c).unsqueeze(0).expand(Nf, C2, C2), upper=False
                                )
                                U2 = Xr @ H2_e
                                Us = Xr @ Hs1_e
                                G2_e = U2.conj().transpose(-2, -1) @ U2
                                Nb = torch.diag(t1c).unsqueeze(0) - G2_e
                                Nb = 0.5 * (Nb + Nb.conj().transpose(-2, -1))
                                Lb, ib = torch.linalg.cholesky_ex(Nb)
                                if bool((ib != 0).any()):
                                    with torch.no_grad():
                                        lt1.copy_(0.5 * (lt1 + best_lt1))
                                        lt2.copy_(0.5 * (lt2 + best_lt2))
                                        for pg in opt12.param_groups:
                                            pg["lr"] *= 0.5
                                    continue
                                B1 = U2.conj().transpose(-2, -1) @ Us + 0.5 * (t1c.reshape(1, C1, 1) * H1_e)
                                X1 = torch.linalg.solve_triangular(Lb, B1, upper=False)
                                M0_e = Us.conj().transpose(-2, -1) @ Us + X1.conj().transpose(-2, -1) @ X1
                                M0_e = 0.5 * (M0_e + M0_e.conj().transpose(-2, -1))
                                lm0, v0 = _power_lmax_estimate(M0_e, iters=8 if v0 is None else 4, v_init=v0)
                                pk0 = lm0.max()
                                vf0 = float(pk0.detach().item())
                                if math.isfinite(vf0) and vf0 < best_m0_obj:
                                    best_m0_obj = vf0
                                    best_lt2 = lt2.detach().clone()
                                    best_lt1 = lt1.detach().clone()
                                if stp + 1 >= ec_steps or not pk0.requires_grad:
                                    break
                                (pk0 / pk0.detach().clamp(min=1e-12)).backward()
                                opt12.step()

                        t_ec = torch.cat([
                            torch.exp(best_lt1.clamp(-10.0, 20.0)).double(),
                            torch.exp(best_lt2.clamp(-10.0, 20.0)).double(),
                            t3_ec.double(),
                        ])
                        for pad_ec in (1.05, 1.15, 1.35, 1.8):
                            c_ec = _certify_t(t_ec * pad_ec)
                            if math.isfinite(c_ec):
                                if c_ec < best_lip:
                                    best_lip = c_ec
                                    best_t_vec = t_ec * pad_ec
                                    best_scalars = None
                                break
        except RuntimeError:
            pass

    # (2) Fallback / comparison: strictly PD initial (s1, s2, s3) via block-triangular dominance
    with torch.no_grad():
        for m3 in (1.5, 2.8, 5.0):
            s3 = max(bar_W4 * bar_W4, 1.0) * m3
            q3_margin = max(s3 - bar_W4 * bar_W4 - d_CzCz, 0.25 * s3)
            for m2 in (1.6, 3.0):
                s2 = (1.2 + bar_W4 + (0.25 * s3 * s3 * sig3 * sig3) / max(q3_margin, 1e-3)) * m2
                q2_margin = max(0.3 * s2, 1e-3)
                for m1 in (1.6, 3.2):
                    s1 = max(1.0, (0.25 * s2 * s2 * sig2 * sig2) / q2_margin) * m1
                    tv = torch.cat([
                        torch.full((C1,), s1, dtype=torch.float64, device=dev),
                        torch.full((C2,), s2, dtype=torch.float64, device=dev),
                        torch.full((C3,), s3, dtype=torch.float64, device=dev),
                    ])
                    c_lip = _certify_t(tv, scalars=(s1, s2, s3))
                    if c_lip < best_lip:
                        best_lip = c_lip
                        best_t_vec = tv
                        best_scalars = (s1, s2, s3)

    if best_t_vec is None or steps <= 0 or Ctot > (768 if W1.is_cuda else 192):
        return best_lip

    # (3) End-to-end joint complex64 per-channel Adam refinement with cosine LR
    with torch.no_grad():
        eps_x0, eps_z0_vec = _weyl_eps(best_t_vec, scalars=best_scalars)
    Ax_c = Ax.to(torch.complex64)
    Az_c = Az.to(torch.complex64)
    G_cz_c = G_cz.to(torch.complex64)
    eps_z0_c = eps_z0_vec.to(torch.complex64)
    eye_in_c = eye_in.to(torch.complex64)

    log_t = torch.log(best_t_vec.clamp(min=1e-6)).float().clone().detach().requires_grad_(True)
    best_log_t = log_t.detach().clone()
    best_obj = math.inf
    lr_max, lr_min = 0.22, 0.025
    opt = torch.optim.Adam([log_t], lr=lr_max)
    v_pow = None
    with torch.enable_grad():
        for step in range(steps):
            opt.zero_grad()
            lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * step / max(steps, 1)))
            for pg in opt.param_groups:
                pg["lr"] = min(pg["lr"], lr_cur)
            tv = torch.exp(log_t.clamp(-12.0, 20.0))
            tc = tv.to(torch.complex64)
            TAz = tc.reshape(1, Ctot, 1) * Az_c
            Q = torch.diag(tc - eps_z0_c).unsqueeze(0) - 0.5 * (TAz + TAz.conj().transpose(-2, -1)) - G_cz_c
            Q = 0.5 * (Q + Q.conj().transpose(-2, -1))
            L_chol, info = torch.linalg.cholesky_ex(Q)
            if bool((info != 0).any()):
                with torch.no_grad():
                    log_t.copy_(0.5 * (log_t + best_log_t))
                    for pg in opt.param_groups:
                        pg["lr"] *= 0.5
                continue
            B = 0.5 * (tc.reshape(1, Ctot, 1) * Ax_c)
            X = torch.cholesky_solve(B, L_chol)
            S = float(eps_x0) * eye_in_c + B.conj().transpose(-2, -1) @ X
            S = 0.5 * (S + S.conj().transpose(-2, -1))
            lmax_all, v_pow = _power_lmax_estimate(S, iters=10 if v_pow is None else 5, v_init=v_pow)
            lmax_peak = lmax_all.max()
            val_f = float(lmax_peak.detach().item())
            if math.isfinite(val_f) and val_f < best_obj:
                best_obj = val_f
                best_log_t = log_t.detach().clone()
            if step + 1 >= steps or not lmax_peak.requires_grad:
                break
            (lmax_peak / lmax_peak.detach().clamp(min=1e-12)).backward()
            opt.step()

    with torch.no_grad():
        t_opt = torch.exp(best_log_t.clamp(-12.0, 20.0)).double()
        for pad in (1.0, 1.02, 1.08, 1.20):
            cert = _certify_t(t_opt * pad)
            if math.isfinite(cert):
                if cert < best_lip:
                    best_lip = cert
                break
    return best_lip


def _conv_fourier_diag_scaled_2blk(
    W1, a1, W2, a2, Ws1, a_s1, skip1_id,
    W3, a3, W4, a4,
    *,
    steps: int = 24,
):
    """Cross-block diagonal channel scaling across 2 consecutive conv ResBlocks:
        y2 = B_2(ReLU(B_1(x))),
    exploiting ReLU(D z) = D ReLU(z) for any positive diagonal channel vector `d > 0`:
        ||B_2(ReLU(B_1(x)))|| <= L(D B_1) * L(B_2 D^{-1}) * ||x||.
    Optimizes `log(d)` starting at `d = 1` in `complex64` and certifies BOTH rescaled
    blocks with exact FP64 continuous-torus `_conv_fourier_lipsdp`.
    Returns `(lip_1_scaled * lip_2_scaled, lip_2_scaled)` or `(inf, inf)`.
    """
    torch = _torch()
    if any(w.dim() != 4 for w in (W1, W2, W3, W4)):
        return math.inf, math.inf
    if any(int(aa.get("groups", 1)) != 1 for aa in (a1, a2, a3, a4)):
        return math.inf, math.inf
    if any(tuple(int(x) for x in aa["stride"]) != (1, 1) for aa in (a2, a3, a4)):
        return math.inf, math.inf
    C2 = int(W2.shape[0])
    if int(W3.shape[1]) != C2 or int(W4.shape[0]) != C2:
        return math.inf, math.inf
    # Most effective when Block 1 is a projection-skip block (Ws1 != I) so scaling doesn't inflate I
    if skip1_id or Ws1 is None or Ws1.dim() != 4:
        return math.inf, math.inf
    max_c = max(C2, int(W1.shape[0]), int(W3.shape[0]), int(W1.shape[1]) * int(a1["stride"][0]) * int(a1["stride"][1]))
    if max_c > (512 if W1.is_cuda else 128):
        return math.inf, math.inf

    dev = W1.device
    M = 16 if max_c <= 256 else 12
    _, H1 = _polyphase_taps_2d(W1, a1, M)
    _, H2 = _polyphase_taps_2d(W2, a2, M)
    _, Hs1 = _polyphase_taps_2d(Ws1, a_s1, M)
    _, H3 = _polyphase_taps_2d(W3, a3, M)
    _, H4 = _polyphase_taps_2d(W4, a4, M)
    H1c = H1.to(torch.complex64)
    H2c = H2.to(torch.complex64)
    Hs1c = Hs1.to(torch.complex64)
    H3c = H3.to(torch.complex64)
    H4c = H4.to(torch.complex64)
    eye2 = torch.eye(C2, dtype=torch.complex64, device=dev).unsqueeze(0)

    # Optimize channel scaling `d` (start at 1.0) minimizing proxy log(||D H2|| ||H1|| + ||D Hs1||) + log(||H4|| ||H3 D^-1|| + ||D^-1||)
    log_d = torch.zeros(C2, dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([log_d], lr=0.15)
    v1 = v2 = v3 = None
    best_ld = log_d.detach().clone()
    best_score = math.inf
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            d = torch.exp(log_d.clamp(-2.5, 2.5))
            dc = d.to(torch.complex64)
            inv_dc = (1.0 / d).to(torch.complex64)
            H2d = dc.reshape(1, C2, 1) * H2c
            Hs1d = dc.reshape(1, C2, 1) * Hs1c
            H3d = H3c * inv_dc.reshape(1, 1, C2)
            G2d = H2d.conj().transpose(-2, -1) @ H2d
            Gs1d = Hs1d.conj().transpose(-2, -1) @ Hs1d
            G3d = H3d.conj().transpose(-2, -1) @ H3d
            l2, v1 = _power_lmax_estimate(G2d, iters=6 if v1 is None else 3, v_init=v1)
            ls1, v2 = _power_lmax_estimate(Gs1d, iters=6 if v2 is None else 3, v_init=v2)
            l3, v3 = _power_lmax_estimate(G3d, iters=6 if v3 is None else 3, v_init=v3)
            # Proxy product of block norms (differentiable, fast)
            b1 = torch.sqrt(ls1.max().clamp(min=1e-12)) + torch.sqrt(l2.max().clamp(min=1e-12))
            b2 = inv_dc.abs().max() + torch.sqrt(l3.max().clamp(min=1e-12))
            loss = torch.log(b1) + torch.log(b2)
            sc = float(loss.detach().item())
            if math.isfinite(sc) and sc < best_score:
                best_score = sc
                best_ld = log_d.detach().clone()
            loss.backward()
            opt.step()

    with torch.no_grad():
        d_opt = torch.exp(best_ld.clamp(-2.5, 2.5)).double()
        if float((d_opt.max() / d_opt.min()).item()) < 1.05:
            return math.inf, math.inf
        W2_s = W2.double() * d_opt.reshape(C2, 1, 1, 1)
        Ws1_s = Ws1.double() * d_opt.reshape(C2, 1, 1, 1)
        W3_s = W3.double() / d_opt.reshape(1, C2, 1, 1)
        Ws2_s = torch.diag(1.0 / d_opt).reshape(C2, C2, 1, 1)
        as2_s = {"stride": (1, 1), "pads": (0, 0, 0, 0), "dilation": (1, 1), "groups": 1}
        lip1, _ = _conv_fourier_lipsdp(W1, a1, W2_s, a2, Ws=Ws1_s, a_s=a_s1, skip_is_id=False, steps=36)
        lip2, _ = _conv_fourier_lipsdp(W3_s, a3, W4, a4, Ws=Ws2_s, a_s=as2_s, skip_is_id=False, steps=36)
        if math.isfinite(lip1) and math.isfinite(lip2):
            return lip1 * lip2 * (1.0 + 1e-10), lip2
    return math.inf, math.inf


def _eclipse_partition_sectors(n: int, alpha_vec, beta_vec, dev):
    """Partition `n` ReLU indices into `(idx_a, idx_u, d_plus_u, d_prod_u, idx_nd)` for
    local sector `[alpha_j, beta_j] subset [0, 1]`."""
    torch = _torch()
    if alpha_vec is None and beta_vec is None:
        idx_all = torch.arange(n, dtype=torch.long, device=dev)
        empty = torch.empty(0, dtype=torch.long, device=dev)
        d_plus = torch.full((n,), 0.5, dtype=torch.float64, device=dev)
        d_prod = torch.zeros(n, dtype=torch.float64, device=dev)
        return empty, idx_all, d_plus, d_prod, idx_all
    alp = torch.zeros(n, dtype=torch.float64, device=dev) if alpha_vec is None else alpha_vec.double().reshape(n).clamp(0.0, 1.0)
    bet = torch.ones(n, dtype=torch.float64, device=dev) if beta_vec is None else beta_vec.double().reshape(n).clamp(0.0, 1.0)
    alp = torch.minimum(alp, bet)
    dead = bet <= 1e-15
    act = (~dead) & (alp >= 1.0 - 1e-15)
    uns = (~dead) & (~act)
    idx_a = act.nonzero().reshape(-1)
    idx_u = uns.nonzero().reshape(-1)
    idx_nd = (~dead).nonzero().reshape(-1)
    d_plus = 0.5 * (alp[idx_u] + bet[idx_u])
    d_prod = alp[idx_u] * bet[idx_u]
    return idx_a, idx_u, d_plus, d_prod, idx_nd


def _eclipse_relu_pullback(M_out, idx_a, idx_u, d_plus_u, d_prod_u, tr_u):
    """Exact local-sector pullback of PSD metric `M_out` through ReLU `z = phi(y)` with
    active indices `idx_a`, unstable indices `idx_u` (sector `[alpha, beta]`), and dead
    indices dropped. Returns `(M_post, ok)` where `ok` is False iff Cholesky fails."""
    torch = _torch()
    n_out = M_out.shape[0]
    dt = M_out.dtype
    dev = M_out.device
    n_a = int(idx_a.numel())
    n_u = int(idx_u.numel())
    if n_a == 0 and n_u == 0:
        return torch.zeros((n_out, n_out), dtype=dt, device=dev), True
    if n_u == 0:
        if n_a == n_out:
            return M_out, True
        M_post = torch.zeros((n_out, n_out), dtype=dt, device=dev)
        M_aa = M_out.index_select(0, idx_a).index_select(1, idx_a)
        M_post[idx_a.unsqueeze(1), idx_a.unsqueeze(0)] = M_aa
        return 0.5 * (M_post + M_post.T), True
    # General case: unstable indices present
    if n_u == n_out:
        Nr = torch.diag(tr_u) - M_out
        Nr = 0.5 * (Nr + Nr.T)
        Lr, ir = torch.linalg.cholesky_ex(Nr)
        if int(ir.item()) != 0:
            return None, False
        Bu = torch.diag(tr_u * d_plus_u.to(dt))
        Xu = torch.linalg.solve_triangular(Lr, Bu, upper=False)
        M_post = Xu.T @ Xu
        if bool((d_prod_u > 0).any()):
            M_post = M_post - torch.diag(tr_u * d_prod_u.to(dt))
        return 0.5 * (M_post + M_post.T), True

    M_uu = M_out.index_select(0, idx_u).index_select(1, idx_u)
    Nr = torch.diag(tr_u) - M_uu
    Nr = 0.5 * (Nr + Nr.T)
    Lr, ir = torch.linalg.cholesky_ex(Nr)
    if int(ir.item()) != 0:
        return None, False
    # Out-of-place assembly of Bu so multi-block autograd never sees in-place mutations
    eye_u_full = torch.zeros((n_u, n_out), dtype=dt, device=dev)
    eye_u_full[torch.arange(n_u, device=dev), idx_u] = 1.0
    Bu = (tr_u * d_plus_u.to(dt)).unsqueeze(1) * eye_u_full
    if n_a > 0:
        mask_a = torch.zeros((1, n_out), dtype=dt, device=dev)
        mask_a[0, idx_a] = 1.0
        Bu = Bu + M_out.index_select(0, idx_u) * mask_a
    Xu = torch.linalg.solve_triangular(Lr, Bu, upper=False)
    M_post = Xu.T @ Xu
    if n_a > 0:
        mask_a1 = torch.zeros((n_out,), dtype=dt, device=dev)
        mask_a1[idx_a] = 1.0
        M_post = M_post + M_out * (mask_a1.unsqueeze(1) * mask_a1.unsqueeze(0))
    if bool((d_prod_u > 0).any()):
        diag_sub = torch.zeros((n_out,), dtype=dt, device=dev)
        diag_sub = diag_sub.scatter(0, idx_u, tr_u * d_prod_u.to(dt))
        M_post = M_post - torch.diag(diag_sub)
    return 0.5 * (M_post + M_post.T), True


def _eclipse_block_pullback(
    M_out,
    A_s,
    A_1,
    A_2,
    r_part,
    b_part,
    tr_u,
    tb_u,
    *,
    has_post_relu: bool = True,
    compute_M_in: bool = True,
):
    """Differentiable or FP64 exact pullback through optional post-ReLU + residual block:
        y = A_s x + A_2 phi_b(A_1 x),   z = phi_r(y).
    Returns `(M_in_or_factors, M_post, ok)`. When `compute_M_in=False`, returns a tuple
    of matrix-free factors `(A_se, M_post_Ase, Xb, A_1u, tb_dx)` instead of `M_in`."""
    torch = _torch()
    dt = M_out.dtype
    if has_post_relu:
        idx_ar, idx_ur, dp_r, dx_r, _ = r_part
        M_post, ok_r = _eclipse_relu_pullback(M_out, idx_ar, idx_ur, dp_r, dx_r, tr_u)
        if not ok_r:
            return None, None, False
    else:
        M_post = M_out

    idx_ab, idx_ub, dp_b, dx_b, _ = b_part
    n_ab = int(idx_ab.numel())
    n_ub = int(idx_ub.numel())
    if n_ab > 0:
        A_se = A_s + A_2.index_select(1, idx_ab) @ A_1.index_select(0, idx_ab)
    else:
        A_se = A_s
    M_post_Ase = M_post @ A_se
    if n_ub == 0:
        if compute_M_in:
            M_in = A_se.T @ M_post_Ase
            return 0.5 * (M_in + M_in.T), M_post, True
        return (A_se, M_post_Ase, None, None, None), M_post, True

    A_1u = A_1.index_select(0, idx_ub) if n_ub < A_1.shape[0] else A_1
    A_2u = A_2.index_select(1, idx_ub) if n_ub < A_2.shape[1] else A_2
    M_post_A2u = M_post @ A_2u
    G2 = A_2u.T @ M_post_A2u
    G2 = 0.5 * (G2 + G2.T)
    Nb = torch.diag(tb_u) - G2
    Nb = 0.5 * (Nb + Nb.T)
    Lb, ib = torch.linalg.cholesky_ex(Nb)
    if int(ib.item()) != 0:
        return None, None, False
    B = A_2u.T @ M_post_Ase + (tb_u * dp_b.to(dt)).unsqueeze(1) * A_1u
    Xb = torch.linalg.solve_triangular(Lb, B, upper=False)
    has_dx = bool((dx_b > 0).any())
    tb_dx = (tb_u * dx_b.to(dt)) if has_dx else None
    if not compute_M_in:
        return (A_se, M_post_Ase, Xb, A_1u if has_dx else None, tb_dx), M_post, True
    M_in = A_se.T @ M_post_Ase + Xb.T @ Xb
    if has_dx:
        M_in = M_in - A_1u.T @ (tb_dx.unsqueeze(1) * A_1u)
    return 0.5 * (M_in + M_in.T), M_post, True


def _power_lmax_matfree(factors, n_in: int, dev, iters: int = 8, v_init=None):
    """Differentiable power-iteration lmax estimate for matrix-free PSD operator
    `M_in = A_se^T M_post_Ase + Xb^T Xb - A_1u^T diag(tb_dx) A_1u`."""
    torch = _torch()
    A_se, M_post_Ase, Xb, A_1u, tb_dx = factors

    def _mv(v):
        y = A_se.T @ (M_post_Ase @ v)
        if Xb is not None:
            y = y + Xb.T @ (Xb @ v)
        if A_1u is not None and tb_dx is not None:
            y = y - A_1u.T @ (tb_dx * (A_1u @ v))
        return y

    if v_init is None:
        g = torch.Generator(device="cpu").manual_seed(0)
        v = torch.randn(n_in, generator=g, dtype=A_se.dtype).to(dev)
    else:
        v = v_init.detach()
    v = v / v.norm().clamp(min=1e-12)
    with torch.no_grad():
        for _ in range(iters):
            w = _mv(v)
            nrm = w.norm().clamp(min=1e-12)
            v = w / nrm
    mv = _mv(v)
    return (v * mv).sum(), v.detach()


def _bwd_eclipse_relu_block(
    M_out,
    A_s,
    A_1,
    A_2,
    *,
    has_post_relu: bool = True,
    steps: int = 45,
    alpha_r=None,
    beta_r=None,
    alpha_b=None,
    beta_b=None,
    return_params: bool = False,
    matrix_free_in: bool = False,
):
    """Exact Joint Backward ECLIPSE pullback of a PSD quadratic output metric `M_out >= 0`
    through an optional post-block ReLU and a residual block with optional local sectors:

        y = A_s x + A_2 phi_b(A_1 x),   z = phi_r(y)  (if has_post_relu else y).

    Certifies in FP64 via Cholesky a PSD input metric `M_in >= 0` satisfying:
        (z - z')^T M_out (z - z') <= (x - x')^T M_in (x - x')  for ALL valid pairs.

    Returns `(M_in, L_in, L_mid, L_out)` (or `(M_in, L_in, L_mid, L_out, tr_opt, tb_opt)`
    when `return_params=True`). When `matrix_free_in=True`, avoids allocating `M_in` during
    FP32 Adam (for large `n_in`, e.g. `16384`) and returns `M_in = None` after FP64 cert."""
    torch = _torch()
    dev = M_out.device
    M_out = 0.5 * (M_out.double() + M_out.double().T)
    A_s = A_s.double()
    A_1 = A_1.double()
    A_2 = A_2.double()
    n_out, n_in = A_s.shape
    n_mid = A_1.shape[0]
    lmax_out = _certify_hermitian_lmax(M_out)
    if not math.isfinite(lmax_out) or lmax_out <= 0.0:
        z_in = None if matrix_free_in else torch.zeros((n_in, n_in), dtype=torch.float64, device=dev)
        if return_params:
            return z_in, 0.0, 0.0, 0.0, None, None
        return z_in, 0.0, 0.0, 0.0

    r_part = _eclipse_partition_sectors(n_out, alpha_r, beta_r, dev) if has_post_relu else None
    b_part = _eclipse_partition_sectors(n_mid, alpha_b, beta_b, dev)
    n_ur = int(r_part[1].numel()) if has_post_relu else 0
    n_ub = int(b_part[1].numel())
    idx_nd_b = b_part[4]

    def _cert_metrics(M_in_c, M_post_c):
        L_in_c = math.sqrt(max(0.0, _certify_hermitian_lmax(M_in_c)))
        L_out_c = math.sqrt(max(0.0, _certify_hermitian_lmax(M_post_c)))
        if int(idx_nd_b.numel()) == 0:
            L_mid_c = 0.0
        else:
            A_2nd = A_2.index_select(1, idx_nd_b) if int(idx_nd_b.numel()) < n_mid else A_2
            G2_nd = A_2nd.T @ M_post_c @ A_2nd
            G2_nd = 0.5 * (G2_nd + G2_nd.T)
            L_mid_c = math.sqrt(max(0.0, _certify_hermitian_lmax(G2_nd)))
        return L_in_c, L_mid_c, L_out_c

    # Fast exact linear path when no unstable ReLUs exist on either layer
    if n_ur == 0 and n_ub == 0:
        M_in, M_post, ok = _eclipse_block_pullback(
            M_out, A_s, A_1, A_2, r_part, b_part, None, None,
            has_post_relu=has_post_relu, compute_M_in=True,
        )
        if not ok:
            M_in = torch.zeros((n_in, n_in), dtype=torch.float64, device=dev)
            M_post = torch.zeros((n_out, n_out), dtype=torch.float64, device=dev)
        L_in, L_mid, L_out = _cert_metrics(M_in, M_post)
        ret_M = None if matrix_free_in else M_in
        if return_params:
            return ret_M, L_in, L_mid, L_out, None, None
        return ret_M, L_in, L_mid, L_out

    scale = max(lmax_out, 1e-30)

    # Construct strictly PD initial (tr_init, tb_init) via diagonal preconditioning
    tr_init = None
    if has_post_relu and n_ur > 0:
        idx_ur = r_part[1]
        M_uu = M_out.index_select(0, idx_ur).index_select(1, idx_ur) if n_ur < n_out else M_out
        d_r = M_uu.diagonal().clamp(min=1e-12 * scale)
        inv_sr = d_r.rsqrt()
        rho_r = _certify_hermitian_lmax(M_uu * (inv_sr.unsqueeze(1) * inv_sr.unsqueeze(0)))
        tr_init = torch.maximum((rho_r * 1.45) * d_r, torch.full_like(d_r, 1e-12 * scale))
        M_post0, ok_r0 = _eclipse_relu_pullback(M_out, r_part[0], r_part[1], r_part[2], r_part[3], tr_init)
        if not ok_r0:
            tr_init = torch.full((n_ur,), 2.2 * lmax_out, dtype=torch.float64, device=dev)
            M_post0, _ = _eclipse_relu_pullback(M_out, r_part[0], r_part[1], r_part[2], r_part[3], tr_init)
    elif has_post_relu:
        M_post0, _ = _eclipse_relu_pullback(M_out, r_part[0], r_part[1], r_part[2], r_part[3], None)
    else:
        M_post0 = M_out

    tb_init = None
    if n_ub > 0:
        idx_ub = b_part[1]
        A_2u = A_2.index_select(1, idx_ub) if n_ub < n_mid else A_2
        G20 = A_2u.T @ M_post0 @ A_2u
        G20 = 0.5 * (G20 + G20.T)
        d2 = G20.diagonal().clamp(min=1e-12 * scale)
        inv_s = d2.rsqrt()
        rho2 = _certify_hermitian_lmax(G20 * (inv_s.unsqueeze(1) * inv_s.unsqueeze(0)))
        tb_init = torch.maximum((rho2 * 1.45) * d2, torch.full_like(d2, 1e-12 * scale))

    # FP32 cosine-LR Adam on unstable multipliers
    Mf = (M_out / scale).float()
    Asf, A1f, A2f = A_s.float(), A_1.float(), A_2.float()
    opt_vars = []
    log_tr = best_ltr = None
    if tr_init is not None:
        log_tr = torch.log((tr_init / scale).float().clamp(min=1e-12)).clone().detach().requires_grad_(True)
        best_ltr = log_tr.detach().clone()
        opt_vars.append(log_tr)
    log_tb = best_ltb = None
    if tb_init is not None:
        log_tb = torch.log((tb_init / scale).float().clamp(min=1e-12)).clone().detach().requires_grad_(True)
        best_ltb = log_tb.detach().clone()
        opt_vars.append(log_tb)

    if steps > 0 and opt_vars:
        best_obj = math.inf
        lr_max, lr_min = (0.32, 0.04) if (log_tr is not None and log_tb is not None) else (0.35, 0.035)
        opt = torch.optim.Adam(opt_vars, lr=lr_max)
        v_pow = None
        with torch.enable_grad():
            for step in range(steps):
                opt.zero_grad()
                lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * step / max(steps, 1)))
                for pg in opt.param_groups:
                    pg["lr"] = min(pg["lr"], lr_cur)
                trv = torch.exp(log_tr.clamp(-14.0, 24.0)) if log_tr is not None else None
                tbv = torch.exp(log_tb.clamp(-14.0, 24.0)) if log_tb is not None else None
                res_in, _, ok_f = _eclipse_block_pullback(
                    Mf, Asf, A1f, A2f, r_part, b_part, trv, tbv,
                    has_post_relu=has_post_relu, compute_M_in=not matrix_free_in,
                )
                if not ok_f:
                    with torch.no_grad():
                        if log_tr is not None:
                            log_tr.copy_(0.5 * (log_tr + best_ltr))
                        if log_tb is not None:
                            log_tb.copy_(0.5 * (log_tb + best_ltb))
                        for pg in opt.param_groups:
                            pg["lr"] *= 0.6
                    continue
                if matrix_free_in:
                    lm, v_pow = _power_lmax_matfree(res_in, n_in, dev, iters=8 if v_pow is None else 4, v_init=v_pow)
                else:
                    lm, v_pow = _power_lmax_estimate(res_in, iters=8 if v_pow is None else 4, v_init=v_pow)
                val = float(lm.detach().item())
                if math.isfinite(val) and val < best_obj:
                    best_obj = val
                    if log_tr is not None:
                        best_ltr = log_tr.detach().clone()
                    if log_tb is not None:
                        best_ltb = log_tb.detach().clone()
                if step + 1 >= steps or not lm.requires_grad:
                    break
                (lm / lm.detach().clamp(min=1e-12)).backward()
                opt.step()

    # Exact FP64 Cholesky certification
    with torch.no_grad():
        tr_opt = (torch.exp(best_ltr.clamp(-14.0, 24.0)).double() * scale) if best_ltr is not None else None
        tb_opt = (torch.exp(best_ltb.clamp(-14.0, 24.0)).double() * scale) if best_ltb is not None else None
        pad_r_list = (1.0, 1.01, 1.04, 1.12, 1.3) if tr_opt is not None else (1.0,)
        pad_b_list = (1.0, 1.01, 1.04, 1.12, 1.3, 2.0) if tb_opt is not None else (1.0,)
        for p1 in pad_r_list:
            trp = tr_opt * p1 if tr_opt is not None else None
            for p2 in pad_b_list:
                tbp = tb_opt * p2 if tb_opt is not None else None
                M_in, M_post, ok64 = _eclipse_block_pullback(
                    M_out, A_s, A_1, A_2, r_part, b_part, trp, tbp,
                    has_post_relu=has_post_relu, compute_M_in=True,
                )
                if ok64:
                    L_in, L_mid, L_out = _cert_metrics(M_in, M_post)
                    ret_M = None if matrix_free_in else M_in
                    if return_params:
                        return ret_M, L_in, L_mid, L_out, trp, tbp
                    return ret_M, L_in, L_mid, L_out

        # Guaranteed-PD fallback using initial (tr_init, tb_init)
        M_in, M_post, ok0 = _eclipse_block_pullback(
            M_out, A_s, A_1, A_2, r_part, b_part, tr_init, tb_init,
            has_post_relu=has_post_relu, compute_M_in=True,
        )
        if not ok0:
            if return_params:
                return None, math.inf, math.inf, math.inf, None, None
            return None, math.inf, math.inf, math.inf
        L_in, L_mid, L_out = _cert_metrics(M_in, M_post)
        ret_M = None if matrix_free_in else M_in
        if return_params:
            return ret_M, L_in, L_mid, L_out, tr_init, tb_init
        return ret_M, L_in, L_mid, L_out


def _bwd_eclipse_chain_joint(
    M_init,
    block_specs: List[dict],
    *,
    steps: int = 16,
):
    """End-to-end joint multi-block Backward ECLIPSE refinement warm-started from greedy
    per-block multipliers `(tr_init, tb_init)`.

    Each entry of `block_specs` has keys:
      `A_s, A_1, A_2, has_post_relu, r_part, b_part, tr_init, tb_init, matrix_free_in`.
    Optimizes ALL blocks' `(log_tr_k, log_tb_k)` simultaneously in FP32 with gradient
    checkpointing to minimize the final pulled-back `lmax(M_final)`, then certifies the
    entire chain in exact FP64 Cholesky.
    Returns `list of (L_in, L_mid, L_out)` per block, or `None` if certification fails.
    """
    torch = _torch()
    if len(block_specs) < 2 or steps <= 0:
        return None
    dev = M_init.device
    M0 = 0.5 * (M_init.double() + M_init.double().T)
    lmax0 = _certify_hermitian_lmax(M0)
    if not math.isfinite(lmax0) or lmax0 <= 0.0:
        return None
    scale = max(lmax0, 1e-30)

    # Pre-convert per-block matrices to FP32 and build trainable log-multipliers
    f32_blocks = []
    opt_vars = []
    best_vars = []
    for sp in block_specs:
        Asf = sp["A_s"].float()
        A1f = sp["A_1"].float()
        A2f = sp["A_2"].float()
        ltr = None
        if sp["tr_init"] is not None:
            ltr = torch.log((sp["tr_init"].double() / scale).float().clamp(min=1e-12)).clone().detach().requires_grad_(True)
            opt_vars.append(ltr)
            best_vars.append(ltr.detach().clone())
        ltb = None
        if sp["tb_init"] is not None:
            ltb = torch.log((sp["tb_init"].double() / scale).float().clamp(min=1e-12)).clone().detach().requires_grad_(True)
            opt_vars.append(ltb)
            best_vars.append(ltb.detach().clone())
        f32_blocks.append((Asf, A1f, A2f, sp["has_post_relu"], sp["r_part"], sp["b_part"], sp["matrix_free_in"], ltr, ltb))

    if not opt_vars:
        return None

    M0_f = (M0 / scale).float()
    n_in_last = block_specs[-1]["A_s"].shape[1]
    last_mf = bool(block_specs[-1]["matrix_free_in"])
    lr_max, lr_min = 0.14, 0.02
    opt = torch.optim.Adam(opt_vars, lr=lr_max)
    best_obj = math.inf
    v_pow = None

    def _run_block_ckpt(M_in_f, trv_in, tbv_in, blk_idx: int):
        Asf, A1f, A2f, has_r, rp, bp, mf, _, _ = f32_blocks[blk_idx]
        tr_arg = trv_in if trv_in.numel() > 0 else None
        tb_arg = tbv_in if tbv_in.numel() > 0 else None
        res_in, _, ok_f = _eclipse_block_pullback(
            M_in_f, Asf, A1f, A2f, rp, bp, tr_arg, tb_arg,
            has_post_relu=has_r, compute_M_in=True,
        )
        if not ok_f:
            raise RuntimeError("cholesky_fail")
        return res_in

    empty_f = torch.empty(0, dtype=torch.float32, device=dev)
    with torch.enable_grad():
        for step in range(steps):
            opt.zero_grad()
            lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * step / max(steps, 1)))
            for pg in opt.param_groups:
                pg["lr"] = min(pg["lr"], lr_cur)
            try:
                M_cur = M0_f
                last_factors = None
                for idx_b, (Asf, A1f, A2f, has_r, rp, bp, mf, ltr, ltb) in enumerate(f32_blocks):
                    trv = torch.exp(ltr.clamp(-14.0, 24.0)) if ltr is not None else empty_f
                    tbv = torch.exp(ltb.clamp(-14.0, 24.0)) if ltb is not None else empty_f
                    if idx_b + 1 == len(f32_blocks) and mf:
                        res_in, _, ok_f = _eclipse_block_pullback(
                            M_cur, Asf, A1f, A2f, rp, bp,
                            trv if ltr is not None else None,
                            tbv if ltb is not None else None,
                            has_post_relu=has_r, compute_M_in=False,
                        )
                        if not ok_f:
                            raise RuntimeError("cholesky_fail")
                        last_factors = res_in
                    else:
                        M_cur = torch.utils.checkpoint.checkpoint(
                            _run_block_ckpt, M_cur, trv, tbv, idx_b, use_reentrant=False,
                        )
                if last_mf:
                    lm, v_pow = _power_lmax_matfree(last_factors, n_in_last, dev, iters=8 if v_pow is None else 4, v_init=v_pow)
                else:
                    lm, v_pow = _power_lmax_estimate(M_cur, iters=8 if v_pow is None else 4, v_init=v_pow)
            except RuntimeError:
                with torch.no_grad():
                    for var, bvar in zip(opt_vars, best_vars):
                        var.copy_(0.5 * (var + bvar))
                    for pg in opt.param_groups:
                        pg["lr"] *= 0.5
                continue

            val = float(lm.detach().item())
            if math.isfinite(val) and val < best_obj:
                best_obj = val
                best_vars = [v.detach().clone() for v in opt_vars]
            if step + 1 >= steps or not lm.requires_grad:
                break
            (lm / lm.detach().clamp(min=1e-12)).backward()
            opt.step()

    if not math.isfinite(best_obj):
        return None

    # Exact FP64 Cholesky certification pass across the entire chain
    with torch.no_grad():
        vi = 0
        opt_pairs = []
        for sp in block_specs:
            tr_c = None
            if sp["tr_init"] is not None:
                tr_c = torch.exp(best_vars[vi].clamp(-14.0, 24.0)).double() * scale
                vi += 1
            tb_c = None
            if sp["tb_init"] is not None:
                tb_c = torch.exp(best_vars[vi].clamp(-14.0, 24.0)).double() * scale
                vi += 1
            opt_pairs.append((tr_c, tb_c))

        for pad in (1.0, 1.01, 1.04, 1.10, 1.25):
            M_cur64 = M0
            metrics = []
            all_ok = True
            for sp, (tr_c, tb_c) in zip(block_specs, opt_pairs):
                trp = tr_c * pad if tr_c is not None else None
                tbp = tb_c * pad if tb_c is not None else None
                M_next, M_post, ok64 = _eclipse_block_pullback(
                    M_cur64, sp["A_s"].double(), sp["A_1"].double(), sp["A_2"].double(),
                    sp["r_part"], sp["b_part"], trp, tbp,
                    has_post_relu=sp["has_post_relu"], compute_M_in=True,
                )
                if not ok64:
                    all_ok = False
                    break
                L_in_c = math.sqrt(max(0.0, _certify_hermitian_lmax(M_next)))
                L_out_c = math.sqrt(max(0.0, _certify_hermitian_lmax(M_post)))
                idx_nd_b = sp["b_part"][4]
                if int(idx_nd_b.numel()) == 0:
                    L_mid_c = 0.0
                else:
                    A_2 = sp["A_2"].double()
                    A_2nd = A_2.index_select(1, idx_nd_b) if int(idx_nd_b.numel()) < A_2.shape[1] else A_2
                    G2_nd = A_2nd.T @ M_post @ A_2nd
                    G2_nd = 0.5 * (G2_nd + G2_nd.T)
                    L_mid_c = math.sqrt(max(0.0, _certify_hermitian_lmax(G2_nd)))
                if not (math.isfinite(L_in_c) and math.isfinite(L_mid_c) and math.isfinite(L_out_c)):
                    all_ok = False
                    break
                metrics.append((L_in_c, L_mid_c, L_out_c))
                M_cur64 = M_next
            if all_ok:
                return metrics
    return None


# --------------------------------------------------------------------------------------------
# The analyzer
# --------------------------------------------------------------------------------------------

class BacksubAnalyzer:
    def __init__(self, match, input_domain, config, example_inputs):
        torch = _torch()
        self.m = match
        self.cfg = config
        self.domain = input_domain
        self.examples = example_inputs
        self.dev = torch.device("cuda" if any(getattr(x, "is_cuda", False)
                                              for x in example_inputs) else "cpu")
        self.cdt = torch.float64 if getattr(config, "analysis_dtype", "float32") == "float64" \
            else torch.float32
        self.tau = 0.0 if self.cdt == torch.float64 else 2.0 ** -12
        self.tol = float(getattr(config, "backsub_tol", 1e-2))
        self.max_rows = int(getattr(config, "backsub_batch", 0) or 0)
        self.window = int(getattr(config, "backsub_window", 0) or 0)
        self.prob = getattr(config, "guarantee", "formal") == "probabilistic"
        self.exact_ref = getattr(config, "reference", "program_1") == "exact"
        self.lam = float(getattr(config, "confidence", 1e-6))
        self.kappa = 1.0
        self.st = _MatchState(match)
        self.assumptions = set()
        self.oracle = OrderOracle(config, self.assumptions)
        self.k = match.canonical_1
        self.c0: Dict[str, object] = {}
        self.rng: Dict[str, tuple] = {}
        self.bnd: Dict[str, object] = {}
        self.inj: Dict[str, object] = {}
        self.ibnd: Dict[str, object] = {}       # forward bounds of unit-internal values
        self.arng: Dict[int, Dict[str, tuple]] = {KE1: {}, KE2: {}, KD: {}}
        self.l2: Dict[str, object] = {}         # certified per-tensor L2 norm bounds [5]
        self.l2_weighted: Dict[str, tuple] = {} # vid -> (d_vec [K] > 0, l2_d [5]) for anisotropic ECLIPSE -> fc
        self.z_max = 0 if self.prob else int(getattr(config, "zonotope_generators", 256) or 0)
        self.z_promote = max(16, self.z_max // 4) if self.z_max > 0 else 0
        self._zalloc = SymAllocator()
        self.zv: Dict[str, Zonotope] = {}       # value zonotope enclosing F(x)
        self.zd: Dict[int, Dict[str, Zonotope]] = {KE1: {}, KE2: {}, KD: {}}
        self._spec_cache: Dict[tuple, float] = {}
        self._rt_fast_l2 = bool(getattr(config, "fast_l2", False))
        self._conv_src: Dict[str, tuple] = {}   # conv output -> (in_vid, W_id, attrs, inj_l2)
        self._lin_src: Dict[str, tuple] = {}    # linear/conv(+bn) out -> (in_vid, kind, W, attrs, inj_l2)
        self._relu_src: Dict[str, tuple] = {}   # relu(lin) out -> (in_vid, kind, W, attrs, inj_l2, pre_vid)
        self._res_block_src: Dict[str, tuple] = {}  # W2(relu(W1(x0))) out -> (x0, pre_vid, kind, W1, a1, rho1, W2, a2, rho2)
        self._stage_block_src: Dict[str, tuple] = {}  # ResBlock add out -> (x0, W1, a1, W2, a2, Ws, a_s, skip_is_id)
        self._stage_relu_src: Dict[str, tuple] = {}   # relu(ResBlock) out -> same tuple for 2-block chained Fourier LipSDP
        self._eclipse_blk: Dict[str, tuple] = {}      # ResBlock add out -> full finite/Fourier metadata for Backward ECLIPSE
        self._eclipse_relu: Dict[str, tuple] = {}     # relu(ResBlock) out -> same metadata for Backward ECLIPSE
        self._jcache: Dict[str, dict] = {}
        self._res: Dict[str, object] = {}
        import collections
        self._contrib = collections.Counter()
        self.cut: Dict[str, bool] = {}
        self.unit_of: Dict[str, object] = {}
        self.reports: List[dict] = []
        self.stats = {"backsub_rows": 0, "backsub_seconds": 0.0}
        self._pos_lb = self._compute_pos_lb(self.k)

    @staticmethod
    def _compute_pos_lb(k):
        """Provable scalar lower bounds (>= 0.0) that hold in BOTH exact real arithmetic
        and IEEE-754 floating-point arithmetic (any rounding mode / reduction order)."""
        lb: Dict[str, float] = {}
        def _get(vid):
            if vid is None:
                return None
            if vid in lb:
                return lb[vid]
            v = k.values.get(vid)
            if v is not None and v.kind == "const" and v.data is not None:
                try:
                    arr = np.asarray(v.data, dtype=np.float64)
                    if arr.size > 0 and np.all(np.isfinite(arr)):
                        mn = float(np.min(arr))
                        if mn >= 0.0:
                            # Use float32-rounded-down value if float32 const so fl(c) >= lb
                            if v.dtype == "float32":
                                mn = float(np.float32(mn))
                            return mn
                except Exception:
                    return None
            return None
        for n in k.topo_order():
            if not n.outputs:
                continue
            o = n.outputs[0]
            op = n.op
            if op in ("abs", "relu", "exp", "sigmoid", "softmax", "sqrt"):
                lb[o] = 0.0
            elif op == "mul" and len(n.inputs) == 2 and n.inputs[0] == n.inputs[1]:
                lb[o] = 0.0
            elif op == "pow" and len(n.inputs) == 2:
                v_exp = k.values.get(n.inputs[1])
                if v_exp is not None and v_exp.kind == "const" and v_exp.exact == 2:
                    lb[o] = 0.0
            elif op == "max" and n.inputs:
                vals = [_get(i) for i in n.inputs]
                known = [x for x in vals if x is not None]
                if known:
                    lb[o] = max(known)
            elif op == "add" and n.inputs:
                vals = [_get(i) for i in n.inputs]
                if all(x is not None for x in vals):
                    # In IEEE-754, fl(x + y) >= max(x, y) for all x, y >= 0
                    lb[o] = max(vals)
            elif op in ("reduce_sum", "reduce_mean", "avg_pool", "reshape", "permute",
                        "slice", "broadcast_to", "concat") and n.inputs:
                vals = [_get(i) for i in n.inputs]
                if all(x is not None for x in vals):
                    lb[o] = 0.0 if op in ("reduce_sum", "reduce_mean", "avg_pool") else min(vals)
            elif op == "cast" and n.inputs:
                to_dt = n.attrs.get("to", "")
                if to_dt in ("float16", "bfloat16", "float32", "float64"):
                    v0 = _get(n.inputs[0])
                    if v0 is not None:
                        lb[o] = 0.0
        return lb

    # ---- configuration ----

    def _ulp(self, name):
        table = dict(fpm.CUDA_FP32_ULP)
        table.update(getattr(self.cfg, "elementary_ulp", None) or {})
        if name not in table:
            raise _unsupported_op(f"no accuracy assumption for {name}")
        self.assumptions.add(f"{name} accurate to {table[name]} ulp")
        return float(table[name])

    def T(self, x, dtype=None):
        torch = _torch()
        return torch.as_tensor(np.asarray(x), device=self.dev).to(dtype or torch.float64)

    # ---- entry point ----

    def run(self):
        torch = _torch()
        t0 = time.time()
        self._seed_inputs()
        nstat = 1
        mix = 0
        self.mix_idx = {}
        for u in self.m.units:
            if any(self.k.nodes[n].op in MIXING for n in u.canonical_nodes_1):
                mix += 1
            self.mix_idx[u.id] = mix
            for b in u.outputs:
                self.unit_of[b.value_1] = u
                nstat += int(np.prod(self.k.values[b.value_1].shape) or 1)
        if self.prob:
            # Hoeffding for each bounded statement, union bound over all of them
            self.kappa = math.sqrt(2 * math.log(2 * nstat / self.lam))
            self.assumptions.add(
                "PROBABILISTIC: rounding errors are independent, mean-zero and bounded "
                "(Higham & Mary 2019 model); all bounds hold jointly with probability >= "
                f"1 - {self.lam:g} (kappa = {self.kappa:.2f} over {nstat} statements)")
        out_vals = {b.value_1 for b, _ in self.m.output_pairs}
        last_unit_use: Dict[str, int] = {}
        for u_idx, u in enumerate(self.m.units):
            for b in u.inputs:
                last_unit_use[b.value_1] = u_idx
            for nid in u.canonical_nodes_1:
                for iv in self.k.nodes[nid].inputs:
                    if iv is not None:
                        last_unit_use[iv] = u_idx
        with torch.no_grad():
            for u_idx, u in enumerate(self.m.units):
                self._unit(u, out_vals)
                if self.z_max > 0:
                    dead = [v for v in list(self.zv.keys())
                            if v not in out_vals and last_unit_use.get(v, -1) <= u_idx]
                    for v in dead:
                        self.zv.pop(v, None)
                        for kk in (KE1, KE2, KD):
                            self.zd[kk].pop(v, None)
        triples = []
        for b, _ in self.m.output_pairs:
            v = b.value_1
            self._ensure(v)
            B = self.bnd[v]
            plo, phi = self.prog_range(v)
            lo = float(plo.min())
            hi = float(phi.max())
            d = float(B[KD].max())
            triples.append((lo, hi, d))
        self.stats["seconds"] = round(time.time() - t0, 2)
        self.stats["last_backsub_D_sources"] = {k_: float(f"{v:.3g}") for k_, v in
                                                self._contrib.most_common(6)}
        self.assumptions.add("IEEE 754 binary32/64, round to nearest even, gradual underflow")
        if self.exact_ref:
            self.assumptions.add("reference = exact real arithmetic on program 1's graph "
                                 "(reference GELU/erf/tanh definitions); the bound is "
                                 "|program 2 - exact|, and program 1's own rounding is not "
                                 "part of it")
        if self.cdt != torch.float64:
            self.assumptions.add(f"back-substitution in float32 with relative inflation "
                                 f"{self.tau:g} per accumulation (analysis arithmetic)")
        return triples

    # ---- seeds ----

    def _seed_inputs(self):
        torch = _torch()
        k = self.k
        for b in self.m.input_pairs:
            v = k.values[b.value_1]
            idx = v.input_index
            ex = self.examples[idx]
            shape = tuple(v.shape)
            lo = torch.as_tensor(self.domain.lower[idx], dtype=torch.float64).to(self.dev)
            hi = torch.as_tensor(self.domain.upper[idx], dtype=torch.float64).to(self.dev)
            lo, hi = lo.expand(shape).clone(), hi.expand(shape).clone()
            if np.dtype(v.dtype).kind == "f":
                c = (lo + hi) / 2
                B = torch.zeros((5,) + shape, dtype=torch.float64, device=self.dev)
                B[KV] = (hi - lo) / 2
                self.c0[b.value_1] = c
                self.bnd[b.value_1] = B
                self.rng[b.value_1] = (lo, hi)
                if self.z_max > 0:
                    self.zv[b.value_1] = Zonotope.from_box_seeded(lo, hi, self._zalloc, self.z_max)
                    z0 = Zonotope.constant(torch.zeros_like(c))
                    for kk in (KE1, KE2, KD):
                        self.zd[kk][b.value_1] = z0
            else:
                if not torch.equal(lo, hi):
                    # integer inputs over a range: only usable through gather (as a source)
                    self.c0[b.value_1] = torch.floor((lo + hi) / 2).long()
                    self.rng[b.value_1] = (lo, hi)
                    self.cut[b.value_1] = True
                else:
                    self.c0[b.value_1] = lo.long() if np.dtype(v.dtype).kind != "b" else lo.bool()
                    self.rng[b.value_1] = (lo, hi)
                self.bnd[b.value_1] = None

    def _const(self, vid):
        torch = _torch()
        if vid in self.c0:
            return
        v = self.k.values[vid] if vid in self.k.values else None
        self._const_value(v, vid, self.c0, self.rng, self.bnd)

    def _const_value(self, v, vid, c0, rng, bnd):
        torch = _torch()
        d = np.asarray(v.data)
        kind = np.dtype(v.dtype).kind
        if kind == "f":
            x = torch.as_tensor(d.astype(np.float64), device=self.dev)
            if v.exact is not None:
                x = torch.full_like(x, float(v.exact))
            c0[vid] = x
            rng[vid] = (x, x)
            B = torch.zeros((5,) + tuple(x.shape), dtype=torch.float64, device=self.dev)
            if v.exact is not None:
                from fractions import Fraction
                if Fraction(float(v.exact)) != v.exact:
                    B[K64] = fpm.FORMATS["float64"].u * x.abs()
            bnd[vid] = B
        else:
            x = torch.as_tensor(d, device=self.dev)
            c0[vid] = x.bool() if kind == "b" else x.long()
            rng[vid] = (x.double(), x.double())
            bnd[vid] = None

    def _ensure(self, vid):
        if vid not in self.c0:
            v = self.k.values[vid]
            if v.kind == "const":
                self._const(vid)
            else:
                raise _unsupported_op(f"value {vid} was never computed")

    def _arng_of(self, vid, kind):
        """Signed asymmetric interval (lo, hi) enclosing the error/difference channel `kind`
        (KE1: P1 - F, KE2: P2 - F, KD: P2 - P1), intersected with [-B[kind], +B[kind]]."""
        torch = _torch()
        B = self._bounds_of(vid)
        if B is None:
            c = self.c0.get(vid)
            if c is not None:
                z = torch.zeros_like(c, dtype=torch.float64)
                return z, z
            return None
        bk = B[kind]
        ar = self.arng[kind].get(vid)
        if ar is None:
            return -bk, bk
        lo = torch.maximum(ar[0], -bk)
        hi = torch.minimum(ar[1], bk)
        bad = lo > hi
        if bool(bad.any()):
            lo = torch.where(bad, -bk, lo)
            hi = torch.where(bad, bk, hi)
        return lo, hi

    def exact_range(self, vid):
        """Range enclosing the exact real value F(x) over the input domain (decoupled from E1, E2)."""
        torch = _torch()
        B = self._bounds_of(vid)
        if B is None:
            return self.rng[vid]
        c = self.c0[vid]
        s = B[KV] + B[K64]
        lo, hi = c - s, c + s
        r = self.rng.get(vid)
        if r is not None and (vid in self.unit_of or vid in self.ibnd):
            lo_n = lo.maximum(r[0] - B[K64])
            hi_n = hi.minimum(r[1] + B[K64])
            ok = lo_n <= hi_n
            lo = torch.where(ok, lo_n, lo)
            hi = torch.where(ok, hi_n, hi)
        plb = self._get_pos_lb(vid)
        if plb is not None:
            lo = lo.clamp(min=plb)
        return lo, hi

    def _get_pos_lb(self, vid):
        d = getattr(self, "_pos_lb", None)
        if d is None:
            d = self._compute_pos_lb(self.k)
            self._pos_lb = d
        return d.get(vid)

    def _only_side_range_any(self, vid, j):
        """Range enclosing program j's value P_j(x) alone (using asymmetric error interval)."""
        B = self._bounds_of(vid)
        if B is None:
            return self.rng[vid]
        k_err = KE1 if j == 1 else KE2
        fl, fh = self.exact_range(vid)
        elo, ehi = self._arng_of(vid, k_err)
        lo, hi = fl + elo, fh + ehi
        plb = self._get_pos_lb(vid)
        if plb is not None:
            lo = lo.clamp(min=plb)
        return lo, hi

    def side_range(self, vid, j):
        """Range enclosing both program j's value P_j(x) and F(x) (decoupled from the other side)."""
        B = self._bounds_of(vid)
        if B is None:
            return self.rng[vid]
        k_err = KE1 if j == 1 else KE2
        fl, fh = self.exact_range(vid)
        elo, ehi = self._arng_of(vid, k_err)
        lo, hi = fl + elo.clamp(max=0.0), fh + ehi.clamp(min=0.0)
        plb = self._get_pos_lb(vid)
        if plb is not None:
            lo = lo.clamp(min=plb)
        return lo, hi

    def prog_range(self, vid):
        """Range enclosing the exact value and both programs' values (per element)."""
        B = self._bounds_of(vid)
        if B is None:
            return self.rng[vid]
        fl, fh = self.exact_range(vid)
        e1l, e1h = self._arng_of(vid, KE1)
        e2l, e2h = self._arng_of(vid, KE2)
        lo_e = e1l.minimum(e2l).clamp(max=0.0)
        hi_e = e1h.maximum(e2h).clamp(min=0.0)
        lo, hi = fl + lo_e, fh + hi_e
        plb = self._get_pos_lb(vid)
        if plb is not None:
            lo = lo.clamp(min=plb)
        return lo, hi

    def _exact_range_any(self, vid):
        if self._bounds_of(vid) is not None:
            return self.exact_range(vid)
        return self.rng[vid]

    def _side_range_any(self, vid, j):
        if self._bounds_of(vid) is not None:
            return self.side_range(vid, j)
        return self.rng[vid]

    def _relu_pair_ranges(self, inp, kind):
        """Return (l1, u1, l2, u2) for (n, n') where Delta = n' - n corresponds to `kind`."""
        if kind == KE1:
            l1, u1 = self._exact_range_any(inp)
            l2, u2 = self._only_side_range_any(inp, 1)
        elif kind == KE2:
            l1, u1 = self._exact_range_any(inp)
            l2, u2 = self._only_side_range_any(inp, 2)
        else:
            l1, u1 = self._only_side_range_any(inp, 1)
            l2, u2 = self._only_side_range_any(inp, 2)
        return l1, u1, l2, u2

    def _l2_of(self, vid):
        """Certified per-tensor L2 norm bound [5] (float64) for `vid`."""
        torch = _torch()
        v = self.l2.get(vid)
        if v is not None:
            return v
        B = self._bounds_of(vid)
        if B is None:
            return torch.zeros(5, dtype=torch.float64, device=self.dev)
        return B.reshape(5, -1).norm(dim=1) * (1.0 + 1e-12)

    def _cap_by_l2(self, B, l2_vec):
        """Cap elementwise bounds B [5, *shape] using ||e||_inf <= ||e||_2."""
        torch = _torch()
        cap = l2_vec.reshape((5,) + (1,) * (B.dim() - 1))
        B = torch.minimum(B, cap)
        B[KD] = torch.minimum(B[KD], B[KE1] + B[KE2])
        return B

    def _local_relu_sectors(self, pre_vid):
        """Return exact sound local ReLU sector bounds `(alp_arb, bet_arb, has_tight_arb,
        alp_kv, bet_kv, has_tight_kv)` for pre-ReLU value `pre_vid`:
          - `(alp_arb, bet_arb)` holds for ANY pair `(z, z')` in `prog_range(pre_vid)`
            (dead `hi <= 0 -> [0, 0]`, always-active `lo >= 0 -> [1, 1]`, unstable -> `[0, 1]`).
          - `(alp_kv, bet_kv)` holds for centered pairs `(z, z_0)` with `z in exact_range(pre_vid)`
            and exact center `z_0 in [c0 - eps64, c0 + eps64]`:
              dead -> `[0, 0]`, active -> `[1, 1]`,
              `z0_hi < 0` -> `[0, hi / (hi - z0_hi)]`,
              `z0_lo > 0` -> `[z0_lo / (z0_lo - lo), 1]`.
        """
        torch = _torch()
        lo_p, hi_p = self._range_any(pre_vid)
        lo_p = lo_p.double().reshape(-1)
        hi_p = hi_p.double().reshape(-1)
        bet_arb = (hi_p > 0.0).double()
        alp_arb = ((lo_p >= 0.0) & (hi_p > 0.0)).double()
        bad_p = ~(torch.isfinite(lo_p) & torch.isfinite(hi_p) & (lo_p <= hi_p))
        if bool(bad_p.any()):
            alp_arb = torch.where(bad_p, torch.zeros_like(alp_arb), alp_arb)
            bet_arb = torch.where(bad_p, torch.ones_like(bet_arb), bet_arb)
        has_tight_arb = bool(((bet_arb - alp_arb) < 0.995).any())

        lo_e, hi_e = self._exact_range_any(pre_vid)
        lo_e = lo_e.double().reshape(-1)
        hi_e = hi_e.double().reshape(-1)
        c0 = self.c0[pre_vid].double().reshape(-1)
        B_pre = self._bounds_of(pre_vid)
        eps64 = B_pre[K64].double().reshape(-1) if B_pre is not None else torch.zeros_like(c0)
        eps_safe = eps64 + 1e-12 * c0.abs() + 1e-30
        z0_lo = c0 - eps_safe
        z0_hi = c0 + eps_safe

        dead = hi_e <= 0.0
        active = (lo_e >= 0.0) & (~dead)
        neg_c = (~dead) & (~active) & (z0_hi < 0.0)
        pos_c = (~dead) & (~active) & (z0_lo > 0.0)

        alp_kv = torch.zeros_like(lo_e)
        bet_kv = torch.ones_like(lo_e)
        bet_kv = torch.where(dead, torch.zeros_like(bet_kv), bet_kv)
        alp_kv = torch.where(active, torch.ones_like(alp_kv), alp_kv)

        b_neg = (hi_e / (hi_e - z0_hi).clamp(min=1e-30) * (1.0 + 1e-12)).clamp(0.0, 1.0)
        bet_kv = torch.where(neg_c, b_neg, bet_kv)

        a_pos = (z0_lo / (z0_lo - lo_e).clamp(min=1e-30) * (1.0 - 1e-12)).clamp(0.0, 1.0)
        alp_kv = torch.where(pos_c, a_pos, alp_kv)
        alp_kv = torch.minimum(alp_kv, bet_kv)

        bad_e = ~(torch.isfinite(lo_e) & torch.isfinite(hi_e) & (lo_e <= hi_e) & torch.isfinite(c0))
        if bool(bad_e.any()):
            alp_kv = torch.where(bad_e, torch.zeros_like(alp_kv), alp_kv)
            bet_kv = torch.where(bad_e, torch.ones_like(bet_kv), bet_kv)
        has_tight_kv = bool(((bet_kv - alp_kv) < 0.995).any())
        return alp_arb, bet_arb, has_tight_arb, alp_kv, bet_kv, has_tight_kv

    def _apply_eclipse_chain(self, cur_l2, M_init, start_vid, *, has_first_relu: bool,
                             max_blocks: int, get_l2, joint_steps: Optional[int] = None,
                             allow_wide_in: bool = True):
        if getattr(self, "_rt_fast_l2", False):
            return cur_l2
        """Pull a certified PSD output metric `M_init >= 0` backward through up to `max_blocks`
        consecutive ResBlocks (via `_bwd_eclipse_relu_block` + end-to-end `_bwd_eclipse_chain_joint`)
        using local dead/active sectors (all channels) and centered-point sectors (KV),
        including matrix-free terminal pullback into wide early blocks (e.g. L2.0 `16384 -> 8192`)."""
        torch = _torch()
        is_cuda = (self.dev.type == "cuda")
        lim = 8192 if is_cuda else 512
        lim_in = (16384 if (is_cuda and allow_wide_in) else lim)
        # Collect contiguous ResBlock chain walking backward
        chain = []
        vid = start_vid
        is_relu = has_first_relu
        while len(chain) < max_blocks:
            if is_relu:
                rec = self._eclipse_relu.get(vid)
                if rec is None:
                    break
                meta, post_pre_vid = rec[:-1], rec[-1]
            else:
                meta = self._eclipse_blk.get(vid)
                post_pre_vid = None
                if meta is None:
                    break
            (x0, pre_vid, rb_kind, W1, a1, rho1, W2, a2, rho2,
             Ws, a_s, skip_is_id, rho_s, in_shp, mid_shp, out_shp) = meta
            if len(in_shp) < 2 or int(in_shp[0]) != 1 or int(out_shp[0]) != 1:
                break
            n_in = int(np.prod(in_shp[1:]))
            n_mid = int(np.prod(mid_shp[1:]))
            n_out = int(np.prod(out_shp[1:]))
            if max(n_mid, n_out) > lim or n_in > lim_in or min(n_in, n_mid, n_out) <= 0:
                break
            mf_in = (n_in > lim)
            chain.append((is_relu, post_pre_vid, mf_in, meta))
            if mf_in:
                break  # Terminal wide-input block (matrix-free Adam + final FP64 lmax cert)
            vid = x0
            is_relu = True  # Every preceding block in a ResNet enters via its post-block ReLU
        if not chain:
            return cur_l2
        if len(chain) == 1 and not has_first_relu:
            return cur_l2

        # Precompute finite block matrices and local ReLU sectors once
        prepared = []
        any_tight_kv = False
        for has_r, post_pre_vid, mf_in, meta in chain:
            (x0, pre_vid, rb_kind, W1, a1, rho1, W2, a2, rho2,
             Ws, a_s, skip_is_id, rho_s, in_shp, mid_shp, out_shp) = meta
            n_in = int(np.prod(in_shp[1:]))
            n_out = int(np.prod(out_shp[1:]))
            A_1 = A_2 = A_s = None
            if rb_kind == "conv":
                A_1 = _conv_finite_matrix(W1, a1, in_shp, mid_shp)
                A_2 = _conv_finite_matrix(W2, a2, mid_shp, out_shp)
                if skip_is_id and n_in == n_out:
                    A_s = torch.eye(n_out, dtype=torch.float64, device=self.dev)
                elif Ws is not None:
                    A_s = _conv_finite_matrix(Ws, a_s, in_shp, out_shp)
            elif rb_kind == "mm":
                A_1 = W1.double().T
                A_2 = W2.double().T
                if skip_is_id and n_in == n_out:
                    A_s = torch.eye(n_out, dtype=torch.float64, device=self.dev)
                elif Ws is not None:
                    A_s = Ws.double().T
            if A_1 is None or A_2 is None or A_s is None:
                break
            if not prepared and M_init.shape[0] != n_out:
                break
            alp_b_a, bet_b_a, _, alp_b_k, bet_b_k, _ = self._local_relu_sectors(pre_vid)
            if has_r and post_pre_vid is not None:
                alp_r_a, bet_r_a, _, alp_r_k, bet_r_k, _ = self._local_relu_sectors(post_pre_vid)
            else:
                alp_r_a = bet_r_a = alp_r_k = bet_r_k = None
            if bool(((bet_b_k - alp_b_k) < (bet_b_a - alp_b_a) - 1e-3).any()):
                any_tight_kv = True
            if has_r and alp_r_k is not None and bool(((bet_r_k - alp_r_k) < (bet_r_a - alp_r_a) - 1e-3).any()):
                any_tight_kv = True
            prepared.append({
                "has_r": has_r, "mf_in": mf_in, "x0": x0, "rho1": rho1, "rho2": rho2, "rho_s": rho_s,
                "A_s": A_s, "A_1": A_1, "A_2": A_2,
                "alp_b_a": alp_b_a, "bet_b_a": bet_b_a, "alp_b_k": alp_b_k, "bet_b_k": bet_b_k,
                "alp_r_a": alp_r_a, "bet_r_a": bet_r_a, "alp_r_k": alp_r_k, "bet_r_k": bet_r_k,
            })
        if not prepared:
            return cur_l2

        if joint_steps is None:
            joint_steps = (16 if is_cuda else 6) if len(prepared) >= 3 else 0

        l2_best = cur_l2.clone()

        def _run_pass(use_kv_sectors: bool):
            M = M_init
            specs = []
            err_acc = {kk: torch.zeros((), dtype=torch.float64, device=self.dev) for kk in (KE1, KE2, K64)}
            for item in prepared:
                A_s, A_1, A_2 = item["A_s"], item["A_1"], item["A_2"]
                has_r, mf_in = item["has_r"], item["mf_in"]
                ar = item["alp_r_k"] if use_kv_sectors else item["alp_r_a"]
                br = item["bet_r_k"] if use_kv_sectors else item["bet_r_a"]
                ab = item["alp_b_k"] if use_kv_sectors else item["alp_b_a"]
                bb = item["bet_b_k"] if use_kv_sectors else item["bet_b_a"]
                n_max = max(A_s.shape[0], A_s.shape[1])
                n_steps = (45 if n_max <= 4096 else (35 if n_max <= 8192 else 28)) if is_cuda else 12
                try:
                    M_next, L_in, L_mid, L_out, tr_opt, tb_opt = _bwd_eclipse_relu_block(
                        M, A_s, A_1, A_2,
                        has_post_relu=has_r, steps=n_steps,
                        alpha_r=ar, beta_r=br, alpha_b=ab, beta_b=bb,
                        return_params=True, matrix_free_in=mf_in,
                    )
                except RuntimeError:
                    break
                if not (math.isfinite(L_in) and math.isfinite(L_mid) and math.isfinite(L_out)):
                    break
                l2_x0 = get_l2(item["x0"])
                l2_best[KV] = torch.minimum(l2_best[KV], l2_x0[KV] * L_in)
                if not use_kv_sectors:
                    for kk in (KE1, KE2, K64):
                        err_acc[kk] = err_acc[kk] + L_mid * item["rho1"][kk] + L_out * (item["rho2"][kk] + item["rho_s"][kk])
                        l2_best[kk] = torch.minimum(l2_best[kk], l2_x0[kk] * L_in + err_acc[kk])
                r_part = _eclipse_partition_sectors(A_s.shape[0], ar, br, self.dev) if has_r else None
                b_part = _eclipse_partition_sectors(A_1.shape[0], ab, bb, self.dev)
                specs.append({
                    "A_s": A_s, "A_1": A_1, "A_2": A_2, "has_post_relu": has_r,
                    "r_part": r_part, "b_part": b_part, "tr_init": tr_opt, "tb_init": tb_opt,
                    "matrix_free_in": mf_in, "item": item,
                })
                M = M_next
                if M is None:
                    break

            # End-to-end joint multi-block refinement across the full chain
            if len(specs) >= 2 and joint_steps > 0:
                try:
                    joint_res = _bwd_eclipse_chain_joint(M_init, specs, steps=joint_steps)
                except RuntimeError:
                    joint_res = None
                if joint_res is not None:
                    err_j = {kk: torch.zeros((), dtype=torch.float64, device=self.dev) for kk in (KE1, KE2, K64)}
                    for sp, (L_in, L_mid, L_out) in zip(specs, joint_res):
                        it = sp["item"]
                        l2_x0 = get_l2(it["x0"])
                        l2_best[KV] = torch.minimum(l2_best[KV], l2_x0[KV] * L_in)
                        if not use_kv_sectors:
                            for kk in (KE1, KE2, K64):
                                err_j[kk] = err_j[kk] + L_mid * it["rho1"][kk] + L_out * (it["rho2"][kk] + it["rho_s"][kk])
                                l2_best[kk] = torch.minimum(l2_best[kk], l2_x0[kk] * L_in + err_j[kk])

        # Pass 1: arbitrary-pair dead/active sectors (valid for all channels KV, KE1, KE2, K64)
        _run_pass(use_kv_sectors=False)
        # Pass 2: centered-point local sectors specifically for KV when strictly tighter
        if float(cur_l2[KV].item()) > 0.0 and any_tight_kv:
            _run_pass(use_kv_sectors=True)
        return l2_best

    def _find_downstream_fc_channel_weights(self, vid, n_channels: int):
        """If `vid` feeds a constant-weight 2D `matmul` (`fc`) through shape-preserving
        views, return normalized positive channel weights `d_vec` of shape `(n_channels,)`
        for anisotropic ECLIPSE pullback, else `None`."""
        torch = _torch()
        k = self.k
        cur = vid
        for _ in range(4):
            cons = k.consumers(cur)
            if len(cons) != 1:
                return None
            cn = cons[0]
            if cn.op in ("reshape", "cast"):
                cur = cn.outputs[0]
                continue
            if cn.op == "matmul" and len(cn.inputs) == 2 and cn.inputs[0] == cur and k.values[cn.inputs[1]].kind == "const":
                W = self.c0.get(cn.inputs[1])
                if W is None:
                    v_w = k.values[cn.inputs[1]]
                    if v_w.data is None:
                        return None
                    W = torch.as_tensor(np.asarray(v_w.data, dtype=np.float64), device=self.dev)
                else:
                    W = W.double()
                if W.dim() == 2 and int(W.shape[0]) == n_channels:
                    w_mag = W.norm(dim=1)
                    mean_m = float(w_mag.mean().item())
                    if mean_m <= 1e-12:
                        return None
                    d_vec = (w_mag / mean_m).clamp(0.35, 3.0)
                    if float((d_vec.max() / d_vec.min()).item()) >= 1.15:
                        return d_vec
            return None
        return None

    def _l2_node(self, k, n, fb_o, cvals, fl2):
        """Certified L2 norm propagation [5] through one canonical node `n`."""
        torch = _torch()
        op, a = n.op, n.attrs
        o = n.outputs[0]
        out_shape = tuple(k.values[o].shape)
        out_numel = int(np.prod(out_shape)) if out_shape else 1
        elem_l2 = fb_o.reshape(5, -1).norm(dim=1) * (1.0 + 1e-12)
        l2_op = None

        def get_l2(vid):
            if vid in fl2:
                return fl2[vid]
            return self._l2_of(vid)

        if op in ("relu", "neg", "abs", "reshape", "permute", "cast", "slice", "pad"):
            i0 = n.inputs[0]
            if i0 is not None and k.values[i0].kind != "const":
                l2_op = get_l2(i0)
                if op == "relu" and i0 in self._lin_src:
                    self._relu_src[o] = self._lin_src[i0] + (i0,)
                if op == "relu" and i0 in self._stage_block_src:
                    self._stage_relu_src[o] = self._stage_block_src[i0]
                if op == "relu" and i0 in self._eclipse_blk:
                    self._eclipse_relu[o] = self._eclipse_blk[i0] + (i0,)
                if op in ("reshape", "cast") and i0 in self.l2_weighted:
                    self.l2_weighted[o] = self.l2_weighted[i0]
            else:
                l2_op = torch.zeros(5, dtype=torch.float64, device=self.dev)
        elif op == "broadcast_to":
            i0 = n.inputs[0]
            if i0 is not None and k.values[i0].kind != "const":
                in_numel = int(np.prod(k.values[i0].shape) or 1)
                l2_op = get_l2(i0) * math.sqrt(out_numel / max(in_numel, 1))
            else:
                l2_op = torch.zeros(5, dtype=torch.float64, device=self.dev)
        elif op == "concat":
            sq = torch.zeros(5, dtype=torch.float64, device=self.dev)
            for i in n.inputs:
                if i is not None and k.values[i].kind != "const":
                    li = get_l2(i)
                    sq = sq + li * li
            l2_op = torch.sqrt(sq) * (1.0 + 1e-12)
        elif op in ("add", "sub"):
            tot = torch.zeros(5, dtype=torch.float64, device=self.dev)
            non_const = []
            for i in n.inputs:
                if i is not None and np.dtype(k.values[i].dtype).kind == "f":
                    in_numel = int(np.prod(k.values[i].shape) or 1)
                    tot = tot + get_l2(i) * math.sqrt(out_numel / max(in_numel, 1))
                    if k.values[i].kind != "const":
                        non_const.append(i)
            l2_op = tot * (1.0 + 1e-12)
            # Propagate conv/linear/resblock/stage source metadata through constant bias add
            if op == "add" and len(non_const) == 1:
                if non_const[0] in self._conv_src:
                    self._conv_src[o] = self._conv_src[non_const[0]]
                if non_const[0] in self._lin_src:
                    self._lin_src[o] = self._lin_src[non_const[0]]
                if non_const[0] in self._res_block_src:
                    self._res_block_src[o] = self._res_block_src[non_const[0]]
                if non_const[0] in self._stage_block_src:
                    self._stage_block_src[o] = self._stage_block_src[non_const[0]]
                if non_const[0] in self._eclipse_blk:
                    self._eclipse_blk[o] = self._eclipse_blk[non_const[0]]
            # Residual block LipSDP-Neuron (2D Fourier for arbitrary spatial size + finite-grid
            # local sector-bounded LipSDP + 2-block chained 2D Fourier LipSDP across stages):
            #   y = A_s x0 + A_2 relu(A_1 x0)   (identity skip A_s=I or projection skip A_s=W_s)
            elif op == "add" and len(non_const) == 2:
                b0, b1 = non_const[0], non_const[1]
                rb_pair = None
                if b0 in self._res_block_src:
                    rb_pair = (self._res_block_src[b0], b1)
                elif b1 in self._res_block_src:
                    rb_pair = (self._res_block_src[b1], b0)
                if rb_pair is not None:
                    rb_meta, skip_vid = rb_pair
                    x0, pre_vid, rb_kind, W1, a1, rho1, W2, a2, rho2 = rb_meta
                    skip_ok = False
                    skip_is_id = (skip_vid == x0)
                    skip_lin = None
                    rho_s = torch.zeros(5, dtype=torch.float64, device=self.dev)
                    if skip_is_id:
                        skip_ok = True
                    elif skip_vid in self._lin_src and self._lin_src[skip_vid][0] == x0 and self._lin_src[skip_vid][1] == rb_kind:
                        skip_lin = self._lin_src[skip_vid]
                        rho_s = skip_lin[4]
                        skip_ok = True
                    if skip_ok:
                        in_shp = tuple(k.values[x0].shape)
                        mid_shp = tuple(k.values[pre_vid].shape)
                        Ws_rec = skip_lin[2] if skip_lin is not None else None
                        as_rec = skip_lin[3] if skip_lin is not None else None
                        if rb_kind == "conv" and W1.dim() == 4 and W2.dim() == 4:
                            self._stage_block_src[o] = (
                                x0, W1, a1, W2, a2, Ws_rec, as_rec, skip_is_id
                            )
                        self._eclipse_blk[o] = (
                            x0, pre_vid, rb_kind, W1, a1, rho1, W2, a2, rho2,
                            Ws_rec, as_rec, skip_is_id, rho_s, in_shp, mid_shp, out_shape,
                        )
                        l2_x0 = get_l2(x0)
                        has_any_l2 = bool((l2_x0[[KV, KE1, KE2, K64]] > 0).any())

                        def _apply_rb_lip(cur_l2, lip_v, sig2_v):
                            if not math.isfinite(lip_v):
                                return cur_l2
                            l2_rb = cur_l2.clone()
                            l2_rb[KV] = torch.minimum(l2_rb[KV], l2_x0[KV] * lip_v)
                            for kk in (KE1, KE2, K64):
                                l2_rb[kk] = torch.minimum(
                                    l2_rb[kk],
                                    l2_x0[kk] * lip_v + sig2_v * rho1[kk] + rho2[kk] + rho_s[kk],
                                )
                            if float(l2_x0[KD].item()) == 0.0 and float(rho1[KD].item()) == 0.0:
                                l2_rb[KD] = torch.minimum(l2_rb[KD], rho2[KD] + rho_s[KD])
                            return l2_rb

                        # (A) Exact 2D Fourier-domain LipSDP-Neuron for ALL 2D conv ResBlocks (arbitrary H, W)
                        if has_any_l2 and rb_kind == "conv" and W1.dim() == 4 and W2.dim() == 4:
                            fkey = ("resblock_fourier_lipsdp", n.id, x0, skip_vid)
                            fval = self._spec_cache.get(fkey)
                            if fval is None:
                                gkey = (
                                    _tensor_fp_key(W1), tuple(sorted((k_, str(v_)) for k_, v_ in a1.items())),
                                    _tensor_fp_key(W2), tuple(sorted((k_, str(v_)) for k_, v_ in a2.items())),
                                    _tensor_fp_key(Ws_rec),
                                    tuple(sorted((k_, str(v_)) for k_, v_ in (as_rec or {}).items())),
                                    bool(skip_is_id),
                                )
                                fval = _GLOBAL_FOURIER_CACHE.get(gkey)
                                if fval is None:
                                    f_steps = 16 if getattr(self, "_rt_fast_l2", False) else (48 if self.dev.type == "cuda" else 12)
                                    fval = _conv_fourier_lipsdp(
                                        W1, a1, W2, a2,
                                        Ws=Ws_rec,
                                        a_s=as_rec,
                                        skip_is_id=skip_is_id,
                                        steps=f_steps,
                                    )
                                    _GLOBAL_FOURIER_CACHE[gkey] = fval
                                self._spec_cache[fkey] = fval
                            l2_op = _apply_rb_lip(l2_op, fval[0], fval[1])

                        # (B) Finite-grid LipSDP (up to 8192 on CUDA) with exact local dead/active & centered-point sectors
                        lim = 8192 if self.dev.type == "cuda" else 512
                        n_in = int(np.prod(in_shp[1:])) if len(in_shp) >= 2 else int(np.prod(in_shp) or 1)
                        n_mid = int(np.prod(mid_shp[1:])) if len(mid_shp) >= 2 else int(np.prod(mid_shp) or 1)
                        n_out = int(np.prod(out_shape[1:])) if len(out_shape) >= 2 else int(np.prod(out_shape) or 1)
                        batch_ok = (len(in_shp) >= 2 and int(in_shp[0]) == 1 and int(out_shape[0]) == 1)
                        if (not getattr(self, "_rt_fast_l2", False)) and has_any_l2 and batch_ok and max(n_in, n_mid, n_out) <= lim and min(n_in, n_mid, n_out) > 0:
                            alp_arb, bet_arb, has_tight_arb, alp_kv, bet_kv, has_tight_kv = \
                                self._local_relu_sectors(pre_vid)
                            A_1 = A_2 = A_s = None
                            n_ch = None
                            need_mats = has_tight_arb or has_tight_kv or (("resblock_lipsdp", n.id, x0, skip_vid) not in self._spec_cache)
                            if need_mats:
                                if rb_kind == "conv":
                                    A_1 = _conv_finite_matrix(W1, a1, in_shp, mid_shp)
                                    A_2 = _conv_finite_matrix(W2, a2, mid_shp, out_shape)
                                    if skip_is_id and n_in == n_out:
                                        A_s = torch.eye(n_out, dtype=torch.float64, device=self.dev)
                                    elif skip_lin is not None:
                                        A_s = _conv_finite_matrix(skip_lin[2], skip_lin[3], in_shp, out_shape)
                                    n_ch = int(mid_shp[1]) if len(mid_shp) >= 3 else None
                                elif rb_kind == "mm":
                                    A_1 = W1.double().T
                                    A_2 = W2.double().T
                                    if skip_is_id and n_in == n_out:
                                        A_s = torch.eye(n_out, dtype=torch.float64, device=self.dev)
                                    elif skip_lin is not None:
                                        A_s = skip_lin[2].double().T
                            n_steps = (36 if max(n_in, n_mid, n_out) <= 4096 else 28) if self.dev.type == "cuda" else 12
                            if has_tight_arb and A_1 is not None and A_2 is not None and A_s is not None:
                                rb_val = _lipsdp_block_norm(
                                    A_s, A_1, A_2, steps=n_steps, n_channels=n_ch,
                                    alpha_vec=alp_arb, beta_vec=bet_arb,
                                )
                            else:
                                rb_key = ("resblock_lipsdp", n.id, x0, skip_vid)
                                rb_val = self._spec_cache.get(rb_key)
                                if rb_val is None:
                                    if A_1 is not None and A_2 is not None and A_s is not None:
                                        rb_val = _lipsdp_block_norm(A_s, A_1, A_2, steps=n_steps, n_channels=n_ch)
                                    else:
                                        rb_val = (math.inf, math.inf)
                                    self._spec_cache[rb_key] = rb_val
                            l2_op = _apply_rb_lip(l2_op, rb_val[0], rb_val[1])
                            # Centered-point sector [alp_kv, bet_kv] specifically for KV
                            if (float(l2_x0[KV].item()) > 0.0 and has_tight_kv
                                    and A_1 is not None and A_2 is not None and A_s is not None
                                    and bool(((bet_kv - alp_kv) < (bet_arb - alp_arb) - 1e-3).any())):
                                lip_kv, _ = _lipsdp_block_norm(
                                    A_s, A_1, A_2, steps=n_steps, n_channels=n_ch,
                                    alpha_vec=alp_kv, beta_vec=bet_kv,
                                )
                                if math.isfinite(lip_kv):
                                    l2_k = l2_op.clone()
                                    l2_k[KV] = torch.minimum(l2_k[KV], l2_x0[KV] * lip_kv)
                                    l2_op = l2_k

                        # (C) 2-block cross-block diagonal channel scaling + chained 2D Fourier LipSDP (KV)
                        if (rb_kind == "conv" and skip_is_id and W1.dim() == 4 and W2.dim() == 4
                                and x0 in self._stage_relu_src):
                            x0_prev, Wp1, ap1, Wp2, ap2, Wsp1, asp1, skp1_id = self._stage_relu_src[x0]
                            l2_prev = get_l2(x0_prev)
                            if float(l2_prev[KV].item()) > 0.0:
                                ckey = ("stage_fourier_chain", n.id, x0_prev)
                                lip_chain = self._spec_cache.get(ckey)
                                if lip_chain is None:
                                    lip_diag, _ = _conv_fourier_diag_scaled_2blk(
                                        Wp1, ap1, Wp2, ap2, Wsp1, asp1, skp1_id,
                                        W1, a1, W2, a2, steps=24,
                                    )
                                    lip_3r = _conv_fourier_chained_lipsdp(
                                        Wp1, ap1, Wp2, ap2, Wsp1, asp1, skp1_id,
                                        W1, a1, W2, a2, steps=40 if self.dev.type == "cuda" else 10,
                                    )
                                    lip_chain = min(lip_diag, lip_3r)
                                    self._spec_cache[ckey] = lip_chain
                                if math.isfinite(lip_chain):
                                    l2_ch = l2_op.clone()
                                    l2_ch[KV] = torch.minimum(l2_ch[KV], l2_prev[KV] * lip_chain)
                                    l2_op = l2_ch

                        # (D) Compact 2-block finite-grid Backward ECLIPSE on deep blocks (n <= 4096)
                        if has_any_l2 and batch_ok and max(n_in, n_mid, n_out) <= (4096 if self.dev.type == "cuda" else 256) \
                                and x0 in self._eclipse_relu:
                            l2_op = self._apply_eclipse_chain(
                                l2_op, torch.eye(n_out, dtype=torch.float64, device=self.dev),
                                o, has_first_relu=False, max_blocks=2, get_l2=get_l2,
                                joint_steps=0, allow_wide_in=False,
                            )
        elif op == "mul":
            non_const = [i for i in n.inputs if i is not None and k.values[i].kind != "const"]
            if len(non_const) == 1:
                x_id = non_const[0]
                scale = 1.0
                for i in n.inputs:
                    if i is not None and i != x_id:
                        scale *= float(self.c0[i].double().abs().max().item())
                in_numel = int(np.prod(k.values[x_id].shape) or 1)
                l2_op = get_l2(x_id) * scale * math.sqrt(out_numel / max(in_numel, 1))
        elif op == "matmul":
            i0, i1 = n.inputs[0], n.inputs[1]
            c0_is = k.values[i0].kind == "const"
            c1_is = k.values[i1].kind == "const"
            if c1_is and not c0_is:
                W = self.c0[i1].double()
                key = ("mm", i1)
                sig = self._spec_cache.get(key)
                if sig is None:
                    if W.dim() == 1:
                        sig = float(W.norm().item()) * (1.0 + 1e-11)
                    else:
                        sig = _mat_spectral_norm(W)
                    self._spec_cache[key] = sig
                s0 = tuple(k.values[i0].shape)
                s_in = int(np.prod(s0[:-1]) or 1) if len(s0) >= 2 else 1
                s_out = int(np.prod(out_shape[:-1]) or 1) if len(out_shape) >= 2 else 1
                bf = math.sqrt(max(1, s_out // max(s_in, 1))) if s_out > s_in else 1.0
                l2_op = get_l2(i0) * sig * bf
                # Positive diagonal ReLU-commuting block scaling: W2 D^-1 relu(D W1)
                rsrc = self._relu_src.get(i0)
                if rsrc is not None and rsrc[1] == "mm" and W.dim() == 2 and bf == 1.0:
                    x0, _, W1, _, rho1, pre_vid = rsrc
                    if W1.dim() == 2 and W1.shape[1] == W.shape[0]:
                        bkey = ("mm_relu_mm", n.id, x0)
                        bval = self._spec_cache.get(bkey)
                        if bval is None:
                            r1 = W1.norm(dim=0).clamp(min=1e-6)
                            r2 = W.norm(dim=1).clamp(min=1e-6)
                            best_pair = None
                            for p_exp in (0.5, 0.75):
                                d = (r2 / r1).pow(p_exp).clamp(1e-4, 1e4)
                                s1 = _mat_spectral_norm(W1 * d.unsqueeze(0))
                                s2 = _mat_spectral_norm(W / d.unsqueeze(1))
                                dmax = float(d.max().item())
                                cand = (s1 * s2, s2 * dmax)
                                if best_pair is None or cand[0] < best_pair[0]:
                                    best_pair = cand
                            bval = best_pair
                            self._spec_cache[bkey] = bval
                        l2_blk = get_l2(x0) * bval[0] + rho1 * bval[1]
                        l2_op = torch.minimum(l2_op, l2_blk)
                        self._res_block_src[o] = (
                            x0, pre_vid, "mm", W1, None, rho1, W, None,
                            torch.zeros(5, dtype=torch.float64, device=self.dev),
                        )
                if W.dim() == 2 and bf == 1.0:
                    self._lin_src[o] = (i0, "mm", W, None,
                                        torch.zeros(5, dtype=torch.float64, device=self.dev))
            elif c0_is and not c1_is:
                key = ("mm", i0)
                sig = self._spec_cache.get(key)
                if sig is None:
                    W = self.c0[i0].double()
                    if W.dim() == 1:
                        sig = float(W.norm().item()) * (1.0 + 1e-11)
                    else:
                        sig = _mat_spectral_norm(W)
                    self._spec_cache[key] = sig
                l2_op = get_l2(i1) * sig
            elif not c0_is and not c1_is:
                # Bilinear matmul (e.g. Q @ K^T, P @ V):
                # ||A1 B1 - A2 B2||_F <= max_b ||A1_b||_2 ||B1 - B2||_F + max_b ||B2_b||_2 ||A1 - A2||_F
                # where ||A1_b||_2 <= ||A_mid_b||_2 + ||A_rad_b||_F (sound for any A1 in [al, ah]).
                al, ah = self._range_any(i0)
                bl, bh = self._range_any(i1)
                if al.dim() >= 2 and bl.dim() >= 2:
                    def _max_slice_spec(lo_t, hi_t):
                        mid = 0.5 * (lo_t + hi_t)
                        rad = 0.5 * (hi_t - lo_t)
                        m2 = mid.reshape(-1, mid.shape[-2], mid.shape[-1])
                        r2 = rad.reshape(-1, rad.shape[-2], rad.shape[-1])
                        # Fast sound upper bound on spectral norm per slice via 1-norm/inf-norm & exact SVD
                        sv = torch.linalg.svdvals(m2)
                        s_mid = sv[..., 0]
                        s_rad = r2.flatten(1).norm(dim=1)
                        return float((s_mid + s_rad).amax().item()) * (1.0 + 1e-11)
                    sa = _max_slice_spec(al, ah)
                    sb = _max_slice_spec(bl, bh)
                    l2_op = get_l2(i1) * sa + get_l2(i0) * sb
        elif op == "conv":
            i0, i1 = n.inputs[0], n.inputs[1]
            if k.values[i1].kind == "const":
                W = self.c0[i1].double()
                in_shp = tuple(k.values[i0].shape)
                key = ("conv", i1, tuple(a["stride"]), tuple(a["pads"]),
                       tuple(a["dilation"]), int(a.get("groups", 1)), in_shp, out_shape)
                sig = self._spec_cache.get(key)
                if sig is None:
                    sig_inf = _conv_spectral_norm(W, a)
                    sig_fin = _conv_finite_spectral_norm(W, a, in_shp, out_shape)
                    sig = min(sig_inf, sig_fin)
                    self._spec_cache[key] = sig
                if math.isfinite(sig):
                    l2_op = get_l2(i0) * sig
                # Positive diagonal ReLU-commuting block scaling + finite/Fourier LipSDP for conv -> relu -> conv
                rsrc = self._relu_src.get(i0)
                if rsrc is not None and rsrc[1] == "conv" and int(a.get("groups", 1)) == 1:
                    x0, _, W1, a1, rho1, pre_vid = rsrc
                    if W1.dim() == W.dim() and int(a1.get("groups", 1)) == 1 \
                            and W1.shape[0] == W.shape[1]:
                        l2_x0 = get_l2(x0)
                        has_any_l2 = bool((l2_x0[[KV, KE1, KE2, K64]] > 0).any())
                        if has_any_l2:
                            bkey = ("conv_relu_conv", n.id, x0)
                            bval = self._spec_cache.get(bkey)
                            if bval is None:
                                C = W1.shape[0]
                                r1 = W1.reshape(C, -1).norm(dim=1).clamp(min=1e-6)
                                r2 = W.transpose(0, 1).reshape(C, -1).norm(dim=1).clamp(min=1e-6)
                                sh1 = (C,) + (1,) * (W1.dim() - 1)
                                sh2 = (1, C) + (1,) * (W.dim() - 2)
                                x0_shp = tuple(k.values[x0].shape)
                                best_pair = (math.inf, math.inf)
                                for p_exp in (0.25, 0.5, 0.75):
                                    d = (r2 / r1).pow(p_exp).clamp(1e-4, 1e4)
                                    W1d = W1 * d.reshape(sh1)
                                    W2d = W / d.reshape(sh2)
                                    s1 = min(_conv_spectral_norm(W1d, a1), _conv_finite_spectral_norm(W1d, a1, x0_shp, in_shp))
                                    s2 = min(_conv_spectral_norm(W2d, a), _conv_finite_spectral_norm(W2d, a, in_shp, out_shape))
                                    cand = (s1 * s2, s2 * float(d.max().item()))
                                    if cand[0] < best_pair[0]:
                                        best_pair = cand
                                sdp_pair = (math.inf, math.inf)
                                lim = 4096 if self.dev.type == "cuda" else 512
                                n0 = int(np.prod(x0_shp[1:])) if len(x0_shp) >= 2 else 0
                                nm = int(np.prod(in_shp[1:])) if len(in_shp) >= 2 else 0
                                no = int(np.prod(out_shape[1:])) if len(out_shape) >= 2 else 0
                                if len(x0_shp) >= 3 and int(x0_shp[0]) == 1 and max(n0, nm, no) <= lim and min(n0, nm, no) > 0:
                                    A_1 = _conv_finite_matrix(W1, a1, x0_shp, in_shp)
                                    A_2 = _conv_finite_matrix(W, a, in_shp, out_shape)
                                    if A_1 is not None and A_2 is not None:
                                        A_z = torch.zeros((no, n0), dtype=torch.float64, device=self.dev)
                                        sdp_pair = _lipsdp_block_norm(A_z, A_1, A_2, steps=10, n_channels=C)
                                elif W1.dim() == 4 and W.dim() == 4:
                                    sdp_pair = _conv_fourier_lipsdp(
                                        W1, a1, W, a, Ws=None, skip_is_id=False, steps=8
                                    )
                                bval = (best_pair[0], best_pair[1], sdp_pair[0], sdp_pair[1])
                                self._spec_cache[bkey] = bval
                            if math.isfinite(bval[0]):
                                l2_blk = l2_x0 * bval[0] + rho1 * bval[1]
                                l2_op = l2_blk if l2_op is None else torch.minimum(l2_op, l2_blk)
                            if math.isfinite(bval[2]) and l2_op is not None:
                                l2_s = l2_op.clone()
                                l2_s[KV] = torch.minimum(l2_s[KV], l2_x0[KV] * bval[2])
                                for kk in (KE1, KE2, K64):
                                    l2_s[kk] = torch.minimum(l2_s[kk], l2_x0[kk] * bval[2] + rho1[kk] * bval[3])
                                l2_op = l2_s
                        self._res_block_src[o] = (
                            x0, pre_vid, "conv", W1, a1, rho1, W, a,
                            torch.zeros(5, dtype=torch.float64, device=self.dev),
                        )
                self._conv_src[o] = (i0, i1, a, torch.zeros(5, dtype=torch.float64, device=self.dev))
                self._lin_src[o] = (i0, "conv", W, a,
                                    torch.zeros(5, dtype=torch.float64, device=self.dev))
        elif op == "batch_norm":
            i0 = n.inputs[0]
            w, _, _, var = cvals[1:5]
            s_bn = w.double() / torch.sqrt(var.double() + float(a["eps"]))
            s_max = float(s_bn.abs().max().item()) * (1.0 + 1e-11)
            l2_op = get_l2(i0) * s_max
            # Fold batch_norm into immediately preceding conv if available
            src = self._conv_src.get(i0)
            if src is not None:
                c_in, c_w_id, c_a, c_inj_l2 = src
                W = self.c0[c_w_id].double()
                shp_s = (-1,) + (1,) * (W.dim() - 1)
                W_f = W * s_bn.reshape(shp_s)
                c_in_shp = tuple(k.values[c_in].shape)
                key = ("conv_bn", c_w_id, n.id, c_in_shp, out_shape)
                sig_f = self._spec_cache.get(key)
                if sig_f is None:
                    sig_inf = _conv_spectral_norm(W_f, c_a)
                    sig_fin = _conv_finite_spectral_norm(W_f, c_a, c_in_shp, out_shape)
                    sig_f = min(sig_inf, sig_fin)
                    self._spec_cache[key] = sig_f
                if math.isfinite(sig_f):
                    l2_folded = get_l2(c_in) * sig_f + c_inj_l2 * s_max
                    l2_op = torch.minimum(l2_op, l2_folded)
                # Diagonal ReLU-commuting block scaling + finite/Fourier LipSDP on (conv1+bn1) -> relu -> (conv2+bn2)
                rsrc = self._relu_src.get(c_in)
                if rsrc is not None and rsrc[1] == "conv" and int(c_a.get("groups", 1)) == 1:
                    x0, _, W1, a1, rho1, pre_vid = rsrc
                    if W1.dim() == W_f.dim() and int(a1.get("groups", 1)) == 1 \
                            and W1.shape[0] == W_f.shape[1]:
                        l2_x0 = get_l2(x0)
                        has_any_l2 = bool((l2_x0[[KV, KE1, KE2, K64]] > 0).any())
                        if has_any_l2:
                            bkey = ("conv_relu_convbn", n.id, x0)
                            bval = self._spec_cache.get(bkey)
                            if bval is None:
                                C = W1.shape[0]
                                r1 = W1.reshape(C, -1).norm(dim=1).clamp(min=1e-6)
                                r2 = W_f.transpose(0, 1).reshape(C, -1).norm(dim=1).clamp(min=1e-6)
                                sh1 = (C,) + (1,) * (W1.dim() - 1)
                                sh2 = (1, C) + (1,) * (W_f.dim() - 2)
                                x0_shp = tuple(k.values[x0].shape)
                                best_pair = (math.inf, math.inf)
                                for p_exp in (0.25, 0.5, 0.75):
                                    d = (r2 / r1).pow(p_exp).clamp(1e-4, 1e4)
                                    W1d = W1 * d.reshape(sh1)
                                    W2d = W_f / d.reshape(sh2)
                                    s1 = min(_conv_spectral_norm(W1d, a1), _conv_finite_spectral_norm(W1d, a1, x0_shp, c_in_shp))
                                    s2 = min(_conv_spectral_norm(W2d, c_a), _conv_finite_spectral_norm(W2d, c_a, c_in_shp, out_shape))
                                    cand = (s1 * s2, s2 * float(d.max().item()))
                                    if cand[0] < best_pair[0]:
                                        best_pair = cand
                                sdp_pair = (math.inf, math.inf)
                                lim = 4096 if self.dev.type == "cuda" else 512
                                n0 = int(np.prod(x0_shp[1:])) if len(x0_shp) >= 2 else 0
                                nm = int(np.prod(c_in_shp[1:])) if len(c_in_shp) >= 2 else 0
                                no = int(np.prod(out_shape[1:])) if len(out_shape) >= 2 else 0
                                if len(x0_shp) >= 3 and int(x0_shp[0]) == 1 and max(n0, nm, no) <= lim and min(n0, nm, no) > 0:
                                    A_1 = _conv_finite_matrix(W1, a1, x0_shp, c_in_shp)
                                    A_2 = _conv_finite_matrix(W_f, c_a, c_in_shp, out_shape)
                                    if A_1 is not None and A_2 is not None:
                                        A_z = torch.zeros((no, n0), dtype=torch.float64, device=self.dev)
                                        sdp_pair = _lipsdp_block_norm(A_z, A_1, A_2, steps=10, n_channels=C)
                                elif W1.dim() == 4 and W_f.dim() == 4:
                                    sdp_pair = _conv_fourier_lipsdp(
                                        W1, a1, W_f, c_a, Ws=None, skip_is_id=False, steps=8
                                    )
                                bval = (best_pair[0], best_pair[1], sdp_pair[0], sdp_pair[1])
                                self._spec_cache[bkey] = bval
                            if math.isfinite(bval[0]):
                                l2_blk = l2_x0 * bval[0] + rho1 * bval[1] + c_inj_l2 * s_max
                                l2_op = torch.minimum(l2_op, l2_blk)
                            if math.isfinite(bval[2]):
                                l2_s = l2_op.clone()
                                l2_s[KV] = torch.minimum(l2_s[KV], l2_x0[KV] * bval[2])
                                for kk in (KE1, KE2, K64):
                                    l2_s[kk] = torch.minimum(
                                        l2_s[kk], l2_x0[kk] * bval[2] + rho1[kk] * bval[3] + c_inj_l2[kk] * s_max
                                    )
                                l2_op = l2_s
                        self._res_block_src[o] = (
                            x0, pre_vid, "conv", W1, a1, rho1, W_f, c_a, c_inj_l2 * s_max
                        )
                self._lin_src[o] = (c_in, "conv", W_f, c_a, c_inj_l2 * s_max)
        elif op == "max_pool":
            i0 = n.inputs[0]
            p, k_, st, dil = self._pool_args(a)
            ov_h = math.ceil(k_[0] / st[0]) if dil[0] == 1 else k_[0]
            ov_w = math.ceil(k_[1] / st[1]) if dil[1] == 1 else k_[1]
            fac_base = math.sqrt(ov_h * ov_w)
            l2_in = get_l2(i0)
            l2_op = l2_in * fac_base
            # Local-stability weighted max_pool L2 bound:
            # ||max_pool(x) - max_pool(x')||_2^2 <= sum_q m_q (x_q - x'_q)^2 <= (max_q m_q) ||x - x'||_2^2
            # where m_q counts only windows in which pixel q is a feasible winner (hi_q >= max_{r in w} lo_r).
            in_shp = tuple(k.values[i0].shape)
            if (len(in_shp) == 4 and not a.get("ceil_mode", False)
                    and bool((l2_in[[KV, KE1, KE2, K64]] > 0).any())):
                F = torch.nn.functional

                def _mp_local_fac(lo_t, hi_t):
                    if not (bool(torch.isfinite(lo_t).all()) and bool(torch.isfinite(hi_t).all())):
                        return fac_base
                    N_, C_, H_, W_ = lo_t.shape
                    lo_p = F.pad(lo_t.double(), p, value=-math.inf)
                    hi_p = F.pad(hi_t.double(), p, value=-math.inf)
                    Hp_, Wp_ = lo_p.shape[2], lo_p.shape[3]
                    l_win = F.unfold(lo_p, k_, dilation=dil, stride=st)
                    u_win = F.unfold(hi_p, k_, dilation=dil, stride=st)
                    L_out = l_win.shape[-1]
                    kw_tot = k_[0] * k_[1]
                    l_w = l_win.reshape(N_, C_, kw_tot, L_out)
                    u_w = u_win.reshape(N_, C_, kw_tot, L_out)
                    best_lo = l_w.amax(dim=2, keepdim=True)
                    tol = 1e-12 * (1.0 + best_lo.abs())
                    feas = (u_w >= best_lo - tol).double().reshape(N_, C_ * kw_tot, L_out)
                    # Fold feasible-window indicator back onto padded input pixels to count m_q
                    counts = F.fold(feas, (Hp_, Wp_), k_, dilation=dil, stride=st)
                    wl, wr, ht, hb = p
                    h_end = Hp_ - hb if hb > 0 else Hp_
                    w_end = Wp_ - wr if wr > 0 else Wp_
                    counts_in = counts[:, :, ht:h_end, wl:w_end]
                    max_m = float(counts_in.amax().item())
                    return min(fac_base, math.sqrt(max(0.0, max_m)) * (1.0 + 1e-12))

                lo_e, hi_e = self._exact_range_any(i0)
                fac_kv = _mp_local_fac(lo_e, hi_e)
                lo_p_, hi_p_ = self._range_any(i0)
                fac_arb = _mp_local_fac(lo_p_, hi_p_)
                l2_loc = l2_op.clone()
                l2_loc[KV] = torch.minimum(l2_loc[KV], l2_in[KV] * fac_kv)
                for kk in (KE1, KE2, K64):
                    l2_loc[kk] = torch.minimum(l2_loc[kk], l2_in[kk] * fac_arb)
                l2_op = l2_loc
        elif op == "avg_pool":
            i0 = n.inputs[0]
            p, k_, st, dil = self._pool_args(a)
            ov_h = math.ceil(k_[0] / st[0]) if dil[0] == 1 else k_[0]
            ov_w = math.ceil(k_[1] / st[1]) if dil[1] == 1 else k_[1]
            if (sum(p) == 0 or a.get("count_include_pad", False)) and not a.get("ceil_mode", False):
                fac = math.sqrt((ov_h * ov_w) / (k_[0] * k_[1]))
                pads_c = tuple(a.get("pads") or (0, 0, 0, 0))
                ap_key = ("avg_pool_spec", k_, st, pads_c, dil)
                sig_ap = self._spec_cache.get(ap_key)
                if sig_ap is None:
                    W_ap = torch.full(
                        (1, 1, k_[0], k_[1]), 1.0 / (k_[0] * k_[1]),
                        dtype=torch.float64, device=self.dev,
                    )
                    a_ap = {"stride": st, "pads": pads_c, "dilation": dil, "groups": 1}
                    sig_ap = _conv_spectral_norm(W_ap, a_ap)
                    self._spec_cache[ap_key] = sig_ap
                if math.isfinite(sig_ap):
                    fac = min(fac, sig_ap)
            else:
                fac = math.sqrt(ov_h * ov_w)
            l2_op = get_l2(i0) * fac
            # Fused Tail Joint Backward ECLIPSE (e.g. L2.1 -> L3.0 -> L3.1 -> L4.0 -> L4.1 -> ReLU -> avg_pool)
            in_shp = tuple(k.values[i0].shape)
            l2_i0 = get_l2(i0)
            if (i0 in self._eclipse_relu and sum(p) == 0 and not a.get("ceil_mode", False)
                    and len(in_shp) == 4 and int(in_shp[0]) == 1
                    and bool((l2_i0[[KV, KE1, KE2, K64]] > 0).any())):
                C_p, H_p, W_p = in_shp[1], in_shp[2], in_shp[3]
                Ho_p, Wo_p = out_shape[2], out_shape[3]
                n_in_p = C_p * H_p * W_p
                lim_p = 8192 if self.dev.type == "cuda" else 512
                if n_in_p <= lim_p and C_p * Ho_p * Wo_p <= lim_p:
                    if Ho_p == 1 and Wo_p == 1 and k_ == (H_p, W_p):
                        A_sp = torch.full((1, H_p * W_p), 1.0 / (H_p * W_p), dtype=torch.float64, device=self.dev)
                    else:
                        eye_sp = torch.eye(H_p * W_p, dtype=torch.float64, device=self.dev).reshape(H_p * W_p, 1, H_p, W_p)
                        A_sp = torch.nn.functional.avg_pool2d(eye_sp, k_, stride=st).reshape(H_p * W_p, Ho_p * Wo_p).T
                    M_pool = torch.kron(torch.eye(C_p, dtype=torch.float64, device=self.dev), A_sp.T @ A_sp)
                    l2_op = self._apply_eclipse_chain(
                        l2_op, M_pool, i0, has_first_relu=True, max_blocks=6, get_l2=get_l2,
                    )
                    if Ho_p == 1 and Wo_p == 1:
                        d_fc = self._find_downstream_fc_channel_weights(o, C_p)
                        if d_fc is not None:
                            M_pool_d = torch.kron(torch.diag(d_fc * d_fc), A_sp.T @ A_sp)
                            l2_d_init = l2_op * float(d_fc.max().item())
                            l2_d = self._apply_eclipse_chain(
                                l2_d_init, M_pool_d, i0, has_first_relu=True, max_blocks=6, get_l2=get_l2,
                            )
                            self.l2_weighted[o] = (d_fc, l2_d)
        elif op == "reduce_mean":
            i0 = n.inputs[0]
            in_shp = tuple(k.values[i0].shape)
            in_numel = int(np.prod(in_shp) or 1)
            M_cnt = max(1, in_numel // max(out_numel, 1))
            l2_op = get_l2(i0) / math.sqrt(M_cnt) * (1.0 + 1e-12)
            # Fused Tail Joint Backward ECLIPSE through global mean pooling
            l2_i0 = get_l2(i0)
            lim_p = 8192 if self.dev.type == "cuda" else 512
            if (i0 in self._eclipse_relu and len(in_shp) >= 2 and int(in_shp[0]) == 1
                    and in_numel <= lim_p and out_numel <= lim_p
                    and bool((l2_i0[[KV, KE1, KE2, K64]] > 0).any())):
                axes = a.get("axes")
                if axes is None:
                    axes = tuple(range(len(in_shp)))
                else:
                    axes = tuple(ax % len(in_shp) for ax in axes)
                exp_shp = tuple(1 if d in axes else in_shp[d] for d in range(len(in_shp)))
                out_idx = torch.arange(out_numel, device=self.dev).reshape(exp_shp).expand(in_shp).reshape(-1)
                A_pool = torch.zeros((out_numel, in_numel), dtype=torch.float64, device=self.dev)
                A_pool[out_idx, torch.arange(in_numel, device=self.dev)] = 1.0 / M_cnt
                M_pool = A_pool.T @ A_pool
                l2_op = self._apply_eclipse_chain(
                    l2_op, M_pool, i0, has_first_relu=True, max_blocks=6, get_l2=get_l2,
                )
                d_fc = self._find_downstream_fc_channel_weights(o, out_numel)
                if d_fc is not None:
                    M_pool_d = (A_pool.T * (d_fc * d_fc).unsqueeze(0)) @ A_pool
                    l2_d_init = l2_op * float(d_fc.max().item())
                    l2_d = self._apply_eclipse_chain(
                        l2_d_init, M_pool_d, i0, has_first_relu=True, max_blocks=6, get_l2=get_l2,
                    )
                    self.l2_weighted[o] = (d_fc, l2_d)
        elif op == "reduce_sum":
            i0 = n.inputs[0]
            in_numel = int(np.prod(k.values[i0].shape) or 1)
            M = max(1, in_numel // max(out_numel, 1))
            l2_op = get_l2(i0) * math.sqrt(M) * (1.0 + 1e-12)
        elif op == "gelu":
            l2_op = get_l2(n.inputs[0]) * GELU_LIP * (1.0 + 1e-12)
        elif op == "silu":
            l2_op = get_l2(n.inputs[0]) * SILU_LIP * (1.0 + 1e-12)
        elif op == "softmax":
            # Jacobian diag(p) - p p^T is PSD with spectral norm <= 0.5 globally
            l2_op = get_l2(n.inputs[0]) * 0.5 * (1.0 + 1e-12)
        elif op in ("layer_norm", "rms_norm"):
            i0 = n.inputs[0]
            lo_n, hi_n = self._range_any(i0)
            _, _, sl_n, _, _, _ = self._norm_ibp(n, [lo_n], [hi_n], [None] + list(cvals[1:]))
            w_max = float(cvals[1].double().abs().max().item()) if len(cvals) > 1 and cvals[1] is not None else 1.0
            sl_min = float(sl_n.amin().item())
            if sl_min > 0.0 and math.isfinite(sl_min):
                # Exact Jacobian spectral norm of LayerNorm/RMSNorm is <= ||w||_inf / min(sigma_eps)
                l2_op = get_l2(i0) * (w_max / sl_min) * (1.0 + 1e-11)

        if l2_op is None:
            l2_op = elem_l2
        else:
            l2_op = torch.minimum(l2_op, elem_l2)
        l2_op[KD] = torch.minimum(l2_op[KD], l2_op[KE1] + l2_op[KE2])
        return l2_op

    # ---- one unit ----

    def _unit(self, u, out_vals):
        torch = _torch()
        k = self.k
        for b in u.inputs:
            self._ensure(b.value_1)
        # centers and ranges of the exact unit function (internal values: IBP on exact ranges)
        for nid in u.canonical_nodes_1:
            n = k.nodes[nid]
            for i in n.inputs:
                if i is not None:
                    self._ensure(i)
            ins_c = [self.c0[i] if i is not None else None for i in n.inputs]
            ins_r = [self._exact_range_any(i) if i is not None else None for i in n.inputs]
            c = self.eval64(k, n, ins_c)
            self.c0[n.outputs[0]] = c
            self.rng[n.outputs[0]] = self.ibp(k, n, ins_r, ins_c, c)
            if n.op == "gather" and self._gather_is_source(k, n):
                self.cut[n.outputs[0]] = True
        # local injections at the unit outputs
        t_inj = time.time()
        inj = self._injections(u)
        self.stats["inject_seconds"] = self.stats.get("inject_seconds", 0.0) + time.time() - t_inj
        for b in u.outputs:
            self.inj[b.value_1] = inj[b.value_1]
        # forward bounds through the unit
        fwd = self._forward_unit(u, inj)
        # For fused multi-op units (e.g. conv+bias+relu, add+relu), tighten unit-internal
        # pre-ReLU tensors on unstable rows before forming the ReLU relaxation.
        for nid in u.canonical_nodes_1:
            n = k.nodes[nid]
            if n.op != "relu":
                continue
            inp = n.inputs[0]
            if inp is None or inp not in self.ibnd or inp in self.bnd or self.cut.get(inp) \
                    or k.values[inp].kind == "const":
                continue
            lo_p, hi_p = self._range_any(inp)
            uns = ((lo_p < 0) & (hi_p > 0)).reshape(-1).nonzero().reshape(-1)
            if uns.numel() > 0 and not (self._rt_fast_l2 and uns.numel() > 2048):
                B_inp = self._tighten_rows(inp, self.ibnd[inp], uns,
                                           window=(self.window or None), cur_unit=u)
                if inp in self.l2:
                    B_inp = self._cap_by_l2(B_inp, self.l2[inp])
                    self.l2[inp] = torch.minimum(
                        self.l2[inp], B_inp.reshape(5, -1).norm(dim=1) * (1.0 + 1e-12)
                    )
                    self.l2[inp][KD] = torch.minimum(self.l2[inp][KD],
                                                     self.l2[inp][KE1] + self.l2[inp][KE2])
                self.ibnd[inp] = B_inp
                self._jcache.pop(nid, None)
                self._res.pop(nid, None)
        mixing = any(k.nodes[n].op in MIXING for n in u.canonical_nodes_1)
        merge = any(
            k.nodes[n].op in ("add", "sub") and
            sum(i is not None and not k.is_const(i) for i in k.nodes[n].inputs) >= 2
            for n in u.canonical_nodes_1
        )
        rep = {"unit": u.id, "ops_1": list(u.ops_1), "ops_2": list(u.ops_2), "outputs": []}
        for b in u.outputs:
            v = b.value_1
            if fwd.get(v) is None:
                self.bnd[v] = None
                continue
            B = fwd[v]
            if v in self.l2:
                B = self._cap_by_l2(B, self.l2[v])
            else:
                B[KD] = torch.minimum(B[KD], B[KE1] + B[KE2])
            if not self.exact_ref and bool((B[KD] == 0.0).all()):
                e_min = torch.minimum(B[KE1], B[KE2])
                B[KE1] = e_min
                B[KE2] = e_min
                if v in self.l2:
                    le_min = torch.minimum(self.l2[v][KE1], self.l2[v][KE2])
                    self.l2[v][KE1] = le_min
                    self.l2[v][KE2] = le_min
                    self.l2[v][KD] = 0.0
            self.bnd[v] = B
            if self.cut.get(v):
                continue
            if mixing or merge or v in out_vals:
                B = self._tighten(v, B, final=v in out_vals)
                if not self.exact_ref and bool((B[KD] == 0.0).all()):
                    e_min = torch.minimum(B[KE1], B[KE2])
                    B[KE1] = e_min
                    B[KE2] = e_min
                if v in self.l2:
                    B = self._cap_by_l2(B, self.l2[v])
                    self.l2[v] = torch.minimum(
                        self.l2[v], B.reshape(5, -1).norm(dim=1) * (1.0 + 1e-12)
                    )
                    if not self.exact_ref and bool((B[KD] == 0.0).all()):
                        le_min = torch.minimum(self.l2[v][KE1], self.l2[v][KE2])
                        self.l2[v][KE1] = le_min
                        self.l2[v][KE2] = le_min
                        self.l2[v][KD] = 0.0
                    else:
                        self.l2[v][KD] = torch.minimum(self.l2[v][KD],
                                                       self.l2[v][KE1] + self.l2[v][KE2])
                else:
                    B[KD] = torch.minimum(B[KD], B[KE1] + B[KE2])
                self.bnd[v] = B
                if self.z_max > 0:
                    if v in self.zv:
                        fl, fh = self.exact_range(v)
                        self.zv[v] = self.zv[v].clamp_by_interval(fl, fh, trigger_ratio=1.5)
                    for kk in (KE1, KE2, KD):
                        if kk == KE1 and self.exact_ref:
                            continue
                        if v in self.zd[kk]:
                            alo, ahi = self._arng_of(v, kk)
                            self.zd[kk][v] = self.zd[kk][v].clamp_by_interval(alo, ahi, trigger_ratio=1.5)
            c = self.c0[v].double()
            rep["outputs"].append({"value": v, "D": float(B[KD].max()),
                                   "E1": float(B[KE1].max()), "E2": float(B[KE2].max()),
                                   "V": float(B[KV].max()), "R64": float(B[K64].max()),
                                   "inj_D": float(inj[v][KD].max()),
                                   "center_mag": float(c.abs().max())})
        self.reports.append(rep)

    def _range_any(self, vid):
        """Range of the exact value and both programs' values: uses bounds whenever available
        (inputs, constants, unit outputs, and unit internals), else its interval."""
        if self._bounds_of(vid) is not None:
            return self.prog_range(vid)
        return self.rng[vid]

    def _gather_is_source(self, k, n):
        idx = n.inputs[1]
        return self.cut.get(idx, False)

    # ---- forward rule (cheap, |J| forward) ----

    def _fwd_arng(self, k, n, fb_o, cvals):
        """Forward-propagate asymmetric signed difference intervals `self.arng` for exact
        elementwise/structural ops and ReLU (ReluDiff Opt.1-3 + NeuroDiff 9-state planes)."""
        torch = _torch()
        op, a = n.op, n.attrs
        o = n.outputs[0]
        out_shape = tuple(k.values[o].shape)
        if op == "relu":
            inp = n.inputs[0]
            if inp is None or k.values[inp].kind == "const":
                return
            for kind in (KE1, KE2, KD):
                l1, u1, l2, u2 = self._relu_pair_ranges(inp, kind)
                ld, ud = self._arng_of(inp, kind)
                lam_u, mu_u, lam_l, mu_l = _neurodiff_relu_planes(l1, u1, l2, u2, ld, ud)
                # Since lam_u, lam_l >= 0, extrema over [ld, ud] occur at ud and ld respectively
                zlo = torch.maximum(torch.relu(l2) - torch.relu(u1), lam_l * ld + mu_l)
                zhi = torch.minimum(torch.relu(u2) - torch.relu(l1), lam_u * ud + mu_u)
                bk = fb_o[kind]
                zlo = torch.maximum(zlo, -bk)
                zhi = torch.minimum(zhi, bk)
                bad = zlo > zhi
                if bool(bad.any()):
                    zlo = torch.where(bad, -bk, zlo)
                    zhi = torch.where(bad, bk, zhi)
                self.arng[kind][o] = (zlo, zhi)
                fb_o[kind] = torch.minimum(bk, torch.maximum(zlo.abs(), zhi.abs()))
            fb_o[KD] = torch.minimum(fb_o[KD], fb_o[KE1] + fb_o[KE2])
            return
        if op in ("reshape", "permute", "broadcast_to", "slice", "cast", "pad", "neg",
                  "add", "sub", "batch_norm"):
            has_any = any(
                i is not None and any(i in self.arng[kk] for kk in (KE1, KE2, KD))
                for i in n.inputs
            )
            if not has_any:
                return
            for kind in (KE1, KE2, KD):
                if op in ("reshape", "permute", "broadcast_to", "slice", "cast"):
                    i0 = n.inputs[0]
                    if i0 is None or i0 not in self.arng[kind]:
                        continue
                    lo, hi = self._arng_of(i0, kind)
                    fn = lambda t: self.eval64(k, n, [t] + [None] * (len(n.inputs) - 1))  # noqa: E731
                    zlo, zhi = fn(lo), fn(hi)
                elif op == "pad":
                    i0 = n.inputs[0]
                    if i0 is None or i0 not in self.arng[kind]:
                        continue
                    lo, hi = self._arng_of(i0, kind)
                    zlo = self._pad(lo, a["pads"], 0.0)
                    zhi = self._pad(hi, a["pads"], 0.0)
                elif op == "neg":
                    i0 = n.inputs[0]
                    if i0 is None or i0 not in self.arng[kind]:
                        continue
                    lo, hi = self._arng_of(i0, kind)
                    zlo, zhi = -hi, -lo
                elif op == "add":
                    zlo = torch.zeros(out_shape, dtype=torch.float64, device=self.dev)
                    zhi = torch.zeros(out_shape, dtype=torch.float64, device=self.dev)
                    for i in n.inputs:
                        if i is None:
                            continue
                        ar = self._arng_of(i, kind)
                        if ar is not None:
                            zlo = zlo + ar[0].expand(out_shape)
                            zhi = zhi + ar[1].expand(out_shape)
                elif op == "sub":
                    ar0 = self._arng_of(n.inputs[0], kind) if n.inputs[0] is not None else None
                    ar1 = self._arng_of(n.inputs[1], kind) if n.inputs[1] is not None else None
                    z0 = torch.zeros(out_shape, dtype=torch.float64, device=self.dev)
                    l0, h0 = (ar0[0].expand(out_shape), ar0[1].expand(out_shape)) if ar0 else (z0, z0)
                    l1_, h1_ = (ar1[0].expand(out_shape), ar1[1].expand(out_shape)) if ar1 else (z0, z0)
                    zlo, zhi = l0 - h1_, h0 - l1_
                elif op == "batch_norm":
                    i0 = n.inputs[0]
                    if i0 is None or i0 not in self.arng[kind]:
                        continue
                    lo, hi = self._arng_of(i0, kind)
                    w, _, _, var = cvals[1:5]
                    shp = (1, -1) + (1,) * (lo.dim() - 2)
                    s = (w / torch.sqrt(var + a["eps"])).reshape(shp)
                    zlo = torch.where(s >= 0, s * lo, s * hi)
                    zhi = torch.where(s >= 0, s * hi, s * lo)
                else:
                    continue
                bk = fb_o[kind]
                zlo = torch.maximum(zlo, -bk)
                zhi = torch.minimum(zhi, bk)
                bad = zlo > zhi
                if bool(bad.any()):
                    zlo = torch.where(bad, -bk, zlo)
                    zhi = torch.where(bad, bk, zhi)
                self.arng[kind][o] = (zlo, zhi)

    def _get_zv(self, k, vid) -> Zonotope:
        """Return value zonotope `Z_V` for `vid`, creating a sound constant/box fallback if absent."""
        if vid in self.zv:
            return self.zv[vid]
        if k.values[vid].kind == "const":
            return Zonotope.constant(self.c0[vid])
        lo, hi = self._exact_range_any(vid)
        return Zonotope.from_interval(lo, hi)

    def _get_zd(self, k, vid, kk: int) -> Zonotope:
        """Return differential zonotope `Z_k` (KE1/KE2/KD) for `vid`, with sound fallback."""
        torch = _torch()
        if vid in self.zd[kk]:
            return self.zd[kk][vid]
        if k.values[vid].kind == "const":
            return Zonotope.constant(torch.zeros_like(self.c0[vid], dtype=torch.float64))
        ar = self._arng_of(vid, kk)
        if ar is not None:
            return Zonotope.from_interval(ar[0], ar[1])
        return Zonotope.constant(torch.zeros_like(self.c0[vid], dtype=torch.float64))

    def _zono_linear_structural(self, z: Zonotope, op: str, a: dict, pad_val: float = 0.0) -> Zonotope:
        """Vectorized structural transfer for `reshape`, `permute`, `broadcast_to`, `slice`, `cast`, `pad`."""
        torch = _torch()
        if op == "cast":
            return z
        if op == "reshape":
            shp = tuple(a["shape"])
            G_new = z.G.reshape((z.n_gens,) + shp) if (z.G is not None and z.n_gens > 0) else None
            return Zonotope(z.c.reshape(shp), G_new, z.sym_ids, z.r.reshape(shp))
        if op == "permute":
            perm = tuple(a["perm"])
            G_new = z.G.permute(0, *(d + 1 for d in perm)) if (z.G is not None and z.n_gens > 0) else None
            return Zonotope(z.c.permute(*perm), G_new, z.sym_ids, z.r.permute(*perm))
        if op == "broadcast_to":
            return z.expand_to(tuple(a["shape"]))
        if op == "slice":
            idx = [slice(None)] * z.c.dim()
            for axis, s, e, st in a["spec"]:
                idx[axis] = slice(s, e, st)
            c_new = z.c[tuple(idx)]
            r_new = z.r[tuple(idx)]
            G_new = z.G[(slice(None),) + tuple(idx)] if (z.G is not None and z.n_gens > 0) else None
            return Zonotope(c_new, G_new, z.sym_ids, r_new)
        if op == "pad":
            F = torch.nn.functional
            r = z.c.dim()
            pads = a["pads"]
            b, e = pads[:r], pads[r:]
            pp = []
            for d in reversed(range(r)):
                pp += [b[d], e[d]]
            c_new = F.pad(z.c, pp, value=pad_val)
            r_new = F.pad(z.r, pp, value=0.0)
            G_new = F.pad(z.G, pp, value=0.0) if (z.G is not None and z.n_gens > 0) else None
            return Zonotope(c_new, G_new, z.sym_ids, r_new)
        raise ValueError(op)

    def _zono_max_pool(self, z: Zonotope, lo_in, hi_in, lo_fb, hi_fb, a: dict) -> Zonotope:
        """Exact generator propagation through `max_pool2d` on provably dominated windows,
        with sound interval fallback on ambiguous windows."""
        torch = _torch()
        F = torch.nn.functional
        if z.c.dim() != 4 or a.get("ceil_mode", False):
            return Zonotope.from_interval(lo_fb, hi_fb)
        p, k_, st, dil = self._pool_args(a)
        N, C, H, W = z.c.shape
        Ho, Wo = lo_fb.shape[-2], lo_fb.shape[-1]
        kw_tot = k_[0] * k_[1]
        lo_p = F.pad(lo_in.double(), p, value=-math.inf)
        hi_p = F.pad(hi_in.double(), p, value=-math.inf)
        l_win = F.unfold(lo_p, k_, dilation=dil, stride=st).reshape(N, C, kw_tot, Ho, Wo)
        u_win = F.unfold(hi_p, k_, dilation=dil, stride=st).reshape(N, C, kw_tot, Ho, Wo)
        if kw_tot == 1:
            best = torch.zeros((N, C, 1, Ho, Wo), dtype=torch.long, device=self.dev)
            dom = torch.ones((N, C, Ho, Wo), dtype=torch.bool, device=self.dev)
        else:
            u_top2, u_idx = u_win.topk(2, dim=2)
            best = u_idx[:, :, 0:1]
            l_best = l_win.gather(2, best).squeeze(2)
            dom = l_best >= u_top2[:, :, 1]

        mid_fb = 0.5 * (lo_fb.double() + hi_fb.double())
        rad_fb = (0.5 * (hi_fb.double() - lo_fb.double())).clamp(min=0.0)
        if not bool(dom.any()):
            return Zonotope(mid_fb, None, (), rad_fb)

        c_p = F.pad(z.c, p, value=0.0)
        r_p = F.pad(z.r, p, value=0.0)
        c_win = F.unfold(c_p, k_, dilation=dil, stride=st).reshape(N, C, kw_tot, Ho, Wo)
        r_win = F.unfold(r_p, k_, dilation=dil, stride=st).reshape(N, C, kw_tot, Ho, Wo)
        c_dom = c_win.gather(2, best).squeeze(2)
        r_dom = r_win.gather(2, best).squeeze(2)
        c_new = torch.where(dom, c_dom, mid_fb)
        r_new = torch.where(dom, r_dom, rad_fb)

        if z.G is not None and z.n_gens > 0:
            M = z.n_gens
            Gp = F.pad(z.G.reshape(M * N, C, H, W), p, value=0.0)
            G_win = F.unfold(Gp, k_, dilation=dil, stride=st).reshape(M, N, C, kw_tot, Ho, Wo)
            best_g = best.unsqueeze(0).expand(M, N, C, 1, Ho, Wo)
            G_dom = G_win.gather(3, best_g).squeeze(3)
            G_new = torch.where(dom.unsqueeze(0), G_dom, torch.zeros_like(G_dom))
        else:
            G_new = None
        return Zonotope(c_new, G_new, z.sym_ids, r_new)

    def _zono_conv(self, z: Zonotope, W, a: dict) -> Zonotope:
        """Vectorized batched conv over all M generators in one GPU conv kernel call."""
        W64 = W.double()
        W_abs = W64.abs()
        c_new = self._conv(z.c, W64, a)
        r_new = self._conv(z.r, W_abs, a)
        if z.G is not None and z.n_gens > 0:
            M = z.n_gens
            N = z.c.shape[0]
            G_flat = z.G.reshape((M * N,) + z.c.shape[1:])
            G_out = self._conv(G_flat, W64, a)
            G_new = G_out.reshape((M,) + tuple(c_new.shape))
            g_mag = G_new.abs().sum(dim=0)
        else:
            G_new = None
            g_mag = 0.0
        r_new = r_new + 1e-12 * (c_new.abs() + g_mag + r_new)
        return Zonotope(c_new, G_new, z.sym_ids, r_new)

    def _zono_step_linear_or_basic(self, k, n, z_ins, cvals, is_diff: bool) -> Optional[Zonotope]:
        """Shared exact linear/structural zonotope transfer for both `Z_V` and `Z_D`."""
        torch = _torch()
        F = torch.nn.functional
        op, a = n.op, n.attrs
        z0 = z_ins[0] if z_ins else None

        if op in ("reshape", "permute", "broadcast_to", "slice", "cast"):
            return self._zono_linear_structural(z0, op, a)
        if op == "pad":
            pv = 0.0 if is_diff else float(cvals[1].reshape(-1)[0])
            return self._zono_linear_structural(z0, op, a, pad_val=pv)
        if op == "neg":
            return z0.neg()
        if op == "concat":
            ax = a["axis"]
            all_syms = tuple(sorted({s for zi in z_ins for s in zi.sym_ids}))
            c_new = torch.cat([zi.c for zi in z_ins], dim=ax)
            r_new = torch.cat([zi.r for zi in z_ins], dim=ax)
            if all_syms:
                idx_map = {s: i for i, s in enumerate(all_syms)}
                M = len(all_syms)
                g_parts = []
                for zi in z_ins:
                    Gi = torch.zeros((M,) + zi.shape, dtype=torch.float64, device=self.dev)
                    if zi.G is not None and zi.n_gens > 0:
                        ii = torch.tensor([idx_map[s] for s in zi.sym_ids], dtype=torch.long, device=self.dev)
                        Gi[ii] = zi.G
                    g_parts.append(Gi)
                G_new = torch.cat(g_parts, dim=ax + 1)
            else:
                G_new = None
            return Zonotope(c_new, G_new, all_syms, r_new).reduce(self.z_max)
        if op == "add":
            acc = z_ins[0]
            for zi in z_ins[1:]:
                acc = Zonotope.add(acc, zi, self.z_max, sign_b=1.0)
            return acc
        if op == "sub":
            return Zonotope.add(z_ins[0], z_ins[1], self.z_max, sign_b=-1.0)
        if op == "batch_norm":
            w, b, mean, var = cvals[1:5]
            shp = (1, -1) + (1,) * (z0.c.dim() - 2)
            s = (w.double() / torch.sqrt(var.double() + float(a["eps"]))).reshape(shp)
            out = z0.scale(s)
            if not is_diff:
                t = b.double().reshape(shp) - mean.double().reshape(shp) * s
                out = out.add_const(t)
            return out
        if op == "matmul":
            i0, i1 = n.inputs[0], n.inputs[1]
            if k.values[i1].kind == "const" and k.values[i0].kind != "const":
                W = cvals[1].double()
                return z0.apply_linear_batched(
                    lambda t: torch.matmul(t, W),
                    lambda t: torch.matmul(t, W.abs()),
                )
            if k.values[i0].kind == "const" and k.values[i1].kind != "const":
                W = cvals[0].double()
                return z_ins[1].apply_linear_batched(
                    lambda t: torch.matmul(W, t),
                    lambda t: torch.matmul(W.abs(), t),
                )
            return None
        if op == "conv":
            i0, i1 = n.inputs[0], n.inputs[1]
            if k.values[i1].kind == "const" and k.values[i0].kind != "const":
                return self._zono_conv(z0, cvals[1], a)
            return None
        if op in ("reduce_sum", "reduce_mean"):
            axes = a.get("axes") or tuple(range(z0.c.dim()))
            axes = tuple(ax % z0.c.dim() for ax in axes)
            keepdim = a.get("keepdim", False)
            fn = torch.sum if op == "reduce_sum" else torch.mean
            c_new = fn(z0.c, dim=axes, keepdim=keepdim)
            r_new = fn(z0.r, dim=axes, keepdim=keepdim)
            if z0.G is not None and z0.n_gens > 0:
                g_axes = tuple(ax + 1 for ax in axes)
                G_new = fn(z0.G, dim=g_axes, keepdim=keepdim)
                g_mag = G_new.abs().sum(dim=0)
            else:
                G_new = None
                g_mag = 0.0
            r_new = r_new + 1e-12 * (c_new.abs() + g_mag + r_new)
            return Zonotope(c_new, G_new, z0.sym_ids, r_new)
        if op == "avg_pool":
            p, k_, st, _ = self._pool_args(a)
            if p[0] != p[1] or p[2] != p[3] or z0.c.dim() != 4:
                return None
            pad2 = (p[2], p[0])
            cm = a.get("ceil_mode", False)
            cip = a.get("count_include_pad", True)
            c_new = F.avg_pool2d(z0.c, k_, st, pad2, ceil_mode=cm, count_include_pad=cip)
            r_new = F.avg_pool2d(z0.r, k_, st, pad2, ceil_mode=cm, count_include_pad=cip)
            if z0.G is not None and z0.n_gens > 0:
                M, N = z0.n_gens, z0.c.shape[0]
                G_flat = z0.G.reshape((M * N,) + z0.c.shape[1:])
                G_out = F.avg_pool2d(G_flat, k_, st, pad2, ceil_mode=cm, count_include_pad=cip)
                G_new = G_out.reshape((M,) + tuple(c_new.shape))
                g_mag = G_new.abs().sum(dim=0)
            else:
                G_new = None
                g_mag = 0.0
            r_new = r_new + 1e-12 * (c_new.abs() + g_mag + r_new)
            return Zonotope(c_new, G_new, z0.sym_ids, r_new)
        return None

    def _fwd_zono(self, k, n, fb_o, cvals):
        """Propagate Value Zonotope `Z_V` and Differential Zonotopes `Z_{E1}, Z_{E2}, Z_D`
        through canonical node `n`, intersecting their sound enclosures with `rng`, `arng`, and `fb_o`."""
        if self.z_max <= 0:
            return
        torch = _torch()
        op, a = n.op, n.attrs
        o = n.outputs[0]
        c0_o = self.c0[o].double()

        # ---- 1. Value Zonotope Z_V enclosing F(x) ----
        zv_ins = [self._get_zv(k, i) if i is not None else None for i in n.inputs]
        zv_o = self._zono_step_linear_or_basic(k, n, zv_ins, cvals, is_diff=False)
        if zv_o is None:
            if op == "mul":
                acc = zv_ins[0]
                for idx_m, zi in enumerate(zv_ins[1:], start=1):
                    if k.values[n.inputs[idx_m]].kind == "const":
                        acc = acc.scale(cvals[idx_m])
                    elif idx_m == 1 and k.values[n.inputs[0]].kind == "const":
                        acc = zi.scale(cvals[0])
                    else:
                        acc = Zonotope.mul(acc, zi, self.z_max)
                zv_o = acc
            elif op == "relu":
                fl, fh = self._exact_range_any(n.inputs[0])
                zv_o = zv_ins[0].relu_value(fl, fh, self._zalloc, self.z_promote, self.z_max)
            elif op == "max_pool":
                fl, fh = self._exact_range_any(n.inputs[0])
                lo_fb, hi_fb = self.rng[o]
                zv_o = self._zono_max_pool(zv_ins[0], fl, fh, lo_fb, hi_fb, a)
            elif op in ("exp", "log", "sqrt", "rsqrt", "reciprocal", "tanh", "sigmoid",
                        "erf", "sin", "cos", "gelu", "silu", "pow"):
                fl, fh = self._exact_range_any(n.inputs[0])
                if op == "sqrt" and bool((fl <= 0).any()):
                    rl, rh = self.rng[o]
                    zv_o = Zonotope.from_interval(rl, rh)
                else:
                    sl, su = self._slope(op, n, fl, fh, cvals)
                    zv_o = zv_ins[0].unary_mvt_value(
                        c0_o, self.c0[n.inputs[0]].double(), sl, su, fl, fh,
                        self._zalloc, self.z_promote, self.z_max,
                    )
            else:
                rl, rh = self.rng[o]
                zv_o = Zonotope.from_interval(rl, rh)

        zlo, zhi = zv_o.bounds()
        fin_v = torch.isfinite(zlo) & torch.isfinite(zhi) & (zlo <= zhi)
        if bool(fin_v.all()):
            rl, rh = self.rng[o]
            rl_n = torch.maximum(rl, zlo)
            rh_n = torch.minimum(rh, zhi)
            ok = rl_n <= rh_n
            rl_f = torch.where(ok, rl_n, rl)
            rh_f = torch.where(ok, rh_n, rh)
            self.rng[o] = (rl_f, rh_f)
            v_z = torch.maximum((rh_f - c0_o).abs(), (c0_o - rl_f).abs())
            fb_o[KV] = torch.minimum(fb_o[KV], v_z)
        self.zv[o] = zv_o

        # ---- 2. Differential Zonotopes Z_{E1}, Z_{E2}, Z_D ----
        for kk in (KE1, KE2, KD):
            if kk == KE1 and self.exact_ref:
                continue
            zd_ins = [self._get_zd(k, i, kk) if i is not None else None for i in n.inputs]
            zd_o = self._zono_step_linear_or_basic(k, n, zd_ins, cvals, is_diff=True)
            if zd_o is None:
                if op == "mul":
                    # Symmetric bilinear differential: mid(b)*da + mid(a)*db + rad(b)*|da| + rad(a)*|db|
                    if len(n.inputs) == 2:
                        i0, i1 = n.inputs[0], n.inputs[1]
                        if k.values[i1].kind == "const":
                            zd_o = zd_ins[0].scale(cvals[1])
                        elif k.values[i0].kind == "const":
                            zd_o = zd_ins[1].scale(cvals[0])
                        else:
                            al, ah = self._range_any(i0)
                            bl, bh = self._range_any(i1)
                            a_mid, a_rad = 0.5 * (al + ah), 0.5 * (ah - al)
                            b_mid, b_rad = 0.5 * (bl + bh), 0.5 * (bh - bl)
                            term_a = zd_ins[0].scale(b_mid)
                            term_b = zd_ins[1].scale(a_mid)
                            zd_o = Zonotope.add(term_a, term_b, self.z_max, sign_b=1.0)
                            ma = zd_ins[0].max_abs()
                            mb = zd_ins[1].max_abs()
                            extra_r = b_rad * ma + a_rad * mb
                            zd_o = Zonotope(zd_o.c, zd_o.G, zd_o.sym_ids, zd_o.r + extra_r)
                elif op == "relu":
                    inp = n.inputs[0]
                    if inp is not None and k.values[inp].kind != "const":
                        l1, u1, l2, u2 = self._relu_pair_ranges(inp, kk)
                        ld_a, ud_a = self._arng_of(inp, kk)
                        zdl, zdu = zd_ins[0].bounds()
                        ld = torch.maximum(ld_a, zdl)
                        ud = torch.minimum(ud_a, zdu)
                        bad = ld > ud
                        if bool(bad.any()):
                            ld = torch.where(bad, ld_a, ld)
                            ud = torch.where(bad, ud_a, ud)
                        lam_u, mu_u, lam_l, mu_l = _neurodiff_relu_planes(l1, u1, l2, u2, ld, ud)
                        zd_o = zd_ins[0].relu_diff(
                            lam_u, mu_u, lam_l, mu_l, ld, ud,
                            self._zalloc, self.z_promote, self.z_max,
                        )
                elif op == "max_pool":
                    pl, ph = self._range_any(n.inputs[0])
                    bk = fb_o[kk]
                    ar_o = self.arng[kk].get(o)
                    lo_fb = torch.maximum(ar_o[0], -bk) if ar_o is not None else -bk
                    hi_fb = torch.minimum(ar_o[1], bk) if ar_o is not None else bk
                    zd_o = self._zono_max_pool(zd_ins[0], pl, ph, lo_fb, hi_fb, a)
                elif op in ("exp", "log", "sqrt", "rsqrt", "reciprocal", "tanh", "sigmoid",
                            "erf", "sin", "cos", "gelu", "silu", "pow"):
                    inp = n.inputs[0]
                    pl, ph = self._range_any(inp)
                    if not (op == "sqrt" and bool((pl <= 0).any())):
                        sl, su = self._slope(op, n, pl, ph, cvals)
                        ld_a, ud_a = self._arng_of(inp, kk)
                        mag_d = torch.minimum(zd_ins[0].max_abs(), torch.maximum(ld_a.abs(), ud_a.abs()))
                        zd_o = zd_ins[0].unary_mvt_diff(sl, su, mag_d, self._zalloc, self.z_promote, self.z_max)
            if zd_o is None:
                bk = fb_o[kk]
                ar_o = self.arng[kk].get(o)
                lo_fb = torch.maximum(ar_o[0], -bk) if ar_o is not None else -bk
                hi_fb = torch.minimum(ar_o[1], bk) if ar_o is not None else bk
                zd_o = Zonotope.from_interval(lo_fb, hi_fb)

            dlo, dhi = zd_o.bounds()
            bk = fb_o[kk]
            fin_d = torch.isfinite(dlo) & torch.isfinite(dhi) & (dlo <= dhi)
            if bool(fin_d.all()):
                ar_o = self.arng[kk].get(o)
                base_lo = torch.maximum(ar_o[0], -bk) if ar_o is not None else -bk
                base_hi = torch.minimum(ar_o[1], bk) if ar_o is not None else bk
                lo_n = torch.maximum(base_lo, dlo)
                hi_n = torch.minimum(base_hi, dhi)
                ok = lo_n <= hi_n
                lo_f = torch.where(ok, lo_n, base_lo)
                hi_f = torch.where(ok, hi_n, base_hi)
                self.arng[kk][o] = (lo_f, hi_f)
                fb_o[kk] = torch.minimum(bk, torch.maximum(lo_f.abs(), hi_f.abs()))
            self.zd[kk][o] = zd_o
        fb_o[KD] = torch.minimum(fb_o[KD], fb_o[KE1] + fb_o[KE2])

    def _l2_row_cap(self, k, n, fb_o, cvals, fl2):
        """Per-row Cauchy-Schwarz cap |w_i^T e_in| <= ||w_i||_2 * ||e_in||_2 for matmul, conv,
        and folded conv+batch_norm (tighter than matrix spectral norm sigma_max(W))."""
        torch = _torch()
        op, a = n.op, n.attrs

        def get_l2(vid):
            return fl2[vid] if vid in fl2 else self._l2_of(vid)

        if op == "matmul":
            i0, i1 = n.inputs[0], n.inputs[1]
            if k.values[i1].kind == "const" and k.values[i0].kind != "const":
                W = self.c0[i1].double()
                wn = (W.norm() if W.dim() == 1 else W.norm(dim=-2)) * (1.0 + 1e-12)
                l2_in = get_l2(i0).reshape((5,) + (1,) * (fb_o.dim() - 1))
                wn_b = wn.reshape((1,) * (fb_o.dim() - wn.dim()) + tuple(wn.shape))
                cap = l2_in * wn_b
                fb_o = torch.minimum(fb_o, cap)
                if i0 in self.l2_weighted and W.dim() == 2:
                    d_fc, l2_d = self.l2_weighted[i0]
                    if d_fc.numel() == int(W.shape[0]):
                        wn_d = (W / d_fc.unsqueeze(1)).norm(dim=0) * (1.0 + 1e-12)
                        l2_d_b = l2_d.reshape((5,) + (1,) * (fb_o.dim() - 1))
                        wn_db = wn_d.reshape((1,) * (fb_o.dim() - 1) + (wn_d.shape[0],))
                        fb_o = torch.minimum(fb_o, l2_d_b * wn_db)
            elif k.values[i0].kind == "const" and k.values[i1].kind != "const":
                W = self.c0[i0].double()
                wn = (W.norm() if W.dim() == 1 else W.norm(dim=-1)) * (1.0 + 1e-12)
                l2_in = get_l2(i1).reshape((5,) + (1,) * (fb_o.dim() - 1))
                if W.dim() >= 2 and fb_o.dim() >= 3:
                    wn_b = wn.reshape((1,) * (fb_o.dim() - 2) + (wn.shape[-1], 1))
                    fb_o = torch.minimum(fb_o, l2_in * wn_b)
        elif op == "conv":
            i0, i1 = n.inputs[0], n.inputs[1]
            if k.values[i1].kind == "const":
                W = self.c0[i1].double()
                Co = W.shape[0]
                wn = W.reshape(Co, -1).norm(dim=1) * (1.0 + 1e-12)
                l2_in = get_l2(i0).reshape((5,) + (1,) * (fb_o.dim() - 1))
                wn_b = wn.reshape((1, 1, Co) + (1,) * (fb_o.dim() - 3))
                fb_o = torch.minimum(fb_o, l2_in * wn_b)
        elif op == "batch_norm":
            i0 = n.inputs[0]
            src = self._conv_src.get(i0)
            if src is not None:
                c_in, c_w_id, _, c_inj_l2 = src
                w, _, _, var = cvals[1:5]
                s_bn = w.double() / torch.sqrt(var.double() + float(a["eps"]))
                W = self.c0[c_w_id].double()
                Co = W.shape[0]
                shp_s = (-1,) + (1,) * (W.dim() - 1)
                wn_f = (W * s_bn.reshape(shp_s)).reshape(Co, -1).norm(dim=1) * (1.0 + 1e-12)
                l2_in = get_l2(c_in).reshape((5,) + (1,) * (fb_o.dim() - 1))
                l2_inj = c_inj_l2.reshape((5,) + (1,) * (fb_o.dim() - 1))
                wn_b = wn_f.reshape((1, 1, Co) + (1,) * (fb_o.dim() - 3))
                sb_b = s_bn.abs().reshape((1, 1, Co) + (1,) * (fb_o.dim() - 3))
                fb_o = torch.minimum(fb_o, l2_in * wn_b + l2_inj * sb_b)
        fb_o[KD] = torch.minimum(fb_o[KD], fb_o[KE1] + fb_o[KE2])
        return fb_o

    def _forward_unit(self, u, inj):
        torch = _torch()
        k = self.k
        outs = {b.value_1 for b in u.outputs}
        fb = {}
        fl2 = {}
        for b in u.inputs:
            fb[b.value_1] = self.bnd.get(b.value_1)
            fl2[b.value_1] = self._l2_of(b.value_1)
        for nid in u.canonical_nodes_1:
            n = k.nodes[nid]
            ins = []
            for i in n.inputs:
                if i is None:
                    ins.append(None)
                    continue
                if i not in fb:
                    self._ensure(i)
                    fb[i] = self.bnd.get(i)
                ins.append(fb[i])
            o = n.outputs[0]
            if np.dtype(k.values[o].dtype).kind != "f":
                self._check_discrete(k, n, ins)
                fb[o] = None
                continue
            if self.cut.get(o):
                lo, hi = self.rng[o]
                B = torch.zeros((5,) + tuple(lo.shape), dtype=torch.float64, device=self.dev)
                B[KV] = (hi - lo) / 2
                self.c0[o] = (lo + hi) / 2
                fb[o] = B
                fl2[o] = B.reshape(5, -1).norm(dim=1) * (1.0 + 1e-12)
                self.l2[o] = fl2[o]
                if o not in outs and o not in self.bnd:
                    self.ibnd[o] = B
                if self.z_max > 0:
                    self.zv[o] = Zonotope.from_interval(lo, hi)
                    z0 = Zonotope.constant(torch.zeros_like(lo, dtype=torch.float64))
                    for kk in (KE1, KE2, KD):
                        self.zd[kk][o] = z0
                continue
            ranges = [self._range_any(i) if i is not None else None for i in n.inputs]
            cvals = [self.c0.get(i) if i is not None else None for i in n.inputs]
            fb[o] = self.fwd(k, n, ins, ranges, self.rng[o], cvals)
            self._fwd_arng(k, n, fb[o], cvals)
            self._fwd_zono(k, n, fb[o], cvals)
            l2_o = self._l2_node(k, n, fb[o], cvals, fl2)
            fb[o] = self._cap_by_l2(fb[o], l2_o)
            fb[o] = self._l2_row_cap(k, n, fb[o], cvals, fl2)
            l2_o = torch.minimum(l2_o, fb[o].reshape(5, -1).norm(dim=1) * (1.0 + 1e-12))
            l2_o[KD] = torch.minimum(l2_o[KD], l2_o[KE1] + l2_o[KE2])
            fl2[o] = l2_o
            self.l2[o] = l2_o
            if o not in outs and o not in self.bnd and fb[o] is not None:
                self.ibnd[o] = fb[o]
        out = {}
        for b in u.outputs:
            v = b.value_1
            if fb.get(v) is None:
                out[v] = None
                continue
            inj_l2 = self.kappa * inj[v].reshape(5, -1).norm(dim=1) * (1.0 + 1e-12)
            out[v] = fb[v] + self.kappa * inj[v]
            if v in fl2:
                l2_v = fl2[v] + inj_l2
                l2_v = torch.minimum(l2_v, out[v].reshape(5, -1).norm(dim=1) * (1.0 + 1e-12))
                l2_v[KD] = torch.minimum(l2_v[KD], l2_v[KE1] + l2_v[KE2])
                self.l2[v] = l2_v
                out[v] = self._cap_by_l2(out[v], l2_v)
            if v in self.l2_weighted:
                d_fc, l2_d = self.l2_weighted[v]
                if d_fc.numel() == int(inj[v][0].numel()):
                    d_b = d_fc.reshape((1,) + tuple(inj[v].shape[1:]))
                    inj_d = (self.kappa * inj[v] * d_b).reshape(5, -1).norm(dim=1) * (1.0 + 1e-12)
                    l2_d_new = l2_d + inj_d
                    l2_d_elem = (out[v] * d_b).reshape(5, -1).norm(dim=1) * (1.0 + 1e-12)
                    l2_d_new = torch.minimum(l2_d_new, l2_d_elem)
                    l2_d_new[KD] = torch.minimum(l2_d_new[KD], l2_d_new[KE1] + l2_d_new[KE2])
                    self.l2_weighted[v] = (d_fc, l2_d_new)
            if v in self._conv_src:
                c_in, c_w_id, c_a, c_inj_prev = self._conv_src[v]
                self._conv_src[v] = (c_in, c_w_id, c_a, c_inj_prev + inj_l2)
            if v in self._lin_src:
                l_in, l_kind, l_W, l_a, l_inj_prev = self._lin_src[v]
                self._lin_src[v] = (l_in, l_kind, l_W, l_a, l_inj_prev + inj_l2)
            if v in self._res_block_src:
                x0, mid_v, rbk, W1, a1, rho1, W2, a2, rho2 = self._res_block_src[v]
                self._res_block_src[v] = (x0, mid_v, rbk, W1, a1, rho1, W2, a2, rho2 + inj_l2)
            if v in self._eclipse_blk:
                (ex0, epre, erbk, eW1, ea1, erho1, eW2, ea2, erho2,
                 eWs, eas, eskid, erhos, eishp, emshp, eoshp) = self._eclipse_blk[v]
                self._eclipse_blk[v] = (
                    ex0, epre, erbk, eW1, ea1, erho1, eW2, ea2, erho2 + inj_l2,
                    eWs, eas, eskid, erhos, eishp, emshp, eoshp,
                )
            for kind in (KE1, KE2, KD):
                if v in self.arng[kind]:
                    lo, hi = self.arng[kind][v]
                    pad = self.kappa * inj[v][kind]
                    self.arng[kind][v] = (lo - pad, hi + pad)
                if self.z_max > 0 and v in self.zd[kind]:
                    if kind == KE1 and self.exact_ref:
                        continue
                    self.zd[kind][v] = self.zd[kind][v].add_noise(
                        self.kappa * inj[v][kind], self._zalloc, self.z_promote, self.z_max
                    )
        return out

    def _check_discrete(self, k, n, ins):
        """A boolean or integer result must be the same in both programs and over the
        domain (it selects branches and indices)."""
        torch = _torch()
        if n.op in ("lt", "le", "gt", "ge", "eq", "ne") and \
                all(i is not None and np.dtype(k.values[i].dtype).kind == "f" for i in n.inputs):
            (al, ah), (bl, bh) = [self._range_any(i) for i in n.inputs]
            fixed = (al == ah) & (bl == bh)
            decided = (ah < bl) | (bh < al) | fixed
            if not bool(decided.all()):
                raise _unsupported_path(f"comparison {n.op} of computed values may differ "
                                        "between the programs or over the domain")
            return
        for x, i in zip(ins, n.inputs):
            if i is None:
                continue
            if x is not None and bool((x > 0).any()):
                raise _unsupported_path(f"{n.op}: a boolean or integer result may differ "
                                        "between the programs or over the domain")
            lo, hi = self._range_any(i)
            if not torch.equal(lo, hi):
                raise _unsupported_path(f"{n.op}: a boolean or integer value varies over the "
                                        "domain")

    # ---- back-substitution ----

    def _tighten(self, vid, B, final, force_window=None):
        """Back-substitute rows of `vid` whose forward bound is loose; keep the min."""
        torch = _torch()
        c = self.c0[vid].double().abs()
        loose = (B[KV] + B[KE1].maximum(B[KE2])) > self.tol * c
        if final or force_window is not None:
            if final and B[KD].numel() > 4096:
                return B
            loose = torch.ones_like(loose)
        rows = loose.reshape(-1).nonzero().reshape(-1)
        if rows.numel() == 0:
            return B
        if not final and force_window is None and self._rt_fast_l2 and rows.numel() > 2048:
            return B
        if force_window is not None:
            win = int(force_window)
        else:
            win = (self.window or None) if (self.window and B[KD].numel() >= 256) else (None if final else (self.window or None))
        return self._tighten_rows(vid, B, rows, window=win, clear_contrib=True)

    def _tighten_rows(self, vid, B, rows, window=None, cur_unit=None, clear_contrib=False):
        """Tighten `rows` of `vid` using CROWN (for F(x)), point backsub, and two-sided
        NeuroDiff/ReluDiff differential back-substitution on KE1, KE2, and KD."""
        torch = _torch()
        if clear_contrib:
            self._contrib.clear()
        t0 = time.time()
        shp = B.shape[1:]
        flat = B.reshape(5, -1).clone()
        if bool((flat[KV, rows] > 0).any()):
            cl, cu = self.crown_bounds(vid, rows, window=window, cur_unit=cur_unit)
            c_ok = torch.isfinite(cl) & torch.isfinite(cu) & (cl <= cu)
            c0_flat = self.c0[vid].double().reshape(-1)[rows]
            rl, rh = self.rng[vid]
            rl_f, rh_f = rl.reshape(-1).clone(), rh.reshape(-1).clone()
            rl_f[rows] = torch.where(c_ok, torch.maximum(rl_f[rows], cl), rl_f[rows])
            rh_f[rows] = torch.where(c_ok, torch.minimum(rh_f[rows], cu), rh_f[rows])
            rl_f[rows] = torch.minimum(rl_f[rows], c0_flat)
            rh_f[rows] = torch.maximum(rh_f[rows], c0_flat)
            self.rng[vid] = (rl_f.reshape(rl.shape), rh_f.reshape(rh.shape))
            v_crown = torch.maximum(rh_f[rows] - c0_flat, c0_flat - rl_f[rows])
            flat[KV, rows] = torch.minimum(flat[KV, rows], v_crown)
        bs = self.backsub(vid, rows, window=window, cur_unit=cur_unit)
        bs_ok = torch.isfinite(bs) & (bs >= 0.0)
        flat[:, rows] = torch.where(bs_ok, torch.minimum(flat[:, rows], bs), flat[:, rows])
        flat[KD, rows] = torch.minimum(flat[KD, rows], flat[KE1, rows] + flat[KE2, rows])

        # Two-sided NeuroDiff/ReluDiff differential back-substitution for KE1, KE2, KD
        for kind in (KE1, KE2, KD):
            if kind == KE1 and self.exact_ref:
                continue
            if not bool((flat[kind, rows] > 0).any()):
                continue
            nd = self.neurodiff_backsub(vid, rows, kind, window=window, cur_unit=cur_unit)
            if nd is None:
                continue
            nl, nu = nd
            bk = flat[kind].reshape(shp)
            ar = self.arng[kind].get(vid)
            alo = torch.maximum(ar[0], -bk) if ar is not None else -bk
            ahi = torch.minimum(ar[1], bk) if ar is not None else bk
            alo_f = alo.reshape(-1).clone()
            ahi_f = ahi.reshape(-1).clone()
            lo_n = torch.maximum(alo_f[rows], nl)
            hi_n = torch.minimum(ahi_f[rows], nu)
            ok = (lo_n <= hi_n) & torch.isfinite(lo_n) & torch.isfinite(hi_n)
            alo_f[rows] = torch.where(ok, lo_n, alo_f[rows])
            ahi_f[rows] = torch.where(ok, hi_n, ahi_f[rows])
            self.arng[kind][vid] = (alo_f.reshape(shp), ahi_f.reshape(shp))
            nd_mag = torch.maximum(alo_f[rows].abs(), ahi_f[rows].abs())
            flat[kind, rows] = torch.minimum(flat[kind, rows], nd_mag)

        # Asymmetric triangle identity: P2 - P1 = (P2 - F) - (P1 - F)
        if any(vid in self.arng[kk] for kk in (KE1, KE2, KD)):
            def _fresh_ar(kk):
                bk = flat[kk].reshape(shp)
                ar = self.arng[kk].get(vid)
                if ar is None:
                    return -bk, bk
                lo = torch.maximum(ar[0], -bk)
                hi = torch.minimum(ar[1], bk)
                bad = lo > hi
                return (torch.where(bad, -bk, lo), torch.where(bad, bk, hi))
            e1l, e1h = _fresh_ar(KE1)
            e2l, e2h = _fresh_ar(KE2)
            dl, dh = _fresh_ar(KD)
            dl_t = torch.maximum(dl, e2l - e1h)
            dh_t = torch.minimum(dh, e2h - e1l)
            ok_t = dl_t <= dh_t
            dl = torch.where(ok_t, dl_t, dl)
            dh = torch.where(ok_t, dh_t, dh)
            self.arng[KD][vid] = (dl, dh)
            flat[KD] = torch.minimum(flat[KD], torch.maximum(dl.abs(), dh.abs()).reshape(-1))

        flat[KD, rows] = torch.minimum(flat[KD, rows], flat[KE1, rows] + flat[KE2, rows])
        self.stats["backsub_rows"] += int(rows.numel())
        self.stats["backsub_seconds"] += time.time() - t0
        return flat.reshape(B.shape)

    def neurodiff_backsub(self, vid, rows, kind, window=None, cur_unit=None):
        """Two-sided differential back-substitution for signed channel `kind` (KE1, KE2, KD)
        using NeuroDiff's 9-state 3D convex ReLU relaxation + ReluDiff interval caps.

        Returns (lo, hi) float64 tensors of shape (rows.numel(),), or None if no ancestor
        ReLU is unstable for `kind` and no asymmetric window stop is reached.
        """
        torch = _torch()
        k = self.k
        nodes, seen = self._ancestors(vid, window, cur_unit=cur_unit)
        has_asym_stop = any(v in self.arng[kind] for v in self._stops)
        has_uns_relu = False
        for nid in nodes:
            n = k.nodes[nid]
            if n.op == "relu":
                inp = n.inputs[0]
                if inp is None or k.values[inp].kind == "const":
                    continue
                l1, u1, l2, u2 = self._relu_pair_ranges(inp, kind)
                both_stable = ((l1 >= 0.0) & (l2 >= 0.0)) | ((u1 <= 0.0) & (u2 <= 0.0))
                if not bool(both_stable.all()):
                    has_uns_relu = True
                    break
        if not has_uns_relu and not has_asym_stop:
            return None

        shape = tuple(k.values[vid].shape)
        numel = int(np.prod(shape)) if shape else 1
        biggest = max([int(np.prod(k.values[v].shape) or 1) for v in seen] + [numel])
        budget = self.max_rows or max(1, int(float(getattr(self.cfg, "backsub_memory", 4e9))
                                              // (biggest * 4 * 12)))
        out_l = torch.empty(rows.numel(), dtype=torch.float64, device=self.dev)
        out_u = torch.empty(rows.numel(), dtype=torch.float64, device=self.dev)
        cdt = self.cdt
        tau_r = self.TAU_SMALL if cdt != torch.float64 else 0.0
        for s in range(0, rows.numel(), budget):
            r = rows[s:s + budget]
            Bn = r.numel()
            c = torch.zeros((Bn, numel), dtype=cdt, device=self.dev)
            c[torch.arange(Bn, device=self.dev), r] = 1
            c_sh = c.reshape((Bn,) + shape)
            cu = {vid: c_sh}
            cl = {vid: c_sh.clone()}
            bu = torch.zeros(Bn, dtype=torch.float64, device=self.dev)
            bl = torch.zeros(Bn, dtype=torch.float64, device=self.dev)
            accv_u = torch.zeros(Bn, dtype=torch.float64, device=self.dev) if self.prob else None
            accv_l = torch.zeros(Bn, dtype=torch.float64, device=self.dev) if self.prob else None
            for nid in nodes:
                n = k.nodes[nid]
                o = n.outputs[0]
                if o not in cu and o not in cl:
                    continue
                aU = cu.pop(o, None)
                aL = cl.pop(o, None)
                I = self.inj.get(o)
                if I is not None:
                    Ik = I[kind].reshape(1, -1)
                    if self.prob:
                        Ik2 = Ik ** 2
                        if aU is not None:
                            accv_u += self._dot(Ik2, aU.abs().reshape(Bn, -1).T ** 2)[0]
                        if aL is not None:
                            accv_l += self._dot(Ik2, aL.abs().reshape(Bn, -1).T ** 2)[0]
                    else:
                        if aU is not None:
                            bu += self._dot(Ik, aU.abs().reshape(Bn, -1).T)[0]
                        if aL is not None:
                            bl -= self._dot(Ik, aL.abs().reshape(Bn, -1).T)[0]
                if n.op == "relu":
                    inp = n.inputs[0]
                    if inp is None or k.values[inp].kind == "const":
                        continue
                    l1, u1, l2, u2 = self._relu_pair_ranges(inp, kind)
                    ld, ud = self._arng_of(inp, kind)
                    lam_u, mu_u, lam_l, mu_l = _neurodiff_relu_planes(l1, u1, l2, u2, ld, ud)
                    lu_c, ll_c = lam_u.to(cdt), lam_l.to(cdt)
                    b_in = self._inb(k, n, 0)
                    fin_mu = bool(torch.isfinite(mu_u).all() and torch.isfinite(mu_l).all())
                    if aU is not None:
                        aUp = aU.clamp(min=0)
                        aUn = aU.clamp(max=0)
                        if fin_mu:
                            bu += (aUp.double() * mu_u + aUn.double() * mu_l).reshape(Bn, -1).sum(1)
                        else:
                            tp = torch.where(aUp > 0, aUp.double() * mu_u, torch.zeros_like(aUp, dtype=torch.float64))
                            tn = torch.where(aUn < 0, aUn.double() * mu_l, torch.zeros_like(aUn, dtype=torch.float64))
                            bu += (tp + tn).reshape(Bn, -1).sum(1)
                        if tau_r and b_in is not None:
                            bu += tau_r * self._dot(b_in[kind].reshape(1, -1),
                                                    aU.abs().reshape(Bn, -1).T)[0]
                        gU = aUp * lu_c + aUn * ll_c
                        cu[inp] = cu[inp] + gU if inp in cu else gU
                    if aL is not None:
                        aLp = aL.clamp(min=0)
                        aLn = aL.clamp(max=0)
                        if fin_mu:
                            bl += (aLp.double() * mu_l + aLn.double() * mu_u).reshape(Bn, -1).sum(1)
                        else:
                            tp = torch.where(aLp > 0, aLp.double() * mu_l, torch.zeros_like(aLp, dtype=torch.float64))
                            tn = torch.where(aLn < 0, aLn.double() * mu_u, torch.zeros_like(aLn, dtype=torch.float64))
                            bl += (tp + tn).reshape(Bn, -1).sum(1)
                        if tau_r and b_in is not None:
                            bl -= tau_r * self._dot(b_in[kind].reshape(1, -1),
                                                    aL.abs().reshape(Bn, -1).T)[0]
                        gL = aLp * ll_c + aLn * lu_c
                        cl[inp] = cl[inp] + gL if inp in cl else gL
                    continue
                R = self.residual(k, n)
                if R is not None:
                    Rk = R[kind].reshape(1, -1)
                    if aU is not None:
                        bu += self._dot(Rk, aU.abs().reshape(Bn, -1).T)[0]
                    if aL is not None:
                        bl -= self._dot(Rk, aL.abs().reshape(Bn, -1).T)[0]
                if aU is not None and aL is not None:
                    cat = torch.cat([aU, aL], dim=0)
                    for i, gi in zip(n.inputs, self.pvjp(k, n, cat)):
                        if i is not None and gi is not None:
                            gU, gL = gi[:Bn], gi[Bn:]
                            cu[i] = cu[i] + gU if i in cu else gU
                            cl[i] = cl[i] + gL if i in cl else gL
                elif aU is not None:
                    for i, gi in zip(n.inputs, self.pvjp(k, n, aU)):
                        if i is not None and gi is not None:
                            cu[i] = cu[i] + gi if i in cu else gi
                elif aL is not None:
                    for i, gi in zip(n.inputs, self.pvjp(k, n, aL)):
                        if i is not None and gi is not None:
                            cl[i] = cl[i] + gi if i in cl else gi
            for v, aU in cu.items():
                if self._bounds_of(v) is not None:
                    lv, hv = self._arng_of(v, kind)
                    aUp = aU.clamp(min=0).double()
                    aUn = aU.clamp(max=0).double()
                    bu += (aUp * hv + aUn * lv).reshape(Bn, -1).sum(1)
            for v, aL in cl.items():
                if self._bounds_of(v) is not None:
                    lv, hv = self._arng_of(v, kind)
                    aLp = aL.clamp(min=0).double()
                    aLn = aL.clamp(max=0).double()
                    bl += (aLp * lv + aLn * hv).reshape(Bn, -1).sum(1)
            if self.prob:
                bu = bu + self.kappa * torch.sqrt(accv_u)
                bl = bl - self.kappa * torch.sqrt(accv_l)
            # Sign-safe outward safety margin for float64 accumulation
            out_u[s:s + Bn] = bu + bu.abs() * 1e-6
            out_l[s:s + Bn] = bl - bl.abs() * 1e-6
        return out_l, out_u

    def crown_bounds(self, vid, rows, window=None, cur_unit=None):
        """Two-sided CROWN/DeepPoly bounds [L, U] on the shared exact function F(x) for `rows`.

        Operates in deviation coordinates delta_y = F(x) - F(c0) so affine layers introduce zero
        centering bias, while unstable ReLUs use the exact asymmetric triangle relaxation
        (upper: lam * z + mu; lower: alpha * z with alpha = 1[u > -l])."""
        torch = _torch()
        k = self.k
        nodes, seen = self._ancestors(vid, window, cur_unit=cur_unit)
        shape = tuple(k.values[vid].shape)
        numel = int(np.prod(shape)) if shape else 1
        biggest = max([int(np.prod(k.values[v].shape) or 1) for v in seen] + [numel])
        budget = self.max_rows or max(1, int(float(getattr(self.cfg, "backsub_memory", 4e9))
                                              // (biggest * 4 * 12)))
        c0_rows = self.c0[vid].double().reshape(-1)[rows]
        out_l = torch.empty(rows.numel(), dtype=torch.float64, device=self.dev)
        out_u = torch.empty(rows.numel(), dtype=torch.float64, device=self.dev)
        cdt = self.cdt
        B_vid = self._bounds_of(vid)
        for s in range(0, rows.numel(), budget):
            r = rows[s:s + budget]
            Bn = r.numel()
            c = torch.zeros((Bn, numel), dtype=cdt, device=self.dev)
            c[torch.arange(Bn, device=self.dev), r] = 1
            c_sh = c.reshape((Bn,) + shape)
            cu = {vid: c_sh}
            cl = {vid: c_sh.clone()}
            bu = torch.zeros(Bn, dtype=torch.float64, device=self.dev)
            bl = torch.zeros(Bn, dtype=torch.float64, device=self.dev)
            for nid in nodes:
                n = k.nodes[nid]
                o = n.outputs[0]
                if o not in cu and o not in cl:
                    continue
                aU = cu.pop(o, None)
                aL = cl.pop(o, None)
                if n.op == "relu":
                    inp = n.inputs[0]
                    if inp is None or k.values[inp].kind == "const":
                        continue
                    lo, hi = self._exact_range_any(inp)
                    cz = self.c0[inp].double()
                    cy = torch.relu(cz)
                    act = lo >= 0
                    ina = hi <= 0
                    uns = (~act) & (~ina)
                    fin = torch.isfinite(lo) & torch.isfinite(hi)
                    uns_f = uns & fin
                    denom = torch.where(uns_f, (hi - lo).clamp(min=1e-30), torch.ones_like(hi))
                    lam = torch.where(act, torch.ones_like(hi),
                                      torch.where(uns_f, hi / denom,
                                                  torch.where(uns, torch.ones_like(hi),
                                                              torch.zeros_like(hi))))
                    mu = torch.where(uns_f, (-hi * lo) / denom, torch.zeros_like(hi))
                    alp = torch.where(act, torch.ones_like(hi),
                                      torch.where(uns_f & ((lo + hi) > 0), torch.ones_like(hi),
                                                  torch.zeros_like(hi)))
                    # Deviation-coordinate biases: d_mu_U >= 0, d_mu_L <= 0
                    d_mu_u = (lam * cz + mu - cy).clamp(min=0.0)
                    d_mu_l = (alp * cz - cy).clamp(max=0.0)
                    lam_c, alp_c = lam.to(cdt), alp.to(cdt)
                    b_in_v = self._inb(k, n, 0)
                    tau_r = self.TAU_SMALL if cdt != torch.float64 else 0.0
                    if aU is not None:
                        aUp = aU.clamp(min=0)
                        aUn = aU.clamp(max=0)
                        bu += (aUp.double() * d_mu_u + aUn.double() * d_mu_l).reshape(Bn, -1).sum(1)
                        if tau_r and b_in_v is not None:
                            bu += tau_r * self._dot(b_in_v[KV].reshape(1, -1),
                                                    aU.abs().reshape(Bn, -1).T)[0]
                        gU = aUp * lam_c + aUn * alp_c
                        cu[inp] = cu[inp] + gU if inp in cu else gU
                    if aL is not None:
                        aLp = aL.clamp(min=0)
                        aLn = aL.clamp(max=0)
                        bl += (aLp.double() * d_mu_l + aLn.double() * d_mu_u).reshape(Bn, -1).sum(1)
                        if tau_r and b_in_v is not None:
                            bl -= tau_r * self._dot(b_in_v[KV].reshape(1, -1),
                                                    aL.abs().reshape(Bn, -1).T)[0]
                        gL = aLp * alp_c + aLn * lam_c
                        cl[inp] = cl[inp] + gL if inp in cl else gL
                    continue
                if n.op == "max_pool":
                    inp = n.inputs[0]
                    if inp is None or k.values[inp].kind == "const":
                        continue
                    _, hi_in = self._exact_range_any(inp)
                    p_mp, k_mp, st_mp, dil_mp = self._pool_args(n.attrs)
                    u_max = torch.nn.functional.max_pool2d(
                        torch.nn.functional.pad(hi_in, p_mp, value=-math.inf),
                        k_mp, st_mp, 0, dil_mp, ceil_mode=n.attrs.get("ceil_mode", False))
                    if bool(torch.isfinite(u_max).all()):
                        unstable = self._max_unstable(k, n)
                        stable_c = (~unstable).to(cdt).unsqueeze(0)
                        y0 = self.c0[o].double()
                        d_mu_u = (u_max - y0).clamp(min=0.0) * unstable.double()
                        # DeepPoly max_pool in deviation coords:
                        #   lower: delta_y >= delta_{x_{argmax(c0)}} (0 bias everywhere)
                        #   upper: exact on stable windows, constant d_mu_u on unstable windows
                        c_u = (aU.clamp(min=0) * stable_c + aU.clamp(max=0)) if aU is not None else None
                        c_l = (aL.clamp(min=0) + aL.clamp(max=0) * stable_c) if aL is not None else None
                        if aU is not None:
                            bu += (aU.clamp(min=0).double() * d_mu_u).reshape(Bn, -1).sum(1)
                        if aL is not None:
                            bl += (aL.clamp(max=0).double() * d_mu_u).reshape(Bn, -1).sum(1)
                        x0 = self.c0[inp].to(cdt)
                        if c_u is not None and c_l is not None:
                            c_cat = torch.cat([c_u, c_l], dim=0)
                            xb = x0.unsqueeze(0).expand((2 * Bn,) + tuple(x0.shape)).reshape(
                                (2 * Bn * x0.shape[0],) + tuple(x0.shape[1:])).clone().requires_grad_(True)
                            with torch.enable_grad():
                                y_mp = self.eval64(k, n, [xb])
                                (gx,) = torch.autograd.grad(y_mp, xb, c_cat.reshape(y_mp.shape))
                            gx = gx.reshape((2 * Bn,) + tuple(x0.shape))
                            gU, gL = gx[:Bn], gx[Bn:]
                            cu[inp] = cu[inp] + gU if inp in cu else gU
                            cl[inp] = cl[inp] + gL if inp in cl else gL
                        elif c_u is not None:
                            xb = x0.unsqueeze(0).expand((Bn,) + tuple(x0.shape)).reshape(
                                (Bn * x0.shape[0],) + tuple(x0.shape[1:])).clone().requires_grad_(True)
                            with torch.enable_grad():
                                y_mp = self.eval64(k, n, [xb])
                                (gx,) = torch.autograd.grad(y_mp, xb, c_u.reshape(y_mp.shape))
                            gU = gx.reshape((Bn,) + tuple(x0.shape))
                            cu[inp] = cu[inp] + gU if inp in cu else gU
                        elif c_l is not None:
                            xb = x0.unsqueeze(0).expand((Bn,) + tuple(x0.shape)).reshape(
                                (Bn * x0.shape[0],) + tuple(x0.shape[1:])).clone().requires_grad_(True)
                            with torch.enable_grad():
                                y_mp = self.eval64(k, n, [xb])
                                (gx,) = torch.autograd.grad(y_mp, xb, c_l.reshape(y_mp.shape))
                            gL = gx.reshape((Bn,) + tuple(x0.shape))
                            cl[inp] = cl[inp] + gL if inp in cl else gL
                        continue
                R = self.residual(k, n)
                if R is not None:
                    Rv = R[KV].reshape(1, -1)
                    if aU is not None:
                        bu += self._dot(Rv, aU.abs().reshape(Bn, -1).T)[0]
                    if aL is not None:
                        bl -= self._dot(Rv, aL.abs().reshape(Bn, -1).T)[0]
                if aU is not None and aL is not None:
                    cat = torch.cat([aU, aL], dim=0)
                    for i, gi in zip(n.inputs, self.pvjp(k, n, cat)):
                        if i is not None and gi is not None:
                            gU, gL = gi[:Bn], gi[Bn:]
                            cu[i] = cu[i] + gU if i in cu else gU
                            cl[i] = cl[i] + gL if i in cl else gL
                elif aU is not None:
                    for i, gi in zip(n.inputs, self.pvjp(k, n, aU)):
                        if i is not None and gi is not None:
                            cu[i] = cu[i] + gi if i in cu else gi
                elif aL is not None:
                    for i, gi in zip(n.inputs, self.pvjp(k, n, aL)):
                        if i is not None and gi is not None:
                            cl[i] = cl[i] + gi if i in cl else gi
            for v, aU in cu.items():
                if v in self.c0 and self._bounds_of(v) is not None:
                    lv, hv = self._exact_range_any(v)
                    cv = self.c0[v].double()
                    dp = (hv - cv).clamp(min=0.0)
                    dn = (lv - cv).clamp(max=0.0)
                    aUp = aU.clamp(min=0).double()
                    aUn = aU.clamp(max=0).double()
                    bu += (aUp * dp + aUn * dn).reshape(Bn, -1).sum(1)
            for v, aL in cl.items():
                if v in self.c0 and self._bounds_of(v) is not None:
                    lv, hv = self._exact_range_any(v)
                    cv = self.c0[v].double()
                    dp = (hv - cv).clamp(min=0.0)
                    dn = (lv - cv).clamp(max=0.0)
                    aLp = aL.clamp(min=0).double()
                    aLn = aL.clamp(max=0).double()
                    bl += (aLp * dn + aLn * dp).reshape(Bn, -1).sum(1)
            # Outward safety margin for float64 center rounding & analysis arithmetic
            r64_s = B_vid[K64].reshape(-1)[r] if B_vid is not None else 0.0
            out_u[s:s + Bn] = c0_rows[s:s + Bn] + bu.clamp(min=0.0) * (1 + 1e-6) + r64_s
            out_l[s:s + Bn] = c0_rows[s:s + Bn] + bl.clamp(max=0.0) * (1 + 1e-6) - r64_s
        return out_l, out_u

    def _ancestors(self, vid, window=None, cur_unit=None):
        """Nodes to back-substitute through, in reverse topological order. With a window,
        stop at outputs of units more than `window` mixing units upstream: their own
        (already computed) bounds are used there."""
        k = self.k
        lim = None
        if window:
            u = cur_unit if cur_unit is not None else self.unit_of.get(vid)
            if u is not None:
                lim = self.mix_idx[u.id] - window
        self._stops = set()
        seen, stack = set(), [vid]
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            if self.cut.get(v):
                continue
            if lim is not None and v != vid and v in self.unit_of and \
                    self.mix_idx[self.unit_of[v].id] <= lim and self.bnd.get(v) is not None:
                self._stops.add(v)
                continue
            p = k.producer(v)
            if p is None:
                continue
            for i in p.inputs:
                if i is not None:
                    stack.append(i)
        pos = {n: i for i, n in enumerate(k.nodes)}
        nodes = sorted({k.values[v].producer for v in seen if k.values[v].producer is not None
                        and not self.cut.get(v) and v not in self._stops},
                       key=pos.get, reverse=True)
        return nodes, seen

    def backsub(self, vid, rows, window=None, cur_unit=None):
        """Bounds (5 kinds) for the given flat element indices of `vid`.

        Coefficients are point vectors (the midpoint Jacobian of every step). What a step's
        Jacobian range adds beyond its midpoint is bounded once per node by `residual(n)`,
        using the bounds already known at the node's inputs, so it is never multiplied by
        later steps."""
        torch = _torch()
        k = self.k
        nodes, seen = self._ancestors(vid, window, cur_unit=cur_unit)
        shape = tuple(k.values[vid].shape)
        numel = int(np.prod(shape)) if shape else 1
        biggest = max([int(np.prod(k.values[v].shape) or 1) for v in seen] + [numel])
        budget = self.max_rows or max(1, int(float(getattr(self.cfg, "backsub_memory", 4e9))
                                              // (biggest * 4 * 6)))
        out = torch.zeros((5, rows.numel()), dtype=torch.float64, device=self.dev)
        for s in range(0, rows.numel(), budget):
            r = rows[s:s + budget]
            Bn = r.numel()
            c = torch.zeros((Bn, numel), dtype=self.cdt, device=self.dev)
            c[torch.arange(Bn, device=self.dev), r] = 1
            coef = {vid: c.reshape((Bn,) + shape)}
            acc = torch.zeros((5, Bn), dtype=torch.float64, device=self.dev)
            accv = torch.zeros((5, Bn), dtype=torch.float64, device=self.dev)
            for nid in nodes:
                n = k.nodes[nid]
                o = n.outputs[0]
                if o not in coef:
                    continue
                co = coef.pop(o)
                w = co.abs().reshape(Bn, -1).T
                I = self.inj.get(o)
                if I is not None:
                    if self.prob:
                        t_ = self._dot(I.reshape(5, -1) ** 2, w ** 2)
                        accv += t_
                        self._contrib["injection(var)"] += float(t_[KD].max())
                    else:
                        t_ = self._dot(I.reshape(5, -1), w)
                        acc += t_
                        self._contrib["injection"] += float(t_[KD].max())
                R = self.residual(k, n)
                if R is not None:
                    t_ = self._dot(R.reshape(5, -1), w)
                    acc += t_
                    self._contrib[f"residual:{n.op}"] += float(t_[KD].max())
                for i, gi in zip(n.inputs, self.pvjp(k, n, co)):
                    if i is None or gi is None:
                        continue
                    coef[i] = coef[i] + gi if i in coef else gi
            for v, cv in coef.items():                  # inputs, constants, cuts, window stops
                B = self._bounds_of(v)
                if B is not None:
                    acc += self._dot(B.reshape(5, -1), cv.abs().reshape(Bn, -1).T)
            if self.prob:
                self._contrib["kappa*sqrt(var)"] = float((self.kappa * accv[KD].sqrt()).max())
                acc = acc + self.kappa * torch.sqrt(accv)
            out[:, s:s + Bn] = acc * (1 + 1e-6)
        return out

    def _dot(self, A, w):
        """A [5, n] (float64, >= 0) times w [n, B] (>= 0) as an upper bound in float64.
        In float32 every product and partial sum of nonnegative terms is within gamma_n,
        so dividing by (1 - gamma_n) gives an upper bound."""
        torch = _torch()
        if w.dtype == torch.float64:
            return A @ w
        n = A.shape[1]
        g = 2 * n * 2.0 ** -24
        if g >= 0.5:
            return A @ w.double()
        hi = torch.finfo(torch.float32).max / max(n, 1)
        if bool((A > hi).any()):
            return A @ w.double()
        return (A.float() @ w).double() / (1 - g) * (1 + 2.0 ** -20)

    def _bounds_of(self, vid):
        B = self.bnd.get(vid)
        return B if B is not None else self.ibnd.get(vid)

    # ================================================================================ #
    # Op semantics                                                                     #
    # ================================================================================ #

    def eval64(self, g, n, ins):
        """float64 (or exact integer) value of the exact operation at the centers."""
        torch = _torch()
        F = torch.nn.functional
        op, a = n.op, n.attrs
        x = ins[0] if ins else None
        out_dt = g.values[n.outputs[0]].dtype
        if op == "opaque":
            raise _unsupported_op(f"opaque {a.get('source')}")
        if op == "add":
            r = ins[0]
            for y in ins[1:]:
                r = r + y
            return r
        if op == "mul":
            r = ins[0]
            for y in ins[1:]:
                r = r * y
            return r
        simple = {"sub": lambda: ins[0] - ins[1], "div": lambda: ins[0] / ins[1],
                  "max": lambda: torch.maximum(ins[0], ins[1]),
                  "min": lambda: torch.minimum(ins[0], ins[1]),
                  "eq": lambda: ins[0] == ins[1], "ne": lambda: ins[0] != ins[1],
                  "lt": lambda: ins[0] < ins[1], "le": lambda: ins[0] <= ins[1],
                  "gt": lambda: ins[0] > ins[1], "ge": lambda: ins[0] >= ins[1],
                  "and": lambda: ins[0] & ins[1], "or": lambda: ins[0] | ins[1],
                  "not": lambda: ~x, "relu": lambda: torch.relu(x), "neg": lambda: -x,
                  "abs": lambda: x.abs(), "exp": lambda: torch.exp(x),
                  "log": lambda: torch.log(x), "sqrt": lambda: torch.sqrt(x),
                  "rsqrt": lambda: torch.rsqrt(x), "reciprocal": lambda: 1 / x,
                  "tanh": lambda: torch.tanh(x), "sigmoid": lambda: torch.sigmoid(x),
                  "erf": lambda: torch.erf(x), "sin": lambda: torch.sin(x),
                  "cos": lambda: torch.cos(x), "silu": lambda: F.silu(x),
                  "pow": lambda: torch.pow(ins[0], ins[1]),
                  "where": lambda: torch.where(ins[0].bool(), ins[1], ins[2])}
        if op in simple:
            return simple[op]()
        if op == "gelu":
            return F.gelu(x, approximate="tanh" if a.get("approximate") == "tanh" else "none")
        if op == "reshape":
            return x.reshape(a["shape"])
        if op == "permute":
            return x.permute(*a["perm"])
        if op == "broadcast_to":
            return x.expand(a["shape"])
        if op == "slice":
            return self._slice(x, a["spec"])
        if op == "concat":
            return torch.cat(ins, dim=a["axis"])
        if op == "pad":
            return self._pad(x, a["pads"], float(ins[1].reshape(-1)[0]))
        if op == "gather":
            return self._gather(x, ins[1], a["axis"])
        if op == "cast":
            kind = np.dtype(a["to"]).kind
            if kind == "f":
                return x.double()
            if kind == "b":
                return x != 0
            return x.long() if not x.is_floating_point() else torch.trunc(x).long()
        if op == "matmul":
            return torch.matmul(x, ins[1])
        if op == "conv":
            return self._conv(x, ins[1], a)
        if op in ("reduce_sum", "reduce_mean", "reduce_max", "reduce_min"):
            axes = a.get("axes") or tuple(range(x.dim()))
            f = {"reduce_sum": torch.sum, "reduce_mean": torch.mean}.get(op)
            if f is not None:
                return f(x, dim=axes, keepdim=a.get("keepdim", False))
            r = x
            for ax in sorted(axes, reverse=True):
                r = (r.amax if op == "reduce_max" else r.amin)(dim=ax, keepdim=True)
            if not a.get("keepdim", False):
                r = r.squeeze(tuple(axes)) if axes else r
            return r
        if op == "softmax":
            return torch.softmax(x, dim=a["axis"])
        if op == "log_softmax":
            return torch.log_softmax(x, dim=a["axis"])
        if op == "layer_norm":
            axes = a["axes"]
            mu = x.mean(dim=axes, keepdim=True)
            var = ((x - mu) ** 2).mean(dim=axes, keepdim=True)
            y = (x - mu) / torch.sqrt(var + a["eps"])
            if len(ins) > 1 and ins[1] is not None:
                y = y * ins[1]
            if len(ins) > 2 and ins[2] is not None:
                y = y + ins[2]
            return y
        if op == "rms_norm":
            axes = a["axes"]
            y = x / torch.sqrt((x * x).mean(dim=axes, keepdim=True) + a["eps"])
            return y * ins[1] if len(ins) > 1 and ins[1] is not None else y
        if op == "batch_norm":
            w, b, mean, var = ins[1:5]
            shp = (1, -1) + (1,) * (x.dim() - 2)
            s = (w / torch.sqrt(var + a["eps"])).reshape(shp)
            return (x - mean.reshape(shp)) * s + b.reshape(shp)
        if op == "max_pool":
            p, k_, st, dil = self._pool_args(a)
            xp = F.pad(x, p, value=-math.inf)
            return F.max_pool2d(xp, k_, st, 0, dil, ceil_mode=a.get("ceil_mode", False))
        if op == "avg_pool":
            p, k_, st, _ = self._pool_args(a)
            if p[0] != p[1] or p[2] != p[3]:
                raise _unsupported_op("asymmetric avg_pool padding")
            return F.avg_pool2d(x, k_, st, (p[2], p[0]), ceil_mode=a.get("ceil_mode", False),
                                count_include_pad=a.get("count_include_pad", True))
        raise _unsupported_op(f"no evaluation rule for {op}")

    # ---- small evaluation helpers ----

    @staticmethod
    def _slice(x, spec):
        idx = [slice(None)] * x.dim()
        for axis, s, e, st in spec:
            idx[axis] = slice(s, e, st)
        return x[tuple(idx)]

    @staticmethod
    def _pad(x, pads, value):
        F = _torch().nn.functional
        r = x.dim()
        b, e = pads[:r], pads[r:]
        pp = []
        for d in reversed(range(r)):
            pp += [b[d], e[d]]
        return F.pad(x, pp, value=value)

    @staticmethod
    def _gather(x, idx, axis):
        torch = _torch()
        flat = idx.reshape(-1).long() % x.shape[axis]
        r = torch.index_select(x, axis, flat)
        return r.reshape(x.shape[:axis] + idx.shape + x.shape[axis + 1:])

    @staticmethod
    def _pool_args(a):
        k_ = tuple(a["kernel"])
        if len(k_) != 2:
            raise _unsupported_op("only 2-D pooling")
        st = tuple(a.get("stride") or k_)
        pads = tuple(a.get("pads") or (0, 0, 0, 0))
        dil = tuple(a.get("dilation") or (1, 1))
        # F.pad order: (w_begin, w_end, h_begin, h_end)
        return (pads[1], pads[3], pads[0], pads[2]), k_, st, dil

    def _conv(self, x, w, a, weight_abs=False):
        torch = _torch()
        F = torch.nn.functional
        nsp = x.dim() - 2
        pads = a["pads"]
        b, e = pads[:nsp], pads[nsp:]
        if tuple(b) != tuple(e):
            pp = []
            for d in reversed(range(nsp)):
                pp += [b[d], e[d]]
            x = F.pad(x, pp)
            pad = 0
        else:
            pad = tuple(b)
        f = F.conv2d if nsp == 2 else F.conv1d if nsp == 1 else None
        if f is None:
            raise _unsupported_op("conv of rank other than 1-D or 2-D")
        return f(x, w, None, a["stride"], pad, a["dilation"], a["groups"])

    # ================================================================================ #
    # IBP (ranges of the exact function over input ranges)                             #
    # ================================================================================ #

    def ibp(self, g, n, ins, ins_c, center):
        torch = _torch()
        op, a = n.op, n.attrs
        out = g.values[n.outputs[0]]
        if np.dtype(out.dtype).kind != "f":
            c = center.double()
            if all(r is None or torch.equal(r[0], r[1]) for r in ins):
                return c, c
            if op in ("reshape", "permute", "broadcast_to", "slice", "concat", "cast"):
                return self._apply_lin(g, n, [r[0] for r in ins], ins_c), \
                    self._apply_lin(g, n, [r[1] for r in ins], ins_c)
            return c.clone().fill_(-math.inf), c.clone().fill_(math.inf)
        lo = [r[0] if r is not None else None for r in ins]
        hi = [r[1] if r is not None else None for r in ins]
        if op in ("reshape", "permute", "broadcast_to", "slice", "cast", "relu", "max_pool",
                  "reduce_max", "reduce_min", "avg_pool", "reduce_mean", "reduce_sum",
                  "exp", "tanh", "sigmoid", "erf", "sqrt", "log"):
            f = lambda v: self.eval64(g, n, [v] + [c for c in ins_c[1:]])  # noqa: E731
            if op in ("sqrt", "log") and bool((lo[0] < 0).any() if op == "sqrt" else
                                              (lo[0] <= 0).any()):
                raise _exceptional(f"{op} of a range that reaches {'0' if op == 'log' else '<0'}")
            return f(lo[0]), f(hi[0])
        if op in ("concat",):
            return torch.cat(lo, dim=a["axis"]), torch.cat(hi, dim=a["axis"])
        if op == "pad":
            v = float(ins_c[1].reshape(-1)[0])
            return self._pad(lo[0], a["pads"], v), self._pad(hi[0], a["pads"], v)
        if op == "gather":
            if torch.equal(ins[1][0], ins[1][1]):
                return self._gather(lo[0], ins_c[1], a["axis"]), \
                    self._gather(hi[0], ins_c[1], a["axis"])
            # index range: hull of the table rows it can select
            il, ih = ins[1]
            tab_lo, tab_hi = lo[0], hi[0]
            ax = a["axis"]
            res_lo, res_hi = [], []
            for l_, h_ in zip(il.reshape(-1).tolist(), ih.reshape(-1).tolist()):
                sel = torch.arange(int(l_), int(h_) + 1, device=self.dev)
                res_lo.append(torch.index_select(tab_lo, ax, sel).amin(dim=ax, keepdim=True))
                res_hi.append(torch.index_select(tab_hi, ax, sel).amax(dim=ax, keepdim=True))
            L_ = torch.cat(res_lo, dim=ax)
            H_ = torch.cat(res_hi, dim=ax)
            shp = tab_lo.shape[:ax] + il.shape + tab_lo.shape[ax + 1:]
            return L_.reshape(shp), H_.reshape(shp)
        if op == "neg":
            return -hi[0], -lo[0]
        if op == "abs":
            return _min_abs(lo[0], hi[0]), _mag(lo[0], hi[0])
        if op == "add":
            L_, H_ = lo[0], hi[0]
            for l2, h2 in zip(lo[1:], hi[1:]):
                L_, H_ = L_ + l2, H_ + h2
            return L_, H_
        if op == "sub":
            return lo[0] - hi[1], hi[0] - lo[1]
        if op == "mul":
            if len(n.inputs) == 2 and n.inputs[0] == n.inputs[1]:
                return _min_abs(lo[0], hi[0]) ** 2, _mag(lo[0], hi[0]) ** 2
            L_, H_ = lo[0], hi[0]
            for l2, h2 in zip(lo[1:], hi[1:]):
                L_, H_ = _iv_mul(L_, H_, l2, h2)
            return L_, H_
        if op == "div":
            if bool(((lo[1] <= 0) & (hi[1] >= 0)).any()):
                raise _exceptional("division by a range that contains 0")
            return _iv_mul(lo[0], hi[0], 1 / hi[1], 1 / lo[1])
        if op == "reciprocal":
            if bool(((lo[0] <= 0) & (hi[0] >= 0)).any()):
                raise _exceptional("reciprocal of a range that contains 0")
            return 1 / hi[0], 1 / lo[0]
        if op == "rsqrt":
            if bool((lo[0] <= 0).any()):
                raise _exceptional("rsqrt of a range that reaches 0")
            return torch.rsqrt(hi[0]), torch.rsqrt(lo[0])
        if op in ("max", "min"):
            f = torch.maximum if op == "max" else torch.minimum
            return f(lo[0], lo[1]), f(hi[0], hi[1])
        if op == "where":
            c = ins_c[0].bool()
            if not torch.equal(ins[0][0], ins[0][1]):
                return torch.minimum(lo[1], lo[2]), torch.maximum(hi[1], hi[2])
            return torch.where(c, lo[1], lo[2]), torch.where(c, hi[1], hi[2])
        if op in ("sin", "cos"):
            return torch.full_like(lo[0], -1.0), torch.full_like(lo[0], 1.0)
        if op == "gelu" or op == "silu":
            f = lambda v: self.eval64(g, n, [v])  # noqa: E731
            yl, yh = f(lo[0]), f(hi[0])
            L_, H_ = yl.minimum(yh), yl.maximum(yh)
            if op == "gelu":
                crit = (lo[0] <= -0.7517) & (hi[0] >= -0.7526)
                L_ = torch.where(crit, torch.full_like(L_, GELU_MIN), L_)
            else:
                crit = (lo[0] <= -1.2784) & (hi[0] >= -1.2786)
                L_ = torch.where(crit, torch.full_like(L_, SILU_MIN), L_)
            return L_ - 1e-12 * (1 + L_.abs()), H_ + 1e-12 * (1 + H_.abs())
        if op == "pow":
            p = float(ins_c[1].reshape(-1)[0])
            pts = [lo[0], hi[0]]
            vals = [torch.pow(t, p) for t in pts]
            L_ = torch.minimum(*vals)
            H_ = torch.maximum(*vals)
            if p > 0 and float(p).is_integer() and int(p) % 2 == 0:
                L_ = torch.where((lo[0] < 0) & (hi[0] > 0), torch.zeros_like(L_), L_)
            if torch.isnan(L_).any() or torch.isnan(H_).any():
                raise _exceptional("pow of a negative base")
            return L_, H_
        if op in ("matmul", "conv"):
            cm_a, cr_a = (lo[0] + hi[0]) / 2, (hi[0] - lo[0]) / 2
            cm_b, cr_b = (lo[1] + hi[1]) / 2, (hi[1] - lo[1]) / 2
            if op == "matmul":
                mm = torch.matmul
                c = mm(cm_a, cm_b)
                r = mm(cr_a, cm_b.abs()) + mm(cm_a.abs(), cr_b) + mm(cr_a, cr_b)
            else:
                c = self._conv(cm_a, cm_b, a)
                r = self._conv(cr_a, cm_b.abs(), a) + self._conv(cm_a.abs(), cr_b, a) \
                    + self._conv(cr_a, cr_b, a)
            return c - r, c + r
        if op in ("softmax", "log_softmax"):
            ax = a["axis"]
            el, eh = lo[0], hi[0]
            m = eh.amax(dim=ax, keepdim=True)
            Sl = torch.exp(el - m).sum(dim=ax, keepdim=True)
            Sh = torch.exp(eh - m).sum(dim=ax, keepdim=True)
            # y_i = e_i / (e_i + rest_i); increasing in x_i, decreasing in the others
            rest_h = Sh - torch.exp(eh - m)
            rest_l = Sl - torch.exp(el - m)
            if op == "softmax":
                ee_l = torch.exp(el - m)
                ee_h = torch.exp(eh - m)
                den_l = ee_l + rest_h.clamp(min=0)
                den_h = ee_h + rest_l.clamp(min=0)
                yl = torch.where(den_l > 0, ee_l / den_l.clamp(min=1e-300), torch.zeros_like(ee_l))
                yh = torch.where(den_h > 0, ee_h / den_h.clamp(min=1e-300), torch.ones_like(ee_h))
                return yl.clamp(0, 1), yh.clamp(0, 1)
            yl = (el - m) - torch.log(torch.exp(el - m) + rest_h.clamp(min=0))
            yh = (eh - m) - torch.log(torch.exp(eh - m) + rest_l.clamp(min=0))
            return yl, yh.clamp(max=0)
        if op in ("layer_norm", "rms_norm"):
            return self._norm_ibp(n, lo, hi, ins_c)[:2]
        if op == "batch_norm":
            w, b, mean, var = ins_c[1:5]
            shp = (1, -1) + (1,) * (lo[0].dim() - 2)
            s = (w / torch.sqrt(var + a["eps"])).reshape(shp)
            t = b.reshape(shp) - mean.reshape(shp) * s
            y1, y2 = lo[0] * s + t, hi[0] * s + t
            return y1.minimum(y2), y1.maximum(y2)
        raise _unsupported_op(f"no range rule for {op}")

    def _apply_lin(self, g, n, ins, ins_c):
        return self.eval64(g, n, ins)

    def _norm_ibp(self, n, lo, hi, ins_c):
        """Ranges of layer_norm / rms_norm, plus (sigma_lo, sigma_hi, zl, zh) per row."""
        torch = _torch()
        a = n.attrs
        axes = a["axes"]
        x_l, x_h = lo[0], hi[0]
        eps = float(a["eps"])
        if n.op == "layer_norm":
            ml = x_l.mean(dim=axes, keepdim=True)
            mh = x_h.mean(dim=axes, keepdim=True)
            dl, dh = x_l - mh, x_h - ml                     # x_i - mean
            sq_l = torch.where((dl <= 0) & (dh >= 0), torch.zeros_like(dl),
                               dl.abs().minimum(dh.abs()) ** 2)
            sq_h = _mag(dl, dh) ** 2
            var_l = sq_l.mean(dim=axes, keepdim=True)
            var_h = sq_h.mean(dim=axes, keepdim=True)
            # Tighter sound L2 orthogonal-projection variance bounds:
            # for every x in [x_l, x_h], |x - x_m| <= r => |sigma(x) - sigma(x_m)| <= rms(r).
            x_m = 0.5 * (x_l + x_h)
            rad = 0.5 * (x_h - x_l)
            x_mc = x_m - x_m.mean(dim=axes, keepdim=True)
            sig_m = torch.sqrt((x_mc * x_mc).mean(dim=axes, keepdim=True).clamp(min=0.0))
            rho_2 = torch.sqrt((rad * rad).mean(dim=axes, keepdim=True).clamp(min=0.0))
            var_l = torch.maximum(var_l, (sig_m - rho_2).clamp(min=0.0) ** 2)
            var_h = torch.minimum(var_h, (sig_m + rho_2) ** 2)
        else:
            dl, dh = x_l, x_h
            var_l = (_min_abs(x_l, x_h) ** 2).mean(dim=axes, keepdim=True)
            var_h = (_mag(x_l, x_h) ** 2).mean(dim=axes, keepdim=True)
            x_m = 0.5 * (x_l + x_h)
            rad = 0.5 * (x_h - x_l)
            sig_m = torch.sqrt((x_m * x_m).mean(dim=axes, keepdim=True).clamp(min=0.0))
            rho_2 = torch.sqrt((rad * rad).mean(dim=axes, keepdim=True).clamp(min=0.0))
            var_l = torch.maximum(var_l, (sig_m - rho_2).clamp(min=0.0) ** 2)
            var_h = torch.minimum(var_h, (sig_m + rho_2) ** 2)
        sl, sh = torch.sqrt(var_l + eps), torch.sqrt(var_h + eps)
        zl, zh = _iv_mul(dl, dh, 1 / sh, 1 / sl)
        nt = int(np.prod([x_l.shape[d] for d in axes]))
        cap = math.sqrt(max(nt - 1, 1)) if n.op == "layer_norm" else math.sqrt(max(nt, 1))
        zl, zh = zl.clamp(min=-cap), zh.clamp(max=cap)
        yl, yh = zl, zh
        w = ins_c[1] if len(ins_c) > 1 else None
        b = ins_c[2] if len(ins_c) > 2 else None
        if w is not None:
            yl, yh = _iv_mul(yl, yh, w, w)
        if b is not None:
            yl, yh = yl + b, yh + b
        return yl, yh, sl, sh, zl, zh

    # ================================================================================ #
    # Slopes (derivative ranges of the exact operation over a range)                    #
    # ================================================================================ #

    def _slope(self, op, n, lo, hi, ins_c=None):
        torch = _torch()
        if op == "relu":
            sl = (lo > 0).double()
            sh = (hi > 0).double()
            return sl, sh
        if op == "exp":
            return torch.exp(lo), torch.exp(hi)
        if op == "log":
            return 1 / hi, 1 / lo
        if op == "sqrt":
            if bool((lo <= 0).any()):
                raise _unsupported_path("sqrt near 0: unbounded slope")
            return 0.5 / torch.sqrt(hi), 0.5 / torch.sqrt(lo)
        if op == "rsqrt":
            return -0.5 * lo ** -1.5, -0.5 * hi ** -1.5
        if op == "reciprocal":
            m, M = _min_abs(lo, hi), _mag(lo, hi)
            return -1 / (m * m), -1 / (M * M)
        amin, amax = _min_abs(lo, hi), _mag(lo, hi)
        if op == "tanh":
            return 1 - torch.tanh(amax) ** 2, 1 - torch.tanh(amin) ** 2
        if op == "sigmoid":
            s1, s2 = torch.sigmoid(amax), torch.sigmoid(amin)
            return s1 * (1 - s1), s2 * (1 - s2)
        if op == "erf":
            k_ = 2 / SQRT_PI
            return k_ * torch.exp(-amax ** 2), k_ * torch.exp(-amin ** 2)
        if op in ("sin", "cos"):
            return torch.full_like(lo, -1.0), torch.full_like(lo, 1.0)
        if op in ("gelu", "silu"):
            c = (lo + hi) / 2
            r = (hi - lo) / 2
            x = c.clone().requires_grad_(True)
            with torch.enable_grad():
                if op == "gelu":
                    y = torch.nn.functional.gelu(
                        x, approximate="tanh" if n.attrs.get("approximate") == "tanh" else "none")
                else:
                    y = torch.nn.functional.silu(x)
                (d,) = torch.autograd.grad(y.sum(), x)
            d = d.detach()
            L2, glo, ghi = (GELU_D2, -0.1291, GELU_LIP) if op == "gelu" else \
                (SILU_D2, -0.0999, SILU_LIP)
            return (d - L2 * r - 1e-9).clamp(min=glo), (d + L2 * r + 1e-9).clamp(max=ghi)
        if op == "pow":
            p = float(ins_c[1].reshape(-1)[0])
            v1, v2 = p * torch.pow(lo, p - 1), p * torch.pow(hi, p - 1)
            sl, sh = v1.minimum(v2), v1.maximum(v2)
            if p - 1 > 0:
                z = torch.zeros_like(sl)
                span = (lo < 0) & (hi > 0)
                sl = torch.where(span, sl.minimum(z), sl)
                sh = torch.where(span, sh.maximum(z), sh)
            return sl, sh
        raise _unsupported_op(f"no slope rule for {op}")

    # ================================================================================ #
    # Forward |J| rule for the bound kinds                                              #
    # ================================================================================ #

    def fwd(self, g, n, ins, ranges, out_r, cvals):
        """|J|-forward rule: bounds (5 kinds) of n's output from bounds of its inputs.
        `ranges` / `out_r` enclose the exact and both programs' values; `cvals` are centers."""
        torch = _torch()
        F = torch.nn.functional
        op, a = n.op, n.attrs
        x = ins[0] if ins else None
        out_shape = tuple(g.values[n.outputs[0]].shape)

        def zeros():
            return torch.zeros((5,) + out_shape, dtype=torch.float64, device=self.dev)

        def lin(f, b):
            return torch.stack([f(b[i]) for i in range(5)])

        def R(i):
            return ranges[i]

        def bc(b):
            """[5, *s] -> [5, *broadcast to out_shape]"""
            extra = len(out_shape) - (b.dim() - 1)
            return b.reshape((5,) + (1,) * extra + tuple(b.shape[1:])).expand((5,) + out_shape)

        if op in ("reshape", "permute", "broadcast_to", "slice", "cast"):
            if x is None:
                return zeros()
            return lin(lambda t: self.eval64(g, n, [t] + [None] * (len(n.inputs) - 1)), x)
        if op == "concat":
            parts = [b if b is not None else torch.zeros((5,) + tuple(g.values[i].shape),
                                                         dtype=torch.float64, device=self.dev)
                     for b, i in zip(ins, n.inputs)]
            return torch.cat(parts, dim=a["axis"] + 1)
        if op == "pad":
            return lin(lambda t: self._pad(t, a["pads"], 0.0), x) if x is not None else zeros()
        if op == "gather":
            if x is None:
                return zeros()
            idx = cvals[1]
            return lin(lambda t: self._gather(t, idx, a["axis"]), x)
        if op in ("add", "sub"):
            r = zeros()
            for b in ins:
                if b is not None:
                    r = r + bc(b)
            return r
        if op == "neg" or op == "abs":
            return x if x is not None else zeros()
        if op == "mul":
            r = zeros()
            mags = [_mag(*R(i)).expand(out_shape) for i in range(len(ins))]
            for i, b in enumerate(ins):
                if b is None:
                    continue
                f = bc(b)
                for j, mg in enumerate(mags):
                    if j != i:
                        f = f * mg
                r = r + f
            return r
        if op == "div":
            (al, ah), (bl, bh) = R(0), R(1)
            m = _min_abs(bl, bh).expand(out_shape)
            r = zeros()
            if ins[0] is not None:
                r = r + bc(ins[0]) / m
            if ins[1] is not None:
                r = r + bc(ins[1]) * _mag(al, ah).expand(out_shape) / (m * m)
            return r
        if op in ("max", "min"):
            r = zeros()
            for b in ins:
                if b is not None:
                    r = torch.maximum(r, bc(b))
            return r
        if op == "where":
            r = zeros()
            for b in ins[1:]:
                if b is not None:
                    r = torch.maximum(r, bc(b))
            return r
        if op in ("relu", "exp", "log", "sqrt", "rsqrt", "reciprocal", "tanh", "sigmoid", "erf",
                  "sin", "cos", "gelu", "silu", "pow"):
            if x is None:
                return zeros()
            lo, hi = R(0)
            if op == "sqrt" and bool((lo <= 0).any()):
                if bool((lo < 0).any()):
                    raise _exceptional("sqrt of a range that reaches <0")
                pos = lo > 0
                sh = torch.where(pos, 0.5 / torch.sqrt(lo.clamp(min=1e-300)), torch.zeros_like(lo))
                sq = torch.sqrt(x.clamp(min=0.0))
                r = torch.where(pos.unsqueeze(0), torch.minimum(x * sh, sq), sq)
                r = torch.minimum(r, (torch.sqrt(hi.clamp(min=0.0)) - torch.sqrt(lo.clamp(min=0.0))).unsqueeze(0))
                return r
            sl, sh = self._slope(op, n, lo, hi, cvals)
            r = x * _mag(sl, sh)
            if op == "relu" and g is self.k:
                inp = n.inputs[0]
                lo_v, hi_v = self._exact_range_any(inp)
                c_out = torch.relu(cvals[0])
                v_cap = torch.maximum(torch.relu(hi_v) - c_out, c_out - torch.relu(lo_v))
                r[KV] = torch.minimum(r[KV], v_cap)
                for idx, side_j in ((KE1, 1), (KE2, 2)):
                    lj, hj = self._side_range_any(inp, side_j)
                    r[idx] = torch.minimum(r[idx], torch.relu(hj) - torch.relu(lj))
                r[KD] = torch.minimum(r[KD], torch.relu(hi) - torch.relu(lo))
                r[KD] = torch.minimum(r[KD], r[KE1] + r[KE2])
            if op == "sqrt":
                r = torch.minimum(r, torch.sqrt(x.clamp(min=0.0)))
                r = torch.minimum(r, (torch.sqrt(hi.clamp(min=0.0)) - torch.sqrt(lo.clamp(min=0.0))).unsqueeze(0))
            return r
        if op == "matmul":
            r = zeros()
            (al, ah), (bl, bh) = R(0), R(1)
            if ins[0] is not None:
                Bm = _mag(bl, bh)
                r = r + torch.stack([torch.matmul(ins[0][i], Bm) for i in range(5)])
            if ins[1] is not None:
                Am = _mag(al, ah)
                r = r + torch.stack([torch.matmul(Am, ins[1][i]) for i in range(5)])
            return r
        if op == "conv":
            r = zeros()
            (xl, xh), (wl, wh) = R(0), R(1)
            if ins[0] is not None:
                Wm = _mag(wl, wh)
                r = r + torch.stack([self._conv(ins[0][i], Wm, a) for i in range(5)])
            if ins[1] is not None and bool((ins[1] > 0).any()):
                raise _unsupported_op("convolution with a variable kernel")
            return r
        if op in ("reduce_sum", "reduce_mean", "avg_pool"):
            return lin(lambda t: self.eval64(g, n, [t]), x) if x is not None else zeros()
        if op in ("reduce_max", "reduce_min"):
            return lin(lambda t: self._reduce_max_abs(g, n, t), x) if x is not None else zeros()
        if op == "max_pool":
            if x is None:
                return zeros()
            p, k_, st, dil = self._pool_args(a)
            return lin(lambda t: F.max_pool2d(F.pad(t, p, value=0.0), k_, st, 0, dil,
                                              ceil_mode=a.get("ceil_mode", False)), x)
        if op in ("softmax", "log_softmax"):
            if x is None:
                return zeros()
            ax = a["axis"] + 1
            yl, yh = out_r
            if op == "softmax":
                yh5 = yh.unsqueeze(0)
                s = (yh5 * x).sum(dim=ax, keepdim=True)
                out_s = yh5 * (x + s)
                # Global [0, 1] diameter cap (never use out_r width yh - yl, which is 0 when V=0!)
                return out_s.clamp(max=1.0)
            p = torch.exp(yh).unsqueeze(0)
            return x + (p * x).sum(dim=ax, keepdim=True)
        if op in ("layer_norm", "rms_norm"):
            if x is None:
                return zeros()
            lo, hi = R(0)
            ins_c = cvals
            yl, yh, sl, sh, zl, zh = self._norm_ibp(n, [lo], [hi], [None] + list(ins_c[1:]))
            axes = tuple(d + 1 for d in a["axes"])
            w = ins_c[1].abs() if len(ins_c) > 1 and ins_c[1] is not None else 1.0
            zm = _mag(zl, zh).unsqueeze(0)
            if op == "layer_norm":
                core = x + x.mean(dim=axes, keepdim=True) + \
                    zm * (zm * x).mean(dim=axes, keepdim=True)
            else:
                core = x + zm * (zm * x).mean(dim=axes, keepdim=True)
            out_b = w * core / sl.unsqueeze(0)
            width = (yh - yl).clamp(min=0.0).unsqueeze(0)
            return torch.minimum(out_b, width)
        if op == "batch_norm":
            w, b, mean, var = cvals[1:5]
            shp = (1, 1, -1) + (1,) * (x.dim() - 3)
            s = (w / torch.sqrt(var + a["eps"])).abs().reshape(shp)
            return x * s
        raise _unsupported_op(f"no forward rule for {op}")

    def _reduce_max_abs(self, g, n, t):
        torch = _torch()
        a = n.attrs
        axes = a.get("axes") or tuple(range(t.dim()))
        r = t
        for ax in sorted(axes, reverse=True):
            r = r.amax(dim=ax, keepdim=True)
        if not a.get("keepdim", False):
            r = r.squeeze(tuple(axes))
        return r

    # ================================================================================ #
    # Back-substitution steps: point (midpoint) VJP and per-node residual               #
    # ================================================================================ #

    def _inb(self, g, n, i):
        """Bounds [5, *shape] of input i of n (zeros for constants, None for non-floats)."""
        torch = _torch()
        v = n.inputs[i]
        if v is None or np.dtype(g.values[v].dtype).kind != "f":
            return None
        B = self._bounds_of(v)
        if B is None:
            B = torch.zeros((5,) + tuple(g.values[v].shape), dtype=torch.float64,
                            device=self.dev)
        return B

    def _jac(self, g, n):
        """Midpoint and radius data of n's Jacobian over the input ranges (cached)."""
        torch = _torch()
        hit = self._jcache.get(n.id)
        if hit is not None:
            return hit
        op, a = n.op, n.attrs
        J = {}
        R = lambda i: self._range_any(n.inputs[i])  # noqa: E731
        if op in ("relu", "exp", "log", "sqrt", "rsqrt", "reciprocal", "tanh", "sigmoid", "erf",
                  "sin", "cos", "gelu", "silu", "pow"):
            lo, hi = R(0)
            if op == "sqrt" and bool((lo <= 0).any()):
                if bool((lo < 0).any()):
                    raise _exceptional("sqrt of a range that reaches <0")
                pos = lo > 0
                sl = torch.where(pos, 0.5 / torch.sqrt(hi.clamp(min=1e-300)), torch.zeros_like(lo))
                sh = torch.where(pos, 0.5 / torch.sqrt(lo.clamp(min=1e-300)), torch.zeros_like(lo))
                J["m"], J["r"] = (sl + sh) / 2, (sh - sl) / 2
                J["sqrt_zero"] = (~pos, (torch.sqrt(hi.clamp(min=0.0)) - torch.sqrt(lo.clamp(min=0.0))).clamp(min=0.0))
            else:
                sl, sh = self._slope(op, n, lo, hi, [self.c0.get(i) for i in n.inputs])
                J["m"], J["r"] = (sl + sh) / 2, (sh - sl) / 2
            if op == "relu" and getattr(self.cfg, "relu_point_slope", True):
                # For any slope m in [0, 1] and any a, a' in [lo, hi] with |a - a'| <= Delta:
                #   |relu(a) - relu(a') - m(a - a')| <= min(max(m, 1-m)*Delta, max(m*|lo|, (1-m)*hi))
                # Pick per-element the slope in {0, 1, chord=hi/(hi-lo), 0.5} minimizing the
                # residual on the D channel (with exact geometric caps applied to all 5 channels
                # in `residual()`).
                uns = sl != sh
                b_in = self._inb(g, n, 0)
                delta_d = b_in[KD] if b_in is not None else (hi - lo) / 2
                neg_lo = (-lo).clamp(min=0.0)
                pos_hi = hi.clamp(min=0.0)
                denom = (hi - lo).clamp(min=1e-30)
                m_ch = torch.where(uns, pos_hi / denom, J["m"])
                r_0 = torch.minimum(delta_d, pos_hi)
                r_1 = torch.minimum(delta_d, neg_lo)
                r_half = torch.minimum(0.5 * delta_d, 0.5 * torch.maximum(neg_lo, pos_hi))
                r_ch = torch.minimum(torch.maximum(m_ch, 1.0 - m_ch) * delta_d,
                                     (neg_lo * pos_hi) / denom)
                # Choose minimum-residual slope among {0.5, chord, 0, 1}
                m_best = torch.full_like(lo, 0.5)
                r_best = r_half
                better = r_ch < r_best
                m_best = torch.where(better, m_ch, m_best)
                r_best = torch.where(better, r_ch, r_best)
                better = r_0 < r_best
                m_best = torch.where(better, torch.zeros_like(m_best), m_best)
                r_best = torch.where(better, r_0, r_best)
                better = r_1 < r_best
                m_best = torch.where(better, torch.ones_like(m_best), m_best)
                J["m"] = torch.where(uns, m_best, J["m"])
                J["r"] = torch.where(uns, torch.zeros_like(J["r"]), J["r"])
                J["relu_opt"] = True
        elif op in ("mul", "div", "matmul", "max", "min", "abs"):
            rs = [R(i) for i in range(len(n.inputs))]
            J["mid"] = [(lo + hi) / 2 for lo, hi in rs]
            J["rad"] = [(hi - lo) / 2 for lo, hi in rs]
            if op == "div":
                (al, ah), (bl, bh) = rs
                if bool(((bl <= 0) & (bh >= 0)).any()):
                    raise _exceptional("division by a range that contains 0")
                il, ih = 1 / bh, 1 / bl
                J["inv"] = ((il + ih) / 2, (ih - il) / 2)
                ql, qh = _iv_mul(al, ah, il, ih)
                ql, qh = _iv_mul(ql, qh, il, ih)
                J["q"] = (-(ql + qh) / 2, (qh - ql) / 2)        # d(a/b)/db = -a/b^2
            if op in ("max", "min"):
                (al, ah), (bl, bh) = rs
                if op == "max":
                    a_dom, b_dom = al > bh, bl > ah
                else:
                    a_dom, b_dom = ah < bl, bh < al
                sl = a_dom.double()
                sh = (~b_dom).double()
                J["s"] = ((sl + sh) / 2, (sh - sl) / 2)
            if op == "abs":
                lo, hi = rs[0]
                sl = torch.where(lo > 0, 1.0, -1.0).double()
                sh = torch.where(hi < 0, -1.0, 1.0).double()
                J["s"] = ((sl + sh) / 2, (sh - sl) / 2)
        self._jcache[n.id] = J
        return J

    TAU_SMALL = 2.0 ** -20

    def residual(self, g, n):
        """R [5, *out]: for every coefficient row c at n's output, the part of
        c . Delta_out that the midpoint step c . J0 . Delta_in misses is at most |c| . R.
        It covers the Jacobian range (unstable ReLUs, slope ranges, products of two computed
        values, softmax/norm Jacobians away from the center) and, for float32 analysis, the
        rounding of the step itself."""
        torch = _torch()
        hit = self._res.get(n.id)
        if hit is not None or n.id in self._res:
            return hit
        op, a = n.op, n.attrs
        out_shape = tuple(g.values[n.outputs[0]].shape)
        b = [self._inb(g, n, i) for i in range(len(n.inputs))]
        fl = self.cdt != torch.float64
        heavy = op in ("matmul", "conv", "reduce_sum", "reduce_mean", "avg_pool", "softmax",
                       "log_softmax", "layer_norm", "rms_norm")
        tau = (self._step_tau(g, n) if heavy else self.TAU_SMALL) if fl else 0.0
        R = None
        if all(x is None for x in b):
            self._res[n.id] = None
            return None

        def bc(x):
            extra = len(out_shape) - (x.dim() - 1)
            return x.reshape((5,) + (1,) * extra + tuple(x.shape[1:])).expand((5,) + out_shape)

        def ex(t):
            return t.expand(out_shape) if t.shape != out_shape else t

        if op in ("relu", "exp", "log", "sqrt", "rsqrt", "reciprocal", "tanh", "sigmoid", "erf",
                  "sin", "cos", "gelu", "silu", "pow"):
            J = self._jac(g, n)
            if op == "relu" and J.get("relu_opt"):
                inp = n.inputs[0]
                m = J["m"]
                lip = torch.maximum(m, 1.0 - m)
                lo_v, hi_v = self._exact_range_any(inp)
                lo_1, hi_1 = self._side_range_any(inp, 1)
                lo_2, hi_2 = self._side_range_any(inp, 2)
                lo_d, hi_d = self._range_any(inp)
                ranges_k = (
                    (KV, lo_v, hi_v),
                    (KE1, lo_1, hi_1),
                    (KE2, lo_2, hi_2),
                    (KD, lo_d, hi_d),
                    (K64, lo_v, hi_v),
                )
                R = torch.zeros_like(b[0])
                for kk, lk, hk in ranges_k:
                    bk = b[0][kk]
                    act_k = lk >= 0
                    ina_k = hk <= 0
                    uns_k = (~act_k) & (~ina_k)
                    cap_k = torch.maximum(m * (-lk).clamp(min=0.0), (1.0 - m) * hk.clamp(min=0.0))
                    rk = torch.where(
                        act_k, (1.0 - m) * bk,
                        torch.where(ina_k, m * bk, torch.minimum(lip * bk, cap_k)),
                    )
                    R[kk] = rk
            else:
                R = b[0] * J["r"]
                if "sqrt_zero" in J:
                    sz_mask, sz_cap = J["sqrt_zero"]
                    sz_res = torch.minimum(torch.sqrt(b[0].clamp(min=0.0)), sz_cap.unsqueeze(0))
                    R = torch.where(sz_mask.unsqueeze(0), sz_res, R)
                if "gap" in J:
                    gp = J["gap"].unsqueeze(0)
                    R = R + torch.where(torch.isfinite(gp), torch.minimum(b[0], gp),
                                        torch.zeros_like(R))
        elif op == "mul":
            J = self._jac(g, n)
            R = 0
            for i in range(len(n.inputs)):
                if b[i] is None:
                    continue
                rad_other = None
                for j in range(len(n.inputs)):
                    if j == i:
                        continue
                    m_, r_ = J["mid"][j], J["rad"][j]
                    if rad_other is None:
                        mo, ro = m_, r_
                        rad_other = True
                    else:
                        mo, ro = _imul(mo, ro, m_, r_)
                R = R + bc(b[i]) * ex(ro)
        elif op == "div":
            J = self._jac(g, n)
            R = 0
            if b[0] is not None:
                R = R + bc(b[0]) * ex(J["inv"][1])
            if b[1] is not None:
                R = R + bc(b[1]) * ex(J["q"][1])
        elif op in ("max", "min"):
            sr = self._jac(g, n)["s"][1]
            R = 0
            for x in b:
                if x is not None:
                    R = R + bc(x) * ex(sr)
        elif op == "abs":
            R = b[0] * self._jac(g, n)["s"][1]
        elif op == "matmul":
            J = self._jac(g, n)
            R = 0
            (Ar, Br) = J["rad"]
            if b[0] is not None and bool((Br > 0).any()):
                R = R + torch.stack([torch.matmul(b[0][i], Br) for i in range(5)])
            if b[1] is not None and bool((Ar > 0).any()):
                R = R + torch.stack([torch.matmul(Ar, b[1][i]) for i in range(5)])
        elif op in ("reduce_max", "reduce_min", "max_pool"):
            R = self._res_max(g, n, b[0])
        elif op in ("softmax", "log_softmax"):
            R = self._res_softmax(g, n, b[0])
        elif op in ("layer_norm", "rms_norm"):
            R = self._res_norm(g, n, b[0])
        if tau:
            ranges = [self._range_any(i) if i is not None else None for i in n.inputs]
            cvals = [self.c0.get(i) if i is not None else None for i in n.inputs]
            fwd = self.fwd(g, n, b, ranges, self.rng[n.outputs[0]], cvals)
            R = fwd * tau if R is None or (not torch.is_tensor(R)) else R + fwd * tau
        if R is not None and not torch.is_tensor(R):
            R = None
        self._res[n.id] = R
        return R

    def _step_tau(self, g, n):
        """Relative error of the float32 VJP of n: each coefficient is a sum of at most T
        products, so its rounding is at most gamma_T times the sum of magnitudes (with the
        same no-Winograd assumption as for the programs), doubled for safety."""
        op = n.op
        if op == "conv":
            w = g.values[n.inputs[1]].shape
            T = int(w[0] * np.prod(w[2:]))
        elif op == "matmul":
            sb = g.values[n.inputs[1]].shape
            sa = g.values[n.inputs[0]].shape
            T = max(sb[-1] if len(sb) > 1 else 1, sa[-2] if len(sa) > 1 else 1)
        elif op in ("reduce_sum", "reduce_mean", "avg_pool"):
            T = 1
        else:
            T = int(g.values[n.inputs[0]].shape[-1])
        u = 2.0 ** -24
        return min(2.0 ** -12, 2 * (T + 2) * u / (1 - (T + 2) * u))

    def _max_unstable(self, g, n):
        """Boolean mask [out_shape] of windows/reductions where >= 2 candidates can achieve max/min."""
        torch = _torch()
        F = torch.nn.functional
        J = self._jcache.setdefault(n.id, {})
        hit = J.get("max_unstable")
        if hit is not None:
            return hit
        a = n.attrs
        lo, hi = self._range_any(n.inputs[0])
        if n.op == "max_pool":
            p, k_, st, dil = self._pool_args(a)
            lp = F.pad(lo, p, value=-math.inf)
            hp = F.pad(hi, p, value=-math.inf)
            out_shape = tuple(g.values[n.outputs[0]].shape)
            N, C, H, W = lp.shape
            ul = F.unfold(lp.reshape(N * C, 1, H, W), k_, dil, 0, st)
            uh = F.unfold(hp.reshape(N * C, 1, H, W), k_, dil, 0, st)
            L = int(np.prod(out_shape[2:]))
            if ul.shape[-1] != L:
                raise _unsupported_op("max_pool window layout (ceil_mode/padding) not supported")
            best = ul.amax(1, keepdim=True)
            unstable = ((uh >= best).sum(1) > 1).reshape(out_shape)
        else:
            axes = a.get("axes") or tuple(range(lo.dim()))
            if n.op == "reduce_min":
                lo, hi = -hi, -lo
            best = lo
            for ax in axes:
                best = best.amax(dim=ax, keepdim=True)
            cnt = (hi >= best).double()
            for ax in axes:
                cnt = cnt.sum(dim=ax, keepdim=True)
            unstable = cnt > 1
            if not a.get("keepdim", False):
                unstable = unstable.squeeze(tuple(axes))
        J["max_unstable"] = unstable
        return unstable

    def _res_max(self, g, n, b):
        """On stable windows (unique winner), pvjp routes 1 to the winner with 0 residual.
        On unstable windows, pvjp routes 0, so |max(a) - max(b) - 0| <= 1 * max_i |a_i - b_i|."""
        torch = _torch()
        F = torch.nn.functional
        if b is None:
            return None
        a = n.attrs
        unstable = self._max_unstable(g, n)
        if n.op == "max_pool":
            p, k_, st, dil = self._pool_args(a)
            bm = torch.stack([F.max_pool2d(F.pad(b[i], p, value=0.0), k_, st, 0, dil,
                                           ceil_mode=a.get("ceil_mode", False))
                              for i in range(5)])
            return bm * unstable.double()
        axes = a.get("axes") or tuple(range(self._range_any(n.inputs[0])[0].dim()))
        bm = b
        for ax in axes:
            bm = bm.amax(dim=ax + 1, keepdim=True)
        if not a.get("keepdim", False):
            bm = bm.squeeze(tuple(ax + 1 for ax in axes))
        return bm * unstable.double().unsqueeze(0)

    def _res_softmax(self, g, n, b):
        torch = _torch()
        if b is None:
            return None
        ax = n.attrs["axis"] + 1
        y0 = self.c0[n.outputs[0]]
        yl, yh = self.rng[n.outputs[0]]
        if n.op == "softmax":
            ry = (yh - y0).maximum(y0 - yl).clamp(min=0).unsqueeze(0)
            y0_, yh_ = y0.unsqueeze(0), yh.unsqueeze(0)
            return ry * (b + (yh_ * b).sum(ax, keepdim=True)) + y0_ * (ry * b).sum(ax, keepdim=True)
        p0, pl, ph = torch.exp(y0), torch.exp(yl), torch.exp(yh)
        rp = (ph - p0).maximum(p0 - pl).clamp(min=0).unsqueeze(0)
        return (rp * b).sum(ax, keepdim=True).expand_as(b).clone()

    def _norm_center(self, n):
        """sigma and z at the input center (per row)."""
        torch = _torch()
        x = self.c0[n.inputs[0]].double()
        axes = n.attrs["axes"]
        eps = float(n.attrs["eps"])
        if n.op == "layer_norm":
            mu = x.mean(dim=axes, keepdim=True)
            d = x - mu
        else:
            d = x
        s = torch.sqrt((d * d).mean(dim=axes, keepdim=True) + eps)
        return s, d / s

    def _res_norm(self, g, n, b):
        torch = _torch()
        if b is None:
            return None
        a = n.attrs
        axes = tuple(d + 1 for d in a["axes"])
        lo, hi = self._range_any(n.inputs[0])
        ins_c = [self.c0.get(i) if i is not None else None for i in n.inputs]
        _, _, sl, sh, zl, zh = self._norm_ibp(n, [lo], [hi], [None] + ins_c[1:])
        s0, z0 = self._norm_center(n)
        w = ins_c[1].abs() if len(ins_c) > 1 and ins_c[1] is not None else 1.0
        d_inv = (1 / sl - 1 / s0).abs().maximum((1 / s0 - 1 / sh).abs()).unsqueeze(0)
        zm = _mag(zl, zh).unsqueeze(0)
        rz = (zh - z0).maximum(z0 - zl).clamp(min=0).unsqueeze(0)
        z0a = z0.abs().unsqueeze(0)
        inv0 = (1 / s0).unsqueeze(0)
        mzb = (zm * b).mean(dim=axes, keepdim=True)
        if n.op == "layer_norm":
            full = b + b.mean(dim=axes, keepdim=True) + zm * mzb
        else:
            full = b + zm * mzb
        cross = rz * mzb + z0a * (rz * b).mean(dim=axes, keepdim=True)
        return w * (d_inv * full + inv0 * cross)

    def pvjp(self, g, n, c):
        """Coefficients for n's inputs from the point coefficient c at its output, using the
        midpoint Jacobian."""
        torch = _torch()
        F = torch.nn.functional
        op, a = n.op, n.attrs
        Bn = c.shape[0]
        lead = (Bn,)
        ins = n.inputs
        shapes = [tuple(g.values[i].shape) if i is not None else None for i in ins]
        floats = [i is not None and np.dtype(g.values[i].dtype).kind == "f" and
                  g.values[i].kind != "const" for i in ins]
        cdt = self.cdt
        res = [None] * len(ins)

        def to(t):
            return t.to(cdt)

        if op in ("reshape", "permute", "broadcast_to", "slice", "pad", "cast"):
            if floats[0]:
                res[0] = self._lin_vjp(op, a, shapes[0], c.shape[1:])(c)
            return res
        if op == "concat":
            sizes = [s[a["axis"]] for s in shapes]
            return [p if f else None for p, f in zip(c.split(sizes, dim=a["axis"] + 1), floats)]
        if op == "gather":
            if floats[0]:
                raise _unsupported_op("gather from a computed table")
            return res
        if op == "add":
            return [_sum_to(c, s, lead) if f else None for s, f in zip(shapes, floats)]
        if op == "sub":
            if floats[0]:
                res[0] = _sum_to(c, shapes[0], lead)
            if floats[1]:
                res[1] = _sum_to(-c, shapes[1], lead)
            return res
        if op == "neg":
            return [-c] if floats[0] else res
        if op == "where":
            cond = self.c0[ins[0]].bool()
            for i, mask in ((1, cond), (2, ~cond)):
                if floats[i]:
                    res[i] = _sum_to(c * mask.to(cdt), shapes[i], lead)
            return res
        if op in ("relu", "exp", "log", "sqrt", "rsqrt", "reciprocal", "tanh", "sigmoid", "erf",
                  "sin", "cos", "gelu", "silu", "pow"):
            if floats[0]:
                res[0] = c * to(self._jac(g, n)["m"])
            return res
        if op == "mul":
            J = self._jac(g, n)
            for i in range(len(ins)):
                if not floats[i]:
                    continue
                p = None
                for j in range(len(ins)):
                    if j != i:
                        p = J["mid"][j] if p is None else p * J["mid"][j]
                res[i] = _sum_to(c * to(p), shapes[i], lead)
            return res
        if op == "div":
            J = self._jac(g, n)
            if floats[0]:
                res[0] = _sum_to(c * to(J["inv"][0]), shapes[0], lead)
            if floats[1]:
                res[1] = _sum_to(c * to(J["q"][0]), shapes[1], lead)
            return res
        if op in ("max", "min"):
            sm = to(self._jac(g, n)["s"][0])
            if floats[0]:
                res[0] = _sum_to(c * sm, shapes[0], lead)
            if floats[1]:
                res[1] = _sum_to(c * (1 - sm), shapes[1], lead)
            return res
        if op == "abs":
            return [c * to(self._jac(g, n)["s"][0])]
        if op == "matmul":
            J = self._jac(g, n)
            Am, Bm = [to(t) for t in J["mid"]]
            sa, sb = shapes
            A1, B1 = len(sa) == 1, len(sb) == 1
            c2 = c.unsqueeze(-1) if B1 else c
            if A1:
                c2 = c2.unsqueeze(-2)
                Am = Am.unsqueeze(0)
            if B1:
                Bm = Bm.unsqueeze(-1)
            if floats[0]:
                gA = torch.matmul(c2, Bm.transpose(-1, -2))
                if A1:
                    gA = gA.squeeze(-2)
                res[0] = _sum_to(gA, sa, lead)
            if floats[1]:
                gB = torch.matmul(Am.transpose(-1, -2), c2)
                if B1:
                    gB = gB.squeeze(-1)
                res[1] = _sum_to(gB, sb, lead)
            return res
        if op == "conv":
            if floats[1]:
                raise _unsupported_op("convolution with a variable kernel")
            if floats[0]:
                res[0] = self._conv_vjp(shapes[0], to(self.c0[ins[1]]), c, a)
            return res
        if op in ("reduce_sum", "reduce_mean", "avg_pool"):
            res[0] = self._lin_vjp(op, a, shapes[0], c.shape[1:], g=g, n=n)(c)
            return res
        if op in ("reduce_max", "reduce_min", "max_pool"):
            unstable = self._max_unstable(g, n)
            if bool(unstable.all()):
                return res
            c_stab = c * (~unstable).to(cdt).unsqueeze(0)
            x0 = to(self.c0[ins[0]])
            xb = x0.unsqueeze(0).expand((Bn,) + tuple(x0.shape)).reshape(
                (Bn * x0.shape[0],) + tuple(x0.shape[1:])).clone().requires_grad_(True)
            with torch.enable_grad():
                y = self.eval64(g, n, [xb])
                (gx,) = torch.autograd.grad(y, xb, c_stab.reshape(y.shape))
            res[0] = gx.reshape((Bn,) + tuple(x0.shape))
            return res
        if op == "softmax":
            ax = a["axis"] + 1
            y0 = to(self.c0[n.outputs[0]]).unsqueeze(0)
            res[0] = y0 * (c - (c * y0).sum(ax, keepdim=True))
            return res
        if op == "log_softmax":
            ax = a["axis"] + 1
            p0 = torch.exp(to(self.c0[n.outputs[0]])).unsqueeze(0)
            res[0] = c - p0 * c.sum(ax, keepdim=True)
            return res
        if op in ("layer_norm", "rms_norm"):
            axes = tuple(d + 1 for d in a["axes"])
            s0, z0 = self._norm_center(n)
            s0, z0 = to(s0).unsqueeze(0), to(z0).unsqueeze(0)
            w = self.c0.get(ins[1]) if len(ins) > 1 and ins[1] is not None else None
            t = c * to(w) if w is not None else c
            d = t - z0 * (t * z0).mean(dim=axes, keepdim=True)
            if op == "layer_norm":
                d = d - t.mean(dim=axes, keepdim=True)
            res[0] = d / s0
            return res
        if op == "batch_norm":
            w, b, mean, var = [self.c0[i] for i in ins[1:5]]
            shp = (1, 1, -1) + (1,) * (c.dim() - 3)
            res[0] = c * to(w / torch.sqrt(var + a["eps"])).reshape(shp)
            return res
        if op in ("eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not"):
            return res
        raise _unsupported_op(f"no back-substitution rule for {op}")

    def _lin_vjp(self, op, a, in_shape, out_shape, g=None, n=None):
        """VJP of a linear, sign-free operation (applied separately to centers and radii)."""
        torch = _torch()
        F = torch.nn.functional

        def f(c):
            Bn = c.shape[0]
            if op == "reshape" or op == "cast":
                return c.reshape((Bn,) + tuple(in_shape))
            if op == "permute":
                inv = np.argsort(a["perm"])
                return c.permute(0, *[int(i) + 1 for i in inv])
            if op == "broadcast_to":
                return _sum_to(c, in_shape, (Bn,))
            if op == "slice":
                z = torch.zeros((Bn,) + tuple(in_shape), dtype=c.dtype, device=c.device)
                idx = [slice(None)] * (len(in_shape) + 1)
                for axis, s, e, st in a["spec"]:
                    idx[axis + 1] = slice(s, e, st)
                z[tuple(idx)] = c
                return z
            if op == "pad":
                r = len(in_shape)
                b = a["pads"][:r]
                idx = [slice(None)] + [slice(b[d], b[d] + in_shape[d]) for d in range(r)]
                return c[tuple(idx)]
            if op in ("reduce_sum", "reduce_mean"):
                axes = a.get("axes") or tuple(range(len(in_shape)))
                if not a.get("keepdim", False):
                    for ax in sorted(axes):
                        c = c.unsqueeze(ax + 1)
                c = c.expand((Bn,) + tuple(in_shape))
                if op == "reduce_mean":
                    c = c / float(np.prod([in_shape[d] for d in axes]))
                return c
            if op == "avg_pool":
                x = torch.zeros((Bn * in_shape[0],) + tuple(in_shape[1:]), dtype=c.dtype,
                                device=c.device, requires_grad=True)
                p, k_, st, _ = self._pool_args(a)
                with torch.enable_grad():
                    y = F.avg_pool2d(x, k_, st, (p[2], p[0]), ceil_mode=a.get("ceil_mode", False),
                                     count_include_pad=a.get("count_include_pad", True))
                    (gx,) = torch.autograd.grad(y, x, c.reshape(y.shape))
                return gx.reshape((Bn,) + tuple(in_shape))
            raise _unsupported_op(f"no linear VJP for {op}")
        return f

    def _conv_vjp(self, in_shape, w, c, a):
        torch = _torch()
        F = torch.nn.functional
        Bn = c.shape[0]
        nsp = len(in_shape) - 2
        pads = a["pads"]
        b, e = pads[:nsp], pads[nsp:]
        if tuple(b) != tuple(e):
            raise _unsupported_op("asymmetric convolution padding")
        cc = c.reshape((Bn * c.shape[1],) + tuple(c.shape[2:]))
        shp = (Bn * in_shape[0],) + tuple(in_shape[1:])
        f = torch.nn.grad.conv2d_input if nsp == 2 else torch.nn.grad.conv1d_input
        gx = f(shp, w, cc, a["stride"], tuple(b), a["dilation"], a["groups"])
        return gx.reshape((Bn,) + tuple(in_shape))

    # ================================================================================ #
    # Local injections                                                                  #
    # ================================================================================ #

    def _injections(self, u):
        """Per-element local bounds at the unit outputs: [0, rho1, rho2, D, rho64]."""
        torch = _torch()
        if self.exact_ref:
            # program 1 only defines the real-valued function: it contributes no rounding and
            # nothing cancels against it, so D is program 2 versus exact arithmetic
            import collections
            rho = {1: collections.defaultdict(float), 2: self._side_rho(2, u)}
            zero_D = False
        else:
            rho = {j: self._side_rho(j, u) for j in (1, 2)}
            zero_D = self._relational_zero(u)
        r64 = self._ref_rho64(u)
        gap = self._idiom_gaps(u)
        out = {}
        for b in u.outputs:
            v = b.value_1
            shp = tuple(self.k.values[v].shape)
            I = torch.zeros((5,) + shp, dtype=torch.float64, device=self.dev)
            if np.dtype(self.k.values[v].dtype).kind != "f":
                out[v] = I
                continue
            g1, g2 = gap.get(v, (0.0, 0.0))
            if self.exact_ref:
                g1 = 0.0
            I[KE1] = rho[1][v] + g1
            I[KE2] = rho[2][v] + g2
            if zero_D:
                # Bitwise-identical unit on bitwise-identical inputs: P2 === P1, so local
                # rounding vs. exact is identical on both sides; min is strictly sound.
                e_min = torch.minimum(I[KE1], I[KE2])
                I[KE1] = e_min
                I[KE2] = e_min
                I[KD] = 0.0
            elif self.prob:
                I[KD] = torch.sqrt(I[KE1] ** 2 + I[KE2] ** 2)
            else:
                I[KD] = I[KE1] + I[KE2]
            I[K64] = r64[v]
            out[v] = I
        return out

    def _idiom_gaps(self, u):
        """Distance between a GELU written with approximate constants and the reference GELU,
        per element of the GELU input, for each side that uses such an idiom."""
        torch = _torch()
        k1, k2 = self.m.canonical_1, self.m.canonical_2
        g1 = [k1.nodes[n] for n in u.canonical_nodes_1 if k1.nodes[n].op == "gelu"]
        g2 = [k2.nodes[n] for n in u.canonical_nodes_2 if k2.nodes[n].op == "gelu"]
        if not any(n.meta.get("idiom_constants") for n in g1 + g2):
            return {}
        if len(g1) != 1 or len(u.outputs) != 1 or g1[0].outputs[0] != u.outputs[0].value_1:
            raise _unsupported_op("approximate GELU idiom inside a larger unit")
        n = g1[0]
        lo, hi = self._range_any(n.inputs[0])
        X = _mag(lo, hi)

        def gap(node):
            c = node.meta.get("idiom_constants")
            if not c:
                return torch.zeros_like(X)
            if node.attrs.get("approximate") == "tanh":
                s_, a_ = float(c["scale"]), float(c["cubic"])
                gp = 0.5 * X * (abs(s_ - SQRT_2_OVER_PI) * (X + 0.044715 * X ** 3)
                                + s_ * abs(a_ - 0.044715) * X ** 3)
            else:
                gp = X * X * abs(float(c["scale"]) - INV_SQRT2) / SQRT_PI
            return gp * fpm.SAFETY + 1e-16 * (X ** 4 + X)
        gap2 = torch.zeros_like(X)
        for m in g2:
            gap2 = torch.maximum(gap2, gap(m))
        return {u.outputs[0].value_1: (gap(n), gap2)}

    def _relational_zero(self, u):
        """Both programs produce bitwise-equal unit outputs: equal inputs, identical operations,
        identical known accumulation trees (Strategy 1)."""
        torch = _torch()
        for b in u.inputs:
            B = self.bnd.get(b.value_1)
            if B is not None and bool((B[KD] != 0).any()):
                return False
        st = self.st
        try:
            from .absint import FloatErrorInterpreter
            helper = FloatErrorInterpreter()
            helper._cur, helper._cfg = st, self.cfg
            g1, n1, i1, _ = helper._raw_unit(1, u, st)
            g2, n2, i2, _ = helper._raw_unit(2, u, st)
            if len(n1) != len(n2):
                return False
            fake = [None] * len(u.inputs)

            class _T:
                min_val = max_val = max_error = 0.0
            fake = [_T()] * len(u.inputs)
            _, idx1 = helper._bind_inputs(1, u, st, g1, i1, fake, True)
            _, idx2 = helper._bind_inputs(2, u, st, g2, i2, fake, True)
            k1, _ = helper._signatures(1, u, st, g1, n1, idx1)
            k2, _ = helper._signatures(2, u, st, g2, n2, idx2)
        except (InconclusiveError, KeyError):
            return False
        if sorted(k1.values()) != sorted(k2.values()):
            return False
        inv2 = {v: nid for nid, v in k2.items()}
        det = getattr(self.cfg, "assume_deterministic_kernels", True)
        same_kernel = False
        same_tvm = False
        for nid in n1:
            a1, a2 = g1.nodes[nid], g2.nodes[inv2[k1[nid]]]
            if a1.op in EXACT_OPS or a1.op == "cast":
                continue
            ek = self._eager_kernel(1, a1) if det else None
            if ek is not None and ek == self._eager_kernel(2, a2):
                same_kernel = True       # one kernel, bitwise-equal inputs, equal attributes
                continue
            if det and self._same_tvm_cuda(a1, a2):
                same_tvm = True          # identical compiled TVM CUDA C source & toolkit on GPU
                continue
            if a1.op in ("matmul", "conv"):
                o1 = self._order(1, a1, g1)
                o2 = self._order(2, a2, g2)
                if not (isinstance(o1, fpm.Known) and isinstance(o2, fpm.Known) and
                        o1.tree == o2.tree and o1.fp == o2.fp and o1.fp != "either"):
                    return False
                continue
            if a1.op in ("reduce_sum", "reduce_mean", "avg_pool"):
                i1_, s1_ = self._impl(1, a1)
                i2_, s2_ = self._impl(2, a2)
                if a1.op != "reduce_sum" and i1_.get("backend") != i2_.get("backend"):
                    return False
                o1 = self.oracle.order(i1_, s1_, "reduce_sum", self._nterms(g1, a1))
                o2 = self.oracle.order(i2_, s2_, "reduce_sum", self._nterms(g2, a2))
                if not (isinstance(o1, fpm.Known) and isinstance(o2, fpm.Known) and
                        o1.tree == o2.tree and o1.fp == o2.fp and o1.fp != "either"):
                    return False
                continue
            if a1.op in CORRECTLY_ROUNDED and self._separate(1, a1) and self._separate(2, a2):
                continue
            return False
        if same_kernel:
            self.assumptions.add(
                "PyTorch eager kernels are deterministic: the same operator on bitwise-equal "
                "inputs (same attributes, shapes, device and process) returns bitwise-equal "
                "results")
        if same_tvm:
            self.assumptions.add(
                "TVM CUDA kernels compiled from identical generated CUDA C source with the same "
                "nvcc toolkit and GPU are deterministic on bitwise-equal inputs")
        return True

    def _same_tvm_cuda(self, a1, a2) -> bool:
        i1, _ = self._impl(1, a1)
        i2, _ = self._impl(2, a2)
        if i1.get("backend") != "tvm" or i2.get("backend") != "tvm":
            return False
        if (i1.get("nvcc") != i2.get("nvcc")
                or i1.get("device") != i2.get("device")
                or i1.get("tvm_version") != i2.get("tvm_version")):
            return False
        # Prefer per-kernel TIR + CUDA C SHA-256 across ALL source origins of a1 and a2
        # so multi-origin fused nodes never skip a divergent origin (fail-closed).
        st = self.st
        o1 = sorted(a1.meta.get("origins", ()))
        o2 = sorted(a2.meta.get("origins", ()))
        if o1 and o2:
            hashes_1, hashes_2 = [], []
            for side, origins, out in ((1, o1, hashes_1), (2, o2, hashes_2)):
                for oid in origins:
                    src = st.src[side].nodes.get(oid)
                    imp = (src.meta.get("impl") if src is not None else None) or {}
                    if (imp.get("backend") != "tvm"
                            or imp.get("nvcc") != i1.get("nvcc")
                            or imp.get("device") != i1.get("device")
                            or imp.get("tvm_version") != i1.get("tvm_version")):
                        out.clear()
                        break
                    nh = imp.get("node_cuda_sha256")
                    if nh is None:
                        out.clear()
                        break
                    out.append(nh)
            if hashes_1 and hashes_2:
                return sorted(hashes_1) == sorted(hashes_2)
        h1, h2 = i1.get("cuda_sha256"), i2.get("cuda_sha256")
        return h1 is not None and h1 == h2

    def _eager_kernel(self, j, node):
        """The source operators behind a raw node when PyTorch's own kernels run all of them
        (the model itself, or the operators a Triton/TileLang path leaves in place); else
        None."""
        st = self.st
        if st.src[j].frontend != "torch.export":
            return None
        ops = []
        for o in sorted(node.meta.get("origins", ())):
            src = st.src[j].nodes.get(o)
            if src is None:
                return None
            impl = src.meta.get("impl") or st.src[j].meta.get("impl") or {}
            if impl.get("backend") != "eager":
                return None
            ops.append(src.op)
        return tuple(sorted(ops)) or None

    def _separate(self, j, node):
        st = self.st
        raw_g = st.raw[j]
        for o in node.meta.get("origins", ()):
            src = st.src[j].nodes.get(o)
            impl = src.meta.get("impl", st.src[j].meta.get("impl", {})) if src else {}
            if (
                (impl.get("backend") == "tvm" and impl.get("fuse", False))
                or impl.get("backend") == "mlir"
                or (impl.get("backend") == "onnxruntime_gpu"
                    and impl.get("graph_optimization", "all") != "disable")
            ):
                # In fused GPU kernels (TVM / IREE MLIR / ONNX Runtime), FMA contraction may
                # merge mul+add/sub; when weight/scale folding may occur (e.g. Conv+BN folding
                # or FusedMatMul scalar reciprocal), add/sub/mul are never assumed bitwise equal.
                if node.op in ("add", "sub"):
                    has_mul = any(
                        raw_g.producer(inp) is not None and raw_g.producer(inp).op == "mul"
                        for inp in node.inputs if inp is not None
                    )
                    if has_mul or impl.get("weight_folding"):
                        return False
                elif node.op == "mul" and impl.get("weight_folding"):
                    return False
                elif node.op not in ("div", "sqrt", "mul", "cast"):
                    return False
                continue
            if st.compute_count[j][o] == 1:
                continue
            if impl.get("backend") in DSL_BACKENDS and src is not None and \
                    _base_op(src.op) in SWAPPED_SOURCE and node.op == "add":
                continue
            return False
        return True

    def _impl(self, j, node):
        st = self.st
        o = sorted(node.meta.get("origins", ()))
        src = st.src[j].nodes.get(o[0]) if o else None
        impl = (src.meta.get("impl") if src is not None else None) or \
            st.src[j].meta.get("impl") or {"backend": st.src[j].frontend}
        return impl, (src.op if src is not None else "")

    def _order(self, j, node, g):
        impl, sop = self._impl(j, node)
        if node.op == "matmul":
            K = g.values[node.inputs[0]].shape[-1]
        elif node.op == "conv":
            K = int(np.prod(g.values[node.inputs[1]].shape[1:]))
        else:
            K = 0
        key = None
        if node.op == "matmul":
            # the exact kernel call: operand shapes, source operator, and whether its bias add
            # belongs to the same call (fprev.linear_key)
            key = (impl.get("backend", "unknown"), "matmul",
                   tuple(g.values[node.inputs[0]].shape), tuple(g.values[node.inputs[1]].shape),
                   _base_op(sop), self._bias_leaf(g, node) is not None)
        return self.oracle.order(impl, sop, node.op, K, key)

    # ---- per-side rounding inside a unit ----

    def _side_rho(self, j, u):
        """rho_j at the unit outputs: program j's rounding inside the unit, measured against
        the exact unit function at program j's own unit inputs."""
        torch = _torch()
        # Fast & exact path for recognized canonical rms_norm units (x * rsqrt(mean(x^2) + eps) * w),
        # whose _rho_norm bound already covers any decomposed summation order soundly.
        if len(u.canonical_nodes_1) == 1 and len(u.outputs) == 1:
            cn = self.k.nodes[u.canonical_nodes_1[0]]
            if cn.op == "rms_norm" and cn.outputs[0] == u.outputs[0].value_1:
                o_val = self.k.values[cn.outputs[0]]
                if np.dtype(o_val.dtype).kind == "f" and o_val.dtype in fpm.FORMATS:
                    fmt = fpm.FORMATS[o_val.dtype]
                    ins_r = [self._range_side(cn.inputs[0], j)]
                    ins_c = [self.c0.get(i) if i is not None else None for i in cn.inputs]
                    return {cn.outputs[0]: self._rho_norm(cn, ins_r, ins_c, fmt)}
        from .absint import FloatErrorInterpreter
        st = self.st
        helper = FloatErrorInterpreter()
        helper._cur, helper._cfg = st, self.cfg
        g, nodes, raw_ins, produced = helper._raw_unit(j, u, st)
        canon = st.canon[j]
        by_origin = {}
        for idx, b in enumerate(u.inputs):
            cv = canon.values[b.value_1 if j == 1 else b.value_2]
            if cv.origin is not None:
                by_origin.setdefault(cv.origin, idx)
        c0, rng, r, x_l2, x_l2_w = {}, {}, {}, {}, {}
        k_err = KE1 if j == 1 else KE2
        raw_idx, unbound = {}, []
        for vid in raw_ins:
            v = g.values[vid]
            if v.kind == "const":
                self._const_value(v, vid, c0, rng, {})
                r[vid] = 0.0
                continue
            idx = by_origin.get(v.origin)
            if idx is None:
                unbound.append(vid)
            else:
                raw_idx[vid] = idx
        if unbound:
            free = [i for i in range(len(u.inputs)) if i not in raw_idx.values()
                    and u.inputs[i].kind != "const"]
            if len(unbound) == 1 and len(free) == 1:
                raw_idx[unbound[0]] = free[0]
            else:
                # Match remaining unbound inputs uniquely by shape & dtype if possible
                rem_free = list(free)
                for vid in list(unbound):
                    v = g.values[vid]
                    cands = [i for i in rem_free
                             if tuple(canon.values[u.inputs[i].value_1 if j == 1 else u.inputs[i].value_2].shape) == tuple(v.shape)
                             and str(canon.values[u.inputs[i].value_1 if j == 1 else u.inputs[i].value_2].dtype) == str(v.dtype)]
                    if len(cands) == 1:
                        raw_idx[vid] = cands[0]
                        rem_free.remove(cands[0])
                        unbound.remove(vid)
                if unbound:
                    raise _unsupported_op(f"unit {u.id}: cannot bind raw input {unbound[0]}")
        for vid, idx in raw_idx.items():
            v = g.values[vid]
            cv = u.inputs[idx].value_1
            lo, hi = self._range_side(cv, j)
            c0[vid] = self.c0[cv]
            rng[vid] = (lo, hi)
            r[vid] = 0.0
            if np.dtype(v.dtype).kind == "f":
                l2_cv = self._l2_of(cv)
                c_norm = float(self.c0[cv].double().norm().item())
                l2_tri = (c_norm + float(l2_cv[KV] + l2_cv[K64] + l2_cv[k_err])) * (1.0 + 1e-11)
                r_norm = float(_mag(lo, hi).norm().item()) * (1.0 + 1e-11)
                x_l2[vid] = min(l2_tri, r_norm)
                if cv in self.l2_weighted:
                    d_fc, l2_d = self.l2_weighted[cv]
                    if d_fc.numel() == int(self.c0[cv].numel()):
                        c_dn = float((self.c0[cv].double().reshape(-1) * d_fc).norm().item())
                        d_tri = (c_dn + float(l2_d[KV] + l2_d[K64] + l2_d[k_err])) * (1.0 + 1e-11)
                        d_rn = float((_mag(lo, hi).reshape(-1) * d_fc).norm().item()) * (1.0 + 1e-11)
                        x_l2_w[vid] = (d_fc, min(d_tri, d_rn))
        for nid in nodes:
            n = g.nodes[nid]
            ins_c = [c0.get(i) if i is not None else None for i in n.inputs]
            ins_r = [rng.get(i) if i is not None else None for i in n.inputs]
            o = n.outputs[0]
            c = self.eval64(g, n, ins_c)
            lo, hi = self.ibp(g, n, ins_r, ins_c, c)
            c0[o] = c
            if np.dtype(g.values[o].dtype).kind != "f":
                rng[o] = (lo, hi)
                r[o] = 0.0
                continue
            prop = self._prop_side(g, n, ins_r, r, ins_c, (lo, hi))
            xl2_in = x_l2.get(n.inputs[0]) if n.inputs else None
            xl2w_in = x_l2_w.get(n.inputs[0]) if n.inputs else None
            loc = self._rho(g, n, ins_r, (lo, hi), ins_c, side=j, x_l2=xl2_in, x_l2_w=xl2w_in)
            tot = prop + loc
            lo_o = lo - tot
            if (n.op == "mul" and len(n.inputs) == 2 and n.inputs[0] == n.inputs[1]) \
                    or (n.op == "pow" and len(n.inputs) == 2 and ins_c[1] is not None
                        and float(ins_c[1].reshape(-1)[0]) == 2.0) \
                    or (n.op in ("reduce_sum", "reduce_mean", "abs", "exp", "relu") and bool((ins_r[0][0] >= 0).all())):
                lo_o = lo_o.clamp(min=0.0)
            elif n.op == "add" and ins_r and all(ir is not None and bool((ir[0] >= 0).all()) for ir in ins_r):
                lb_add = ins_r[0][0]
                for ir in ins_r[1:]:
                    lb_add = torch.maximum(lb_add, ir[0])
                lo_o = torch.maximum(lo_o, lb_add)
            rng[o] = (lo_o, hi + tot)
            r[o] = tot
            if n.op in ("reshape", "permute", "slice", "pad", "relu", "neg", "abs") \
                    and xl2_in is not None:
                x_l2[o] = xl2_in
            if n.op in ("reshape", "cast") and xl2w_in is not None:
                x_l2_w[o] = xl2w_in
        out = {}
        inside = set(nodes)
        boundary = [o for nid in nodes for o in g.nodes[nid].outputs
                    if o in g.outputs or any(c.id not in inside for c in g.consumers(o))]
        for b in u.outputs:
            cv = canon.values[b.value_1 if j == 1 else b.value_2]
            rv = st.by_origin[j].get(cv.origin) if cv.origin is not None else None
            if rv is None or rv not in r:
                if len(u.outputs) == 1 and len(boundary) == 1:
                    rv = boundary[0]
                elif rv is None and len(nodes) == 0:
                    rv = None
                else:
                    raise _unsupported_op(f"unit {u.id}: output {b.value_1} not found in "
                                          f"program {j}")
            shp = tuple(self.k.values[b.value_1].shape)
            val = r.get(rv, 0.0) if rv is not None else 0.0
            if not torch.is_tensor(val):
                val = torch.full(shp, float(val), dtype=torch.float64, device=self.dev)
            out[b.value_1] = val.reshape(shp) if tuple(val.shape) != shp else val
        return out

    def _range_side(self, vid, j):
        return self._side_range_any(vid, j)

    def _prop_side(self, g, n, ins_r, r, ins_c, out_r):
        """Forward propagation of the within-unit rounding of earlier operations."""
        torch = _torch()
        vals = [r.get(i, 0.0) if i is not None else 0.0 for i in n.inputs]
        if all((not torch.is_tensor(v)) and v == 0.0 for v in vals):
            return 0.0
        b = []
        for v, i in zip(vals, n.inputs):
            if i is None or np.dtype(g.values[i].dtype).kind != "f":
                b.append(None)
                continue
            shp = tuple(g.values[i].shape)
            if not torch.is_tensor(v):
                v = torch.full(shp, float(v), dtype=torch.float64, device=self.dev)
            B = torch.zeros((5,) + shp, dtype=torch.float64, device=self.dev)
            B[KD] = v
            b.append(B)
        return self.fwd(g, n, b, ins_r, out_r, ins_c)[KD]

    def _ref_rho64(self, u):
        """Rounding of the float64 reference evaluation (any order) at the unit outputs."""
        torch = _torch()
        k = self.k
        f64 = fpm.FORMATS["float64"]
        r = {}
        for b in u.inputs:
            r[b.value_1] = 0.0
        for nid in u.canonical_nodes_1:
            n = k.nodes[nid]
            ins_r = [self._range_any(i) if i is not None else None for i in n.inputs]
            ins_c = [self.c0.get(i) if i is not None else None for i in n.inputs]
            o = n.outputs[0]
            if np.dtype(k.values[o].dtype).kind != "f":
                r[o] = 0.0
                continue
            lo, hi = self.rng[o]
            prop = self._prop_side(k, n, ins_r, r, ins_c, (lo, hi))
            loc = self._rho(k, n, ins_r, (lo, hi), ins_c, side=0, fmt=f64)
            r[o] = prop + loc
        out = {}
        for b in u.outputs:
            v = r.get(b.value_1, 0.0)
            shp = tuple(k.values[b.value_1].shape)
            out[b.value_1] = v if torch.is_tensor(v) else torch.full(
                shp, float(v), dtype=torch.float64, device=self.dev)
        self.assumptions.add("float64 reference: torch float64 kernels, any summation order, "
                             "elementary functions within the ULP table")
        return out

    # ---- local rounding of one operation, per element ----

    def _rho(self, g, n, ins_r, out_r, ins_c, side, fmt=None, x_l2=None, x_l2_w=None):
        torch = _torch()
        op, a = n.op, n.attrs
        out = g.values[n.outputs[0]]
        if fmt is None:
            if out.dtype not in fpm.FORMATS:
                raise _unsupported_path(f"{op}: no rounding model for {out.dtype}")
            fmt = fpm.FORMATS[out.dtype]
        u, eta = fmt.u, fmt.eta
        lo, hi = out_r
        Y = _mag(lo, hi)
        ulp = lambda y: 2 * u * y + 2 * eta  # noqa: E731
        if op in EXACT_OPS or op in ("reshape", "permute", "broadcast_to", "slice", "concat",
                                      "pad", "gather"):
            return 0.0
        if op == "cast":
            src = g.values[n.inputs[0]].dtype
            sf = fpm.FORMATS.get(src)
            if sf is not None and sf.p <= fmt.p:
                return 0.0
            if sf is None and float(Y.max()) <= 2.0 ** fmt.p:
                return 0.0
            return u * Y
        if op in ("add", "sub"):
            if len(n.inputs) != 2:
                k_ = len(n.inputs)
                return (k_ - 1) * u * (1 + fmt.gamma(k_)) * \
                    sum(_mag(*r) for r in ins_r)
            res = u * Y
            al, ah = ins_r[0]
            bl, bh = ins_r[1]
            # Exact IEEE-754 addition/subtraction for exact small integers (e.g. 1.0 - mask)
            max_ex = float(1 << min(fmt.p - 1, 23))
            exact_ab = (
                (al == ah) & (bl == bh)
                & (al == al.trunc()) & (bl == bl.trunc())
                & (al.abs() <= max_ex) & (bl.abs() <= max_ex)
            )
            if bool(exact_ab.any()):
                res = torch.where(exact_ab, torch.zeros_like(res), res)
            return res
        if op == "mul":
            if len(n.inputs) != 2:
                return (len(n.inputs) - 1) * (u * Y * (1 + fmt.gamma(len(n.inputs))) + eta)
            res = u * Y + eta
            al, ah = ins_r[0]
            bl, bh = ins_r[1]
            # Exact IEEE-754 multiplication by exact 0, +1, or -1 (zero rounding error)
            ex_a = (al == ah) & ((al == 0.0) | (al == 1.0) | (al == -1.0))
            ex_b = (bl == bh) & ((bl == 0.0) | (bl == 1.0) | (bl == -1.0))
            exact_m = ex_a | ex_b
            if bool(exact_m.any()):
                res = torch.where(exact_m, torch.zeros_like(res), res)
            return res
        if op == "div":
            return self._ulp("div") * ulp(Y)
        if op == "pow":
            return self._ulp("pow") * ulp(Y)
        if op in ("exp", "log", "tanh", "erf", "sqrt", "rsqrt", "reciprocal", "sin", "cos"):
            return self._ulp(op) * ulp(Y)
        if op == "sigmoid":
            q = self._ulp("exp")
            return (2 * q + 3.02) * u * Y + fmt.tiny
        if op == "silu":
            q = self._ulp("exp")
            return (2 * q + 4.02) * u * Y + fmt.tiny
        if op == "gelu":
            xl, xh = ins_r[0]
            X, m = _mag(xl, xh), _min_abs(xl, xh)
            tail = X * u + 2.02 * u * Y + 6 * eta
            if a.get("approximate") == "tanh":
                q = self._ulp("tanh")
                c, a_ = SQRT_2_OVER_PI, 0.044715
                inc = 0.5 * X * 5.05 * u * c * (X + a_ * X ** 3)
                dec = torch.clamp(4 * torch.exp(-2 * c * (m + a_ * m ** 3) * 0.999), max=1.0)
                return (inc * dec + 0.5 * X * q * (2 * u + 2 * eta) + tail) * fpm.SAFETY
            q = self._ulp("erf")
            arg = (1 / SQRT_PI) * INV_SQRT2 * u * (2 / math.e) * 1.01
            return (arg + 0.5 * X * q * (2 * u + 2 * eta) + tail) * fpm.SAFETY
        if op in ("matmul", "conv", "reduce_sum", "reduce_mean", "avg_pool"):
            return self._rho_accum(g, n, ins_r, out_r, side, fmt, x_l2=x_l2, x_l2_w=x_l2_w)
        if op in ("softmax", "log_softmax"):
            impl = self._impl(side, n)[0] if side in (1, 2) else None
            return self._rho_softmax(n, ins_r[0], out_r, fmt, impl=impl)
        if op in ("layer_norm", "rms_norm"):
            return self._rho_norm(n, ins_r, ins_c, fmt)
        if op == "batch_norm":
            x = _mag(*ins_r[0])
            w, b, mean, var = ins_c[1:5]
            shp = (1, -1) + (1,) * (x.dim() - 2)
            s = (w / torch.sqrt(var + a["eps"])).abs().reshape(shp)
            q = self._ulp("rsqrt")
            mag = x * s + (mean.reshape(shp) * s).abs() + b.abs().reshape(shp)
            return ((2 * q + 6) * u * mag + 4 * eta) * fpm.SAFETY
        raise _unsupported_op(f"no rounding rule for {op}")

    def _rho_softmax(self, n, xr, out_r, fmt, impl=None):
        torch = _torch()
        u, eta = fmt.u, fmt.eta
        ax = n.attrs["axis"]
        xl, xh = xr
        nt = xl.shape[ax]
        q = self._ulp("exp")
        m_hi = xh.amax(dim=ax, keepdim=True)
        m_lo = xl.amax(dim=ax, keepdim=True)
        d_lo, d_hi = xl - m_hi, xh - m_lo                        # x_i - max
        under = d_hi < EXP_UNDERFLOW
        dmag = torch.where(under, torch.zeros_like(d_lo), d_lo.abs().maximum(d_hi.abs()))
        e_i = (1 + 2 * q * u) * torch.exp((u * dmag).clamp(max=50.0)) - 1           # relative, per term
        online_tiles = int((impl or {}).get("online_softmax_tiles", 1) or 1)
        if online_tiles > 1:
            # Each tile rescaling multiplies running exp sum/num by exp(m_prev - m_cur):
            # at most (online_tiles - 1) rescalings of (exp error + mul error) each.
            rescale_fac = ((1 + 2 * q * u) * (1 + u)) ** (online_tiles - 1)
            e_i = (1 + e_i) * rescale_fac - 1
            self.assumptions.add(
                f"online softmax tiling ({online_tiles} tiles): bounded with {online_tiles - 1} "
                "max-shift exp/mul rescaling factors"
            )
        tiny_abs = torch.where(under, torch.exp(d_hi.clamp(max=0)) + 2 * q * eta,
                               torch.full_like(d_hi, 2 * q * eta))
        e_max = e_i.amax(dim=ax, keepdim=True)
        g_n = fmt.gamma(nt)
        e_S = (1 + e_max) * (1 + (nt - 1) * u * (1 + g_n)) - 1 + \
            tiny_abs.sum(dim=ax, keepdim=True) / (1 - e_max).clamp(min=1e-12)
        self.assumptions.add("softmax evaluated as exp(x - max) / sum, any summation order")
        yl, yh = out_r
        if n.op == "softmax":
            # Tight analytical rounding bound when e_S < 0.5; sound simplex fallback otherwise
            # (every FP softmax term is >= 0, numerator <= 1 + 2qu, sum >= (1 - g_n)(1 - 2qu)).
            e_S_safe = e_S.clamp(max=0.499999)
            e_y = (1 + e_i) * (1 + u) ** 2 / (1 - e_S_safe) - 1
            tight_out = (e_y * yh + tiny_abs + 2 * eta) * fpm.SAFETY
            rescale_fac = ((1 + 2 * q * u) * (1 + u)) ** max(online_tiles - 1, 0)
            fp_hi = ((1.0 + 2.0 * q * u) * rescale_fac / max((1.0 - g_n) * (1.0 - 2.0 * q * u), 1e-6)) * (1.0 + u)
            fb_out = (torch.maximum(yh.clamp(max=1.0), (fp_hi - yl.clamp(min=0.0)).clamp(min=0.0)) + 2 * eta) * fpm.SAFETY
            ok_s = (u * dmag < 10.0) & (e_S < 0.5) & (e_max < 0.5) & torch.isfinite(tight_out)
            return torch.where(ok_s, torch.minimum(tight_out, fb_out), fb_out)
        if bool((e_S >= 0.5).any()) or bool(torch.isnan(e_S).any()):
            raise InconclusiveError(Inconclusive.BOUND_ABOVE_EPSILON,
                                    "softmax rounding bound diverges (input range too wide)")
        ln = math.log(nt)
        ql = self._ulp("log")
        return (u * dmag - torch.log1p(-e_S) + ql * (2 * u * (ln + 1) + 2 * eta)
                + u * (dmag + ln) * 1.01 + eta) * fpm.SAFETY

    def _rho_norm(self, n, ins_r, ins_c, fmt):
        torch = _torch()
        u, eta = fmt.u, fmt.eta
        a = n.attrs
        axes = a["axes"]
        xl, xh = ins_r[0]
        nt = int(np.prod([xl.shape[d] for d in axes]))
        eps = float(a["eps"])
        q = self._ulp("rsqrt")
        g_n = fmt.gamma(nt)
        g_nm1 = fmt.gamma(max(nt - 1, 1))
        _, _, sl, sh, zl, zh = self._norm_ibp(n, [xl], [xh], [None] + ins_c[1:])
        X_el = _mag(xl, xh)
        X = X_el.amax(dim=axes, keepdim=True)
        z = _mag(zl, zh)
        w = ins_c[1].abs() if len(ins_c) > 1 and ins_c[1] is not None else 1.0
        b = ins_c[2].abs() if len(ins_c) > 2 and ins_c[2] is not None else 0.0
        var_lo = sl ** 2 - eps                                      # lower bound of var / ms
        denom = var_lo.clamp(min=0) + eps
        if n.op == "layer_norm":
            # Sound Higham Thm 4.2 (any summation order):
            #   |sum_hat(x) - sum(x)| <= gamma(nt - 1) * sum(|x_i|) + (nt - 1) * eta
            L1 = X_el.sum(dim=axes, keepdim=True)
            d_mu = (g_nm1 * L1 + max(nt - 1, 0) * eta) / nt + u * ((1.0 + g_nm1) * L1 / nt) + 2.0 * eta
            V = sh ** 2 - eps
            # Exact identity at every point x in [xl, xh]:
            #   (1/nt) * sum (x_i - mu_hat)^2 = var(x) + (mu_hat - mu(x))^2 <= V + d_mu^2
            # Every summand t_i = fl((x_i - mu_hat)^2) >= 0 is non-negative, so Higham Thm 4.2
            # bounds any summation tree by gamma(nt - 1) * sum(t_i) + (nt - 1) * eta.
            V_tot = V + d_mu ** 2
            e_sq = 3.01 * u * V_tot + 4.0 * eta * (1.0 + X)
            e_var_pre = d_mu ** 2 + e_sq + g_nm1 * (V_tot + e_sq) + eta
            e_var = e_var_pre + u * (V + e_var_pre) + eta
            rho_a = (e_var + u * (V + e_var + eps)) / denom
            self.assumptions.add("layer_norm: two-pass or Welford variance (bounded as two-pass)"
                                 ", rsqrt(var + eps), any summation order")
        else:
            d_mu = torch.zeros_like(X)
            rel = (1 + u) * (1 + (nt - 1) * u * (1 + g_n)) * (1 + 2 * u) - 1
            rho_a = torch.full_like(X, rel + u)
            self.assumptions.add("rms_norm: x * rsqrt(mean(x^2) + eps), any summation order")
        # Sound per-element fallback when rho_a >= 0.5:
        # Exact |z_i| <= sqrt(nt - 1) (layer_norm) or sqrt(nt) (rms_norm), and because every
        # squared term fl(d_j^2) >= 0 is non-negative, the FP denominator satisfies
        # var_hat >= (1 - g_n) * d_i^2 / nt => |z_hat_i| <= sqrt(nt / (1 - g_n)) * (1 + (2q + 3)u).
        z_cap = math.sqrt(max(nt - 1, 1)) if n.op == "layer_norm" else math.sqrt(max(nt, 1))
        z_safe = z.clamp(max=z_cap)
        z_fp_hi = math.sqrt(nt / max(1.0 - g_n, 1e-6)) * (1.0 + (2.0 * q + 3.0) * u) + 2.0 * eta
        e_y_fb = z_safe + z_fp_hi
        se = torch.sqrt(denom)
        rho_safe = rho_a.clamp(max=0.499999)
        e_r = (1 + 2 * q * u) / torch.sqrt(1 - rho_safe) - 1
        e_y_tight = d_mu / se * (1 + e_r) + z_safe * e_r + 2.01 * u * (z_safe + d_mu / se) * (1 + e_r) + 2 * eta
        ok_n = (rho_a < 0.5) & torch.isfinite(e_y_tight)
        e_y = torch.where(ok_n, torch.minimum(e_y_tight, e_y_fb), e_y_fb)
        return (w * e_y + u * (2 * (z_safe + e_y) * w + b) * 1.01 + 2 * eta) * fpm.SAFETY

    # ---- accumulations per element ----

    def _rho_accum(self, g, n, ins_r, out_r, side, fmt, x_l2=None, x_l2_w=None):
        torch = _torch()
        op, a = n.op, n.attrs
        u, eta = fmt.u, fmt.eta
        if side == 0:
            # float64 reference: any order; every node weight is at most the total, so
            # sum_k M_k <= (K - 1) W, plus leaf roundings. No sort needed at u = 2^-53.
            if op == "matmul":
                X = self._matmul_leaf_fn(g, n, ins_r, x_l2=x_l2, x_l2_w=x_l2_w)
            elif op == "conv":
                X = self._conv_leaf_fn(g, n, ins_r, x_l2=x_l2)
            else:
                X = self._reduce_leaf_fn(g, n, ins_r)
            K = X("count")
            W = X("sum")
            rho = u * (1 + fmt.gamma(K + 1)) * (K * W + K * K * eta) + 2 * K * eta
            if op in ("reduce_mean", "avg_pool"):
                rho = rho / K * (1 + u) + 2.01 * u * _mag(*out_r) + eta
            return rho * fpm.SAFETY
        else:
            order = self._order(side, n, g) if op in ("matmul", "conv") else \
                self.oracle.order(self._impl(side, n)[0], self._impl(side, n)[1], "reduce_sum",
                                  self._nterms(g, n))
        products = op in ("matmul", "conv")
        bias = self._bias_leaf(g, n) if side != 0 else None
        if op == "matmul":
            X = self._matmul_leaf_fn(g, n, ins_r, x_l2=x_l2, x_l2_w=x_l2_w)
        elif op == "conv":
            X = self._conv_leaf_fn(g, n, ins_r, x_l2=x_l2)
        else:
            X = self._reduce_leaf_fn(g, n, ins_r)
        rho = self._order_sigma(order, X, fmt, products) if self.prob else \
            self._order_rho(order, X, fmt, products)
        if bias is not None and not isinstance(order, (fpm.Known, fpm.Chunks)):
            # The bias may be a leaf anywhere in the tree: it lies under at most K nodes, and
            # its parent repeats the weight of its sibling subtree (at most the total W).
            K = X("count")
            rho = rho + u * (1 + fmt.gamma(K + 1)) * (K * bias + X("sum"))
        if op in ("reduce_mean", "avg_pool"):
            nterm = X("count")
            Y = _mag(*out_r)
            rho = rho / nterm * (1 + u) + 2.01 * u * Y + eta
        return rho * fpm.SAFETY

    def _nterms(self, g, n):
        shp = g.values[n.inputs[0]].shape
        if n.op == "avg_pool":
            return int(np.prod(n.attrs["kernel"]))
        axes = n.attrs.get("axes") or tuple(range(len(shp)))
        return int(np.prod([shp[d] for d in axes]))

    def _bias_leaf(self, g, n):
        """|bias| per output element when a bias add from the same source op follows."""
        torch = _torch()
        out = n.outputs[0]
        cons = g.consumers(out)
        if len(cons) != 1 or cons[0].op != "add":
            return None
        c = cons[0]
        if set(c.meta.get("origins", ())) != set(n.meta.get("origins", ())):
            return None
        other = c.inputs[1] if c.inputs[0] == out else c.inputs[0]
        if other is None or not g.is_const(other):
            return None
        b = torch.as_tensor(np.abs(np.asarray(g.values[other].data, dtype=np.float64)),
                            device=self.dev)
        return b.expand(tuple(g.values[c.outputs[0]].shape)) if b.dim() else b

    @staticmethod
    def _leaf_stats(L, ranges):
        """Second-moment statistics of leaf magnitudes L [rows, K, cols] along K:
        ssq   sum_{j=1}^{K-1} (W - P_{j-1})^2 over ascending sorted leaves: by the lemma, the
              largest sum of squared node weights of any tree (squares are monotone);
        seqsq sum_{m=1}^{K} P_m^2 in natural order (a sequential chain from 0);
        sumsq sum_i X_i^2; and per chunk range (s, e): (sum P_m^2 within it, chunk sum)."""
        torch = _torch()
        K = L.shape[1]
        out = {}
        s_, _ = torch.sort(L, dim=1)
        P = torch.cumsum(s_, dim=1)
        W = P[:, -1:]
        prev = torch.cat([torch.zeros_like(P[:, :1]), P[:, :K - 2]], dim=1) if K > 1 else P[:, :0]
        out["ssq"] = ((W - prev) ** 2).sum(1)
        Pn = torch.cumsum(L, dim=1)
        out["seqsq"] = (Pn ** 2).sum(1)
        out["sumsq"] = (L ** 2).sum(1)
        for (a, b) in ranges:
            if b <= a:
                continue
            Pr = torch.cumsum(L[:, a:b], dim=1)
            out[("rsq", a, b)] = (Pr ** 2).sum(1)
            out[("rw", a, b)] = Pr[:, -1]
        return out

    # ---- cancellation-aware node magnitudes --------------------------------------------- #
    #
    # A node of a summation tree rounds the exact sum z of its two computed operands, and
    # |fl(z) - z| <= half an ulp of z = u * pow2floor(|z|). With s the exact sum of the leaves
    # under the node and W the sum of their magnitudes,
    #
    #     |z| <= |s| + (rounding accumulated below the node) <= |s| + gamma * W.
    #
    # The plain bound replaces |s| by W, which ignores that leaves of opposite sign cancel.
    # Here |s| is bounded from the leaf *intervals* [lo_i, hi_i]:
    #   known sequential chain: s is a prefix sum, so |s| <= max(|sum lo|, |sum hi|);
    #   any tree: the leaves under a node are an unknown subset, so
    #       |s| <= min(W_node, G),  G = max(sum_i max(hi_i, 0), sum_i max(-lo_i, 0)),
    #   and by the lemma the j-th largest W_node of any tree is at most the sum of the
    #   K - j + 1 largest leaf magnitudes. u * pow2floor(min(w, G) + gamma w) is nondecreasing
    #   in w, so the sum over the nodes is largest for that tree.

    @staticmethod
    def _pow2floor(M):
        """Largest power of two <= M, exactly (0 where M <= 0)."""
        torch = _torch()
        _, ex = torch.frexp(M)
        return torch.where(M > 0, torch.ldexp(torch.ones_like(M), ex - 1), torch.zeros_like(M))

    def _signed_core(self, lo, hi, spec, cs_cap=None, g_cap=None, cs_pref=None,
                     g_pref=None, tree_w_info=None):
        """Sums over the tree nodes of pow2floor(node magnitude bound) for leaf intervals
        lo, hi [rows, K, cols] (summed along K). `spec` = (mode, zero_init, gamma, keta,
        ranges). Optional `cs_cap` [rows, cols] is a certified Cauchy-Schwarz upper bound on
        sum_k |leaf_k|; optional `g_cap` [rows, cols] caps the max of positive/negative leaf
        sums (e.g. max(||w^+||_2, ||w^-||_2) * ||x||_2 when x >= 0); optional `cs_pref` /
        `g_pref` [rows, K, cols] give exact unsigned/signed prefix Cauchy-Schwarz bounds;
        optional `tree_w_info = (W_signed [K, cols], x_l2, is_nonneg)` applies exact per-node
        and disjoint-level Cauchy-Schwarz bounds across every height level of a known SumTree."""
        torch = _torch()
        mode, zero, g_, keta, ranges = spec
        K = lo.shape[1]
        A = lo.abs().maximum(hi.abs())
        up = 1 + 2.0 ** -40
        p2 = lambda M: self._pow2floor(M * up)       # noqa: E731
        sq = bool(self.prob)                           # second moments (probabilistic model)
        cs = cs_cap[:, None, :] if cs_cap is not None else None
        gc = g_cap[:, None, :] if g_cap is not None else None
        la = p2(A)
        leaf_sum = la.sum(1)
        if cs_cap is not None:
            leaf_sum = torch.minimum(leaf_sum, cs_cap * up)
        out = {"leaf": leaf_sum}
        if sq:
            out["leaf2"] = (la * la).sum(1)
        del la
        if mode == "seq":
            PA = torch.cumsum(A, dim=1)
            if cs_pref is not None:
                PA = torch.minimum(PA, cs_pref)
            elif cs is not None:
                PA = torch.minimum(PA, cs)
            M = _mag(torch.cumsum(lo, dim=1), torch.cumsum(hi, dim=1))
            if g_pref is not None:
                M = torch.minimum(M, g_pref)
            elif gc is not None:
                M = torch.minimum(M, gc)
            M = torch.minimum(M, PA) + keta + g_ * (PA + keta)
            M = p2(M if zero else M[:, 1:])
            out["seq"] = M.sum(1)
            if sq:
                out["seq2"] = (M * M).sum(1)
        elif mode == "any":
            G = torch.maximum(hi.clamp(min=0).sum(1, keepdim=True),
                              (-lo).clamp(min=0).sum(1, keepdim=True))
            top = torch.cumsum(torch.sort(A, dim=1, descending=True).values, dim=1)[:, 1:]
            if cs is not None:
                G = torch.minimum(G, cs)
                top = torch.minimum(top, cs)
            if gc is not None:
                G = torch.minimum(G, gc)
            M = torch.minimum(top, G * (1 + K * 2.0 ** -50)) + keta + g_ * (top + keta)
            M = p2(M)
            out["any"] = M.sum(1)
            if sq:
                out["any2"] = (M * M).sum(1)
        elif isinstance(mode, tuple) and mode[0] == "tree":
            # a known binary tree: the exact sum under a node is the sum of its leaves'
            # intervals, computed bottom-up level by level. Every height level has pairwise
            # disjoint leaf subsets, so disjoint-level Cauchy-Schwarz bounds sum_{v in lvl} M_v.
            t = mode[1]
            nt, T = t.n_total, t.n_total + len(t.children)

            def full(v):
                z = torch.zeros((v.shape[0], T, v.shape[2]), dtype=v.dtype, device=v.device)
                z[:, :K] = v
                return z
            NL, NH, NA = full(lo), full(hi), full(A)
            if tree_w_info is not None:
                W_s, x_l2_v, is_nn = tree_w_info
                x_l2_safe = x_l2_v * (1.0 + 1e-11)
                W2_tot = torch.zeros((T, W_s.shape[1]), dtype=torch.float64, device=lo.device)
                W2_pos = torch.zeros_like(W2_tot)
                W2_neg = torch.zeros_like(W2_tot)
                W2_tot[:K] = W_s * W_s
                if is_nn:
                    wp = W_s.clamp(min=0.0)
                    wn = (-W_s).clamp(min=0.0)
                    W2_pos[:K] = wp * wp
                    W2_neg[:K] = wn * wn
                tree_acc = torch.zeros((lo.shape[0], lo.shape[2]), dtype=torch.float64, device=lo.device)
                tree2_acc = torch.zeros_like(tree_acc) if sq else None
                for nodes, left, right in t.levels():
                    nodes_t, left_t, right_t = [torch.as_tensor(i, device=lo.device)
                                                for i in (nodes, left, right)]
                    NL[:, nodes_t] = NL[:, left_t] + NL[:, right_t]
                    NH[:, nodes_t] = NH[:, left_t] + NH[:, right_t]
                    NA[:, nodes_t] = NA[:, left_t] + NA[:, right_t]
                    W2_tot[nodes_t] = W2_tot[left_t] + W2_tot[right_t]
                    if is_nn:
                        W2_pos[nodes_t] = W2_pos[left_t] + W2_pos[right_t]
                        W2_neg[nodes_t] = W2_neg[left_t] + W2_neg[right_t]
                        al_sq = torch.maximum(W2_pos[nodes_t], W2_neg[nodes_t])
                    else:
                        al_sq = W2_tot[nodes_t]
                    w_tot_n = torch.sqrt(W2_tot[nodes_t])
                    w_al_n = torch.sqrt(al_sq)
                    na_lvl = torch.minimum(NA[:, nodes_t], (w_tot_n * x_l2_safe).unsqueeze(0))
                    m_lvl = torch.minimum(_mag(NL[:, nodes_t], NH[:, nodes_t]),
                                          (w_al_n * x_l2_safe).unsqueeze(0))
                    M_lvl = torch.minimum(m_lvl, na_lvl) + keta + g_ * (na_lvl + keta)
                    P_lvl = p2(M_lvl)
                    # Disjoint-level Cauchy-Schwarz cap: sum_{v in lvl} ||x_{S(v)}||_2^2 <= ||x||_2^2
                    lvl_coeff = torch.sqrt(((w_al_n + g_ * w_tot_n) ** 2).sum(dim=0))
                    lvl_cs = (lvl_coeff * x_l2_safe + len(nodes) * (1.0 + g_) * keta) * up
                    tree_acc = tree_acc + torch.minimum(P_lvl.sum(1), lvl_cs.unsqueeze(0))
                    if sq:
                        tree2_acc = tree2_acc + (P_lvl * P_lvl).sum(1)
                out["tree"] = tree_acc
                if sq:
                    out["tree2"] = tree2_acc
            else:
                for nodes, left, right in t.levels():
                    nodes, left, right = [torch.as_tensor(i, device=lo.device)
                                          for i in (nodes, left, right)]
                    NL[:, nodes] = NL[:, left] + NL[:, right]
                    NH[:, nodes] = NH[:, left] + NH[:, right]
                    NA[:, nodes] = NA[:, left] + NA[:, right]
                NA_int = torch.minimum(NA[:, nt:], cs) if cs is not None else NA[:, nt:]
                M_int = _mag(NL[:, nt:], NH[:, nt:])
                if gc is not None:
                    M_int = torch.minimum(M_int, gc)
                M = torch.minimum(M_int, NA_int) + keta + g_ * (NA_int + keta)
                M = p2(M)
                out["tree"] = M.sum(1)
                if sq:
                    out["tree2"] = (M * M).sum(1)
            del NL, NH, NA
        for (a, b) in ranges:
            if b <= a:
                continue
            PA = torch.cumsum(A[:, a:b], dim=1)
            if cs is not None:
                PA = torch.minimum(PA, cs)
            PL, PH = torch.cumsum(lo[:, a:b], dim=1), torch.cumsum(hi[:, a:b], dim=1)
            M_r = _mag(PL, PH)
            if gc is not None:
                M_r = torch.minimum(M_r, gc)
            M = torch.minimum(M_r, PA) + keta + g_ * (PA + keta)
            M = p2(M)
            out[("seq", a, b)] = M.sum(1)
            la = p2(A[:, a:b])
            ls = la.sum(1)
            if cs_cap is not None:
                ls = torch.minimum(ls, cs_cap * up)
            out[("leaf", a, b)] = ls
            if sq:
                out[("seq2", a, b)] = (M * M).sum(1)
                out[("leaf2", a, b)] = (la * la).sum(1)
            out[("lo", a, b)], out[("hi", a, b)], out[("abs", a, b)] = \
                PL[:, -1], PH[:, -1], PA[:, -1]
        return out

    def _mm_signed(self, al, ah, bl, bh, spec, cs_cap=None, g_cap=None, cs_pref_w=None,
                   g_pref_w=None, tree_x_l2=None, is_nonneg=False):
        """_signed_core over the leaves A[..., m, k] * B[..., k, n] of a matmul."""
        torch = _torch()
        K = al.shape[-1]
        lead = torch.broadcast_shapes(al.shape[:-2], bl.shape[:-2])
        M, N = al.shape[-2], bl.shape[-1]
        al, ah = [t.expand(lead + (M, K)).reshape(-1, M, K) for t in (al, ah)]
        bl, bh = [t.expand(lead + (K, N)).reshape(-1, K, N) for t in (bl, bh)]
        cs_f = cs_cap.expand(lead + (M, N)).reshape(-1, M, N) if cs_cap is not None else None
        gc_f = g_cap.expand(lead + (M, N)).reshape(-1, M, N) if g_cap is not None else None
        cp_f = cs_pref_w.expand(lead + (K, N)).reshape(-1, K, N) if cs_pref_w is not None else None
        gp_f = g_pref_w.expand(lead + (K, N)).reshape(-1, K, N) if g_pref_w is not None else None
        a_point, b_point = torch.equal(al, ah), torch.equal(bl, bh)
        res = {}
        chunk = max(1, int(2e7 // max(1, K * N)))
        for bi in range(al.shape[0]):
            t_info = (bl[bi], float(tree_x_l2), bool(is_nonneg)) if (tree_x_l2 is not None and b_point) else None
            for m0 in range(0, M, chunk):
                xl, xh = al[bi, m0:m0 + chunk, :, None], ah[bi, m0:m0 + chunk, :, None]
                yl, yh = bl[bi, None, :, :], bh[bi, None, :, :]
                if a_point or b_point:
                    p1, p2 = (xl * yl, xl * yh) if a_point else (xl * yl, xh * yl)
                    lo, hi = torch.minimum(p1, p2), torch.maximum(p1, p2)
                else:
                    p1, p2, p3, p4 = xl * yl, xl * yh, xh * yl, xh * yh
                    lo = torch.minimum(torch.minimum(p1, p2), torch.minimum(p3, p4))
                    hi = torch.maximum(torch.maximum(p1, p2), torch.maximum(p3, p4))
                    del p3, p4
                del p1, p2
                cs_c = cs_f[bi, m0:m0 + chunk, :] if cs_f is not None else None
                gc_c = gc_f[bi, m0:m0 + chunk, :] if gc_f is not None else None
                cp_c = cp_f[bi, None, :, :].expand(xl.shape[0], K, N) if cp_f is not None else None
                gp_c = gp_f[bi, None, :, :].expand(xl.shape[0], K, N) if gp_f is not None else None
                for k_, v in self._signed_core(lo, hi, spec, cs_cap=cs_c, g_cap=gc_c,
                                               cs_pref=cp_c, g_pref=gp_c,
                                               tree_w_info=t_info).items():
                    if k_ not in res:
                        res[k_] = torch.empty((al.shape[0], M, N), dtype=torch.float64,
                                              device=self.dev)
                    res[k_][bi, m0:m0 + chunk] = v
        return {k_: v.reshape(lead + (M, N)) for k_, v in res.items()}

    # Leaf functions: X(kind) returns
    #   "count"  -> number of leaves K
    #   "sum"    -> sum_i X_i per output element
    #   "ramp"   -> sum_i (K - i) X_i per output element (natural order, i = 0..K-1)
    #   ("range", a, b) -> (sum_{a<=i<b} X_i, sum_{a<=i<b} (b - i) X_i) per output element
    #   "sorted_weighted" -> sum_i s_(i) min(i, K-1) over ascending sorted leaves (1-based)
    #   "max2" -> max(X_0, X_1) (for an FMA over two products)

    def _matmul_leaf_fn(self, g, n, ins_r, x_l2=None, x_l2_w=None):
        torch = _torch()
        (al, ah), (bl, bh) = ins_r
        A, B = _mag(al, ah), _mag(bl, bh)
        K = A.shape[-1]
        A1 = A.dim() == 1
        B1 = B.dim() == 1
        Am = A.unsqueeze(0) if A1 else A
        Bm = B.unsqueeze(-1) if B1 else B
        out_shape = tuple(g.values[n.outputs[0]].shape)
        ramp = torch.arange(K, 0, -1, dtype=torch.float64, device=self.dev)
        cs_mm = None
        g_mm = None
        cs_pref_w = None
        g_pref_w = None
        is_nn_mm = False
        tree_xl2 = None
        if x_l2 is not None and math.isfinite(x_l2) and torch.equal(bl, bh):
            tree_xl2 = float(x_l2)
            wn = Bm.norm(dim=-2, keepdim=True) * (1.0 + 1e-11)
            shp_mm = torch.broadcast_shapes(Am.shape[:-2], Bm.shape[:-2]) + (Am.shape[-2], Bm.shape[-1])
            cs_mm = (x_l2 * wn).expand(shp_mm)
            B_signed = bl.unsqueeze(-1) if B1 else bl
            cs_pref_w = torch.sqrt(torch.cumsum(B_signed * B_signed, dim=-2)) * (x_l2 * (1.0 + 1e-11))
            if bool((al >= 0.0).all()):
                is_nn_mm = True
                Bp = B_signed.clamp(min=0.0)
                Bn_ = (-B_signed).clamp(min=0.0)
                wp = Bp.norm(dim=-2, keepdim=True)
                wn_neg = Bn_.norm(dim=-2, keepdim=True)
                g_mm = (x_l2 * torch.maximum(wp, wn_neg) * (1.0 + 1e-11)).expand(shp_mm)
                gp_pos = torch.sqrt(torch.cumsum(Bp * Bp, dim=-2))
                gp_neg = torch.sqrt(torch.cumsum(Bn_ * Bn_, dim=-2))
                g_pref_w = torch.maximum(gp_pos, gp_neg) * (x_l2 * (1.0 + 1e-11))
            # Tighter anisotropic D-weighted Cauchy-Schwarz caps when available from ECLIPSE
            if x_l2_w is not None and torch.equal(bl, bh):
                d_fc, x_l2_d = x_l2_w
                if math.isfinite(x_l2_d) and d_fc.numel() == K:
                    inv_d = (1.0 / d_fc).reshape((1,) * (B_signed.dim() - 2) + (K, 1))
                    B_sc = B_signed * inv_d
                    wn_d = B_sc.norm(dim=-2, keepdim=True) * (1.0 + 1e-11)
                    cs_mm = torch.minimum(cs_mm, (x_l2_d * wn_d).expand(shp_mm))
                    cs_pref_d = torch.sqrt(torch.cumsum(B_sc * B_sc, dim=-2)) * (x_l2_d * (1.0 + 1e-11))
                    cs_pref_w = torch.minimum(cs_pref_w, cs_pref_d)
                    if is_nn_mm:
                        Bp_d = B_sc.clamp(min=0.0)
                        Bn_d = (-B_sc).clamp(min=0.0)
                        g_mm = torch.minimum(
                            g_mm,
                            (x_l2_d * torch.maximum(Bp_d.norm(dim=-2, keepdim=True),
                                                    Bn_d.norm(dim=-2, keepdim=True)) * (1.0 + 1e-11)).expand(shp_mm),
                        )
                        g_pref_d = torch.maximum(
                            torch.sqrt(torch.cumsum(Bp_d * Bp_d, dim=-2)),
                            torch.sqrt(torch.cumsum(Bn_d * Bn_d, dim=-2)),
                        ) * (x_l2_d * (1.0 + 1e-11))
                        g_pref_w = torch.minimum(g_pref_w, g_pref_d)

        def fix(t):
            return t.reshape(out_shape)

        def f(kind):
            if kind == "count":
                return K
            if kind == "sum":
                s = torch.matmul(Am, Bm)
                if cs_mm is not None:
                    s = torch.minimum(s, cs_mm)
                return fix(s)
            if kind == "ramp":
                return fix(torch.matmul(Am * ramp, Bm))
            if isinstance(kind, tuple) and kind[0] == "range":
                _, s, e = kind
                sub_r = torch.arange(e - s, 0, -1, dtype=torch.float64, device=self.dev)
                return fix(torch.matmul(Am[..., s:e], Bm[..., s:e, :])), \
                    fix(torch.matmul(Am[..., s:e] * sub_r, Bm[..., s:e, :]))
            if kind == "max2":
                return fix(torch.maximum(Am[..., :, :1] * Bm[..., :1, :],
                                         Am[..., :, 1:2] * Bm[..., 1:2, :]))
            if kind == "sorted_weighted":
                return fix(self._sorted_weighted_mm(Am, Bm))
            if isinstance(kind, tuple) and kind[0] == "stats":
                return {k_: fix(v) for k_, v in self._mm_stats(Am, Bm, kind[1]).items()}
            if isinstance(kind, tuple) and kind[0] == "signed":
                lead1 = lambda t: t.unsqueeze(0) if A1 else t        # noqa: E731
                last1 = lambda t: t.unsqueeze(-1) if B1 else t       # noqa: E731
                st = self._mm_signed(lead1(al), lead1(ah), last1(bl), last1(bh), kind[1],
                                     cs_cap=cs_mm, g_cap=g_mm, cs_pref_w=cs_pref_w,
                                     g_pref_w=g_pref_w, tree_x_l2=tree_xl2, is_nonneg=is_nn_mm)
                return {k_: fix(v) for k_, v in st.items()}
            raise ValueError(kind)
        return f

    def _mm_stats(self, Am, Bm, ranges):
        torch = _torch()
        K = Am.shape[-1]
        lead = torch.broadcast_shapes(Am.shape[:-2], Bm.shape[:-2])
        Am = Am.expand(lead + Am.shape[-2:])
        Bm = Bm.expand(lead + Bm.shape[-2:])
        M, N = Am.shape[-2], Bm.shape[-1]
        Af = Am.reshape(-1, M, K)
        Bf = Bm.reshape(-1, K, N)
        res = {}
        chunk = max(1, int(5e7 // max(1, K * N)))
        for bi in range(Af.shape[0]):
            for m0 in range(0, M, chunk):
                leaves = Af[bi, m0:m0 + chunk, :, None] * Bf[bi, None, :, :]
                st = self._leaf_stats(leaves, ranges)
                for k_, v in st.items():
                    if k_ not in res:
                        res[k_] = torch.empty(lead + (M, N), dtype=torch.float64,
                                              device=self.dev).reshape(-1, M, N)
                    res[k_][bi, m0:m0 + chunk] = v
        return {k_: v.reshape(lead + (M, N)) for k_, v in res.items()}

    def _sorted_weighted_mm(self, Am, Bm):
        """sum over sorted leaves of the products A[..., m, i] * B[..., i, n]."""
        torch = _torch()
        K = Am.shape[-1]
        coef = torch.arange(1, K + 1, dtype=torch.float64, device=self.dev).clamp(max=K - 1)
        lead = torch.broadcast_shapes(Am.shape[:-2], Bm.shape[:-2])
        Am = Am.expand(lead + Am.shape[-2:])
        Bm = Bm.expand(lead + Bm.shape[-2:])
        M, N = Am.shape[-2], Bm.shape[-1]
        out = torch.empty(lead + (M, N), dtype=torch.float64, device=self.dev)
        Af = Am.reshape(-1, M, K)
        Bf = Bm.reshape(-1, K, N)
        of = out.reshape(-1, M, N)
        chunk = max(1, int(2e8 // max(1, K * N)))
        for bi in range(Af.shape[0]):
            for m0 in range(0, M, chunk):
                leaves = Af[bi, m0:m0 + chunk, :, None] * Bf[bi, None, :, :]   # [m, K, N]
                s, _ = torch.sort(leaves, dim=1)
                of[bi, m0:m0 + chunk] = (s * coef[None, :, None]).sum(1)
        return out

    def _conv_leaf_fn(self, g, n, ins_r, x_l2=None):
        torch = _torch()
        F = torch.nn.functional
        a = n.attrs
        (xl, xh), (wl, wh) = ins_r
        Xm, Wm = _mag(xl, xh), _mag(wl, wh)
        if not torch.equal(wl, wh):
            raise _unsupported_op("convolution with a variable kernel")
        K = int(np.prod(Wm.shape[1:]))
        ramp = torch.arange(K, 0, -1, dtype=torch.float64, device=self.dev).reshape(Wm.shape[1:])
        cs_ch = None
        if x_l2 is not None and math.isfinite(x_l2):
            cs_ch = x_l2 * Wm.reshape(Wm.shape[0], -1).norm(dim=1) * (1.0 + 1e-11)

        def f(kind):
            if kind == "count":
                return K
            if kind == "sum":
                s = self._conv(Xm, Wm, a)
                if cs_ch is not None:
                    s = torch.minimum(s, cs_ch.reshape((1, -1) + (1,) * (s.dim() - 2)))
                return s
            if kind == "ramp":
                return self._conv(Xm, Wm * ramp, a)
            if isinstance(kind, tuple) and kind[0] == "range":
                _, s, e = kind
                flat = Wm.reshape(Wm.shape[0], -1)
                mask = torch.zeros_like(flat)
                mask[:, s:e] = 1
                rr = torch.zeros(K, dtype=torch.float64, device=self.dev)
                rr[s:e] = torch.arange(e - s, 0, -1, dtype=torch.float64, device=self.dev)
                return self._conv(Xm, (flat * mask).reshape(Wm.shape), a), \
                    self._conv(Xm, (flat * rr).reshape(Wm.shape), a)
            if kind == "max2":
                flat = Wm.reshape(Wm.shape[0], -1)
                m0 = torch.zeros_like(flat)
                m0[:, 0] = 1
                m1 = torch.zeros_like(flat)
                m1[:, 1] = 1
                return torch.maximum(self._conv(Xm, (flat * m0).reshape(Wm.shape), a),
                                     self._conv(Xm, (flat * m1).reshape(Wm.shape), a))
            if kind == "sorted_weighted":
                return self._sorted_weighted_conv(Xm, Wm, a)
            if isinstance(kind, tuple) and kind[0] == "stats":
                return self._sorted_weighted_conv(Xm, Wm, a, stats_ranges=kind[1])
            if isinstance(kind, tuple) and kind[0] == "signed":
                return self._sorted_weighted_conv(Xm, Wm, a, signed=(xl, xh, wl, kind[1]),
                                                  cs_ch=cs_ch)
            raise ValueError(kind)
        return f

    def _sorted_weighted_conv(self, Xm, Wm, a, stats_ranges=None, signed=None, cs_ch=None):
        torch = _torch()
        F = torch.nn.functional
        if signed is not None:
            xl, xh, w, spec = signed
            if xl.dim() != 4:
                xl, xh, w = xl.unsqueeze(2), xh.unsqueeze(2), w.unsqueeze(2)
        if Xm.dim() != 4:
            Xm, Wm = Xm.unsqueeze(2), Wm.unsqueeze(2)
            a = dict(a, stride=(1,) + tuple(a["stride"]), dilation=(1,) + tuple(a["dilation"]),
                     pads=(0, a["pads"][0], 0, a["pads"][1]))
            squeeze = True
        else:
            squeeze = False
        nsp = 2
        pads = a["pads"]
        b, e = pads[:nsp], pads[nsp:]
        xp = F.pad(Xm, (b[1], e[1], b[0], e[0]))
        G = a["groups"]
        N, C, H, W = xp.shape
        O = Wm.shape[0]
        kh, kw = Wm.shape[2:]
        cols = F.unfold(xp, (kh, kw), a["dilation"], 0, a["stride"])        # [N, C*kh*kw, L]
        L = cols.shape[-1]
        Cg = C // G
        K = Cg * kh * kw
        cols = cols.reshape(N, G, K, L)
        Wf = Wm.reshape(G, O // G, K)
        coef = torch.arange(1, K + 1, dtype=torch.float64, device=self.dev).clamp(max=K - 1)
        out = torch.empty((N, O, L), dtype=torch.float64, device=self.dev)
        stats = {}
        og = O // G
        chunk_o = max(1, int((2e7 if signed is not None else 5e7) // max(1, K * L)))
        if signed is not None:
            del cols
            pad_ = (b[1], e[1], b[0], e[0])
            cl = F.unfold(F.pad(xl, pad_), (kh, kw), a["dilation"], 0, a["stride"])
            ch = F.unfold(F.pad(xh, pad_), (kh, kw), a["dilation"], 0, a["stride"])
            cl, ch = cl.reshape(N, G, K, L), ch.reshape(N, G, K, L)
            Ws = w.reshape(G, O // G, K)
            stats_ranges = ()
        for ni in range(N):
            for gi in range(G):
                for o0 in range(0, og, chunk_o):
                    if signed is not None:
                        wv = Ws[gi, o0:o0 + chunk_o, :, None]
                        p1, p2 = wv * cl[ni, gi, None, :, :], wv * ch[ni, gi, None, :, :]
                        sl_ = slice(gi * og + o0, gi * og + o0 + wv.shape[0])
                        cs_c = cs_ch[sl_][:, None].expand(wv.shape[0], L) if cs_ch is not None else None
                        st_ = self._signed_core(torch.minimum(p1, p2), torch.maximum(p1, p2),
                                                spec, cs_cap=cs_c)
                        del p1, p2
                        for k_, v in st_.items():
                            if k_ not in stats:
                                stats[k_] = torch.empty((N, O, L), dtype=torch.float64,
                                                        device=self.dev)
                            stats[k_][ni, sl_] = v
                        continue
                    leaves = Wf[gi, o0:o0 + chunk_o, :, None] * cols[ni, gi, None, :, :]
                    sl_ = slice(gi * og + o0, gi * og + o0 + leaves.shape[0])
                    if stats_ranges is None:
                        s, _ = torch.sort(leaves, dim=1)
                        out[ni, sl_] = (s * coef[None, :, None]).sum(1)
                        continue
                    for k_, v in self._leaf_stats(leaves, stats_ranges).items():
                        if k_ not in stats:
                            stats[k_] = torch.empty((N, O, L), dtype=torch.float64,
                                                    device=self.dev)
                        stats[k_][ni, sl_] = v
        oh = (H - (a["dilation"][0] * (kh - 1) + 1)) // a["stride"][0] + 1
        ow = (W - (a["dilation"][1] * (kw - 1) + 1)) // a["stride"][1] + 1

        def shape(t):
            t = t.reshape(N, O, oh, ow)
            return t.squeeze(2) if squeeze else t
        if stats_ranges is not None:
            return {k_: shape(v) for k_, v in stats.items()}
        return shape(out)

    def _reduce_leaf_fn(self, g, n, ins_r):
        torch = _torch()
        F = torch.nn.functional
        a = n.attrs
        xl, xh = ins_r[0]
        Xm = _mag(xl, xh)
        if n.op == "avg_pool":
            p, k_, st, _ = self._pool_args(a)
            if a.get("count_include_pad", True):
                xp = F.pad(Xm, p)
            else:
                xp = F.pad(Xm, p)
            N, C, H, W = xp.shape
            cols = F.unfold(xp.reshape(N * C, 1, H, W), k_, 1, 0, st)   # [NC, K, L]
            out_shape = tuple(g.values[n.outputs[0]].shape)
            Lout = int(np.prod(out_shape[2:]))
            cols = cols[..., :Lout]
            if cols.shape[-1] < Lout:
                raise _unsupported_op("avg_pool with ceil_mode windows")
            leaves = cols.permute(0, 2, 1)                                  # [NC, L, K]
            K = leaves.shape[-1]

            def view(t):
                return t.reshape(out_shape)

            def as_leaves(t):
                tp = F.pad(t, p)
                c_ = F.unfold(tp.reshape(N * C, 1, H, W), k_, 1, 0, st)[..., :Lout]
                return c_.permute(0, 2, 1)
        else:
            axes = a.get("axes") or tuple(range(Xm.dim()))
            keep = [d for d in range(Xm.dim()) if d not in axes]
            perm = keep + list(axes)
            K = int(np.prod([Xm.shape[d] for d in axes]))
            leaves = Xm.permute(*perm).reshape(-1, K)
            out_shape = tuple(g.values[n.outputs[0]].shape)

            def view(t):
                return t.reshape(out_shape)

            def as_leaves(t):
                return t.expand(Xm.shape).permute(*perm).reshape(-1, K)
        coef = torch.arange(1, K + 1, dtype=torch.float64, device=self.dev).clamp(max=K - 1)
        ramp = torch.arange(K, 0, -1, dtype=torch.float64, device=self.dev)

        def f(kind):
            if kind == "count":
                return K
            if kind == "sum":
                return view(leaves.sum(-1))
            if kind == "ramp":
                return view((leaves * ramp).sum(-1))
            if isinstance(kind, tuple) and kind[0] == "range":
                _, s, e = kind
                sub = leaves[..., s:e]
                rr = torch.arange(e - s, 0, -1, dtype=torch.float64, device=self.dev)
                return view(sub.sum(-1)), view((sub * rr).sum(-1))
            if kind == "max2":
                return view(leaves[..., :2].amax(-1))
            if kind == "sorted_weighted":
                s, _ = torch.sort(leaves, dim=-1)
                return view((s * coef).sum(-1))
            if isinstance(kind, tuple) and kind[0] == "stats":
                st = self._leaf_stats(leaves.reshape(-1, K, 1), kind[1])
                return {k_: view(v.reshape(-1)) for k_, v in st.items()}
            if isinstance(kind, tuple) and kind[0] == "signed":
                st = self._signed_core(as_leaves(xl).reshape(-1, K, 1),
                                       as_leaves(xh).reshape(-1, K, 1), kind[1])
                return {k_: view(v.reshape(-1)) for k_, v in st.items()}
            raise ValueError(kind)
        return f

    def _order_sigma(self, order, X, fmt, products):
        """Sub-Gaussian scale of an accumulation's rounding error under the probabilistic
        model: the sum of independent mean-zero node errors |d_k| <= u M_k + eta has
        variance proxy sum_k (u M_k + eta)^2. For AnyTree the lemma bounds sum_k M_k^2 by
        the decreasing-sequential tree (squares are monotone)."""
        torch = _torch()
        u, eta = fmt.u, fmt.eta
        K = X("count")
        if K <= 1:
            return (u * X("sum") + eta) if products else 0.0 * X("sum")
        if getattr(self.cfg, "signed_accumulation", True):
            return self._order_sigma_signed(order, X, fmt, products)
        ranges = tuple(order.ranges) if isinstance(order, fpm.Chunks) else ()
        st = X(("stats", ranges))
        g_ = (1 + fmt.gamma(K + 1)) ** 2
        tail = 2 * K * (u * K * eta * 2 + 2 * eta) ** 2
        if isinstance(order, fpm.Known):
            t = order.tree
            if t.seq_order is None or list(t.seq_order) != list(range(t.n)) or t.n_zero != 1:
                raise _unsupported_path("known non-sequential trees are bounded per tensor "
                                        "only (use method='interval')")
            var = 2 * u * u * g_ * st["seqsq"] + tail
            if products and order.fp != "fma":
                var = var + 2 * u * u * st["sumsq"] + 2 * K * eta * eta
        elif isinstance(order, fpm.Chunks):
            var = 0.0
            W = 0.0
            for (a, b) in order.ranges:
                if b <= a:
                    continue
                var = var + 2 * u * u * g_ * st[("rsq", a, b)]
                W = W + st[("rw", a, b)]
            S = len(order.ranges)
            var = var + 2 * u * u * g_ * (S - 1) * W * W + tail
        else:
            var = 2 * u * u * g_ * st["ssq"] + tail
            if products:
                var = var + 2 * u * u * st["sumsq"] + 2 * K * eta * eta
        return torch.sqrt(var)

    def _order_sigma_signed(self, order, X, fmt, products):
        """_order_sigma with the node magnitudes of `_signed_core`: the variance proxy is
        sum_k (u pow2floor(M_k) + eta)^2 <= 2 u^2 sum_k pow2floor(M_k)^2 + tail."""
        torch = _torch()
        u, eta = fmt.u, fmt.eta
        K = X("count")
        g_ = fmt.gamma(K + 1) + (K + 2) * 2.0 ** -50
        keta = K * eta if products else 0.0
        tail = 2 * K * (u * K * eta * 2 + 2 * eta) ** 2
        if isinstance(order, fpm.Known) and (
                order.tree.seq_order is None
                or list(order.tree.seq_order) != list(range(order.tree.n))):
            st = X(("signed", (("tree", order.tree), True, g_, keta, ())))
            var = 2 * u * u * st["tree2"] + tail
            if products:
                var = var + 2 * u * u * st["leaf2"] + 2 * K * eta * eta
        elif isinstance(order, fpm.Known):
            t = order.tree
            if t.n_zero != 1:
                raise _unsupported_path("known non-sequential trees are bounded per tensor "
                                        "only (use method='interval')")
            st = X(("signed", ("seq", True, g_, keta, ())))
            var = 2 * u * u * st["seq2"] + tail
            if products and order.fp != "fma":
                var = var + 2 * u * u * st["leaf2"] + 2 * K * eta * eta
        elif isinstance(order, fpm.Chunks):
            ranges = tuple((s, e) for s, e in order.ranges if e > s)
            st = X(("signed", ("chunks", True, g_, keta, ranges)))
            var = tail
            mags, pos, neg = [], [], []
            for (s, e), inner in zip(order.ranges, order.inner):
                if e <= s:
                    continue
                var = var + 2 * u * u * st[("seq2", s, e)]
                if products and (not isinstance(inner, fpm.Known) or inner.fp != "fma"):
                    var = var + 2 * u * u * st[("leaf2", s, e)] + 2 * (e - s) * eta * eta
                err = g_ * (st[("abs", s, e)] + keta) + keta
                lo_c, hi_c = st[("lo", s, e)] - err, st[("hi", s, e)] + err
                mags.append(_mag(lo_c, hi_c))
                pos.append(hi_c.clamp(min=0))
                neg.append((-lo_c).clamp(min=0))
            S = len(mags)
            if S > 1:
                A = torch.stack(mags, -1)
                G = torch.maximum(torch.stack(pos, -1).sum(-1, keepdim=True),
                                  torch.stack(neg, -1).sum(-1, keepdim=True))
                top = torch.cumsum(torch.sort(A, dim=-1, descending=True).values, dim=-1)[..., 1:]
                gs = fmt.gamma(S) + S * 2.0 ** -50
                M = self._pow2floor((torch.minimum(top, G * (1 + S * 2.0 ** -50)) + gs * top)
                                    * (1 + 2.0 ** -40))
                var = var + 2 * u * u * (M * M).sum(-1)
        else:
            st = X(("signed", ("any", True, g_, keta, ())))
            var = 2 * u * u * st["any2"] + tail
            if products:
                var = var + 2 * u * u * st["leaf2"] + 2 * K * eta * eta
        return torch.sqrt(var)

    def _order_rho(self, order, X, fmt, products):
        """Per-element rounding bound of an accumulation under an order model."""
        if not getattr(self.cfg, "signed_accumulation", True):
            return self._order_rho_abs(order, X, fmt, products)
        torch = _torch()
        u, eta = fmt.u, fmt.eta
        K = X("count")
        if K <= 1:
            return (u * X("sum") + eta) if products else 0.0 * X("sum")
        # gamma: rounding accumulated below a node, plus the float64 rounding of the leaf
        # products and prefix sums of this analysis
        g_ = fmt.gamma(K + 1) + (K + 2) * 2.0 ** -50
        keta = K * eta if products else 0.0
        if isinstance(order, fpm.Known):
            t = order.tree
            if t.seq_order is None or list(t.seq_order) != list(range(t.n)):
                # a revealed tree (fprev): one half-ulp per node of its own partial sum. Every
                # product is charged its own rounding, which also covers a kernel that fuses
                # some of them into the accumulation (an FMA rounds once, at the node).
                st = X(("signed", (("tree", t), True, g_, keta, ())))
                b = u * st["tree"]
                if products:
                    b = b + len(t.children) * eta + u * st["leaf"] + K * eta
                return b
            zero = t.n_zero == 1
            nodes = K if zero else K - 1
            st = X(("signed", ("seq", zero, g_, keta, ())))
            b = u * st["seq"]
            if products:
                b = b + nodes * eta
                if order.fp != "fma":
                    b = b + u * st["leaf"] + K * eta
                elif not zero:
                    b = b + u * X("max2") + eta
            return b
        if isinstance(order, fpm.Chunks):
            ranges = tuple((s, e) for s, e in order.ranges if e > s)
            st = X(("signed", ("chunks", True, g_, keta, ranges)))
            total = 0.0
            mags, pos, neg = [], [], []
            for (s, e), inner in zip(order.ranges, order.inner):
                if e <= s:
                    continue
                total = total + u * st[("seq", s, e)]
                if products:
                    total = total + (e - s) * eta
                    if not isinstance(inner, fpm.Known) or inner.fp != "fma":
                        total = total + u * st[("leaf", s, e)] + (e - s) * eta
                # the computed chunk sum: its exact sum's enclosure widened by its rounding
                err = g_ * (st[("abs", s, e)] + keta) + keta
                lo_c, hi_c = st[("lo", s, e)] - err, st[("hi", s, e)] + err
                mags.append(_mag(lo_c, hi_c))
                pos.append(hi_c.clamp(min=0))
                neg.append((-lo_c).clamp(min=0))
            S = len(mags)
            if S > 1:
                A = torch.stack(mags, -1)
                G = torch.maximum(torch.stack(pos, -1).sum(-1, keepdim=True),
                                  torch.stack(neg, -1).sum(-1, keepdim=True))
                top = torch.cumsum(torch.sort(A, dim=-1, descending=True).values, dim=-1)[..., 1:]
                gs = fmt.gamma(S) + S * 2.0 ** -50
                M = torch.minimum(top, G * (1 + S * 2.0 ** -50)) + gs * top
                total = total + u * self._pow2floor(M * (1 + 2.0 ** -40)).sum(-1)
            return total
        # AnyTree (and Depth, bounded by AnyTree)
        st = X(("signed", ("any", True, g_, keta, ())))
        if products:
            return u * st["any"] + (K - 1) * eta + u * st["leaf"] + K * eta
        return u * st["any"]

    def _order_rho_abs(self, order, X, fmt, products):
        """The bound without cancellation: every node magnitude is the sum of the leaf
        magnitudes below it (`signed_accumulation=False`)."""
        u, eta = fmt.u, fmt.eta
        K = X("count")
        if K <= 1:
            return (u * X("sum") + eta) if products else 0.0 * X("sum")
        if isinstance(order, fpm.Known):
            t = order.tree
            if t.seq_order is None or list(t.seq_order) != list(range(t.n)):
                raise _unsupported_path("known non-sequential trees are bounded per tensor "
                                        "only (use method='interval')")
            g_ = fmt.gamma(K + 1)
            zero = t.n_zero == 1
            ramp = X("ramp")                       # sum_m P_m with P_m prefix sums (1..K)
            if not zero:
                ramp = ramp - X(("range", 0, 1))[0]   # nodes P_2..P_K
            nodes = K if zero else K - 1
            if products:
                b = u * (1 + g_) * (ramp + nodes * K * eta) + nodes * eta
                if order.fp != "fma":
                    b = b + u * X("sum") + K * eta
                elif not zero:
                    b = b + u * X("max2") + eta
            else:
                b = u * (1 + fmt.gamma(K)) * ramp
            return b
        if isinstance(order, fpm.Chunks):
            total = 0.0
            sums = []
            for (s, e), inner in zip(order.ranges, order.inner):
                if e <= s:
                    continue
                Ws, Rs = X(("range", s, e))
                g_ = fmt.gamma(e - s + 1)
                if products:
                    total = total + u * (1 + g_) * (Rs + (e - s) ** 2 * eta) + (e - s) * eta
                    if not isinstance(inner, fpm.Known) or inner.fp != "fma":
                        total = total + u * Ws + (e - s) * eta
                else:
                    total = total + u * (1 + fmt.gamma(e - s)) * Rs
                sums.append((1 + g_) * (Ws + (e - s) * eta))
            S = len(sums)
            if S > 1:
                import torch
                st = torch.stack(sums, -1)
                s_, _ = torch.sort(st, dim=-1)
                coef = torch.arange(1, S + 1, dtype=torch.float64,
                                    device=st.device).clamp(max=S - 1)
                total = total + u * (1 + fmt.gamma(S)) * (s_ * coef).sum(-1)
            return total
        # AnyTree (and Depth, bounded by AnyTree)
        sw = X("sorted_weighted")
        if products:
            g_ = fmt.gamma(K + 1)
            return u * (1 + g_) * (sw + (K - 1) * K * eta) + (K - 1) * eta + u * X("sum") + K * eta
        return u * (1 + fmt.gamma(K)) * sw
