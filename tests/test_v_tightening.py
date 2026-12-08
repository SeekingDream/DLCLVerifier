"""Soundness & tightness unit tests for V-tightening optimizations:
1. Exact finite-grid conv spectral norm (`_conv_finite_spectral_norm`)
2. Centered-ReLU skip cancellation + LipSDP-Neuron (`_lipsdp_block_norm`)
3. ReLU-splitting Branch-and-Bound (beta-CROWN) (`ReLUSplitCertifier`)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dlclv.absint import OrderOracle
from dlclv.backsub import (
    _bwd_eclipse_chain_joint,
    _bwd_eclipse_relu_block,
    _conv_finite_matrix,
    _conv_finite_spectral_norm,
    _conv_fourier_chained_lipsdp,
    _conv_fourier_diag_scaled_2blk,
    _conv_fourier_lipsdp,
    _conv_spectral_norm,
    _eclipse_partition_sectors,
    _lipsdp_block_norm,
    _mat_spectral_norm,
)
from dlclv.certifier import TensorProgramCertifier
from dlclv.frontend.extract import _analyze_tvm_kernel_reduction
from tests.test_backward_diff import DeepReLUMLP, TinySkipCNN, _box_domain, _empirical_exact_diff


def test_conv_finite_spectral_norm_sound_and_tighter():
    """On compact spatial maps (e.g. 2x2 / 4x4 as in ResNet-18 layer3/4), exact finite-grid
    conv spectral norm is >= empirical max ratio AND strictly <= infinite-grid torus norm."""
    torch.manual_seed(0)
    W = torch.randn(16, 16, 3, 3, dtype=torch.float64)
    attrs = {"stride": (1, 1), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}
    in_shp = (1, 16, 2, 2)
    out_shp = (1, 16, 2, 2)

    sig_inf = _conv_spectral_norm(W, attrs)
    sig_fin = _conv_finite_spectral_norm(W, attrs, in_shp, out_shp, max_dim=512)

    # Empirical fuzzing over 500 random inputs
    xs = torch.randn(500, 16, 2, 2, dtype=torch.float64)
    ys = F.conv2d(xs, W, stride=1, padding=1)
    ratios = ys.reshape(500, -1).norm(dim=1) / xs.reshape(500, -1).norm(dim=1)
    emp_max = float(ratios.max().item())

    assert sig_fin >= emp_max, f"UNSOUND finite conv norm: {sig_fin} < {emp_max}"
    assert sig_fin < sig_inf, f"Expected finite conv norm < infinite torus norm: {sig_fin} vs {sig_inf}"


def test_lipsdp_block_norm_sound_and_beats_triangle():
    """Verify LipSDP-Neuron + Centered-ReLU skip cancellation is 100% sound over 5,000 random
    input pairs AND strictly tighter than naive triangle `1 + ||W2|| ||W1||` on negative-feedback
    residual blocks."""
    torch.manual_seed(123)
    d_in, d_mid = 16, 24
    A_s = torch.eye(d_in, dtype=torch.float64)
    A_1 = torch.randn(d_mid, d_in, dtype=torch.float64) * 0.5
    # Negative-feedback residual branch (W2 W1 approx -0.6 I, typical of trained ResBlocks)
    A_2 = -0.6 * torch.linalg.pinv(A_1) + 0.1 * torch.randn(d_in, d_mid, dtype=torch.float64)

    lip_sdp, sig2 = _lipsdp_block_norm(A_s, A_1, A_2, steps=20)
    naive = 1.0 + sig2 * _mat_spectral_norm(A_1)

    # Fuzz 5,000 random pairs (x, x')
    x1 = torch.randn(5000, d_in, dtype=torch.float64)
    x2 = torch.randn(5000, d_in, dtype=torch.float64)
    y1 = x1 @ A_s.T + torch.relu(x1 @ A_1.T) @ A_2.T
    y2 = x2 @ A_s.T + torch.relu(x2 @ A_1.T) @ A_2.T
    emp_lip = float(((y1 - y2).norm(dim=1) / (x1 - x2).norm(dim=1).clamp(min=1e-12)).max().item())

    assert lip_sdp >= emp_lip, f"UNSOUND LipSDP bound: {lip_sdp} < {emp_lip}"
    assert lip_sdp < naive * 0.85, f"Expected LipSDP << naive triangle: {lip_sdp} vs {naive}"


def test_relu_split_bab_beta_crown_sound_and_tightens():
    """Verify ReLU-splitting BaB (beta-CROWN) is sound and strictly tightens DeepReLUMLP."""
    torch.manual_seed(42)
    m = DeepReLUMLP().eval()
    dom = _box_domain(torch.zeros(10), torch.ones(10), "mlp_relu_bab")
    emp = _empirical_exact_diff(m, dom, n_samples=200)

    base_cfg = {
        "method": "backward_block",
        "reference": "exact",
        "zonotope_generators": 0,
        "backward_opt_steps": 0,
        "backward_alpha_steps": 12,
    }
    r0 = TensorProgramCertifier(m, m, dom, {**base_cfg, "relu_splits": 0}).certify()
    r_bab = TensorProgramCertifier(
        m, m, dom, {**base_cfg, "relu_splits": 8, "relu_split_heuristic": "babsr"}
    ).certify()

    assert r0.status == "bounded" and r_bab.status == "bounded"
    assert r_bab.certified_bound >= emp, f"UNSOUND ReLU BaB: {r_bab.certified_bound} < {emp}"
    assert r_bab.certified_bound <= r0.certified_bound * (1.0 + 1e-6), (
        f"Expected ReLU BaB <= root: {r_bab.certified_bound} vs {r0.certified_bound}"
    )


def test_relu_split_bab_skip_cnn_sound():
    """Verify ReLU-splitting BaB + LipSDP residual block norm on TinySkipCNN."""
    torch.manual_seed(7)
    m = TinySkipCNN().eval()
    dom = _box_domain(torch.zeros(1, 8, 8), torch.ones(1, 8, 8), "skip_cnn_bab")
    emp = _empirical_exact_diff(m, dom, n_samples=100)

    cfg = {
        "method": "backward_block",
        "reference": "exact",
        "assume_sum_of_products_conv": True,
        "zonotope_generators": 0,
        "backward_opt_steps": 0,
        "backward_alpha_steps": 8,
    }
    r0 = TensorProgramCertifier(m, m, dom, {**cfg, "relu_splits": 0}).certify()
    r_bab = TensorProgramCertifier(
        m, m, dom, {**cfg, "relu_splits": 4, "relu_split_heuristic": "early"}
    ).certify()

    assert r_bab.certified_bound >= emp, f"UNSOUND CNN ReLU BaB: {r_bab.certified_bound} < {emp}"
    assert r_bab.certified_bound <= r0.certified_bound * (1.0 + 1e-6)


def test_conv_fourier_lipsdp_stride1_and_stride2_sound():
    """Verify exact 2D Fourier LipSDP-Neuron on finite zero-padded stride-1 identity-skip
    and stride-2 projection-skip conv ResBlocks over 1,000 random image pairs each."""
    torch.manual_seed(101)
    # Case A: Stride-1 identity-skip ResBlock (6 -> 6, 8x8) with negative feedback
    W1 = torch.randn(6, 6, 3, 3, dtype=torch.float64) * 0.25
    W2 = -0.5 * W1.transpose(0, 1).flip(-2, -1) + 0.08 * torch.randn(6, 6, 3, 3, dtype=torch.float64)
    a1 = {"stride": (1, 1), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}
    a2 = {"stride": (1, 1), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}

    lip_s1, sig2_s1 = _conv_fourier_lipsdp(W1, a1, W2, a2, skip_is_id=True, M=16, steps=16)
    naive_s1 = 1.0 + _conv_spectral_norm(W2, a2) * _conv_spectral_norm(W1, a1)

    x1 = torch.randn(1000, 6, 8, 8, dtype=torch.float64)
    x2 = torch.randn(1000, 6, 8, 8, dtype=torch.float64)
    y1 = x1 + F.conv2d(F.relu(F.conv2d(x1, W1, padding=1)), W2, padding=1)
    y2 = x2 + F.conv2d(F.relu(F.conv2d(x2, W1, padding=1)), W2, padding=1)
    emp_s1 = float(((y1 - y2).reshape(1000, -1).norm(dim=1)
                    / (x1 - x2).reshape(1000, -1).norm(dim=1).clamp(min=1e-12)).max().item())

    assert lip_s1 >= emp_s1, f"UNSOUND stride-1 Fourier LipSDP: {lip_s1} < {emp_s1}"
    assert lip_s1 < naive_s1 * 0.90, f"Expected stride-1 Fourier LipSDP < naive: {lip_s1} vs {naive_s1}"

    # Case B: Stride-2 projection-skip ResBlock (4 -> 8, 10x10 -> 5x5)
    W1d = torch.randn(8, 4, 3, 3, dtype=torch.float64) * 0.3
    W2d = torch.randn(8, 8, 3, 3, dtype=torch.float64) * 0.25
    Wsd = torch.randn(8, 4, 1, 1, dtype=torch.float64) * 0.5
    # Align center of W2d @ W1d partially against Wsd so skip cancellation is strong
    W2d[:, :, 1, 1] -= 0.4 * (Wsd[:, :, 0, 0] @ torch.linalg.pinv(W1d[:, :, 1, 1]))
    a1d = {"stride": (2, 2), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}
    a2d = {"stride": (1, 1), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}
    asd = {"stride": (2, 2), "pads": (0, 0, 0, 0), "dilation": (1, 1), "groups": 1}

    lip_s2, _ = _conv_fourier_lipsdp(W1d, a1d, W2d, a2d, Ws=Wsd, a_s=asd, skip_is_id=False, M=16, steps=16)
    naive_s2 = _conv_spectral_norm(Wsd, asd) + _conv_spectral_norm(W2d, a2d) * _conv_spectral_norm(W1d, a1d)

    u1 = torch.randn(1000, 4, 10, 10, dtype=torch.float64)
    u2 = torch.randn(1000, 4, 10, 10, dtype=torch.float64)
    v1 = F.conv2d(u1, Wsd, stride=2) + F.conv2d(F.relu(F.conv2d(u1, W1d, stride=2, padding=1)), W2d, padding=1)
    v2 = F.conv2d(u2, Wsd, stride=2) + F.conv2d(F.relu(F.conv2d(u2, W1d, stride=2, padding=1)), W2d, padding=1)
    emp_s2 = float(((v1 - v2).reshape(1000, -1).norm(dim=1)
                    / (u1 - u2).reshape(1000, -1).norm(dim=1).clamp(min=1e-12)).max().item())

    assert lip_s2 >= emp_s2, f"UNSOUND stride-2 Fourier LipSDP: {lip_s2} < {emp_s2}"
    assert lip_s2 < naive_s2, f"Expected stride-2 Fourier LipSDP < naive: {lip_s2} vs {naive_s2}"


def test_conv_fourier_chained_lipsdp_sound():
    """Verify 2-block (3-ReLU) chained 2D Fourier LipSDP across a full ResNet stage
    B_2(ReLU(B_1(x))) over 1,000 random image pairs."""
    torch.manual_seed(202)
    # Stage with stride-2 Block 1 (4 -> 6) followed by stride-1 Block 2 (6 -> 6)
    W1 = torch.randn(6, 4, 3, 3, dtype=torch.float64) * 0.25
    W2 = torch.randn(6, 6, 3, 3, dtype=torch.float64) * 0.2
    Ws1 = torch.randn(6, 4, 1, 1, dtype=torch.float64) * 0.4
    W3 = torch.randn(6, 6, 3, 3, dtype=torch.float64) * 0.25
    W4 = -0.4 * W3.transpose(0, 1).flip(-2, -1) + 0.08 * torch.randn(6, 6, 3, 3, dtype=torch.float64)
    a1 = {"stride": (2, 2), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}
    a2 = {"stride": (1, 1), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}
    as1 = {"stride": (2, 2), "pads": (0, 0, 0, 0), "dilation": (1, 1), "groups": 1}
    a3 = {"stride": (1, 1), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}
    a4 = {"stride": (1, 1), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}

    lip_chain = _conv_fourier_chained_lipsdp(
        W1, a1, W2, a2, Ws1, as1, False, W3, a3, W4, a4, M=12, steps=8
    )

    x1 = torch.randn(1000, 4, 10, 10, dtype=torch.float64)
    x2 = torch.randn(1000, 4, 10, 10, dtype=torch.float64)

    def _stage(x):
        y1 = F.conv2d(x, Ws1, stride=2) + F.conv2d(F.relu(F.conv2d(x, W1, stride=2, padding=1)), W2, padding=1)
        z2 = F.relu(y1)
        return z2 + F.conv2d(F.relu(F.conv2d(z2, W3, padding=1)), W4, padding=1)

    y1, y2 = _stage(x1), _stage(x2)
    emp_chain = float(((y1 - y2).reshape(1000, -1).norm(dim=1)
                       / (x1 - x2).reshape(1000, -1).norm(dim=1).clamp(min=1e-12)).max().item())

    assert lip_chain >= emp_chain, f"UNSOUND chained Fourier LipSDP: {lip_chain} < {emp_chain}"


def test_local_sector_lipsdp_dead_active_and_centered_sound():
    """Verify local sector-bounded LipSDP (dead/active pruning AND centered-point sector
    [alpha_j, beta_j] for KV) is 100% sound over 5,000 samples and strictly tighter than [0, 1]."""
    torch.manual_seed(303)
    d_in, d_mid = 12, 24
    A_s = torch.eye(d_in, dtype=torch.float64)
    A_1 = torch.randn(d_mid, d_in, dtype=torch.float64) * 0.4
    b_1 = torch.randn(d_mid, dtype=torch.float64) * 1.2
    A_2 = torch.randn(d_in, d_mid, dtype=torch.float64) * 0.4

    x0 = torch.zeros(d_in, dtype=torch.float64)
    rad = 0.5
    # Exact pre-ReLU interval for x in [-rad, rad]^d_in
    z0 = A_1 @ x0 + b_1
    r_z = A_1.abs().sum(dim=1) * rad
    lo_z, hi_z = z0 - r_z, z0 + r_z

    # Arbitrary-pair sector (only dead/active pruned)
    bet_arb = (hi_z > 0).double()
    alp_arb = ((lo_z >= 0) & (hi_z > 0)).double()

    # Centered-point sector for F(x) - F(x0)
    dead = hi_z <= 0
    active = (lo_z >= 0) & (~dead)
    neg_c = (~dead) & (~active) & (z0 < 0)
    pos_c = (~dead) & (~active) & (z0 > 0)
    alp_kv = torch.zeros_like(lo_z)
    bet_kv = torch.ones_like(lo_z)
    bet_kv = torch.where(dead, torch.zeros_like(bet_kv), bet_kv)
    alp_kv = torch.where(active, torch.ones_like(alp_kv), alp_kv)
    bet_kv = torch.where(neg_c, (hi_z / (hi_z - z0).clamp(min=1e-30)).clamp(0, 1), bet_kv)
    alp_kv = torch.where(pos_c, (z0 / (z0 - lo_z).clamp(min=1e-30)).clamp(0, 1), alp_kv)

    lip_global, _ = _lipsdp_block_norm(A_s, A_1, A_2, steps=16)
    lip_arb, _ = _lipsdp_block_norm(A_s, A_1, A_2, steps=16, alpha_vec=alp_arb, beta_vec=bet_arb)
    lip_kv, _ = _lipsdp_block_norm(A_s, A_1, A_2, steps=16, alpha_vec=alp_kv, beta_vec=bet_kv)

    # Fuzz 5,000 random samples in [-rad, rad]^d_in
    xs = (torch.rand(5000, d_in, dtype=torch.float64) * 2.0 - 1.0) * rad
    xs2 = (torch.rand(5000, d_in, dtype=torch.float64) * 2.0 - 1.0) * rad
    y0 = x0 @ A_s.T + torch.relu(x0 @ A_1.T + b_1) @ A_2.T
    ys = xs @ A_s.T + torch.relu(xs @ A_1.T + b_1) @ A_2.T
    ys2 = xs2 @ A_s.T + torch.relu(xs2 @ A_1.T + b_1) @ A_2.T

    emp_kv = float(((ys - y0).norm(dim=1) / (xs - x0).norm(dim=1).clamp(min=1e-12)).max().item())
    emp_arb = float(((ys - ys2).norm(dim=1) / (xs - xs2).norm(dim=1).clamp(min=1e-12)).max().item())

    assert lip_arb >= emp_arb, f"UNSOUND dead/active LipSDP: {lip_arb} < {emp_arb}"
    assert lip_kv >= emp_kv, f"UNSOUND centered-sector LipSDP: {lip_kv} < {emp_kv}"
    assert lip_kv < lip_global * 0.95, f"Expected local sector LipSDP < global: {lip_kv} vs {lip_global}"


def test_bwd_eclipse_multi_block_and_pool_sound():
    """Verify Joint Backward ECLIPSE (`_bwd_eclipse_relu_block`) across a 2-block residual
    chain + average pooling is 100% sound over 2,000 random pairs (including intermediate
    perturbation bounds L_mid and L_out) AND strictly tighter than the decoupled product."""
    torch.manual_seed(404)
    d0, d1, d2, d_out = 16, 16, 16, 4
    A_s1 = torch.eye(d1, dtype=torch.float64)
    A_11 = torch.randn(d1, d0, dtype=torch.float64) * 0.45
    A_21 = torch.randn(d1, d1, dtype=torch.float64) * 0.45

    A_s2 = torch.eye(d2, dtype=torch.float64)
    A_12 = torch.randn(d2, d1, dtype=torch.float64) * 0.45
    A_22 = torch.randn(d2, d2, dtype=torch.float64) * 0.45

    # Pool 4 groups of 4 into 4 outputs (exact 2x2 avg_pool structure)
    A_pool = torch.zeros((d_out, d2), dtype=torch.float64)
    for c in range(d_out):
        A_pool[c, 4 * c:4 * c + 4] = 0.25

    M = A_pool.T @ A_pool
    M, L2, L2_mid, L2_out = _bwd_eclipse_relu_block(M, A_s2, A_12, A_22, has_post_relu=True, steps=40)
    M, L1, L1_mid, L1_out = _bwd_eclipse_relu_block(M, A_s1, A_11, A_21, has_post_relu=True, steps=40)

    lip_b1, _ = _lipsdp_block_norm(A_s1, A_11, A_21, steps=20)
    lip_b2, _ = _lipsdp_block_norm(A_s2, A_12, A_22, steps=20)
    decoupled = lip_b1 * lip_b2 * 0.5

    def _run_chain(x, e1_mid=0.0, e1_out=0.0, e2_mid=0.0, e2_out=0.0):
        y1 = x @ A_s1.T + torch.relu(x @ A_11.T + e1_mid) @ A_21.T + e1_out
        z1 = torch.relu(y1)
        y2 = z1 @ A_s2.T + torch.relu(z1 @ A_12.T + e2_mid) @ A_22.T + e2_out
        return torch.relu(y2) @ A_pool.T

    x1 = torch.randn(2000, d0, dtype=torch.float64)
    x2 = torch.randn(2000, d0, dtype=torch.float64)
    o1, o2 = _run_chain(x1), _run_chain(x2)
    emp = float(((o1 - o2).norm(dim=1) / (x1 - x2).norm(dim=1).clamp(min=1e-12)).max().item())

    assert L1 >= emp, f"UNSOUND Backward ECLIPSE L1: {L1} < {emp}"
    assert L1 < decoupled, f"Expected Backward ECLIPSE < decoupled product: {L1} vs {decoupled}"

    # Verify intermediate perturbation soundness (L1_mid, L1_out, L2_mid, L2_out)
    e1m = torch.randn(500, d1, dtype=torch.float64) * 0.05
    e1o = torch.randn(500, d1, dtype=torch.float64) * 0.05
    e2m = torch.randn(500, d2, dtype=torch.float64) * 0.05
    e2o = torch.randn(500, d2, dtype=torch.float64) * 0.05
    base_o = _run_chain(x1[:500])
    pert_o = _run_chain(x2[:500], e1m, e1o, e2m, e2o)
    lhs = (pert_o - base_o).norm(dim=1)
    rhs = (
        L1 * (x2[:500] - x1[:500]).norm(dim=1)
        + L1_mid * e1m.norm(dim=1)
        + L1_out * e1o.norm(dim=1)
        + L2_mid * e2m.norm(dim=1)
        + L2_out * e2o.norm(dim=1)
    )
    assert bool((lhs <= rhs * (1.0 + 1e-9)).all()), (
        f"UNSOUND Backward ECLIPSE error propagation: max ratio {(lhs / rhs.clamp(min=1e-12)).max().item()}"
    )


def test_conv_fourier_diag_scaled_2blk_sound():
    """Verify cross-block diagonal channel scaling `_conv_fourier_diag_scaled_2blk` is 100% sound."""
    torch.manual_seed(505)
    W1 = torch.randn(6, 4, 3, 3, dtype=torch.float64) * 0.25
    W2 = torch.randn(6, 6, 3, 3, dtype=torch.float64) * 0.2
    Ws1 = torch.randn(6, 4, 1, 1, dtype=torch.float64) * 0.4
    # Strongly imbalanced channel scales between Block 1 and Block 2
    imb = torch.tensor([4.0, 0.25, 3.0, 0.3, 2.0, 0.5], dtype=torch.float64)
    W2 = W2 * imb.reshape(6, 1, 1, 1)
    Ws1 = Ws1 * imb.reshape(6, 1, 1, 1)
    W3 = torch.randn(6, 6, 3, 3, dtype=torch.float64) * 0.25 / imb.reshape(1, 6, 1, 1)
    W4 = torch.randn(6, 6, 3, 3, dtype=torch.float64) * 0.25
    a1 = {"stride": (2, 2), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}
    a2 = {"stride": (1, 1), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}
    as1 = {"stride": (2, 2), "pads": (0, 0, 0, 0), "dilation": (1, 1), "groups": 1}

    lip_sc, _ = _conv_fourier_diag_scaled_2blk(W1, a1, W2, a2, Ws1, as1, False, W3, a2, W4, a2, steps=20)
    x1 = torch.randn(1000, 4, 10, 10, dtype=torch.float64)
    x2 = torch.randn(1000, 4, 10, 10, dtype=torch.float64)

    def _stage(x):
        y1 = F.conv2d(x, Ws1, stride=2) + F.conv2d(F.relu(F.conv2d(x, W1, stride=2, padding=1)), W2, padding=1)
        z2 = F.relu(y1)
        return z2 + F.conv2d(F.relu(F.conv2d(z2, W3, padding=1)), W4, padding=1)

    y1, y2 = _stage(x1), _stage(x2)
    emp = float(((y1 - y2).reshape(1000, -1).norm(dim=1)
                 / (x1 - x2).reshape(1000, -1).norm(dim=1).clamp(min=1e-12)).max().item())
    assert lip_sc >= emp, f"UNSOUND cross-block diag-scaled Fourier LipSDP: {lip_sc} < {emp}"


def test_bwd_eclipse_local_sectors_and_joint_chain_sound():
    """Verify local-sector Backward ECLIPSE (dead/active + centered-point sectors),
    matrix-free terminal block, and end-to-end `_bwd_eclipse_chain_joint` are 100% sound
    over 5,000 samples and strictly tighter than global [0, 1] ECLIPSE."""
    torch.manual_seed(606)
    d0, d1, d2, d_out = 14, 12, 12, 4
    A_s1 = torch.randn(d1, d0, dtype=torch.float64) * 0.35
    A_11 = torch.randn(d1, d0, dtype=torch.float64) * 0.4
    b_11 = torch.randn(d1, dtype=torch.float64) * 0.9
    A_21 = torch.randn(d1, d1, dtype=torch.float64) * 0.4
    b_r1 = torch.randn(d1, dtype=torch.float64) * 0.8

    A_s2 = torch.eye(d2, dtype=torch.float64)
    A_12 = torch.randn(d2, d1, dtype=torch.float64) * 0.4
    b_12 = torch.randn(d2, dtype=torch.float64) * 0.9
    A_22 = torch.randn(d2, d2, dtype=torch.float64) * 0.4
    b_r2 = torch.randn(d2, dtype=torch.float64) * 0.8

    A_pool = torch.zeros((d_out, d2), dtype=torch.float64)
    for c in range(d_out):
        A_pool[c, 3 * c:3 * c + 3] = 1.0 / 3.0
    M0 = A_pool.T @ A_pool

    x0 = torch.zeros(d0, dtype=torch.float64)
    rad = 0.4

    def _ibp_box(lo_x, hi_x, W, b):
        mid = 0.5 * (lo_x + hi_x)
        r = 0.5 * (hi_x - lo_x)
        c = W @ mid + b
        dr = W.abs() @ r
        return c - dr, c + dr

    def _centered_sector(lo, hi, c0):
        dead = hi <= 0.0
        act = (lo >= 0.0) & (~dead)
        neg = (~dead) & (~act) & (c0 < 0.0)
        pos = (~dead) & (~act) & (c0 > 0.0)
        alp = torch.zeros_like(lo)
        bet = torch.ones_like(lo)
        bet = torch.where(dead, torch.zeros_like(bet), bet)
        alp = torch.where(act, torch.ones_like(alp), alp)
        bet = torch.where(neg, (hi / (hi - c0).clamp(min=1e-30)).clamp(0.0, 1.0), bet)
        alp = torch.where(pos, (c0 / (c0 - lo).clamp(min=1e-30)).clamp(0.0, 1.0), alp)
        return alp, bet

    lo0, hi0 = x0 - rad, x0 + rad
    # Block 1 forward IBP & centers
    c_m1 = A_11 @ x0 + b_11
    lo_m1, hi_m1 = _ibp_box(lo0, hi0, A_11, b_11)
    ab1, bb1 = _centered_sector(lo_m1, hi_m1, c_m1)
    lo_y1_s, hi_y1_s = _ibp_box(lo0, hi0, A_s1, torch.zeros(d1, dtype=torch.float64))
    lo_y1_r, hi_y1_r = _ibp_box(torch.relu(lo_m1), torch.relu(hi_m1), A_21, b_r1)
    lo_y1, hi_y1 = lo_y1_s + lo_y1_r, hi_y1_s + hi_y1_r
    c_y1 = A_s1 @ x0 + A_21 @ torch.relu(c_m1) + b_r1
    ar1, br1 = _centered_sector(lo_y1, hi_y1, c_y1)
    lo_z1, hi_z1 = torch.relu(lo_y1), torch.relu(hi_y1)
    c_z1 = torch.relu(c_y1)

    # Block 2 forward IBP & centers
    c_m2 = A_12 @ c_z1 + b_12
    lo_m2, hi_m2 = _ibp_box(lo_z1, hi_z1, A_12, b_12)
    ab2, bb2 = _centered_sector(lo_m2, hi_m2, c_m2)
    lo_y2_r, hi_y2_r = _ibp_box(torch.relu(lo_m2), torch.relu(hi_m2), A_22, b_r2)
    lo_y2, hi_y2 = lo_z1 + lo_y2_r, hi_z1 + hi_y2_r
    c_y2 = c_z1 + A_22 @ torch.relu(c_m2) + b_r2
    ar2, br2 = _centered_sector(lo_y2, hi_y2, c_y2)

    # Global [0, 1] ECLIPSE baseline
    Mg, _, _, _ = _bwd_eclipse_relu_block(M0, A_s2, A_12, A_22, has_post_relu=True, steps=20)
    _, L_global, _, _ = _bwd_eclipse_relu_block(Mg, A_s1, A_11, A_21, has_post_relu=True, steps=20)

    # Local centered-sector ECLIPSE + matrix_free_in on Block 1 + joint multi-block refinement
    M2, L2_loc, _, _, tr2, tb2 = _bwd_eclipse_relu_block(
        M0, A_s2, A_12, A_22, has_post_relu=True, steps=24,
        alpha_r=ar2, beta_r=br2, alpha_b=ab2, beta_b=bb2, return_params=True,
    )
    M1_mf, L1_loc, _, _, tr1, tb1 = _bwd_eclipse_relu_block(
        M2, A_s1, A_11, A_21, has_post_relu=True, steps=24,
        alpha_r=ar1, beta_r=br1, alpha_b=ab1, beta_b=bb1,
        return_params=True, matrix_free_in=True,
    )
    assert M1_mf is None

    specs = [
        {
            "A_s": A_s2, "A_1": A_12, "A_2": A_22, "has_post_relu": True,
            "r_part": _eclipse_partition_sectors(d2, ar2, br2, M0.device),
            "b_part": _eclipse_partition_sectors(d2, ab2, bb2, M0.device),
            "tr_init": tr2, "tb_init": tb2, "matrix_free_in": False,
        },
        {
            "A_s": A_s1, "A_1": A_11, "A_2": A_21, "has_post_relu": True,
            "r_part": _eclipse_partition_sectors(d1, ar1, br1, M0.device),
            "b_part": _eclipse_partition_sectors(d1, ab1, bb1, M0.device),
            "tr_init": tr1, "tb_init": tb1, "matrix_free_in": True,
        },
    ]
    joint = _bwd_eclipse_chain_joint(M0, specs, steps=16)
    assert joint is not None
    L1_joint = joint[-1][0]

    def _fwd(x):
        y1 = x @ A_s1.T + torch.relu(x @ A_11.T + b_11) @ A_21.T + b_r1
        z1 = torch.relu(y1)
        y2 = z1 @ A_s2.T + torch.relu(z1 @ A_12.T + b_12) @ A_22.T + b_r2
        return torch.relu(y2) @ A_pool.T

    xs = (torch.rand(5000, d0, dtype=torch.float64) * 2.0 - 1.0) * rad
    o0 = _fwd(x0.unsqueeze(0))
    os = _fwd(xs)
    emp = float(((os - o0).norm(dim=1) / (xs - x0).norm(dim=1).clamp(min=1e-12)).max().item())

    assert L1_loc >= emp, f"UNSOUND local-sector ECLIPSE: {L1_loc} < {emp}"
    assert L1_joint >= emp, f"UNSOUND joint multi-block ECLIPSE: {L1_joint} < {emp}"
    assert min(L1_loc, L1_joint) < L_global * 0.90, (
        f"Expected local-sector/joint ECLIPSE << global: {min(L1_loc, L1_joint)} vs {L_global}"
    )


def test_tvm_reduction_tree_parser_and_disjoint_level_cs_sound():
    """Verify static TVM TIR+CUDA reduction-tree extraction (`16x32 strided` matmul and
    `4x1` warp-shuffle mean) and disjoint-level Cauchy-Schwarz soundness on real fp32 sums."""
    class _DummyFn:
        body = None

    fn_script_fc = (
        'for ax1_fused_1 in T.thread_binding(T.int64(16), thread="threadIdx.y"):\n'
        '    pass\n'
    )
    cuda_fc = '''
extern "C" __global__ void __launch_bounds__(160) fused_matmul_add4_kernel(float* T_add, float* lv92, float* lv93, float* param_0) {
  float matmul_rf_local[1];
  __shared__ float red_buf0[160];
  matmul_rf_local[0] = 0x0p+0f;
  for (int ax1_fused_0 = 0; ax1_fused_0 < 32; ++ax1_fused_0) {
    matmul_rf_local[0] = (matmul_rf_local[0] + (lv92[((ax1_fused_0 * 16) + ((int)threadIdx.y))] * lv93[0]));
  }
  if (((int)threadIdx.y) < 8) { red_buf0[0] = (red_buf0[0] + red_buf0[0 + 8]); }
  if (((int)threadIdx.y) < 4) { red_buf0[0] = (red_buf0[0] + red_buf0[0 + 4]); }
  if (((int)threadIdx.y) < 2) { red_buf0[0] = (red_buf0[0] + red_buf0[0 + 2]); }
  if (((int)threadIdx.y) < 1) { red_buf0[0] = (red_buf0[0] + red_buf0[0 + 1]); }
}
'''
    is_ser, rt_fc = _analyze_tvm_kernel_reduction(_DummyFn(), fn_script_fc, [cuda_fc])
    assert not is_ser and rt_fc == {"T": 16, "L": 32, "stride_mode": "strided"}

    fn_script_mean = 'for ax in T.thread_binding(T.int64(4), thread="threadIdx.x"):\n pass\n'
    cuda_mean = '''
extern "C" __global__ void mean_kernel(float* out, float* x) {
  float lv90_red_rf_local[1];
  lv90_red_rf_local[0] = 0x0p+0f;
  t0[0] = __shfl_down_sync(mask[0], red_buf0[0], 2, 32);
  t0[0] = __shfl_down_sync(mask[0], red_buf0[0], 1, 32);
}
'''
    is_ser_m, rt_m = _analyze_tvm_kernel_reduction(_DummyFn(), fn_script_mean, [cuda_mean])
    assert not is_ser_m and rt_m == {"T": 4, "L": 1, "stride_mode": "contiguous"}

    # Fail-closed check: atomic kernel must return (False, None)
    _, rt_bad = _analyze_tvm_kernel_reduction(_DummyFn(), fn_script_fc, [cuda_fc + " atomicAdd(a, b);"])
    assert rt_bad is None

    # Build SumTree via OrderOracle and verify disjoint-level CS bound vs real fp32 execution
    from dlclv import fpmodel as fpm
    from dlclv.backsub import BacksubAnalyzer

    oracle = OrderOracle(object(), set())
    impl = {"backend": "tvm", "tir_no_extern_libs": True, "tir_reduction_tree": rt_fc}
    order = oracle.order(impl, "aten.linear.default", "matmul", 512)
    assert isinstance(order, fpm.Known) and order.tree.n == 512 and len(order.tree.levels()) == 36

    # Directly test _signed_core tree mode with disjoint-level CS on K=512, N=16
    torch.manual_seed(707)
    K, N = 512, 16
    W = torch.randn(K, N, dtype=torch.float64)
    R = 10.0
    # Loose box [0, R] per element, but certified L2 norm ||x||_2 <= R
    lo = torch.zeros(1, K, N, dtype=torch.float64)
    hi = torch.zeros(1, K, N, dtype=torch.float64)
    Wp = W.clamp(min=0.0)
    Wn = (-W).clamp(min=0.0)
    lo[0] = -Wn * R
    hi[0] = Wp * R

    fmt = fpm.FORMATS["float32"]
    g_ = fmt.gamma(K + 1) + (K + 2) * 2.0 ** -50
    keta = K * fmt.eta

    # Use a minimal BacksubAnalyzer shell to call _signed_core
    shell = object.__new__(BacksubAnalyzer)
    shell.prob = False
    cs_cap = (W.norm(dim=0, keepdim=True) * R)
    g_cap = (torch.maximum(Wp.norm(dim=0, keepdim=True), Wn.norm(dim=0, keepdim=True)) * R)
    st_tree = shell._signed_core(
        lo, hi, (("tree", order.tree), True, g_, keta, ()),
        cs_cap=cs_cap, g_cap=g_cap, tree_w_info=(W, R, True),
    )
    st_any = shell._signed_core(
        lo, hi, ("any", True, g_, keta, ()),
        cs_cap=cs_cap, g_cap=g_cap,
    )
    rho_tree = fmt.u * st_tree["tree"] + len(order.tree.children) * fmt.eta + fmt.u * st_tree["leaf"] + K * fmt.eta
    rho_any = fmt.u * st_any["any"] + (K - 1) * fmt.eta + fmt.u * st_any["leaf"] + K * fmt.eta

    # Exact fp32 simulation of the 16x32 strided + halving binary tree kernel over 500 random x >= 0, ||x||_2 <= R
    W32 = W.float()
    max_emp = torch.zeros(N, dtype=torch.float64)
    for _ in range(500):
        x = torch.rand(K, dtype=torch.float64)
        x = x * (R / x.norm())
        exact = x @ W
        x32 = x.float()
        # 16 threads strided by 16, each accumulating 32 elements from 0.0f
        rf = torch.zeros(16, N, dtype=torch.float32)
        for i in range(32):
            idx = i * 16 + torch.arange(16)
            rf = rf + x32[idx].unsqueeze(1) * W32[idx]
        for off in (8, 4, 2, 1):
            rf = rf[:off] + rf[off:2 * off]
        err = (rf[0].double() - exact).abs()
        max_emp = torch.maximum(max_emp, err)

    assert bool((rho_tree[0] >= max_emp).all()), (
        f"UNSOUND disjoint-level tree CS: min ratio {(rho_tree[0] / max_emp.clamp(min=1e-30)).min().item()}"
    )
    assert float(rho_tree.max().item()) < float(rho_any.max().item()) * 0.15, (
        f"Expected disjoint-level tree CS << AnyTree: {rho_tree.max().item():.4e} vs {rho_any.max().item():.4e}"
    )


def test_conv_fourier_chained_eclipse_warmstart_stride1_sound():
    """Verify 2D Fourier Backward ECLIPSE warm-start + continuous-torus certification on
    stride-1 -> stride-1 ResBlocks (L1.0 -> L1.1 pattern) over 1,000 random image pairs."""
    torch.manual_seed(808)
    C = 6
    a = {"stride": (1, 1), "pads": (1, 1, 1, 1), "dilation": (1, 1), "groups": 1}
    W1 = torch.randn(C, C, 3, 3, dtype=torch.float64) * 0.22
    W2 = -0.45 * W1.transpose(0, 1).flip(-2, -1) + 0.08 * torch.randn(C, C, 3, 3, dtype=torch.float64)
    W3 = torch.randn(C, C, 3, 3, dtype=torch.float64) * 0.22
    W4 = -0.45 * W3.transpose(0, 1).flip(-2, -1) + 0.08 * torch.randn(C, C, 3, 3, dtype=torch.float64)

    lip_2blk = _conv_fourier_chained_lipsdp(
        W1, a, W2, a, None, None, True, W3, a, W4, a, M=12, steps=12
    )
    lip_1, _ = _conv_fourier_lipsdp(W1, a, W2, a, skip_is_id=True, M=12, steps=12)
    lip_2, _ = _conv_fourier_lipsdp(W3, a, W4, a, skip_is_id=True, M=12, steps=12)

    x1 = torch.randn(1000, C, 8, 8, dtype=torch.float64)
    x2 = torch.randn(1000, C, 8, 8, dtype=torch.float64)

    def _stage(x):
        y1 = x + F.conv2d(F.relu(F.conv2d(x, W1, padding=1)), W2, padding=1)
        z2 = F.relu(y1)
        return z2 + F.conv2d(F.relu(F.conv2d(z2, W3, padding=1)), W4, padding=1)

    o1, o2 = _stage(x1), _stage(x2)
    emp = float(((o1 - o2).reshape(1000, -1).norm(dim=1)
                 / (x1 - x2).reshape(1000, -1).norm(dim=1).clamp(min=1e-12)).max().item())
    assert lip_2blk >= emp, f"UNSOUND stride-1 Fourier ECLIPSE chain: {lip_2blk} < {emp}"
    assert lip_2blk < lip_1 * lip_2 * 1.05, f"Expected chained <= product: {lip_2blk} vs {lip_1 * lip_2}"


class _TinyResNetMaxPoolFC(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(2, 4, 3, padding=1)
        self.mp = nn.MaxPool2d(3, stride=2, padding=1)
        self.c1 = nn.Conv2d(4, 4, 3, padding=1)
        self.c2 = nn.Conv2d(4, 4, 3, padding=1)
        self.c3 = nn.Conv2d(4, 4, 3, padding=1)
        self.c4 = nn.Conv2d(4, 4, 3, padding=1)
        self.fc = nn.Linear(4, 3)
        # Imbalanced FC channel norms so anisotropic W_fc-weighted ECLIPSE triggers
        with torch.no_grad():
            self.fc.weight[:, 0] *= 4.0
            self.fc.weight[:, 3] *= 0.25

    def forward(self, x):
        h = self.mp(F.relu(self.stem(x)))
        h = F.relu(h + self.c2(F.relu(self.c1(h))))
        h = F.relu(h + self.c4(F.relu(self.c3(h))))
        h = h.mean(dim=(2, 3))
        return self.fc(h)


def test_max_pool_local_l2_and_anisotropic_fc_eclipse_sound():
    """End-to-end soundness test exercising local-stability max_pool L2, local-sector +
    joint multi-block ECLIPSE, and anisotropic W_fc-weighted ECLIPSE on a mini-ResNet."""
    torch.manual_seed(909)
    m = _TinyResNetMaxPoolFC().eval()
    c0 = torch.rand(2, 8, 8)
    rad = 0.05
    dom = _box_domain(c0 - rad, c0 + rad, "mini_resnet_mp_fc")
    emp = _empirical_exact_diff(m, dom, n_samples=200)
    cfg = {
        "method": "backward_block",
        "reference": "exact",
        "assume_sum_of_products_conv": True,
        "zonotope_generators": 0,
        "backward_opt_steps": 0,
        "backward_alpha_steps": 8,
    }
    res = TensorProgramCertifier(m, m, dom, cfg).certify()
    assert res.status == "bounded"
    assert res.certified_bound >= emp, f"UNSOUND mini-ResNet cert: {res.certified_bound} < {emp}"
