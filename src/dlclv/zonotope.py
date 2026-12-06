"""Order-reduced GPU symbolic Zonotope abstract domain for neural network verification.

A `Zonotope` represents a tensor of shape ``S`` as an affine form over shared noise symbols
``eps_m in [-1, 1]`` plus an independent per-element box remainder ``eta_i in [-1, 1]``:

    x_i = c_i + sum_{m=1}^{M} G[m, i] * eps_{sym_ids[m]} + r_i * eta_i,   r_i >= 0.

Tracking explicit integer `sym_ids` for every generator row allows exact symbol alignment
across DAG branches (such as ResNet skip connections ``x + F(x)`` and bilinear products),
preserving cross-layer cancellation of input perturbations, ReLU relaxation errors, and
local floating-point rounding injections.

Soundness invariants
--------------------
* Every independent source of uncertainty (each input coordinate, each promoted ReLU
  relaxation error, each promoted rounding injection) receives a strictly unique symbol ID
  from `SymAllocator`. Independent quantities never share a symbol.
* Girard order reduction (`reduce(max_gens)`) keeps the `max_gens` generators of largest
  Euclidean norm and soundly folds every dropped generator into `r` via ``r += |G_drop|.sum(0)``.
* Every linear transfer adds a tiny relative float64 accumulation safety margin (`SAFETY_EPS`)
  to `r` so floating-point rounding in the analyzer itself cannot break soundness.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


SAFETY_EPS = 1e-12


def _torch():
    import torch
    return torch


class SymAllocator:
    """Monotonic global allocator of unique noise-symbol IDs for one analysis run."""

    def __init__(self):
        self._next = 0

    def alloc(self, count: int) -> Tuple[int, ...]:
        start = self._next
        self._next += count
        return tuple(range(start, start + count))


@dataclass
class Zonotope:
    """Affine zonotope enclosing a float64 tensor of shape `c.shape`.

    Attributes
    ----------
    c : torch.Tensor
        Center tensor of shape ``S``, dtype ``float64``.
    G : Optional[torch.Tensor]
        Shared generator tensor of shape ``(M, *S)``, dtype ``float64``, or ``None`` when ``M == 0``.
    sym_ids : Tuple[int, ...]
        Length-``M`` tuple of strictly increasing unique integer symbol IDs corresponding to
        the rows of ``G``.
    r : torch.Tensor
        Non-negative independent per-element radius tensor of shape ``S``, dtype ``float64``.
    """

    c: object
    G: Optional[object]
    sym_ids: Tuple[int, ...]
    r: object

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self.c.shape)

    @property
    def device(self):
        return self.c.device

    @property
    def n_gens(self) -> int:
        return len(self.sym_ids)

    # ---- constructors ----

    @classmethod
    def constant(cls, c) -> "Zonotope":
        torch = _torch()
        c64 = c.double()
        return cls(c64, None, (), torch.zeros_like(c64))

    @classmethod
    def from_interval(cls, lo, hi) -> "Zonotope":
        """Pure independent box zonotope (no shared generators)."""
        lo64, hi64 = lo.double(), hi.double()
        c = 0.5 * (lo64 + hi64)
        r = (0.5 * (hi64 - lo64)).clamp(min=0.0)
        return cls(c, None, (), r)

    @classmethod
    def from_box_seeded(
        cls,
        lo,
        hi,
        alloc: SymAllocator,
        max_gens: int,
    ) -> "Zonotope":
        """Create a zonotope from an independent box ``[lo, hi]``, assigning fresh shared
        symbols to up to `max_gens` largest-radius elements and folding the rest into `r`."""
        torch = _torch()
        lo64, hi64 = lo.double(), hi.double()
        c = 0.5 * (lo64 + hi64)
        rad = (0.5 * (hi64 - lo64)).clamp(min=0.0)
        return cls._promote_radius(c, rad, alloc, max_gens)

    @classmethod
    def _promote_radius(cls, c, rad, alloc: SymAllocator, max_promote: int) -> "Zonotope":
        torch = _torch()
        flat_r = rad.reshape(-1)
        nz = (flat_r > 0).nonzero().reshape(-1)
        if nz.numel() == 0 or max_promote <= 0:
            return cls(c, None, (), rad.clone())
        if nz.numel() <= max_promote:
            pick = nz
            rem = torch.zeros_like(flat_r)
        else:
            vals = flat_r[nz]
            _, top_i = torch.topk(vals, max_promote, largest=True, sorted=False)
            pick = nz[top_i].sort().values
            rem = flat_r.clone()
            rem[pick] = 0.0
        m = int(pick.numel())
        G = torch.zeros((m, flat_r.numel()), dtype=torch.float64, device=c.device)
        G[torch.arange(m, device=c.device), pick] = flat_r[pick]
        G = G.reshape((m,) + tuple(c.shape))
        syms = alloc.alloc(m)
        return cls(c, G, syms, rem.reshape(c.shape))

    # ---- concretization & order reduction ----

    def radius(self):
        """Total elementwise radius ``sum_m |G[m]| + r``."""
        if self.G is None or self.n_gens == 0:
            return self.r
        return self.G.abs().sum(dim=0) + self.r

    def bounds(self):
        """Sound elementwise interval ``(lo, hi)`` enclosed by this zonotope."""
        rad = self.radius()
        return self.c - rad, self.c + rad

    def max_abs(self):
        """Sound elementwise upper bound on ``|x|``."""
        lo, hi = self.bounds()
        return lo.abs().maximum(hi.abs())

    def reduce(self, max_gens: int) -> "Zonotope":
        """Girard order reduction: keep top-`max_gens` generators by L2 norm; fold dropped
        generators soundly into the independent remainder ``r``."""
        torch = _torch()
        if self.G is None or self.n_gens <= max_gens:
            return self
        if max_gens <= 0:
            return Zonotope(self.c, None, (), self.radius())
        M = self.n_gens
        norms = self.G.reshape(M, -1).norm(dim=1)
        _, keep_idx = torch.topk(norms, max_gens, largest=True, sorted=False)
        keep_idx = keep_idx.sort().values
        keep_mask = torch.zeros(M, dtype=torch.bool, device=self.device)
        keep_mask[keep_idx] = True
        drop_G = self.G[~keep_mask]
        r_new = self.r + drop_G.abs().sum(dim=0)
        G_new = self.G[keep_idx]
        syms_new = tuple(self.sym_ids[i] for i in keep_idx.tolist())
        return Zonotope(self.c, G_new, syms_new, r_new)

    def add_noise(self, rad, alloc: SymAllocator, max_promote: int, max_gens: int) -> "Zonotope":
        """Add independent zero-centered noise ``[-rad, +rad]``, promoting up to `max_promote`
        largest entries into fresh shared symbols and folding the rest into ``r``."""
        torch = _torch()
        rad64 = rad.double().clamp(min=0.0)
        if not bool((rad64 > 0).any()):
            return self
        if max_promote <= 0 or max_gens <= 0:
            return Zonotope(self.c, self.G, self.sym_ids, self.r + rad64)
        extra = Zonotope._promote_radius(torch.zeros_like(rad64), rad64, alloc, max_promote)
        if extra.G is None:
            return Zonotope(self.c, self.G, self.sym_ids, self.r + extra.r)
        if self.G is None or self.n_gens == 0:
            out = Zonotope(self.c, extra.G, extra.sym_ids, self.r + extra.r)
        else:
            out = Zonotope(
                self.c,
                torch.cat([self.G, extra.G], dim=0),
                self.sym_ids + extra.sym_ids,
                self.r + extra.r,
            )
        return out.reduce(max_gens)

    def clamp_by_interval(self, lo, hi, trigger_ratio: float = 1.5) -> "Zonotope":
        """Soundly replace elements whose zonotope radius exceeds ``trigger_ratio`` times a
        known tighter sound enclosure ``[lo, hi]`` with that tighter independent interval.

        Preserves shared generators on all elements where the zonotope is competitive.
        """
        torch = _torch()
        lo64, hi64 = lo.double(), hi.double()
        ok = torch.isfinite(lo64) & torch.isfinite(hi64) & (lo64 <= hi64)
        if not bool(ok.any()):
            return self
        z_rad = self.radius()
        b_rad = (0.5 * (hi64 - lo64)).clamp(min=0.0)
        b_mid = 0.5 * (lo64 + hi64)
        replace = ok & (z_rad > trigger_ratio * b_rad + 1e-15)
        if not bool(replace.any()):
            return self
        c_new = torch.where(replace, b_mid, self.c)
        r_new = torch.where(replace, b_rad, self.r)
        if self.G is not None and self.n_gens > 0:
            G_new = torch.where(replace.unsqueeze(0), torch.zeros_like(self.G), self.G)
        else:
            G_new = None
        return Zonotope(c_new, G_new, self.sym_ids, r_new)

    # ---- symbol alignment & binary ops ----

    @staticmethod
    def align(a: "Zonotope", b: "Zonotope") -> Tuple[Optional[object], Optional[object], Tuple[int, ...]]:
        """Align generator tensors of ``a`` and ``b`` onto the sorted union of their symbol IDs."""
        torch = _torch()
        if (a.G is None or a.n_gens == 0) and (b.G is None or b.n_gens == 0):
            return None, None, ()
        if a.sym_ids == b.sym_ids:
            return a.G, b.G, a.sym_ids
        if a.G is None or a.n_gens == 0:
            Ga = torch.zeros((b.n_gens,) + a.shape, dtype=torch.float64, device=a.device)
            return Ga, b.G, b.sym_ids
        if b.G is None or b.n_gens == 0:
            Gb = torch.zeros((a.n_gens,) + b.shape, dtype=torch.float64, device=b.device)
            return a.G, Gb, a.sym_ids

        # Both non-empty with different symbol sets -> merge sorted tuples
        union = tuple(sorted(set(a.sym_ids) | set(b.sym_ids)))
        idx_map: Dict[int, int] = {s: i for i, s in enumerate(union)}
        M = len(union)
        Ga = torch.zeros((M,) + a.shape, dtype=torch.float64, device=a.device)
        Gb = torch.zeros((M,) + b.shape, dtype=torch.float64, device=b.device)
        ia = torch.tensor([idx_map[s] for s in a.sym_ids], dtype=torch.long, device=a.device)
        ib = torch.tensor([idx_map[s] for s in b.sym_ids], dtype=torch.long, device=b.device)
        Ga[ia] = a.G
        Gb[ib] = b.G
        return Ga, Gb, union

    def expand_to(self, target_shape: Tuple[int, ...]) -> "Zonotope":
        """Broadcast this zonotope to `target_shape` (NumPy/PyTorch trailing-dimension semantics)."""
        if self.shape == target_shape:
            return self
        extra = len(target_shape) - len(self.shape)
        c_new = self.c.reshape((1,) * extra + self.shape).expand(target_shape)
        r_new = self.r.reshape((1,) * extra + self.shape).expand(target_shape)
        if self.G is not None and self.n_gens > 0:
            G_new = self.G.reshape((self.n_gens,) + (1,) * extra + self.shape).expand(
                (self.n_gens,) + target_shape
            )
        else:
            G_new = None
        return Zonotope(c_new, G_new, self.sym_ids, r_new)

    def neg(self) -> "Zonotope":
        G_new = -self.G if (self.G is not None and self.n_gens > 0) else None
        return Zonotope(-self.c, G_new, self.sym_ids, self.r)

    def scale(self, s) -> "Zonotope":
        """Exact elementwise multiplication by a constant tensor/scalar `s`."""
        torch = _torch()
        s64 = torch.as_tensor(s, dtype=torch.float64, device=self.device)
        out_shape = torch.broadcast_shapes(self.shape, tuple(s64.shape))
        z = self.expand_to(out_shape)
        s_b = s64.expand(out_shape)
        c_new = z.c * s_b
        r_new = z.r * s_b.abs()
        G_new = z.G * s_b.unsqueeze(0) if (z.G is not None and z.n_gens > 0) else None
        r_new = r_new + SAFETY_EPS * (c_new.abs() + (G_new.abs().sum(dim=0) if G_new is not None else 0.0) + r_new)
        return Zonotope(c_new, G_new, z.sym_ids, r_new)

    def add_const(self, b) -> "Zonotope":
        torch = _torch()
        b64 = torch.as_tensor(b, dtype=torch.float64, device=self.device)
        out_shape = torch.broadcast_shapes(self.shape, tuple(b64.shape))
        z = self.expand_to(out_shape)
        c_new = z.c + b64.expand(out_shape)
        r_new = z.r + SAFETY_EPS * c_new.abs()
        return Zonotope(c_new, z.G, z.sym_ids, r_new)

    @staticmethod
    def add(a: "Zonotope", b: "Zonotope", max_gens: int, sign_b: float = 1.0) -> "Zonotope":
        """Sound addition ``a + sign_b * b`` with exact shared-symbol cancellation."""
        torch = _torch()
        out_shape = torch.broadcast_shapes(a.shape, b.shape)
        a_e = a.expand_to(out_shape)
        b_e = b.expand_to(out_shape)
        Ga, Gb, syms = Zonotope.align(a_e, b_e)
        c_new = a_e.c + sign_b * b_e.c
        G_new = (Ga + sign_b * Gb) if syms else None
        r_new = a_e.r + b_e.r
        r_new = r_new + SAFETY_EPS * (c_new.abs() + (G_new.abs().sum(dim=0) if G_new is not None else 0.0) + r_new)
        return Zonotope(c_new, G_new, syms, r_new).reduce(max_gens)

    @staticmethod
    def mul(a: "Zonotope", b: "Zonotope", max_gens: int) -> "Zonotope":
        """Sound bilinear multiplication of two variable zonotopes:
        ``a*b = c_a c_b + c_b (a - c_a) + c_a (b - c_b) + (a - c_a)(b - c_b)``."""
        torch = _torch()
        out_shape = torch.broadcast_shapes(a.shape, b.shape)
        a_e = a.expand_to(out_shape)
        b_e = b.expand_to(out_shape)
        Ga, Gb, syms = Zonotope.align(a_e, b_e)
        c_new = a_e.c * b_e.c
        if syms:
            G_new = b_e.c.unsqueeze(0) * Ga + a_e.c.unsqueeze(0) * Gb
        else:
            G_new = None
        Ra = a_e.radius()
        Rb = b_e.radius()
        r_new = b_e.c.abs() * a_e.r + a_e.c.abs() * b_e.r + Ra * Rb
        r_new = r_new + SAFETY_EPS * (c_new.abs() + (G_new.abs().sum(dim=0) if G_new is not None else 0.0) + r_new)
        return Zonotope(c_new, G_new, syms, r_new).reduce(max_gens)

    # ---- structural & linear layers ----

    def apply_structural(self, fn) -> "Zonotope":
        """Apply a shape/layout-only linear map `fn(tensor)` (reshape, permute, slice, pad-0)."""
        c_new = fn(self.c)
        r_new = fn(self.r)
        if self.G is not None and self.n_gens > 0:
            # Apply fn per generator slice; for batch-leading ops we handle separately.
            G_new = _torch().stack([fn(self.G[m]) for m in range(self.n_gens)], dim=0)
        else:
            G_new = None
        return Zonotope(c_new, G_new, self.sym_ids, r_new)

    def apply_linear_batched(self, fn_signed, fn_abs) -> "Zonotope":
        """Apply a linear operator `fn_signed` to `c` and `G` (leading dim = M), and `fn_abs` to `r`."""
        c_new = fn_signed(self.c.unsqueeze(0)).squeeze(0)
        r_new = fn_abs(self.r.unsqueeze(0)).squeeze(0)
        if self.G is not None and self.n_gens > 0:
            G_new = fn_signed(self.G)
            g_mag = G_new.abs().sum(dim=0)
        else:
            G_new = None
            g_mag = 0.0
        r_new = r_new + SAFETY_EPS * (c_new.abs() + g_mag + r_new)
        return Zonotope(c_new, G_new, self.sym_ids, r_new)

    # ---- ReLU & smooth unary transformers ----

    def relu_value(
        self,
        lo,
        hi,
        alloc: SymAllocator,
        max_promote: int,
        max_gens: int,
    ) -> "Zonotope":
        """DeepZ optimal parallel-band ReLU transformer for exact value zonotope ``Z_V``."""
        torch = _torch()
        z_lo, z_hi = self.bounds()
        l = torch.maximum(z_lo, lo.double())
        u = torch.minimum(z_hi, hi.double())
        bad = l > u
        if bool(bad.any()):
            l = torch.where(bad, z_lo, l)
            u = torch.where(bad, z_hi, u)

        pos = l >= 0.0
        neg = u <= 0.0
        uns = (~pos) & (~neg)

        lam = torch.where(pos, torch.ones_like(l), torch.zeros_like(l))
        mu = torch.zeros_like(l)
        if bool(uns.any()):
            denom = (u - l).clamp(min=1e-30)
            lam_u = (u / denom).clamp(0.0, 1.0)
            mu_u = ((-l * u) / (2.0 * denom)).clamp(min=0.0)
            lam = torch.where(uns, lam_u, lam)
            mu = torch.where(uns, mu_u, mu)

        c_new = lam * self.c + mu
        G_new = (lam.unsqueeze(0) * self.G) if (self.G is not None and self.n_gens > 0) else None
        r_new = lam * self.r + SAFETY_EPS * (c_new.abs() + mu)
        out = Zonotope(c_new, G_new, self.sym_ids, r_new)
        if bool((mu > 0).any()):
            out = out.add_noise(mu, alloc, max_promote, max_gens)
        return out

    def relu_diff(
        self,
        lam_u,
        mu_u,
        lam_l,
        mu_l,
        ld,
        ud,
        alloc: SymAllocator,
        max_promote: int,
        max_gens: int,
    ) -> "Zonotope":
        """Sound differential ReLU zonotope transformer built directly on NeuroDiff's
        9-state 3D convex planes ``lam_l * d + mu_l <= relu(n') - relu(n) <= lam_u * d + mu_u``.

        For any slope ``lam`` (midpoint ``(lam_u + lam_l)/2``), both upper and lower residuals
        ``(lam_u - lam)*d + mu_u`` and ``(lam_l - lam)*d + mu_l`` are affine in ``d in [ld, ud]``,
        so their exact extrema occur at the endpoints ``ld`` and ``ud``.
        """
        torch = _torch()
        lam = 0.5 * (lam_u + lam_l)
        h_u_l = (lam_u - lam) * ld + mu_u
        h_u_u = (lam_u - lam) * ud + mu_u
        h_max = torch.maximum(h_u_l, h_u_u)

        h_l_l = (lam_l - lam) * ld + mu_l
        h_l_u = (lam_l - lam) * ud + mu_l
        h_min = torch.minimum(h_l_l, h_l_u)

        shift = 0.5 * (h_max + h_min)
        err = (0.5 * (h_max - h_min)).clamp(min=0.0)
        # Guard non-finite planes cleanly
        fin = torch.isfinite(lam) & torch.isfinite(shift) & torch.isfinite(err)
        if not bool(fin.all()):
            lam = torch.where(fin, lam, torch.zeros_like(lam))
            shift = torch.where(fin, shift, torch.zeros_like(shift))
            err = torch.where(fin, err, torch.maximum(ld.abs(), ud.abs()))

        c_new = lam * self.c + shift
        G_new = (lam.unsqueeze(0) * self.G) if (self.G is not None and self.n_gens > 0) else None
        r_new = lam.abs() * self.r + SAFETY_EPS * (c_new.abs() + err)
        out = Zonotope(c_new, G_new, self.sym_ids, r_new)
        if bool((err > 0).any()):
            out = out.add_noise(err, alloc, max_promote, max_gens)
        return out

    def unary_mvt_value(self, f_c0, c0, sl, su, lo, hi, alloc: SymAllocator, max_promote: int, max_gens: int) -> "Zonotope":
        """Mean-Value-Theorem zonotope transformer for smooth unary ``f(x)`` on ``Z_V``."""
        torch = _torch()
        lam = 0.5 * (sl + su)
        ds = (0.5 * (su - sl)).clamp(min=0.0)
        rad_in = torch.maximum((hi - c0).abs(), (c0 - lo).abs())
        err = ds * rad_in
        c_new = f_c0 + lam * (self.c - c0)
        G_new = (lam.unsqueeze(0) * self.G) if (self.G is not None and self.n_gens > 0) else None
        r_new = lam.abs() * self.r + SAFETY_EPS * (c_new.abs() + err)
        out = Zonotope(c_new, G_new, self.sym_ids, r_new)
        if bool((err > 0).any()):
            out = out.add_noise(err, alloc, max_promote, max_gens)
        return out

    def unary_mvt_diff(self, sl, su, mag_d, alloc: SymAllocator, max_promote: int, max_gens: int) -> "Zonotope":
        """Mean-Value-Theorem zonotope transformer for ``f(x') - f(x)`` on ``Z_D``."""
        lam = 0.5 * (sl + su)
        ds = (0.5 * (su - sl)).clamp(min=0.0)
        err = ds * mag_d
        c_new = lam * self.c
        G_new = (lam.unsqueeze(0) * self.G) if (self.G is not None and self.n_gens > 0) else None
        r_new = lam.abs() * self.r + SAFETY_EPS * (c_new.abs() + err)
        out = Zonotope(c_new, G_new, self.sym_ids, r_new)
        if bool((err > 0).any()):
            out = out.add_noise(err, alloc, max_promote, max_gens)
        return out
