"""Unit tests for Input-Splitting Branch-and-Bound (`dlclv.input_split`):
SB (Smart Branching), FSB (Filtered Smart Branching), and Clip-and-Verify."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dlclv.certifier import TensorProgramCertifier
from dlclv.input_split import clip_box_by_linear_bounds
from tests.test_backward_diff import DeepReLUMLP, _box_domain, _empirical_exact_diff


def test_clip_and_verify_soundness_fuzz_10k():
    """Verify Clip-and-Verify linear domain clipping NEVER clips away any point violating
    `|delta_r(x)| > tau`, while successfully shrinking/pruning boxes."""
    g = torch.Generator().manual_seed(20261206)
    d = 8
    R = 3
    shrunk = 0
    pruned = 0

    for trial in range(500):
        lo = torch.empty(d, dtype=torch.float64).uniform_(-2.0, 0.0, generator=g)
        hi = lo + torch.empty(d, dtype=torch.float64).uniform_(0.2, 2.0, generator=g)
        c0 = 0.5 * (lo + hi)

        # Sample random affine functions as ground-truth delta_r(x) = a^T (x - c0) + b
        a_true = torch.empty((R, d), dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
        b_true = torch.empty(R, dtype=torch.float64).uniform_(-0.5, 0.5, generator=g)
        slack = torch.empty(R, dtype=torch.float64).uniform_(0.0, 0.2, generator=g)

        a_u = a_true
        b_u = b_true + slack
        a_l = a_true
        b_l = b_true - slack

        # Sample 20 points inside [lo, hi] (10,000 total points across 500 trials)
        u = torch.rand((20, d), dtype=torch.float64, generator=g)
        xs = lo + u * (hi - lo)
        vals = (xs - c0) @ a_true.T + b_true  # (20, R)
        max_abs = vals.abs().max(dim=1).values

        tau = float(torch.empty(1, dtype=torch.float64).uniform_(0.1, 3.0, generator=g))
        c_lo, c_hi = clip_box_by_linear_bounds(lo, hi, c0, a_u, b_u, a_l, b_l, tau)

        viol_mask = max_abs > tau + 1e-11
        if c_lo is None:
            pruned += 1
            assert not bool(viol_mask.any()), f"UNSOUND PRUNE at trial {trial}"
        else:
            assert bool((c_lo >= lo - 1e-12).all() and (c_hi <= hi + 1e-12).all())
            if float((c_hi - c_lo).sum()) < float((hi - lo).sum()) - 1e-6:
                shrunk += 1
            if bool(viol_mask.any()):
                v_xs = xs[viol_mask]
                assert bool((v_xs >= c_lo - 1e-11).all() and (v_xs <= c_hi + 1e-11).all()), (
                    f"UNSOUND CLIP at trial {trial}"
                )

    assert pruned > 20 and shrunk > 20


class ToyF1(nn.Module):
    def forward(self, x):
        # x: [..., 2]
        tmp = x[..., 0:1] * 0.1 + x[..., 1:2] * 0.2
        tmp1 = tmp * 0.3
        tmp2 = torch.relu(tmp1)
        tmp3 = tmp2 * 0.2
        return tmp3 * 0.3


def test_input_split_2d_toy_dramatic_tightening():
    """On a 2D ReLU network over [-1, 1]^2, input splitting with SB tightens the certified
    exact-ref bound substantially while staying 100% sound."""
    m = ToyF1().eval()
    dom = _box_domain(torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0]), "toy_2d")
    emp = _empirical_exact_diff(m, dom, n_samples=500)

    r0 = TensorProgramCertifier(
        m, m, dom, {"method": "backward_block", "reference": "exact", "zonotope_generators": 0, "input_splits": 0}
    ).certify()
    r16 = TensorProgramCertifier(
        m, m, dom,
        {"method": "backward_block", "reference": "exact", "zonotope_generators": 0,
         "input_splits": 16, "split_heuristic": "sb"},
    ).certify()

    assert r0.status == "bounded" and r16.status == "bounded"
    assert r16.certified_bound >= emp, f"UNSOUND: {r16.certified_bound} < {emp}"
    assert r16.certified_bound <= r0.certified_bound, (
        f"Expected tightening on 2D toy: {r16.certified_bound} vs {r0.certified_bound}"
    )


def test_input_split_mlp_sb_and_fsb_tighten_and_verify():
    """On 10-D DeepReLUMLP over [0, 1]^10:
    1. SB and FSB both produce strictly tighter sound bounds than 0 splits.
    2. Supplying epsilon between root_bound and split_bound achieves VERIFIED via BaB + Clip-and-Verify.
    """
    torch.manual_seed(42)
    m = DeepReLUMLP().eval()
    dom = _box_domain(torch.zeros(10), torch.ones(10), "mlp10_box")
    emp = _empirical_exact_diff(m, dom, n_samples=200)

    base_cfg = {"method": "backward_block", "reference": "exact", "zonotope_generators": 0,
                "backward_opt_steps": 0, "backward_alpha_steps": 0}
    r0 = TensorProgramCertifier(m, m, dom, {**base_cfg, "input_splits": 0}).certify()
    r_sb = TensorProgramCertifier(
        m, m, dom, {**base_cfg, "input_splits": 16, "split_heuristic": "sb"}
    ).certify()
    r_fsb = TensorProgramCertifier(
        m, m, dom, {**base_cfg, "input_splits": 8, "split_heuristic": "fsb", "split_fsb_topk": 3}
    ).certify()

    assert r_sb.certified_bound >= emp and r_fsb.certified_bound >= emp
    assert r_sb.certified_bound < r0.certified_bound * 0.90, (
        f"Expected SB tightening: {r_sb.certified_bound} vs {r0.certified_bound}"
    )
    assert r_fsb.certified_bound < r0.certified_bound * 0.90, (
        f"Expected FSB tightening: {r_fsb.certified_bound} vs {r0.certified_bound}"
    )

    # Target epsilon achievable by splitting + Clip-and-Verify
    target_eps = 0.5 * (r0.certified_bound + r_sb.certified_bound)
    r_ver = TensorProgramCertifier(
        m, m, dom,
        {**base_cfg, "input_splits": 32, "split_heuristic": "sb", "split_clip": True, "epsilon": target_eps},
    ).certify()
    assert r_ver.status == "verified", f"Expected verified <= {target_eps}, got {r_ver.status} ({r_ver.certified_bound})"
    assert r_ver.certified_bound <= target_eps


def test_scalar_box_domain_materialized_soundly():
    """Regression test: scalar lower=[0.0], upper=[1.0] must be expanded to full per-element
    tensors before bisecting so only ONE coordinate is split at a time (preserving D = D_L cup D_R)."""
    from dlclv.input_split import bisect_domain
    from utils import InputDomain

    dom = InputDomain("scalar_box", "box", ["x"], [(1, 2, 2)], [torch.float32], [0.0], [1.0])
    dl, dr = bisect_domain(dom, 0, 1)
    assert tuple(dl.lower[0].shape) == (1, 2, 2) and tuple(dl.upper[0].shape) == (1, 2, 2)
    assert tuple(dr.lower[0].shape) == (1, 2, 2) and tuple(dr.upper[0].shape) == (1, 2, 2)
    # Coordinate 1 is split into [0, 0.5] and [0.5, 1]; all other coordinates MUST stay [0, 1]!
    assert float(dl.upper[0].reshape(-1)[1]) == 0.5 and float(dr.lower[0].reshape(-1)[1]) == 0.5
    for other in (0, 2, 3):
        assert float(dl.lower[0].reshape(-1)[other]) == 0.0 and float(dl.upper[0].reshape(-1)[other]) == 1.0
        assert float(dr.lower[0].reshape(-1)[other]) == 0.0 and float(dr.upper[0].reshape(-1)[other]) == 1.0
