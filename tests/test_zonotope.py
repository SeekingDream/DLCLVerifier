"""Soundness and tightening tests for order-reduced GPU Zonotope propagation."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dlclv.backsub import _neurodiff_relu_planes
from dlclv.certifier import TensorProgramCertifier
from dlclv.zonotope import SymAllocator, Zonotope
from utils import InputDomain


# --------------------------------------------------------------------------------------------
# 1. Primitive Zonotope soundness & exact cancellation tests
# --------------------------------------------------------------------------------------------

def test_zonotope_exact_skip_cancellation():
    alloc = SymAllocator()
    lo = torch.tensor([-2.0, -1.0, 0.5, -3.0], dtype=torch.float64)
    hi = torch.tensor([3.0, 4.0, 2.5, 1.0], dtype=torch.float64)
    z = Zonotope.from_box_seeded(lo, hi, alloc, max_gens=16)

    # Exact cancellation: z - z == 0
    diff = Zonotope.add(z, z, max_gens=16, sign_b=-1.0)
    dlo, dhi = diff.bounds()
    assert float(dlo.abs().max()) < 1e-10
    assert float(dhi.abs().max()) < 1e-10

    # Partial cancellation across linear skip: y = x + (-0.8 * x) = 0.2 * x
    y = Zonotope.add(z, z.scale(-0.8), max_gens=16)
    ylo, yhi = y.bounds()
    assert torch.allclose(ylo, 0.2 * lo, atol=1e-9)
    assert torch.allclose(yhi, 0.2 * hi, atol=1e-9)


def test_zonotope_girard_reduction_soundness():
    torch.manual_seed(0)
    alloc = SymAllocator()
    lo = -torch.rand(12, dtype=torch.float64)
    hi = torch.rand(12, dtype=torch.float64)
    z_full = Zonotope.from_box_seeded(lo, hi, alloc, max_gens=32)
    W = torch.randn(12, 8, dtype=torch.float64)
    z_lin = z_full.apply_linear_batched(lambda t: t @ W, lambda t: t @ W.abs())
    z_red = z_lin.reduce(max_gens=4)
    assert z_red.n_gens == 4

    fl, fh = z_lin.bounds()
    rl, rh = z_red.bounds()
    # Reduced zonotope MUST soundly enclose the full zonotope
    assert bool((rl <= fl + 1e-12).all())
    assert bool((rh >= fh - 1e-12).all())

    # Concrete Monte Carlo check
    xs = lo + (hi - lo) * torch.rand(2000, 12, dtype=torch.float64)
    ys = xs @ W
    assert bool((ys >= rl - 1e-12).all())
    assert bool((ys <= rh + 1e-12).all())


def test_zonotope_mul_and_relu_value_soundness():
    torch.manual_seed(1)
    alloc = SymAllocator()
    lo = torch.tensor([-1.5, -0.5, 0.2, -2.0], dtype=torch.float64)
    hi = torch.tensor([1.0, 2.0, 1.8, -0.1], dtype=torch.float64)
    zx = Zonotope.from_box_seeded(lo, hi, alloc, max_gens=16)

    # Bilinear self-product y = x * (2*x - 0.5)
    zy = Zonotope.mul(zx, zx.scale(2.0).add_const(-0.5), max_gens=16)
    yl, yh = zy.bounds()
    xs = lo + (hi - lo) * torch.rand(5000, 4, dtype=torch.float64)
    ys = xs * (2.0 * xs - 0.5)
    assert bool((ys >= yl - 1e-10).all())
    assert bool((ys <= yh + 1e-10).all())

    # DeepZ ReLU value soundness + skip correlation: z = relu(x) - 0.5 * x
    zr = zx.relu_value(lo, hi, alloc, max_promote=16, max_gens=32)
    zskip = Zonotope.add(zr, zx.scale(-0.5), max_gens=32)
    sl, sh = zskip.bounds()
    rs = torch.relu(xs) - 0.5 * xs
    assert bool((rs >= sl - 1e-10).all())
    assert bool((rs <= sh + 1e-10).all())


def test_zonotope_relu_diff_soundness():
    torch.manual_seed(2)
    alloc = SymAllocator()
    N = 100
    l1 = torch.empty(N, dtype=torch.float64).uniform_(-2.0, 1.0)
    u1 = l1 + torch.empty(N, dtype=torch.float64).uniform_(0.1, 3.0)
    ld = torch.empty(N, dtype=torch.float64).uniform_(-0.5, 0.2)
    ud = ld + torch.empty(N, dtype=torch.float64).uniform_(0.0, 0.8)
    l2 = l1 + ld
    u2 = u1 + ud

    zd_in = Zonotope.from_box_seeded(ld, ud, alloc, max_gens=64)
    lam_u, mu_u, lam_l, mu_l = _neurodiff_relu_planes(l1, u1, l2, u2, ld, ud)
    zd_out = zd_in.relu_diff(lam_u, mu_u, lam_l, mu_l, ld, ud, alloc, max_promote=64, max_gens=128)
    olo, ohi = zd_out.bounds()

    # Sample 4000 feasible (n1, delta) pairs
    for _ in range(40):
        n1 = l1 + (u1 - l1) * torch.rand(100, N, dtype=torch.float64)
        d = ld + (ud - ld) * torch.rand(100, N, dtype=torch.float64)
        n2 = n1 + d
        diff_relu = torch.relu(n2) - torch.relu(n1)
        assert bool((diff_relu >= olo - 1e-10).all())
        assert bool((diff_relu <= ohi + 1e-10).all())


# --------------------------------------------------------------------------------------------
# 2. End-to-end certifier soundness & tightening tests
# --------------------------------------------------------------------------------------------

class SkipMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(12, 12)
        self.fc2 = nn.Linear(12, 12)
        self.fc3 = nn.Linear(12, 4)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h = x + self.fc2(h)
        return self.fc3(torch.relu(h))


class TinyResBlockNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
        self.pool = nn.AvgPool2d(2)
        self.fc = nn.Linear(8 * 4 * 4, 4)

    def forward(self, x):
        h = torch.relu(self.conv1(x))
        h = torch.relu(h + self.conv2(h))
        h = self.pool(h).flatten(1)
        return self.fc(h)


def _eval_max_exact_diff(model, dom, n_samples=256):
    """Empirical max |float32(model(x)) - float64(model(x))| over domain samples."""
    g = torch.Generator().manual_seed(123)
    m64 = type(model)()
    m64.load_state_dict(model.state_dict())
    m64 = m64.double().eval()
    max_d = 0.0
    with torch.no_grad():
        for _ in range(n_samples):
            (x,) = dom.sample(1, g)
            y32 = model(x).double()
            y64 = m64(x.double())
            max_d = max(max_d, float((y32 - y64).abs().max()))
    return max_d


def _box_domain(lo: torch.Tensor, hi: torch.Tensor, domain_id: str = "test_box") -> InputDomain:
    return InputDomain(
        domain_id=domain_id,
        kind="box",
        names=["x"],
        shapes=[tuple(lo.shape)],
        dtypes=[torch.float32],
        lower=[lo.to(torch.float64)],
        upper=[hi.to(torch.float64)],
    )


def test_certifier_skip_mlp_zonotope_sound_and_tighter():
    torch.manual_seed(7)
    m = SkipMLP().eval()
    dom = _box_domain(torch.full((12,), -0.5), torch.full((12,), 0.5), "skip_mlp_box")
    emp = _eval_max_exact_diff(m, dom, n_samples=200)

    r_no_z = TensorProgramCertifier(
        m, m, dom,
        configure={"reference": "exact", "zonotope_generators": 0},
    ).certify()
    r_z = TensorProgramCertifier(
        m, m, dom,
        configure={"reference": "exact", "zonotope_generators": 128},
    ).certify()

    assert r_no_z.status == "bounded" and r_z.status == "bounded"
    assert r_z.certified_bound >= emp, f"UNSOUND: {r_z.certified_bound} < {emp}"
    assert r_z.certified_bound <= r_no_z.certified_bound * (1.0 + 1e-9)


def test_certifier_tiny_resnet_zonotope_sound_and_tighter():
    torch.manual_seed(11)
    m = TinyResBlockNet().eval()
    dom = _box_domain(torch.zeros(3, 8, 8), torch.ones(3, 8, 8), "tiny_resnet_box")
    emp = _eval_max_exact_diff(m, dom, n_samples=64)

    cfg_base = {"reference": "exact", "assume_sum_of_products_conv": True}
    r_no_z = TensorProgramCertifier(m, m, dom, configure={**cfg_base, "zonotope_generators": 0}).certify()
    r_z = TensorProgramCertifier(m, m, dom, configure={**cfg_base, "zonotope_generators": 128}).certify()

    assert r_no_z.status == "bounded" and r_z.status == "bounded"
    assert r_z.certified_bound >= emp, f"UNSOUND: {r_z.certified_bound} < {emp}"
    assert r_z.certified_bound <= r_no_z.certified_bound * (1.0 + 1e-9)
