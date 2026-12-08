"""Soundness and tightness unit tests for Coupled Backward Matched-Block Analysis
(`dlclv.backward_diff`, `method="backward_block"`)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dlclv.backward_diff import coupled_relu_planes
from dlclv.backsub import _neurodiff_relu_planes
from dlclv.certifier import TensorProgramCertifier
from utils import InputDomain


def _box_domain(lo: torch.Tensor, hi: torch.Tensor, name: str = "box") -> InputDomain:
    return InputDomain(
        domain_id=name,
        kind="box",
        names=["x"],
        shapes=[tuple(lo.shape)],
        dtypes=[torch.float32],
        lower=[lo.to(torch.float64)],
        upper=[hi.to(torch.float64)],
    )


def test_coupled_relu_planes_soundness_fuzz_100k():
    """Verify exact 21-vertex coupled (x, delta) ReLU planes are 100% sound for arbitrary
    slopes (a_u, lam_u, a_l, lam_l) across 100,000 random feasible (x, y) pairs."""
    g = torch.Generator().manual_seed(20261205)
    N = 100_000
    scale = torch.pow(10.0, torch.empty(N, dtype=torch.float64).uniform_(-3.0, 2.0, generator=g))
    x = torch.empty(N, dtype=torch.float64).uniform_(-2.0, 2.0, generator=g) * scale
    d = torch.empty(N, dtype=torch.float64).uniform_(-2.0, 2.0, generator=g) * scale
    y = x + d

    def slack():
        s = torch.empty(N, dtype=torch.float64).uniform_(0.0, 2.0, generator=g) * scale
        return torch.where(torch.rand(N, generator=g) < 0.2, torch.zeros_like(s), s)

    lx, ux = x - slack(), x + slack()
    ly, uy = y - slack(), y + slack()
    ld, ud = d - slack(), d + slack()

    # Arbitrary slopes (including negative / > 1 coupling coefficients!)
    a_u = torch.empty(N, dtype=torch.float64).uniform_(-2.0, 2.0, generator=g)
    a_l = torch.empty(N, dtype=torch.float64).uniform_(-2.0, 2.0, generator=g)
    lam_u = torch.empty(N, dtype=torch.float64).uniform_(0.0, 1.0, generator=g)
    lam_l = torch.empty(N, dtype=torch.float64).uniform_(0.0, 1.0, generator=g)

    au_e, lu_e, mu_u, al_e, ll_e, mu_l = coupled_relu_planes(lx, ux, ly, uy, ld, ud, a_u, lam_u, a_l, lam_l)

    z = torch.relu(y) - torch.relu(x)
    ub = au_e * x + lu_e * d + mu_u
    lb = al_e * x + ll_e * d + mu_l

    assert float((z - ub).max()) <= 1e-10
    assert float((lb - z).max()) <= 1e-10


def test_coupled_planes_strictly_beat_decoupled_on_mutually_exclusive_relus():
    """Two neurons n1 = x0 - 0.5, n2 = -x0 - 0.5 (x0 in [-1, 1]) cannot both be active.
    Pure delta-space NeuroDiff gives upper bound 2*e; coupled (x, delta) cancels x0 and
    achieves <= 1.34*e."""
    e = 0.01
    lx = torch.tensor([-1.5, -1.5], dtype=torch.float64)
    ux = torch.tensor([0.5, 0.5], dtype=torch.float64)
    ld = torch.tensor([e, e], dtype=torch.float64)
    ud = torch.tensor([e, e], dtype=torch.float64)
    ly, uy = lx + ld, ux + ud

    # Decoupled NeuroDiff (a_u = 0)
    lam_u_nd, mu_u_nd, _, _ = _neurodiff_relu_planes(lx, ux, ly, uy, ld, ud)
    ub_nd = float((lam_u_nd * ud + mu_u_nd).sum())
    assert ub_nd == pytest.approx(2.0 * e, rel=1e-6)

    # Coupled (x, delta): a_u = e/1.5 on both neurons -> a_u * (n1 + n2) = a_u * (-1.0)
    a_u = torch.tensor([e / 1.5, e / 1.5], dtype=torch.float64)
    lam_u = torch.zeros(2, dtype=torch.float64)
    au_e, lu_e, mu_u, _, _, _ = coupled_relu_planes(lx, ux, ly, uy, ld, ud, a_u, lam_u, -a_u, lam_u)
    # Substitute n1 = x0 - 0.5, n2 = -x0 - 0.5 -> x0 cancels completely!
    coef_x0 = float(au_e[0] - au_e[1])
    const_term = float(-0.5 * (au_e[0] + au_e[1]) + (lu_e * ud + mu_u).sum())
    ub_coupled = const_term + abs(coef_x0) * 1.0
    assert ub_coupled < 1.35 * e
    assert ub_coupled < 0.7 * ub_nd


class DeepReLUMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 24), nn.ReLU(),
            nn.Linear(24, 24), nn.ReLU(),
            nn.Linear(24, 16), nn.ReLU(),
            nn.Linear(16, 4),
        )

    def forward(self, x):
        return self.net(x)


class TinySkipCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 3, padding=1)
        self.conv2 = nn.Conv2d(6, 6, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(6 * 4 * 4, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        h = torch.relu(self.conv1(x))
        h = torch.relu(h + self.conv2(h))
        h = self.pool(h).flatten(1)
        return self.fc2(torch.relu(self.fc1(h)))


def _empirical_exact_diff(model, dom, n_samples=200):
    g = torch.Generator().manual_seed(99)
    m64 = type(model)()
    m64.load_state_dict(model.state_dict())
    m64 = m64.double().eval()
    max_d = 0.0
    with torch.no_grad():
        for _ in range(n_samples):
            (x,) = dom.sample(1, g)
            d = float((model(x).double() - m64(x.double())).abs().max())
            max_d = max(max_d, d)
    return max_d


def test_backward_block_mlp_sound_and_tighter():
    torch.manual_seed(42)
    m = DeepReLUMLP().eval()
    dom = _box_domain(torch.zeros(10), torch.ones(10), "mlp_box")
    emp = _empirical_exact_diff(m, dom)

    r_old = TensorProgramCertifier(
        m, m, dom, {"method": "backsub", "reference": "exact", "zonotope_generators": 0}
    ).certify()
    r_new = TensorProgramCertifier(
        m, m, dom, {"method": "backward_block", "reference": "exact", "zonotope_generators": 0}
    ).certify()

    assert r_old.status == "bounded" and r_new.status == "bounded"
    assert r_new.certified_bound >= emp, f"UNSOUND: {r_new.certified_bound} < {emp}"
    assert r_new.certified_bound <= r_old.certified_bound * (1.0 + 1e-6)


def test_backward_block_skip_cnn_sound():
    torch.manual_seed(7)
    m = TinySkipCNN().eval()
    dom = _box_domain(torch.zeros(1, 8, 8), torch.ones(1, 8, 8), "skip_cnn_box")
    emp = _empirical_exact_diff(m, dom, n_samples=100)

    cfg = {"reference": "exact", "assume_sum_of_products_conv": True, "zonotope_generators": 0}
    r_old = TensorProgramCertifier(m, m, dom, {**cfg, "method": "backsub"}).certify()
    r_new = TensorProgramCertifier(m, m, dom, {**cfg, "method": "backward_block"}).certify()

    assert r_old.status == "bounded" and r_new.status == "bounded"
    assert r_new.certified_bound >= emp, f"UNSOUND: {r_new.certified_bound} < {emp}"
    assert r_new.certified_bound <= r_old.certified_bound * (1.0 + 1e-6)


class _WideSkipCNN(nn.Module):
    """Residual CNN with intermediate feature maps > 256 elements to exercise shared-alpha CROWN."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 8, 3, padding=1)   # 8*8*8 = 512 > 256
        self.c2 = nn.Conv2d(8, 8, 3, padding=1)
        self.c3 = nn.Conv2d(8, 8, 3, padding=1)
        self.fc = nn.Linear(8 * 8 * 8, 4)

    def forward(self, x):
        h0 = torch.relu(self.c1(x))
        h1 = torch.relu(self.c2(h0))
        h2 = torch.relu(self.c3(h1) + h0)
        return self.fc(h2.flatten(1))


def test_shared_alpha_cnn_and_ke2_mirror_sound():
    """Verify:
    1) Shared-alpha CROWN runs on wide (>256) CNN layers and tightens V soundly.
    2) KE2==KE1 mirroring triggers when D==0 across identical programs."""
    from dlclv.backward_diff import BackwardBlockAnalyzer
    from dlclv.certifier import CertifierConfig

    torch.manual_seed(11)
    m = _WideSkipCNN().eval()
    dom = _box_domain(torch.zeros(1, 8, 8), torch.ones(1, 8, 8), "wide_cnn_box")
    x = (torch.full((1, 1, 8, 8), 0.5),)
    emp = _empirical_exact_diff(m, dom, n_samples=100)

    # 1) Shared-alpha CROWN on exact-ref (exercises wide >256 layers)
    cert = TensorProgramCertifier(
        m, m, dom,
        {"method": "backward_block", "reference": "exact", "assume_sum_of_products_conv": True,
         "zonotope_generators": 0, "backward_alpha_steps": 12, "backward_shared_alpha_rows": 32},
    )
    match = cert.match()
    cfg = CertifierConfig(
        method="backward_block", reference="exact", assume_sum_of_products_conv=True,
        zonotope_generators=0, backward_alpha_steps=12, backward_shared_alpha_rows=32,
    )
    an = BackwardBlockAnalyzer(match, dom, cfg, x)
    triples = an.run()
    bound = max(t[2] for t in triples)
    assert bound >= emp, f"UNSOUND shared-alpha CROWN: {bound} < {emp}"
    assert an.stats["shared_alpha_layers"] > 0, "Expected shared-alpha CROWN to tighten >256 CNN layers"

    # 2) Identical two-program mode (D==0): KE2 mirrors KE1 cleanly and certifies 0.0
    cfg_same = CertifierConfig(
        method="backward_block", assume_sum_of_products_conv=True,
        zonotope_generators=0, backward_alpha_steps=4, backward_shared_alpha_rows=16,
    )
    an_same = BackwardBlockAnalyzer(match, dom, cfg_same, x)
    triples_same = an_same.run()
    assert max(t[2] for t in triples_same) == 0.0
    assert an_same.stats["ke2_mirrored_passes"] > 0, "Expected KE2==KE1 mirroring when D==0"
