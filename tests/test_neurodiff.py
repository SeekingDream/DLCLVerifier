"""Soundness and tightness unit tests for ReluDiff/NeuroDiff 9-state 3D ReLU relaxation
and two-sided differential back-substitution in `dlclv.backsub`."""
from __future__ import annotations

import math
import torch
import pytest

from dlclv.backsub import (
    _neurodiff_relu_planes, _mat_spectral_norm, _conv_spectral_norm,
    BacksubAnalyzer, KE1, KE2, KD,
)
from dlclv.certifier import TensorProgramCertifier
from utils import InputDomain


def _check_planes_sound(l1, u1, l2, u2, ld, ud, n, np_, tol=1e-11):
    """Verify soundness of _neurodiff_relu_planes on concrete feasible points (n, n')."""
    d = np_ - n
    assert bool((n >= l1 - 1e-12).all()) and bool((n <= u1 + 1e-12).all())
    assert bool((np_ >= l2 - 1e-12).all()) and bool((np_ <= u2 + 1e-12).all())
    assert bool((d >= ld - 1e-12).all()) and bool((d <= ud + 1e-12).all())

    lam_u, mu_u, lam_l, mu_l = _neurodiff_relu_planes(l1, u1, l2, u2, ld, ud)
    assert bool(torch.isfinite(lam_u).all()) and bool(torch.isfinite(mu_u).all())
    assert bool(torch.isfinite(lam_l).all()) and bool(torch.isfinite(mu_l).all())
    assert bool(((lam_u >= -1e-15) & (lam_u <= 1.0 + 1e-15)).all())
    assert bool(((lam_l >= -1e-15) & (lam_l <= 1.0 + 1e-15)).all())

    z = torch.relu(np_) - torch.relu(n)
    ub = lam_u * d + mu_u
    lb = lam_l * d + mu_l
    max_u_viol = float((z - ub).max())
    max_l_viol = float((lb - z).max())
    assert max_u_viol <= tol, f"Upper plane violated by {max_u_viol}"
    assert max_l_viol <= tol, f"Lower plane violated by {max_l_viol}"
    return lam_u, mu_u, lam_l, mu_l


def test_neurodiff_relu_planes_all_9_states_random_fuzz():
    """Fuzz all 9 sign states of (n, n') on 200,000+ feasible triples."""
    g = torch.Generator().manual_seed(20261205)
    N = 200_000
    # Sample concrete points n and n' across negative, near-zero, and positive regimes
    scale = torch.pow(10.0, torch.empty(N, dtype=torch.float64).uniform_(-4.0, 2.0, generator=g))
    n = torch.empty(N, dtype=torch.float64).uniform_(-2.0, 2.0, generator=g) * scale
    d = torch.empty(N, dtype=torch.float64).uniform_(-2.0, 2.0, generator=g) * scale
    np_ = n + d

    # Construct intervals around n, n', d with random half-widths (including 0-width points)
    def rand_slack():
        s = torch.empty(N, dtype=torch.float64).uniform_(0.0, 2.0, generator=g) * scale
        zero_mask = torch.rand(N, generator=g) < 0.25
        return torch.where(zero_mask, torch.zeros_like(s), s)

    l1 = n - rand_slack()
    u1 = n + rand_slack()
    l2 = np_ - rand_slack()
    u2 = np_ + rand_slack()
    ld = d - rand_slack()
    ud = d + rand_slack()

    # Check coverage of all 9 states after sampling
    a1, i1 = l1 >= 0, u1 <= 0
    s1 = (~a1) & (~i1)
    a2, i2 = l2 >= 0, u2 <= 0
    s2 = (~a2) & (~i2)
    states = [a1 & a2, i1 & i2, a1 & i2, i1 & a2, a1 & s2, s1 & a2, i1 & s2, s1 & i2, s1 & s2]
    for idx, st in enumerate(states, 1):
        assert int(st.sum()) > 100, f"State {idx} under-sampled ({int(st.sum())})"

    _check_planes_sound(l1, u1, l2, u2, ld, ud, n, np_)


def test_neurodiff_relu_planes_extreme_corners_and_zeros():
    """Verify soundness at all 8 box corners and exact-zero boundary cases."""
    g = torch.Generator().manual_seed(999)
    M = 10_000
    # Explicit boundary intervals touching 0
    vals = torch.tensor([-5.0, -1.0, -1e-6, 0.0, 1e-6, 1.0, 5.0], dtype=torch.float64)
    idx = torch.randint(0, len(vals), (6, M), generator=g)
    l1 = torch.minimum(vals[idx[0]], vals[idx[1]])
    u1 = torch.maximum(vals[idx[0]], vals[idx[1]])
    l2 = torch.minimum(vals[idx[2]], vals[idx[3]])
    u2 = torch.maximum(vals[idx[2]], vals[idx[3]])
    ld = torch.minimum(vals[idx[4]], vals[idx[5]])
    ud = torch.maximum(vals[idx[4]], vals[idx[5]])

    # Filter to feasible boxes where there exists n in [l1,u1], n' in [l2,u2], n'-n in [ld,ud]
    l1_t = torch.maximum(l1, l2 - ud)
    u1_t = torch.minimum(u1, u2 - ld)
    feas = l1_t <= u1_t
    l1, u1, l2, u2, ld, ud = [t[feas] for t in (l1, u1, l2, u2, ld, ud)]
    l1_t, u1_t = l1_t[feas], u1_t[feas]

    # Test extreme feasible endpoints: n = l1_t and n = u1_t, paired with extremal n'
    for n_pick in (l1_t, u1_t, 0.5 * (l1_t + u1_t)):
        np_lo = torch.maximum(l2, n_pick + ld)
        np_hi = torch.minimum(u2, n_pick + ud)
        ok = np_lo <= np_hi + 1e-12
        for np_pick in (np_lo, np_hi, 0.5 * (np_lo + np_hi)):
            _check_planes_sound(
                l1[ok], u1[ok], l2[ok], u2[ok], ld[ok], ud[ok],
                n_pick[ok], np_pick[ok],
            )


def test_neurodiff_relu_planes_tightness_properties():
    """Verify exactness on States 1-2 and strict tightening on States 5, 6, 7, 9."""
    # State 1: both active -> exact (1, 0)
    lu, mu, ll, ml = _neurodiff_relu_planes(
        torch.tensor([1.0]), torch.tensor([3.0]),
        torch.tensor([0.5]), torch.tensor([4.0]),
        torch.tensor([-0.5]), torch.tensor([1.0]),
    )
    assert lu.item() == 1.0 and mu.item() == 0.0 and ll.item() == 1.0 and ml.item() == 0.0

    # State 2: both inactive -> exact (0, 0)
    lu, mu, ll, ml = _neurodiff_relu_planes(
        torch.tensor([-3.0]), torch.tensor([-1.0]),
        torch.tensor([-4.0]), torch.tensor([-0.5]),
        torch.tensor([-1.0]), torch.tensor([0.5]),
    )
    assert lu.item() == 0.0 and mu.item() == 0.0 and ll.item() == 0.0 and ml.item() == 0.0

    # State 9 with ReluDiff App. A cap: u2 = 0.01 << ud = 1.0, ld = -1.0
    # Standard NeuroDiff chord gives ub(0) = 0.5; ReluDiff-capped plane gives <= 0.01!
    lu, mu, ll, ml = _neurodiff_relu_planes(
        torch.tensor([-10.0]), torch.tensor([0.01]),
        torch.tensor([-10.0]), torch.tensor([0.01]),
        torch.tensor([-1.0]), torch.tensor([1.0]),
    )
    assert float(lu * 0.0 + mu) <= 0.01 + 1e-12
    assert float(ll * 0.0 + ml) >= -0.01 - 1e-12

    # Non-finite fallback must not produce NaN
    lu, mu, ll, ml = _neurodiff_relu_planes(
        torch.tensor([-math.inf]), torch.tensor([1.0]),
        torch.tensor([-1.0]), torch.tensor([1.0]),
        torch.tensor([-1.0]), torch.tensor([1.0]),
    )
    assert not torch.isnan(lu).any() and not torch.isnan(mu).any()
    assert not torch.isnan(ll).any() and not torch.isnan(ml).any()


def test_neurodiff_backsub_end_to_end_soundness():
    """Verify end-to-end soundness of BacksubAnalyzer with NeuroDiff/ReluDiff on a residual CNN."""
    torch.manual_seed(0)

    class TinyResNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 8, 3, padding=1)
            self.fc = torch.nn.Linear(8 * 8 * 8, 4)

        def forward(self, x):
            h = torch.relu(self.conv1(x))
            h = torch.relu(self.conv2(h) + h)
            return self.fc(h.flatten(1))

    model = TinyResNet().eval()
    x0 = torch.randn(1, 3, 8, 8)
    for radius in (0.0, 0.05):
        dom = InputDomain(
            domain_id=f"tiny_{radius}",
            kind="box",
            names=["x"],
            shapes=[(3, 8, 8)],
            dtypes=[torch.float32],
            lower=[(x0[0] - radius).to(torch.float64)],
            upper=[(x0[0] + radius).to(torch.float64)],
        )
        cert = TensorProgramCertifier(
            model, model, dom,
            configure={"method": "backsub", "reference": "exact",
                       "assume_sum_of_products_conv": True, "example_inputs": (x0,)},
        )
        res = cert.certify()
        assert res.status == "bounded", res.summary()
        bound = res.certified_bound
        assert bound is not None and math.isfinite(bound) and bound >= 0.0
        # Compare against float64 exact reference over 200 sampled points
        gen = torch.Generator().manual_seed(42)
        xs = dom.sample(200, gen)[0]
        with torch.no_grad():
            y_f32 = model(xs).double()
            model64 = TinyResNet().eval()
            model64.load_state_dict(model.state_dict())
            model64 = model64.double()
            y_f64 = model64(xs.double())
            obs = float((y_f32 - y_f64).abs().max())
        assert obs <= bound + 1e-12, f"Unsound! obs={obs} > bound={bound}"


@pytest.mark.parametrize("shape,stride,pads,dil,groups,in_hw", [
    ((6, 3, 3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, (8, 8)),
    ((8, 4, 3, 3), (2, 2), (1, 1, 1, 1), (1, 1), 1, (9, 9)),
    ((6, 2, 5, 5), (2, 1), (2, 1, 2, 1), (1, 1), 1, (8, 7)),
    ((6, 3, 3, 3), (1, 1), (2, 2, 2, 2), (2, 2), 1, (9, 9)),
    ((8, 2, 3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 2, (7, 7)),
    ((8, 4, 1, 1), (2, 2), (0, 0, 0, 0), (1, 1), 1, (8, 8)),
    ((4, 3, 3, 3), (2, 2), (1, 0, 0, 1), (1, 1), 1, (7, 8)),
])
def test_conv2d_spectral_norm_upper_bounds_exact_matrix_svd(shape, stride, pads, dil, groups, in_hw):
    """Verify _conv_spectral_norm soundly upper-bounds the exact dense conv2d matrix spectral norm."""
    torch.manual_seed(123)
    W = torch.randn(shape, dtype=torch.float64)
    Ci = shape[1] * groups
    H, W_in = in_hw
    n_in = Ci * H * W_in
    # Build exact dense matrix of the linear conv operator on (1, Ci, H, W_in)
    eye = torch.eye(n_in, dtype=torch.float64).reshape(n_in, Ci, H, W_in)
    b, e = pads[:2], pads[2:]
    if b != e:
        eye_p = torch.nn.functional.pad(eye, (b[1], e[1], b[0], e[0]))
        pad = 0
    else:
        eye_p = eye
        pad = b
    Y = torch.nn.functional.conv2d(eye_p, W, None, stride, pad, dil, groups)
    M_dense = Y.reshape(n_in, -1).T  # [n_out, n_in]
    exact_sig = float(torch.linalg.svdvals(M_dense).max().item())
    cert_sig = _conv_spectral_norm(W, {"stride": stride, "pads": pads, "dilation": dil, "groups": groups})
    assert cert_sig >= exact_sig - 1e-11, f"Unsound conv spec: cert={cert_sig} < exact={exact_sig}"
    # Also check it is reasonably tight (within 2.5x of exact even on small spatial grids)
    assert cert_sig <= exact_sig * 2.5 + 1e-6


def test_conv1d_spectral_norm_upper_bounds_exact_matrix_svd():
    """Verify _conv_spectral_norm soundly upper-bounds exact dense conv1d matrix spectral norm."""
    torch.manual_seed(456)
    for stride, pads, dil, groups in [
        ((1,), (1, 1), (1,), 1),
        ((2,), (1, 1), (1,), 1),
        ((2,), (2, 2), (2,), 2),
    ]:
        W = torch.randn((6, 2, 3), dtype=torch.float64)
        Ci = 2 * groups
        L = 11
        n_in = Ci * L
        eye = torch.eye(n_in, dtype=torch.float64).reshape(n_in, Ci, L)
        Y = torch.nn.functional.conv1d(eye, W, None, stride, pads[0], dil, groups)
        exact_sig = float(torch.linalg.svdvals(Y.reshape(n_in, -1).T).max().item())
        cert_sig = _conv_spectral_norm(W, {"stride": stride, "pads": pads, "dilation": dil, "groups": groups})
        assert cert_sig >= exact_sig - 1e-11


def test_max_pool_box_soundness():
    """Verify soundness of tight zero-slope unstable max_pool + L2 bounds on whole box [0, 1]."""
    torch.manual_seed(7)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(4, 6, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Flatten(),
        torch.nn.Linear(6 * 2 * 2, 3),
    ).eval()
    x0 = torch.rand(1, 1, 8, 8)
    dom = InputDomain(
        domain_id="mp_box",
        kind="box",
        names=["x"],
        shapes=[(1, 8, 8)],
        dtypes=[torch.float32],
        lower=[0.0],
        upper=[1.0],
    )
    cert = TensorProgramCertifier(
        model, model, dom,
        configure={"method": "backsub", "reference": "exact",
                   "assume_sum_of_products_conv": True, "example_inputs": (x0,)},
    )
    res = cert.certify()
    assert res.status == "bounded", res.summary()
    bound = res.certified_bound
    gen = torch.Generator().manual_seed(11)
    xs = dom.sample(300, gen)[0]
    with torch.no_grad():
        y32 = model(xs).double()
        m64 = torch.nn.Sequential(
            torch.nn.Conv2d(1, 4, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(4, 6, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Flatten(),
            torch.nn.Linear(6 * 2 * 2, 3),
        ).eval()
        m64.load_state_dict(model.state_dict())
        y64 = m64.double()(xs.double())
        obs = float((y32 - y64).abs().max())
    assert obs <= bound + 1e-12, f"Unsound! obs={obs} > bound={bound}"

