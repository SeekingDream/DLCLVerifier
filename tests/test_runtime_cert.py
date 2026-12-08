"""Soundness, bitwise-preservation, and tightness tests for compiler-instrumented
runtime numerical error certification (`dlclv.runtime_cert`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dlclv.runtime_cert import RuntimeCertifier, compute_aux_rho_bound
from tests.test_backward_diff import DeepReLUMLP


def test_compute_aux_rho_bound_soundness_fuzz():
    """Fuzz 500 random mixed-sign float32 parallel (16x32) and serial (512) reductions
    with bias-add and divide epilogues, confirming `compute_aux_rho_bound` is 100% sound
    and fails closed on non-finite inputs."""
    torch.manual_seed(2027)
    K, N = 512, 32
    T, L = 16, 32
    d_tree = int(math.ceil(math.log2(T)))
    W64 = torch.randn(K, N, dtype=torch.float64) * 0.5
    b64 = torch.randn(N, dtype=torch.float64) * 0.25
    W32, b32 = W64.float(), b64.float()

    # Exact float32 inputs for fair rounding comparison
    W_ex, b_ex = W32.double(), b32.double()

    meta_par = {
        "K": K, "T": T, "L": L, "d_tree": d_tree,
        "has_products": True, "epilogue": "add", "div_const": 1.0,
    }
    meta_ser = {
        "K": K, "T": 1, "L": K, "d_tree": 0,
        "has_products": True, "epilogue": "div", "div_const": 4.0,
    }

    for trial in range(100):
        x32 = (torch.randn(K) * (10.0 if trial % 5 == 0 else 1.0)).float()
        x_ex = x32.double()
        exact_mm = x_ex @ W_ex

        # 1. Parallel 16x32 strided reduction + bias add (mirrors TVM fused_matmul_add)
        rf = torch.zeros(T, N, dtype=torch.float32)
        aux_node_rf = torch.zeros(T, N, dtype=torch.float32)
        aux_leaf_rf = torch.zeros(T, N, dtype=torch.float32)
        for i in range(L):
            idx = i * T + torch.arange(T)
            prod = x32[idx].unsqueeze(1) * W32[idx]
            rf = rf + prod
            aux_node_rf = aux_node_rf + rf.abs()
            aux_leaf_rf = aux_leaf_rf + prod.abs()
        aux_node_rf = aux_node_rf + float(d_tree) * rf.abs()
        # Cross-thread halving tree
        r_sum, an_sum, al_sum = rf, aux_node_rf, aux_leaf_rf
        for off in (8, 4, 2, 1):
            r_sum = r_sum[:off] + r_sum[off:2 * off]
            an_sum = an_sum[:off] + an_sum[off:2 * off]
            al_sum = al_sum[:off] + al_sum[off:2 * off]
        y_par = r_sum[0] + b32
        err_par = (y_par.double() - (exact_mm + b_ex)).abs()
        bnd_par = compute_aux_rho_bound(an_sum[0], al_sum[0], y_par, meta_par)
        assert bnd_par is not None
        assert bool((err_par <= bnd_par).all()), (
            f"UNSOUND parallel aux bound on trial {trial}: max ratio "
            f"{(err_par / bnd_par.clamp(min=1e-30)).max().item()}"
        )

        # 2. Serial 512-step reduction + divide by 4.0
        s = torch.zeros(N, dtype=torch.float32)
        an = torch.zeros(N, dtype=torch.float32)
        al = torch.zeros(N, dtype=torch.float32)
        for k_i in range(K):
            p = x32[k_i] * W32[k_i]
            s = s + p
            an = an + s.abs()
            al = al + p.abs()
        y_ser = s / torch.tensor(4.0, dtype=torch.float32)
        err_ser = (y_ser.double() - (exact_mm / 4.0)).abs()
        bnd_ser = compute_aux_rho_bound(an, al, y_ser, meta_ser)
        assert bnd_ser is not None
        assert bool((err_ser <= bnd_ser).all()), (
            f"UNSOUND serial aux bound on trial {trial}: max ratio "
            f"{(err_ser / bnd_ser.clamp(min=1e-30)).max().item()}"
        )

    # Fail-closed on NaN / Inf
    bad = torch.tensor([float("nan")])
    ok = torch.tensor([1.0])
    assert compute_aux_rho_bound(bad, ok, ok, meta_par) is None
    assert compute_aux_rho_bound(ok, torch.tensor([float("inf")]), ok, meta_par) is None


def test_runtime_certifier_exact_reference_mlp_sound():
    """Verify RuntimeCertifier works with `reference='exact'` (fully divergent) on CPU/PyTorch."""
    torch.manual_seed(11)
    m = DeepReLUMLP().eval()
    x0 = (torch.rand(1, 10),)
    rt = RuntimeCertifier(m, m, x0, configure={"reference": "exact", "method": "backsub"})

    # Compare against exact float64 reference over 5 random samples
    for s in range(5):
        g = torch.Generator().manual_seed(100 + s)
        xs = (torch.rand(1, 10, generator=g),)
        res = rt.certify_sample(*xs, mode="tight", sync_cuda=False)
        with torch.no_grad():
            y_p2 = m(*xs)
            # Exact float64 evaluation of same weights
            m64 = DeepReLUMLP().eval().double()
            m64.load_state_dict({k: v.double() for k, v in m.state_dict().items()})
            y_ex = m64(xs[0].double())
        emp = float((y_p2.double() - y_ex).abs().max().item())
        assert torch.equal(res.output, y_p2)
        assert res.certified_bound >= emp, f"UNSOUND exact runtime cert: {res.certified_bound} < {emp}"
        assert res.certified_bound < 1e-3, f"Expected tight runtime bound, got {res.certified_bound}"


def _has_tvm_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import compilers
        compilers._import_tvm()
        return True
    except Exception:
        return False


class _TinyConvPoolFC(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 8, 3, padding=1)
        self.c2 = nn.Conv2d(8, 16, 3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 8)

    def forward(self, x):
        x = torch.relu(self.c1(x))
        x = torch.relu(self.c2(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


@pytest.mark.skipif(not _has_tvm_cuda(), reason="requires TVM + CUDA GPU")
def test_runtime_certifier_tvm_tiny_cnn_bitwise_and_sound():
    """End-to-end GPU test of TVM TIR+Relax kernel instrumentation and RuntimeCertifier
    on a fully-divergent CNN (`TVM opt-2 fallback` vs. `TVM opt-3 reduction`):
      1. Primary output is 100% bit-identical to uninstrumented TVM `p2`.
      2. Divergent reduction kernels (`mean`, `fused_matmul_add`) emit in-kernel aux outputs.
      3. Both `tight` and `fast` modes are 100% sound over 10 random inputs.
    """
    import compilers

    compilers.strict_fp32()
    torch.manual_seed(42)
    m = _TinyConvPoolFC().cuda().eval()
    x0 = (torch.rand(1, 3, 16, 16, device="cuda"),)

    p1 = compilers.compile_tvm(m, x0, schedule="fallback", opt_level=2)
    p2 = compilers.compile_tvm(m, x0, schedule="reduction", opt_level=3)

    rt = RuntimeCertifier(p1, p2, x0, configure={"method": "backsub"})
    assert rt.instrumented_p2 is not None
    assert len(rt.instrumented_p2.kernel_aux_specs) >= 2, (
        f"Expected >=2 instrumented TVM kernels (mean + matmul), got {rt.instrumented_p2.kernel_aux_specs}"
    )

    for s in range(10):
        g = torch.Generator(device="cuda").manual_seed(500 + s)
        xs = (torch.rand(1, 3, 16, 16, device="cuda", generator=g),)
        with torch.no_grad():
            y1 = p1(*xs)
            y2 = p2(*xs)
        emp = float((y2.double() - y1.double()).abs().max().item())

        for mode in ("tight", "fast"):
            res = rt.certify_sample(*xs, mode=mode)
            assert torch.equal(res.output, y2), f"Primary output drifted from uninstrumented p2 ({mode})"
            assert res.n_aux_kernels_used >= 2
            assert res.certified_bound >= emp, (
                f"UNSOUND TVM runtime cert ({mode}, sample {s}): {res.certified_bound} < {emp}"
            )
            assert res.certified_bound < 1e-3, (
                f"Expected tight runtime bound ({mode}), got {res.certified_bound}"
            )


class _WiderResBlockCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.c1 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.c2 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 16)
        with torch.no_grad():
            for mod in self.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.running_mean.uniform_(-0.5, 0.5)
                    mod.running_var.uniform_(0.5, 2.0)
                    mod.weight.uniform_(0.5, 1.5)
                    mod.bias.uniform_(-0.2, 0.2)

    def forward(self, x):
        h = self.stem(x)
        r = torch.relu(self.bn1(self.c1(h)))
        h = torch.relu(h + self.bn2(self.c2(r)))
        return self.fc(self.pool(h).flatten(1))


@pytest.mark.skipif(not _has_tvm_cuda(), reason="requires TVM + CUDA GPU")
def test_runtime_certifier_tvm_identical_prefix_skip_and_sound():
    """End-to-end GPU test of selective boundary tapping + identical-prefix skipping on a
    64-channel ResBlock CNN (`TVM opt-2 fallback` vs. `TVM opt-3 reduction`)."""
    import compilers

    compilers.strict_fp32()
    torch.manual_seed(99)
    m = _WiderResBlockCNN().cuda().eval()
    x0 = (torch.rand(1, 3, 16, 16, device="cuda"),)

    p1 = compilers.compile_tvm(m, x0, schedule="fallback", opt_level=2)
    p2 = compilers.compile_tvm(m, x0, schedule="reduction", opt_level=3)

    rt = RuntimeCertifier(p1, p2, x0, configure={"method": "backsub"})
    assert rt.instrumented_p2 is not None
    assert len(rt.plan.identical_units) > 0, f"Expected identical prefix units, got {rt.plan}"
    assert len(rt.plan.entry_tap_calls) > 0, f"Expected entry boundary taps, got {rt.plan}"
    assert len(rt.instrumented_p2.kernel_aux_specs) >= 2

    for s in range(5):
        g = torch.Generator(device="cuda").manual_seed(700 + s)
        xs = (torch.rand(1, 3, 16, 16, device="cuda", generator=g),)
        with torch.no_grad():
            y1 = p1(*xs)
            y2 = p2(*xs)
        emp = float((y2.double() - y1.double()).abs().max().item())

        for mode in ("tight", "fast"):
            res = rt.certify_sample(*xs, mode=mode)
            assert torch.equal(res.output, y2)
            assert res.n_identical_skipped == len(rt.plan.identical_units)
            assert res.n_aux_kernels_used >= 2
            assert res.certified_bound >= emp, (
                f"UNSOUND ResBlock runtime cert ({mode}, sample {s}): {res.certified_bound} < {emp}"
            )
            assert res.certified_bound < 5e-4, (
                f"Expected ultra-tight runtime bound ({mode}), got {res.certified_bound}"
            )
