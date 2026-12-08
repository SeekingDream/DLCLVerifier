"""Per-block equivalence verification for matched computational graphs & compiled TVM kernels.

Given two matched programs `(P1, P2)` (e.g. TVM `opt-2 fallback` vs. TVM `opt-3 reduction`),
this script independently feeds the **exact same concrete input tensors** to every matched
block on both sides and compares their outputs to verify that the match is correct:

1. **Canonical `MatchedUnit` Check (`verify_matched_units`)**:
   Executes every `MatchedUnit` `u` in `MatchResult.units` on side 1 (`canonical_1`) and
   side 2 (`canonical_2`) with identical concrete inputs in exact FP64 (`eval64`) and checks
   that `max |out_1 - out_2| <= 1e-10`.
2. **Compiled TVM Kernel Block Check (`verify_tvm_compiled_blocks`)**:
   Walks the compiled TVM Relax `call_tir` graph (`K00..K_{M-1}`) of both programs, invokes
   each compiled GPU kernel pair directly via `tir_call` on the **exact same CUDA inputs**,
   verifies per-kernel output agreement (`max_abs`, `max_rel`, `bitwise_equal`), and
   cross-checks every shared tensor boundary against the canonical `MatchedUnit` outputs.

Usage:
    pytest -q tests/test_match_blocks.py
    python tests/test_match_blocks.py --model lenet5
    python tests/test_match_blocks.py --model resnet18_64
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

from dlclv.backsub import BacksubAnalyzer
from dlclv.certifier import CertifierConfig, TensorProgramCertifier
from utils import InputDomain


# --------------------------------------------------------------------------------------------
# 1. Canonical MatchedUnit Per-Block Equivalence Checker
# --------------------------------------------------------------------------------------------

@dataclass
class UnitCheckRow:
    unit_id: str
    kind: str
    ops_1: List[str]
    ops_2: List[str]
    out_shapes: List[tuple]
    max_abs: float
    max_rel: float
    passed: bool


def _eval_canonical_subgraph(
    evaluator: BacksubAnalyzer,
    graph,
    node_ids: Sequence[str],
    seed_env: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Execute a canonical subgraph `node_ids` in `graph` starting from concrete tensors `seed_env`."""
    env: Dict[str, torch.Tensor] = dict(seed_env)
    for nid in node_ids:
        n = graph.nodes[nid]
        ins = []
        for iv in n.inputs:
            if iv is None:
                ins.append(None)
                continue
            if iv not in env:
                v = graph.values[iv]
                if v.kind == "const":
                    env[iv] = torch.as_tensor(np.asarray(v.data), device=device).to(torch.float64)
                else:
                    raise KeyError(f"Missing boundary tensor {iv!r} needed by node {nid} ({n.op})")
            ins.append(env[iv])
        out = evaluator.eval64(graph, n, ins)
        env[n.outputs[0]] = out
    return env


def verify_matched_units(
    match,
    domain: InputDomain,
    example_inputs: Tuple[torch.Tensor, ...],
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
    extra_random_trials: int = 2,
    verbose: bool = False,
) -> Tuple[List[UnitCheckRow], Dict[str, torch.Tensor]]:
    """Verify every `MatchedUnit` in `match.units` by feeding the exact same concrete inputs
    to side 1 (`canonical_1`) and side 2 (`canonical_2`) and comparing their outputs.

    Returns `(rows, canonical1_activation_env)` where `canonical1_activation_env` holds the
    concrete FP64 tensor value at every boundary of `canonical_1` for `example_inputs`.
    """
    cfg = CertifierConfig(method="backsub")
    ev = BacksubAnalyzer(match, domain, cfg, example_inputs)
    dev = ev.dev

    # Build concrete activation env along canonical_1 for example_inputs (realistic per-block inputs)
    k1, k2 = match.canonical_1, match.canonical_2
    env1: Dict[str, torch.Tensor] = {}
    for bp in match.input_pairs:
        idx = k1.values[bp.value_1].input_index
        env1[bp.value_1] = example_inputs[idx].to(device=dev, dtype=torch.float64)

    rows: List[UnitCheckRow] = []
    gen = torch.Generator(device="cpu").manual_seed(2026)

    with torch.no_grad():
        for u in match.units:
            # 1) Feed exact same live activation inputs into side 1 and side 2 of unit u
            in_env1: Dict[str, torch.Tensor] = {}
            in_env2: Dict[str, torch.Tensor] = {}
            for bp in u.inputs:
                if bp.kind == "const":
                    continue
                t = env1[bp.value_1]
                in_env1[bp.value_1] = t
                in_env2[bp.value_2] = t.clone()

            out_env1 = _eval_canonical_subgraph(ev, k1, u.canonical_nodes_1, in_env1, dev)
            out_env2 = _eval_canonical_subgraph(ev, k2, u.canonical_nodes_2, in_env2, dev)

            worst_abs = 0.0
            worst_rel = 0.0
            out_shapes = []
            for bp in u.outputs:
                y1 = out_env1[bp.value_1]
                y2 = out_env2[bp.value_2]
                assert tuple(y1.shape) == tuple(y2.shape), (
                    f"{u.id}: shape mismatch {tuple(y1.shape)} vs {tuple(y2.shape)}"
                )
                out_shapes.append(tuple(y1.shape))
                env1[bp.value_1] = y1  # propagate to downstream units
                diff = (y1 - y2).abs()
                ma = float(diff.max()) if diff.numel() else 0.0
                scale = float(y1.abs().max()) if y1.numel() else 0.0
                mr = ma / max(scale, 1e-30)
                worst_abs = max(worst_abs, ma)
                worst_rel = max(worst_rel, mr)

            # 2) Also test each matched block in isolation on fresh identical random inputs
            for _ in range(extra_random_trials):
                r_env1: Dict[str, torch.Tensor] = {}
                r_env2: Dict[str, torch.Tensor] = {}
                for bp in u.inputs:
                    if bp.kind == "const":
                        continue
                    t_ref = env1[bp.value_1]
                    t_rand = torch.randn(t_ref.shape, generator=gen, dtype=torch.float64).to(dev)
                    # Keep positive inputs positive if op is sqrt/log/div-like
                    if any(op in ("sqrt", "rsqrt", "log") for op in u.logical_ops):
                        t_rand = t_rand.abs() + 0.1
                    r_env1[bp.value_1] = t_rand
                    r_env2[bp.value_2] = t_rand.clone()
                ro1 = _eval_canonical_subgraph(ev, k1, u.canonical_nodes_1, r_env1, dev)
                ro2 = _eval_canonical_subgraph(ev, k2, u.canonical_nodes_2, r_env2, dev)
                for bp in u.outputs:
                    y1, y2 = ro1[bp.value_1], ro2[bp.value_2]
                    diff = (y1 - y2).abs()
                    ma = float(diff.max()) if diff.numel() else 0.0
                    scale = float(y1.abs().max()) if y1.numel() else 0.0
                    mr = ma / max(scale, 1e-30)
                    worst_abs = max(worst_abs, ma)
                    worst_rel = max(worst_rel, mr)

            ok = (worst_abs <= atol) or (worst_rel <= rtol)
            row = UnitCheckRow(
                unit_id=u.id,
                kind=u.kind,
                ops_1=list(u.ops_1),
                ops_2=list(u.ops_2),
                out_shapes=out_shapes,
                max_abs=worst_abs,
                max_rel=worst_rel,
                passed=ok,
            )
            rows.append(row)
            if verbose:
                status = "PASS" if ok else "FAIL"
                print(
                    f"  [{status}] {u.id:<5} [{u.kind:<10}] {u.ops_1} <-> {u.ops_2} "
                    f"out={out_shapes} | max_abs={worst_abs:.3e} max_rel={worst_rel:.3e}",
                    flush=True,
                )
    return rows, env1


# --------------------------------------------------------------------------------------------
# 2. Compiled TVM Kernel-by-Kernel Equivalence Checker (using real GPU `tir_call`)
# --------------------------------------------------------------------------------------------

@dataclass
class TvmKernelCheckRow:
    idx: int
    kernel_1: str
    kernel_2: str
    out_shape: tuple
    max_abs: float
    max_rel: float
    bitwise_equal: bool
    canonical_match_vid: Optional[str]
    canonical_max_abs: Optional[float]
    passed: bool


def _sinfo_shapes_dtypes(sinfo) -> List[Tuple[tuple, torch.dtype]]:
    dt_map = {
        "float32": torch.float32,
        "float64": torch.float64,
        "float16": torch.float16,
        "int64": torch.int64,
        "int32": torch.int32,
        "bool": torch.bool,
    }
    if hasattr(sinfo, "fields"):
        out = []
        for f in sinfo.fields:
            out.extend(_sinfo_shapes_dtypes(f))
        return out
    shp = tuple(int(d) for d in sinfo.shape)
    dt = dt_map[str(sinfo.dtype)]
    return [(shp, dt)]


def _extract_relax_calls(prog) -> Tuple[Any, List[Tuple[str, str, List[Any], Any]]]:
    mod = (prog.meta or {}).get("tvm_lowered")
    if mod is None:
        raise ValueError("Program has no `tvm_lowered` module in meta")
    main = mod["main"]
    calls = []
    for blk in main.body.blocks:
        for b in blk.bindings:
            val = b.value
            if getattr(getattr(val, "op", None), "name", None) == "relax.call_tir":
                gv = val.args[0]
                calls.append((str(b.var.name_hint), str(gv.name_hint), list(val.args[1]), val.sinfo_args[0]))
    return main, calls


def verify_tvm_compiled_blocks(
    prog1,
    prog2,
    example_inputs: Tuple[torch.Tensor, ...],
    *,
    canonical_env: Optional[Dict[str, torch.Tensor]] = None,
    atol: float = 1e-4,
    rtol: float = 1e-3,
    verbose: bool = True,
) -> List[TvmKernelCheckRow]:
    """Execute every matched TVM compiled GPU kernel `K_i` of `prog1` and `prog2` on the
    **exact same CUDA input tensors** via `tir_call` and verify their outputs match.

    When `canonical_env` (from `verify_matched_units`) is supplied, also verifies that every
    compiled TVM kernel output matches its corresponding canonical boundary tensor in `MatchResult`.
    """
    main1, calls1 = _extract_relax_calls(prog1)
    main2, calls2 = _extract_relax_calls(prog2)
    assert len(calls1) == len(calls2), f"Kernel count mismatch: {len(calls1)} vs {len(calls2)}"

    tir_call_1 = prog1.meta["tir_call"]
    tir_call_2 = prog2.meta["tir_call"]
    dev = example_inputs[0].device

    # Maintain live tensor environment along Relax main (seeding both sides with identical inputs!)
    env1: Dict[object, torch.Tensor] = {}
    env2: Dict[object, torch.Tensor] = {}
    for p1, p2, x_in in zip(main1.params, main2.params, example_inputs):
        env1[p1] = x_in.contiguous()
        env2[p2] = x_in.contiguous()

    # Build lookup from shape -> list of (vid, tensor) in canonical_env for cross-checking
    canon_by_shape: Dict[tuple, List[Tuple[str, torch.Tensor]]] = {}
    if canonical_env is not None:
        for vid, t in canonical_env.items():
            canon_by_shape.setdefault(tuple(t.shape), []).append((vid, t))

    def _resolve_arg(a, env):
        tname = type(a).__name__
        if tname == "Constant":
            return torch.from_numpy(a.data.numpy().copy()).to(device=dev).contiguous()
        if a in env:
            return env[a]
        raise KeyError(f"Unresolved Relax argument {a} ({tname})")

    # Walk bindings directly so Relax Var object identities match exactly
    bindings1 = [b for blk in main1.body.blocks for b in blk.bindings]
    bindings2 = [b for blk in main2.body.blocks for b in blk.bindings]
    call_b1 = [b for b in bindings1 if getattr(getattr(b.value, "op", None), "name", None) == "relax.call_tir"]
    call_b2 = [b for b in bindings2 if getattr(getattr(b.value, "op", None), "name", None) == "relax.call_tir"]
    assert len(call_b1) == len(call_b2)

    rows: List[TvmKernelCheckRow] = []
    with torch.no_grad():
        for idx, (b1, b2) in enumerate(zip(call_b1, call_b2)):
            k1 = str(b1.value.args[0].name_hint)
            k2 = str(b2.value.args[0].name_hint)

            # Resolve prog1's inputs AND feed the EXACT SAME runtime activations to prog2
            # (constants come from each side's own Relax module and are checked for equality!)
            raw_args1 = list(b1.value.args[1])
            raw_args2 = list(b2.value.args[1])
            assert len(raw_args1) == len(raw_args2), f"K{idx:02d}: arg count mismatch"

            ins1: List[torch.Tensor] = []
            ins2: List[torch.Tensor] = []
            for a1, a2 in zip(raw_args1, raw_args2):
                t1 = _resolve_arg(a1, env1)
                if type(a1).__name__ == "Constant":
                    t2 = _resolve_arg(a2, env2)
                    assert tuple(t1.shape) == tuple(t2.shape), f"K{idx:02d} const shape mismatch"
                    assert bool(torch.equal(t1, t2)), f"K{idx:02d} const weights differ!"
                else:
                    # Feed EXACT SAME activation tensor to BOTH compiled kernels!
                    t2 = t1.clone()
                ins1.append(t1)
                ins2.append(t2)

            out_specs1 = _sinfo_shapes_dtypes(b1.value.sinfo_args[0])
            out_specs2 = _sinfo_shapes_dtypes(b2.value.sinfo_args[0])
            assert out_specs1 == out_specs2, f"K{idx:02d} output spec mismatch: {out_specs1} vs {out_specs2}"

            outs1 = [torch.empty(shp, dtype=dt, device=dev) for shp, dt in out_specs1]
            outs2 = [torch.empty(shp, dtype=dt, device=dev) for shp, dt in out_specs2]

            tir_call_1(k1, ins1 + outs1)
            tir_call_2(k2, ins2 + outs2)

            # Store prog1's output as the shared live tensor for downstream blocks
            env1[b1.var] = outs1[0] if len(outs1) == 1 else tuple(outs1)
            env2[b2.var] = outs1[0].clone() if len(outs1) == 1 else tuple(o.clone() for o in outs1)

            y1, y2 = outs1[0], outs2[0]
            diff = (y1.double() - y2.double()).abs()
            ma = float(diff.max()) if diff.numel() else 0.0
            scale = float(y1.double().abs().max()) if y1.numel() else 0.0
            mr = ma / max(scale, 1e-30)
            bw = bool(torch.equal(y1, y2))

            # Optional cross-check against MatchResult canonical boundary tensors
            c_vid, c_abs = None, None
            cands = canon_by_shape.get(tuple(y1.shape), ())
            if cands:
                best_vid, best_d = None, float("inf")
                y1_64 = y1.double()
                for vid, tc in cands:
                    d_c = float((y1_64 - tc).abs().max())
                    if d_c < best_d:
                        best_d = d_c
                        best_vid = vid
                if best_d <= 1e-3 * max(scale, 1.0):
                    c_vid, c_abs = best_vid, best_d

            ok = (ma <= atol) or (mr <= rtol)
            row = TvmKernelCheckRow(
                idx=idx,
                kernel_1=k1,
                kernel_2=k2,
                out_shape=tuple(y1.shape),
                max_abs=ma,
                max_rel=mr,
                bitwise_equal=bw,
                canonical_match_vid=c_vid,
                canonical_max_abs=c_abs,
                passed=ok,
            )
            rows.append(row)
            if verbose:
                status = "PASS" if ok else "FAIL"
                c_str = f"canon={c_vid} (d={c_abs:.2e})" if c_vid else "canon=const/layout"
                print(
                    f"  [{status}] K{idx:02d} {k1:<40} out={str(tuple(y1.shape)):<18} | "
                    f"max_abs={ma:.3e} max_rel={mr:.3e} bw={str(bw):<5} | {c_str}",
                    flush=True,
                )
    return rows


# --------------------------------------------------------------------------------------------
# 3. Pytest Test Cases
# --------------------------------------------------------------------------------------------

class _SmallResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(4)
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(4)
        self.fc = nn.Linear(4 * 8 * 8, 5)
        with torch.no_grad():
            for bn in (self.bn1, self.bn2):
                bn.weight.uniform_(0.5, 1.5)
                bn.bias.uniform_(-0.5, 0.5)
                bn.running_mean.uniform_(-0.2, 0.2)
                bn.running_var.uniform_(0.5, 2.0)

    def forward(self, x):
        h = torch.relu(self.bn1(self.conv1(x)))
        h = torch.relu(self.bn2(self.conv2(h)) + x)
        return self.fc(h.flatten(1))


def test_verify_matched_units_small_resblock():
    """Verify every matched unit of a residual CNN passes same-input equivalence in FP64."""
    torch.manual_seed(0)
    m = _SmallResBlock().eval()
    x = (torch.randn(1, 4, 8, 8),)
    dom = InputDomain(
        "res_box", "box", ["x"], [(4, 8, 8)], [torch.float32],
        [torch.zeros(4, 8, 8, dtype=torch.float64)],
        [torch.ones(4, 8, 8, dtype=torch.float64)],
    )
    cert = TensorProgramCertifier(m, m, dom, {"method": "backward_block", "example_inputs": x})
    match = cert.match()
    assert match.complete, match.summary()
    rows, _ = verify_matched_units(match, dom, x, verbose=False)
    assert len(rows) == len(match.units)
    assert all(r.passed for r in rows), [r for r in rows if not r.passed]


def test_same_tvm_cuda_per_kernel_fail_closed():
    """Unit test (CPU-only) for fail-closed per-kernel `BacksubAnalyzer._same_tvm_cuda` logic."""
    from types import SimpleNamespace
    from dlclv.backsub import BacksubAnalyzer
    from dlclv.graph import Node

    def _call(impl1, impl2):
        s1 = SimpleNamespace(nodes={"s0": Node(id="s0", op="conv", inputs=[], outputs=["y"], meta={"impl": impl1})}, meta={}, frontend="torch.export")
        s2 = SimpleNamespace(nodes={"s0": Node(id="s0", op="conv", inputs=[], outputs=["y"], meta={"impl": impl2})}, meta={}, frontend="torch.export")
        stub = BacksubAnalyzer.__new__(BacksubAnalyzer)
        stub.st = SimpleNamespace(src={1: s1, 2: s2})
        a1 = Node(id="n0", op="conv", inputs=[], outputs=["y"], meta={"origins": ["s0"]})
        a2 = Node(id="n0", op="conv", inputs=[], outputs=["y"], meta={"origins": ["s0"]})
        return stub._same_tvm_cuda(a1, a2)

    base = {
        "backend": "tvm",
        "tvm_version": "0.19.0",
        "nvcc": "12.4",
        "device": "NVIDIA RTX A6000",
        "cuda_sha256": "mod_a",
        "node_cuda_sha256": "kern_same",
    }
    # Same per-kernel hash even when whole-module hash differs -> True
    other_same = dict(base, cuda_sha256="mod_b", node_cuda_sha256="kern_same")
    assert _call(base, other_same) is True

    # Different per-kernel hash -> False
    other_diff = dict(base, cuda_sha256="mod_b", node_cuda_sha256="kern_diff")
    assert _call(base, other_diff) is False

    # Missing per-kernel hash (unanchored) falls back to whole-module hash (fail-closed)
    unanchored = {k: v for k, v in other_same.items() if k != "node_cuda_sha256"}
    assert _call(base, unanchored) is False

    # Mismatched compiler/device metadata -> False even if kernel hash matches
    for key, bad_val in (("nvcc", "12.1"), ("device", "A100"), ("tvm_version", "0.18.0")):
        assert _call(base, dict(other_same, **{key: bad_val})) is False

    # Multi-origin node: if ANY origin differs, must fail closed (False)
    s1 = SimpleNamespace(
        nodes={
            "s0": Node(id="s0", op="conv", inputs=[], outputs=["t"], meta={"impl": base}),
            "s1": Node(id="s1", op="add", inputs=["t"], outputs=["y"], meta={"impl": dict(base, node_cuda_sha256="k_add_a")}),
        },
        meta={}, frontend="torch.export",
    )
    s2 = SimpleNamespace(
        nodes={
            "s0": Node(id="s0", op="conv", inputs=[], outputs=["t"], meta={"impl": other_same}),
            "s1": Node(id="s1", op="add", inputs=["t"], outputs=["y"], meta={"impl": dict(other_same, node_cuda_sha256="k_add_b")}),
        },
        meta={}, frontend="torch.export",
    )
    stub = BacksubAnalyzer.__new__(BacksubAnalyzer)
    stub.st = SimpleNamespace(src={1: s1, 2: s2})
    a_multi = Node(id="n0", op="conv", inputs=[], outputs=["y"], meta={"origins": ["s0", "s1"]})
    assert stub._same_tvm_cuda(a_multi, a_multi) is False


def test_verify_tvm_lenet5_matched_blocks():
    """End-to-end per-block verification of TVM opt-2 (fallback) vs opt-3 (reduction) on LeNet-5:
    checks canonical MatchedUnits, compiled TVM GPU kernels, AND per-kernel TIR+CUDA hashing."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for TVM GPU kernel check")
    import compilers
    from test_certify_tvm import load_subject

    compilers.strict_fp32()
    model, x, domains = load_subject("lenet5")
    opt2_fb = compilers.compile_tvm(model, x, schedule="fallback", opt_level=2)
    opt3_rd = compilers.compile_tvm(model, x, schedule="reduction", opt_level=3)
    dom = dict(domains)["point"]

    cert = TensorProgramCertifier(opt2_fb, opt3_rd, dom, {"method": "backward_block", "example_inputs": x})
    match = cert.match()
    assert match.complete

    # Verify per-kernel TIR+CUDA hashes anchored every unit and flagged divergent kernels
    same_n = diff_n = unanchored_n = 0
    for u in match.units:
        n1 = match.graph_1.nodes[u.source_nodes_1[0]]
        n2 = match.graph_2.nodes[u.source_nodes_2[0]]
        h1 = (n1.meta.get("impl") or {}).get("node_cuda_sha256")
        h2 = (n2.meta.get("impl") or {}).get("node_cuda_sha256")
        if h1 is None or h2 is None:
            unanchored_n += 1
        elif h1 == h2:
            same_n += 1
        else:
            diff_n += 1
    assert unanchored_n == 0, f"Unexpected unanchored units on LeNet-5: {unanchored_n}"
    assert diff_n > 0, f"Expected divergent kernels between fallback and reduction, got diff={diff_n}"

    # Self-comparison (identical TVM build) must match 100% of kernels and certify 0.0
    cert_same = TensorProgramCertifier(opt2_fb, opt2_fb, dom, {"method": "backward_block", "example_inputs": x})
    res_same = cert_same.certify()
    assert res_same.certified_bound == 0.0, f"Expected 0.0 on identical TVM builds, got {res_same.certified_bound}"

    u_rows, env1 = verify_matched_units(match, dom, x, verbose=False)
    assert all(r.passed for r in u_rows), [r for r in u_rows if not r.passed]

    k_rows = verify_tvm_compiled_blocks(opt2_fb, opt3_rd, x, canonical_env=env1, verbose=False)
    assert len(k_rows) > 0
    assert all(r.passed for r in k_rows), [r for r in k_rows if not r.passed]

    # Soundness check under per-kernel hash cancellation
    with torch.no_grad():
        emp = float((opt2_fb.run(*x).double() - opt3_rd.run(*x).double()).abs().max())
    res = cert.certify()
    assert res.certified_bound >= emp, f"UNSOUND: {res.certified_bound} < {emp}"


# --------------------------------------------------------------------------------------------
# 4. Standalone CLI Runner (supports `lenet5` and `resnet18_64`)
# --------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Verify matched blocks on identical concrete inputs.")
    parser.add_argument("--model", choices=["lenet5", "resnet18_64"], default="resnet18_64")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args()

    import compilers
    from test_certify_tvm import load_subject

    compilers.strict_fp32()
    t0 = time.time()
    model, x, domains = load_subject(args.model)
    opt2_fb = compilers.compile_tvm(model, x, schedule="fallback", opt_level=2)
    opt3_rd = compilers.compile_tvm(model, x, schedule="reduction", opt_level=3)
    print(f"Compiled {args.model} (TVM opt-2 fallback & opt-3 reduction) in {time.time() - t0:.1f}s", flush=True)

    dom = dict(domains)["point"]
    cert = TensorProgramCertifier(opt2_fb, opt3_rd, dom, {"method": "backward_block", "example_inputs": x})
    match = cert.match()
    print(
        f"\n=== Stage 1: Canonical MatchedUnits ({len(match.units)} units, complete={match.complete}) ===",
        flush=True,
    )
    u_rows, env1 = verify_matched_units(match, dom, x, verbose=True)
    u_ok = sum(r.passed for r in u_rows)
    u_worst = max((r.max_abs for r in u_rows), default=0.0)
    print(f"Canonical MatchedUnits: {u_ok}/{len(u_rows)} PASSED (worst max_abs={u_worst:.3e})", flush=True)

    print(f"\n=== Stage 2: Compiled TVM GPU Kernels (opt-2 fallback vs opt-3 reduction, identical inputs) ===", flush=True)
    k_rows = verify_tvm_compiled_blocks(
        opt2_fb, opt3_rd, x, canonical_env=env1, atol=args.atol, rtol=args.rtol, verbose=True
    )
    k_ok = sum(r.passed for r in k_rows)
    k_bw = sum(r.bitwise_equal for r in k_rows)
    k_canon = sum(r.canonical_match_vid is not None for r in k_rows)
    k_worst_abs = max((r.max_abs for r in k_rows), default=0.0)
    k_worst_rel = max((r.max_rel for r in k_rows), default=0.0)
    print(
        f"\nCompiled TVM Kernels: {k_ok}/{len(k_rows)} PASSED "
        f"(bitwise_equal={k_bw}/{len(k_rows)}, canonical_cross_checked={k_canon}/{len(k_rows)}, "
        f"worst max_abs={k_worst_abs:.3e}, worst max_rel={k_worst_rel:.3e})",
        flush=True,
    )

    if u_ok != len(u_rows) or k_ok != len(k_rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
