"""Is torch.compile (TorchInductor) output bitwise reconstructable?

For each subject (a reduction or a skinny matmul at fixed shape, FP32, TF32 off) the study asks:

  S1 deterministic   repeated calls and misaligned-pointer calls give identical bits
  S2 order revealed  FPRev masked probes rebuild a summation tree (no RevealError)
  S3 replayable      an exact IEEE emulator of that tree reproduces the kernel bit for bit on
                     random and adversarial inputs, on sampled rows (data independence check)
  S4 static evidence the generated Triton / extern call is captured and summarised
  S5 vs eager        is the compiled tree the eager tree, and how often do the bits agree
  S6 stable          (subprocess mode) fresh process + fresh cache dir gives the same kernel
                     source, chosen launch config and output bits

Usage (from code_repo, PYTHONPATH=src):
  python pilot/inductor_study.py run  --out results/inductor_study
  python pilot/inductor_study.py fingerprint --case sum_last:1024:64:default --cache-dir DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

CASES = []
for K in (127, 128, 1024, 4097):
    for R in (1, 64, 4096):
        CASES.append(("sum_last", K, R, "default"))
    CASES.append(("sum_dim0", K, 64, "default"))
    CASES.append(("sum_dim0", K, 1024, "default"))
    CASES.append(("sum_last", K, 64, "autotune"))
    CASES.append(("mm", K, 64, "default"))          # Inductor default: extern aten.mm (cuBLAS)
    CASES.append(("mm_triton", K, 64, "autotune"))  # Inductor Triton GEMM template forced
FINGERPRINT_CASES = [c for c in CASES if c[1] in (1024, 4097) and c[2] == 64]
N_OUT = 32
PROBE_BUDGET_S = 240.0


def case_id(c):
    return f"{c[0]}:{c[1]}:{c[2]}:{c[3]}"


def parse_case(s):
    k, K, R, m = s.split(":")
    return (k, int(K), int(R), m)


# ---------------------------------------------------------------------------------------------
# Subject construction
# ---------------------------------------------------------------------------------------------

def build(case, compiled=True):
    """Return call(X[R,K] numpy float32) -> numpy float32 [R], plus a handle for code capture."""
    import torch
    import torch._inductor.config as icfg
    kind, K, R, mode = case
    dev = "cuda"
    W = torch.ones((K, N_OUT), dtype=torch.float32, device=dev)

    if kind == "sum_last":
        fn = lambda x, W: x.sum(-1)
    elif kind == "sum_dim0":
        fn = lambda x, W: x.sum(0)
    elif kind in ("mm", "mm_triton"):
        fn = lambda x, W: torch.mm(x, W)[:, 0]
    else:
        raise ValueError(kind)

    cfg = {"fx_graph_cache": False}
    if kind == "mm_triton":
        cfg["max_autotune_gemm_backends"] = "TRITON"
        cfg["max_autotune_gemm"] = True
    if compiled:
        cf = torch.compile(fn, dynamic=False,
                           mode="max-autotune-no-cudagraphs" if mode == "autotune" else None)
    else:
        cf = fn

    def lay(X):
        t = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32), device=dev)
        return t.T.contiguous() if kind == "sum_dim0" else t

    def call(X):
        with torch._inductor.config.patch(cfg):
            y = cf(lay(X), W)
        return y.detach().float().cpu().numpy()

    def call_tensor(t):                      # for the alignment test; t is [R,K] (or [K,R])
        with torch._inductor.config.patch(cfg):
            return cf(t, W).detach().float().cpu().numpy()

    def with_code(X):
        from torch._inductor.utils import run_and_get_code
        with torch._inductor.config.patch(cfg):
            _, codes = run_and_get_code(cf, lay(X), W)
        return codes

    call.tensor = call_tensor
    call.with_code = with_code
    call.lay = lay
    call.cfg = cfg
    return call


# ---------------------------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------------------------

def reveal(call, K, R, M, budget_s):
    from dlclv.fprev import reveal_order_batched, RevealError
    t0 = time.time()
    state = {"calls": 0}

    def lca_sizes(pairs):
        out = []
        for s in range(0, len(pairs), R):
            chunk = pairs[s:s + R]
            if time.time() - t0 > budget_s:
                raise RevealError(f"probe budget {budget_s}s exceeded")
            X = np.ones((R, K), np.float32)
            rows = np.arange(len(chunk))
            I = np.array([p[0] for p in chunk])
            J = np.array([p[1] for p in chunk])
            X[rows, I] = M
            X[rows, J] = -M
            y = call(X)
            state["calls"] += 1
            for c in range(len(chunk)):
                l = K - float(y[c])
                if not l.is_integer():
                    raise RevealError(f"kernel returned {y[c]} for a masked pair: not a fixed "
                                      "summation tree over these inputs")
                out.append(int(l))
        return out

    tree = reveal_order_batched(lca_sizes, K)
    return tree, state["calls"], time.time() - t0


def tree_signature(tree):
    """Set of leaf-set bitmasks of internal nodes: equal iff the trees are the same (shape-wise)."""
    total = tree.n_total
    mask = {i: 1 << i for i in range(total)}
    sig = set()
    for k, ch in enumerate(tree.children):
        m = 0
        for c in ch:
            m |= mask[c]
        mask[total + k] = m
        sig.add(m)
    return frozenset(sig)


def replay_check(call, tree, K, R, seed=0, rows_checked=12):
    """Emulate the tree exactly and compare bits against the kernel on adversarial inputs."""
    from dlclv.fprev import emulate, adversarial_inputs
    rng = np.random.default_rng(seed)
    X = np.stack(adversarial_inputs(K, R, rng, "float32")) if R <= 4096 else None
    y = call(X)
    sel = sorted(set(list(range(min(10, R))) + [R // 2, R - 1]))[:rows_checked]
    bad = []
    for r in sel:
        got = np.float64(np.float32(y[r]))
        want = emulate(tree, X[r], "float32")
        if not (got == want or (np.isnan(got) and np.isnan(want))):
            bad.append({"row": int(r), "kind": int(r % 5), "got": float(got), "want": float(want)})
    return {"rows_checked": len(sel), "mismatches": bad}


def eager_agreement(call_c, call_e, K, R, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    X = rng.standard_normal((R, K)).astype(np.float32)
    out["random_rows_bitequal"] = float(np.mean(call_c(X).view(np.uint32) == call_e(X).view(np.uint32)))
    from dlclv.fprev import adversarial_inputs
    Xa = np.stack(adversarial_inputs(K, R, rng, "float32"))
    out["adversarial_rows_bitequal"] = float(
        np.mean(call_c(Xa).view(np.uint32) == call_e(Xa).view(np.uint32)))
    return out


def determinism(call, K, R, runs=20, seed=2):
    import torch
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((R, K)).astype(np.float32)
    hashes = {call(X).tobytes() for _ in range(runs)}
    res = {"repeat_runs": runs, "distinct_outputs": len(hashes)}
    # misaligned base pointer: same values, storage shifted by one element
    try:
        t0 = call.lay(X)
        flat = t0.reshape(-1)
        base = torch.empty(flat.numel() + 8, dtype=torch.float32, device="cuda")
        base[1:flat.numel() + 1] = flat
        t1 = base[1:flat.numel() + 1].view(t0.shape)
        res["misaligned_bitequal"] = bool(call.tensor(t0).tobytes() == call.tensor(t1).tobytes())
    except Exception as e:  # noqa: BLE001
        res["misaligned_error"] = repr(e)[:200]
    return res


# ---------------------------------------------------------------------------------------------
# Static evidence
# ---------------------------------------------------------------------------------------------

TRITON_BLOCK = re.compile(r"async_compile\.triton\('([^']+)', '''(.*?)''', device_str", re.S)


def kernel_sources(codes):
    out = {}
    for code in codes:
        for name, src in TRITON_BLOCK.findall(code):
            out[name] = src
    return out


def summarize_code(codes):
    srcs = kernel_sources(codes)
    joined = "\n".join(codes)
    info = {
        "n_triton_kernels": len(srcs),
        "kernel_names": sorted(srcs),
        "extern_mm": bool(re.search(r"extern_kernels\.(mm|addmm|bmm)", joined)),
        "persistent_reduction": any("persistent_reduction" in s for s in srcs.values()),
        "looped_reduction": any(re.search(r"for roffset in range", s) for s in srcs.values()),
        "tl_sum": any("tl.sum" in s for s in srcs.values()),
        "triton_helpers_reduce": any(re.search(r"triton_helpers\.\w*(sum|reduce|promote)", s)
                                     for s in srcs.values()),
        "tl_dot": any("tl.dot" in s for s in srcs.values()),
        "uses_libdevice_or_tl_math": any(("libdevice" in s or "tl_math" in s) for s in srcs.values()),
        "splits_reduction": sum(1 for n in srcs if "red_fused" in n or "per_fused" in n) > 1,
    }
    info["source_sha256"] = hashlib.sha256(
        "\n".join(srcs[k] for k in sorted(srcs)).encode()).hexdigest()[:16]
    return info, srcs


def chosen_launch_configs():
    """Launch configs Inductor settled on (CachingAutotuner instances alive after the run)."""
    import gc
    try:
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    except Exception:  # noqa: BLE001
        return []
    res = []
    for o in gc.get_objects():
        try:
            if isinstance(o, CachingAutotuner) and o.launchers:
                cfg = o.launchers[0].config
                res.append({"kernel": getattr(o.fn, "__name__", "?"),
                            "kwargs": {k: v for k, v in cfg.kwargs.items()},
                            "num_warps": cfg.num_warps, "num_stages": cfg.num_stages})
        except Exception:  # noqa: BLE001
            pass
    return sorted(res, key=lambda d: d["kernel"])


# ---------------------------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------------------------

def pinned():
    import torch
    import triton
    return {"torch": torch.__version__, "triton": triton.__version__,
            "gpu": torch.cuda.get_device_name(0), "cuda": str(torch.version.cuda),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32}


def run_case(case, outdir):
    import torch
    from dlclv.fprev import RevealError, tree_depth
    from dlclv.fpmodel import FORMATS
    from dlclv.fprev import mask_value
    kind, K, R, mode = case
    rec = {"case": case_id(case), "kind": kind, "K": K, "R": R, "mode": mode}
    torch._dynamo.reset()
    M = mask_value(FORMATS["float32"], K + 1)
    try:
        call = build(case, compiled=True)
        eager = build(case, compiled=False)
        X0 = np.random.default_rng(0).standard_normal((R, K)).astype(np.float32)
        codes = call.with_code(X0)
        info, srcs = summarize_code(codes)
        info["launch_configs"] = chosen_launch_configs()
        rec["static"] = info
        os.makedirs(os.path.join(outdir, "code"), exist_ok=True)
        with open(os.path.join(outdir, "code", case_id(case).replace(":", "_") + ".py"), "w") as f:
            f.write("\n\n# ==== next module ====\n\n".join(codes))
    except Exception as e:  # noqa: BLE001
        rec["outcome"] = "infrastructure_failure"
        rec["error"] = repr(e)[:400]
        return rec

    rec["determinism"] = determinism(call, K, R)
    try:
        tree, ncalls, secs = reveal(call, K, R, M, PROBE_BUDGET_S)
        rec["tree"] = {"depth": tree_depth(tree), "internal_nodes": len(tree.children),
                       "multiterm": bool(tree.multiterm), "probe_calls": ncalls, "secs": round(secs, 1),
                       "zero_leaves": tree.n_zero}
        rec["tree"]["max_fanin"] = max((len(c) for c in tree.children), default=0)
        if tree.multiterm:
            rec["outcome"] = "unsupported_multiterm"
        else:
            rep = replay_check(call, tree, K, R)
            rec["replay"] = rep
            rec["outcome"] = "reconstructed" if not rep["mismatches"] else "tree_not_replayable"
        try:
            etree, _, _ = reveal(eager, K, R, M, PROBE_BUDGET_S)
            rec["eager_same_tree"] = bool(tree_signature(tree) == tree_signature(etree))
        except Exception as e:  # noqa: BLE001
            rec["eager_tree_error"] = repr(e)[:200]
    except RevealError as e:
        rec["outcome"] = "order_not_revealed"
        rec["error"] = str(e)[:300]
    rec["vs_eager"] = eager_agreement(call, eager, K, R)
    return rec


def fingerprint(case, cache_dir):
    import torch
    torch._dynamo.reset()
    call = build(case, compiled=True)
    kind, K, R, mode = case
    X = np.random.default_rng(7).standard_normal((R, K)).astype(np.float32)
    codes = call.with_code(X)
    info, _ = summarize_code(codes)
    y = call(X)
    print(json.dumps({"case": case_id(case), "out_sha": hashlib.sha256(y.tobytes()).hexdigest()[:16],
                      "src_sha": info["source_sha256"], "launch": chosen_launch_configs(),
                      "extern_mm": info["extern_mm"]}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", default="results/inductor_study")
    r.add_argument("--only", default="")
    r.add_argument("--no-stability", action="store_true")
    f = sub.add_parser("fingerprint")
    f.add_argument("--case", required=True)
    f.add_argument("--cache-dir", default="")
    a = ap.parse_args()

    if a.cmd == "fingerprint":
        fingerprint(parse_case(a.case), a.cache_dir)
        return

    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    meta = pinned()
    print(json.dumps(meta))
    path = os.path.join(a.out, "results.jsonl")
    cases = [c for c in CASES if a.only in case_id(c)]
    with open(path, "a") as fh:
        fh.write(json.dumps({"meta": meta}) + "\n")
        for c in cases:
            t0 = time.time()
            rec = run_case(c, a.out)
            rec["wall_s"] = round(time.time() - t0, 1)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"{rec['case']:28s} {rec.get('outcome'):24s} "
                  f"depth={rec.get('tree', {}).get('depth')} same_as_eager={rec.get('eager_same_tree')} "
                  f"det={rec.get('determinism', {}).get('distinct_outputs')} {rec['wall_s']}s", flush=True)

        if not a.no_stability:
            for c in [c for c in FINGERPRINT_CASES if a.only in case_id(c)]:
                fps = []
                for _ in range(3):
                    with tempfile.TemporaryDirectory() as d:
                        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=d, TRITON_CACHE_DIR=d + "/triton")
                        p = subprocess.run([sys.executable, __file__, "fingerprint", "--case", case_id(c)],
                                           capture_output=True, text=True, env=env)
                        line = [l for l in p.stdout.splitlines() if l.startswith("{")]
                        fps.append(json.loads(line[-1]) if line else {"error": p.stderr[-300:]})
                stable = len({(x.get("out_sha"), x.get("src_sha"), json.dumps(x.get("launch"))) for x in fps}) == 1
                rec = {"stability": case_id(c), "stable_across_fresh_processes": stable, "runs": fps}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"STABILITY {case_id(c):28s} stable={stable}", flush=True)


if __name__ == "__main__":
    main()
