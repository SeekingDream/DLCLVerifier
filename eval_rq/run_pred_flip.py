"""Per-Logit Top-1 Prediction-Flip Invariance Evaluation across all Compiler Models & Settings.

Evaluates for each classification / next-token-prediction model and compiler optimization
setting whether a top-1 argmax prediction flip between `P1` and `P2` is provably impossible:
  1. Per-logit sound condition:  min_{c != c*} ((y[c*] - y[c]) - (b[c*] + b[c])) > 0
  2. Uniform L_inf sound cond.:  (y_(1) - y_(2)) > 2 * max_c b[c]
  3. Single-bound margin check:  (y_(1) - y_(2)) > max_c b[c]
  4. Empirical observed flips:   argmax(P1(x)) != argmax(P2(x))
  5. Per-logit soundness audit:  max_c (|P1(x)_c - P2(x)_c| - b[c]) <= 0  (must have 0 violations!)

Runs in parallel across multiple GPUs (`--gpus 0,1,2,3,4,5,6,7`) and writes
`eval_rq/Prediction_Flip.csv`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import compilers  # noqa: E402
import utils  # noqa: E402
from dlclv.fast_cert import certify_prediction_invariance  # noqa: E402
from dlclv.runtime_cert import RuntimeCertifier  # noqa: E402
from eval_rq.cache import DEFAULT_CACHE_DIR  # noqa: E402
from eval_rq.checkpoint import EVAL_DIR  # noqa: E402
from eval_rq.models_suite import (  # noqa: E402
    COMPILER_MODELS,
    COMPILER_SETTINGS,
    MODEL_SPECS_BY_ID,
    SETTINGS_BY_ID,
    certifier_config_for_setting,
    compile_pair_for_setting,
    load_compiler_model_and_domain,
)

CKPT_DIR = os.path.join(EVAL_DIR, "checkpoints", "pred_flip")
OUT_CSV = os.path.join(EVAL_DIR, "Prediction_Flip.csv")

COLUMNS = [
    "setting_id",
    "setting_label",
    "model_id",
    "model_name",
    "category",
    "cert_mode",
    "num_samples",
    "num_classes",
    "exec_ms_mean",
    "cert_ms_mean",
    "cert_overhead_pct",
    "top1_margin_median",
    "b_top1_plus_b_top2_median",
    "b_max_median",
    "d_obs_max",
    "per_logit_soundness_violations",
    "certified_no_flip_per_logit_count",
    "certified_no_flip_per_logit_pct",
    "certified_no_flip_linf_2b_count",
    "certified_no_flip_linf_2b_pct",
    "margin_gt_b_count",
    "margin_gt_b_pct",
    "per_logit_gain_over_linf",
    "empirical_flip_count",
    "empirical_flip_pct",
    "status",
    "detail",
]


def _extract_1d_logits(y_out) -> torch.Tensor:
    y = y_out[0] if isinstance(y_out, (tuple, list)) else y_out
    y = y.detach().double()
    if y.ndim == 3:
        return y[0, -1, :]
    return y.reshape(-1)


def _extract_1d_bounds(per_out, y_1d: torch.Tensor) -> torch.Tensor:
    b = per_out[0] if isinstance(per_out, (tuple, list)) else per_out
    b = b.detach().double().to(y_1d.device)
    if b.ndim == 3:
        return b[0, -1, :]
    if b.numel() == y_1d.numel():
        return b.reshape(-1)
    return torch.full_like(y_1d, float(b.max().item()))


def _sample_inputs(mspec, domain, ex, n_samples: int, seed: int = 2027) -> List[tuple]:
    rng = np.random.default_rng(seed)
    samples: List[tuple] = [tuple(x.clone() for x in ex)]
    dev = ex[0].device

    if mspec.category == "NLP":
        # Perturb random token positions within valid vocab range [0, vocab-1]
        base = ex[0]
        vocab_hi = int(base.max().item()) + 1
        if hasattr(domain, "vocab_size") and domain.vocab_size:
            vocab_hi = int(domain.vocab_size)
        elif hasattr(domain, "high") and domain.high is not None:
            vocab_hi = max(int(domain.high), vocab_hi)
        else:
            vocab_hi = max(vocab_hi, 1000)
        for i in range(1, n_samples):
            t = base.clone()
            seq_len = int(t.shape[-1])
            n_mod = max(1, min(seq_len // 2, 1 + (i % max(seq_len // 2, 1))))
            pos = rng.choice(seq_len, size=n_mod, replace=False)
            vals = rng.integers(0, max(vocab_hi, 2), size=n_mod)
            for p_idx, v in zip(pos, vals):
                t[..., int(p_idx)] = int(v)
            if len(ex) == 1:
                samples.append((t.to(dev),))
            else:
                samples.append((t.to(dev),) + tuple(x.clone() for x in ex[1:]))
        return samples

    # Vision / continuous float32 inputs: sample diverse realistic points inside domain bounds
    lo = float(ex[0].min().item())
    hi = float(ex[0].max().item())
    span = max(hi - lo, 1.0)
    for i in range(1, n_samples):
        if i % 3 == 0:
            # Uniform draw in [lo, hi]
            x_new = torch.empty_like(ex[0]).uniform_(lo, hi)
        elif i % 3 == 1:
            # Gaussian perturbation around example input clamped to [lo, hi]
            scale = 0.05 * span * (1.0 + (i % 5))
            noise = torch.from_numpy(rng.normal(0.0, scale, size=tuple(ex[0].shape)).astype(np.float32)).to(dev)
            x_new = (ex[0] + noise).clamp(lo, hi)
        else:
            # Convex combination with random pattern (preserves natural-image-like contrast)
            alpha = float(rng.uniform(0.15, 0.85))
            x_rand = torch.empty_like(ex[0]).uniform_(lo, hi)
            x_new = ((1.0 - alpha) * ex[0] + alpha * x_rand).clamp(lo, hi)
        samples.append((x_new,))
    return samples


def _eval_mode(
    rt_cert: RuntimeCertifier,
    p1,
    p2,
    samples: List[tuple],
    mode: str,
) -> Dict[str, Any]:
    # Warmup
    _ = rt_cert.certify_sample(*samples[0], mode=mode, sync_cuda=True, return_per_logit=True)

    margins: List[float] = []
    b_sum2: List[float] = []
    b_maxs: List[float] = []
    exec_ms_list: List[float] = []
    cert_ms_list: List[float] = []
    d_obs_max = 0.0
    viols = 0
    cnt_pl = 0
    cnt_2b = 0
    cnt_1b = 0
    cnt_emp_flip = 0
    num_classes = 0

    for xs in samples:
        with torch.no_grad():
            y1 = p1(*xs)
            y2_ref = p2(*xs)
        res = rt_cert.certify_sample(*xs, mode=mode, sync_cuda=True, return_per_logit=True)
        y1_1d = _extract_1d_logits(y1)
        y2_1d = _extract_1d_logits(res.output)
        b_1d = _extract_1d_bounds(res.per_output_bounds, y2_1d)
        num_classes = int(y2_1d.numel())

        diff_1d = (y1_1d - y2_1d).abs()
        d_obs_max = max(d_obs_max, float(diff_1d.max().item()))
        if bool((diff_1d > b_1d + 1e-12).any().item()):
            viols += 1

        if int(y1_1d.argmax().item()) != int(y2_1d.argmax().item()):
            cnt_emp_flip += 1

        inv = certify_prediction_invariance(res.output, res.per_output_bounds)
        margins.append(float(inv["top1_margin"]))
        b_sum2.append(float(inv["b_top1"] + inv["b_top2"]))
        b_maxs.append(float(inv["b_max"]))
        exec_ms_list.append(float(res.exec_ms))
        cert_ms_list.append(float(res.cert_ms))
        if inv["certified_no_flip_per_logit"]:
            cnt_pl += 1
        if inv["certified_no_flip_linf_2b"]:
            cnt_2b += 1
        if inv["margin_gt_b"]:
            cnt_1b += 1

    n = len(samples)
    em = float(np.mean(exec_ms_list))
    cm = float(np.mean(cert_ms_list))
    return {
        "num_samples": n,
        "num_classes": num_classes,
        "exec_ms_mean": round(em, 4),
        "cert_ms_mean": round(cm, 4),
        "cert_overhead_pct": round(100.0 * cm / max(em, 1e-6), 3),
        "top1_margin_median": round(float(np.median(margins)), 6),
        "b_top1_plus_b_top2_median": float(f"{float(np.median(b_sum2)):.4e}"),
        "b_max_median": float(f"{float(np.median(b_maxs)):.4e}"),
        "d_obs_max": float(f"{d_obs_max:.4e}"),
        "per_logit_soundness_violations": viols,
        "certified_no_flip_per_logit_count": cnt_pl,
        "certified_no_flip_per_logit_pct": round(100.0 * cnt_pl / n, 2),
        "certified_no_flip_linf_2b_count": cnt_2b,
        "certified_no_flip_linf_2b_pct": round(100.0 * cnt_2b / n, 2),
        "margin_gt_b_count": cnt_1b,
        "margin_gt_b_pct": round(100.0 * cnt_1b / n, 2),
        "per_logit_gain_over_linf": cnt_pl - cnt_2b,
        "empirical_flip_count": cnt_emp_flip,
        "empirical_flip_pct": round(100.0 * cnt_emp_flip / n, 2),
    }


def run_pair(setting_id: str, model_id: str, n_samples: int = 50) -> List[Dict[str, Any]]:
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, f"{setting_id}__{model_id}.json")
    if os.path.isfile(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            return json.load(f)

    sspec = SETTINGS_BY_ID[setting_id]
    mspec = MODEL_SPECS_BY_ID[model_id]
    setting_label = f"{sspec.certification_setting}: {sspec.ref_system} -> {sspec.opt_system}"
    compilers.strict_fp32()
    utils.set_random_seed(utils.SEED, deterministic=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rows: List[Dict[str, Any]] = []
    try:
        model, domain, ex, _ = load_compiler_model_and_domain(mspec, device="cuda")
        p1, p2, _, _ = compile_pair_for_setting(mspec, sspec, model, ex, cache_dir=DEFAULT_CACHE_DIR)
        cfg = certifier_config_for_setting(sspec, mspec)
        do_inst = (getattr(p1, "compiler", None) == "tvm" and getattr(p2, "compiler", None) == "tvm")
        rt_cert = RuntimeCertifier(p1, p2, ex, configure=cfg, instrument_kernels=do_inst, verify_bitwise=True)
        samples = _sample_inputs(mspec, domain, ex, n_samples=n_samples)

        # 1. Always evaluate ultra-fast online certification (`mode="fast"`)
        m_fast = _eval_mode(rt_cert, p1, p2, samples, mode="fast")
        rows.append({
            "setting_id": setting_id,
            "setting_label": setting_label,
            "model_id": model_id,
            "model_name": mspec.model_name,
            "category": mspec.category,
            "cert_mode": "fast",
            **m_fast,
            "status": "completed",
            "detail": "",
        })

        # 2. Also evaluate `mode="tight"` when fast enough (compact models or prefix-matched tails!)
        run_tight = (
            model_id in ("lenet5_32", "tiny_nlp_transformer_s32")
            or rt_cert.plan.is_full_prefix_identical
            or (rt_cert._fast_chain is not None)
            or (len(rt_cert.plan.divergent_units) <= 10)
        )
        if run_tight:
            m_tight = _eval_mode(rt_cert, p1, p2, samples, mode="tight")
            rows.append({
                "setting_id": setting_id,
                "setting_label": setting_label,
                "model_id": model_id,
                "model_name": mspec.model_name,
                "category": mspec.category,
                "cert_mode": "tight",
                **m_tight,
                "status": "completed",
                "detail": "",
            })
    except Exception as exc:
        rows.append({
            "setting_id": setting_id,
            "setting_label": setting_label,
            "model_id": model_id,
            "model_name": mspec.model_name,
            "category": mspec.category,
            "cert_mode": "fast",
            "num_samples": 0,
            "num_classes": 0,
            "exec_ms_mean": None,
            "cert_ms_mean": None,
            "cert_overhead_pct": None,
            "top1_margin_median": None,
            "b_top1_plus_b_top2_median": None,
            "b_max_median": None,
            "d_obs_max": None,
            "per_logit_soundness_violations": 0,
            "certified_no_flip_per_logit_count": 0,
            "certified_no_flip_per_logit_pct": 0.0,
            "certified_no_flip_linf_2b_count": 0,
            "certified_no_flip_linf_2b_pct": 0.0,
            "margin_gt_b_count": 0,
            "margin_gt_b_pct": 0.0,
            "per_logit_gain_over_linf": 0,
            "empirical_flip_count": 0,
            "empirical_flip_pct": 0.0,
            "status": "error",
            "detail": f"{type(exc).__name__}: {exc}",
        })

    tmp = ckpt_path + f".{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    os.replace(tmp, ckpt_path)
    return rows


def list_all_pairs() -> List[tuple]:
    pairs = []
    for sspec in COMPILER_SETTINGS:
        if not sspec.supported:
            continue
        for mspec in COMPILER_MODELS:
            # Skip embedding-only models (no class logits)
            if mspec.subject_id.startswith("all_minilm_l6_v2"):
                continue
            pairs.append((sspec.setting_id, mspec.subject_id))
    return pairs


def rebuild_csv() -> int:
    all_rows: List[Dict[str, Any]] = []
    if os.path.isdir(CKPT_DIR):
        for fn in sorted(os.listdir(CKPT_DIR)):
            if fn.endswith(".json"):
                with open(os.path.join(CKPT_DIR, fn), "r", encoding="utf-8") as f:
                    all_rows.extend(json.load(f))
    s_order = {s.setting_id: i for i, s in enumerate(COMPILER_SETTINGS)}
    m_order = {m.subject_id: i for i, m in enumerate(COMPILER_MODELS)}
    all_rows.sort(key=lambda r: (s_order.get(r["setting_id"], 99), m_order.get(r["model_id"], 99), 0 if r["cert_mode"] == "fast" else 1))
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in all_rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    return len(all_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--samples", type=int, default=50)
    ap.add_argument("--worker-id", type=int, default=-1)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    pairs = list_all_pairs()
    if args.worker_id >= 0:
        my_pairs = [p for i, p in enumerate(pairs) if i % args.num_workers == args.worker_id]
        for s_id, m_id in my_pairs:
            t0 = time.perf_counter()
            rows = run_pair(s_id, m_id, n_samples=args.samples)
            dt = time.perf_counter() - t0
            for r in rows:
                print(
                    f"[W{args.worker_id}] {s_id:22s} | {m_id:24s} | {r['cert_mode']:5s} | "
                    f"ovhd={r['cert_overhead_pct']}% | viols={r['per_logit_soundness_violations']} | "
                    f"noFlip(PL)={r['certified_no_flip_per_logit_count']}/{r['num_samples']} "
                    f"noFlip(2B)={r['certified_no_flip_linf_2b_count']}/{r['num_samples']} "
                    f"empFlip={r['empirical_flip_count']}/{r['num_samples']} ({dt:.1f}s)",
                    flush=True,
                )
        return

    if args.reset and os.path.isdir(CKPT_DIR):
        for fn in os.listdir(CKPT_DIR):
            if fn.endswith(".json"):
                os.remove(os.path.join(CKPT_DIR, fn))

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    n_workers = len(gpus)
    print(f"Launching per-logit prediction-flip evaluation over {len(pairs)} pairs across GPUs {gpus} ({args.samples} samples/pair)...")
    procs = []
    for wi, gpu in enumerate(gpus):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        cmd = [
            sys.executable, os.path.abspath(__file__),
            "--samples", str(args.samples),
            "--worker-id", str(wi),
            "--num-workers", str(n_workers),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    rc = 0
    for p in procs:
        r = p.wait()
        if r != 0:
            rc = r
    n_rows = rebuild_csv()
    print(f"Done! Wrote {n_rows} rows to {OUT_CSV} (exit={rc}).")
    sys.exit(rc)


if __name__ == "__main__":
    main()
