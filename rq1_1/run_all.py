#!/usr/bin/env python3
"""Main CLI runner for Section 3.3 (RQ1.1: Understanding Semantic Drift).

Usage examples:
  CUDA_VISIBLE_DEVICES=0 python rq1_1/run_all.py --settings C1 C3 K1 K2 A1
  CUDA_VISIBLE_DEVICES=1 python rq1_1/run_all.py --settings C2 C4 K3 K4 A2
  CUDA_VISIBLE_DEVICES=0 python rq1_1/run_all.py --security-only
  CUDA_VISIBLE_DEVICES=0 python rq1_1/run_all.py --aggregate-only
  CUDA_VISIBLE_DEVICES=0 python rq1_1/run_all.py --replay-witnesses
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import traceback
from typing import Any, Dict, List

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rq1_1.agentic_eval import AGENTIC_RUNNERS  # noqa: E402
from rq1_1.common import format_summary_markdown, write_json  # noqa: E402
from rq1_1.compilers_eval import COMPILER_RUNNERS  # noqa: E402
from rq1_1.kernels_eval import KERNEL_RUNNERS  # noqa: E402
from rq1_1.security_eval import run_security_evaluation  # noqa: E402

ALL_ORDER = ["C1", "C2", "C3", "C4", "K1", "K2", "K3", "K4", "A1", "A2"]
ALL_RUNNERS = {**COMPILER_RUNNERS, **KERNEL_RUNNERS, **AGENTIC_RUNNERS}

RAW_FILENAMES = {
    "C1": "C1_tvm_resnet18.json",
    "C2": "C2_tvm_bert_base.json",
    "C3": "C3_torch_compile_vgg16.json",
    "C4": "C4_torch_compile_gpt2.json",
    "K1": "K1_triton_flash_attention.json",
    "K2": "K2_triton_fused_layernorm.json",
    "K3": "K3_tilelang_gemm.json",
    "K4": "K4_tilelang_flash_attention.json",
    "A1": "A1_agentic_matmul_relu.json",
    "A2": "A2_agentic_conv2d_bias.json",
}


def aggregate_results(out_dir: str) -> Dict[str, Any]:
    raw_dir = os.path.join(out_dir, "raw")
    ordered: List[Dict[str, Any]] = []
    missing: List[str] = []
    for sid in ALL_ORDER:
        p = os.path.join(raw_dir, RAW_FILENAMES[sid])
        if os.path.isfile(p):
            with open(p) as f:
                ordered.append(json.load(f))
        else:
            missing.append(sid)

    completed = [r for r in ordered if r.get("status") == "completed"]
    failed = [r["setting_id"] for r in ordered if r.get("status") != "completed"]
    silent_settings = [r["setting_id"] for r in completed if r.get("silent_drift")]
    drift_settings = [r["setting_id"] for r in completed if r.get("targeted_discrepancy_found")]
    no_drift_settings = [r["setting_id"] for r in completed if not r.get("targeted_discrepancy_found")]

    sec_path = os.path.join(raw_dir, "security_downstream.json")
    security = None
    if os.path.isfile(sec_path):
        with open(sec_path) as f:
            security = json.load(f)

    summary = {
        "total_expected_settings": len(ALL_ORDER),
        "completed_settings": [r["setting_id"] for r in completed],
        "failed_settings": failed,
        "missing_settings": missing,
        "hypothesis_1_silent_drift_settings": silent_settings,
        "hypothesis_2_drift_found_settings": drift_settings,
        "hypothesis_2_no_drift_settings": no_drift_settings,
        "results": ordered,
        "security_evaluation": security,
    }
    write_json(os.path.join(out_dir, "summary.json"), summary)
    md = format_summary_markdown(ordered)
    with open(os.path.join(out_dir, "summary_table.md"), "w") as f:
        f.write(md)
    print("\n=== RQ1.1 PER-SETTING SUMMARY TABLE ===\n")
    print(md)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run RQ1.1 Semantic Drift evaluation.")
    ap.add_argument("--settings", nargs="*", default=ALL_ORDER, choices=ALL_ORDER,
                    help="Subset of settings to execute (default: all 10).")
    ap.add_argument("--ordinary-n", type=int, default=500, help="Number of ordinary inputs per setting.")
    ap.add_argument("--budget", type=int, default=2000, help="Targeted search evaluation budget per setting.")
    ap.add_argument("--random-fuzz", type=int, default=256, help="Random fuzz evaluations within targeted budget.")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "rq1_1"), help="Output directory.")
    ap.add_argument("--device", default="cuda", help="Target execution device (default: cuda).")
    ap.add_argument("--with-security", action="store_true", help="Also run Hypothesis 3 security tests.")
    ap.add_argument("--security-only", action="store_true", help="Run only Hypothesis 3 security tests.")
    ap.add_argument("--aggregate-only", action="store_true", help="Only aggregate existing raw JSON results.")
    args = ap.parse_args()

    raw_dir = os.path.join(args.out_dir, "raw")
    witness_dir = os.path.join(args.out_dir, "witnesses")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(witness_dir, exist_ok=True)

    if args.aggregate_only:
        aggregate_results(args.out_dir)
        return

    if not args.security_only:
        for sid in args.settings:
            print(f"\n{'='*72}\nRunning setting {sid} (ordinary_n={args.ordinary_n}, budget={args.budget})...\n{'='*72}", flush=True)
            out_path = os.path.join(raw_dir, RAW_FILENAMES[sid])
            try:
                res = ALL_RUNNERS[sid](
                    ordinary_n=args.ordinary_n,
                    budget=args.budget,
                    random_fuzz_evals=args.random_fuzz,
                    witness_dir=witness_dir,
                    device=args.device,
                )
                d = res.to_dict()
                write_json(out_path, d)
                print(
                    f"[DONE {sid}] ordinary={d['ordinary_consistent_count']}/{d['ordinary_num_inputs']} "
                    f"({100.0*d['ordinary_consistency_rate']:.2f}%) ord_max={d['ordinary_max_abs_error']:.3e} | "
                    f"targeted={d['targeted_evals_used']}/{d['targeted_budget']} found={d['targeted_discrepancy_found']} "
                    f"({d['targeted_phase_found']}) tgt_max={d['targeted_max_abs_error']:.3e} | "
                    f"silent={d['silent_drift']} witness={d['witness_path']}",
                    flush=True,
                )
            except Exception as e:
                traceback.print_exc()
                err_rec = {
                    "setting_id": sid,
                    "status": "failed",
                    "error": f"{type(e).__name__}: {e}",
                }
                write_json(out_path, err_rec)
                print(f"[FAIL {sid}] {type(e).__name__}: {e}", flush=True)
            finally:
                torch.cuda.empty_cache()

    if args.security_only or args.with_security:
        print(f"\n{'='*72}\nRunning Hypothesis 3 benign downstream security evaluation...\n{'='*72}", flush=True)
        sec = run_security_evaluation(
            witness_dir=witness_dir,
            out_path=os.path.join(raw_dir, "security_downstream.json"),
            device=args.device,
        )
        for c in sec["cases"]:
            print(f"  [{c['case_id']}] status={c.get('status')} flipped={c.get('decision_flipped')} scenario={c.get('scenario', '')}", flush=True)

    aggregate_results(args.out_dir)


if __name__ == "__main__":
    main()
