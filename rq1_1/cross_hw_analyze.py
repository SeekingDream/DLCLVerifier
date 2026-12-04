#!/usr/bin/env python3
"""Analyze cross-hardware outputs across RTX 6000 Ada, Jetson AGX Orin, and Jetson Orin Nano Super."""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rq1_1.common import output_linf, output_per_sample_linf, save_witness, write_json

BUNDLE_DIR = os.path.join(ROOT, "work_dir", "cross_hw_bundle")
OUT_JSON = os.path.join(ROOT, "results", "rq1_1", "raw", "cross_hardware.json")
WITNESS_DIR = os.path.join(ROOT, "results", "rq1_1", "witnesses")


def compare_model_pair(y_ref: torch.Tensor, y_tgt: torch.Tensor) -> Dict[str, Any]:
    per_err = output_per_sample_linf(y_ref, y_tgt)
    ref_pred = y_ref.argmax(dim=-1)
    tgt_pred = y_tgt.argmax(dim=-1)
    flips = (ref_pred != tgt_pred)
    n = int(y_ref.shape[0])
    n_cons = int((~flips).sum().item())
    n_bit_eq = int((y_ref == y_tgt).all(dim=-1).sum().item())
    first_flip_idx = int(torch.nonzero(flips)[0].item()) if flips.any() else None
    flip_details = None
    if first_flip_idx is not None:
        r_row = y_ref[first_flip_idx].double()
        t_row = y_tgt[first_flip_idx].double()
        rv, ri = torch.topk(r_row, k=2)
        tv, ti = torch.topk(t_row, k=2)
        flip_details = {
            "index": first_flip_idx,
            "ref_top1": int(ri[0].item()),
            "tgt_top1": int(ti[0].item()),
            "ref_margin": float((rv[0] - rv[1]).item()),
            "tgt_margin": float((tv[0] - tv[1]).item()),
            "max_abs_error": float(per_err[first_flip_idx].item()),
        }
    return {
        "n": n,
        "consistent_count": n_cons,
        "consistency_rate": n_cons / n,
        "bitwise_equal_inputs": n_bit_eq,
        "max_abs_error": float(per_err.max().item()),
        "mean_max_abs_error": float(per_err.mean().item()),
        "num_flips": n - n_cons,
        "first_flip": flip_details,
    }


def compare_kernel_pair(y_ref: torch.Tensor, y_tgt: torch.Tensor, tol: float) -> Dict[str, Any]:
    per_err = output_per_sample_linf(y_ref, y_tgt)
    viol = per_err > tol
    n = int(y_ref.shape[0])
    n_cons = int((~viol).sum().item())
    n_bit_eq = int((y_ref.flatten(1) == y_tgt.flatten(1)).all(dim=-1).sum().item())
    worst_idx = int(per_err.argmax().item())
    return {
        "n": n,
        "tolerance": tol,
        "consistent_count": n_cons,
        "consistency_rate": n_cons / n,
        "bitwise_equal_inputs": n_bit_eq,
        "max_abs_error": float(per_err.max().item()),
        "mean_max_abs_error": float(per_err.mean().item()),
        "num_violations": n - n_cons,
        "worst_index": worst_idx,
    }


def main() -> None:
    specs = [
        ("D1", "ResNet-18", "TinyImageNet ([0,1]^{3x64x64})", "FP32", "model", None),
        ("D2", "VGG-16-BN", "CIFAR-10 ([0,1]^{3x32x32})", "FP32", "model", None),
        ("D3", "BERT-Base", "SST-2 ([-1,1]^{128x768})", "FP32", "model", None),
        ("D4", "GPT-2", "WikiText-2 ([-1,1]^{128x768})", "FP32", "model", None),
        ("D5", "GEMM (eager)", "[-1,1]^{128x2048} x [-1,1]^{2048x128}", "FP16", "kernel", 1e-3),
        ("D6", "Conv2D+Bias (eager)", "[-1,1]^{1x128x32x32}", "FP32", "kernel", 1e-5),
    ]
    pairs = [
        ("ada", "agx_orin", "RTX 6000 Ada -> Jetson AGX Orin"),
        ("ada", "orin_nano_super", "RTX 6000 Ada -> Jetson Orin Nano Super"),
        ("agx_orin", "orin_nano_super", "Jetson AGX Orin -> Jetson Orin Nano Super"),
    ]

    records = []
    devices_seen = {}

    for wid, prog, dom, dtype, kind, tol in specs:
        loaded = {}
        for tag in ("ada", "agx_orin", "orin_nano_super"):
            p = os.path.join(BUNDLE_DIR, f"{wid}_out_{tag}.pt")
            if os.path.isfile(p):
                loaded[tag] = torch.load(p, map_location="cpu", weights_only=False)
                devices_seen[tag] = loaded[tag]["device"]

        inp_path = os.path.join(BUNDLE_DIR, f"{wid}_inputs.pt")
        inp = torch.load(inp_path, map_location="cpu", weights_only=False) if os.path.isfile(inp_path) else None

        for ref_tag, tgt_tag, pair_label in pairs:
            if ref_tag not in loaded or tgt_tag not in loaded:
                records.append({
                    "workload_id": wid, "program": prog, "domain": dom, "dtype": dtype,
                    "pair": f"{ref_tag}_vs_{tgt_tag}", "pair_label": pair_label,
                    "status": "planned",
                    "reason": f"missing device output ({tgt_tag if tgt_tag not in loaded else ref_tag})",
                })
                continue

            r_d, t_d = loaded[ref_tag], loaded[tgt_tag]
            rec: Dict[str, Any] = {
                "workload_id": wid, "program": prog, "domain": dom, "dtype": dtype,
                "pair": f"{ref_tag}_vs_{tgt_tag}", "pair_label": pair_label,
                "status": "completed",
                "ref_deterministic": bool(r_d["deterministic"]),
                "tgt_deterministic": bool(t_d["deterministic"]),
            }
            if kind == "model":
                rec["ordinary"] = compare_model_pair(r_d["y_ordinary"], t_d["y_ordinary"])
                rec["fuzz"] = compare_model_pair(r_d["y_fuzz"], t_d["y_fuzz"])
                rec["boundary"] = compare_model_pair(r_d["y_boundary"], t_d["y_boundary"])
                rec["silent_drift"] = bool(
                    rec["ordinary"]["consistent_count"] == rec["ordinary"]["n"]
                    and (rec["boundary"]["num_flips"] > 0 or rec["fuzz"]["num_flips"] > 0)
                )
                if rec["boundary"]["first_flip"] is not None and inp is not None:
                    idx = rec["boundary"]["first_flip"]["index"]
                    wpath = os.path.join(WITNESS_DIR, f"{wid}_{ref_tag}_vs_{tgt_tag}_witness.pt")
                    save_witness(wpath, f"{wid}_{ref_tag}_vs_{tgt_tag}", [inp["x_boundary"][idx:idx+1]], rec["boundary"]["first_flip"])
                    rec["witness_path"] = os.path.relpath(wpath, ROOT)
            else:
                rec["ordinary"] = compare_kernel_pair(r_d["y_ordinary"], t_d["y_ordinary"], tol)
                rec["fuzz"] = compare_kernel_pair(r_d["y_fuzz"], t_d["y_fuzz"], tol)
                rec["stress"] = compare_kernel_pair(r_d["y_stress"], t_d["y_stress"], tol)
                rec["silent_drift"] = bool(
                    rec["ordinary"]["consistent_count"] == rec["ordinary"]["n"]
                    and (rec["stress"]["num_violations"] > 0 or rec["fuzz"]["num_violations"] > 0)
                )
            records.append(rec)

    out = {"devices": devices_seen, "comparisons": records}
    write_json(OUT_JSON, out)

    print("\n=== CROSS-HARDWARE SEMANTIC DRIFT SUMMARY ===")
    for r in records:
        if r["status"] != "completed":
            print(f"[{r['workload_id']}] {r['pair_label']:<44} PLANNED ({r['reason']})")
            continue
        o = r["ordinary"]
        f = r["fuzz"]
        t = r.get("boundary") or r.get("stress")
        t_lbl = f"flips={t['num_flips']}/{t['n']}" if "num_flips" in t else f"viol={t['num_violations']}/{t['n']}"
        print(
            f"[{r['workload_id']}] {r['pair_label']:<44} "
            f"ord={o['consistent_count']}/{o['n']} (bit_eq={o['bitwise_equal_inputs']}, max={o['max_abs_error']:.3e}) | "
            f"fuzz_max={f['max_abs_error']:.3e} | tgt({t_lbl}, max={t['max_abs_error']:.3e}) | silent={r['silent_drift']}"
        )


if __name__ == "__main__":
    main()
