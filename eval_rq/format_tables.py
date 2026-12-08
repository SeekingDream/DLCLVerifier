"""Reorganize RQ1, RQ2, and RQ3 evaluation CSVs into the Table 4 layout of
arXiv:2509.11173 ("Your Compiler is Backdooring Your Model", Table 4):

  - Left 2-column grouped row index: (Setting, Subject ID), ordered into
    contiguous setting blocks and sorted by architecture/family & scale.
  - Top 3-level hierarchical column header:
      Row 1: Top-level metric group
      Row 2: Mid-level condition / dimension / sub-group
      Row 3: Leaf column name (with index labels `Setting`, `Subject ID`)
  - Clean, consistent numeric formatting with `N/A` for unsupported MLIR rows.

Reads the untouched raw long-format logs from `eval_rq/raw/RQ{1,2,3}_raw.csv`
and atomically writes the structured Table 4-style `eval_rq/RQ{1,2,3}.csv`.
"""
from __future__ import annotations

import csv
import math
import os
import re
import statistics
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(EVAL_DIR, "raw")

# Ordered setting blocks (matching Table 4's grouped `DL Compiler` column)
SETTING_ORDER = [
    "BB: Eager vs TVM",
    "WB: TVM (Opt0 vs Opt3)",
    "WB: TVM (Opt2 vs Opt3)",
    "BB: Eager vs MLIR",
    "WB: TVM vs MLIR",
    "BB: Eager vs ONNX Runtime",
    "WB: ONNX Runtime (Disable vs All)",
    "WB: Triton",
    "WB: TileLang",
    "WB: Cross-DSL (Triton vs TileLang)",
]

# Standardized concise Subject IDs (matching Table 4's `C10-CN`, `Tiny-R34`, ...)
SUBJECT_META: Dict[str, Tuple[int, str]] = {
    # Compiler CV models (ordered by scale)
    "lenet5_32": (10, "CV-LeNet5-32"),
    "squeezenet_1_1_224": (11, "CV-SqueezeNet1.1-224"),
    "mobilenet_v2_224": (12, "CV-MobileNetV2-224"),
    "resnet18_64": (13, "CV-ResNet18-64"),
    "resnet18_224": (14, "CV-ResNet18-224"),
    "resnet50_224": (15, "CV-ResNet50-224"),
    "vit_b_16_224": (16, "CV-ViT-B/16-224"),
    # Compiler NLP models (ordered by scale)
    "tiny_nlp_transformer_s32": (20, "NLP-TinyTrans-2L-s32"),
    "all_minilm_l6_v2_s32": (21, "NLP-MiniLM-L6-s32"),
    "all_minilm_l6_v2_s128": (22, "NLP-MiniLM-L6-s128"),
    "distilbert_sst2_s32": (23, "NLP-DistilBERT-s32"),
    "gpt2_s32": (24, "NLP-GPT2-124M-s32"),
    "smollm2_135m_s32": (25, "NLP-SmolLM2-135M-s32"),
    # Language-based GPU kernels (ordered by family & scale)
    "triton_gemm_64": (30, "GEMM-64"),
    "triton_gemm_128": (31, "GEMM-128"),
    "tilelang_gemm_128": (31, "GEMM-128"),
    "cross_triton_tilelang_gemm_128": (31, "GEMM-128"),
    "triton_gemm_256": (32, "GEMM-256"),
    "tilelang_gemm_256": (32, "GEMM-256"),
    "triton_gemm_512": (33, "GEMM-512"),
    "tilelang_gemm_512": (33, "GEMM-512"),
    "triton_layernorm_256": (40, "LayerNorm-256"),
    "tilelang_layernorm_256": (40, "LayerNorm-256"),
    "triton_layernorm_512": (41, "LayerNorm-512"),
    "tilelang_layernorm_512": (41, "LayerNorm-512"),
    "triton_layernorm_768": (42, "LayerNorm-768"),
    "triton_rmsnorm_256": (50, "RMSNorm-256"),
    "tilelang_rmsnorm_256": (50, "RMSNorm-256"),
    "triton_rmsnorm_768": (51, "RMSNorm-768"),
    "triton_attention_splitk_64": (60, "Attn-SplitK-64"),
    "triton_flash_attention_64": (70, "FlashAttn-64"),
    "tilelang_flash_attention_64": (70, "FlashAttn-64"),
    "triton_flash_attention_128": (71, "FlashAttn-128"),
    "tilelang_flash_attention_128": (71, "FlashAttn-128"),
    "triton_reduction_1024": (80, "ReduceSum-1024"),
    "tilelang_reduction_1024": (80, "ReduceSum-1024"),
    "triton_reduction_4096": (81, "ReduceSum-4096"),
    "tilelang_reduction_4096": (81, "ReduceSum-4096"),
    "triton_fused_linear_relu_256": (90, "FusedLinearReLU-256"),
    "tilelang_fused_linear_relu_256": (90, "FusedLinearReLU-256"),
    "triton_fused_linear_gelu_256": (91, "FusedLinearGELU-256"),
    "triton_fused_linear_relu_512": (92, "FusedLinearReLU-512"),
    "tilelang_fused_linear_relu_512": (92, "FusedLinearReLU-512"),
}


def setting_label(row: Dict[str, str]) -> str:
    if row["paradigm"] == "compiler":
        sid = row["config_id"].split("__")[2]
        return {
            "bb_eager_vs_tvm": "BB: Eager vs TVM",
            "wb_tvm_opt0_vs_opt3": "WB: TVM (Opt0 vs Opt3)",
            "wb_tvm_opt2_vs_opt3": "WB: TVM (Opt2 vs Opt3)",
            "bb_eager_vs_mlir": "BB: Eager vs MLIR",
            "wb_tvm_vs_mlir": "WB: TVM vs MLIR",
            "bb_eager_vs_ort": "BB: Eager vs ONNX Runtime",
            "wb_ort_disable_vs_all": "WB: ONNX Runtime (Disable vs All)",
        }[sid]
    ref, opt = row["reference_system"], row["optimized_system"]
    if ref == "Triton" and opt == "Triton":
        return "WB: Triton"
    if ref == "TileLang" and opt == "TileLang":
        return "WB: TileLang"
    return "WB: Cross-DSL (Triton vs TileLang)"


def subject_sort_and_label(subject_id: str) -> Tuple[int, str]:
    if subject_id in SUBJECT_META:
        return SUBJECT_META[subject_id]
    return (999, subject_id)


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        x = float(val)
        return x
    except (ValueError, TypeError):
        return None


def fmt_sci(val: Any, digits: int = 2) -> str:
    x = _to_float(val)
    if x is None:
        return "N/A"
    if math.isinf(x):
        return "inf"
    if math.isnan(x):
        return "NaN"
    if x == 0.0:
        return "0.00e+00"
    return f"{x:.{digits}e}"


def fmt_ratio(val: Any) -> str:
    x = _to_float(val)
    if x is None:
        return "N/A"
    if math.isinf(x):
        return "inf"
    if x < 1000.0:
        return f"{x:.2f}x"
    return f"{x:.2e}x"


def fmt_pct(val: Any) -> str:
    x = _to_float(val)
    if x is None:
        return "N/A"
    pct = x * 100.0
    if pct >= 0.01:
        return f"{pct:.2f}%"
    if pct == 0.0:
        return "0.00%"
    return f"{pct:.2e}%"


def fmt_fixed(val: Any, digits: int = 2) -> str:
    x = _to_float(val)
    if x is None:
        return "N/A"
    return f"{x:.{digits}f}"


def fmt_int(val: Any) -> str:
    x = _to_float(val)
    if x is None:
        return "N/A"
    return str(int(round(x)))


def fmt_params(val: Any) -> str:
    x = _to_float(val)
    if x is None or x <= 0:
        return "-"
    if x >= 1e6:
        return f"{x / 1e6:.2f}M"
    if x >= 1e3:
        return f"{x / 1e3:.1f}K"
    return str(int(round(x)))


def write_csv_atomic(path: str, rows: List[List[str]]) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def format_rq1() -> Tuple[int, int]:
    """Reorganize RQ1 (Soundness) into Table 4 style."""
    with open(os.path.join(RAW_DIR, "RQ1_raw.csv"), encoding="utf-8") as f:
        raw = list(csv.DictReader(f))

    # 3-level Table 4 header (15 columns)
    h1 = [
        "", "",
        "Subject Profile", "",
        "Fuzzing Coverage", "",
        "Discrepancy & Certified Bound (L_inf)", "", "", "", "", "",
        "Soundness & Runtime Cert", "", "", "",
    ]
    h2 = [
        "", "",
        "Metadata", "",
        "Budget", "",
        "Observed", "",
        "Certified Bound", "", "",
        "Tightness",
        "Verification", "",
        "Graph Units", "",
    ]
    h3 = [
        "Setting", "Subject ID",
        "Category", "Input Shape",
        "Eval Inputs", "Cert Samples",
        "Max Obs", "Worst-Cert Obs",
        "Bound (Max Obs)", "Bound (Median)", "Bound (Max)",
        "Obs/Bound (%)",
        "Violations", "Pass",
        "Ident / Div", "Status",
    ]
    assert len(h1) == len(h2) == len(h3)

    setting_rank = {s: i for i, s in enumerate(SETTING_ORDER)}
    ordered = sorted(
        raw,
        key=lambda r: (
            setting_rank.get(setting_label(r), 99),
            subject_sort_and_label(r["subject_id"])[0],
            r["subject_id"],
        ),
    )

    out_rows: List[List[str]] = [h1, h2, h3]
    for r in ordered:
        st = r["status"]
        s_lbl = setting_label(r)
        _, subj_lbl = subject_sort_and_label(r["subject_id"])
        cat = r["subject_category"]
        shape = r["input_shape"] or "N/A"
        if st != "completed":
            out_rows.append([
                s_lbl, subj_lbl, cat, shape,
                "N/A", "N/A",
                "N/A", "N/A",
                "N/A", "N/A", "N/A",
                "N/A",
                "N/A", "N/A",
                "N/A", st.capitalize(),
            ])
            continue

        n_id = fmt_int(r["n_identical_units"])
        n_div = fmt_int(r["n_divergent_units"])
        id_div = f"{n_id}/{n_div}" if (n_id != "N/A" and n_div != "N/A") else "N/A"
        pass_str = "PASS" if str(r["soundness_empirical_pass"]).lower() == "true" else "FAIL"
        out_rows.append([
            s_lbl, subj_lbl, cat, shape,
            fmt_int(r["num_evaluated_inputs"]),
            fmt_int(r["num_certified_samples"]),
            fmt_sci(r["max_observed_discrepancy"]),
            fmt_sci(r["observed_discrepancy_at_worst_certified"]),
            fmt_sci(r["certified_upper_bound"]),
            fmt_sci(r["certified_bound_median"]),
            fmt_sci(r["certified_bound_max"]),
            fmt_pct(r["observed_to_bound_ratio"]),
            fmt_int(r["num_bound_violations"]),
            pass_str,
            id_div,
            "Completed",
        ])

    write_csv_atomic(os.path.join(EVAL_DIR, "RQ1.csv"), out_rows)
    return len(out_rows) - 3, len(h3)


def format_rq2() -> Tuple[int, int]:
    """Reorganize RQ2 (Tightness) into exact Table 4 3-level pivot:
    Rows: (Setting, Subject ID)
    Columns: (Metric: d_enum | B_cert | Tightness Ratio) x (k=1 | k=2 | k=3) x (T0 | T1) + Summary.
    """
    with open(os.path.join(RAW_DIR, "RQ2_raw.csv"), encoding="utf-8") as f:
        raw = list(csv.DictReader(f))

    # Group by (setting_label, subject_id)
    grouped: Dict[Tuple[str, str], Dict[Tuple[int, int], Dict[str, str]]] = defaultdict(dict)
    meta: Dict[Tuple[str, str], Dict[str, str]] = {}
    for r in raw:
        key = (setting_label(r), r["subject_id"])
        meta[key] = r
        k = int(float(r["num_variable_dims"])) if r["num_variable_dims"] else 1
        t = int(float(r["trial_id"])) if r["trial_id"] else 0
        grouped[key][(k, t)] = r

    # 3-level Table 4 header (24 columns)
    h1 = [
        "", "",
        "Subject",
        "Enumerated Max Discrepancy (d_enum)", "", "", "", "", "",
        "Certified Upper Bound (B_cert)", "", "", "", "", "",
        "Tightness Ratio (B_cert / d_enum)", "", "", "", "", "",
        "Summary", "", "",
    ]
    h2 = [
        "", "",
        "Profile",
        "k = 1", "", "k = 2", "", "k = 3", "",
        "k = 1", "", "k = 2", "", "k = 3", "",
        "k = 1", "", "k = 2", "", "k = 3", "",
        "Aggregate", "", "",
    ]
    h3 = [
        "Setting", "Subject ID",
        "Category",
        "T0", "T1", "T0", "T1", "T0", "T1",
        "T0", "T1", "T0", "T1", "T0", "T1",
        "T0", "T1", "T0", "T1", "T0", "T1",
        "Median Ratio", "Covered", "Status",
    ]
    assert len(h1) == len(h2) == len(h3)

    setting_rank = {s: i for i, s in enumerate(SETTING_ORDER)}
    keys_sorted = sorted(
        grouped.keys(),
        key=lambda kt: (
            setting_rank.get(kt[0], 99),
            subject_sort_and_label(kt[1])[0],
            kt[1],
        ),
    )

    slots = [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)]
    out_rows: List[List[str]] = [h1, h2, h3]
    for s_lbl, subj_id in keys_sorted:
        cells = grouped[(s_lbl, subj_id)]
        sample = meta[(s_lbl, subj_id)]
        _, subj_lbl = subject_sort_and_label(subj_id)
        cat = sample["subject_category"]
        statuses = {c["status"] for c in cells.values()}
        if statuses == {"unsupported"}:
            out_rows.append([
                s_lbl, subj_lbl, cat,
                *["N/A"] * 18,
                "N/A", "N/A", "Unsupported",
            ])
            continue

        d_vals, b_vals, r_vals = [], [], []
        ratios_num: List[float] = []
        n_cov = 0
        n_tot = 0
        for kt in slots:
            rec = cells.get(kt)
            if rec is None or rec["status"] != "completed":
                d_vals.append("N/A")
                b_vals.append("N/A")
                r_vals.append("N/A")
            else:
                n_tot += 1
                if str(rec["bound_covers_enumerated"]).lower() == "true":
                    n_cov += 1
                d_vals.append(fmt_sci(rec["enumerated_max_discrepancy"]))
                b_vals.append(fmt_sci(rec["certified_upper_bound"]))
                r_vals.append(fmt_ratio(rec["tightness_ratio"]))
                rv = _to_float(rec["tightness_ratio"])
                if rv is not None:
                    ratios_num.append(rv)

        med_ratio = fmt_ratio(statistics.median(ratios_num)) if ratios_num else "N/A"
        cov_str = f"{n_cov}/{n_tot}" if n_tot > 0 else "N/A"
        row_status = "Completed" if all(c["status"] == "completed" for c in cells.values()) else "Partial"
        out_rows.append([
            s_lbl, subj_lbl, cat,
            *d_vals, *b_vals, *r_vals,
            med_ratio, cov_str, row_status,
        ])

    write_csv_atomic(os.path.join(EVAL_DIR, "RQ2.csv"), out_rows)
    return len(out_rows) - 3, len(h3)


def format_rq3() -> Tuple[int, int]:
    """Reorganize RQ3 (Scalability & Efficiency) into Table 4 style."""
    with open(os.path.join(RAW_DIR, "RQ3_raw.csv"), encoding="utf-8") as f:
        raw = list(csv.DictReader(f))

    # 3-level Table 4 header (22 columns)
    h1 = [
        "", "",
        "Subject Profile", "", "",
        "Offline Overhead (s)", "", "", "",
        "Online Per-Sample Latency & Overhead (ms / %)", "", "", "", "", "", "", "",
        "End-to-End & Memory", "", "", "", "",
    ]
    h2 = [
        "", "",
        "Scale", "", "",
        "Compilation", "", "",
        "Prep",
        "Execution", "",
        "Cert (Fast)", "", "", "",
        "Cert (Tight)", "",
        "Efficiency", "",
        "Peak Memory (MB)", "",
        "Outcome",
    ]
    h3 = [
        "Setting", "Subject ID",
        "Category", "Scale", "Params",
        "P1 (s)", "P2 (s)", "Total (s)",
        "Cert Prep (s)",
        "Mean", "Std",
        "Mean", "Std", "Total (ms)", "Ovhd (%)",
        "Mean", "Std",
        "E2E (s)", "Cert/Comp",
        "CPU", "GPU",
        "Status",
    ]
    assert len(h1) == len(h2) == len(h3)

    setting_rank = {s: i for i, s in enumerate(SETTING_ORDER)}
    ordered = sorted(
        raw,
        key=lambda r: (
            setting_rank.get(setting_label(r), 99),
            subject_sort_and_label(r["subject_id"])[0],
            r["subject_id"],
        ),
    )

    out_rows: List[List[str]] = [h1, h2, h3]
    for r in ordered:
        st = r["status"]
        s_lbl = setting_label(r)
        _, subj_lbl = subject_sort_and_label(r["subject_id"])
        cat = r["subject_category"]
        scale = re.sub(r"\s*\([^)]*\)$", "", r["scale_label"] or r["input_shape"] or "N/A")
        params = fmt_params(r["param_count"])
        if st != "completed":
            out_rows.append([
                s_lbl, subj_lbl, cat, scale, params,
                *["N/A"] * 16,
                st.capitalize(),
            ])
            continue

        exec_m = _to_float(r["runtime_exec_ms_mean"])
        fast_m = _to_float(r["runtime_cert_fast_ms_mean"])
        total_fast_m = (exec_m + fast_m) if (exec_m is not None and fast_m is not None) else None
        ovhd_pct = f"{100.0 * fast_m / exec_m:.2f}%" if (exec_m and fast_m is not None) else "N/A"

        out_rows.append([
            s_lbl, subj_lbl, cat, scale, params,
            fmt_fixed(r["compile_time_p1_s_mean"], 2),
            fmt_fixed(r["compile_time_p2_s_mean"], 2),
            fmt_fixed(r["compile_time_total_s_mean"], 2),
            fmt_fixed(r["cert_prepare_time_s_mean"], 2),
            fmt_fixed(r["runtime_exec_ms_mean"], 3),
            fmt_fixed(r["runtime_exec_ms_std"], 3),
            fmt_fixed(r["runtime_cert_fast_ms_mean"], 4),
            fmt_fixed(r["runtime_cert_fast_ms_std"], 4),
            fmt_fixed(total_fast_m, 3),
            ovhd_pct,
            fmt_fixed(r["runtime_cert_tight_ms_mean"], 2),
            fmt_fixed(r["runtime_cert_tight_ms_std"], 2),
            fmt_fixed(r["end_to_end_time_s_mean"], 2),
            fmt_fixed(r["cert_to_compile_ratio"], 2) if _to_float(r["cert_to_compile_ratio"]) is not None else "N/A",
            fmt_fixed(r["peak_cpu_mb_mean"], 1),
            fmt_fixed(r["peak_gpu_mb_mean"], 1),
            "Completed",
        ])

    write_csv_atomic(os.path.join(EVAL_DIR, "RQ3.csv"), out_rows)
    return len(out_rows) - 3, len(h3)


def _pred_flip_setting_label(setting_id: str) -> str:
    return {
        "bb_eager_vs_tvm": "BB: Eager vs TVM",
        "wb_tvm_opt0_vs_opt3": "WB: TVM (Opt0 vs Opt3)",
        "wb_tvm_opt2_vs_opt3": "WB: TVM (Opt2 vs Opt3)",
        "bb_eager_vs_mlir": "BB: Eager vs MLIR",
        "wb_tvm_vs_mlir": "WB: TVM vs MLIR",
        "bb_eager_vs_ort": "BB: Eager vs ONNX Runtime",
        "wb_ort_disable_vs_all": "WB: ONNX Runtime (Disable vs All)",
    }.get(setting_id, setting_id)


def format_pred_flip() -> Tuple[int, int]:
    """Reorganize per-logit top-1 prediction-flip invariance results into Table 4 style."""
    raw_path = os.path.join(RAW_DIR, "Prediction_Flip_raw.csv")
    if not os.path.isfile(raw_path):
        return 0, 0
    with open(raw_path, encoding="utf-8") as f:
        raw = list(csv.DictReader(f))

    # 3-level Table 4 header (22 columns)
    h1 = [
        "", "",
        "Subject Profile", "", "", "",
        "Online Latency & Overhead (ms / %)", "", "", "",
        "Margin & Certified Bounds", "", "", "",
        "Top-1 Flip-Free Certification", "", "", "", "",
        "Soundness & Outcome", "", "",
    ]
    h2 = [
        "", "",
        "Config", "", "", "",
        "Runtime", "", "", "",
        "Per-Logit vs L_inf", "", "", "",
        "Per-Logit", "",
        "Uniform L_inf (2B)", "",
        "Advantage",
        "Verification", "", "",
    ]
    h3 = [
        "Setting", "Subject ID",
        "Category", "Mode", "Classes", "Samples",
        "Exec (ms)", "Cert (ms)", "Total (ms)", "Ovhd (%)",
        "Med Margin", "Med (b1+b2)", "Med b_max", "Max Obs",
        "No-Flip (#)", "No-Flip (%)",
        "No-Flip (#)", "No-Flip (%)",
        "Gain (#)",
        "Violations", "Emp Flips", "Status",
    ]
    assert len(h1) == len(h2) == len(h3)

    setting_rank = {s: i for i, s in enumerate(SETTING_ORDER)}
    mode_rank = {"fast": 0, "tight": 1}
    ordered = sorted(
        raw,
        key=lambda r: (
            setting_rank.get(_pred_flip_setting_label(r["setting_id"]), 99),
            subject_sort_and_label(r["model_id"])[0],
            r["model_id"],
            mode_rank.get(r["cert_mode"], 9),
        ),
    )

    out_rows: List[List[str]] = [h1, h2, h3]
    for r in ordered:
        s_lbl = _pred_flip_setting_label(r["setting_id"])
        _, subj_lbl = subject_sort_and_label(r["model_id"])
        st = r["status"]
        if st != "completed":
            out_rows.append([
                s_lbl, subj_lbl, r["category"], r["cert_mode"],
                fmt_int(r["num_classes"]), fmt_int(r["num_samples"]),
                *["N/A"] * 15,
                st.capitalize(),
            ])
            continue

        exec_m = _to_float(r["exec_ms_mean"])
        cert_m = _to_float(r["cert_ms_mean"])
        total_m = (exec_m + cert_m) if (exec_m is not None and cert_m is not None) else None
        ovhd = _to_float(r["cert_overhead_pct"])
        ovhd_str = f"{ovhd:.2f}%" if ovhd is not None else "N/A"
        pl_pct = _to_float(r["certified_no_flip_per_logit_pct"])
        li_pct = _to_float(r["certified_no_flip_linf_2b_pct"])
        gain_n = fmt_int(r["per_logit_gain_over_linf"])
        gain_str = f"+{gain_n}" if (gain_n != "N/A" and int(gain_n) > 0) else gain_n

        out_rows.append([
            s_lbl, subj_lbl,
            r["category"], r["cert_mode"],
            fmt_int(r["num_classes"]), fmt_int(r["num_samples"]),
            fmt_fixed(exec_m, 3),
            fmt_fixed(cert_m, 4 if r["cert_mode"] == "fast" else 2),
            fmt_fixed(total_m, 3 if r["cert_mode"] == "fast" else 2),
            ovhd_str,
            fmt_fixed(r["top1_margin_median"], 4),
            fmt_sci(r["b_top1_plus_b_top2_median"], 2),
            fmt_sci(r["b_max_median"], 2),
            fmt_sci(r["d_obs_max"], 2),
            fmt_int(r["certified_no_flip_per_logit_count"]),
            f"{pl_pct:.1f}%" if pl_pct is not None else "N/A",
            fmt_int(r["certified_no_flip_linf_2b_count"]),
            f"{li_pct:.1f}%" if li_pct is not None else "N/A",
            gain_str,
            fmt_int(r["per_logit_soundness_violations"]),
            fmt_int(r["empirical_flip_count"]),
            "Completed",
        ])

    write_csv_atomic(os.path.join(EVAL_DIR, "Prediction_Flip.csv"), out_rows)
    return len(out_rows) - 3, len(h3)


def main() -> None:
    n1, c1 = format_rq1()
    n2, c2 = format_rq2()
    n3, c3 = format_rq3()
    npf, cpf = format_pred_flip()
    with open(os.path.join(RAW_DIR, "RQ2_raw.csv"), "r", encoding="utf-8") as f:
        raw2_n = sum(1 for _ in csv.reader(f)) - 1
    print(f"Formatted Table 4-style CSVs:")
    print(f"  RQ1.csv: {n1} data rows x {c1} cols (+ 3-level header)")
    print(f"  RQ2.csv: {n2} data rows x {c2} cols (+ 3-level header, pivoting all {raw2_n} raw trials)")
    print(f"  RQ3.csv: {n3} data rows x {c3} cols (+ 3-level header)")
    if npf > 0:
        print(f"  Prediction_Flip.csv: {npf} data rows x {cpf} cols (+ 3-level header)")


if __name__ == "__main__":
    main()
