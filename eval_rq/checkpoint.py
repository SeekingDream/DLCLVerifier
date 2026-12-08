"""Crash-safe atomic checkpointing, resumption, and concurrent CSV aggregation."""
from __future__ import annotations

import csv
import fcntl
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_ROOT = os.environ.get("DLCLV_RQ_CKPT_DIR", os.path.join(EVAL_DIR, "checkpoints"))


def sanitize_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


def atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{time.time_ns()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


class CheckpointStore:
    """Manages per-configuration JSON checkpoints and builds deduplicated CSV files."""

    def __init__(self, rq_name: str, columns: Sequence[str], root: str = CKPT_ROOT):
        self.rq_name = rq_name
        self.columns = list(columns)
        self.dir = os.path.join(root, rq_name)
        os.makedirs(self.dir, exist_ok=True)
        self.lock_path = os.path.join(self.dir, ".csv.lock")

    def ckpt_path(self, config_id: str) -> str:
        return os.path.join(self.dir, f"{sanitize_id(config_id)}.json")

    def tensor_path(self, config_id: str, tag: str) -> str:
        return os.path.join(self.dir, f"{sanitize_id(config_id)}.{tag}.pt")

    def load(self, config_id: str) -> Optional[Dict[str, Any]]:
        return load_json(self.ckpt_path(config_id))

    def is_done(self, config_id: str) -> bool:
        d = self.load(config_id)
        if not d:
            return False
        return d.get("status") in ("completed", "unsupported", "failed", "timeout")

    def save(self, config_id: str, record: Dict[str, Any]) -> None:
        rec = dict(record)
        rec["config_id"] = config_id
        rec["updated_at"] = time.time()
        atomic_write_json(self.ckpt_path(config_id), rec)

    def all_records(self) -> List[Dict[str, Any]]:
        records = []
        if not os.path.isdir(self.dir):
            return records
        for fn in sorted(os.listdir(self.dir)):
            if not fn.endswith(".json"):
                continue
            d = load_json(os.path.join(self.dir, fn))
            if d and "config_id" in d:
                records.append(d)
        return records

    def rebuild_csv(self, csv_path: str, sort_keys: Sequence[str] = ()) -> int:
        """Atomically rebuild `csv_path` from all valid checkpoint files under a file lock."""
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        with open(self.lock_path, "w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                recs = self.all_records()
                # Deduplicate by config_id (keep latest updated_at)
                by_id: Dict[str, Dict[str, Any]] = {}
                for r in recs:
                    cid = r["config_id"]
                    if cid not in by_id or r.get("updated_at", 0) >= by_id[cid].get("updated_at", 0):
                        by_id[cid] = r
                rows = list(by_id.values())
                if sort_keys:
                    rows.sort(key=lambda r: tuple(str(r.get(k, "")) for k in sort_keys))
                else:
                    rows.sort(key=lambda r: str(r.get("config_id", "")))

                tmp = f"{csv_path}.tmp.{os.getpid()}.{time.time_ns()}"
                with open(tmp, "w", newline="", encoding="utf-8") as cf:
                    writer = csv.DictWriter(cf, fieldnames=self.columns, extrasaction="ignore")
                    writer.writeheader()
                    for r in rows:
                        row_out = {c: ("" if r.get(c) is None else r.get(c)) for c in self.columns}
                        writer.writerow(row_out)
                    cf.flush()
                    os.fsync(cf.fileno())
                os.replace(tmp, csv_path)
                return len(rows)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


# ----------------------------------------------------------------------------
# Canonical CSV schemas for RQ1, RQ2, RQ3
# ----------------------------------------------------------------------------

RQ1_COLUMNS = [
    "config_id",
    "paradigm",
    "certification_setting",
    "reference_system",
    "optimized_system",
    "subject_category",
    "subject_id",
    "model_or_kernel",
    "input_shape",
    "dtype",
    "opt_config_p1",
    "opt_config_p2",
    "status",
    "failure_reason",
    "certification_mode",
    "search_strategy",
    "search_budget",
    "random_seed",
    "num_evaluated_inputs",
    "num_certified_samples",
    "certified_upper_bound",
    "certified_bound_median",
    "certified_bound_max",
    "max_observed_discrepancy",
    "observed_discrepancy_at_worst_certified",
    "num_bound_violations",
    "observed_to_bound_ratio",
    "max_sample_observed_to_bound_ratio",
    "soundness_empirical_pass",
    "runtime_cert_aux_kernels",
    "n_identical_units",
    "n_divergent_units",
    "elapsed_seconds",
    "gpu_name",
    "assumptions_digest",
]

RQ2_COLUMNS = [
    "config_id",
    "paradigm",
    "certification_setting",
    "reference_system",
    "optimized_system",
    "subject_category",
    "subject_id",
    "model_or_kernel",
    "input_shape",
    "dtype",
    "opt_config_p1",
    "opt_config_p2",
    "status",
    "failure_reason",
    "num_variable_dims",
    "trial_id",
    "variable_dims_spec",
    "fixed_value_spec",
    "discrete_grid_spec",
    "domain_continuous_vs_discrete",
    "num_enumerated_inputs",
    "enumerated_max_discrepancy",
    "certified_upper_bound",
    "absolute_overapproximation",
    "tightness_ratio",
    "zero_denom_flag",
    "bound_covers_enumerated",
    "elapsed_seconds",
    "gpu_name",
]

RQ3_COLUMNS = [
    "config_id",
    "paradigm",
    "certification_setting",
    "reference_system",
    "optimized_system",
    "subject_category",
    "subject_id",
    "model_or_kernel",
    "scale_label",
    "param_count",
    "kernel_input_numel",
    "input_shape",
    "dtype",
    "opt_config_p1",
    "opt_config_p2",
    "status",
    "failure_reason",
    "num_operators_p1",
    "num_operators_p2",
    "num_matched_blocks",
    "num_identical_blocks",
    "num_divergent_blocks",
    "num_repeats",
    "compile_time_p1_s_mean",
    "compile_time_p1_s_std",
    "compile_time_p2_s_mean",
    "compile_time_p2_s_std",
    "compile_time_total_s_mean",
    "compile_time_total_s_std",
    "cert_prepare_time_s_mean",
    "cert_prepare_time_s_std",
    "cert_time_s_mean",
    "cert_time_s_std",
    "runtime_exec_ms_mean",
    "runtime_exec_ms_std",
    "runtime_cert_tight_ms_mean",
    "runtime_cert_tight_ms_std",
    "runtime_cert_fast_ms_mean",
    "runtime_cert_fast_ms_std",
    "end_to_end_time_s_mean",
    "end_to_end_time_s_std",
    "cert_to_compile_ratio",
    "peak_cpu_mb_mean",
    "peak_cpu_mb_std",
    "peak_gpu_mb_mean",
    "peak_gpu_mb_std",
    "certified_bound_sample",
    "gpu_name",
]
