"""RQ3 (Scalability and Efficiency): Compilation, Certification, and End-to-End Overhead.

Measures separately across model sizes, kernel sizes, optimization systems, and settings:
  1. Compilation/optimization time (reusing recorded initial compilation time from cache)
  2. Certification setup/prepare time (graph extraction + matching + TVM instrumentation)
  3. Per-sample online certification time (tight mode & fast mode where available, plus exec time)
  4. End-to-end time (compilation + prepare + certification)
  5. Peak CPU & GPU memory consumption
  6. Structural complexity (#params, input_numel, #operators, #matched_blocks, identical/divergent)
  7. Certification-to-compilation time ratio

Conducts repeated measurements (default 5 repeats) and reports mean and standard deviation.
"""
from __future__ import annotations

import gc
import math
import os
import resource
import sys
import time
import tracemalloc
import traceback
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
from dlclv import RuntimeCertifier, TensorProgramCertifier  # noqa: E402
from eval_rq.cache import DEFAULT_CACHE_DIR, get_hardware_signature  # noqa: E402
from eval_rq.checkpoint import CKPT_ROOT, EVAL_DIR, RQ3_COLUMNS, CheckpointStore  # noqa: E402
from eval_rq.dsl_runtime_cert import DSLRuntimeCertifier  # noqa: E402
from eval_rq.kernels_suite import KERNEL_SPECS_BY_ID, KernelSpec, build_kernel_pair  # noqa: E402
from eval_rq.models_suite import (  # noqa: E402
    MODEL_SPECS_BY_ID,
    SETTINGS_BY_ID,
    CompilerSettingSpec,
    ModelSpec,
    certifier_config_for_setting,
    compile_pair_for_setting,
    load_compiler_model_and_domain,
)

RQ3_CSV = os.path.join(EVAL_DIR, "RQ3.csv")
RQ3_SORT = ("paradigm", "certification_setting", "subject_category", "param_count", "kernel_input_numel", "subject_id")


def _mean_std(vals: List[float]):
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def _rss_mb() -> float:
    # On Linux, ru_maxrss is in KiB; on macOS, bytes.
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return r / (1024.0 * 1024.0)
    return r / 1024.0


def run_rq3_task(
    task: Dict[str, Any],
    *,
    device: str = "cuda",
    cache_dir: str = DEFAULT_CACHE_DIR,
    ckpt_root: str = CKPT_ROOT,
    csv_path: str = RQ3_CSV,
    num_repeats: int = 5,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Execute one RQ3 scalability & efficiency configuration with repeated measurements."""
    store = CheckpointStore("rq3", RQ3_COLUMNS, root=ckpt_root)
    config_id = task["config_id"]
    if store.is_done(config_id):
        return store.load(config_id)

    hw = get_hardware_signature()
    paradigm = task["paradigm"]
    repeats = 2 if smoke else int(num_repeats)

    base_row: Dict[str, Any] = {
        "config_id": config_id,
        "paradigm": paradigm,
        "certification_setting": task["certification_setting"],
        "reference_system": task["reference_system"],
        "optimized_system": task["optimized_system"],
        "subject_category": task["subject_category"],
        "subject_id": task["subject_id"],
        "model_or_kernel": task["model_or_kernel"],
        "scale_label": task.get("scale_label", ""),
        "param_count": 0,
        "kernel_input_numel": 0,
        "input_shape": "",
        "dtype": "float32",
        "opt_config_p1": task["opt_config_p1"],
        "opt_config_p2": task["opt_config_p2"],
        "status": "in_progress",
        "failure_reason": "",
        "num_operators_p1": 0,
        "num_operators_p2": 0,
        "num_matched_blocks": 0,
        "num_identical_blocks": 0,
        "num_divergent_blocks": 0,
        "num_repeats": repeats,
        "compile_time_p1_s_mean": None,
        "compile_time_p1_s_std": None,
        "compile_time_p2_s_mean": None,
        "compile_time_p2_s_std": None,
        "compile_time_total_s_mean": None,
        "compile_time_total_s_std": None,
        "cert_prepare_time_s_mean": None,
        "cert_prepare_time_s_std": None,
        "cert_time_s_mean": None,
        "cert_time_s_std": None,
        "runtime_exec_ms_mean": None,
        "runtime_exec_ms_std": None,
        "runtime_cert_tight_ms_mean": None,
        "runtime_cert_tight_ms_std": None,
        "runtime_cert_fast_ms_mean": None,
        "runtime_cert_fast_ms_std": None,
        "end_to_end_time_s_mean": None,
        "end_to_end_time_s_std": None,
        "cert_to_compile_ratio": None,
        "peak_cpu_mb_mean": None,
        "peak_cpu_mb_std": None,
        "peak_gpu_mb_mean": None,
        "peak_gpu_mb_std": None,
        "certified_bound_sample": None,
        "gpu_name": hw["gpu_name"],
    }

    if not task.get("supported", True):
        base_row["status"] = "unsupported"
        base_row["failure_reason"] = task.get("unsupported_reason", "Unsupported configuration")
        store.save(config_id, base_row)
        store.rebuild_csv(csv_path, sort_keys=RQ3_SORT)
        return base_row

    try:
        compilers.strict_fp32()
        utils.set_random_seed(utils.SEED, deterministic=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if paradigm == "compiler":
            mspec: ModelSpec = MODEL_SPECS_BY_ID[task["subject_id"]]
            sspec: CompilerSettingSpec = SETTINGS_BY_ID[task["setting_id"]]
            model, domain, ex, param_count = load_compiler_model_and_domain(mspec, device=device)
            p1, p2, c1_s, c2_s = compile_pair_for_setting(mspec, sspec, model, ex, cache_dir=cache_dir)
            cfg = certifier_config_for_setting(sspec, mspec)
            base_row["scale_label"] = mspec.scale_label
        else:
            kspec: KernelSpec = KERNEL_SPECS_BY_ID[task["subject_id"]]
            model, p1, p2, domain, ex, c1_s, c2_s = build_kernel_pair(kspec, device=device, cache_dir=cache_dir)
            param_count = sum(p.numel() for p in model.parameters())
            cfg = {"method": "backsub", "check_extraction": True, "zonotope_generators": 0, "reference": "program_1"}
            base_row["scale_label"] = kspec.scale_label

        input_numel = sum(int(x.numel()) for x in ex)
        base_row["param_count"] = int(param_count)
        base_row["kernel_input_numel"] = int(input_numel)
        base_row["input_shape"] = "; ".join(str(tuple(x.shape)) for x in ex)
        base_row["dtype"] = "; ".join(str(x.dtype).replace("torch.", "") for x in ex)

        # Resume partially completed repeats if any
        prev = store.load(config_id) or {}
        prog = prev.get("_progress") or {}
        prep_times: List[float] = list(prog.get("prep_times", []))
        cert_times_s: List[float] = list(prog.get("cert_times_s", []))
        exec_ms_list: List[float] = list(prog.get("exec_ms_list", []))
        tight_ms_list: List[float] = list(prog.get("tight_ms_list", []))
        fast_ms_list: List[float] = list(prog.get("fast_ms_list", []))
        cpu_mb_list: List[float] = list(prog.get("cpu_mb_list", []))
        gpu_mb_list: List[float] = list(prog.get("gpu_mb_list", []))

        n_ops_1 = int(prog.get("n_ops_1", 0))
        n_ops_2 = int(prog.get("n_ops_2", 0))
        n_matched = int(prog.get("n_matched", 0))
        n_ident = int(prog.get("n_ident", 0))
        n_div = int(prog.get("n_div", 0))
        sample_bnd = prog.get("sample_bnd")

        # Prepare RuntimeCertifier:
        # - ALL white-box TVM settings use TVM TIR+Relax compiler instrumentation (cached on disk!)
        # - ALL white-box Triton/TileLang kernels use in-kernel DSL auxiliary instrumentation!
        do_inst = (
            getattr(p2, "compiler", None) == "tvm"
            and getattr(p1, "compiler", None) == "tvm"
        )
        n_prep_runs = 1 if (paradigm == "compiler" and do_inst) else min(repeats, 2 if (paradigm == "compiler" and param_count > 10_000_000) else 3)
        rt_cert: Optional[Any] = None

        for r_idx in range(len(prep_times), n_prep_runs):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            tracemalloc.start()
            t_p0 = time.perf_counter()
            if paradigm == "kernel":
                rt_cert = DSLRuntimeCertifier(
                    kspec, model, p1, p2, ex, configure=cfg, verify_bitwise=(r_idx == 0),
                )
            else:
                rt_cert = RuntimeCertifier(
                    p1, p2, ex, configure=cfg,
                    instrument_kernels=do_inst,
                    verify_bitwise=(r_idx == 0),
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            prep_s = time.perf_counter() - t_p0
            _, peak_py_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_gpu = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
            peak_cpu = max(_rss_mb(), peak_py_bytes / (1024.0 * 1024.0))

            prep_times.append(float(prep_s))
            n_ops_1 = len(rt_cert.match.graph_1.nodes)
            n_ops_2 = len(rt_cert.match.graph_2.nodes)
            n_matched = len(rt_cert.match.units)
            n_ident = len(rt_cert.plan.identical_units)
            n_div = len(rt_cert.plan.divergent_units)

            if len(cpu_mb_list) <= r_idx:
                cpu_mb_list.append(float(peak_cpu))
                gpu_mb_list.append(float(peak_gpu))

            base_row["_progress"] = {
                "prep_times": prep_times, "cert_times_s": cert_times_s,
                "exec_ms_list": exec_ms_list, "tight_ms_list": tight_ms_list,
                "fast_ms_list": fast_ms_list, "cpu_mb_list": cpu_mb_list,
                "gpu_mb_list": gpu_mb_list, "n_ops_1": n_ops_1, "n_ops_2": n_ops_2,
                "n_matched": n_matched, "n_ident": n_ident, "n_div": n_div,
                "sample_bnd": sample_bnd,
            }
            store.save(config_id, base_row)

        if rt_cert is None:
            if paradigm == "kernel":
                rt_cert = DSLRuntimeCertifier(
                    kspec, model, p1, p2, ex, configure=cfg, verify_bitwise=False,
                )
            else:
                rt_cert = RuntimeCertifier(
                    p1, p2, ex, configure=cfg,
                    instrument_kernels=do_inst,
                    verify_bitwise=False,
                )
            n_ops_1 = len(rt_cert.match.graph_1.nodes)
            n_ops_2 = len(rt_cert.match.graph_2.nodes)
            n_matched = len(rt_cert.match.units)
            n_ident = len(rt_cert.plan.identical_units)
            n_div = len(rt_cert.plan.divergent_units)

        # Warmup one online certification call (both tight and fast) before repeated timing
        _ = rt_cert.certify_sample(*ex, mode="tight", sync_cuda=True)
        _ = rt_cert.certify_sample(*ex, mode="fast", sync_cuda=True)

        for r_idx in range(len(cert_times_s), repeats):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t_c0 = time.perf_counter()
            res_t = rt_cert.certify_sample(*ex, mode="tight", sync_cuda=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            c_tot = time.perf_counter() - t_c0

            res_f = rt_cert.certify_sample(*ex, mode="fast", sync_cuda=True)
            peak_gpu = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0

            cert_times_s.append(float(res_t.cert_ms / 1000.0))
            exec_ms_list.append(float(res_t.exec_ms))
            tight_ms_list.append(float(res_t.cert_ms))
            fast_ms_list.append(float(res_f.cert_ms))
            cpu_mb_list.append(float(_rss_mb()))
            gpu_mb_list.append(float(peak_gpu))
            sample_bnd = float(res_t.certified_bound)

            base_row["_progress"] = {
                "prep_times": prep_times, "cert_times_s": cert_times_s,
                "exec_ms_list": exec_ms_list, "tight_ms_list": tight_ms_list,
                "fast_ms_list": fast_ms_list, "cpu_mb_list": cpu_mb_list,
                "gpu_mb_list": gpu_mb_list, "n_ops_1": n_ops_1, "n_ops_2": n_ops_2,
                "n_matched": n_matched, "n_ident": n_ident, "n_div": n_div,
                "sample_bnd": sample_bnd,
            }
            store.save(config_id, base_row)

        c_total_s = float(c1_s + c2_s)
        prep_m, prep_sd = _mean_std(prep_times)
        cert_m, cert_sd = _mean_std(cert_times_s)
        exec_m, exec_sd = _mean_std(exec_ms_list)
        tight_m, tight_sd = _mean_std(tight_ms_list)
        fast_m, fast_sd = _mean_std(fast_ms_list)
        cpu_m, cpu_sd = _mean_std(cpu_mb_list)
        gpu_m, gpu_sd = _mean_std(gpu_mb_list)

        e2e_vals = [c_total_s + (prep_m or 0.0) + ct for ct in cert_times_s]
        e2e_m, e2e_sd = _mean_std(e2e_vals)

        cert_total_m = (prep_m or 0.0) + (cert_m or 0.0)
        ratio = (cert_total_m / c_total_s) if c_total_s > 0.0 else None

        base_row.update({
            "status": "completed",
            "failure_reason": "",
            "num_operators_p1": int(n_ops_1),
            "num_operators_p2": int(n_ops_2),
            "num_matched_blocks": int(n_matched),
            "num_identical_blocks": int(n_ident),
            "num_divergent_blocks": int(n_div),
            "compile_time_p1_s_mean": float(c1_s),
            "compile_time_p1_s_std": 0.0,
            "compile_time_p2_s_mean": float(c2_s),
            "compile_time_p2_s_std": 0.0,
            "compile_time_total_s_mean": c_total_s,
            "compile_time_total_s_std": 0.0,
            "cert_prepare_time_s_mean": prep_m,
            "cert_prepare_time_s_std": prep_sd,
            "cert_time_s_mean": cert_m,
            "cert_time_s_std": cert_sd,
            "runtime_exec_ms_mean": exec_m,
            "runtime_exec_ms_std": exec_sd,
            "runtime_cert_tight_ms_mean": tight_m,
            "runtime_cert_tight_ms_std": tight_sd,
            "runtime_cert_fast_ms_mean": fast_m,
            "runtime_cert_fast_ms_std": fast_sd,
            "end_to_end_time_s_mean": e2e_m,
            "end_to_end_time_s_std": e2e_sd,
            "cert_to_compile_ratio": ratio,
            "peak_cpu_mb_mean": cpu_m,
            "peak_cpu_mb_std": cpu_sd,
            "peak_gpu_mb_mean": gpu_m,
            "peak_gpu_mb_std": gpu_sd,
            "certified_bound_sample": sample_bnd,
        })
        base_row.pop("_progress", None)
        store.save(config_id, base_row)
        store.rebuild_csv(csv_path, sort_keys=RQ3_SORT)
        return base_row

    except Exception as exc:
        base_row["status"] = "failed"
        base_row["failure_reason"] = f"{type(exc).__name__}: {str(exc).strip()[:400]}"
        base_row["_traceback"] = traceback.format_exc()[-1500:]
        store.save(config_id, base_row)
        store.rebuild_csv(csv_path, sort_keys=RQ3_SORT)
        return base_row
