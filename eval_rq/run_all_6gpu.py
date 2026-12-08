"""6-GPU Parallel Orchestrator for RQ1, RQ2, and RQ3 Evaluation.

Key engineering properties:
  - Groups RQ3 + RQ1 + RQ2 tasks by subject so each model/kernel compiles ONCE and
    reuses the live + persistent cached artifact across all three RQs without races.
  - Schedules longest subjects first (LPT) across up to 6 dedicated GPUs (default 0,1,2,3,4,5)
    with one worker process per GPU (zero GPU contention during RQ3 timing).
  - Isolates each worker with `CUDA_VISIBLE_DEVICES`, `OMP_NUM_THREADS=4`, and a unique
    `TMPDIR=/dev/shm/dlclv_rq_<pid>_gpu<id>` (automatically cleaned up on exit).
  - Supports `--smoke` (fast end-to-end verification), `--paradigm compiler|kernel|all`,
    `--subjects ...`, `--gpus 0,1,2,3,4,5`, and seamless resumption from checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from eval_rq.checkpoint import CKPT_ROOT, EVAL_DIR, RQ1_COLUMNS, RQ2_COLUMNS, RQ3_COLUMNS, CheckpointStore  # noqa: E402
from eval_rq.kernels_suite import KERNEL_SPECS  # noqa: E402
from eval_rq.models_suite import COMPILER_MODELS, COMPILER_SETTINGS  # noqa: E402
from eval_rq.run_rq1 import RQ1_CSV, RQ1_SORT, run_rq1_task  # noqa: E402
from eval_rq.run_rq2 import RQ2_CSV, RQ2_SORT, run_rq2_task  # noqa: E402
from eval_rq.run_rq3 import RQ3_CSV, RQ3_SORT, run_rq3_task  # noqa: E402


def build_subject_bundles(
    paradigm_filter: str = "all",
    subject_filter: Optional[List[str]] = None,
    rqs: Optional[List[str]] = None,
    smoke: bool = False,
    setting_filter: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Construct subject-grouped task bundles ordered longest-first (LPT)."""
    rq_set = set(rqs or ["rq1", "rq2", "rq3"])
    subj_set = set(subject_filter) if subject_filter else None
    sett_set = set(setting_filter) if setting_filter else None
    bundles: List[Dict[str, Any]] = []

    if paradigm_filter in ("all", "compiler"):
        # Sort models heaviest-first so 6 GPUs balance cleanly
        weight_order = {
            "smollm2_135m_s32": 100,
            "gpt2_s32": 95,
            "vit_b_16_224": 90,
            "resnet50_224": 85,
            "distilbert_sst2_s32": 80,
            "resnet18_224": 70,
            "all_minilm_l6_v2_s128": 65,
            "mobilenet_v2_224": 60,
            "all_minilm_l6_v2_s32": 55,
            "squeezenet_1_1_224": 50,
            "resnet18_64": 45,
            "lenet5_32": 30,
        }
        models = sorted(COMPILER_MODELS, key=lambda m: -weight_order.get(m.subject_id, 50))
        if smoke:
            models = [m for m in models if m.subject_id in ("lenet5_32", "resnet18_64")]

        for m in models:
            if subj_set and m.subject_id not in subj_set:
                continue
            tasks: List[Dict[str, Any]] = []
            for s in COMPILER_SETTINGS:
                if sett_set and s.setting_id not in sett_set:
                    continue
                if smoke and s.setting_id not in ("wb_tvm_opt2_vs_opt3", "bb_eager_vs_tvm", "bb_eager_vs_mlir"):
                    continue
                common = {
                    "paradigm": "compiler",
                    "setting_id": s.setting_id,
                    "certification_setting": s.certification_setting,
                    "reference_system": s.ref_system,
                    "optimized_system": s.opt_system,
                    "subject_category": m.category,
                    "subject_id": m.subject_id,
                    "model_or_kernel": m.model_name,
                    "scale_label": m.scale_label,
                    "opt_config_p1": s.opt_config_p1,
                    "opt_config_p2": s.opt_config_p2,
                    "supported": s.supported,
                    "unsupported_reason": s.unsupported_reason,
                }
                if "rq3" in rq_set and m.in_rq3:
                    tasks.append({**common, "rq": "rq3", "config_id": f"rq3__compiler__{s.setting_id}__{m.subject_id}"})
                if "rq1" in rq_set and m.in_rq1:
                    tasks.append({**common, "rq": "rq1", "config_id": f"rq1__compiler__{s.setting_id}__{m.subject_id}"})
                if "rq2" in rq_set and m.in_rq2:
                    if not s.supported:
                        tasks.append({
                            **common, "rq": "rq2", "k": 1, "trial_id": 0,
                            "config_id": f"rq2__compiler__{s.setting_id}__{m.subject_id}__k1_t0",
                        })
                    else:
                        n_trials = 1 if smoke else 2
                        for k in (1, 2, 3):
                            for tid in range(n_trials):
                                tasks.append({
                                    **common, "rq": "rq2", "k": k, "trial_id": tid,
                                    "config_id": f"rq2__compiler__{s.setting_id}__{m.subject_id}__k{k}_t{tid}",
                                })
            if tasks:
                bundles.append({
                    "bundle_id": f"compiler__{m.subject_id}",
                    "paradigm": "compiler",
                    "subject_id": m.subject_id,
                    "priority": weight_order.get(m.subject_id, 50),
                    "tasks": tasks,
                })

    if paradigm_filter in ("all", "kernel"):
        kspecs = list(KERNEL_SPECS)
        if smoke:
            kspecs = [k for k in kspecs if k.subject_id in (
                "triton_gemm_128", "triton_layernorm_256", "triton_flash_attention_64", "tilelang_gemm_128",
            )]
        for kspec in kspecs:
            if subj_set and kspec.subject_id not in subj_set:
                continue
            tasks = []
            common = {
                "paradigm": "kernel",
                "certification_setting": "White-box",
                "reference_system": kspec.ref_system,
                "optimized_system": kspec.opt_system,
                "subject_category": kspec.kernel_family,
                "subject_id": kspec.subject_id,
                "model_or_kernel": kspec.kernel_name,
                "scale_label": kspec.scale_label,
                "opt_config_p1": kspec.opt_config_p1,
                "opt_config_p2": kspec.opt_config_p2,
                "supported": True,
                "unsupported_reason": "",
            }
            if "rq3" in rq_set and kspec.in_rq3:
                tasks.append({**common, "rq": "rq3", "config_id": f"rq3__kernel__{kspec.subject_id}"})
            if "rq1" in rq_set and kspec.in_rq1:
                tasks.append({**common, "rq": "rq1", "config_id": f"rq1__kernel__{kspec.subject_id}"})
            if "rq2" in rq_set and kspec.in_rq2:
                n_trials = 1 if smoke else 2
                for k in (1, 2, 3):
                    for tid in range(n_trials):
                        tasks.append({
                            **common, "rq": "rq2", "k": k, "trial_id": tid,
                            "config_id": f"rq2__kernel__{kspec.subject_id}__k{k}_t{tid}",
                        })
            if tasks:
                prio = 40 if "tilelang" in kspec.subject_id or "flash" in kspec.subject_id else 25
                bundles.append({
                    "bundle_id": f"kernel__{kspec.subject_id}",
                    "paradigm": "kernel",
                    "subject_id": kspec.subject_id,
                    "priority": prio,
                    "tasks": tasks,
                })

    bundles.sort(key=lambda b: -b["priority"])
    return bundles


def run_worker_bundle(bundle_json_path: str, smoke: bool, ckpt_root: str) -> None:
    """Entry point executed inside an isolated per-GPU subprocess for one subject bundle."""
    with open(bundle_json_path, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    bid = bundle["bundle_id"]
    tasks = bundle["tasks"]
    print(f"[{bid}] starting {len(tasks)} tasks on GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    for idx, t in enumerate(tasks, 1):
        rq = t["rq"]
        cid = t["config_id"]
        t0 = time.perf_counter()
        if rq == "rq1":
            res = run_rq1_task(t, device="cuda", ckpt_root=ckpt_root, csv_path=RQ1_CSV, smoke=smoke)
        elif rq == "rq2":
            res = run_rq2_task(t, device="cuda", ckpt_root=ckpt_root, csv_path=RQ2_CSV, smoke=smoke)
        elif rq == "rq3":
            res = run_rq3_task(t, device="cuda", ckpt_root=ckpt_root, csv_path=RQ3_CSV, smoke=smoke)
        else:
            raise ValueError(f"Unknown rq: {rq}")
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dt = time.perf_counter() - t0
        st = res.get("status", "?")
        extra = ""
        if st == "failed":
            extra = f" reason={res.get('failure_reason', '')[:120]}"
        elif rq == "rq1" and st == "completed":
            extra = (
                f" obs={res.get('max_observed_discrepancy'):.3e}"
                f" bnd={res.get('certified_upper_bound'):.3e}"
                f" viol={res.get('num_bound_violations')}"
            )
        elif rq == "rq2" and st == "completed":
            extra = (
                f" k={res.get('num_variable_dims')} n={res.get('num_enumerated_inputs')}"
                f" enum={res.get('enumerated_max_discrepancy'):.3e}"
                f" bnd={res.get('certified_upper_bound'):.3e}"
                f" ratio={res.get('tightness_ratio')}"
            )
        elif rq == "rq3" and st == "completed":
            extra = (
                f" comp={res.get('compile_time_total_s_mean'):.2f}s"
                f" prep={res.get('cert_prepare_time_s_mean'):.2f}s"
                f" cert={res.get('runtime_cert_tight_ms_mean'):.2f}ms"
            )
        print(f"  [{bid}] ({idx}/{len(tasks)}) {cid}: {st} ({dt:.1f}s){extra}", flush=True)


def _mark_bundle_timeout(bundle: Dict[str, Any], timeout_s: int, ckpt_root: str) -> None:
    stores = {
        "rq1": (CheckpointStore("rq1", RQ1_COLUMNS, root=ckpt_root), RQ1_CSV, RQ1_SORT),
        "rq2": (CheckpointStore("rq2", RQ2_COLUMNS, root=ckpt_root), RQ2_CSV, RQ2_SORT),
        "rq3": (CheckpointStore("rq3", RQ3_COLUMNS, root=ckpt_root), RQ3_CSV, RQ3_SORT),
    }
    for t in bundle["tasks"]:
        rq = t["rq"]
        cid = t["config_id"]
        st, csv_p, sk = stores[rq]
        if st.is_done(cid):
            continue
        rec = st.load(cid) or dict(t)
        rec["status"] = "timeout"
        rec["failure_reason"] = f"Subject bundle timed out after {timeout_s}s"
        st.save(cid, rec)
        st.rebuild_csv(csv_p, sort_keys=sk)


def orchestrate(
    gpus: List[int],
    paradigm: str,
    subjects: Optional[List[str]],
    rqs: Optional[List[str]],
    smoke: bool,
    bundle_timeout_s: int,
    ckpt_root: str,
    shard_rq2: bool = False,
    shard_settings: bool = False,
    settings: Optional[List[str]] = None,
) -> None:
    bundles = build_subject_bundles(paradigm, subjects, rqs, smoke=smoke, setting_filter=settings)
    # Filter out bundles whose tasks are all already completed
    stores = {
        "rq1": CheckpointStore("rq1", RQ1_COLUMNS, root=ckpt_root),
        "rq2": CheckpointStore("rq2", RQ2_COLUMNS, root=ckpt_root),
        "rq3": CheckpointStore("rq3", RQ3_COLUMNS, root=ckpt_root),
    }
    pending = []
    skipped_tasks = 0
    total_tasks = 0
    for b in bundles:
        total_tasks += len(b["tasks"])
        rem = [t for t in b["tasks"] if not stores[t["rq"]].is_done(t["config_id"])]
        skipped_tasks += len(b["tasks"]) - len(rem)
        if not rem:
            continue
        if shard_rq2:
            non_rq2 = [t for t in rem if t["rq"] != "rq2"]
            rq2_only = [t for t in rem if t["rq"] == "rq2"]
            if non_rq2:
                pending.append({**b, "tasks": non_rq2})
            for t in rq2_only:
                pending.append({"bundle_id": f"shard__{t['config_id']}", "tasks": [t]})
        elif shard_settings:
            by_sett: Dict[str, List[Dict[str, Any]]] = {}
            for t in rem:
                by_sett.setdefault(t.get("setting_id", "default"), []).append(t)
            for sid_k, stasks in by_sett.items():
                pending.append({"bundle_id": f"{b['bundle_id']}__{sid_k}", "tasks": stasks})
        else:
            pending.append({**b, "tasks": rem})

    print(
        f"=== RQ Orchestrator: {len(pending)}/{len(bundles)} bundles pending "
        f"({total_tasks - skipped_tasks} pending tasks, {skipped_tasks} already done), "
        f"GPUs={gpus}, smoke={smoke} ===",
        flush=True,
    )

    q: Queue = Queue()
    for b in pending:
        q.put(b)

    log_dir = os.path.join(EVAL_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    run_tag = f"run_{os.getpid()}_{int(time.time())}"
    print_lock = threading.Lock()

    def _gpu_worker(gpu_id: int):
        shm_dir = f"/dev/shm/dlclv_rq_{run_tag}_gpu{gpu_id}"
        os.makedirs(shm_dir, exist_ok=True)
        try:
            while True:
                try:
                    bundle = q.get_nowait()
                except Empty:
                    break
                bid = bundle["bundle_id"]
                bjson = os.path.join(shm_dir, f"{bid}.json")
                with open(bjson, "w", encoding="utf-8") as f:
                    json.dump(bundle, f)

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                env["OMP_NUM_THREADS"] = "4"
                env["MKL_NUM_THREADS"] = "4"
                env["OPENBLAS_NUM_THREADS"] = "4"
                env["TMPDIR"] = shm_dir
                env["PYTHONPATH"] = f"{ROOT}:{SRC}"
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"

                cmd = [
                    sys.executable, "-P", os.path.abspath(__file__),
                    "--worker-bundle", bjson,
                    "--ckpt-root", ckpt_root,
                ]
                if smoke:
                    cmd.append("--smoke")

                log_path = os.path.join(log_dir, f"{bid}.log")
                t0 = time.perf_counter()
                with print_lock:
                    print(f"[GPU {gpu_id}] LAUNCH {bid} ({len(bundle['tasks'])} tasks)", flush=True)
                try:
                    with open(log_path, "a", encoding="utf-8") as lf:
                        proc = subprocess.run(
                            cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                            timeout=bundle_timeout_s,
                        )
                    dt = time.perf_counter() - t0
                    with print_lock:
                        print(f"[GPU {gpu_id}] DONE {bid} rc={proc.returncode} ({dt:.1f}s)", flush=True)
                    if proc.returncode != 0:
                        # Record failure on any remaining unfinished tasks in the bundle
                        for t in bundle["tasks"]:
                            st = stores[t["rq"]]
                            if not st.is_done(t["config_id"]):
                                rec = st.load(t["config_id"]) or dict(t)
                                rec["status"] = "failed"
                                rec["failure_reason"] = f"Worker process exited with code {proc.returncode} (see {os.path.basename(log_path)})"
                                st.save(t["config_id"], rec)
                except subprocess.TimeoutExpired:
                    dt = time.perf_counter() - t0
                    with print_lock:
                        print(f"[GPU {gpu_id}] TIMEOUT {bid} after {dt:.1f}s", flush=True)
                    _mark_bundle_timeout(bundle, bundle_timeout_s, ckpt_root)
                finally:
                    q.task_done()
        finally:
            shutil.rmtree(shm_dir, ignore_errors=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futs = [pool.submit(_gpu_worker, g) for g in gpus]
        for f in futs:
            f.result()

    # Final atomic rebuild of all three CSVs
    n1 = stores["rq1"].rebuild_csv(RQ1_CSV, sort_keys=RQ1_SORT)
    n2 = stores["rq2"].rebuild_csv(RQ2_CSV, sort_keys=RQ2_SORT)
    n3 = stores["rq3"].rebuild_csv(RQ3_CSV, sort_keys=RQ3_SORT)
    print(f"=== Rebuilt CSVs: RQ1={n1} rows, RQ2={n2} rows, RQ3={n3} rows ===", flush=True)


def main():
    ap = argparse.ArgumentParser(description="6-GPU RQ1/RQ2/RQ3 Evaluation Orchestrator")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs to use (max 8)")
    ap.add_argument("--paradigm", choices=["all", "compiler", "kernel"], default="all")
    ap.add_argument("--subjects", default="", help="Optional comma-separated subject_ids")
    ap.add_argument("--settings", default="", help="Optional comma-separated setting_ids")
    ap.add_argument("--rqs", default="rq1,rq2,rq3", help="Comma-separated RQs to run")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test mode")
    ap.add_argument("--shard-rq2", action="store_true", help="Shard individual RQ2 tasks across GPUs for full tail utilization")
    ap.add_argument("--shard-settings", action="store_true", help="Shard each (subject, setting) into its own GPU bundle for maximum parallelism")
    ap.add_argument("--timeout", type=int, default=2400, help="Per-subject bundle timeout in seconds")
    ap.add_argument("--ckpt-root", default=CKPT_ROOT)
    ap.add_argument("--worker-bundle", default="", help="Internal flag for per-GPU worker subprocess")
    args = ap.parse_args()

    if args.worker_bundle:
        run_worker_bundle(args.worker_bundle, smoke=args.smoke, ckpt_root=args.ckpt_root)
        return

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if len(gpus) > 8:
        raise ValueError("At most 8 GPUs may be used.")
    subjects = [x.strip() for x in args.subjects.split(",") if x.strip()] or None
    settings = [x.strip() for x in args.settings.split(",") if x.strip()] or None
    rqs = [x.strip() for x in args.rqs.split(",") if x.strip()]
    orchestrate(
        gpus, args.paradigm, subjects, rqs, args.smoke, args.timeout, args.ckpt_root,
        shard_rq2=args.shard_rq2, shard_settings=args.shard_settings, settings=settings,
    )


if __name__ == "__main__":
    main()
