"""RQ2 (Tightness): Exhaustive Enumeration over Restricted k in {1, 2, 3} Input Domains.

For each evaluation subject:
  - Fix all input dimensions except k in {1, 2, 3} selected variable dimensions.
  - Exhaustively enumerate every discrete combination in the restricted grid (batched on GPU).
  - Recompute the certified upper bound on the exact matching restricted InputDomain
    (l_i = u_i on fixed dims; [l_j, u_j] on variable dims).
  - Repeat across multiple trials (different variable dims and fixed base values) to reduce
    selection bias.
  - Handle zero-denominator tightness ratios explicitly and checkpoint every chunk.
"""
from __future__ import annotations

import itertools
import math
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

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
from dlclv import TensorProgramCertifier  # noqa: E402
from eval_rq.cache import DEFAULT_CACHE_DIR, get_hardware_signature  # noqa: E402
from eval_rq.checkpoint import CKPT_ROOT, EVAL_DIR, RQ2_COLUMNS, CheckpointStore  # noqa: E402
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

RQ2_CSV = os.path.join(EVAL_DIR, "RQ2.csv")
RQ2_SORT = (
    "paradigm", "certification_setting", "subject_category", "subject_id",
    "opt_system", "num_variable_dims", "trial_id",
)


def _out_linf_batch(y1: Any, y2: Any) -> torch.Tensor:
    t1 = y1[0] if isinstance(y1, (tuple, list)) else y1
    t2 = y2[0] if isinstance(y2, (tuple, list)) else y2
    diff = (t1.double() - t2.double()).abs()
    if diff.dim() == 0:
        return diff.unsqueeze(0)
    return diff.reshape(diff.shape[0], -1).amax(dim=1)


def _select_var_coords(shape: Tuple[int, ...], k: int, trial_id: int) -> List[Tuple[int, ...]]:
    """Select k distinct well-spaced coordinates inside `shape`, differing per trial_id."""
    flat_n = int(np.prod(shape))
    coords = []
    if len(shape) == 3 and shape[0] == 3:
        # CV image (3, H, W): pick distinct RGB pixels near center (trial 0) or off-center (trial 1)
        H, W = shape[1], shape[2]
        candidates = (
            [(0, H // 2, W // 2), (1, H // 2, W // 2 + 1), (2, H // 2 + 1, W // 2)]
            if trial_id == 0
            else [(1, H // 3, W // 3), (2, (2 * H) // 3, W // 3), (0, H // 3, (2 * W) // 3)]
        )
        for c in candidates[:k]:
            coords.append((c[0], min(c[1], H - 1), min(c[2], W - 1)))
        return coords

    # General tensor (1D tokens, 2D/3D kernel inputs)
    offsets = (
        [0, flat_n // 3, (2 * flat_n) // 3]
        if trial_id == 0
        else [min(1, flat_n - 1), min(flat_n // 4 + 3, flat_n - 1), min((3 * flat_n) // 4 + 1, flat_n - 1)]
    )
    used = set()
    for off in offsets:
        idx = int(off) % flat_n
        while idx in used:
            idx = (idx + 1) % flat_n
        used.add(idx)
        coords.append(tuple(int(i) for i in np.unravel_index(idx, shape)))
        if len(coords) == k:
            break
    return coords


def _build_restricted_setup(
    domain: utils.InputDomain,
    k: int,
    grid_m: int,
    trial_id: int,
    is_token: bool,
    device: str,
) -> Dict[str, Any]:
    """Build fixed base tensors, variable coordinates, discrete value grids, and the exact
    matching restricted `utils.InputDomain` for certification."""
    gen = torch.Generator().manual_seed(utils.SEED + 7919 * (trial_id + 1) + 101 * k)

    if is_token:
        vocab = int(domain.meta.get("vocab_size", 30000))
        hi_tok = max(min(vocab - 5, 29000), 2000)
        base_id = 1000 if trial_id == 0 else min(2000, hi_tok - grid_m - 1)
        seq_len = int(domain.shapes[0][0])
        base_ids = torch.randint(100, hi_tok, (seq_len,), generator=gen, dtype=torch.long)
        base_mask = torch.ones((seq_len,), dtype=torch.long)
        base_tensors = [base_ids, base_mask] + (
            [torch.zeros((seq_len,), dtype=torch.long)] if len(domain.shapes) == 3 else []
        )
        var_coords = _select_var_coords(domain.shapes[0], k, trial_id)
        grid_vals = torch.arange(base_id, base_id + grid_m, dtype=torch.long)

        lowers = [t.to(torch.float64).clone() for t in base_tensors]
        uppers = [t.to(torch.float64).clone() for t in base_tensors]
        for c in var_coords:
            lowers[0][c] = float(base_id)
            uppers[0][c] = float(base_id + grid_m - 1)

        rdom = utils.InputDomain(
            f"RQ2_restricted_k{k}_t{trial_id}", "finite_integer_vector",
            list(domain.names), list(domain.shapes), list(domain.dtypes),
            lowers, uppers,
            note=f"Fixed token sequence except {k} positions in [{base_id}, {base_id + grid_m - 1}]",
            meta=dict(domain.meta),
        )
        return {
            "base_tensors": [t.to(device) for t in base_tensors],
            "var_input_idx": 0,
            "var_coords": var_coords,
            "grid_vals": grid_vals.to(device),
            "restricted_domain": rdom,
            "fixed_value_spec": f"seeded_valid_tokens(seed={utils.SEED + 7919 * (trial_id + 1) + 101 * k}),mask=1",
            "discrete_grid_spec": f"integers[{base_id}..{base_id + grid_m - 1}](M={grid_m})",
            "domain_continuous_vs_discrete": "exact_discrete_integer_interval",
        }

    # Continuous domain (CV [0, 1] or GPU kernel [-1, 1])
    los = [float(torch.as_tensor(l).min().item()) for l in domain.lower]
    his = [float(torch.as_tensor(u).max().item()) for u in domain.upper]
    is_cv_01 = (len(domain.shapes) == 1 and len(domain.shapes[0]) == 3 and domain.shapes[0][0] == 3 and los[0] == 0.0 and his[0] == 1.0)

    base_tensors = []
    if is_cv_01:
        fixed_scalar = 1.0 if trial_id == 0 else 0.5
        base_tensors.append(torch.full(domain.shapes[0], fixed_scalar, dtype=domain.dtypes[0]))
        fixed_spec = f"all_pixels={fixed_scalar:g}"
    else:
        # For GPU kernels in [-1, 1]: use two distinct deterministic non-trivial seeded fixed bases
        # (trial 0: structured high-variance sinusoidal+alternating pattern; trial 1: seeded uniform sample)
        # so multi-tile reductions (Split-K, FlashAttention, LayerNorm) exhibit genuine non-zero drift.
        if trial_id == 0:
            for idx_t, (s, dt) in enumerate(zip(domain.shapes, domain.dtypes)):
                flat_n = int(np.prod(s))
                ang = torch.linspace(0.0, (7.0 + 3.0 * idx_t) * math.pi, flat_n)
                t = (0.85 * torch.sin(ang) + 0.12 * torch.cos(13.0 * ang)).clamp(-1.0, 1.0).to(dt)
                base_tensors.append(t.reshape(s))
            fixed_spec = "deterministic_sinusoidal_nonuniform"
        else:
            for s, dt, l, h in zip(domain.shapes, domain.dtypes, los, his):
                u = torch.rand(s, generator=gen, dtype=torch.float32)
                t = (l + 0.05 * (h - l) + 0.9 * (h - l) * u).to(dt)
                base_tensors.append(t)
            fixed_spec = f"seeded_sample(seed={utils.SEED + 7919 * (trial_id + 1) + 101 * k})"

    var_coords = _select_var_coords(domain.shapes[0], k, trial_id)
    lo0, hi0 = los[0], his[0]
    grid_vals = torch.linspace(lo0, hi0, grid_m, dtype=domain.dtypes[0])

    lowers = [t.to(torch.float64).clone() for t in base_tensors]
    uppers = [t.to(torch.float64).clone() for t in base_tensors]
    for c in var_coords:
        lowers[0][c] = float(lo0)
        uppers[0][c] = float(hi0)

    rdom = utils.InputDomain(
        f"RQ2_restricted_k{k}_t{trial_id}", "box",
        list(domain.names), list(domain.shapes), list(domain.dtypes),
        lowers, uppers,
        note=f"Fixed all dims except {k} dims in [{lo0:g}, {hi0:g}]",
    )
    return {
        "base_tensors": [t.to(device) for t in base_tensors],
        "var_input_idx": 0,
        "var_coords": var_coords,
        "grid_vals": grid_vals.to(device),
        "restricted_domain": rdom,
        "fixed_value_spec": fixed_spec,
        "discrete_grid_spec": f"linspace({lo0:g},{hi0:g},M={grid_m})",
        "domain_continuous_vs_discrete": f"continuous_interval_[{lo0:g},{hi0:g}]_vs_discrete_grid_M{grid_m}",
    }


def run_rq2_task(
    task: Dict[str, Any],
    *,
    device: str = "cuda",
    cache_dir: str = DEFAULT_CACHE_DIR,
    ckpt_root: str = CKPT_ROOT,
    csv_path: str = RQ2_CSV,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Execute one RQ2 (subject, setting, k, trial_id) configuration."""
    store = CheckpointStore("rq2", RQ2_COLUMNS, root=ckpt_root)
    config_id = task["config_id"]
    if store.is_done(config_id):
        return store.load(config_id)

    t0 = time.perf_counter()
    hw = get_hardware_signature()
    paradigm = task["paradigm"]
    k = int(task["k"])
    trial_id = int(task["trial_id"])

    base_row: Dict[str, Any] = {
        "config_id": config_id,
        "paradigm": paradigm,
        "certification_setting": task["certification_setting"],
        "reference_system": task["reference_system"],
        "optimized_system": task["optimized_system"],
        "subject_category": task["subject_category"],
        "subject_id": task["subject_id"],
        "model_or_kernel": task["model_or_kernel"],
        "input_shape": "",
        "dtype": "float32",
        "opt_config_p1": task["opt_config_p1"],
        "opt_config_p2": task["opt_config_p2"],
        "status": "in_progress",
        "failure_reason": "",
        "num_variable_dims": k,
        "trial_id": trial_id,
        "variable_dims_spec": "",
        "fixed_value_spec": "",
        "discrete_grid_spec": "",
        "domain_continuous_vs_discrete": "",
        "num_enumerated_inputs": 0,
        "enumerated_max_discrepancy": None,
        "certified_upper_bound": None,
        "absolute_overapproximation": None,
        "tightness_ratio": None,
        "zero_denom_flag": "",
        "bound_covers_enumerated": "",
        "elapsed_seconds": 0.0,
        "gpu_name": hw["gpu_name"],
    }

    if not task.get("supported", True):
        base_row["status"] = "unsupported"
        base_row["failure_reason"] = task.get("unsupported_reason", "Unsupported configuration")
        base_row["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        store.save(config_id, base_row)
        store.rebuild_csv(csv_path, sort_keys=RQ2_SORT)
        return base_row

    try:
        compilers.strict_fp32()
        utils.set_random_seed(utils.SEED, deterministic=True)

        if paradigm == "compiler":
            mspec: ModelSpec = MODEL_SPECS_BY_ID[task["subject_id"]]
            sspec: CompilerSettingSpec = SETTINGS_BY_ID[task["setting_id"]]
            model, domain, ex, _ = load_compiler_model_and_domain(mspec, device=device)
            p1, p2, _, _ = compile_pair_for_setting(mspec, sspec, model, ex, cache_dir=cache_dir)
            cfg = certifier_config_for_setting(sspec, mspec)
            grid_m = int(mspec.rq2_grid_k[k - 1])
            batchable = False
            is_token = (mspec.category == "NLP")
        else:
            kspec: KernelSpec = KERNEL_SPECS_BY_ID[task["subject_id"]]
            model, p1, p2, domain, ex, _, _ = build_kernel_pair(kspec, device=device, cache_dir=cache_dir)
            cfg = {"method": "backsub", "check_extraction": True, "zonotope_generators": 0, "reference": "program_1", "fast_l2": True}
            grid_m = int(kspec.rq2_grid_k[k - 1])
            batchable = True
            is_token = False

        if smoke:
            grid_m = min(grid_m, 16 if k == 1 else (8 if k == 2 else 4))

        base_row["input_shape"] = "; ".join(str(tuple(x.shape)) for x in ex)
        base_row["dtype"] = "; ".join(str(x.dtype).replace("torch.", "") for x in ex)

        setup = _build_restricted_setup(domain, k, grid_m, trial_id, is_token, device)
        rdom: utils.InputDomain = setup["restricted_domain"]
        var_coords = setup["var_coords"]
        grid_vals: torch.Tensor = setup["grid_vals"]
        base_tensors: List[torch.Tensor] = setup["base_tensors"]

        base_row["variable_dims_spec"] = str(var_coords)
        base_row["fixed_value_spec"] = setup["fixed_value_spec"]
        base_row["discrete_grid_spec"] = setup["discrete_grid_spec"]
        base_row["domain_continuous_vs_discrete"] = setup["domain_continuous_vs_discrete"]

        # 1. Recompute certified upper bound on this exact restricted domain (NEVER reuse across domains)
        prev = store.load(config_id) or {}
        progress = prev.get("_progress") or {}
        cert_bound = progress.get("certified_upper_bound")
        if cert_bound is None:
            ex_restricted = tuple(t.unsqueeze(0).clone() for t in base_tensors)
            cfg_r = dict(cfg)
            cfg_r["example_inputs"] = ex_restricted
            cert = TensorProgramCertifier(p1, p2, rdom, cfg_r)
            res = cert.certify()
            if res.status not in ("verified", "bounded") or res.certified_bound is None or not math.isfinite(res.certified_bound):
                raise RuntimeError(f"Restricted-domain certification inconclusive: {res.inconclusive_reason} {res.detail}")
            cert_bound = float(res.certified_bound)
            progress["certified_upper_bound"] = cert_bound
            base_row["_progress"] = progress
            base_row["certified_upper_bound"] = cert_bound
            store.save(config_id, base_row)

        # 2. Exhaustive enumeration over all M^k discrete inputs (batched + checkpointed)
        total_pts = grid_m ** k
        done_pts = int(progress.get("done_pts", 0))
        max_enum_diff = float(progress.get("max_enum_diff", 0.0))

        # Build coordinate index grid in chunks of `chunk_bs`
        chunk_bs = 512 if batchable else 1
        ckpt_stride = 8192 if batchable else 512
        next_ckpt = done_pts + ckpt_stride

        # Pre-allocate batch templates on GPU
        base_batched = [t.unsqueeze(0).expand(chunk_bs, *t.shape).contiguous() for t in base_tensors]

        while done_pts < total_pts:
            cur_bs = min(chunk_bs, total_pts - done_pts)
            lin_idx = torch.arange(done_pts, done_pts + cur_bs, device=device, dtype=torch.long)
            # Decode base-M digits for each of the k variable dimensions
            digits = []
            rem = lin_idx
            for _ in range(k):
                digits.append(rem % grid_m)
                rem = rem // grid_m
            digits.reverse()

            x_batch = [b[:cur_bs].clone() if i == 0 else b[:cur_bs] for i, b in enumerate(base_batched)]
            batch_rows = torch.arange(cur_bs, device=device, dtype=torch.long)
            for dim_j, coord in enumerate(var_coords):
                vals = grid_vals[digits[dim_j]]
                idx_tuple = (batch_rows,) + coord
                x_batch[0][idx_tuple] = vals

            with torch.no_grad():
                diffs = _out_linf_batch(p1(*x_batch), p2(*x_batch))
            cmax = float(diffs.max().item())
            if cmax > max_enum_diff:
                max_enum_diff = cmax
            done_pts += cur_bs

            if done_pts >= next_ckpt or done_pts >= total_pts:
                next_ckpt = done_pts + ckpt_stride
                progress["done_pts"] = done_pts
                progress["max_enum_diff"] = max_enum_diff
                base_row["_progress"] = progress
                base_row["num_enumerated_inputs"] = done_pts
                base_row["enumerated_max_discrepancy"] = max_enum_diff
                store.save(config_id, base_row)

        abs_over = float(cert_bound - max_enum_diff)
        if max_enum_diff == 0.0:
            if cert_bound == 0.0:
                tight_ratio: Any = 1.0
                zflag = "exact_zero_both"
            else:
                tight_ratio = "inf"
                zflag = "zero_observed_positive_bound"
        else:
            tight_ratio = float(cert_bound / max_enum_diff)
            zflag = "ok"

        base_row.update({
            "status": "completed",
            "failure_reason": "",
            "num_enumerated_inputs": int(total_pts),
            "enumerated_max_discrepancy": float(max_enum_diff),
            "certified_upper_bound": float(cert_bound),
            "absolute_overapproximation": abs_over,
            "tightness_ratio": tight_ratio,
            "zero_denom_flag": zflag,
            "bound_covers_enumerated": bool(cert_bound >= max_enum_diff),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        })
        base_row.pop("_progress", None)
        store.save(config_id, base_row)
        store.rebuild_csv(csv_path, sort_keys=RQ2_SORT)
        return base_row

    except Exception as exc:
        base_row["status"] = "failed"
        base_row["failure_reason"] = f"{type(exc).__name__}: {str(exc).strip()[:400]}"
        base_row["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        base_row["_traceback"] = traceback.format_exc()[-1500:]
        store.save(config_id, base_row)
        store.rebuild_csv(csv_path, sort_keys=RQ2_SORT)
        return base_row
