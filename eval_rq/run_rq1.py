"""RQ1 (Soundness): Extensive Differential Fuzzing + Per-Sample Certification.

Supports both compiler-based models (CV & NLP) and language-based GPU kernels
(Triton & TileLang), with periodic atomic checkpointing and full resumption.
"""
from __future__ import annotations

import math
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from eval_rq.checkpoint import CKPT_ROOT, EVAL_DIR, RQ1_COLUMNS, CheckpointStore  # noqa: E402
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

RQ1_CSV = os.path.join(EVAL_DIR, "RQ1.csv")
RQ1_SORT = ("paradigm", "certification_setting", "subject_category", "subject_id", "opt_system")


def _out_linf_batch(y1: Any, y2: Any) -> torch.Tensor:
    """Return per-sample L_inf discrepancy tensor of shape [B]."""
    t1 = y1[0] if isinstance(y1, (tuple, list)) else y1
    t2 = y2[0] if isinstance(y2, (tuple, list)) else y2
    diff = (t1.double() - t2.double()).abs()
    if diff.dim() == 0:
        return diff.unsqueeze(0)
    return diff.reshape(diff.shape[0], -1).amax(dim=1)


def _out_linf_single(y1: Any, y2: Any) -> float:
    t1 = y1[0] if isinstance(y1, (tuple, list)) else y1
    t2 = y2[0] if isinstance(y2, (tuple, list)) else y2
    return float((t1.double() - t2.double()).abs().max().item())


def _sample_structured_continuous(
    domain: utils.InputDomain,
    gen: torch.Generator,
    device: str,
) -> List[Tuple[str, Tuple[torch.Tensor, ...]]]:
    """Generate structured corner, cancellation, tie, and alternating-sign inputs."""
    cands: List[Tuple[str, Tuple[torch.Tensor, ...]]] = []
    shapes = domain.shapes
    los = [float(torch.as_tensor(l).min().item()) for l in domain.lower]
    his = [float(torch.as_tensor(u).max().item()) for u in domain.upper]
    mids = [0.5 * (l + h) for l, h in zip(los, his)]

    # 1. All-lo, all-hi, all-mid
    cands.append(("all_lo", tuple(torch.full((1, *s), l, dtype=dt, device=device) for s, dt, l in zip(shapes, domain.dtypes, los))))
    cands.append(("all_hi", tuple(torch.full((1, *s), h, dtype=dt, device=device) for s, dt, h in zip(shapes, domain.dtypes, his))))
    cands.append(("all_mid", tuple(torch.full((1, *s), m, dtype=dt, device=device) for s, dt, m in zip(shapes, domain.dtypes, mids))))

    # 2. Alternating hi/lo along last dim and split-4 boundaries (targets split-K & parallel reductions)
    alt_last = []
    split4 = []
    half_cancel = []
    for s, dt, l, h in zip(shapes, domain.dtypes, los, his):
        flat_n = int(np.prod(s))
        idx = torch.arange(flat_n)
        t_alt = torch.where((idx % 2) == 0, torch.tensor(h, dtype=dt), torch.tensor(l, dtype=dt)).reshape(1, *s).to(device)
        alt_last.append(t_alt)

        chunk = max(flat_n // 4, 1)
        t_sp = torch.where(((idx // chunk) % 2) == 0, torch.tensor(h, dtype=dt), torch.tensor(l, dtype=dt)).reshape(1, *s).to(device)
        split4.append(t_sp)

        t_hc = torch.full((flat_n,), h * 0.99, dtype=dt)
        t_hc[flat_n // 2:] = l * 0.99 if l < 0 else (l + 0.01 * (h - l))
        half_cancel.append(t_hc.reshape(1, *s).to(device))
    cands.append(("alt_parity", tuple(alt_last)))
    cands.append(("split4_alt", tuple(split4)))
    cands.append(("half_cancel", tuple(half_cancel)))

    # 3. Perturbed split-K cancellation (first quarter +, second quarter -, rest small)
    pert = []
    for s, dt, l, h in zip(shapes, domain.dtypes, los, his):
        flat_n = int(np.prod(s))
        q = max(flat_n // 4, 1)
        t = torch.full((flat_n,), mids[0], dtype=dt)
        t[:q] = h
        t[q:2 * q] = l
        t[2 * q:3 * q] = l + 0.51 * (h - l)
        t[3 * q:] = l + 0.49 * (h - l)
        pert.append(t.reshape(1, *s).to(device))
    cands.append(("splitk_cancel_perturbed", tuple(pert)))

    # 4. Random +/- extreme corners (8 samples)
    for i in range(8):
        xs = []
        for s, dt, l, h in zip(shapes, domain.dtypes, los, his):
            u = torch.rand((1, *s), generator=gen)
            xs.append(torch.where(u < 0.5, torch.tensor(l, dtype=dt), torch.tensor(h, dtype=dt)).to(device))
        cands.append((f"corner_{i}", tuple(xs)))

    # 5. Softmax / attention near-tie & ULP boundary perturbations
    for eps_d in (1e-4, 1e-3, 1e-2, 0.05):
        xs = []
        for s, dt, l, h in zip(shapes, domain.dtypes, los, his):
            flat_n = int(np.prod(s))
            t = torch.full((flat_n,), h, dtype=dt)
            t[1::2] = max(l, h - eps_d * (h - l))
            xs.append(t.reshape(1, *s).to(device))
        cands.append((f"ulp_tie_{eps_d:g}", tuple(xs)))

    # 6. High-frequency sinusoidal / checkerboard
    for freq in (1.0, 7.0, 31.0):
        xs = []
        for s, dt, l, h in zip(shapes, domain.dtypes, los, his):
            flat_n = int(np.prod(s))
            ang = torch.linspace(0.0, freq * math.pi, flat_n)
            v = l + 0.5 * (1.0 + torch.sin(ang)) * (h - l)
            xs.append(v.to(dt).reshape(1, *s).to(device))
        cands.append((f"sin_f{freq:g}", tuple(xs)))

    return cands


def _sample_structured_tokens(
    domain: utils.InputDomain,
    gen: torch.Generator,
    device: str,
) -> List[Tuple[str, Tuple[torch.Tensor, ...]]]:
    """Generate structured token sequences for NLP models."""
    cands: List[Tuple[str, Tuple[torch.Tensor, ...]]] = []
    vocab = int(domain.meta.get("vocab_size", 30000))
    seq_len = int(domain.shapes[0][0])
    hi_tok = max(min(vocab - 5, 29000), 100)

    def _mk(ids_1d: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        ids = ids_1d.reshape(1, seq_len).to(torch.long).to(device)
        mask = torch.ones((1, seq_len), dtype=torch.long, device=device)
        if len(domain.shapes) == 2:
            return (ids, mask)
        return (ids, mask, torch.zeros((1, seq_len), dtype=torch.long, device=device))

    for tok in (101, 1000, 2000, 5000, hi_tok // 2, hi_tok):
        cands.append((f"repeat_tok_{tok}", _mk(torch.full((seq_len,), tok, dtype=torch.long))))
    cands.append(("ascending_tok", _mk(torch.arange(100, 100 + seq_len, dtype=torch.long) % hi_tok)))
    cands.append(("alt_pair_tok", _mk(torch.where(torch.arange(seq_len) % 2 == 0, 1000, hi_tok))))
    for i in range(12):
        r = torch.randint(100, hi_tok, (seq_len,), generator=gen, dtype=torch.long)
        cands.append((f"rand_tok_{i}", _mk(r)))
    return cands


def _draw_random_batch(
    domain: utils.InputDomain,
    batch_size: int,
    gen: torch.Generator,
    device: str,
    mode: str = "uniform",
) -> Tuple[torch.Tensor, ...]:
    is_token = (domain.kind == "finite_integer_vector")
    if is_token:
        vocab = int(domain.meta.get("vocab_size", 30000))
        hi_tok = max(min(vocab - 5, 29000), 100)
        seq_len = int(domain.shapes[0][0])
        ids = torch.randint(100, hi_tok, (batch_size, seq_len), generator=gen, dtype=torch.long).to(device)
        mask = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
        if len(domain.shapes) == 2:
            return (ids, mask)
        return (ids, mask, torch.zeros((batch_size, seq_len), dtype=torch.long, device=device))

    xs = []
    for shape, dt, lo_v, hi_v in zip(domain.shapes, domain.dtypes, domain.lower, domain.upper):
        lo = float(torch.as_tensor(lo_v).min().item())
        hi = float(torch.as_tensor(hi_v).max().item())
        if mode == "uniform":
            u = torch.rand((batch_size, *shape), generator=gen, dtype=torch.float32)
            t = lo + u * (hi - lo)
        elif mode == "corner_mix":
            u = torch.rand((batch_size, *shape), generator=gen, dtype=torch.float32)
            t = torch.where(u < 0.5, torch.tensor(lo), torch.tensor(hi))
            noise = (torch.rand((batch_size, *shape), generator=gen) - 0.5) * 0.05 * (hi - lo)
            t = (t + noise).clamp(lo, hi)
        else:  # beta-like / boundary-concentrated
            u = torch.randn((batch_size, *shape), generator=gen, dtype=torch.float32)
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo)
            t = (mid + half * torch.tanh(u * 1.5)).clamp(lo, hi)
        xs.append(t.to(dt).to(device))
    return tuple(xs)


def _spsa_grad_search(
    p1,
    p2,
    init_x: Tuple[torch.Tensor, ...],
    domain: utils.InputDomain,
    steps: int,
    gen: torch.Generator,
    device: str,
) -> Tuple[float, Tuple[torch.Tensor, ...], int]:
    """Projected SPSA gradient ascent maximizing ||P1(x) - P2(x)||_inf directly on
    compiled black-box/white-box GPU binaries."""
    los = [float(torch.as_tensor(l).min().item()) for l in domain.lower]
    his = [float(torch.as_tensor(u).max().item()) for u in domain.upper]
    x = tuple(t.clone().detach().to(device) for t in init_x)
    with torch.no_grad():
        best_diff = _out_linf_single(p1(*x), p2(*x))
    best_x = tuple(t.clone() for t in x)
    n_evals = 1

    for step in range(steps):
        c_k = 0.05 / ((step + 1) ** 0.25)
        lr = 0.12 / ((step + 1) ** 0.35)
        deltas = []
        x_plus, x_minus = [], []
        for t, l, h in zip(x, los, his):
            span = h - l
            d = torch.where(
                torch.rand(t.shape, generator=gen) < 0.5,
                torch.tensor(-1.0, dtype=t.dtype),
                torch.tensor(1.0, dtype=t.dtype),
            ).to(device)
            deltas.append(d)
            x_plus.append((t + c_k * span * d).clamp(l, h))
            x_minus.append((t - c_k * span * d).clamp(l, h))

        with torch.no_grad():
            f_plus = _out_linf_single(p1(*x_plus), p2(*x_plus))
            f_minus = _out_linf_single(p1(*x_minus), p2(*x_minus))
        n_evals += 2

        if f_plus > best_diff:
            best_diff = f_plus
            best_x = tuple(t.clone() for t in x_plus)
        if f_minus > best_diff:
            best_diff = f_minus
            best_x = tuple(t.clone() for t in x_minus)

        if f_plus != f_minus:
            sign = 1.0 if f_plus > f_minus else -1.0
            x = tuple(
                (t + lr * (h - l) * sign * d).clamp(l, h)
                for t, d, l, h in zip(x, deltas, los, his)
            )
            with torch.no_grad():
                f_cur = _out_linf_single(p1(*x), p2(*x))
            n_evals += 1
            if f_cur > best_diff:
                best_diff = f_cur
                best_x = tuple(t.clone() for t in x)
    return best_diff, best_x, n_evals


def _token_mutation_search(
    p1,
    p2,
    init_x: Tuple[torch.Tensor, ...],
    domain: utils.InputDomain,
    steps: int,
    gen: torch.Generator,
    device: str,
) -> Tuple[float, Tuple[torch.Tensor, ...], int]:
    """Hill-climbing token mutation search maximizing ||P1(x) - P2(x)||_inf for discrete NLP."""
    vocab = int(domain.meta.get("vocab_size", 30000))
    hi_tok = max(min(vocab - 5, 29000), 100)
    x = tuple(t.clone().to(device) for t in init_x)
    with torch.no_grad():
        best_diff = _out_linf_single(p1(*x), p2(*x))
    best_x = tuple(t.clone() for t in x)
    n_evals = 1
    seq_len = x[0].shape[1]

    for _ in range(steps):
        cand_ids = x[0].clone()
        k_mut = max(1, seq_len // 8)
        pos = torch.randint(0, seq_len, (k_mut,), generator=gen)
        new_toks = torch.randint(100, hi_tok, (k_mut,), generator=gen, dtype=torch.long).to(device)
        cand_ids[0, pos] = new_toks
        cand = (cand_ids,) + x[1:]
        with torch.no_grad():
            f_val = _out_linf_single(p1(*cand), p2(*cand))
        n_evals += 1
        if f_val >= best_diff:
            best_diff = f_val
            best_x = tuple(t.clone() for t in cand)
            x = cand
    return best_diff, best_x, n_evals


def _certify_single_sample(
    rt_cert: Optional[RuntimeCertifier],
    p1,
    p2,
    domain: utils.InputDomain,
    cfg: Dict[str, Any],
    sample: Tuple[torch.Tensor, ...],
) -> Tuple[float, int, int, int, str]:
    """Certify one concrete sample (with batch dim 1) and return
    `(bound, aux_kernels, n_ident, n_div, assumptions_digest)`."""
    if rt_cert is not None:
        res = rt_cert.certify_sample(*sample, mode="tight")
        if res.status not in ("verified", "bounded") or res.certified_bound is None or not math.isfinite(res.certified_bound):
            raise RuntimeError(f"RuntimeCertifier inconclusive: {res.detail}")
        import hashlib
        dig = hashlib.sha256("\n".join(sorted(res.assumptions)).encode()).hexdigest()[:16]
        return (
            float(res.certified_bound),
            int(res.n_aux_kernels_used),
            int(res.n_identical_skipped),
            int(res.n_divergent_certified),
            dig,
        )

    # Fallback: static point-domain certification via TensorProgramCertifier
    s_nobatch = tuple(t[0].detach().cpu() for t in sample)
    pt_dom = utils.local_domain(domain, s_nobatch, radius=0.0)
    cfg_pt = dict(cfg)
    cfg_pt["example_inputs"] = sample
    cert = TensorProgramCertifier(p1, p2, pt_dom, cfg_pt)
    res = cert.certify()
    if res.status not in ("verified", "bounded") or res.certified_bound is None or not math.isfinite(res.certified_bound):
        raise RuntimeError(f"Point certifier inconclusive: {res.inconclusive_reason} {res.detail}")
    return float(res.certified_bound), 0, 0, len(res.match.units), res.assumptions_digest


def run_rq1_task(
    task: Dict[str, Any],
    *,
    device: str = "cuda",
    cache_dir: str = DEFAULT_CACHE_DIR,
    ckpt_root: str = CKPT_ROOT,
    csv_path: str = RQ1_CSV,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Execute one RQ1 configuration with full checkpointing & resumption."""
    store = CheckpointStore("rq1", RQ1_COLUMNS, root=ckpt_root)
    config_id = task["config_id"]
    if store.is_done(config_id):
        return store.load(config_id)

    t0 = time.perf_counter()
    hw = get_hardware_signature()
    paradigm = task["paradigm"]
    seed = int(task.get("seed", utils.SEED))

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
        "certification_mode": "per_sample_runtime_cert",
        "search_strategy": "",
        "search_budget": "",
        "random_seed": seed,
        "num_evaluated_inputs": 0,
        "num_certified_samples": 0,
        "certified_upper_bound": None,
        "certified_bound_median": None,
        "certified_bound_max": None,
        "max_observed_discrepancy": None,
        "observed_discrepancy_at_worst_certified": None,
        "num_bound_violations": 0,
        "observed_to_bound_ratio": None,
        "max_sample_observed_to_bound_ratio": None,
        "soundness_empirical_pass": "",
        "runtime_cert_aux_kernels": 0,
        "n_identical_units": 0,
        "n_divergent_units": 0,
        "elapsed_seconds": 0.0,
        "gpu_name": hw["gpu_name"],
        "assumptions_digest": "",
    }

    # Handle explicitly unsupported configurations (e.g., MLIR)
    if not task.get("supported", True):
        base_row["status"] = "unsupported"
        base_row["failure_reason"] = task.get("unsupported_reason", "Unsupported configuration")
        base_row["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        store.save(config_id, base_row)
        store.rebuild_csv(csv_path, sort_keys=RQ1_SORT)
        return base_row

    try:
        compilers.strict_fp32()
        utils.set_random_seed(seed, deterministic=True)

        if paradigm == "compiler":
            mspec: ModelSpec = MODEL_SPECS_BY_ID[task["subject_id"]]
            sspec: CompilerSettingSpec = SETTINGS_BY_ID[task["setting_id"]]
            model, domain, ex, _ = load_compiler_model_and_domain(mspec, device=device)
            p1, p2, _, _ = compile_pair_for_setting(mspec, sspec, model, ex, cache_dir=cache_dir)
            cfg = certifier_config_for_setting(sspec, mspec)
            n_rand, n_pgd_restarts, n_pgd_steps, n_cert = mspec.rq1_budget
            batchable = False  # TVM compiled executable has fixed B=1
            is_token = (mspec.category == "NLP")
        else:
            kspec: KernelSpec = KERNEL_SPECS_BY_ID[task["subject_id"]]
            model, p1, p2, domain, ex, _, _ = build_kernel_pair(kspec, device=device, cache_dir=cache_dir)
            cfg = {"method": "backsub", "check_extraction": True, "zonotope_generators": 0, "reference": "program_1"}
            n_rand, n_pgd_restarts, n_pgd_steps, n_cert = kspec.rq1_budget
            batchable = True
            is_token = False

        if smoke:
            n_rand = min(n_rand, 128)
            n_pgd_restarts = min(n_pgd_restarts, 2)
            n_pgd_steps = min(n_pgd_steps, 5)
            n_cert = min(n_cert, 5)

        base_row["input_shape"] = "; ".join(str(tuple(x.shape)) for x in ex)
        base_row["dtype"] = "; ".join(str(x.dtype).replace("torch.", "") for x in ex)
        if is_token:
            base_row["search_strategy"] = "structured_tokens+random_tokens+hillclimb_token_mutation"
            base_row["search_budget"] = f"structured=20,random={n_rand},mutations=3x25,cert_samples={n_cert}"
        else:
            base_row["search_strategy"] = "structured_adversarial+random_uniform_corner_beta+spsa_grad_ascent"
            base_row["search_budget"] = f"structured=22,random={n_rand},spsa={n_pgd_restarts}x{n_pgd_steps},cert_samples={n_cert}"

        # Prepare RuntimeCertifier once:
        # - ALL white-box TVM settings use TVM TIR+Relax compiler instrumentation (cached on disk!)
        # - ALL white-box Triton/TileLang kernels use in-kernel DSL auxiliary instrumentation!
        rt_cert: Optional[Any] = None
        if paradigm == "kernel":
            rt_cert = DSLRuntimeCertifier(
                kspec, model, p1, p2, ex, configure=cfg, verify_bitwise=True,
            )
            base_row["certification_mode"] = "runtime_cert_instrumented_dsl"
        else:
            do_inst = (
                getattr(p2, "compiler", None) == "tvm"
                and getattr(p1, "compiler", None) == "tvm"
            )
            try:
                rt_cert = RuntimeCertifier(
                    p1, p2, ex, configure=cfg,
                    instrument_kernels=do_inst,
                    verify_bitwise=True,
                )
                base_row["certification_mode"] = (
                    "runtime_cert_instrumented_tvm" if (do_inst and rt_cert.instrumented_p2 is not None)
                    else "runtime_cert_point_backsub"
                )
            except Exception:
                rt_cert = None
                base_row["certification_mode"] = "static_point_backsub"

        # Restore mid-run fuzzing state if resuming
        prev = store.load(config_id) or {}
        progress = prev.get("_progress") or {}
        done_rand = int(progress.get("done_rand", 0))
        done_struct = bool(progress.get("done_struct", False))
        done_grad = bool(progress.get("done_grad", False))
        total_evals = int(progress.get("total_evals", 0))
        max_obs = float(progress.get("max_obs", -1.0))

        worst_pt_path = store.tensor_path(config_id, "worst_input")
        worst_x: Optional[Tuple[torch.Tensor, ...]] = None
        if os.path.isfile(worst_pt_path):
            try:
                worst_x = tuple(t.to(device) for t in torch.load(worst_pt_path, map_location="cpu", weights_only=True))
            except Exception:
                worst_x = None

        top_pool: List[Tuple[float, Tuple[torch.Tensor, ...]]] = []
        if worst_x is not None and max_obs >= 0.0:
            top_pool.append((max_obs, worst_x))

        def _consider(diff_val: float, x_single: Tuple[torch.Tensor, ...]):
            nonlocal max_obs, worst_x
            if diff_val > max_obs:
                max_obs = diff_val
                worst_x = tuple(t.detach().clone() for t in x_single)
            if len(top_pool) < 8:
                top_pool.append((diff_val, tuple(t.detach().clone() for t in x_single)))
                top_pool.sort(key=lambda it: -it[0])
            elif diff_val > top_pool[-1][0]:
                top_pool[-1] = (diff_val, tuple(t.detach().clone() for t in x_single))
                top_pool.sort(key=lambda it: -it[0])

        gen = torch.Generator().manual_seed(seed)

        # Phase A: Structured adversarial inputs
        struct_cands = (
            _sample_structured_tokens(domain, gen, device)
            if is_token
            else _sample_structured_continuous(domain, gen, device)
        )
        if not done_struct:
            with torch.no_grad():
                for _, cand_x in struct_cands:
                    d = _out_linf_single(p1(*cand_x), p2(*cand_x))
                    total_evals += 1
                    _consider(d, cand_x)
            done_struct = True
            if worst_x is not None:
                torch.save(tuple(t.detach().cpu() for t in worst_x), worst_pt_path)
            base_row["_progress"] = {
                "done_struct": True, "done_rand": done_rand, "done_grad": done_grad,
                "total_evals": total_evals, "max_obs": max_obs,
            }
            store.save(config_id, base_row)

        # Phase B: Large-scale random sampling (batched on GPU for kernels)
        eval_bs = 128 if batchable else 1
        ckpt_every = 1000 if batchable else 250
        modes = ("uniform", "corner_mix", "beta_boundary") if not is_token else ("uniform",)
        next_ckpt = done_rand + ckpt_every
        while done_rand < n_rand:
            cur_bs = min(eval_bs, n_rand - done_rand)
            # Deterministic per-chunk generator so resumption reproduces exact stream
            g_chunk = torch.Generator().manual_seed(seed + 100003 + done_rand)
            m_name = modes[(done_rand // max(eval_bs, 1)) % len(modes)]
            xb = _draw_random_batch(domain, cur_bs, g_chunk, device, mode=m_name)
            with torch.no_grad():
                diffs = _out_linf_batch(p1(*xb), p2(*xb))
            b_max_idx = int(torch.argmax(diffs).item())
            b_max_val = float(diffs[b_max_idx].item())
            x_best_b = tuple(t[b_max_idx:b_max_idx + 1] for t in xb)
            _consider(b_max_val, x_best_b)
            total_evals += cur_bs
            done_rand += cur_bs

            if done_rand >= next_ckpt or done_rand >= n_rand:
                next_ckpt = done_rand + ckpt_every
                if worst_x is not None:
                    torch.save(tuple(t.detach().cpu() for t in worst_x), worst_pt_path)
                base_row["_progress"] = {
                    "done_struct": True, "done_rand": done_rand, "done_grad": done_grad,
                    "total_evals": total_evals, "max_obs": max_obs,
                }
                base_row["num_evaluated_inputs"] = total_evals
                base_row["max_observed_discrepancy"] = max_obs
                store.save(config_id, base_row)

        # Phase C: Gradient-based (SPSA) or token-mutation search starting from top fuzzed seeds
        if not done_grad:
            g_search = torch.Generator().manual_seed(seed + 999983)
            if not is_token and n_pgd_restarts > 0 and n_pgd_steps > 0:
                seeds_list = [x_s for _, x_s in top_pool[:max(1, n_pgd_restarts // 2)]]
                while len(seeds_list) < n_pgd_restarts:
                    seeds_list.append(_draw_random_batch(domain, 1, g_search, device, mode="uniform"))
                for init_x in seeds_list:
                    d_s, x_s, n_ev = _spsa_grad_search(p1, p2, init_x, domain, n_pgd_steps, g_search, device)
                    total_evals += n_ev
                    _consider(d_s, x_s)
            elif is_token:
                n_mut_starts = 2 if smoke else 3
                n_mut_steps = 8 if smoke else 25
                seeds_list = [x_s for _, x_s in top_pool[:n_mut_starts]]
                for init_x in seeds_list:
                    d_s, x_s, n_ev = _token_mutation_search(p1, p2, init_x, domain, n_mut_steps, g_search, device)
                    total_evals += n_ev
                    _consider(d_s, x_s)
            done_grad = True
            if worst_x is not None:
                torch.save(tuple(t.detach().cpu() for t in worst_x), worst_pt_path)
            base_row["_progress"] = {
                "done_struct": True, "done_rand": done_rand, "done_grad": True,
                "total_evals": total_evals, "max_obs": max_obs,
            }
            store.save(config_id, base_row)

        # Phase D: Per-sample certification across worst fuzzed inputs + diverse random samples
        cert_samples: List[Tuple[str, Tuple[torch.Tensor, ...]]] = []
        if worst_x is not None:
            cert_samples.append(("worst_fuzzed", worst_x))
        for i, (_, tx) in enumerate(top_pool[:5]):
            cert_samples.append((f"top_{i}", tx))
        for tag, sx in struct_cands[:4]:
            cert_samples.append((f"struct_{tag}", sx))
        g_cert = torch.Generator().manual_seed(seed + 555557)
        while len(cert_samples) < n_cert:
            rx = _draw_random_batch(domain, 1, g_cert, device, mode="uniform")
            cert_samples.append((f"rand_{len(cert_samples)}", rx))
        cert_samples = cert_samples[:n_cert]

        bounds: List[float] = []
        obs_vals: List[float] = []
        ratios: List[float] = []
        violations = 0
        aux_k = 0
        n_id_u = 0
        n_div_u = 0
        assump_dig = ""

        for idx_s, (stag, sx) in enumerate(cert_samples):
            with torch.no_grad():
                obs_s = _out_linf_single(p1(*sx), p2(*sx))
            bnd_s, ak, ni, nd, dig = _certify_single_sample(rt_cert, p1, p2, domain, cfg, sx)
            bounds.append(bnd_s)
            obs_vals.append(obs_s)
            aux_k = max(aux_k, ak)
            n_id_u = max(n_id_u, ni)
            n_div_u = max(n_div_u, nd)
            assump_dig = dig
            if obs_s > bnd_s:
                violations += 1
                vpath = store.tensor_path(config_id, f"violation_{idx_s}")
                torch.save({"sample": tuple(t.detach().cpu() for t in sx), "obs": obs_s, "bound": bnd_s, "tag": stag}, vpath)
            if bnd_s > 0.0:
                ratios.append(obs_s / bnd_s)
            elif obs_s == 0.0:
                ratios.append(0.0)
            else:
                ratios.append(float("inf"))

        worst_bnd = bounds[0]
        worst_obs_cert = obs_vals[0]
        worst_ratio = (worst_obs_cert / worst_bnd) if worst_bnd > 0.0 else (0.0 if worst_obs_cert == 0.0 else float("inf"))

        base_row.update({
            "status": "completed",
            "failure_reason": "",
            "num_evaluated_inputs": int(total_evals),
            "num_certified_samples": len(bounds),
            "certified_upper_bound": float(worst_bnd),
            "certified_bound_median": float(np.median(bounds)),
            "certified_bound_max": float(np.max(bounds)),
            "max_observed_discrepancy": float(max(max_obs, max(obs_vals))),
            "observed_discrepancy_at_worst_certified": float(worst_obs_cert),
            "num_bound_violations": int(violations),
            "observed_to_bound_ratio": float(worst_ratio),
            "max_sample_observed_to_bound_ratio": float(max(ratios)) if ratios else 0.0,
            "soundness_empirical_pass": (violations == 0),
            "runtime_cert_aux_kernels": int(aux_k),
            "n_identical_units": int(n_id_u),
            "n_divergent_units": int(n_div_u),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "assumptions_digest": assump_dig,
        })
        base_row.pop("_progress", None)
        store.save(config_id, base_row)
        store.rebuild_csv(csv_path, sort_keys=RQ1_SORT)
        return base_row

    except Exception as exc:
        base_row["status"] = "failed"
        base_row["failure_reason"] = f"{type(exc).__name__}: {str(exc).strip()[:400]}"
        base_row["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        base_row["_traceback"] = traceback.format_exc()[-1500:]
        store.save(config_id, base_row)
        store.rebuild_csv(csv_path, sort_keys=RQ1_SORT)
        return base_row
