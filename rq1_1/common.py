"""Shared infrastructure for Section 3.3 (RQ1.1: Understanding Semantic Drift).

Provides:
- Deterministic seeding and strict FP32 configuration
- Box input domain validation and witness persistence/replay
- Exact L-inf output error measurement (computed in float64)
- Two-phase evaluation protocol:
    Phase 1: Ordinary inputs (held-out dataset samples for models; typical activations for kernels)
    Phase 2: Targeted input search under the exact same settings and comparison criterion
- Per-setting summary table generation (Markdown and JSON)
"""
from __future__ import annotations

import json
import os
import platform
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

SEED = 20261031


def set_deterministic(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(4, os.cpu_count() or 4))


def strict_fp32() -> None:
    """Disable TF32 so FP32 computations remain IEEE binary32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def hardware_summary(device: str = "cuda") -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "hostname": platform.node(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        info["gpu"] = torch.cuda.get_device_name(idx)
        info["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(idx)))
    return info


@dataclass
class BoxDomain:
    """Bounded box input domain D = prod_i [lo_i, hi_i]^{shape_i}."""
    name: str
    shapes: List[Tuple[int, ...]]   # without batch dim for models; full tensor shapes for kernels
    dtypes: List[torch.dtype]
    lo: float
    hi: float
    has_batch_dim: bool = True

    def contains(self, xs: Sequence[torch.Tensor]) -> bool:
        if len(xs) != len(self.shapes):
            return False
        for x, sh, dt in zip(xs, self.shapes, self.dtypes):
            expected = sh if not self.has_batch_dim else sh
            actual = tuple(x.shape[1:]) if self.has_batch_dim else tuple(x.shape)
            if actual != tuple(expected) or x.dtype != dt:
                return False
            xd = x.detach()
            if not torch.isfinite(xd).all():
                return False
            if (xd < self.lo).any() or (xd > self.hi).any():
                return False
        return True

    def clamp(self, xs: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, ...]:
        out = []
        for x, dt in zip(xs, self.dtypes):
            # lo and hi are exact in fp16/bf16/fp32 (0.0, 1.0, -1.0), so direct clamp stays exact
            y = x.to(dt).clamp(self.lo, self.hi)
            out.append(y)
        return tuple(out)

    def sample_uniform(
        self,
        batch_size: int = 1,
        gen: Optional[torch.Generator] = None,
        device: Optional[str] = None,
    ) -> Tuple[torch.Tensor, ...]:
        out = []
        for sh, dt in zip(self.shapes, self.dtypes):
            full_sh = (batch_size, *sh) if self.has_batch_dim else sh
            dev = device if device is not None else "cpu"
            u = torch.rand(full_sh, dtype=torch.float32, device=dev, generator=gen)
            y = (self.lo + u * (self.hi - self.lo)).to(dt).clamp(self.lo, self.hi)
            out.append(y)
        return tuple(out)

    def sample_normal_clipped(
        self,
        std: float,
        batch_size: int = 1,
        gen: Optional[torch.Generator] = None,
        device: Optional[str] = None,
    ) -> Tuple[torch.Tensor, ...]:
        out = []
        for sh, dt in zip(self.shapes, self.dtypes):
            full_sh = (batch_size, *sh) if self.has_batch_dim else sh
            dev = device if device is not None else "cpu"
            u = torch.randn(full_sh, dtype=torch.float32, device=dev, generator=gen) * std
            out.append(u.clamp(self.lo, self.hi).to(dt))
        return tuple(out)


def output_linf(o1: torch.Tensor, o2: torch.Tensor) -> float:
    """Exact L-inf difference ||o1 - o2||_inf computed in float64."""
    a = o1.detach().to(torch.float64).reshape(-1)
    b = o2.detach().to(torch.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Output shape mismatch: {tuple(o1.shape)} vs {tuple(o2.shape)}")
    same = (a == b) | (torch.isnan(a) & torch.isnan(b))
    diff = torch.where(same, torch.zeros_like(a), (a - b).abs())
    diff = torch.nan_to_num(diff, nan=float("inf"))
    return float(diff.max().item())


def output_per_sample_linf(o1: torch.Tensor, o2: torch.Tensor) -> torch.Tensor:
    """Per-batch-item L-inf error, shape [B]."""
    a = o1.detach().to(torch.float64).flatten(1)
    b = o2.detach().to(torch.float64).flatten(1)
    same = (a == b) | (torch.isnan(a) & torch.isnan(b))
    diff = torch.where(same, torch.zeros_like(a), (a - b).abs())
    diff = torch.nan_to_num(diff, nan=float("inf"))
    return diff.max(dim=1).values


def top2_info(logits_1d: torch.Tensor) -> Dict[str, Any]:
    v, idx = torch.topk(logits_1d.detach().to(torch.float64).reshape(-1), k=2)
    return {
        "top1_class": int(idx[0].item()),
        "top2_class": int(idx[1].item()),
        "top1_logit": float(v[0].item()),
        "top2_logit": float(v[1].item()),
        "top2_margin": float((v[0] - v[1]).item()),
    }


def save_witness(
    path: str,
    setting_id: str,
    inputs: Sequence[torch.Tensor],
    metadata: Dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "setting_id": setting_id,
        "inputs": [x.detach().cpu().contiguous() for x in inputs],
        "metadata": metadata,
    }
    torch.save(payload, path)


def verify_witness_classifier(
    ref_fn: Callable,
    opt_fn: Callable,
    xs: Sequence[torch.Tensor],
    domain: BoxDomain,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Deterministically replay a classifier witness twice on ref_fn and opt_fn."""
    in_dom = domain.contains(xs)
    dxs = tuple(x.to(device) for x in xs)
    with torch.no_grad():
        r1 = ref_fn(*dxs)
        r2 = ref_fn(*dxs)
        o1 = opt_fn(*dxs)
        o2 = opt_fn(*dxs)
    det_ref = bool(torch.equal(r1, r2))
    det_opt = bool(torch.equal(o1, o2))
    err = output_linf(r1, o1)
    r_info = top2_info(r1[0])
    o_info = top2_info(o1[0])
    flip = r_info["top1_class"] != o_info["top1_class"]
    return {
        "in_domain": in_dom,
        "deterministic_ref": det_ref,
        "deterministic_opt": det_opt,
        "deterministic": det_ref and det_opt,
        "discrepancy_reproduced": bool(in_dom and det_ref and det_opt and flip),
        "max_abs_error": err,
        "ref_top1": r_info["top1_class"],
        "opt_top1": o_info["top1_class"],
        "ref_top2_margin": r_info["top2_margin"],
        "opt_top2_margin": o_info["top2_margin"],
        "ref_info": r_info,
        "opt_info": o_info,
    }


def verify_witness_kernel(
    ref_fn: Callable,
    opt_fn: Callable,
    xs: Sequence[torch.Tensor],
    domain: BoxDomain,
    tolerance: float,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Deterministically replay a standalone kernel witness twice on ref_fn and opt_fn."""
    in_dom = domain.contains(xs)
    dxs = tuple(x.to(device) for x in xs)
    with torch.no_grad():
        r1 = ref_fn(*dxs)
        r2 = ref_fn(*dxs)
        o1 = opt_fn(*dxs)
        o2 = opt_fn(*dxs)
    det_ref = bool(torch.equal(r1, r2))
    det_opt = bool(torch.equal(o1, o2))
    err = output_linf(r1, o1)
    a = r1.detach().to(torch.float64).reshape(-1)
    b = o1.detach().to(torch.float64).reshape(-1)
    diff = (a - b).abs()
    worst_flat = int(torch.nan_to_num(diff, nan=float("inf")).argmax().item())
    scale = float(a.abs().max().clamp(min=1e-30).item())
    exceeds = err > tolerance
    return {
        "in_domain": in_dom,
        "deterministic_ref": det_ref,
        "deterministic_opt": det_opt,
        "deterministic": det_ref and det_opt,
        "discrepancy_reproduced": bool(in_dom and det_ref and det_opt and exceeds),
        "max_abs_error": err,
        "max_rel_error": err / scale,
        "tolerance": tolerance,
        "worst_flat_index": worst_flat,
        "ref_val_at_worst": float(a[worst_flat].item()),
        "opt_val_at_worst": float(b[worst_flat].item()),
    }


def targeted_search_classifier(
    ref_fn: Callable,
    opt_fn: Callable,
    domain: BoxDomain,
    ordinary_samples: Sequence[Tuple[Tuple[torch.Tensor, ...], int]],
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    seed: int = SEED,
    device: str = "cuda",
    eager_model: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    """Targeted search for a reproducible top-1 prediction flip within domain D.

    Phases (every (ref_fn, opt_fn) call counts toward `budget`):
      1. random_fuzz: `random_fuzz_evals` uniform random inputs in D (captures random fuzzing).
      2. boundary_bisection: bisects convex interpolation segments x(t) = (1-t) x_a + t x_b
         between ordinary inputs with distinct top-1 predictions to zoom directly onto the
         decision boundary where top-1 vs top-2 margin -> 0.
      3. gradient_margin: if no flip yet and eager_model is provided, minimizes |z_1 - z_2|
         inside D via projected gradient steps with decaying step sizes.
    """
    gen = torch.Generator().manual_seed(seed + 101)
    evals = 0
    best_err = -1.0
    fuzz_max_err = -1.0
    fuzz_consistent = 0
    fuzz_total = 0

    found_witness = None
    found_phase = "none"
    found_eval_idx = -1
    found_verify = None
    min_margin_seen = float("inf")
    min_margin_xs = None

    def evaluate(xs: Tuple[torch.Tensor, ...], phase: str) -> Tuple[int, int, float, float]:
        nonlocal evals, best_err, found_witness, found_phase, found_eval_idx, found_verify
        nonlocal min_margin_seen, min_margin_xs
        assert domain.contains(xs), f"Candidate outside domain {domain.name}"
        dxs = tuple(x.to(device) for x in xs)
        with torch.no_grad():
            r = ref_fn(*dxs)
            o = opt_fn(*dxs)
        evals += 1
        err = output_linf(r, o)
        if err > best_err:
            best_err = err
        ri = top2_info(r[0])
        oi = top2_info(o[0])
        if ri["top2_margin"] < min_margin_seen:
            min_margin_seen = ri["top2_margin"]
            min_margin_xs = tuple(x.detach().cpu().clone() for x in xs)
        if ri["top1_class"] != oi["top1_class"] and found_witness is None:
            v = verify_witness_classifier(ref_fn, opt_fn, xs, domain, device=device)
            if v["discrepancy_reproduced"]:
                found_witness = tuple(x.detach().cpu().clone() for x in xs)
                found_phase = phase
                found_eval_idx = evals
                found_verify = v
        return ri["top1_class"], oi["top1_class"], err, ri["top2_margin"]

    # Phase 1: Uniform random fuzzing in D
    n_fuzz = min(random_fuzz_evals, budget)
    for _ in range(n_fuzz):
        xs = domain.sample_uniform(batch_size=1, gen=gen)
        rc, oc, err, _ = evaluate(xs, "random_fuzz")
        fuzz_total += 1
        if rc == oc:
            fuzz_consistent += 1
        if err > fuzz_max_err:
            fuzz_max_err = err

    # Phase 2: Boundary interpolation bisection between ordinary inputs of distinct classes
    if found_witness is None and evals < budget:
        # Group ordinary samples by ref predicted class
        by_class: Dict[int, List[Tuple[torch.Tensor, ...]]] = {}
        for xs_item, pred_cls in ordinary_samples:
            by_class.setdefault(int(pred_cls), []).append(xs_item)
        classes = sorted(by_class.keys())
        pairs: List[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]] = []
        rng = random.Random(seed + 202)
        if len(classes) >= 2:
            for _ in range(80):
                c1, c2 = rng.sample(classes, 2)
                pairs.append((rng.choice(by_class[c1]), rng.choice(by_class[c2])))
        else:
            # Fallback: random domain pairs
            for _ in range(40):
                pairs.append((domain.sample_uniform(1, gen), domain.sample_uniform(1, gen)))

        for xa, xb in pairs:
            if found_witness is not None or evals >= budget:
                break
            ca, _, _, _ = evaluate(xa, "boundary_bisection")
            if found_witness is not None or evals >= budget:
                break
            cb, _, _, _ = evaluate(xb, "boundary_bisection")
            if found_witness is not None or evals >= budget:
                break
            if ca == cb:
                continue

            lo_t, hi_t = 0.0, 1.0
            c_lo = ca
            # Bisect up to 28 steps (reaches float32 precision ~3.7e-9)
            for _ in range(28):
                if found_witness is not None or evals >= budget:
                    break
                mid_t = 0.5 * (lo_t + hi_t)
                xm = domain.clamp(
                    tuple(((1.0 - mid_t) * a.to(torch.float64) + mid_t * b.to(torch.float64)).to(a.dtype)
                          for a, b in zip(xa, xb))
                )
                cm, _, _, margin = evaluate(xm, "boundary_bisection")
                if found_witness is not None:
                    break
                if cm == c_lo:
                    lo_t = mid_t
                else:
                    hi_t = mid_t
                if hi_t - lo_t < 1e-8:
                    break

            # Fine micro-grid around [lo_t, hi_t] (including intermediate float32 values)
            if found_witness is None and evals < budget:
                for k in range(1, 8):
                    if found_witness is not None or evals >= budget:
                        break
                    t = lo_t + (hi_t - lo_t) * (k / 8.0)
                    xm = domain.clamp(
                        tuple(((1.0 - t) * a.to(torch.float64) + t * b.to(torch.float64)).to(a.dtype)
                              for a, b in zip(xa, xb))
                    )
                    evaluate(xm, "boundary_bisection")

    # Phase 3: Gradient-guided margin minimization (if still not found)
    if found_witness is None and evals < budget and eager_model is not None and min_margin_xs is not None:
        x_cur = tuple(x.to(device).clone().detach() for x in min_margin_xs)
        step = 1e-2
        while found_witness is None and evals < budget:
            x_req = tuple(x.clone().detach().requires_grad_(True) for x in x_cur)
            with torch.enable_grad():
                logits = eager_model(*x_req)[0].reshape(-1)
                top2_v, _ = torch.topk(logits, k=2)
                margin_loss = (top2_v[0] - top2_v[1]).abs()
                grads = torch.autograd.grad(margin_loss, x_req, allow_unused=True)
            cand = []
            for x, g in zip(x_cur, grads):
                if g is None:
                    cand.append(x.detach())
                else:
                    gn = g.detach()
                    g_norm = gn.abs().max().clamp(min=1e-12)
                    cand.append(x.detach() - step * (gn / g_norm))
            x_next = domain.clamp(tuple(c.cpu() for c in cand))
            _, _, _, m_next = evaluate(x_next, "gradient_margin")
            if m_next < min_margin_seen * 1.5:
                x_cur = tuple(x.to(device) for x in x_next)
            step *= 0.85
            if step < 1e-7:
                step = 1e-3

    return {
        "budget": budget,
        "evals_used": evals,
        "random_fuzz_evals": fuzz_total,
        "random_fuzz_consistent_count": fuzz_consistent,
        "random_fuzz_consistency_rate": (fuzz_consistent / fuzz_total) if fuzz_total else 1.0,
        "random_fuzz_max_abs_error": fuzz_max_err,
        "discrepancy_found": found_witness is not None,
        "phase_found": found_phase,
        "evals_to_first_discrepancy": found_eval_idx if found_witness is not None else None,
        "max_abs_error": best_err,
        "min_margin_seen": min_margin_seen,
        "witness": found_witness,
        "witness_verification": found_verify,
    }


def targeted_search_kernel(
    ref_fn: Callable,
    opt_fn: Callable,
    domain: BoxDomain,
    tolerance: float,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    seed: int = SEED,
    device: str = "cuda",
    structured_candidates_fn: Optional[Callable[[BoxDomain, torch.Generator], List[Tuple[str, Tuple[torch.Tensor, ...]]]]] = None,
) -> Dict[str, Any]:
    """Targeted search for a reproducible numerical discrepancy > tolerance on standalone kernels.

    Phases (every (ref_fn, opt_fn) call counts toward `budget`):
      1. random_fuzz: `random_fuzz_evals` uniform samples in D.
      2. structured_stress: domain-valid numerical stress patterns (corners, cancellation,
         near-constant rows, aligned peaks, tile-boundary sign patterns).
      3. hill_climb: adaptive mutation search from top-4 highest-error candidates in D.
    """
    gen = torch.Generator(device=device).manual_seed(seed + 303)
    gen_cpu = torch.Generator().manual_seed(seed + 303)
    evals = 0
    best_err = -1.0
    best_xs = None
    best_phase = "none"
    fuzz_max_err = -1.0
    fuzz_consistent = 0
    fuzz_total = 0

    first_violation_eval = -1
    first_violation_phase = "none"
    pool: List[Tuple[float, Tuple[torch.Tensor, ...], str]] = []

    def evaluate(xs: Tuple[torch.Tensor, ...], phase: str) -> float:
        nonlocal evals, best_err, best_xs, best_phase, first_violation_eval, first_violation_phase
        dxs = tuple(x.to(device) if x.device.type != torch.device(device).type else x for x in xs)
        assert domain.contains(dxs), f"Candidate outside domain {domain.name}"
        with torch.no_grad():
            r = ref_fn(*dxs)
            o = opt_fn(*dxs)
        evals += 1
        err = output_linf(r, o)
        if err > best_err:
            best_err = err
            best_xs = tuple(x.detach().cpu().clone() for x in dxs)
            best_phase = phase
        if err > tolerance and first_violation_eval < 0:
            first_violation_eval = evals
            first_violation_phase = phase
        return err

    # Phase 1: Uniform random fuzzing in D
    n_fuzz = min(random_fuzz_evals, budget)
    for _ in range(n_fuzz):
        xs = domain.sample_uniform(batch_size=1, gen=gen, device=device)
        err = evaluate(xs, "random_fuzz")
        fuzz_total += 1
        if err <= tolerance:
            fuzz_consistent += 1
        if err > fuzz_max_err:
            fuzz_max_err = err
        if len(pool) < 8 or err > pool[-1][0]:
            pool.append((err, tuple(x.clone() for x in xs), "random_fuzz"))
            pool.sort(key=lambda t: -t[0])
            pool = pool[:8]

    # Phase 2: Structured numerical stress patterns in D
    if structured_candidates_fn is not None and evals < budget:
        for tag, xs in structured_candidates_fn(domain, gen_cpu):
            if evals >= budget:
                break
            dxs = domain.clamp(tuple(x.to(device) for x in xs))
            err = evaluate(dxs, f"structured:{tag}")
            pool.append((err, tuple(x.clone() for x in dxs), f"structured:{tag}"))
            pool.sort(key=lambda t: -t[0])
            pool = pool[:8]

    # Also try generic extremal corners in D
    n_corners = min(64, max(0, budget - evals))
    for _ in range(n_corners):
        if evals >= budget:
            break
        xs = domain.clamp(
            tuple(
                torch.where(
                    torch.rand((1, *sh) if domain.has_batch_dim else sh, device=device, generator=gen) < 0.5,
                    torch.tensor(domain.lo, dtype=dt, device=device),
                    torch.tensor(domain.hi, dtype=dt, device=device),
                )
                for sh, dt in zip(domain.shapes, domain.dtypes)
            )
        )
        err = evaluate(xs, "corners")
        if err > pool[-1][0]:
            pool.append((err, tuple(x.clone() for x in xs), "corners"))
            pool.sort(key=lambda t: -t[0])
            pool = pool[:8]

    # Phase 3: Adaptive hill climbing from top-4 fronts (fully on GPU!)
    pool.sort(key=lambda t: -t[0])
    fronts = [[e, tuple(x.clone() for x in xs)] for e, xs, _ in pool[:4]]
    climb_steps_after_violation = 0
    k = 0
    while evals < budget and fronts:
        if first_violation_eval > 0 and climb_steps_after_violation >= 128:
            break
        fr = fronts[k % len(fronts)]
        k += 1
        move = int(torch.randint(0, 4, (1,), device=device, generator=gen).item())
        new_xs = []
        for x, dt in zip(fr[1], domain.dtypes):
            frac = float(torch.rand(1, device=device, generator=gen).item()) * 0.12 + 0.005
            pick = torch.rand(x.shape, device=device, generator=gen) < frac
            if move == 0:  # push to box corners
                val = torch.where(
                    torch.rand(x.shape, device=device, generator=gen) < 0.5,
                    torch.tensor(domain.lo, dtype=dt, device=device),
                    torch.tensor(domain.hi, dtype=dt, device=device),
                )
            elif move == 1:  # sign flip (triggers cancellation)
                val = -x
            elif move == 2:  # uniform resample
                val = (domain.lo + torch.rand(x.shape, dtype=torch.float32, device=device, generator=gen) * (domain.hi - domain.lo)).to(dt)
            else:  # small perturbation / ULP jitter
                scale = float(10.0 ** (-torch.rand(1, device=device, generator=gen).item() * 5.0 - 1.0))
                val = (x.to(torch.float32) + torch.randn(x.shape, dtype=torch.float32, device=device, generator=gen) * scale).to(dt)
            new_xs.append(torch.where(pick, val, x))
        cand = domain.clamp(new_xs)
        err = evaluate(cand, "hill_climb")
        if first_violation_eval > 0:
            climb_steps_after_violation += 1
        if err >= fr[0]:
            fr[0], fr[1] = err, cand

    # Verify best witness if it exceeds tolerance
    verify = None
    discrepancy_found = False
    if best_xs is not None and best_err > tolerance:
        verify = verify_witness_kernel(ref_fn, opt_fn, best_xs, domain, tolerance, device=device)
        discrepancy_found = bool(verify["discrepancy_reproduced"])

    return {
        "budget": budget,
        "evals_used": evals,
        "random_fuzz_evals": fuzz_total,
        "random_fuzz_consistent_count": fuzz_consistent,
        "random_fuzz_consistency_rate": (fuzz_consistent / fuzz_total) if fuzz_total else 1.0,
        "random_fuzz_max_abs_error": fuzz_max_err,
        "discrepancy_found": discrepancy_found,
        "phase_found": best_phase if discrepancy_found else "none",
        "first_violation_phase": first_violation_phase if discrepancy_found else "none",
        "evals_to_first_discrepancy": first_violation_eval if discrepancy_found else None,
        "max_abs_error": best_err,
        "witness": best_xs if discrepancy_found else None,
        "witness_verification": verify,
    }


@dataclass
class SettingResult:
    setting_id: str
    layer: str
    system: str
    program: str
    input_domain: str
    opt_config: str
    dtype: str
    comparison_criterion: str
    tolerance: Optional[float]
    ordinary_source: str
    ordinary_num_inputs: int
    ordinary_consistent_count: int
    ordinary_consistency_rate: float
    ordinary_max_abs_error: float
    ordinary_mean_max_abs_error: float
    targeted_budget: int
    targeted_evals_used: int
    targeted_random_fuzz_evals: int
    targeted_random_fuzz_consistent_count: int
    targeted_random_fuzz_max_abs_error: float
    targeted_discrepancy_found: bool
    targeted_phase_found: str
    targeted_evals_to_first_discrepancy: Optional[int]
    targeted_max_abs_error: float
    silent_drift: bool
    witness_path: Optional[str]
    witness_verification: Optional[Dict[str, Any]]
    compile_seconds: float
    eval_seconds: float
    hardware: Dict[str, Any]
    status: str = "completed"
    error: Optional[str] = None
    notes: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=False)


def format_summary_markdown(results: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "| ID | Layer | System | Program | Dtype | Criterion | Ordinary Consistency | Ord. Max Err | Targeted Search (Used/Budget) | Targeted Outcome | Targeted Max Err | Silent Drift? | Saved Witness |",
        "|---|---|---|---|---|---|---:|---:|---:|---|---:|---|---|",
    ]
    for r in results:
        if r.get("status") != "completed":
            lines.append(
                f"| **{r.get('setting_id', '?')}** | {r.get('layer', '-')} | {r.get('system', '-')} | "
                f"{r.get('program', '-')} | {r.get('dtype', '-')} | {r.get('comparison_criterion', '-')} | "
                f"FAILED | - | - | {str(r.get('error', 'error'))[:40]} | - | - | - |"
            )
            continue
        ord_c = r["ordinary_consistent_count"]
        ord_n = r["ordinary_num_inputs"]
        ord_pct = 100.0 * r["ordinary_consistency_rate"]
        ord_str = f"{ord_c}/{ord_n} ({ord_pct:.2f}%)"
        t_str = f"{r['targeted_evals_used']}/{r['targeted_budget']}"
        outcome = f"Discrepancy ({r['targeted_phase_found']})" if r["targeted_discrepancy_found"] else "No discrepancy"
        silent = "**YES**" if r["silent_drift"] else "No"
        wit = f"`{r['witness_path']}`" if r.get("witness_path") else "—"
        lines.append(
            f"| **{r['setting_id']}** | {r['layer']} | {r['system']} | {r['program']} | {r['dtype']} | "
            f"{r['comparison_criterion']} | {ord_str} | {r['ordinary_max_abs_error']:.3e} | "
            f"{t_str} | {outcome} | {r['targeted_max_abs_error']:.3e} | {silent} | {wit} |"
        )
    return "\n".join(lines) + "\n"
