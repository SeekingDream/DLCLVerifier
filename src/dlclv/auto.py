"""Automatic one-line certification API for DL compilers and GPU kernel DSLs.

Example usage:
    >>> import torch, dlclv
    >>> cert_prog = dlclv.wrap_certified(model, target="tvm", example_inputs=x)
    >>> y, res = cert_prog(x)
    >>> print(res.summary())
"""
from __future__ import annotations

import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .fast_cert import certify_prediction_invariance
from .runtime_cert import RuntimeCertificationResult, RuntimeCertifier


def _ensure_repo_root_on_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def _normalize_inputs(example_inputs: Any) -> Tuple[Any, ...]:
    import torch

    if isinstance(example_inputs, torch.Tensor):
        return (example_inputs,)
    if isinstance(example_inputs, (tuple, list)):
        return tuple(example_inputs)
    raise TypeError(f"example_inputs must be a Tensor or sequence of Tensors, got {type(example_inputs).__name__}")


def _parse_compiler_spec(spec: str, extra_options: Optional[Dict[str, Any]] = None) -> Tuple[str, Dict[str, Any]]:
    """Parse shorthand compiler specs like 'eager', 'tvm', 'tvm:opt0', 'tvm:opt2',
    'tvm:opt3', 'mlir', 'ort', 'ort:disable', 'ort:all', 'triton', 'tilelang'."""
    s = spec.strip().lower()
    opts: Dict[str, Any] = {}
    if s == "eager":
        return "eager", opts
    if s in ("tvm", "tvm:opt3"):
        opts = {"opt_level": 3, "fuse": True, "schedule": "reduction"}
        cname = "tvm"
    elif s == "tvm:opt2":
        opts = {"opt_level": 2, "fuse": True, "schedule": "fallback"}
        cname = "tvm"
    elif s == "tvm:opt0":
        opts = {"opt_level": 0, "fuse": False, "schedule": "fallback"}
        cname = "tvm"
    elif s in ("mlir", "iree", "mlir:o3"):
        opts = {"opt_level": "O3"}
        cname = "mlir"
    elif s in ("ort", "onnxruntime", "onnxruntime_gpu", "ort:all"):
        opts = {"graph_optimization": "all"}
        cname = "onnxruntime_gpu"
    elif s in ("ort:disable", "onnxruntime:disable", "onnxruntime_gpu:disable"):
        opts = {"graph_optimization": "disable"}
        cname = "onnxruntime_gpu"
    elif s in ("triton", "tilelang", "torch_compile", "tensorrt"):
        cname = s
    else:
        raise ValueError(
            f"Unknown compiler spec {spec!r}. Supported: eager, tvm[:opt0|opt2|opt3], "
            "mlir, ort[:disable|all], onnxruntime_gpu, triton, tilelang, torch_compile, tensorrt."
        )
    if extra_options:
        opts.update(extra_options)
    return cname, opts


def _compile_if_needed(
    model: Any,
    spec_or_prog: Any,
    example_inputs: Tuple[Any, ...],
    extra_options: Optional[Dict[str, Any]] = None,
) -> Any:
    if not isinstance(spec_or_prog, str):
        return spec_or_prog
    cname, opts = _parse_compiler_spec(spec_or_prog, extra_options)
    if cname == "eager":
        return model
    _ensure_repo_root_on_path()
    import compilers

    compilers.strict_fp32()
    return compilers.load_compiler(cname, **opts)(model, example_inputs)


def _auto_configure(prog_1: Any, prog_2: Any, epsilon: Optional[float] = None) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "method": "backsub",
        "check_extraction": True,
        "zonotope_generators": 0,
        "reference": "program_1",
    }
    if epsilon is not None:
        cfg["epsilon"] = float(epsilon)
    c1 = getattr(prog_1, "compiler", None)
    c2 = getattr(prog_2, "compiler", None)
    if c2 in ("onnxruntime_gpu", "mlir") or c1 in ("onnxruntime_gpu", "mlir"):
        cfg["weight_folding"] = True
    return cfg


@dataclass
class AutoCertificationResult:
    """Unified result returned by `CertifiedProgram` and `dlclv.certify()`."""

    output: Any
    certified_bound: float
    status: str
    mode: str
    exec_ms: float = 0.0
    cert_ms: float = 0.0
    total_ms: float = 0.0
    per_output_bounds: Optional[List[Any]] = None
    prediction_invariant: Optional[bool] = None
    prediction_flip_detail: Optional[Dict[str, Any]] = None
    n_identical_skipped: int = 0
    n_divergent_certified: int = 0
    assumptions: List[str] = field(default_factory=list)
    detail: str = ""

    @property
    def overhead_pct(self) -> float:
        return (100.0 * self.cert_ms / self.exec_ms) if self.exec_ms > 0.0 else 0.0

    def summary(self) -> str:
        parts = [
            f"status={self.status}",
            f"mode={self.mode}",
            f"bound={self.certified_bound:.4e}",
            f"exec={self.exec_ms:.3f}ms",
            f"cert={self.cert_ms:.4f}ms ({self.overhead_pct:.2f}%)",
        ]
        if self.prediction_invariant is not None:
            parts.append(f"no_flip={self.prediction_invariant}")
        if self.detail:
            parts.append(f"detail={self.detail}")
        return " | ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "mode": self.mode,
            "certified_bound": self.certified_bound,
            "exec_ms": self.exec_ms,
            "cert_ms": self.cert_ms,
            "total_ms": self.total_ms,
            "overhead_pct": self.overhead_pct,
            "prediction_invariant": self.prediction_invariant,
            "prediction_flip_detail": self.prediction_flip_detail,
            "n_identical_skipped": self.n_identical_skipped,
            "n_divergent_certified": self.n_divergent_certified,
            "detail": self.detail,
        }


class CertifiedProgram:
    """Drop-in callable wrapper executing an optimized program with automatic sound certification."""

    def __init__(
        self,
        program_1: Any,
        program_2: Any,
        certifier: Any,
        example_inputs: Tuple[Any, ...],
        *,
        default_mode: str = "fast",
        check_prediction_flip: bool = False,
        epsilon: Optional[float] = None,
        configure: Optional[Dict[str, Any]] = None,
    ):
        self.program_1 = program_1
        self.program_2 = program_2
        self.certifier = certifier
        self.example_inputs = example_inputs
        self.default_mode = default_mode
        self.check_prediction_flip = check_prediction_flip
        self.epsilon = epsilon
        self.configure = dict(configure or {})

    def __call__(
        self,
        *inputs,
        mode: Optional[str] = None,
        check_prediction_flip: Optional[bool] = None,
        return_per_logit: bool = False,
        sync_cuda: bool = True,
    ) -> Tuple[Any, AutoCertificationResult]:
        res = self.certify_sample(
            *inputs,
            mode=mode,
            check_prediction_flip=check_prediction_flip,
            return_per_logit=return_per_logit,
            sync_cuda=sync_cuda,
        )
        return res.output, res

    def certify_sample(
        self,
        *inputs,
        mode: Optional[str] = None,
        check_prediction_flip: Optional[bool] = None,
        return_per_logit: bool = False,
        sync_cuda: bool = True,
    ) -> AutoCertificationResult:
        m = self.default_mode if mode is None else mode
        do_flip = self.check_prediction_flip if check_prediction_flip is None else check_prediction_flip
        want_pl = bool(return_per_logit or do_flip)

        kwargs: Dict[str, Any] = {"mode": m, "sync_cuda": sync_cuda}
        # RuntimeCertifier accepts return_per_logit; DSLRuntimeCertifier does not.
        if hasattr(self.certifier, "_norm_cert"):
            kwargs["return_per_logit"] = want_pl
        raw: RuntimeCertificationResult = self.certifier.certify_sample(*inputs, **kwargs)

        flip_inv = None
        flip_detail = None
        if do_flip and raw.per_output_bounds:
            y0 = raw.output[0] if isinstance(raw.output, (tuple, list)) else raw.output
            b0 = raw.per_output_bounds[0]
            try:
                flip_detail = certify_prediction_invariance(y0, b0)
                flip_inv = bool(flip_detail["certified_no_flip_per_logit"])
            except Exception:
                flip_inv = None

        return AutoCertificationResult(
            output=raw.output,
            certified_bound=float(raw.certified_bound),
            status=str(raw.status),
            mode=str(raw.mode),
            exec_ms=float(raw.exec_ms),
            cert_ms=float(raw.cert_ms),
            total_ms=float(raw.total_ms),
            per_output_bounds=raw.per_output_bounds if want_pl else None,
            prediction_invariant=flip_inv,
            prediction_flip_detail=flip_detail,
            n_identical_skipped=int(raw.n_identical_skipped),
            n_divergent_certified=int(raw.n_divergent_certified),
            assumptions=list(raw.assumptions),
            detail=str(raw.detail),
        )

    def certify_domain(self, domain: Any, *, epsilon: Optional[float] = None) -> AutoCertificationResult:
        """Run static whole-domain sound certification over an `InputDomain`."""
        from .certifier import TensorProgramCertifier

        cfg = dict(self.configure)
        if epsilon is not None:
            cfg["epsilon"] = float(epsilon)
        t0 = time.perf_counter()
        cert = TensorProgramCertifier(self.program_1, self.program_2, domain, cfg)
        res = cert.certify()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        bnd = float(res.certified_bound) if res.certified_bound is not None else float("inf")
        return AutoCertificationResult(
            output=None,
            certified_bound=bnd,
            status=str(res.status),
            mode="static",
            exec_ms=0.0,
            cert_ms=elapsed_ms,
            total_ms=elapsed_ms,
            assumptions=list(res.assumptions),
            detail=str(getattr(res, "reason", "") or ""),
        )

    def verify_empirical(
        self,
        samples: Sequence[Tuple[Any, ...]],
        *,
        mode: Optional[str] = None,
        check_prediction_flip: bool = False,
    ) -> Dict[str, Any]:
        """Run reference `P1` vs certified `P2` on `samples` and verify zero bound violations."""
        import torch

        max_obs = 0.0
        max_bnd = 0.0
        med_bnds: List[float] = []
        violations = 0
        no_flip_cnt = 0
        emp_flips = 0
        execs, certs = [], []

        for inp in samples:
            inp_t = _normalize_inputs(inp)
            with torch.no_grad():
                y1 = self.program_1(*inp_t)
            res = self.certify_sample(*inp_t, mode=mode, check_prediction_flip=check_prediction_flip)
            y1_t = y1[0] if isinstance(y1, (tuple, list)) else y1
            y2_t = res.output[0] if isinstance(res.output, (tuple, list)) else res.output
            d_obs = float((y1_t.double() - y2_t.double()).abs().max().item())
            if d_obs > res.certified_bound:
                violations += 1
            max_obs = max(max_obs, d_obs)
            max_bnd = max(max_bnd, res.certified_bound)
            med_bnds.append(res.certified_bound)
            execs.append(res.exec_ms)
            certs.append(res.cert_ms)
            if check_prediction_flip:
                if res.prediction_invariant:
                    no_flip_cnt += 1
                if y1_t.numel() >= 2:
                    c1 = int(y1_t.reshape(-1, y1_t.shape[-1])[-1].argmax().item())
                    c2 = int(y2_t.reshape(-1, y2_t.shape[-1])[-1].argmax().item())
                    if c1 != c2:
                        emp_flips += 1

        em = statistics.median(execs) if execs else 0.0
        cm = statistics.median(certs) if certs else 0.0
        return {
            "num_samples": len(samples),
            "violations": violations,
            "soundness_pass": violations == 0,
            "max_observed_drift": max_obs,
            "median_certified_bound": statistics.median(med_bnds) if med_bnds else 0.0,
            "max_certified_bound": max_bnd,
            "exec_ms_median": em,
            "cert_ms_median": cm,
            "overhead_pct": (100.0 * cm / em) if em > 0 else 0.0,
            "certified_no_flip_count": no_flip_cnt if check_prediction_flip else None,
            "empirical_flip_count": emp_flips if check_prediction_flip else None,
        }


def wrap_certified(
    model: Any,
    target: Union[str, Callable[..., Any]] = "tvm",
    example_inputs: Any = None,
    *,
    ref: Union[str, Callable[..., Any]] = "eager",
    mode: str = "fast",
    epsilon: Optional[float] = None,
    check_prediction_flip: bool = False,
    instrument_kernels: Union[str, bool] = "auto",
    verify_bitwise: bool = True,
    target_options: Optional[Dict[str, Any]] = None,
    ref_options: Optional[Dict[str, Any]] = None,
    configure: Optional[Dict[str, Any]] = None,
) -> CertifiedProgram:
    """Automatically compile (if needed), instrument, verify bit-identity, and wrap a model
    for low-overhead sound runtime certification.

    Args:
        model: Reference PyTorch `nn.Module` (or callable when `ref`/`target` are already compiled).
        target: Target compiler spec (`"tvm"`, `"tvm:opt3"`, `"mlir"`, `"ort"`, `"triton"`,
            `"tilelang"`) or an already-compiled program.
        example_inputs: Example input tensor or tuple of tensors on the target device.
        ref: Reference compiler spec (`"eager"`, `"tvm:opt2"`, `"tvm:opt0"`, `"ort:disable"`)
            or an already-compiled reference program.
        mode: Default online certification mode (`"fast"` or `"tight"`).
        epsilon: Optional drift tolerance; sets `status="verified"` when `bound <= epsilon`.
        check_prediction_flip: If True, also certifies per-logit top-1 argmax invariance.
        instrument_kernels: `"auto"` (enables TVM TIR instrumentation for white-box TVM pairs),
            `True`, or `False`.
        verify_bitwise: Fail-closed compile-time bitwise identity check (`torch.equal`) on
            instrumented kernels.
    """
    if example_inputs is None:
        raise ValueError("example_inputs is required to trace, compile, and prepare certification.")
    ex = _normalize_inputs(example_inputs)

    _ensure_repo_root_on_path()
    try:
        import compilers
        compilers.strict_fp32()
    except Exception:
        pass

    p1 = _compile_if_needed(model, ref, ex, ref_options)
    p2 = _compile_if_needed(model, target, ex, target_options)

    cfg = _auto_configure(p1, p2, epsilon=epsilon)
    if configure:
        cfg.update(configure)

    if instrument_kernels == "auto":
        do_inst = (
            getattr(p1, "compiler", None) == "tvm"
            and getattr(p2, "compiler", None) == "tvm"
        )
    else:
        do_inst = bool(instrument_kernels)

    rt_cert = RuntimeCertifier(
        p1, p2, ex,
        configure=cfg,
        instrument_kernels=do_inst,
        verify_bitwise=verify_bitwise,
    )
    return CertifiedProgram(
        p1, p2, rt_cert, ex,
        default_mode=mode,
        check_prediction_flip=check_prediction_flip,
        epsilon=epsilon,
        configure=cfg,
    )


def certify(
    prog_1: Any,
    prog_2: Any,
    example_inputs: Any,
    *,
    mode: str = "fast",
    domain: Any = None,
    epsilon: Optional[float] = None,
    check_prediction_flip: bool = False,
    instrument_kernels: Union[str, bool] = "auto",
    verify_bitwise: bool = True,
    configure: Optional[Dict[str, Any]] = None,
) -> AutoCertificationResult:
    """One-shot automatic certification of `prog_1` vs `prog_2` on `example_inputs` (or `domain`)."""
    ex = _normalize_inputs(example_inputs)
    wrapped = wrap_certified(
        prog_1,
        target=prog_2,
        example_inputs=ex,
        ref=prog_1,
        mode="fast" if mode == "static" else mode,
        epsilon=epsilon,
        check_prediction_flip=check_prediction_flip,
        instrument_kernels=instrument_kernels,
        verify_bitwise=verify_bitwise,
        configure=configure,
    )
    if domain is not None or mode == "static":
        if domain is None:
            raise ValueError("mode='static' requires an InputDomain passed via domain=...")
        return wrapped.certify_domain(domain, epsilon=epsilon)
    return wrapped.certify_sample(*ex, mode=mode, check_prediction_flip=check_prediction_flip)
