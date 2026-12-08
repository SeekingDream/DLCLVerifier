"""Persistent compilation and artifact caching across RQ1, RQ2, and RQ3.

Cache keys incorporate:
  - subject_id (model or kernel name)
  - input_shapes & input_dtypes
  - compiler & compiler_version
  - optimization configuration (schedule, fuse, opt_level, tile sizes, etc.)
  - target GPU hardware (name, compute capability, CUDA version)
  - weight digest (when applicable)

Domain-dependent certification results are NEVER cached across different domains;
only compiled binaries, lowered IRModules, CUDA sources, initial compilation times,
and static program metadata are reused.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from typing import Any, Callable, Dict, Optional, Tuple

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE_DIR = os.environ.get(
    "DLCLV_RQ_CACHE_DIR",
    os.path.join(ROOT, "work_dir", "rq_eval_cache"),
)

# In-process live object cache so a GPU worker executing RQ1 -> RQ2 -> RQ3
# reuses the exact loaded VM / kernel handle without disk reload overhead.
_LIVE_CACHE: Dict[str, Any] = {}


def get_hardware_signature(device: Optional[torch.device] = None) -> Dict[str, Any]:
    if device is None:
        dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev_idx = device.index if device.index is not None else (
            torch.cuda.current_device() if torch.cuda.is_available() else 0
        )
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(dev_idx)
        return {
            "gpu_name": props.name,
            "cc": f"{props.major}.{props.minor}",
            "cuda_version": str(torch.version.cuda),
            "torch_version": str(torch.__version__),
        }
    return {
        "gpu_name": "cpu",
        "cc": "none",
        "cuda_version": "none",
        "torch_version": str(torch.__version__),
    }


def _compiler_version(compiler: str) -> str:
    if compiler == "eager":
        return str(torch.__version__)
    if compiler == "triton":
        try:
            import triton
            return str(triton.__version__)
        except Exception:
            return "unknown"
    if compiler == "tilelang":
        try:
            import tilelang
            return str(tilelang.__version__)
        except Exception:
            return "unknown"
    if compiler == "tvm":
        try:
            import compilers
            tvm = compilers._import_tvm()
            return str(tvm.__version__)
        except Exception:
            return "unknown"
    if compiler == "mlir":
        try:
            import importlib.metadata as _im
            return str(_im.version("iree-base-compiler"))
        except Exception:
            return "unknown"
    if compiler == "onnxruntime_gpu":
        try:
            import onnxruntime as ort
            return str(ort.__version__)
        except Exception:
            return "unknown"
    return "unknown"


def make_cache_key(
    subject_id: str,
    compiler: str,
    opt_config: Dict[str, Any],
    input_shapes: Tuple[Tuple[int, ...], ...],
    input_dtypes: Tuple[str, ...],
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    payload = {
        "v": 2,
        "subject_id": subject_id,
        "compiler": compiler,
        "compiler_version": _compiler_version(compiler),
        "opt_config": opt_config,
        "input_shapes": [list(s) for s in input_shapes],
        "input_dtypes": list(input_dtypes),
        "hw": get_hardware_signature(),
        "extra": extra or {},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def _atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{time.time_ns()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: str, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True))


def get_cached_tvm(
    subject_id: str,
    model: torch.nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    *,
    schedule: str,
    fuse: bool,
    opt_level: int,
    cache_dir: str = DEFAULT_CACHE_DIR,
    force_recompile: bool = False,
) -> Tuple[Any, bool]:
    """Compile or load a persistently cached TVM Relax `Compiled` program.

    Returns `(compiled_tvm, cache_hit)`.
    On disk we persist:
      - `meta.json` (compile_seconds, tvm_version, tvm_tir_summary, target, options)
      - `cuda_source.cu` (generated CUDA C source)
      - `lowered.json` (TVM Relax+TIR IRModule serialized via `tvm.ir.save_json`)
      - `executable.so` (compiled TVM VM shared library via `export_library`)
    """
    import compilers

    opt_cfg = {"schedule": schedule, "fuse": bool(fuse), "opt_level": int(opt_level)}
    shapes = tuple(tuple(x.shape) for x in example_inputs)
    dtypes = tuple(str(x.dtype) for x in example_inputs)
    key = make_cache_key(subject_id, "tvm", opt_cfg, shapes, dtypes)
    dev = example_inputs[0].device
    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()
    live_key = f"{key}:cuda:{dev_id}"

    if not force_recompile and live_key in _LIVE_CACHE:
        return _LIVE_CACHE[live_key], True

    entry_dir = os.path.join(cache_dir, f"tvm_{subject_id}_{key}")
    meta_path = os.path.join(entry_dir, "meta.json")
    lowered_path = os.path.join(entry_dir, "lowered.json")
    cuda_path = os.path.join(entry_dir, "cuda_source.cu")
    so_path = os.path.join(entry_dir, "executable.so")

    if (
        not force_recompile
        and os.path.isfile(meta_path)
        and os.path.isfile(lowered_path)
        and os.path.isfile(cuda_path)
        and os.path.isfile(so_path)
    ):
        try:
            tvm = compilers._import_tvm()
            from tvm import relax

            with open(meta_path, "r", encoding="utf-8") as f:
                meta_disk = json.load(f)
            with open(cuda_path, "r", encoding="utf-8") as f:
                csrc = f.read()
            with open(lowered_path, "r", encoding="utf-8") as f:
                lowered = tvm.ir.load_json(f.read())

            mod_rt = tvm.runtime.load_module(so_path)
            vm = relax.VirtualMachine(mod_rt, tvm.cuda(dev_id))
            main = vm["main"]

            def run(*inputs):
                out = main(*[tvm.runtime.from_dlpack(x.to(dev).contiguous()) for x in inputs])
                outs = [out] if hasattr(out, "numpy") else list(out)
                res = [torch.from_dlpack(o).clone() for o in outs]
                return res[0] if len(res) == 1 else tuple(res)

            # Warmup once on the target device
            with torch.no_grad():
                run(*example_inputs)
            torch.cuda.synchronize(dev)

            meta = {
                "tvm_lowered": lowered,
                "tvm_target": meta_disk.get("tvm_target", "cuda"),
                "tvm_version": meta_disk.get("tvm_version", tvm.__version__),
                "tvm_cuda_source": csrc,
                "nvcc": meta_disk.get("nvcc", ""),
                "tvm_tir_summary": meta_disk.get("tvm_tir_summary", {}),
                "device": dev,
                "cache_key": key,
                "cache_dir": entry_dir,
            }
            compiled = compilers.Compiled(
                "tvm",
                dict(opt_cfg),
                run,
                float(meta_disk.get("compile_seconds", 0.0)),
                artifact=so_path,
                source_model=model,
                meta=meta,
            )
            _LIVE_CACHE[live_key] = compiled
            return compiled, True
        except Exception:
            # Fall through to clean recompile if cache artifact is incompatible
            pass

    # Cache miss: compile TVM cleanly (keeping executable so we can export_library!)
    compiled, executable = _compile_tvm_with_exec(
        model, example_inputs, schedule=schedule, fuse=fuse, opt_level=opt_level
    )
    compiled.meta["cache_key"] = key
    compiled.meta["cache_dir"] = entry_dir

    # Persist artifacts atomically
    try:
        tvm = compilers._import_tvm()
        os.makedirs(entry_dir, exist_ok=True)
        tmp_so = f"{so_path}.tmp.{os.getpid()}.so"
        executable.export_library(tmp_so)
        os.replace(tmp_so, so_path)
        _atomic_write_text(cuda_path, compiled.meta.get("tvm_cuda_source") or "")
        _atomic_write_text(lowered_path, tvm.ir.save_json(compiled.meta["tvm_lowered"]))
        _atomic_write_json(
            meta_path,
            {
                "subject_id": subject_id,
                "opt_config": opt_cfg,
                "input_shapes": [list(s) for s in shapes],
                "input_dtypes": list(dtypes),
                "compile_seconds": float(compiled.compile_seconds),
                "tvm_version": compiled.meta.get("tvm_version"),
                "tvm_target": compiled.meta.get("tvm_target"),
                "nvcc": compiled.meta.get("nvcc"),
                "tvm_tir_summary": compiled.meta.get("tvm_tir_summary"),
                "hw": get_hardware_signature(dev),
                "created_at": time.time(),
            },
        )
        compiled.artifact = so_path
    except Exception as exc:
        # Non-fatal: still keep in-process cache and record metadata
        try:
            _atomic_write_json(
                meta_path + ".partial",
                {
                    "subject_id": subject_id,
                    "compile_seconds": float(compiled.compile_seconds),
                    "persist_error": f"{type(exc).__name__}: {exc}",
                },
            )
        except Exception:
            pass

    _LIVE_CACHE[live_key] = compiled
    return compiled, False


def _bind_unbound_scalar_primfuncs(tvm, lowered):
    """Bind any 0-loop scalar PrimFunc (e.g. T_full[()] = c at opt_level=0) that
    dlight.gpu.Fallback left without threadIdx/blockIdx binding to a 1-thread GPU block."""
    from tvm import s_tir

    updates = {}
    for gv, fn in lowered.functions.items():
        if type(fn).__name__ != "PrimFunc":
            continue
        script = fn.script()
        if "threadIdx" in script or "blockIdx" in script:
            continue
        try:
            sch = s_tir.Schedule(fn)
            root = sch.get_sblock("root")
            children = sch.get_child_blocks(root)
            if children:
                changed = False
                for b in children:
                    if not sch.get_loops(b):
                        lp = sch.add_unit_loop(b)
                        sch.bind(lp, "blockIdx.x")
                        changed = True
                if changed:
                    updates[gv] = sch.mod["main"]
        except Exception:
            pass
    if updates:
        funcs = dict(lowered.functions)
        funcs.update(updates)
        lowered = tvm.IRModule(funcs, attrs=lowered.attrs)
    return lowered


def _compile_tvm_with_exec(model, example_inputs, *, schedule, fuse, opt_level):
    """Same compilation pipeline as `compilers.compile_tvm`, also returning the TVM
    `executable` so we can `export_library` into the persistent cache."""
    import copy
    import compilers

    pass_opt = int(opt_level)
    dev = example_inputs[0].device
    if dev.type != "cuda":
        raise NotImplementedError(f"tvm is a GPU path; inputs are on {dev}")
    tvm = compilers._import_tvm()
    toolkit = compilers._cuda_toolkit_on_path()
    from tvm import relax
    from tvm.relax.frontend.torch import from_exported_program
    from tvm.s_tir import dlight
    import tvm.relax.backend.cuda.pipeline as cuda_pipeline

    from dlclv.frontend.extract import _TraceableHFMasks
    t0 = time.perf_counter()
    cpu_model = copy.deepcopy(model).cpu()
    torch._dynamo.reset()
    with torch.no_grad(), _TraceableHFMasks():
        try:
            ep = torch.export.export(cpu_model, tuple(x.cpu() for x in example_inputs), strict=True)
        except Exception:
            ep = torch.export.export(cpu_model, tuple(x.cpu() for x in example_inputs), strict=False)
    mod = from_exported_program(ep, keep_params_as_input=False)
    target = tvm.target.Target("cuda")
    passes = list(cuda_pipeline.library_dispatch_passes(target)) + [relax.transform.LegalizeOps()]
    if fuse:
        passes += [
            relax.transform.AnnotateTIROpPattern(),
            relax.transform.FoldConstant(),
            relax.transform.FuseOps(),
            relax.transform.FuseTIR(),
        ]
    if pass_opt >= 3:
        passes += [relax.transform.DeadCodeElimination()]
    rules = {
        "fallback": [],
        "reduction": [dlight.gpu.Reduction(), dlight.gpu.GeneralReduction()],
        "default": [
            dlight.gpu.Matmul(),
            dlight.gpu.GEMV(),
            dlight.gpu.Reduction(),
            dlight.gpu.GeneralReduction(),
        ],
    }[schedule] + [dlight.gpu.Fallback()]
    passes.append(dlight.ApplyDefaultSchedule(*rules))
    with tvm.transform.PassContext(opt_level=pass_opt), target:
        lowered = tvm.transform.Sequential(passes)(mod)
    lowered = _bind_unbound_scalar_primfuncs(tvm, lowered)

    @tvm.transform.module_pass(opt_level=pass_opt)
    def finish(m, _ctx):
        with target:
            return tvm.transform.Sequential(
                list(cuda_pipeline.dataflow_lower_passes(target))
                + list(cuda_pipeline.finalize_passes(target))
            )(m)

    with tvm.transform.PassContext(opt_level=pass_opt):
        executable = relax.build(lowered, target, relax_pipeline=finish)

    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()
    vm = relax.VirtualMachine(executable, tvm.cuda(dev_id))
    main = vm["main"]

    def run(*inputs):
        out = main(*[tvm.runtime.from_dlpack(x.to(dev).contiguous()) for x in inputs])
        outs = [out] if hasattr(out, "numpy") else list(out)
        res = [torch.from_dlpack(o).clone() for o in outs]
        return res[0] if len(res) == 1 else tuple(res)

    def cuda_source(module):
        stack, out = [module], []
        while stack:
            m = stack.pop()
            stack += list(getattr(m, "imports", None) or [])
            if "cuda" in str(getattr(m, "kind", "")):
                out.append(m.inspect_source())
        return "\n".join(out)

    # Warmup included in initial compile_seconds (consistent with compilers.py)
    with torch.no_grad():
        run(*example_inputs)
    torch.cuda.synchronize(dev)
    secs = time.perf_counter() - t0

    csrc = cuda_source(executable.mod)
    summary = compilers._tvm_tir_summary(lowered)
    summary["cuda_sha256"] = hashlib.sha256(csrc.encode()).hexdigest()
    summary["nvcc"] = str(toolkit)
    summary["device"] = str(dev)
    opts = {"schedule": schedule, "fuse": bool(fuse), "opt_level": int(opt_level)}
    meta = {
        "tvm_lowered": lowered,
        "tvm_target": str(target),
        "tvm_version": tvm.__version__,
        "tvm_cuda_source": csrc,
        "nvcc": toolkit,
        "tvm_tir_summary": summary,
        "device": dev,
    }
    compiled = compilers.Compiled("tvm", opts, run, secs, source_model=model, meta=meta)
    return compiled, executable


def get_cached_kernel(
    subject_id: str,
    compiler: str,
    opt_config: Dict[str, Any],
    input_shapes: Tuple[Tuple[int, ...], ...],
    input_dtypes: Tuple[str, ...],
    build_fn: Callable[[], Any],
    *,
    cache_dir: str = DEFAULT_CACHE_DIR,
    force_recompile: bool = False,
) -> Tuple[Any, float, bool]:
    """Cache compiled Triton / TileLang kernel handle in-process and persist its initial
    compile time + metadata on disk."""
    key = make_cache_key(subject_id, compiler, opt_config, input_shapes, input_dtypes)
    dev_id = torch.cuda.current_device() if torch.cuda.is_available() else 0
    live_key = f"kern:{key}:cuda:{dev_id}"

    if not force_recompile and live_key in _LIVE_CACHE:
        obj, secs = _LIVE_CACHE[live_key]
        return obj, secs, True

    meta_path = os.path.join(cache_dir, f"kern_{subject_id}_{key}", "meta.json")
    t0 = time.perf_counter()
    obj = build_fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    measured_secs = float(getattr(obj, "compile_seconds", 0.0) or (time.perf_counter() - t0))

    disk_hit = False
    if not force_recompile and os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                md = json.load(f)
            recorded_secs = float(md.get("compile_seconds", measured_secs))
            if hasattr(obj, "compile_seconds"):
                obj.compile_seconds = recorded_secs
            measured_secs = recorded_secs
            disk_hit = True
        except Exception:
            pass

    if not disk_hit:
        try:
            _atomic_write_json(
                meta_path,
                {
                    "subject_id": subject_id,
                    "compiler": compiler,
                    "opt_config": opt_config,
                    "input_shapes": [list(s) for s in input_shapes],
                    "input_dtypes": list(input_dtypes),
                    "compile_seconds": measured_secs,
                    "hw": get_hardware_signature(),
                    "created_at": time.time(),
                },
            )
        except Exception:
            pass

    _LIVE_CACHE[live_key] = (obj, measured_secs)
    return obj, measured_secs, disk_hit


def get_cached_mlir(
    subject_id: str,
    model: torch.nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    *,
    opt_level: int = 3,
    opset: int = 17,
    cache_dir: str = DEFAULT_CACHE_DIR,
    force_recompile: bool = False,
) -> Tuple[Any, bool]:
    """Compile or load a persistently cached IREE MLIR CUDA `Compiled` program.

    Persists `model.onnx`, `model_opset17.mlir`, `model_sm_XX_O{opt}.vmfb`, and
    `meta.json` (preserving initial cold compile_seconds) under `cache_dir`.
    """
    import compilers

    dev = example_inputs[0].device
    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_id)
    cuda_target = f"sm_{props.major}{props.minor}"
    opt_cfg = {"opt_level": int(opt_level), "cuda_target": cuda_target, "opset": int(opset)}
    shapes = tuple(tuple(x.shape) for x in example_inputs)
    dtypes = tuple(str(x.dtype) for x in example_inputs)
    key = make_cache_key(subject_id, "mlir", opt_cfg, shapes, dtypes)
    live_key = f"mlir:{key}:cuda:{dev_id}"

    if not force_recompile and live_key in _LIVE_CACHE:
        return _LIVE_CACHE[live_key], True

    entry_dir = os.path.join(cache_dir, f"mlir_{subject_id}_{key}")
    meta_path = os.path.join(entry_dir, "meta.json")
    vmfb_path = os.path.join(entry_dir, f"model_{cuda_target}_O{int(opt_level)}.vmfb")
    disk_hit = (not force_recompile) and os.path.isfile(meta_path) and os.path.isfile(vmfb_path)

    if force_recompile and os.path.isfile(vmfb_path):
        try:
            os.remove(vmfb_path)
        except OSError:
            pass

    compiled = compilers.compile_mlir(
        model, example_inputs, opt_level=opt_level, target=cuda_target,
        opset=opset, cache_dir=entry_dir,
    )
    compiled.meta["cache_key"] = key
    compiled.meta["cache_dir"] = entry_dir

    if disk_hit:
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                md = json.load(f)
            compiled.compile_seconds = float(md.get("compile_seconds", compiled.compile_seconds))
        except Exception:
            pass
    else:
        try:
            _atomic_write_json(
                meta_path,
                {
                    "subject_id": subject_id,
                    "compiler": "mlir",
                    "opt_config": opt_cfg,
                    "input_shapes": [list(s) for s in shapes],
                    "input_dtypes": list(dtypes),
                    "compile_seconds": float(compiled.compile_seconds),
                    "iree_version": compiled.meta.get("iree_version"),
                    "vmfb_sha256": compiled.meta.get("vmfb_sha256"),
                    "hw": get_hardware_signature(dev),
                    "created_at": time.time(),
                },
            )
        except Exception:
            pass

    _LIVE_CACHE[live_key] = compiled
    return compiled, disk_hit


def get_cached_ort(
    subject_id: str,
    model: torch.nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    *,
    graph_optimization: str = "all",
    conv_algo_search: str = "EXHAUSTIVE",
    extract_mode: Optional[str] = "torch_export",
    cache_dir: str = DEFAULT_CACHE_DIR,
    force_recompile: bool = False,
) -> Tuple[Any, bool]:
    """Compile or load a persistently cached ONNX Runtime CUDA `Compiled` program."""
    import compilers

    dev = example_inputs[0].device
    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()
    opt_cfg = {
        "graph_optimization": str(graph_optimization),
        "conv_algo_search": str(conv_algo_search),
    }
    shapes = tuple(tuple(x.shape) for x in example_inputs)
    dtypes = tuple(str(x.dtype) for x in example_inputs)
    key = make_cache_key(subject_id, "onnxruntime_gpu", opt_cfg, shapes, dtypes)
    live_key = f"ort:{key}:{extract_mode}:cuda:{dev_id}"

    if not force_recompile and live_key in _LIVE_CACHE:
        return _LIVE_CACHE[live_key], True

    entry_dir = os.path.join(cache_dir, f"ort_{subject_id}_{key}")
    meta_path = os.path.join(entry_dir, "meta.json")
    opt_onnx = os.path.join(entry_dir, f"ort_optimized_{graph_optimization}.onnx")
    disk_hit = (not force_recompile) and os.path.isfile(meta_path) and os.path.isfile(opt_onnx)

    compiled = compilers.compile_ort(
        model, example_inputs, graph_optimization=graph_optimization,
        conv_algo_search=conv_algo_search, cache_dir=entry_dir,
        extract_mode=extract_mode,
    )
    compiled.meta["cache_key"] = key
    compiled.meta["cache_dir"] = entry_dir

    if disk_hit:
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                md = json.load(f)
            compiled.compile_seconds = float(md.get("compile_seconds", compiled.compile_seconds))
        except Exception:
            pass
    else:
        try:
            _atomic_write_json(
                meta_path,
                {
                    "subject_id": subject_id,
                    "compiler": "onnxruntime_gpu",
                    "opt_config": opt_cfg,
                    "input_shapes": [list(s) for s in shapes],
                    "input_dtypes": list(dtypes),
                    "compile_seconds": float(compiled.compile_seconds),
                    "ort_version": compiled.meta.get("ort_version"),
                    "ort_optimized_onnx": compiled.meta.get("ort_optimized_onnx"),
                    "hw": get_hardware_signature(dev),
                    "created_at": time.time(),
                },
            )
        except Exception:
            pass

    _LIVE_CACHE[live_key] = compiled
    return compiled, disk_hit
