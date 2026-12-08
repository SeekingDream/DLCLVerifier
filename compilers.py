"""GPU compilation paths for evaluation. Use through `utils.load_compiler`.

    compile_fn = load_compiler("tensorrt")            # or an id, see COMPILERS
    compiled = compile_fn(model, example_inputs)      # example_inputs: one batch from the loader
    out = compiled(*inputs)                           # same call and output as model(*inputs)

Paths:

  0 eager            PyTorch eager, the unoptimized reference.
  1 torch_compile    TorchInductor. Fuses pointwise ops and reductions into generated Triton
                     kernels; with mode="max-autotune" it also picks Triton GEMM templates.
  2 onnxruntime_gpu  ONNX export, then ONNX Runtime CUDA execution provider with graph rewrites.
  3 tensorrt         ONNX export, then a TensorRT engine (layer fusion, kernel/tactic selection).
  4 triton           Every GEMM-shaped op (linear, matmul, bmm, addmm, conv1d/conv2d via im2col)
                     runs on a Triton kernel compiled by the Triton compiler.
  5 tilelang         The same ops run on a TileLang kernel compiled by TileLang.
  6 tvm              torch.export, then TVM Relax: every operator is legalized to a TIR loop nest,
                     scheduled for the GPU and compiled to CUDA kernels by TVM (no cuDNN/cuBLAS).

With default options the triton and tilelang kernels both accumulate each dot product in k order
in one fp32 accumulator, so they agree bitwise; tile sizes (block_*) do not change that order.
split_k > 1 does: it sums split_k partial dot products. Use it to get distinct addition trees.

Scope (docs/SPECIFICATION.md): only the order of floating-point additions may change. Every path
therefore runs in float32 with TF32 off. TileLang's T.gemm uses TF32 tensor cores for float32
(relative error ~1e-3 measured on RTX 6000 Ada), so the TileLang kernel accumulates with explicit
fp32 multiply-adds instead. FMA contraction inside GPU kernels is not controlled.
"""
from __future__ import annotations

import collections
import hashlib
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

WORK_DIR = os.environ.get("DLCLV_WORK_DIR", os.path.join(os.path.dirname(__file__), "work_dir"))

COMPILERS = {0: "eager", 1: "torch_compile", 2: "onnxruntime_gpu", 3: "tensorrt",
             4: "triton", 5: "tilelang", 6: "tvm"}


def strict_fp32():
    """Turn off TF32 so float32 matmul and convolution stay float32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


@dataclass
class Compiled:
    """A compiled model. Call it like the source model."""
    compiler: str
    options: dict
    run: Callable
    compile_seconds: float = 0.0
    artifact: str = ""        # path of the exported or built artifact, if any
    stats: object = None      # per-op swap counts for the kernel paths
    source_model: object = None   # the model this was compiled from (graph extraction)
    meta: dict = None             # evidence for graph extraction: the ONNX Runtime optimized
                                  # graph, the kernel paths' call trace, Inductor's input graphs

    def __call__(self, *inputs):
        with torch.no_grad():
            return self.run(*inputs)


def _device_of(model):
    for t in list(model.parameters()) + list(model.buffers()):
        return t.device
    return torch.device("cpu")


def _require_cuda(model, name):
    dev = _device_of(model)
    if dev.type != "cuda":
        raise NotImplementedError(f"{name} is a GPU path; model is on {dev}")
    return dev


def _warmup(compiled_run, example_inputs):
    t = time.time()
    with torch.no_grad():
        compiled_run(*example_inputs)
    torch.cuda.synchronize()
    return time.time() - t


# --------------------------------------------------------------------------------------------
# 0 eager, 1 torch_compile
# --------------------------------------------------------------------------------------------

def compile_eager(model, example_inputs):
    return Compiled("eager", {}, model, source_model=model, meta={})


class InductorCapture:
    """Records every graph that AOTAutograd hands to TorchInductor for one model.

    The record is made inside the compilation that produces the artifact, so the graph is the
    one Inductor compiled, not a second trace. `records` is read by
    `dlclv.frontends.AotGraphFrontend`, which documents the fields.
    """

    def __init__(self, model):
        self.params = list(model.parameters()) + list(model.buffers())
        self.records = []
        self.inputs, self.key, self.seq = (), None, 0
        self.dynamo = (None, [])     # Dynamo's graph module and the real inputs it passed

    @staticmethod
    def call_key(inputs):
        return tuple((tuple(x.shape), str(x.dtype)) for x in inputs)

    def begin(self, inputs):
        from torch._dynamo.utils import counters
        self.inputs, self.key = tuple(inputs), self.call_key(inputs)
        self.seq += 1
        self._n0 = len(self.records)
        self._breaks0 = sum(counters["graph_break"].values())

    def end(self):
        from torch._dynamo.utils import counters
        breaks = sum(counters["graph_break"].values()) - self._breaks0
        for r in self.records[self._n0:]:
            r["graph_breaks"] = breaks
        self.inputs = ()

    def _same(self, t, xs):
        for k, x in enumerate(xs):
            if t is x or (isinstance(x, torch.Tensor) and t.shape == x.shape and t.dtype == x.dtype
                          and t.device == x.device and t.numel() > 0
                          and t.data_ptr() == x.data_ptr()):
                return k
        return None

    def real_inputs(self, example_inputs):
        """The real tensors behind the (fake) example inputs of the AOT graph: the parameters
        and buffers of Dynamo's graph module, then the inputs Dynamo passed to the backend."""
        gm, xs = self.dynamo
        real = list(dict(gm.named_parameters(remove_duplicate=False)).values()) + \
            list(dict(gm.named_buffers(remove_duplicate=False)).values()) + list(xs)
        if len(real) != len(example_inputs):
            raise RuntimeError(f"{len(example_inputs)} graph inputs, {len(real)} real inputs")
        for r, e in zip(real, example_inputs):
            if isinstance(r, torch.Tensor) != isinstance(e, torch.Tensor) or (
                    isinstance(r, torch.Tensor) and (tuple(r.shape) != tuple(e.shape)
                                                     or r.dtype != e.dtype)):
                raise RuntimeError("graph inputs do not line up with the real inputs")
        return real

    def record(self, gm, example_inputs, kwargs):
        import torch.fx
        graph = torch.fx.Graph()
        graph.output(graph.graph_copy(gm.graph, {}))
        for n in graph.nodes:
            n.meta = {}                       # drop fake tensors; the frontend re-observes shapes
        out_meta = [n for n in gm.graph.nodes if n.op == "output"][0].meta
        static = set(kwargs.get("static_input_idxs") or ())
        bindings = []
        for i, t in enumerate(self.real_inputs(example_inputs)):
            if not isinstance(t, torch.Tensor):
                bindings.append(("literal", int(t)))
                continue
            k = self._same(t, self.inputs)
            if k is not None:
                bindings.append(("input", k))
            elif i in static or self._same(t, self.params) is not None:
                bindings.append(("const", t))
            else:
                bindings.append(("unknown", t))
        ctx = torch._guards.TracingContext.try_get()
        fw = getattr(ctx, "fw_metadata", None) if ctx is not None else None
        self.records.append({
            "graph_module": torch.fx.GraphModule(gm, graph),
            "bindings": bindings,
            "user_outputs": list(out_meta.get("user_visible_output_idxs") or []) or None,
            "num_mutated": int(getattr(fw, "num_mutated_inp_runtime_indices", 0) or 0),
            "is_inference": bool(kwargs.get("is_inference", True)),
            "call": self.key,
            "seq": self.seq,                  # which call compiled it (a later one: recompiled)
            "torch": torch.__version__,
        })

    def inner_compile(self, gm, example_inputs, **kwargs):
        from torch._inductor.compile_fx import compile_fx_inner
        try:
            self.record(gm, example_inputs, kwargs)
        except Exception as e:                # the frontend reports it; compilation goes on
            self.records.append({"error": f"{type(e).__name__}: {e}", "call": self.key,
                                 "seq": self.seq})
        return compile_fx_inner(gm, example_inputs, **kwargs)


def compile_inductor(model, mode="default", dynamic=False):
    """torch.compile(model, backend="inductor", mode=mode) with the compiled graphs captured.

    Returns (run, capture). The backend is Inductor's own wrapper; the only change is that
    `compile_fx` receives an `inner_compile` that records its arguments and then calls
    Inductor's `compile_fx_inner`.
    """
    cap = InductorCapture(model)

    class Backend(torch._TorchCompileInductorWrapper):
        def __call__(self, model_, inputs_):
            from torch._inductor.compile_fx import compile_fx
            cap.dynamo = (model_, list(inputs_))
            return compile_fx(model_, inputs_, inner_compile=cap.inner_compile,
                              config_patches=self.config)

    fn = torch.compile(model, backend=Backend(mode, None, dynamic), dynamic=dynamic)

    def run(*inputs):
        cap.begin(inputs)
        try:
            # max-autotune and reduce-overhead use CUDA graphs, which reuse output buffers.
            torch.compiler.cudagraph_mark_step_begin()
            out = fn(*inputs)
            return out.clone() if isinstance(out, torch.Tensor) else out
        finally:
            cap.end()

    return run, cap


def compile_torch(model, example_inputs, mode="default", dynamic=False):
    _require_cuda(model, "torch_compile")
    torch._dynamo.reset()
    run, cap = compile_inductor(model, mode, dynamic)
    secs = _warmup(run, example_inputs)
    return Compiled("torch_compile", {"mode": mode, "dynamic": dynamic}, run, secs,
                    source_model=model, meta={"aot_graphs": cap.records})


# --------------------------------------------------------------------------------------------
# ONNX export shared by 2 and 3
# --------------------------------------------------------------------------------------------

def _model_key(model, example_inputs, extra=""):
    task = getattr(model, "task", None)
    name = f"{task.model}" if task is not None else f"{type(model).__name__}_{id(model)}"
    sig = ";".join(f"{tuple(x.shape[1:])}:{x.dtype}" for x in example_inputs) + extra
    return f"{name}_{hashlib.sha1(sig.encode()).hexdigest()[:10]}"


class _TraceableMasks:
    """During ONNX export, build HF attention masks without vmap.

    transformers uses a vmap-based mask builder on torch >= 2.6, which the TorchScript ONNX
    exporter cannot trace (RuntimeError: _Map_base::at). Replacing both `sdpa_mask` and
    `_vmap_for_bhqkv` with plain 4D tensor broadcasting builds the exact same mask for
    bidirectional and causal (GPT-2 / Llama / SmolLM2) models.
    """

    def __enter__(self):
        try:
            import transformers.masking_utils as mu
        except ImportError:
            self.mu = None
            return self
        self.mu = mu
        self.saved = getattr(mu, "sdpa_mask", None)
        self.saved_vmap = getattr(mu, "_vmap_for_bhqkv", None)
        if hasattr(mu, "sdpa_mask_older_torch"):
            mu.sdpa_mask = mu.sdpa_mask_older_torch
        if self.saved_vmap is not None:
            def _broadcast_for_bhqkv(mask_function, bh_indices: bool = True):
                def _fn(batch_idx, head_idx, q_idx, kv_idx):
                    if bh_indices:
                        b = batch_idx[:, None, None, None]
                        h = head_idx[None, :, None, None]
                        q = q_idx[None, None, :, None]
                        k = kv_idx[None, None, None, :]
                        out = mask_function(b, h, q, k)
                        return out.expand(
                            batch_idx.shape[0], head_idx.shape[0],
                            q_idx.shape[0], kv_idx.shape[0],
                        )
                    q = q_idx[:, None]
                    k = kv_idx[None, :]
                    out = mask_function(batch_idx, head_idx, q, k)
                    return out.expand(q_idx.shape[0], kv_idx.shape[0])
                return _fn
            mu._vmap_for_bhqkv = _broadcast_for_bhqkv
        return self

    def __exit__(self, *exc):
        if self.mu is not None:
            if self.saved is not None:
                self.mu.sdpa_mask = self.saved
            if self.saved_vmap is not None:
                self.mu._vmap_for_bhqkv = self.saved_vmap


def export_onnx(model, example_inputs, opset=17, out_dir=None, do_constant_folding=True):
    """Export to ONNX with a dynamic batch dimension. Reuses an earlier export of the same model."""
    if out_dir is None:
        key = _model_key(model, example_inputs, f"opset{opset}_cf{int(bool(do_constant_folding))}")
        d = os.path.join(WORK_DIR, "onnx", key)
    else:
        d = out_dir
    path = os.path.join(d, "model.onnx")
    names = [f"input_{i}" for i in range(len(example_inputs))]
    if not os.path.isfile(path):
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f"tmp.{os.getpid()}.{time.time_ns()}.onnx")
        with torch.no_grad(), _TraceableMasks():
            torch.onnx.export(
                model, tuple(example_inputs), tmp, input_names=names, output_names=["output"],
                dynamic_axes={n: {0: "batch"} for n in names + ["output"]},
                opset_version=opset, do_constant_folding=bool(do_constant_folding), dynamo=False)
        os.replace(tmp, path)   # external weight files keep the names written at export
    return path, names


# --------------------------------------------------------------------------------------------
# 2 onnxruntime_gpu
# --------------------------------------------------------------------------------------------

_ORT_LEVELS = {"disable": "ORT_DISABLE_ALL", "basic": "ORT_ENABLE_BASIC",
               "extended": "ORT_ENABLE_EXTENDED", "all": "ORT_ENABLE_ALL"}


def compile_ort(model, example_inputs, graph_optimization="all", conv_algo_search="EXHAUSTIVE",
                cache_dir=None, extract_mode=None):
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    dev = _require_cuda(model, "onnxruntime_gpu")
    t = time.time()
    path, names = export_onnx(model, example_inputs, out_dir=cache_dir)
    opt_dir = cache_dir or os.path.dirname(path)
    os.makedirs(opt_dir, exist_ok=True)
    so = ort.SessionOptions()
    so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, _ORT_LEVELS[graph_optimization])
    so.log_severity_level = 3
    # Save the graph ONNX Runtime actually runs (after its fusions) for graph extraction.
    optimized = os.path.join(opt_dir, f"ort_optimized_{graph_optimization}.onnx")
    if not os.path.isfile(optimized):
        so.optimized_model_filepath = optimized
        so.add_session_config_entry("session.optimized_model_external_initializers_file_name",
                                    f"ort_optimized_{graph_optimization}.weights")
        so.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes",
                                    "1024")
    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()
    providers = [("CUDAExecutionProvider", {"device_id": dev_id, "use_tf32": 0,
                                             "cudnn_conv_algo_search": conv_algo_search})]
    sess = ort.InferenceSession(path, so, providers=providers)
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"ORT fell back to {sess.get_providers()}")
    import numpy as np
    np_types = {torch.float32: np.float32, torch.int64: np.int64, torch.int32: np.int32}
    out_names = [o.name for o in sess.get_outputs()]

    def run(*inputs):
        io = sess.io_binding()
        xs = [x.to(dev).contiguous() for x in inputs]
        for n, x in zip(names, xs):
            io.bind_input(n, "cuda", dev_id, np_types[x.dtype], list(x.shape), x.data_ptr())
        for on in out_names:
            io.bind_output(on, "cpu")
        sess.run_with_iobinding(io)
        outs = [torch.from_numpy(a).to(dev) for a in io.copy_outputs_to_cpu()]
        return outs[0] if len(outs) == 1 else tuple(outs)

    secs = time.time() - t + _warmup(run, example_inputs)
    opts = {"graph_optimization": graph_optimization, "conv_algo_search": conv_algo_search}
    meta = {
        "onnx": path,
        "ort_optimized_onnx": optimized if os.path.isfile(optimized) else None,
        "ort_version": str(ort.__version__),
        "device": dev,
    }
    if extract_mode is not None:
        meta["extract_mode"] = extract_mode
    return Compiled("onnxruntime_gpu", opts, run, secs, artifact=path, source_model=model,
                    meta=meta)


# --------------------------------------------------------------------------------------------
# 3 tensorrt
# --------------------------------------------------------------------------------------------

def compile_tensorrt(model, example_inputs, optimization_level=3, workspace_gb=8):
    import tensorrt as trt
    dev = _require_cuda(model, "tensorrt")
    t = time.time()
    onnx_path, names = export_onnx(model, example_inputs)
    bs = example_inputs[0].shape[0]
    key = f"bs{bs}_opt{optimization_level}_trt{trt.__version__}"
    plan = os.path.join(os.path.dirname(onnx_path), f"{key}.plan")
    logger = trt.Logger(trt.Logger.ERROR)
    if not os.path.isfile(plan):
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(onnx_path):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("TensorRT ONNX parse failed: " + "; ".join(errs))
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)   # float32 only; FP16/INT8 are never set
        config.builder_optimization_level = optimization_level
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
        profile = builder.create_optimization_profile()
        for i, x in enumerate(example_inputs):
            shape = tuple(x.shape)
            profile.set_shape(network.get_input(i).name, (1, *shape[1:]), shape, shape)
        config.add_optimization_profile(profile)
        engine_bytes = builder.build_serialized_network(network, config)
        if engine_bytes is None:
            raise RuntimeError("TensorRT engine build failed")
        with open(plan, "wb") as f:
            f.write(engine_bytes)
    with open(plan, "rb") as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    ctx = engine.create_execution_context()
    to_torch = {trt.float32: torch.float32, trt.int64: torch.int64, trt.int32: torch.int32}
    out_dtype = to_torch[engine.get_tensor_dtype("output")]

    def run(*inputs):
        if inputs[0].shape[0] > bs:
            raise ValueError(f"engine built for batch <= {bs}")
        xs = [x.to(dev).contiguous() for x in inputs]
        for n, x in zip(names, xs):
            ctx.set_input_shape(n, tuple(x.shape))
            ctx.set_tensor_address(n, x.data_ptr())
        out = torch.empty(tuple(ctx.get_tensor_shape("output")), dtype=out_dtype, device=dev)
        ctx.set_tensor_address("output", out.data_ptr())
        stream = torch.cuda.current_stream(dev)
        if not ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        stream.synchronize()
        return out

    secs = time.time() - t + _warmup(run, example_inputs)
    opts = {"optimization_level": optimization_level, "max_batch": bs}
    return Compiled("tensorrt", opts, run, secs, artifact=plan, source_model=model,
                    meta={"onnx": onnx_path})


# --------------------------------------------------------------------------------------------
# 4 triton, 5 tilelang: GEMM-shaped ops lowered to DSL kernels
# --------------------------------------------------------------------------------------------

def _as_pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


class GemmMode(TorchFunctionMode):
    """Routes float32 CUDA GEMM-shaped ops to `bmm(a, b) -> a @ b` for 3-D a [Bt,M,K], b [Bt,K,N].

    Bias is added after the kernel, which rounds the same way as a fused epilogue. Ops that do not
    match (other dtypes, 1-D matmul, string padding) run unchanged and are counted as fallbacks.
    """

    def __init__(self, bmm):
        super().__init__()
        self.bmm = bmm
        self.stats = collections.Counter()
        self.log = None        # a list while a call trace is being recorded (kernel_trace)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = _HANDLED.get(func)
        if name is not None:
            out = getattr(self, "_" + name)(*args, **kwargs)
            if self.log is not None:
                ts = [t for t in list(args) + list(kwargs.values()) if isinstance(t, torch.Tensor)]
                self.log.append({"op": name, "handled": out is not NotImplemented,
                                 "shapes": [tuple(t.shape) for t in ts],
                                 "dtypes": [str(t.dtype).replace("torch.", "") for t in ts]})
            if out is not NotImplemented:
                self.stats[name] += 1
                return out
            self.stats["fallback_" + name] += 1
        return func(*args, **kwargs)

    @staticmethod
    def _ok(*ts):
        return all(t.dtype == torch.float32 and t.is_cuda for t in ts)

    def _matmul(self, a, b):
        if not self._ok(a, b) or a.dim() < 2 or b.dim() < 2:
            return NotImplemented
        if b.dim() == 2:
            out = self.bmm(a.reshape(1, -1, a.shape[-1]), b.unsqueeze(0))
            return out.view(*a.shape[:-1], b.shape[-1])
        batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        M, K, N = a.shape[-2], a.shape[-1], b.shape[-1]
        a3 = a.expand(*batch, M, K).reshape(-1, M, K)
        b3 = b.expand(*batch, K, N).reshape(-1, K, N)
        return self.bmm(a3, b3).view(*batch, M, N)

    def _mm(self, a, b):
        if a.dim() != 2 or b.dim() != 2:
            return NotImplemented
        return self._matmul(a, b)

    def _bmm(self, a, b):
        if a.dim() != 3 or b.dim() != 3:
            return NotImplemented
        return self._matmul(a, b)

    def _addmm(self, bias, a, b, beta=1, alpha=1):
        if beta != 1 or alpha != 1 or not self._ok(bias):
            return NotImplemented
        out = self._mm(a, b)
        return NotImplemented if out is NotImplemented else out + bias

    def _linear(self, x, weight, bias=None):
        if not self._ok(x, weight) or x.dim() < 1:
            return NotImplemented
        out = self.bmm(x.reshape(1, -1, x.shape[-1]), weight.t().unsqueeze(0))
        out = out.view(*x.shape[:-1], weight.shape[0])
        return out if bias is None else out + bias

    def _conv2d(self, x, w, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if isinstance(padding, str) or not self._ok(x, w) or x.dim() != 4:
            return NotImplemented
        stride, padding, dilation = _as_pair(stride), _as_pair(padding), _as_pair(dilation)
        N, _, H, W = x.shape
        OC, Cg, kh, kw = w.shape
        G, K = groups, Cg * kh * kw
        Ho = (H + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
        Wo = (W + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
        cols = F.unfold(x, (kh, kw), dilation=dilation, padding=padding, stride=stride)
        L = cols.shape[-1]
        cols = cols.view(N, G, K, L).permute(1, 2, 0, 3).reshape(G, K, N * L)
        out = self.bmm(w.reshape(G, OC // G, K), cols)              # [G, OC/G, N*L]
        out = out.view(G, OC // G, N, L).permute(2, 0, 1, 3).reshape(N, OC, Ho, Wo)
        return out if bias is None else out + bias.view(1, -1, 1, 1)

    def _conv1d(self, x, w, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if isinstance(padding, str) or x.dim() != 3:
            return NotImplemented
        one = lambda v: v[0] if isinstance(v, (tuple, list)) else v
        out = self._conv2d(x.unsqueeze(2), w.unsqueeze(2), bias, (1, one(stride)),
                           (0, one(padding)), (1, one(dilation)), groups)
        return out if out is NotImplemented else out.squeeze(2)


_HANDLED = {
    torch.matmul: "matmul", torch.Tensor.matmul: "matmul", torch.Tensor.__matmul__: "matmul",
    torch.mm: "mm", torch.Tensor.mm: "mm", torch.bmm: "bmm", torch.Tensor.bmm: "bmm",
    torch.addmm: "addmm", F.linear: "linear", F.conv2d: "conv2d", F.conv1d: "conv1d",
}


def _compile_kernel_path(name, bmm, model, example_inputs, options):
    _require_cuda(model, name)
    mode = GemmMode(bmm)

    def run(*inputs):
        with mode:
            return model(*inputs)

    def kernel_trace(*inputs):
        """Run once and return (output, calls): one record per intercepted GEMM-shaped call, in
        program order, saying whether the kernel ran it or it fell back to PyTorch."""
        mode.log = []
        try:
            out = run(*inputs)
        finally:
            calls, mode.log = mode.log, None
        return out, calls

    secs = _warmup(run, example_inputs)
    # "bmm" is the kernel entry point itself, for dlclv.lowering to probe and validate against.
    return Compiled(name, options, run, secs, stats=mode.stats, source_model=model,
                    meta={"kernel_trace": kernel_trace, "bmm": bmm})


# ---- Triton ----

def triton_bmm(a, b, block_m=64, block_n=64, block_k=32, split_k=1, num_warps=4, num_stages=3):
    """a [Bt,M,K] @ b [Bt,K,N] in float32 (IEEE dot, no TF32). Any strides, including 0.

    split_k > 1 writes split_k partial sums and adds them in a fixed order, so it stays
    deterministic.
    """
    import triton
    import kernels
    Bt, M, K = a.shape
    N = b.shape[2]
    if b.shape[0] != Bt:
        b = b.expand(Bt, -1, -1)
    c = torch.empty((Bt, split_k, M, N), device=a.device, dtype=torch.float32)
    k_per = triton.cdiv(triton.cdiv(K, split_k), block_k) * block_k
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), Bt * split_k)
    kernels.triton_bmm_kernel()[grid](
        a, b, c, M, N, K, k_per, *a.stride(), *b.stride(), *c.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k,
        num_warps=num_warps, num_stages=num_stages)
    return c[:, 0] if split_k == 1 else c.sum(1)


def compile_triton(model, example_inputs, block_m=64, block_n=64, block_k=32, split_k=1,
                   num_warps=4, num_stages=3):
    opts = dict(block_m=block_m, block_n=block_n, block_k=block_k, split_k=split_k,
                num_warps=num_warps, num_stages=num_stages)
    return _compile_kernel_path("triton", lambda a, b: triton_bmm(a, b, **opts), model,
                                example_inputs, opts)


# ---- TileLang ----

def tilelang_bmm(a, b, block_m=64, block_n=64, block_k=32, num_stages=2, threads=128, split_k=1):
    """a [Bt,M,K] @ b [Bt,K,N] in float32. Compiled once per (N, K, layout, config).

    split_k > 1 zero-pads K to a multiple of split_k, computes split_k partial products of
    K/split_k terms each, and adds them in a fixed order.
    """
    import kernels
    Bt, M, K = a.shape
    N = b.shape[2]
    if b.shape[0] != Bt:
        b = b.expand(Bt, -1, -1)
    if split_k > 1:
        Kc = -(-K // split_k)
        pad = Kc * split_k - K
        if pad:
            a = F.pad(a, (0, pad))
            b = F.pad(b, (0, 0, 0, pad))
        a = a.reshape(Bt, M, split_k, Kc).permute(0, 2, 1, 3).reshape(Bt * split_k, M, Kc)
        b = b.reshape(Bt * split_k, Kc, N)
        return tilelang_bmm(a, b, block_m, block_n, block_k, num_stages, threads).view(
            Bt, split_k, M, N).sum(1)
    bt_ = b.transpose(1, 2)
    trans_b = bt_.is_contiguous() and not b.is_contiguous()
    b_arg = bt_ if trans_b else b.contiguous()
    kern = kernels.tilelang_bmm_kernel(N, K, trans_b, block_m, block_n, block_k, num_stages, threads)
    return kern(a.contiguous(), b_arg)


def compile_tilelang(model, example_inputs, block_m=64, block_n=64, block_k=32, num_stages=2,
                     threads=128, split_k=1):
    import logging
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    opts = dict(block_m=block_m, block_n=block_n, block_k=block_k, num_stages=num_stages,
                threads=threads, split_k=split_k)
    return _compile_kernel_path("tilelang", lambda a, b: tilelang_bmm(a, b, **opts), model,
                                example_inputs, opts)


# --------------------------------------------------------------------------------------------
# 6 tvm: Relax + TIR, compiled to CUDA kernels
# --------------------------------------------------------------------------------------------

def _import_tvm():
    """TVM, either installed on its own or the build bundled with TileLang (which puts it on
    sys.path when imported)."""
    try:
        import tvm
    except ImportError:
        import tilelang  # noqa: F401
        import tvm
    return tvm


def _cuda_toolkit_on_path():
    """TVM compiles its CUDA source with `nvcc`. Make sure the first nvcc on PATH belongs to a
    toolkit that has its headers; otherwise put one from /usr/local/cuda-* (or $CUDA_HOME) that
    matches PyTorch's CUDA major version first. Returns the toolkit's bin directory."""
    import glob
    import shutil

    def complete(bindir):
        root = os.path.dirname(bindir)
        return bool(glob.glob(os.path.join(root, "include", "cuda_runtime.h"))
                    or glob.glob(os.path.join(root, "targets", "*", "include", "cuda_runtime.h")))

    # nvcc finds its headers relative to the directory it is started from, so a symlink in
    # /usr/local/bin does not count: the toolkit's own bin directory has to be on PATH.
    nvcc = shutil.which("nvcc")
    if nvcc and complete(os.path.dirname(nvcc)):
        return os.path.dirname(nvcc)
    major = (torch.version.cuda or "").split(".")[0]
    roots = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")]
    roots += sorted(glob.glob(f"/usr/local/cuda-{major}*"), reverse=True)
    if nvcc:
        roots.append(os.path.dirname(os.path.dirname(os.path.realpath(nvcc))))
    roots += sorted(glob.glob("/usr/local/cuda*"), reverse=True)
    for root in roots:
        b = os.path.join(root, "bin") if root else None
        if b and os.path.isfile(os.path.join(b, "nvcc")) and complete(b):
            os.environ["PATH"] = b + os.pathsep + os.environ.get("PATH", "")
            return b
    raise RuntimeError("no CUDA toolkit with nvcc and cuda_runtime.h found for TVM "
                       "(set CUDA_HOME)")


_TVM_SCHEDULES = ("fallback", "reduction", "default")


def _tvm_tir_summary(lowered):
    """Static summary of a lowered TVM Relax+TIR module for certifier soundness checks."""
    tvm = _import_tvm()
    T = tvm.tirx if hasattr(tvm, "tirx") else tvm.tir
    has_init = False
    has_non_serial_loop = False
    no_extern_libs = True
    n_primfuncs = 0

    def walk_tir(node):
        nonlocal has_init, has_non_serial_loop
        stack = [node]
        while stack:
            n = stack.pop()
            nm = type(n).__name__
            if nm == "SBlock" and getattr(n, "init", None) is not None:
                has_init = True
            if nm == "For" and n.kind not in (T.ForKind.THREAD_BINDING, T.ForKind.SERIAL):
                has_non_serial_loop = True
            for k in ("a", "b", "value", "condition", "true_value", "false_value", "body",
                      "block", "predicate", "then_case", "else_case", "min", "extent"):
                v = getattr(n, k, None)
                if v is not None and not isinstance(v, (int, float, str, bool)):
                    stack.append(v)
            for k in ("args", "indices", "seq", "iter_values"):
                v = getattr(n, k, None)
                if v is not None:
                    stack.extend(list(v))

    for gv in lowered.get_global_vars():
        fn = lowered[gv]
        if type(fn).__name__ == "PrimFunc":
            n_primfuncs += 1
            walk_tir(fn.body)
        elif gv.name_hint == "main":
            txt = fn.script()
            if "call_dps_packed" in txt or "cublas" in txt or "cudnn" in txt:
                no_extern_libs = False
    return {
        "n_primfuncs": n_primfuncs,
        "all_serial_reductions": (not has_init) and (not has_non_serial_loop),
        "has_init_blocks": has_init,
        "has_non_serial_loops": has_non_serial_loop,
        "no_extern_libs": no_extern_libs,
    }


def compile_tvm(model, example_inputs, schedule="fallback", fuse=None, opt_level=None):
    """Compile with TVM Relax for CUDA.

    Stage 1 (kept in `meta["tvm_lowered"]`, the program TVM generates code from): import the
    strict `torch.export` graph, legalize every operator to a TIR function, optionally fuse
    operators (`fuse=True`: FuseOps + FuseTIR, as TVM's default pipeline does), and schedule
    each loop nest for the GPU with `dlight`:

    * schedule="fallback": `dlight.gpu.Fallback` only. Output elements are bound to GPU
      threads; every reduction stays a serial loop over its reduce axes in the order of the
      TIR, on one float32 accumulator per output element.
    * schedule="reduction": `Reduction`, `GeneralReduction`, then `Fallback`: reductions get
      dlight's cross-thread reduction schedule.
    * schedule="default": TVM's default rule list (Matmul, GEMV, Reduction, GeneralReduction,
      Fallback): tiled GEMMs with shared-memory staging. The TVM build bundled with TileLang
      0.1.15 fails to compile this schedule for CUDA (its loop vectorizer needs a target
      query that the build does not register).

    `opt_level` (None, or 0/1/2/3): when specified, runs TVM passes under
    `tvm.transform.PassContext(opt_level=opt_level)`, defaulting `fuse` to `opt_level >= 2`
    and adding `DeadCodeElimination` at `opt_level >= 3`.

    Stage 2: TVM's own dataflow-lowering and finalization passes, code generation and nvcc.
    Nothing is dispatched to cuDNN or cuBLAS. Shapes are fixed to the example's.
    """
    import copy
    if fuse is None:
        fuse = bool(opt_level is not None and opt_level >= 2)
    pass_opt = 0 if opt_level is None else int(opt_level)
    if next(iter(list(model.parameters()) + list(model.buffers())), None) is None:
        dev = example_inputs[0].device             # a model without weights: use the inputs'
        if dev.type != "cuda":
            raise NotImplementedError(f"tvm is a GPU path; inputs are on {dev}")
    else:
        dev = _require_cuda(model, "tvm")
    if schedule not in _TVM_SCHEDULES:
        raise ValueError(f"schedule must be one of {_TVM_SCHEDULES}")
    tvm = _import_tvm()
    toolkit = _cuda_toolkit_on_path()
    from tvm import relax
    from tvm.relax.frontend.torch import from_exported_program
    from tvm.s_tir import dlight
    import tvm.relax.backend.cuda.pipeline as cuda_pipeline
    t = time.time()
    # Constants must be CPU tensors for the importer; the weights are the same bits.
    cpu_model = copy.deepcopy(model).cpu()
    torch._dynamo.reset()
    with torch.no_grad():
        ep = torch.export.export(cpu_model, tuple(x.cpu() for x in example_inputs), strict=True)
    mod = from_exported_program(ep, keep_params_as_input=False)
    target = tvm.target.Target("cuda")
    passes = list(cuda_pipeline.library_dispatch_passes(target)) + [relax.transform.LegalizeOps()]
    if fuse:
        passes += [relax.transform.AnnotateTIROpPattern(), relax.transform.FoldConstant(),
                   relax.transform.FuseOps(), relax.transform.FuseTIR()]
    if opt_level is not None and opt_level >= 3:
        passes += [relax.transform.DeadCodeElimination()]
    rules = {"fallback": [], "reduction": [dlight.gpu.Reduction(), dlight.gpu.GeneralReduction()],
             "default": [dlight.gpu.Matmul(), dlight.gpu.GEMV(), dlight.gpu.Reduction(),
                         dlight.gpu.GeneralReduction()]}[schedule] + [dlight.gpu.Fallback()]
    passes.append(dlight.ApplyDefaultSchedule(*rules))
    with tvm.transform.PassContext(opt_level=pass_opt), target:
        lowered = tvm.transform.Sequential(passes)(mod)

    @tvm.transform.module_pass(opt_level=pass_opt)
    def finish(m, _ctx):
        with target:
            return tvm.transform.Sequential(list(cuda_pipeline.dataflow_lower_passes(target))
                                            + list(cuda_pipeline.finalize_passes(target)))(m)

    try:
        with tvm.transform.PassContext(opt_level=pass_opt):
            executable = relax.build(lowered, target, relax_pipeline=finish)
    except Exception as exc:
        raise RuntimeError(f"TVM could not build schedule={schedule!r}, fuse={fuse}, "
                           f"opt_level={opt_level} for CUDA: "
                           f"{str(exc).strip().splitlines()[-1][:300]}") from exc
    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()
    vm = relax.VirtualMachine(executable, tvm.cuda(dev_id))
    main = vm["main"]

    def run(*inputs):
        out = main(*[tvm.runtime.from_dlpack(x.to(dev).contiguous()) for x in inputs])
        outs = [out] if hasattr(out, "numpy") else list(out)
        # The VM plans and reuses its storage: copy the results out.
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

    state = {}

    def tir_call(name, tensors):
        """Run one TIR function of the lowered module on torch CUDA tensors (inputs, then the
        outputs it writes in place). The functions are built on their own, with the same code
        generator and nvcc as the program; `meta["tvm_kernel_source_identical"]()` says whether
        every kernel's CUDA source is the same text as in the program."""
        if "lib" not in state:
            funcs = {}
            for gv in lowered.get_global_vars():
                f = lowered[gv]
                if isinstance(f, tvm.tirx.PrimFunc):
                    funcs[gv.name_hint] = f.with_attr("global_symbol", gv.name_hint)
            built = tvm.tirx.build(tvm.IRModule(funcs), target=target)
            state["source"] = cuda_source(built)
            # Without LLVM the host side is C source: compile and load it, as the VM does.
            import tempfile
            d = os.path.join(WORK_DIR, "tvm")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(tempfile.mkdtemp(dir=d), "kernels.so")
            built.export_library(path)
            state["lib"] = tvm.runtime.load_module(path)
        state["lib"][name](*[tvm.runtime.from_dlpack(x) for x in tensors])
        torch.cuda.synchronize(dev)

    def kernel_source_identical():
        """Every `extern "C" __global__` kernel of the standalone build appears verbatim in
        the program's CUDA source."""
        if "lib" not in state:
            return None
        import re
        split = lambda src: {k.strip() for k in re.split(r'(?=extern "C" __global__)', src)  # noqa: E731
                             if k.startswith('extern "C" __global__')}
        mine, theirs = split(state["source"]), split(cuda_source(executable.mod))
        return bool(mine) and mine <= theirs

    secs = time.time() - t + _warmup(run, example_inputs)
    opts = {"schedule": schedule, "fuse": fuse}
    if opt_level is not None:
        opts["opt_level"] = int(opt_level)
    csrc = cuda_source(executable.mod)
    summary = _tvm_tir_summary(lowered)
    summary["cuda_sha256"] = hashlib.sha256(csrc.encode()).hexdigest()
    summary["nvcc"] = str(toolkit)
    summary["device"] = str(dev)
    meta = {"tvm_lowered": lowered, "tvm_target": str(target), "tvm_version": tvm.__version__,
            "tvm_cuda_source": csrc, "tir_call": tir_call,
            "tvm_kernel_source_identical": kernel_source_identical, "nvcc": toolkit,
            "tvm_tir_summary": summary, "device": dev}
    return Compiled("tvm", opts, run, secs, source_model=model, meta=meta)


def instrument_tvm(compiled_tvm, tap_call_specs, aux_kernel_names, example_inputs,
                   *, verify_bitwise=True):
    """Instrument an already-compiled TVM Relax program with lightweight boundary taps
    and in-kernel TIR auxiliary error accumulators for runtime numerical certification."""
    from dlclv.runtime_cert import instrument_tvm_program
    return instrument_tvm_program(
        compiled_tvm,
        tap_call_specs,
        aux_kernel_names,
        example_inputs,
        verify_bitwise=verify_bitwise,
    )


# --------------------------------------------------------------------------------------------
# 7 mlir (IREE MLIR -> LLVMGPU/NVVM CUDA)
# --------------------------------------------------------------------------------------------

def compile_mlir(model, example_inputs, opt_level=3, target=None, opset=17, cache_dir=None):
    """Compile a PyTorch model through the IREE MLIR CUDA pipeline:
    PyTorch -> ONNX (opset 17) -> `iree-import-onnx` (MLIR `torch` dialect)
    -> `iree-compile` (`linalg`/`gpu`/`nvvm` MLIR -> CUDA `.vmfb`) -> `iree.runtime` CUDA VM.
    """
    import shutil
    import subprocess
    import numpy as np
    import iree.runtime as ireert

    dev = _require_cuda(model, "mlir")
    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_id)
    cuda_target = target or f"sm_{props.major}{props.minor}"
    opt_level = int(opt_level)

    for tool in ("iree-import-onnx", "iree-compile"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"IREE MLIR tool `{tool}` not found on PATH")

    t = time.time()
    onnx_path, names = export_onnx(model, example_inputs, opset=opset, out_dir=cache_dir)
    out_d = cache_dir or os.path.dirname(onnx_path)
    os.makedirs(out_d, exist_ok=True)
    mlir_path = os.path.join(out_d, f"model_opset{opset}.mlir")
    vmfb_path = os.path.join(out_d, f"model_{cuda_target}_O{opt_level}.vmfb")

    if not os.path.isfile(mlir_path):
        tmp_mlir = f"{mlir_path}.tmp.{os.getpid()}.{time.time_ns()}"
        r1 = subprocess.run(
            ["iree-import-onnx", onnx_path, "--opset-version", str(opset), "-o", tmp_mlir],
            capture_output=True, text=True,
        )
        if r1.returncode != 0:
            if os.path.exists(tmp_mlir):
                os.remove(tmp_mlir)
            raise RuntimeError(f"iree-import-onnx failed: {(r1.stderr or r1.stdout)[-600:]}")
        os.replace(tmp_mlir, mlir_path)

    if not os.path.isfile(vmfb_path):
        tmp_vmfb = f"{vmfb_path}.tmp.{os.getpid()}.{time.time_ns()}"
        r2 = subprocess.run(
            [
                "iree-compile", mlir_path,
                "--iree-hal-target-device=cuda",
                f"--iree-cuda-target={cuda_target}",
                f"--iree-opt-level=O{opt_level}",
                "-o", tmp_vmfb,
            ],
            capture_output=True, text=True,
        )
        if r2.returncode != 0:
            if os.path.exists(tmp_vmfb):
                os.remove(tmp_vmfb)
            raise RuntimeError(f"iree-compile failed: {(r2.stderr or r2.stdout)[-600:]}")
        os.replace(tmp_vmfb, vmfb_path)

    driver = "cuda" if dev_id == 0 else f"cuda://{dev_id}"
    vm_mod = ireert.load_vm_flatbuffer_file(vmfb_path, driver=driver)
    fn = getattr(vm_mod, "main_graph", None)
    if fn is None or not callable(fn):
        cands = [getattr(vm_mod, n) for n in dir(vm_mod)
                 if not n.startswith("_") and callable(getattr(vm_mod, n))]
        if not cands:
            raise RuntimeError("No callable entry function found in IREE VMFB module")
        fn = cands[0]

    def run(*inputs):
        np_ins = [x.detach().cpu().contiguous().numpy() for x in inputs]
        out = fn(*np_ins)
        if isinstance(out, (tuple, list)):
            res = [
                torch.from_numpy(np.array(o.to_host() if hasattr(o, "to_host") else o, copy=True)).to(dev)
                for o in out
            ]
            return res[0] if len(res) == 1 else tuple(res)
        arr = np.array(out.to_host() if hasattr(out, "to_host") else out, copy=True)
        return torch.from_numpy(arr).to(dev)

    secs = time.time() - t + _warmup(run, example_inputs)

    with open(vmfb_path, "rb") as f:
        vmfb_sha256 = hashlib.sha256(f.read()).hexdigest()
    try:
        iree_ver = str(getattr(ireert, "__version__", None) or "")
        if not iree_ver:
            import importlib.metadata as _im
            iree_ver = _im.version("iree-base-compiler")
    except Exception:
        iree_ver = "unknown"

    opts = {"opt_level": opt_level, "cuda_target": cuda_target, "opset": int(opset)}
    meta = {
        "onnx": onnx_path,
        "mlir_path": mlir_path,
        "vmfb_path": vmfb_path,
        "vmfb_sha256": vmfb_sha256,
        "iree_version": iree_ver,
        "cuda_target": cuda_target,
        "opt_level": opt_level,
        "device": dev,
    }
    return Compiled("mlir", opts, run, secs, artifact=vmfb_path, source_model=model, meta=meta)


BACKENDS = {"eager": compile_eager, "torch_compile": compile_torch,
            "onnxruntime_gpu": compile_ort, "tensorrt": compile_tensorrt,
            "triton": compile_triton, "tilelang": compile_tilelang, "tvm": compile_tvm,
            "mlir": compile_mlir}
