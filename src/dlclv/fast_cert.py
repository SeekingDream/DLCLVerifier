"""Ultra-Low-Overhead Sound Online Certification Primitives.

Provides:
  1. `MappedPinnedScalar`: Zero-copy CUDA mapped pinned-host scalar (`cudaHostAllocMapped`)
     so GPU kernels/reductions write a single sound float32 bound directly to host RAM
     with zero `cudaMemcpy` dispatch (~1-2 us CPU read after stream sync).
  2. `CompiledNormCertifier`: Offline-compiled sound scalar norm-envelope certifier for
     arbitrary neural network graphs (CNNs, ResNets, ViT, BERT/MiniLM/DistilBERT, GPT-2,
     Llama/SmolLM2). Uses exact operator norms (fused Conv+BN FFT/triangle-inequality SVDs,
     FP32 matmul SVDs), exact geometric diameter caps on LayerNorm/RMSNorm/Softmax/L2Norm,
     a monotone 64-point upper-envelope LUT (`O(1)` lookup), zero-copy GPU input norm,
     and per-output-logit bound vectors (`row_norms[c]`) for top-1 prediction invariance.
  3. `certify_prediction_invariance`: Sound per-logit top-1 prediction flip certification
     checking `min_{c != c*} ((y[c*] - y[c]) - (b[c*] + b[c])) > 0` alongside `L_inf` margins.
  4. Fused zero-copy Triton bound-reduction helpers for GPU DSL kernels (GEMM, LayerNorm,
     RMSNorm, Reduction, Attention/FlashAttention, FusedLinear+Act).
"""
from __future__ import annotations

import bisect
import ctypes
import math
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import fpmodel as fpm
from .backsub import _torch


# --------------------------------------------------------------------------------------------
# 1. Zero-Copy CUDA Mapped Pinned Scalar (`cudaHostAllocMapped`)
# --------------------------------------------------------------------------------------------

_LIBCUDART = None


def _get_cudart():
    global _LIBCUDART
    if _LIBCUDART is not None:
        return _LIBCUDART
    for libname in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            _LIBCUDART = ctypes.CDLL(libname)
            return _LIBCUDART
        except OSError:
            continue
    return None


class MappedPinnedScalar:
    """1-slot (16-byte aligned) CUDA mapped pinned host buffer accessible from both GPU
    kernels (as a 1D `int32` CUDA tensor) and CPU RAM (zero-copy `ctypes` read)."""

    def __init__(self):
        self.host_ptr = ctypes.c_void_p()
        self.dev_ptr = ctypes.c_void_p()
        self._freed = True
        self.ok = False
        self.arr = None
        self.farr = None
        self.dev_tensor = None
        self.dev_float_tensor = None

        rt = _get_cudart()
        torch = _torch()
        if rt is None or not torch.cuda.is_available():
            return
        try:
            # Ensure CUDA context is initialized on current device
            _ = torch.cuda.current_device()
            cudaHostAllocMapped = 0x02
            rc1 = rt.cudaHostAlloc(
                ctypes.byref(self.host_ptr), ctypes.c_size_t(16), ctypes.c_uint(cudaHostAllocMapped)
            )
            if rc1 != 0 or not self.host_ptr.value:
                return
            self._freed = False
            rc2 = rt.cudaHostGetDevicePointer(
                ctypes.byref(self.dev_ptr), self.host_ptr, ctypes.c_uint(0)
            )
            if rc2 != 0 or not self.dev_ptr.value:
                self.close()
                return
            self.arr = (ctypes.c_int32 * 4).from_address(self.host_ptr.value)
            self.farr = (ctypes.c_float * 4).from_address(self.host_ptr.value)
            self.arr[0] = 0
            self.arr[1] = 0
            self._seq = 0
            self.host_ptr_val = int(self.host_ptr.value)
            self.dev_ptr_val = int(self.dev_ptr.value)
            self._scratch = torch.zeros(36, dtype=torch.float32, device="cuda")
            self.scratch_ptr_val = int(self._scratch.data_ptr())

            class _View:
                def __init__(self_, dptr, typestr):
                    self_.__cuda_array_interface__ = {
                        "shape": (4,),
                        "typestr": typestr,
                        "data": (dptr, False),
                        "version": 3,
                    }

            self._iview = _View(self.dev_ptr.value, "<i4")
            self._fview = _View(self.dev_ptr.value, "<f4")
            self.dev_tensor = torch.as_tensor(self._iview, device="cuda")
            self.dev_float_tensor = torch.as_tensor(self._fview, device="cuda")
            self.ok = True
        except Exception:
            self.close()

    def next_seq(self) -> int:
        s = (self._seq + 1) & 0x7FFFFFFF
        if s == 0:
            s = 1
        self._seq = s
        return s

    def reset(self) -> None:
        if self.arr is not None:
            self.arr[0] = 0

    def read_float_from_bits(self) -> float:
        return struct.unpack("<f", struct.pack("<i", int(self.arr[0])))[0]

    def read_float(self) -> float:
        return float(self.farr[0])

    def close(self) -> None:
        if not self._freed and self.host_ptr.value:
            rt = _get_cudart()
            if rt is not None:
                try:
                    rt.cudaFreeHost(self.host_ptr)
                except Exception:
                    pass
            self._freed = True
            self.ok = False

    def __del__(self):
        self.close()


class MappedHostBuffer:
    """Zero-copy GPU-writable / CPU-readable float32 array backed by `cudaHostAllocMapped`.

    Allows a Triton or TileLang kernel to store 1 scalar per CTA directly into pinned host
    RAM (`self.gpu_tensor`, zero extra `cudaMemcpy`, zero extra kernel launch), which the
    host CPU reduces in exact FP64 (~0.3 us) immediately after kernel completion.
    """

    def __init__(self, n_floats: int):
        self.n_floats = max(int(n_floats), 16)
        self.host_ptr = ctypes.c_void_p()
        self.dev_ptr = ctypes.c_void_p()
        self._freed = True
        self.ok = False
        self.gpu_tensor = None
        self.host_ptr_val = 0
        self.dev_ptr_val = 0

        rt = _get_cudart()
        torch = _torch()
        if rt is None or not torch.cuda.is_available():
            return
        try:
            _ = torch.cuda.current_device()
            nbytes = max(self.n_floats * 4, 256)
            rc1 = rt.cudaHostAlloc(
                ctypes.byref(self.host_ptr), ctypes.c_size_t(nbytes), ctypes.c_uint(0x02)
            )
            if rc1 != 0 or not self.host_ptr.value:
                return
            self._freed = False
            rc2 = rt.cudaHostGetDevicePointer(
                ctypes.byref(self.dev_ptr), self.host_ptr, ctypes.c_uint(0)
            )
            if rc2 != 0 or not self.dev_ptr.value:
                self.close()
                return
            self.host_ptr_val = int(self.host_ptr.value)
            self.dev_ptr_val = int(self.dev_ptr.value)
            n_f = self.n_floats

            class _View:
                def __init__(self_, dptr):
                    self_.__cuda_array_interface__ = {
                        "shape": (n_f,),
                        "typestr": "<f4",
                        "data": (dptr, False),
                        "version": 3,
                    }

            self._fview = _View(self.dev_ptr.value)
            self.gpu_tensor = torch.as_tensor(self._fview, device="cuda")
            self.ok = True
        except Exception:
            self.close()

    def close(self) -> None:
        self.gpu_tensor = None
        self._fview = None
        if not self._freed and self.host_ptr.value:
            rt = _get_cudart()
            if rt is not None:
                try:
                    rt.cudaFreeHost(self.host_ptr)
                except Exception:
                    pass
            self._freed = True
            self.ok = False

    def __del__(self):
        self.close()


# --------------------------------------------------------------------------------------------
# 2. Fast 1-Launch Zero-Copy Triton Input-Norm Kernels (Module Global Scope for Triton JIT)
# --------------------------------------------------------------------------------------------

try:
    import triton as _triton
    import triton.language as tl

    @_triton.jit
    def _vec_norm_sq_zerocopy(X, OutF, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.sum(x * x, axis=0)
        tl.atomic_add(OutF, s)

    @_triton.jit
    def _embed_norm_sq_zerocopy(Ids, RowNorms, OutF, N, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        idx = tl.load(Ids + offs, mask=mask, other=0).to(tl.int64)
        rn = tl.load(RowNorms + idx, mask=mask, other=0.0).to(tl.float32)
        s = tl.sum(rn * rn, axis=0)
        tl.store(OutF, s)

    @_triton.jit
    def _max_f32_zerocopy(X, OutBits, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        bad = (x != x) | (x == float("inf")) | (x == float("-inf"))
        val = tl.where(bad, float("inf"), tl.abs(x))
        m = tl.max(val, axis=0)
        bits = m.to(tl.int32, bitcast=True)
        tl.atomic_max(OutBits, bits)

    _TRITON_KERNELS: Optional[Dict[str, Any]] = {
        "vec_norm": _vec_norm_sq_zerocopy,
        "embed_norm": _embed_norm_sq_zerocopy,
        "max_f32": _max_f32_zerocopy,
    }
except Exception:
    _TRITON_KERNELS = None


def _get_triton_norm_kernels():
    return _TRITON_KERNELS


def _fast_vec_l2_norm(x, mapped: Optional[MappedPinnedScalar], cuda_lib: Any = None) -> float:
    """Compute a sound outward-rounded L2 norm `||x||_2 * (1 + 1e-5)` with minimal latency (~4-10 us)."""
    torch = _torch()
    if x.is_cuda and mapped is not None and mapped.ok and x.dtype == torch.float32:
        xc = x if x.is_contiguous() else x.contiguous()
        N = int(xc.numel())
        if N == 0:
            return 0.0
        if cuda_lib is None:
            from .fast_cuda import get_fast_cuda_lib
            cuda_lib = get_fast_cuda_lib()
        if cuda_lib is not None:
            stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
            seq = mapped.next_seq()
            sq = float(cuda_lib.launch_vec_norm_sq(
                xc.data_ptr(), mapped.scratch_ptr_val, mapped.dev_ptr_val, mapped.host_ptr_val,
                N, seq, stream_ptr,
            ))
            if math.isfinite(sq) and sq >= 0.0:
                g_sq = fpm.FORMATS["float32"].gamma(min(N + 2, 1000000))
                if g_sq < 0.25:
                    return math.sqrt(sq / (1.0 - g_sq)) * 1.00001
        kerns = _get_triton_norm_kernels()
        if kerns is not None:
            xc_flat = xc.reshape(-1)
            mapped.farr[0] = 0.0
            BLOCK = 1024 if N >= 1024 else max(32, 1 << (N - 1).bit_length())
            grid = ((N + BLOCK - 1) // BLOCK,)
            kerns["vec_norm"][grid](xc_flat, mapped.dev_float_tensor, N, BLOCK=BLOCK, num_warps=4)
            torch.cuda.synchronize(x.device)
            sq = mapped.read_float()
            if math.isfinite(sq) and sq >= 0.0:
                g_sq = fpm.FORMATS["float32"].gamma(min(N + 2, 1000000))
                if g_sq < 0.25:
                    return math.sqrt(sq / (1.0 - g_sq)) * 1.00001
    return float(x.float().norm().item()) * 1.00001


def _fast_embed_l2_norm(ids, row_norms, mapped: Optional[MappedPinnedScalar], cuda_lib: Any = None) -> float:
    """Compute sound outward-rounded `||row_norms[ids]||_2` in 1 micro-kernel launch (~4-6 us)."""
    torch = _torch()
    if ids.is_cuda and mapped is not None and mapped.ok:
        ic = ids if (ids.is_contiguous() and ids.dtype == torch.int64) else ids.to(torch.int64).contiguous()
        N = int(ic.numel())
        if N == 0:
            return 0.0
        if cuda_lib is None:
            from .fast_cuda import get_fast_cuda_lib
            cuda_lib = get_fast_cuda_lib()
        if cuda_lib is not None:
            stream_ptr = torch.cuda.current_stream(ids.device).cuda_stream
            seq = mapped.next_seq()
            sq = float(cuda_lib.launch_embed_norm_sq(
                ic.data_ptr(), row_norms.data_ptr(), mapped.dev_ptr_val, mapped.host_ptr_val,
                N, seq, stream_ptr,
            ))
            if math.isfinite(sq) and sq >= 0.0:
                return math.sqrt(sq) * 1.0001
        kerns = _get_triton_norm_kernels()
        if kerns is not None and N <= 1024:
            BLOCK = max(32, 1 << (N - 1).bit_length())
            mapped.farr[0] = 0.0
            kerns["embed_norm"][(1,)](ic.reshape(-1), row_norms, mapped.dev_float_tensor, N, BLOCK=BLOCK, num_warps=2)
            torch.cuda.synchronize(ids.device)
            sq = mapped.read_float()
            if math.isfinite(sq) and sq >= 0.0:
                return math.sqrt(sq) * 1.0001
    return float(row_norms[ids].norm().item()) * 1.0001


# --------------------------------------------------------------------------------------------
# 3. Sound Fast Spectral Norms & Compiled Scalar Norm-Envelope Certifier
# --------------------------------------------------------------------------------------------

def _conv2d_spec_norm_fast(w_t, stride, groups: int, in_hw) -> float:
    """Fast sound upper bound on Conv2d L2 operator norm.

    - 1x1 conv: exact FP32 SVD * (1 + 1e-4).
    - Depthwise conv: exact 2D FFT max magnitude over zero-padded grid * (1 + 1e-4).
    - General conv with small channel product (`Co * Cig <= 32768`): exact 2D FFT SVD.
    - Large channel product (`Co * Cig > 32768`, e.g. ResNet-50 512x512 3x3): exact
      triangle-inequality sum over spatial taps `sum_{i,j} ||W[:, :, i, j]||_2` (0.01s,
      100% sound since every spatial shift operator has L2 norm <= 1).
    """
    torch = _torch()
    w = w_t.detach().float()
    Co, Cig, kh, kw = w.shape
    if kh == 1 and kw == 1:
        if groups == 1:
            return float(torch.linalg.svdvals(w.reshape(Co, Cig)).max().item()) * (1.0 + 1e-4)
        co_g = Co // groups
        return float(torch.linalg.svdvals(w.reshape(groups, co_g, Cig)).max().item()) * (1.0 + 1e-4)
    if groups == Co and Cig == 1:
        H, W = max(int(in_hw[0]), kh), max(int(in_hw[1]), kw)
        F = torch.fft.rfft2(w[:, 0, :, :], s=(H + kh - 1, W + kw - 1))
        return float(F.abs().max().item()) * (1.0 + 1e-4)
    if groups == 1:
        H, W = max(int(in_hw[0]), kh), max(int(in_hw[1]), kw)
        Hp, Wp = H + kh - 1, W + kw - 1
        n_freq = Hp * (Wp // 2 + 1)
        if Co * Cig <= 32768 and n_freq * Co * Cig <= 256_000_000:
            F = torch.fft.rfft2(w, s=(Hp, Wp))
            Fm = F.permute(2, 3, 0, 1).reshape(-1, Co, Cig)
            smax = 0.0
            bs = 4096
            for i in range(0, Fm.shape[0], bs):
                m = float(torch.linalg.svdvals(Fm[i:i + bs]).max().item())
                if m > smax:
                    smax = m
            return smax * (1.0 + 1e-4)
        # Fast, 100% sound triangle-inequality upper bound: ||sum_{i,j} W_{i,j} S_{i,j}||_2 <= sum_{i,j} ||W_{i,j}||_2
        tap_sum = 0.0
        for i in range(kh):
            for j in range(kw):
                tap_sum += float(torch.linalg.svdvals(w[:, :, i, j]).max().item())
        return tap_sum * (1.0 + 1e-4)
    co_g = Co // groups
    return max(_conv2d_spec_norm_fast(w[g * co_g:(g + 1) * co_g], stride, 1, in_hw) for g in range(groups))


class CompiledNormCertifier:
    """Offline-compiled sound O(1)/O(L) scalar norm-envelope online certifier.

    Precomputes operator norms and builds a monotone 64-point upper-envelope LUT over
    the scalar input norm `mu = ||x||_2` (or `||E(ids)||_2` for NLP) so online certification
    runs in `~0.01-0.05 ms` (<1%-8% of inference) while returning sound per-output-logit
    bound tensors.
    """

    def __init__(self, rt):
        self.rt = rt
        self.k = rt._template.k
        self.m = rt.match
        self.exact_ref = rt._template.exact_ref
        self.dev = rt._template.dev
        self.fmt = fpm.FORMATS["float32"]
        self.u = self.fmt.u
        self.eta = self.fmt.eta
        self.safety = fpm.SAFETY

        self.ops: List[tuple] = []
        self.const_M: Dict[str, float] = {}
        self.const_inf: Dict[str, float] = {}
        self.embed_row_norms: Dict[int, Any] = {}
        self.final_row_norms: Dict[int, Any] = {}   # out_slot -> 1D float32 GPU tensor of ||W[:, c]||_2
        self.final_head_meta: Dict[int, tuple] = {} # out_slot -> (in_slot, g1, g2, eta_m, bias_u, is_ident)
        self.mapped: Optional[MappedPinnedScalar] = None
        self.fail_reason = ""
        self.ok = self._compile()

        # Build O(1) monotone LUT when model has a single dynamic norm input
        self._lut_mu: Optional[List[float]] = None
        self._lut_vals: Optional[List[Tuple[float, Optional[Tuple[float, float]]]]] = None
        self._single_mode: Optional[Tuple[str, Any]] = None
        self._cuda_lib = None
        self._cert_stream = None
        self._cert_stream_ptr: int = 0
        self._g_sq_cache: Dict[int, float] = {}
        self._out_scalar_nps = []
        self._out_scalar_bufs = []
        if self.ok:
            self.mapped = MappedPinnedScalar()
            from .fast_cuda import get_fast_cuda_lib
            self._cuda_lib = get_fast_cuda_lib()
            torch = _torch()
            if torch.cuda.is_available() and self._cuda_lib is not None:
                self._cert_stream = torch.cuda.Stream()
                self._cert_stream_ptr = int(self._cert_stream.cuda_stream)
            for _ in self.out_shapes:
                arr = np.zeros((), dtype=np.float64)
                self._out_scalar_nps.append(arr)
                self._out_scalar_bufs.append(torch.from_numpy(arr))
            self.final_row_norms_np: Dict[int, np.ndarray] = {
                s: rn.detach().double().cpu().numpy() for s, rn in self.final_row_norms.items()
            }
            self._build_monotone_lut()

    def _side_weight_folding(self, side: int) -> bool:
        g = self.m.graph_1 if side == 1 else self.m.graph_2
        imp = g.meta.get("impl") or {}
        return bool(imp.get("weight_folding") or imp.get("backend") in ("mlir", "onnxruntime_gpu"))

    def _compile(self) -> bool:
        torch = _torch()
        k = self.k
        c0 = self.rt._template._rt_const_c0
        wf1 = self._side_weight_folding(1)
        wf2 = self._side_weight_folding(2)
        extra_k1 = 2 if wf1 else 1
        extra_k2 = 2 if wf2 else 1

        vid_to_slot: Dict[str, int] = {}

        def slot(v: str) -> int:
            s = vid_to_slot.get(v)
            if s is None:
                s = len(vid_to_slot)
                vid_to_slot[v] = s
            return s

        exact_zero_err = set()
        for vid, v in k.values.items():
            if v.kind == "const" and vid in c0:
                exact_zero_err.add(vid)
                t = c0[vid]
                if t.is_floating_point():
                    td = t.double()
                    self.const_M[vid] = float(td.norm().item()) * (1.0 + 1e-11)
                    self.const_inf[vid] = float(td.abs().max().item()) * (1.0 + 1e-11)
                else:
                    self.const_M[vid] = 0.0
                    self.const_inf[vid] = 0.0
            elif v.kind == "input" and np.dtype(v.dtype).kind != "f":
                exact_zero_err.add(vid)

        # Fused conv -> batch_norm detection for tighter spectral norm
        fused_bn_of_conv = {}
        skip_bn_nodes = set()
        for u in self.m.units:
            for nid in u.canonical_nodes_1:
                n = k.nodes[nid]
                if n.op == "conv":
                    out_v = n.outputs[0]
                    cons = k.consumers(out_v)
                    if len(cons) == 1 and cons[0].op == "batch_norm" and out_v not in k.outputs:
                        bn = cons[0]
                        if all(i is None or k.values[i].kind == "const" for i in bn.inputs[1:]):
                            fused_bn_of_conv[nid] = bn
                            skip_bn_nodes.add(bn.id)

        # L2 normalize pattern: div(x, max(sqrt(reduce_sum(x^2)), eps))
        l2_norm_div_nodes = {}
        l2_norm_aux_nodes = set()
        for nid, n in k.nodes.items():
            if n.op == "div" and len(n.inputs) == 2:
                x_v, d_v = n.inputs
                dp = k.producer(d_v)
                if dp is not None and dp.op == "max":
                    for ci in dp.inputs:
                        sp = k.producer(ci)
                        if sp is not None and sp.op == "sqrt":
                            rp = k.producer(sp.inputs[0])
                            if rp is not None and rp.op == "reduce_sum":
                                sq = k.producer(rp.inputs[0])
                                if sq is not None and (
                                    (sq.op == "mul" and sq.inputs[0] == x_v and sq.inputs[1] == x_v)
                                    or (sq.op == "pow" and sq.inputs[0] == x_v)
                                ):
                                    l2_norm_div_nodes[nid] = x_v
                                    l2_norm_aux_nodes.update([dp.id, sp.id, rp.id, sq.id])
                                    break

        id_units = self.rt.plan.identical_units
        self.in_specs = []
        for b in self.m.input_pairs:
            v = b.value_1
            self.in_specs.append((slot(v), k.values[v].input_index, np.dtype(k.values[v].dtype).kind == "f"))
        for vid, v in k.values.items():
            if v.kind == "const":
                slot(vid)

        out_vids = {b.value_1 for b, _ in self.m.output_pairs}
        # Track final linear head (matmul_const -> optional const bias add -> output)
        # so we can return exact per-output-logit bound vectors!
        matmul_row_norms_by_slot: Dict[int, Tuple[Any, int, float, float, float, bool]] = {}

        for u in self.m.units:
            is_ident = (u.id in id_units) and (not self.exact_ref)
            for nid in u.canonical_nodes_1:
                if nid in skip_bn_nodes or nid in l2_norm_aux_nodes:
                    continue
                n = k.nodes[nid]
                o = n.outputs[0]
                vo = k.values[o]
                so = slot(o)
                if np.dtype(vo.dtype).kind != "f":
                    exact_zero_err.add(o)
                    self.ops.append((0, so))
                    continue
                n_out = int(vo.numel)
                sqrt_no = math.sqrt(max(n_out, 1))
                op = n.op
                all_in_exact = all((i is None or i in exact_zero_err) for i in n.inputs)

                if op in ("cos", "sin"):
                    iv = slot(n.inputs[0])
                    if all_in_exact:
                        exact_zero_err.add(o)
                    self.ops.append((13, so, iv, 1.0, 0.0, 3.0 * self.u * self.safety,
                                     2.0 * sqrt_no * self.eta, sqrt_no, is_ident or all_in_exact))
                    continue

                if op == "sqrt":
                    if all_in_exact:
                        self.ops.append((0, so))
                        continue
                    self.fail_reason = f"dynamic sqrt {nid}"
                    return False

                if op in ("reshape", "permute", "slice", "neg", "abs", "relu"):
                    if all_in_exact:
                        exact_zero_err.add(o)
                    self.ops.append((1, so, slot(n.inputs[0])))
                    continue

                if op == "pad":
                    c_pad = self.const_inf.get(n.inputs[1], 0.0) if len(n.inputs) > 1 and n.inputs[1] else 0.0
                    in_n = int(k.values[n.inputs[0]].numel)
                    self.ops.append((2, so, slot(n.inputs[0]), c_pad * math.sqrt(max(n_out - in_n, 0))))
                    continue

                if op == "cast":
                    if all_in_exact:
                        exact_zero_err.add(o)
                        self.ops.append((17, so, sqrt_no))
                        continue
                    self.ops.append((1, so, slot(n.inputs[0])))
                    continue

                if op == "broadcast_to":
                    if all_in_exact:
                        exact_zero_err.add(o)
                    in_n = max(int(k.values[n.inputs[0]].numel), 1)
                    self.ops.append((3, so, slot(n.inputs[0]), math.sqrt(n_out / in_n)))
                    continue

                if op == "concat":
                    if all_in_exact:
                        exact_zero_err.add(o)
                    self.ops.append((4, so, tuple(slot(i) for i in n.inputs)))
                    continue

                if op == "gather":
                    tbl, idx = n.inputs[0], n.inputs[1]
                    if k.values[tbl].kind == "const" and tbl in c0:
                        rn = c0[tbl].double().norm(dim=-1).float().contiguous().to(self.dev)
                        self.embed_row_norms[so] = rn
                        idx_pos = k.values[idx].input_index if k.values[idx].kind == "input" else None
                        n_rows = max(n_out // max(int(c0[tbl].shape[-1]), 1), 1)
                        fallback_m = float(rn.max().item()) * math.sqrt(n_rows) * (1.0 + 1e-6)
                        self.ops.append((5, so, idx_pos, fallback_m))
                        continue
                    self.fail_reason = f"non-const gather {nid}"
                    return False

                if op == "conv":
                    x_v, w_v = n.inputs[0], n.inputs[1]
                    b_v = n.inputs[2] if len(n.inputs) > 2 else None
                    if k.values[w_v].kind != "const" or w_v not in c0:
                        self.fail_reason = f"non-const conv {nid}"
                        return False
                    W = c0[w_v].double()
                    Co, Cig, kh, kw = W.shape
                    K = int(Cig * kh * kw)
                    stride = n.attrs.get("stride", (1, 1))
                    sh, sw = (int(stride[0]), int(stride[1])) if isinstance(stride, (tuple, list)) else (int(stride), int(stride))
                    groups = int(n.attrs.get("groups", 1))
                    in_shp = k.values[x_v].shape
                    in_hw = (in_shp[-2], in_shp[-1])
                    receptive = math.sqrt(math.ceil(kh / sh) * math.ceil(kw / sw))
                    F_w = (float(W.norm().item()) if groups == 1 else float(W.reshape(groups, -1).norm(dim=1).max().item())) * (1.0 + 1e-11)
                    g1 = self.fmt.gamma(K + extra_k1) * self.safety
                    g2 = self.fmt.gamma(K + extra_k2) * self.safety
                    eta_c = sqrt_no * 2 * K * self.eta * self.safety
                    b_norm = 0.0
                    if b_v is not None and b_v in c0:
                        spatial = int(vo.shape[-2] * vo.shape[-1])
                        b_norm = float(c0[b_v].double().norm().item()) * math.sqrt(spatial) * (1.0 + 1e-11)

                    if nid in fused_bn_of_conv:
                        bn = fused_bn_of_conv[nid]
                        so_bn = slot(bn.outputs[0])
                        eps = float(bn.attrs.get("eps", 1e-5))
                        bw = c0[bn.inputs[1]].double() if bn.inputs[1] is not None else torch.ones(Co, dtype=torch.float64, device=self.dev)
                        bb = c0[bn.inputs[2]].double() if bn.inputs[2] is not None else torch.zeros(Co, dtype=torch.float64, device=self.dev)
                        bm = c0[bn.inputs[3]].double()
                        bv = c0[bn.inputs[4]].double()
                        s_vec = bw / torch.sqrt(bv + eps)
                        s_inf = float(s_vec.abs().max().item()) * (1.0 + 1e-11)
                        W_eff = W * s_vec.reshape(Co, 1, 1, 1)
                        L_eff = _conv2d_spec_norm_fast(W_eff, stride, groups, in_hw)
                        b_conv = c0[b_v].double() if (b_v is not None and b_v in c0) else torch.zeros(Co, dtype=torch.float64, device=self.dev)
                        t_eff = bb + s_vec * (b_conv - bm)
                        spatial = int(vo.shape[-2] * vo.shape[-1])
                        t_norm = float(t_eff.norm().item()) * math.sqrt(spatial) * (1.0 + 1e-11)
                        bm_norm = float((s_vec * bm).norm().item()) * math.sqrt(spatial) * (1.0 + 1e-11)
                        rf1 = s_inf * g1 * receptive * F_w + 6.0 * self.u * L_eff
                        rf2 = s_inf * g2 * receptive * F_w + 6.0 * self.u * L_eff
                        rb = 6.0 * self.u * (t_norm + bm_norm + s_inf * b_norm) + s_inf * eta_c + 6.0 * sqrt_no * self.eta
                        self.ops.append((6, so_bn, slot(x_v), L_eff, t_norm, rf1, rf2, rb, is_ident))
                    else:
                        L_w = _conv2d_spec_norm_fast(W, stride, groups, in_hw)
                        rf1 = g1 * receptive * F_w + (self.u * L_w if b_v is not None else 0.0)
                        rf2 = g2 * receptive * F_w + (self.u * L_w if b_v is not None else 0.0)
                        rb = (self.u * b_norm if b_v is not None else 0.0) + eta_c
                        self.ops.append((6, so, slot(x_v), L_w, b_norm, rf1, rf2, rb, is_ident))
                    continue

                if op == "batch_norm":
                    x_v = n.inputs[0]
                    Co = int(vo.shape[1])
                    eps = float(n.attrs.get("eps", 1e-5))
                    bw = c0[n.inputs[1]].double() if n.inputs[1] is not None else torch.ones(Co, dtype=torch.float64, device=self.dev)
                    bb = c0[n.inputs[2]].double() if n.inputs[2] is not None else torch.zeros(Co, dtype=torch.float64, device=self.dev)
                    bm = c0[n.inputs[3]].double()
                    bv = c0[n.inputs[4]].double()
                    s_vec = bw / torch.sqrt(bv + eps)
                    L_s = float(s_vec.abs().max().item()) * (1.0 + 1e-11)
                    spatial = int(n_out // max(Co, 1))
                    t_vec = bb - s_vec * bm
                    t_norm = float(t_vec.norm().item()) * math.sqrt(spatial) * (1.0 + 1e-11)
                    bm_norm = float((s_vec * bm).norm().item()) * math.sqrt(spatial) * (1.0 + 1e-11)
                    rf = 6.0 * self.u * L_s
                    rb = 6.0 * self.u * (t_norm + bm_norm) + 6.0 * sqrt_no * self.eta
                    self.ops.append((6, so, slot(x_v), L_s, t_norm, rf, rf, rb, is_ident))
                    continue

                if op == "matmul":
                    a_v, b_v = n.inputs[0], n.inputs[1]
                    K = int(k.values[a_v].shape[-1])
                    g1 = self.fmt.gamma(K + extra_k1) * self.safety
                    g2 = self.fmt.gamma(K + extra_k2) * self.safety
                    eta_m = sqrt_no * 2 * K * self.eta * self.safety
                    if k.values[b_v].kind == "const" and b_v in c0:
                        W = c0[b_v].float()
                        W2 = W.reshape(-1, W.shape[-1]) if W.ndim >= 2 else W.unsqueeze(0)
                        L_w = float(torch.linalg.svdvals(W2).max().item()) * (1.0 + 1e-4)
                        F_w = float(W2.double().norm().item()) * (1.0 + 1e-11)
                        rn_vec = (W2.double().norm(dim=0) * (1.0 + 1e-11)).to(dtype=torch.float32, device=self.dev)
                        R_w = float(rn_vec.max().item())
                        sa = slot(a_v)
                        self.ops.append((7, so, sa, L_w, F_w, R_w, g1, g2, eta_m, is_ident))
                        # Save per-logit row norms if this feeds the output (directly or via bias add)
                        cons_o = k.consumers(o)
                        feeds_out = (o in out_vids) or (
                            len(cons_o) == 1 and cons_o[0].op == "add" and cons_o[0].outputs[0] in out_vids
                        )
                        if feeds_out and int(rn_vec.numel()) == int(vo.shape[-1]):
                            matmul_row_norms_by_slot[so] = (rn_vec, sa, g1, g2, 2.0 * K * self.eta * self.safety, is_ident)
                            if o in out_vids:
                                self.final_row_norms[so] = rn_vec
                                self.final_head_meta[so] = (sa, g1, g2, 2.0 * K * self.eta * self.safety, 0.0, is_ident)
                    else:
                        self.ops.append((8, so, slot(a_v), slot(b_v), g1, g2, eta_m, is_ident))
                    continue

                if op == "add":
                    if all_in_exact:
                        exact_zero_err.add(o)
                    dyn_ins = [i for i in n.inputs if k.values[i].kind != "const"]
                    const_ins = [i for i in n.inputs if k.values[i].kind == "const"]
                    c_norm_sum = 0.0
                    is_mask_add = False
                    for ci in const_ins:
                        if ci in c0:
                            tc = c0[ci].double()
                            if bool(((tc == 0.0) | (tc <= -1e30)).all()):
                                is_mask_add = True
                                continue
                            in_n = max(int(tc.numel()), 1)
                            c_norm_sum += float(tc.norm().item()) * math.sqrt(n_out / in_n) * (1.0 + 1e-11)
                    non_exact_dyn = [i for i in dyn_ins if i not in exact_zero_err]
                    if (is_mask_add and len(dyn_ins) == 1 and c_norm_sum == 0.0) or (
                        len(non_exact_dyn) == 1 and len(non_exact_dyn) < len(dyn_ins) and c_norm_sum == 0.0
                    ):
                        self.ops.append((1, so, slot(non_exact_dyn[0] if non_exact_dyn else dyn_ins[0])))
                    elif len(dyn_ins) == 0:
                        self.ops.append((17, so, c_norm_sum))
                    else:
                        u_add = 0.0 if is_ident else self.u * max(len(n.inputs) - 1, 1) * self.safety
                        dyn_slots = tuple(slot(i) for i in dyn_ins)
                        self.ops.append((9, so, dyn_slots, c_norm_sum, u_add, sqrt_no * self.eta))
                        if o in out_vids and len(dyn_slots) == 1 and dyn_slots[0] in matmul_row_norms_by_slot:
                            rn_vec, sa, g1, g2, eta_el, m_ident = matmul_row_norms_by_slot[dyn_slots[0]]
                            self.final_row_norms[so] = rn_vec
                            self.final_head_meta[so] = (sa, g1, g2, eta_el + self.eta, u_add, m_ident and is_ident)
                    continue

                if op == "mul":
                    if all_in_exact:
                        exact_zero_err.add(o)
                    dyn_ins = [i for i in n.inputs if k.values[i].kind != "const"]
                    const_ins = [i for i in n.inputs if k.values[i].kind == "const"]
                    c_scale = 1.0
                    for ci in const_ins:
                        c_scale *= self.const_inf.get(ci, 1.0)
                    u_mul = 0.0 if is_ident else self.u * max(len(n.inputs) - 1, 1) * self.safety
                    if len(dyn_ins) == 0:
                        self.ops.append((17, so, c_scale))
                    elif len(dyn_ins) == 1:
                        self.ops.append((10, so, slot(dyn_ins[0]), c_scale, u_mul, sqrt_no * self.eta))
                    elif len(dyn_ins) == 2:
                        a_d, b_d = dyn_ins[0], dyn_ins[1]
                        if b_d in exact_zero_err and a_d not in exact_zero_err:
                            self.ops.append((10, so, slot(a_d), c_scale, u_mul, sqrt_no * self.eta))
                        elif a_d in exact_zero_err and b_d not in exact_zero_err:
                            self.ops.append((10, so, slot(b_d), c_scale, u_mul, sqrt_no * self.eta))
                        else:
                            self.ops.append((11, so, slot(a_d), slot(b_d), c_scale, u_mul, sqrt_no * self.eta))
                    else:
                        self.fail_reason = f"mul {len(dyn_ins)} dyn inputs"
                        return False
                    continue

                if op == "div":
                    if nid in l2_norm_div_nodes:
                        n_rows = max(int(n_out // max(vo.shape[-1], 1)), 1)
                        self.ops.append((16, so, slot(l2_norm_div_nodes[nid]), math.sqrt(n_rows),
                                         self.u * 8.0 * math.sqrt(n_rows)))
                        continue
                    a_v, b_v = n.inputs[0], n.inputs[1]
                    if k.values[b_v].kind == "const" and b_v in c0:
                        min_b = float(c0[b_v].double().abs().min().item())
                        if min_b > 0.0:
                            inv_s = (1.0 / min_b) * (1.0 + 1e-11)
                            u_d = 0.0 if is_ident else self.u * self.safety
                            self.ops.append((10, so, slot(a_v), inv_s, u_d, sqrt_no * self.eta))
                            continue
                    bp = k.producer(b_v)
                    if b_v in exact_zero_err or (bp is not None and bp.op == "max"):
                        lb_d = None
                        if bp is not None and bp.op == "max":
                            for ci in bp.inputs:
                                if k.values[ci].kind == "const" and ci in c0:
                                    v_c = float(c0[ci].double().min().item())
                                    if v_c > 0.0:
                                        lb_d = v_c
                        if lb_d is not None and lb_d > 0.0:
                            inv_s = (1.0 / lb_d) * (1.0 + 1e-11)
                            u_d = 0.0 if is_ident else self.u * self.safety
                            self.ops.append((10, so, slot(a_v), inv_s, u_d, sqrt_no * self.eta))
                            continue
                    self.fail_reason = f"div {nid}"
                    return False

                if op in ("layer_norm", "rms_norm"):
                    x_v = n.inputs[0]
                    axes = tuple(n.attrs.get("axes") or (-1,))
                    eps = float(n.attrs.get("eps", 1e-5))
                    D_norm = 1
                    for a in axes:
                        D_norm *= int(vo.shape[a])
                    n_rows = max(int(n_out // max(D_norm, 1)), 1)
                    w_v = n.inputs[1] if len(n.inputs) > 1 else None
                    b_v = n.inputs[2] if len(n.inputs) > 2 else None
                    L_w = self.const_inf.get(w_v, 1.0) if w_v is not None else 1.0
                    M_b = (self.const_M.get(b_v, 0.0) * math.sqrt(n_rows)) if b_v is not None else 0.0
                    cap_y = sqrt_no * L_w
                    lip = (1.01 * L_w) / math.sqrt(eps)
                    g_n = (self.fmt.gamma(D_norm + 4) + 8.0 * self.u) * self.safety
                    self.ops.append((12, so, slot(x_v), cap_y, M_b, lip, g_n, math.sqrt(D_norm),
                                     op == "rms_norm", sqrt_no * 10.0 * self.eta, is_ident))
                    continue

                if op == "softmax":
                    x_v = n.inputs[0]
                    axis = int(n.attrs.get("axis", -1))
                    K = int(vo.shape[axis])
                    n_rows = max(int(n_out // max(K, 1)), 1)
                    sr = math.sqrt(n_rows)
                    rho_s = (self.fmt.gamma(K + 2) + 6.0 * self.u) * sr * self.safety + 4.0 * sqrt_no * self.eta
                    self.ops.append((14, so, slot(x_v), sr, math.sqrt(2.0) * sr, rho_s, is_ident))
                    continue

                if op in ("gelu", "tanh", "sigmoid", "silu"):
                    x_v = n.inputs[0]
                    if op == "gelu":
                        self.ops.append((13, so, slot(x_v), 1.129, 0.171 * sqrt_no, 12.0 * self.u * self.safety, 4.0 * sqrt_no * self.eta, 0.0, is_ident))
                    elif op == "silu":
                        self.ops.append((13, so, slot(x_v), 1.100, 0.279 * sqrt_no, 8.0 * self.u * self.safety, 4.0 * sqrt_no * self.eta, 0.0, is_ident))
                    elif op == "tanh":
                        self.ops.append((13, so, slot(x_v), 1.0, 0.0, 3.0 * self.u * self.safety, 2.0 * sqrt_no * self.eta, sqrt_no, is_ident))
                    else:
                        self.ops.append((13, so, slot(x_v), 0.25, 0.0, 4.0 * self.u * self.safety, 2.0 * sqrt_no * self.eta, sqrt_no, is_ident))
                    continue

                if op in ("max", "min"):
                    if all_in_exact:
                        exact_zero_err.add(o)
                    dyn_ins = [i for i in n.inputs if k.values[i].kind != "const"]
                    const_ins = [i for i in n.inputs if k.values[i].kind == "const"]
                    if len(dyn_ins) == 1:
                        c_cap = self.const_inf.get(const_ins[0], 0.0) * sqrt_no if const_ins else 0.0
                        self.ops.append((18, so, slot(dyn_ins[0]), c_cap, op == "min"))
                        continue
                    self.fail_reason = f"max/min {nid}"
                    return False

                if op == "max_pool":
                    x_v = n.inputs[0]
                    ks = n.attrs.get("kernel", (2, 2))
                    st = n.attrs.get("stride", ks)
                    scale = math.sqrt(math.ceil(int(ks[0]) / int(st[0])) * math.ceil(int(ks[1]) / int(st[1])))
                    self.ops.append((3, so, slot(x_v), scale))
                    continue

                if op in ("reduce_mean", "avg_pool", "reduce_sum"):
                    if all_in_exact:
                        exact_zero_err.add(o)
                    x_v = n.inputs[0]
                    in_n = int(k.values[x_v].numel)
                    K = max(int(in_n // max(n_out, 1)), 1)
                    if op == "avg_pool":
                        ks = n.attrs.get("kernel", (2, 2))
                        st = n.attrs.get("stride", ks)
                        K = int(ks[0]) * int(ks[1])
                        scale = math.sqrt(math.ceil(int(ks[0]) / int(st[0])) * math.ceil(int(ks[1]) / int(st[1]))) / math.sqrt(K)
                        gr = (self.fmt.gamma(K + 2) + 2.0 * self.u) * self.safety
                    elif op == "reduce_mean":
                        scale = 1.0 / math.sqrt(K)
                        gr = (self.fmt.gamma(K + 2) + 2.0 * self.u) * self.safety
                    else:
                        scale = math.sqrt(K)
                        gr = self.fmt.gamma(K + 2) * self.safety
                    self.ops.append((15, so, slot(x_v), scale, gr, 2.0 * sqrt_no * K * self.eta, is_ident))
                    continue

                if op == "where":
                    if all_in_exact:
                        exact_zero_err.add(o)
                    c_v, a_v, b_v = n.inputs[0], n.inputs[1], n.inputs[2]
                    a_dyn = k.values[a_v].kind != "const"
                    b_dyn = k.values[b_v].kind != "const"
                    if a_dyn and not b_dyn:
                        self.ops.append((1, so, slot(a_v)))
                        continue
                    if b_dyn and not a_dyn:
                        self.ops.append((1, so, slot(b_v)))
                        continue
                    if a_dyn and b_dyn:
                        self.ops.append((4, so, (slot(a_v), slot(b_v))))
                        continue
                    exact_zero_err.add(o)
                    self.ops.append((0, so))
                    continue

                self.fail_reason = f"unsupported op {op} ({nid})"
                return False

        self.num_slots = len(vid_to_slot)
        self.out_slots = [slot(b.value_1) for b, _ in self.m.output_pairs]
        self.out_shapes = [tuple(k.values[b.value_1].shape) for b, _ in self.m.output_pairs]
        return True

    def _eval_ops_scalar(self, init_M: Dict[int, float]) -> Tuple[float, Dict[int, Tuple[float, float]]]:
        """Run the exact sound scalar norm pass and return `(max_d, head_coeffs)` where
        `head_coeffs[out_slot] = (scale_per_row_norm, add_bias_err)`."""
        n = self.num_slots
        M = [0.0] * n
        E1 = [0.0] * n
        E2 = [0.0] * n
        D = [0.0] * n
        D_inf: Dict[int, float] = {}
        u_eps = self.u
        _sqrt = math.sqrt

        for sl, mv in init_M.items():
            M[sl] = mv

        for step in self.ops:
            kind = step[0]
            o = step[1]
            if kind == 0:
                pass
            elif kind == 1:
                iv = step[2]
                M[o] = M[iv]; E1[o] = E1[iv]; E2[o] = E2[iv]; D[o] = D[iv]
                if iv in D_inf:
                    D_inf[o] = D_inf[iv]
            elif kind == 2:
                iv = step[2]
                M[o] = M[iv] + step[3]; E1[o] = E1[iv]; E2[o] = E2[iv]; D[o] = D[iv]
            elif kind == 3:
                iv, sc = step[2], step[3]
                M[o] = M[iv] * sc; E1[o] = E1[iv] * sc; E2[o] = E2[iv] * sc; D[o] = D[iv] * sc
            elif kind == 4:
                ivs = step[2]
                M[o] = _sqrt(sum(M[i] * M[i] for i in ivs))
                E1[o] = _sqrt(sum(E1[i] * E1[i] for i in ivs))
                E2[o] = _sqrt(sum(E2[i] * E2[i] for i in ivs))
                D[o] = _sqrt(sum(D[i] * D[i] for i in ivs))
            elif kind == 5:
                # Embedded norm already populated in init_M if input-indexed, else fallback_m
                if o not in init_M:
                    M[o] = step[3]
            elif kind == 6:
                iv, L, b_n, rf1, rf2, rb, is_id = step[2:]
                mx, e1x, e2x, dx = M[iv], E1[iv], E2[iv], D[iv]
                M[o] = L * mx + b_n
                r1 = rf1 * (mx + e1x) + rb
                r2 = rf2 * (mx + e2x) + rb
                e1o = L * e1x + r1; e2o = L * e2x + r2
                E1[o] = e1o; E2[o] = e2o
                D[o] = 0.0 if (is_id and dx == 0.0) else min(L * dx + r1 + r2, e1o + e2o)
            elif kind == 7:
                iv, L, Fw, Rw, g1, g2, eta_m, is_id = step[2:]
                mx, e1x, e2x, dx = M[iv], E1[iv], E2[iv], D[iv]
                M[o] = L * mx
                r1 = g1 * Fw * (mx + e1x) + eta_m
                r2 = g2 * Fw * (mx + e2x) + eta_m
                e1o = L * e1x + r1; e2o = L * e2x + r2
                E1[o] = e1o; E2[o] = e2o
                do = 0.0 if (is_id and dx == 0.0) else min(L * dx + r1 + r2, e1o + e2o)
                D[o] = do
                D_inf[o] = 0.0 if (is_id and dx == 0.0) else min(do, Rw * (dx + g1 * (mx + e1x) + g2 * (mx + e2x)) + eta_m)
            elif kind == 8:
                av, bv, g1, g2, eta_m, is_id = step[2:]
                ma, e1a, e2a, da = M[av], E1[av], E2[av], D[av]
                mb, e1b, e2b, db = M[bv], E1[bv], E2[bv], D[bv]
                M[o] = ma * mb
                r1 = g1 * (ma + e1a) * (mb + e1b) + eta_m
                r2 = g2 * (ma + e2a) * (mb + e2b) + eta_m
                e1o = ma * e1b + mb * e1a + e1a * e1b + r1
                e2o = ma * e2b + mb * e2a + e2a * e2b + r2
                E1[o] = e1o; E2[o] = e2o
                dprop = min((ma + e1a) * db + da * (mb + e2b), (ma + e2a) * db + da * (mb + e1b))
                D[o] = 0.0 if (is_id and da == 0.0 and db == 0.0) else min(dprop + r1 + r2, e1o + e2o)
            elif kind == 9:
                ivs, cn, u_a, eta_a = step[2:]
                sm = cn; se1 = 0.0; se2 = 0.0; sd = 0.0
                for i in ivs:
                    sm += M[i]; se1 += E1[i]; se2 += E2[i]; sd += D[i]
                M[o] = sm
                r1 = u_a * (sm + se1) + eta_a
                r2 = u_a * (sm + se2) + eta_a
                e1o = se1 + r1; e2o = se2 + r2
                E1[o] = e1o; E2[o] = e2o
                do = min(sd + r1 + r2, e1o + e2o)
                D[o] = do
                if len(ivs) == 1 and ivs[0] in D_inf:
                    D_inf[o] = min(do, D_inf[ivs[0]] + 2.0 * u_a * (sm + max(se1, se2)) + 2.0 * eta_a)
            elif kind == 10:
                iv, cs, u_m, eta_m = step[2:]
                mx, e1x, e2x, dx = M[iv], E1[iv], E2[iv], D[iv]
                M[o] = cs * mx
                r1 = u_m * cs * (mx + e1x) + eta_m
                r2 = u_m * cs * (mx + e2x) + eta_m
                e1o = cs * e1x + r1; e2o = cs * e2x + r2
                E1[o] = e1o; E2[o] = e2o
                D[o] = min(cs * dx + r1 + r2, e1o + e2o)
            elif kind == 11:
                av, bv, cs, u_m, eta_m = step[2:]
                ma, e1a, e2a, da = M[av], E1[av], E2[av], D[av]
                mb, e1b, e2b, db = M[bv], E1[bv], E2[bv], D[bv]
                M[o] = cs * ma * mb
                r1 = u_m * cs * (ma + e1a) * (mb + e1b) + eta_m
                r2 = u_m * cs * (ma + e2a) * (mb + e2b) + eta_m
                e1o = cs * (ma * e1b + mb * e1a + e1a * e1b) + r1
                e2o = cs * (ma * e2b + mb * e2a + e2a * e2b) + r2
                E1[o] = e1o; E2[o] = e2o
                dprop = cs * min((ma + e1a) * db + da * (mb + e2b), (ma + e2a) * db + da * (mb + e1b))
                D[o] = min(dprop + r1 + r2, e1o + e2o)
            elif kind == 12:
                iv, cap_y, mb, lip, gn, sD, is_rms, eta_n, is_id = step[2:]
                mx, e1x, e2x, dx = M[iv], E1[iv], E2[iv], D[iv]
                M[o] = cap_y + mb
                if is_rms:
                    r1 = r2 = gn * cap_y + eta_n
                else:
                    lim = 2.01 * cap_y + 4.0 * u_eps * mb
                    r1 = min(gn * (cap_y + lip * (mx + e1x) / sD) + eta_n, lim)
                    r2 = min(gn * (cap_y + lip * (mx + e2x) / sD) + eta_n, lim)
                c2 = 2.0 * cap_y
                e1o = min(lip * e1x, c2) + r1; e2o = min(lip * e2x, c2) + r2
                E1[o] = e1o; E2[o] = e2o
                D[o] = 0.0 if (is_id and dx == 0.0) else min(min(lip * dx, c2) + r1 + r2, e1o + e2o)
            elif kind == 13:
                iv, lip, add_m, u_f, eta_a, cap_y, is_id = step[2:]
                mx, e1x, e2x, dx = M[iv], E1[iv], E2[iv], D[iv]
                my = min(mx + add_m, cap_y) if cap_y > 0.0 else (mx + add_m)
                M[o] = my
                r1 = u_f * (my + lip * e1x) + eta_a
                r2 = u_f * (my + lip * e2x) + eta_a
                if cap_y > 0.0:
                    c2 = 2.0 * cap_y
                    e1o = min(lip * e1x, c2) + r1; e2o = min(lip * e2x, c2) + r2
                    E1[o] = e1o; E2[o] = e2o
                    D[o] = 0.0 if (is_id and dx == 0.0) else min(min(lip * dx, c2) + r1 + r2, e1o + e2o)
                else:
                    e1o = lip * e1x + r1; e2o = lip * e2x + r2
                    E1[o] = e1o; E2[o] = e2o
                    D[o] = 0.0 if (is_id and dx == 0.0) else min(lip * dx + r1 + r2, e1o + e2o)
            elif kind == 14:
                iv, sr, cap_d, rho_s, is_id = step[2:]
                dx, e1x, e2x = D[iv], E1[iv], E2[iv]
                M[o] = sr
                e1o = min(0.5 * e1x, cap_d) + rho_s; e2o = min(0.5 * e2x, cap_d) + rho_s
                E1[o] = e1o; E2[o] = e2o
                D[o] = 0.0 if (is_id and dx == 0.0) else min(min(0.5 * dx, cap_d) + 2.0 * rho_s, e1o + e2o)
            elif kind == 15:
                iv, sc, gr, eta_r, is_id = step[2:]
                mx, e1x, e2x, dx = M[iv], E1[iv], E2[iv], D[iv]
                M[o] = sc * mx
                r1 = gr * sc * (mx + e1x) + eta_r
                r2 = gr * sc * (mx + e2x) + eta_r
                e1o = sc * e1x + r1; e2o = sc * e2x + r2
                E1[o] = e1o; E2[o] = e2o
                D[o] = 0.0 if (is_id and dx == 0.0) else min(sc * dx + r1 + r2, e1o + e2o)
            elif kind == 16:
                iv, sr, rho_l = step[2:]
                M[o] = sr; E1[o] = 2.0 * sr + rho_l; E2[o] = 2.0 * sr + rho_l; D[o] = 2.0 * sr + 2.0 * rho_l
            elif kind == 17:
                M[o] = step[2]
            elif kind == 18:
                iv, c_cap, is_min = step[2:]
                M[o] = min(M[iv], c_cap) if (is_min and c_cap > 0.0) else (M[iv] + c_cap)
                E1[o] = E1[iv]; E2[o] = E2[iv]; D[o] = D[iv]

        head_coeffs: Dict[int, Tuple[float, float]] = {}
        for s_out in self.out_slots:
            if s_out in self.final_head_meta:
                sa, g1, g2, eta_el, bias_u, is_id = self.final_head_meta[s_out]
                if is_id and D[sa] == 0.0:
                    head_coeffs[s_out] = (0.0, 0.0)
                else:
                    scale_c = D[sa] + g1 * (M[sa] + E1[sa]) + g2 * (M[sa] + E2[sa])
                    bias_e = eta_el + 2.0 * bias_u * (M[s_out] + max(E1[s_out], E2[s_out]))
                    head_coeffs[s_out] = (scale_c, bias_e)
        max_d = max(D_inf.get(s, D[s]) for s in self.out_slots)
        return max_d, head_coeffs

    def _build_monotone_lut(self) -> None:
        """Every op in `_eval_ops_scalar` is provably monotonically non-decreasing in the input
        L2 norm `mu >= 0`. Precompute a 64-point monotone upper-envelope LUT for O(1) lookup."""
        float_ins = [(sl, idx) for sl, idx, is_f in self.in_specs if is_f]
        embed_ins = [(step[1], step[2]) for step in self.ops if step[0] == 5 and step[2] is not None]
        if len(float_ins) == 1 and len(embed_ins) == 0:
            sl, idx = float_ins[0]
            self._single_mode = ("float", (sl, idx))
            # Estimate characteristic norm from example input
            ex = self.rt.example_inputs[idx]
            mu_ex = max(float(ex.float().norm().item()), 1.0)
            mu_max = max(mu_ex * 4.0, math.sqrt(float(ex.numel())) * 2.0, 64.0)
            target_slot = sl
        elif len(float_ins) == 0 and len(embed_ins) == 1:
            so, idx = embed_ins[0]
            self._single_mode = ("embed", (so, idx))
            ex = self.rt.example_inputs[idx]
            rn = self.embed_row_norms[so]
            mu_max = max(float(rn.max().item()) * math.sqrt(max(int(ex.numel()), 1)) * 1.1, 16.0)
            target_slot = so
        else:
            return

        # Dense 64-point grid spanning [0, mu_max] (finer near typical norms)
        grid = [0.0]
        for i in range(1, 65):
            grid.append(mu_max * ((i / 64.0) ** 1.5))
        vals = []
        for mu in grid:
            md, hc = self._eval_ops_scalar({target_slot: mu})
            hc0 = hc.get(self.out_slots[0]) if len(self.out_slots) == 1 else None
            vals.append((md, hc0))
        self._lut_mu = grid
        self._lut_vals = vals

    def certify_fast(self, inputs: Sequence[Any], y_out: Any, *, return_per_logit: bool = False):
        """Ultra-fast O(1) sound online certification.
        Returns `(max_d, per_out_bounds, cert_ms)` or `None` if non-finite."""
        torch = _torch()
        t0 = time.perf_counter()

        hc0 = None
        if self._single_mode is not None and self._lut_mu is not None:
            mode_kind, (sl, idx) = self._single_mode
            if mode_kind == "float":
                mu = _fast_vec_l2_norm(inputs[idx], self.mapped, self._cuda_lib)
            else:
                mu = _fast_embed_l2_norm(inputs[idx], self.embed_row_norms[sl], self.mapped, self._cuda_lib)
            if not math.isfinite(mu):
                return None
            pos = bisect.bisect_left(self._lut_mu, mu)
            if pos < len(self._lut_vals):
                max_d, hc0 = self._lut_vals[pos]
            else:
                # Out-of-grid fallback: exact scalar evaluation (still < 1ms and 100% sound)
                max_d, hc_map = self._eval_ops_scalar({sl: mu})
                hc0 = hc_map.get(self.out_slots[0]) if len(self.out_slots) == 1 else None
        else:
            init_M: Dict[int, float] = {}
            for sl, idx, is_f in self.in_specs:
                if is_f:
                    init_M[sl] = _fast_vec_l2_norm(inputs[idx], self.mapped, self._cuda_lib)
            for step in self.ops:
                if step[0] == 5 and step[2] is not None:
                    so, idx = step[1], step[2]
                    init_M[so] = _fast_embed_l2_norm(inputs[idx], self.embed_row_norms[so], self.mapped, self._cuda_lib)
            max_d, hc_map = self._eval_ops_scalar(init_M)
            hc0 = hc_map.get(self.out_slots[0]) if len(self.out_slots) == 1 else None

        if not math.isfinite(max_d):
            return None

        per_out = []
        if return_per_logit and len(self.out_slots) == 1 and self.out_slots[0] in self.final_row_norms and hc0 is not None:
            rn = self.final_row_norms[self.out_slots[0]]
            sc, be = hc0
            # Per-output-logit sound bound vector: b[c] = min(max_d, rn[c] * sc + be)
            b_vec = (rn.double() * sc + be).clamp(max=max_d)
            shp = self.out_shapes[0]
            if len(shp) > 1:
                b_vec = b_vec.reshape((1,) * (len(shp) - 1) + (shp[-1],)).expand(shp)
            per_out.append(b_vec)
        else:
            for arr, buf in zip(self._out_scalar_nps, self._out_scalar_bufs):
                arr[()] = max_d
                per_out.append(buf)

        cert_ms = (time.perf_counter() - t0) * 1000.0
        return max_d, per_out, cert_ms

    def can_async(self, inputs: Sequence[Any]) -> bool:
        if (self._single_mode is None or self._lut_mu is None
                or self._cuda_lib is None or self._cert_stream is None
                or self.mapped is None or not self.mapped.ok):
            return False
        mode_kind, (_, idx) = self._single_mode
        x = inputs[idx]
        if not getattr(x, "is_cuda", False):
            return False
        if mode_kind == "float":
            return x.dtype == _torch().float32 and int(x.numel()) > 0
        return int(x.numel()) > 0

    def launch_async(self, inputs: Sequence[Any], *, wait_default_stream: bool = False):
        """Enqueue the 1-block input-norm micro-kernel on a dedicated non-blocking CUDA
        stream so it overlaps with primary model execution (~3-4 us host enqueue)."""
        mode_kind, (sl, idx) = self._single_mode
        x = inputs[idx]
        sp = self._cert_stream_ptr
        if wait_default_stream:
            self._cert_stream.wait_stream(_torch().cuda.current_stream(x.device))
        seq = self.mapped.next_seq()
        if mode_kind == "float":
            xc = x if x.is_contiguous() else x.contiguous()
            N = int(xc.numel())
            self._cuda_lib.launch_vec_norm_sq(
                xc.data_ptr(), self.mapped.scratch_ptr_val, self.mapped.dev_ptr_val, 0,
                N, seq, sp,
            )
            return ("float", sl, N, seq, sp, xc)
        torch = _torch()
        ic = x if (x.is_contiguous() and x.dtype == torch.int64) else x.to(torch.int64).contiguous()
        N = int(ic.numel())
        rn = self.embed_row_norms[sl]
        self._cuda_lib.launch_embed_norm_sq(
            ic.data_ptr(), rn.data_ptr(), self.mapped.dev_ptr_val, 0,
            N, seq, sp,
        )
        return ("embed", sl, N, seq, sp, ic)

    def finish_async(self, state, y_out: Any, *, return_per_logit: bool = False):
        """Read the completed mapped-pinned norm and perform O(1) monotone LUT lookup (~1 us)."""
        mode_kind, sl, N, seq, sp, _keep_alive = state
        sq = float(self._cuda_lib.wait_mapped_flag(self.mapped.host_ptr_val, seq, sp))
        if not (math.isfinite(sq) and sq >= 0.0):
            return None
        if mode_kind == "float":
            fac = self._g_sq_cache.get(N)
            if fac is None:
                g_sq = self.fmt.gamma(min(N + 2, 1000000))
                if g_sq >= 0.25:
                    return None
                fac = (1.0 / math.sqrt(1.0 - g_sq)) * 1.00001
                self._g_sq_cache[N] = fac
            mu = math.sqrt(sq) * fac
        else:
            mu = math.sqrt(sq) * 1.0001
        if not math.isfinite(mu):
            return None

        pos = bisect.bisect_left(self._lut_mu, mu)
        if pos < len(self._lut_vals):
            max_d, hc0 = self._lut_vals[pos]
        else:
            max_d, hc_map = self._eval_ops_scalar({sl: mu})
            hc0 = hc_map.get(self.out_slots[0]) if len(self.out_slots) == 1 else None
        if not math.isfinite(max_d):
            return None

        if not return_per_logit and len(self._out_scalar_nps) == 1:
            self._out_scalar_nps[0][()] = max_d
            return max_d, self._out_scalar_bufs

        per_out = []
        if return_per_logit and len(self.out_slots) == 1 and self.out_slots[0] in self.final_row_norms_np and hc0 is not None:
            rn_np = self.final_row_norms_np[self.out_slots[0]]
            sc, be = hc0
            b_np = np.minimum(rn_np * sc + be, max_d)
            b_vec = _torch().from_numpy(b_np)
            shp = self.out_shapes[0]
            if len(shp) > 1:
                b_vec = b_vec.reshape((1,) * (len(shp) - 1) + (shp[-1],)).expand(shp)
            per_out.append(b_vec)
        else:
            for arr, buf in zip(self._out_scalar_nps, self._out_scalar_bufs):
                arr[()] = max_d
                per_out.append(buf)
        return max_d, per_out


# --------------------------------------------------------------------------------------------
# 4. Sound Per-Logit Top-1 Prediction-Flip Invariance Certification
# --------------------------------------------------------------------------------------------

def certify_prediction_invariance(y_out, per_output_bounds) -> Dict[str, Any]:
    """Certify whether the top-1 argmax prediction of `y_out` is provably invariant
    (zero flip possible) given sound per-logit error bounds `b_c >= |P1(x)_c - P2(x)_c|`.

    For predicted class `c* = argmax_c y_c`:
      - **Exact sound per-logit condition:**
            `forall c != c*:  (y[c*] - y[c]) > (b[c*] + b[c])`
        Equivalently `min_{c != c*} ((y[c*] - y[c]) - (b[c*] + b[c])) > 0`.
      - **Sound L_inf condition:** `y_(1) - y_(2) > 2 * max_c b_c`.
      - **Single-bound margin check:** `y_(1) - y_(2) > max_c b_c`.

    For sequence outputs `(B, S, V)` (e.g. GPT-2 / SmolLM2), evaluates at the final next-token
    position `y_out[0, -1, :]`.
    """
    torch = _torch()
    y = y_out[0] if isinstance(y_out, (tuple, list)) else y_out
    b = per_output_bounds[0] if isinstance(per_output_bounds, (tuple, list)) else per_output_bounds
    y = y.detach().double()
    if y.ndim == 3:
        # Next-token logits at final position
        y_1d = y[0, -1, :]
        if b.ndim == 3:
            b_1d = b.detach().double()[0, -1, :]
        elif b.ndim == 1 and b.numel() == y_1d.numel():
            b_1d = b.detach().double()
        else:
            b_1d = torch.full_like(y_1d, float(b.detach().double().max().item()))
    else:
        y_1d = y.reshape(-1)
        if b.numel() == y_1d.numel():
            b_1d = b.detach().double().reshape(-1)
        else:
            b_1d = torch.full_like(y_1d, float(b.detach().double().max().item()))

    if b_1d.device != y_1d.device:
        b_1d = b_1d.to(y_1d.device)

    C = int(y_1d.numel())
    if C < 2:
        return {
            "num_classes": C, "pred_class": 0, "top1_margin": 0.0,
            "b_top1": float(b_1d.max().item()) if C else 0.0,
            "b_top2": 0.0, "b_max": float(b_1d.max().item()) if C else 0.0,
            "per_logit_worst_gap": -1.0,
            "certified_no_flip_per_logit": False,
            "certified_no_flip_linf_2b": False,
            "margin_gt_b": False,
        }

    top2_vals, top2_idx = torch.topk(y_1d, 2)
    c_star = int(top2_idx[0].item())
    c_second = int(top2_idx[1].item())
    y_star = float(top2_vals[0].item())
    y_second = float(top2_vals[1].item())
    margin = y_star - y_second

    b_star = float(b_1d[c_star].item())
    b_second = float(b_1d[c_second].item())
    b_max = float(b_1d.max().item())

    # Exact per-logit worst gap over ALL competing classes c != c_star
    gaps = (y_star - y_1d) - (b_star + b_1d)
    gaps[c_star] = float("inf")
    worst_gap = float(gaps.min().item())

    return {
        "num_classes": C,
        "pred_class": c_star,
        "top1_margin": margin,
        "b_top1": b_star,
        "b_top2": b_second,
        "b_max": b_max,
        "per_logit_worst_gap": worst_gap,
        "certified_no_flip_per_logit": bool(math.isfinite(worst_gap) and worst_gap > 0.0),
        "certified_no_flip_linf_2b": bool(math.isfinite(b_max) and margin > 2.0 * b_max),
        "margin_gt_b": bool(math.isfinite(b_max) and margin > b_max),
    }
