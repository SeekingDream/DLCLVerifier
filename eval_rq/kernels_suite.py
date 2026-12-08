"""Language-based GPU kernel evaluation suite (Triton & TileLang, strict FP32, white-box only).

NOTE: Deliberately omits `from __future__ import annotations` because Triton and TileLang
resolve type annotations from module globals at JIT compile time.

Covers all required GPU kernel families:
  1. Matrix Multiplication (GEMM): Triton vs Triton, TileLang vs TileLang, Triton vs TileLang
     (tiling + Split-K reduction reordering)
  2. LayerNorm: Triton (2-pass serial vs Welford/tree parallel), TileLang (serial vs tiled)
  3. RMSNorm: Triton (serial vs parallel tree), TileLang (serial vs tiled)
  4. Attention & FlashAttention (strict FP32):
     - Triton Attention (SPLIT_K=1 vs SPLIT_K=4)
     - Triton FlashAttention (materialized vs tiled online-softmax fusion)
     - TileLang FlashAttention (materialized vs SRAM-tiled online-softmax fusion)
  5. Reduction operations (sum): Triton (serial vs vectorized tree), TileLang (serial vs tiled)
  6. Fused operators:
     - Triton Fused Linear+Bias+ReLU (unfused vs fused epilogue)
     - Triton Fused Linear+Bias+GELU (unfused vs fused epilogue)
     - TileLang Fused Linear+Bias+ReLU (unfused vs fused epilogue)
"""
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import compilers  # noqa: E402
import utils  # noqa: E402
from eval_rq.cache import DEFAULT_CACHE_DIR, get_cached_kernel  # noqa: E402


# ----------------------------------------------------------------------------
# Reference nn.Module definitions (strict FP32, clean torch.export graphs)
# ----------------------------------------------------------------------------

class GemmModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("_dev_anchor", torch.zeros(1))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.matmul(a, b)


class LayerNormModule(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5, seed: int = 20261031):
        super().__init__()
        self.d = d
        self.eps = eps
        gen = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(0.5 + torch.rand((d,), generator=gen))
        self.bias = nn.Parameter(0.2 * torch.randn((d,), generator=gen))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.d,), self.weight, self.bias, self.eps)


class RMSNormModule(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5, seed: int = 20261031):
        super().__init__()
        self.d = d
        self.eps = eps
        gen = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(0.5 + torch.rand((d,), generator=gen))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ms = (x * x).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(ms + self.eps) * self.weight


class AttentionModule(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(d)
        self.register_buffer("_dev_anchor", torch.zeros(1))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, v)


class ReductionSumModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("_dev_anchor", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.sum(dim=-1)


class FusedLinearActModule(nn.Module):
    def __init__(self, k_in: int, n_out: int, act: str = "relu", seed: int = 20261031):
        super().__init__()
        self.act = act
        gen = torch.Generator().manual_seed(seed)
        std = (2.0 / max(k_in, 1)) ** 0.5
        self.weight = nn.Parameter(torch.randn((n_out, k_in), generator=gen) * std)
        self.bias = nn.Parameter(0.1 * torch.randn((n_out,), generator=gen))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self.act == "relu":
            return F.relu(y)
        if self.act == "gelu":
            return F.gelu(y, approximate="tanh")
        raise ValueError(self.act)


# ----------------------------------------------------------------------------
# Custom Triton kernels (module-level @triton.jit, strict FP32, batchable)
# ----------------------------------------------------------------------------

if triton is not None:
    @triton.jit
    def _ln_serial_kern(X, W, B, Y, N_COLS, eps_val, BLOCK_STEP: tl.constexpr):
        row = tl.program_id(0)
        base = row * N_COLS
        s = 0.0
        for c in range(0, N_COLS):
            v = tl.load(X + base + c)
            s = s + v
        mean = s / N_COLS
        vsum = 0.0
        for c in range(0, N_COLS):
            d = tl.load(X + base + c) - mean
            vsum = vsum + d * d
        rstd = tl.rsqrt(vsum / N_COLS + eps_val)
        for c in range(0, N_COLS, BLOCK_STEP):
            offs = c + tl.arange(0, BLOCK_STEP)
            m = offs < N_COLS
            xv = tl.load(X + base + offs, mask=m, other=0.0)
            wv = tl.load(W + offs, mask=m, other=0.0)
            bv = tl.load(B + offs, mask=m, other=0.0)
            tl.store(Y + base + offs, (xv - mean) * rstd * wv + bv, mask=m)

    @triton.jit
    def _ln_parallel_kern(X, W, B, Y, N_COLS, eps_val, BLOCK_SIZE: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N_COLS
        base = row * N_COLS
        xv = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(xv, axis=0) / N_COLS
        diff = tl.where(mask, xv - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / N_COLS
        rstd = tl.rsqrt(var + eps_val)
        wv = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        bv = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + base + offs, diff * rstd * wv + bv, mask=mask)

    @triton.jit
    def _rms_serial_kern(X, W, Y, N_COLS, eps_val, BLOCK_STEP: tl.constexpr):
        row = tl.program_id(0)
        base = row * N_COLS
        s = 0.0
        for c in range(0, N_COLS):
            v = tl.load(X + base + c)
            s = s + v * v
        rstd = tl.rsqrt(s / N_COLS + eps_val)
        for c in range(0, N_COLS, BLOCK_STEP):
            offs = c + tl.arange(0, BLOCK_STEP)
            m = offs < N_COLS
            xv = tl.load(X + base + offs, mask=m, other=0.0)
            wv = tl.load(W + offs, mask=m, other=0.0)
            tl.store(Y + base + offs, xv * rstd * wv, mask=m)

    @triton.jit
    def _rms_parallel_kern(X, W, Y, N_COLS, eps_val, BLOCK_SIZE: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N_COLS
        base = row * N_COLS
        xv = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(xv * xv, axis=0) / N_COLS
        rstd = tl.rsqrt(ms + eps_val)
        wv = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + base + offs, xv * rstd * wv, mask=mask)

    @triton.jit
    def _red_serial_kern(X, Y, K):
        row = tl.program_id(0)
        base = row * K
        acc = 0.0
        for c in range(0, K):
            acc = acc + tl.load(X + base + c)
        tl.store(Y + row, acc)

    @triton.jit
    def _red_tree_kern(X, Y, K, BLOCK_K: tl.constexpr):
        row = tl.program_id(0)
        base = row * K
        offs = tl.arange(0, BLOCK_K)
        vec_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for start in range(0, K, BLOCK_K):
            idx = start + offs
            m = idx < K
            vec_acc = vec_acc + tl.load(X + base + idx, mask=m, other=0.0)
        tl.store(Y + row, tl.sum(vec_acc, axis=0))

    @triton.jit
    def _fa_fp32_kern(
        Q, K, V, Out,
        sq_bh, sq_m, sq_d,
        sk_bh, sk_n, sk_d,
        sv_bh, sv_n, sv_d,
        so_bh, so_m, so_d,
        L, sm_scale,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = Q + pid_bh * sq_bh + offs_m[:, None] * sq_m + offs_d[None, :] * sq_d
        qv = tl.load(q_ptrs, mask=offs_m[:, None] < L, other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, L, BLOCK_N):
            cur_n = start_n + offs_n
            k_ptrs = K + pid_bh * sk_bh + cur_n[:, None] * sk_n + offs_d[None, :] * sk_d
            v_ptrs = V + pid_bh * sv_bh + cur_n[:, None] * sv_n + offs_d[None, :] * sv_d
            kv = tl.load(k_ptrs, mask=cur_n[:, None] < L, other=0.0)
            vv = tl.load(v_ptrs, mask=cur_n[:, None] < L, other=0.0)

            qk = tl.dot(qv, tl.trans(kv), input_precision="ieee") * sm_scale
            qk = tl.where(cur_n[None, :] < L, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, vv, input_precision="ieee")
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = Out + pid_bh * so_bh + offs_m[:, None] * so_m + offs_d[None, :] * so_d
        tl.store(o_ptrs, acc, mask=offs_m[:, None] < L)

    @triton.jit
    def _fused_lin_kern(
        X, Wt, Bias, Y, M, N, K,
        sxm, sxk, swk, swn, sym, syn,
        ACT_KIND: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            kk = k + rk
            a = tl.load(X + rm[:, None] * sxm + kk[None, :] * sxk,
                        mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
            b = tl.load(Wt + kk[:, None] * swk + rn[None, :] * swn,
                        mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc, input_precision="ieee")
        bv = tl.load(Bias + rn, mask=rn < N, other=0.0)
        acc = acc + bv[None, :]
        if ACT_KIND == 1:
            acc = tl.maximum(acc, 0.0)
        elif ACT_KIND == 2:
            c = 0.7978845608028654
            u = c * (acc + 0.044715 * acc * acc * acc)
            th = tl.extra.cuda.libdevice.tanh(u)
            acc = 0.5 * acc * (1.0 + th)
        tl.store(Y + rm[:, None] * sym + rn[None, :] * syn, acc,
                 mask=(rm[:, None] < M) & (rn[None, :] < N))


def _triton_layernorm_serial(x, weight, bias, eps):
    orig = x.shape
    D = orig[-1]
    x2 = x.contiguous().reshape(-1, D)
    y2 = torch.empty_like(x2)
    _ln_serial_kern[(x2.shape[0],)](x2, weight.contiguous(), bias.contiguous(), y2, D, float(eps), BLOCK_STEP=64, num_warps=2)
    return y2.reshape(orig)


def _triton_layernorm_parallel(x, weight, bias, eps):
    orig = x.shape
    D = orig[-1]
    x2 = x.contiguous().reshape(-1, D)
    y2 = torch.empty_like(x2)
    BLOCK_SIZE = triton.next_power_of_2(D)
    _ln_parallel_kern[(x2.shape[0],)](x2, weight.contiguous(), bias.contiguous(), y2, D, float(eps), BLOCK_SIZE=BLOCK_SIZE, num_warps=8)
    return y2.reshape(orig)


def _triton_rmsnorm_serial(x, weight, eps):
    orig = x.shape
    D = orig[-1]
    x2 = x.contiguous().reshape(-1, D)
    y2 = torch.empty_like(x2)
    _rms_serial_kern[(x2.shape[0],)](x2, weight.contiguous(), y2, D, float(eps), BLOCK_STEP=64, num_warps=2)
    return y2.reshape(orig)


def _triton_rmsnorm_parallel(x, weight, eps):
    orig = x.shape
    D = orig[-1]
    x2 = x.contiguous().reshape(-1, D)
    y2 = torch.empty_like(x2)
    BLOCK_SIZE = triton.next_power_of_2(D)
    _rms_parallel_kern[(x2.shape[0],)](x2, weight.contiguous(), y2, D, float(eps), BLOCK_SIZE=BLOCK_SIZE, num_warps=8)
    return y2.reshape(orig)


def _triton_reduction_serial(x):
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().reshape(-1, K)
    y = torch.empty((x2.shape[0],), device=x.device, dtype=torch.float32)
    _red_serial_kern[(x2.shape[0],)](x2, y, K, num_warps=1)
    return y.reshape(orig[:-1])


def _triton_reduction_tree(x, block_k=256):
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().reshape(-1, K)
    y = torch.empty((x2.shape[0],), device=x.device, dtype=torch.float32)
    _red_tree_kern[(x2.shape[0],)](x2, y, K, BLOCK_K=block_k, num_warps=4)
    return y.reshape(orig[:-1])


def _triton_flash_attn_fp32(q, k, v, block_m=32, block_n=32):
    """Strict FP32 Triton FlashAttention (`input_precision='ieee'`, online softmax)."""
    B, H, L, D = q.shape
    BH = B * H
    q3 = q.contiguous().reshape(BH, L, D)
    k3 = k.contiguous().reshape(BH, L, D)
    v3 = v.contiguous().reshape(BH, L, D)
    o3 = torch.empty_like(q3)
    sm_scale = 1.0 / math.sqrt(D)
    grid = (triton.cdiv(L, block_m), BH)
    _fa_fp32_kern[grid](
        q3, k3, v3, o3,
        *q3.stride(), *k3.stride(), *v3.stride(), *o3.stride(),
        L, sm_scale,
        BLOCK_M=block_m, BLOCK_N=block_n, HEAD_DIM=D,
        num_warps=4,
    )
    return o3.reshape(B, H, L, D)


def _triton_fused_linear_act(x, weight, bias, act="relu", block_m=32, block_n=64, block_k=16):
    """Fused Triton Linear + Bias + ReLU/GELU(tanh) in strict FP32 (`input_precision='ieee'`)."""
    orig = x.shape
    K = orig[-1]
    N = weight.shape[0]
    x2 = x.contiguous().reshape(-1, K)
    M = x2.shape[0]
    wt = weight.t().contiguous()
    y2 = torch.empty((M, N), device=x.device, dtype=torch.float32)
    act_kind = 1 if act == "relu" else 2
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _fused_lin_kern[grid](
        x2, wt, bias.contiguous(), y2, M, N, K,
        *x2.stride(), *wt.stride(), *y2.stride(),
        ACT_KIND=act_kind, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=4,
    )
    return y2.reshape(*orig[:-1], N)


# ----------------------------------------------------------------------------
# Custom TileLang kernels (strict FP32, batchable via T.dynamic)
# ----------------------------------------------------------------------------

_TL_CACHE = {}


def _get_tl_layernorm_kernels(D: int):
    key = ("ln", D)
    if key in _TL_CACHE:
        return _TL_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    R = T.dynamic("rows")
    f32 = "float32"

    @T.prim_func
    def ln_serial(
        X: T.Tensor((R, D), f32),
        W: T.Tensor((D,), f32),
        B: T.Tensor((D,), f32),
        Y: T.Tensor((R, D), f32),
    ):
        with T.Kernel(R, threads=64) as (bx,):
            xs = T.alloc_shared((D,), f32)
            T.copy(X[bx, 0:D], xs)
            mu = T.alloc_fragment((1,), f32)
            vr = T.alloc_fragment((1,), f32)
            T.fill(mu, 0.0)
            T.fill(vr, 0.0)
            for j in T.serial(D):
                mu[0] += xs[j]
            mu[0] /= float(D)
            for j in T.serial(D):
                d = xs[j] - mu[0]
                vr[0] += d * d
            rstd = T.rsqrt(vr[0] / float(D) + 1e-5)
            for j in T.Parallel(D):
                Y[bx, j] = (xs[j] - mu[0]) * rstd * W[j] + B[j]

    block_r = 4

    @T.prim_func
    def ln_tiled(
        X: T.Tensor((R, D), f32),
        W: T.Tensor((D,), f32),
        B: T.Tensor((D,), f32),
        Y: T.Tensor((R, D), f32),
    ):
        with T.Kernel(T.ceildiv(R, block_r), threads=128) as (bx,):
            xs = T.alloc_shared((block_r, D), f32)
            diff = T.alloc_fragment((block_r, D), f32)
            sq = T.alloc_fragment((block_r, D), f32)
            s = T.alloc_fragment((block_r,), f32)
            v = T.alloc_fragment((block_r,), f32)
            T.copy(X[bx * block_r, 0], xs)
            T.reduce_sum(xs, s, dim=1)
            for i, j in T.Parallel(block_r, D):
                d = xs[i, j] - s[i] / float(D)
                diff[i, j] = d
                sq[i, j] = d * d
            T.reduce_sum(sq, v, dim=1)
            for i, j in T.Parallel(block_r, D):
                rstd = T.rsqrt(v[i] / float(D) + 1e-5)
                diff[i, j] = diff[i, j] * rstd * W[j] + B[j]
            T.copy(diff, Y[bx * block_r, 0])

    k_ser = tilelang.compile(ln_serial, out_idx=[3], target="cuda")
    k_par = tilelang.compile(ln_tiled, out_idx=[3], target="cuda")
    _TL_CACHE[key] = (k_ser, k_par)
    return k_ser, k_par


def _get_tl_rmsnorm_kernels(D: int):
    key = ("rms", D)
    if key in _TL_CACHE:
        return _TL_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    R = T.dynamic("rows")
    f32 = "float32"

    @T.prim_func
    def rms_serial(X: T.Tensor((R, D), f32), W: T.Tensor((D,), f32), Y: T.Tensor((R, D), f32)):
        with T.Kernel(R, threads=64) as (bx,):
            xs = T.alloc_shared((D,), f32)
            T.copy(X[bx, 0:D], xs)
            s = T.alloc_fragment((1,), f32)
            T.fill(s, 0.0)
            for j in T.serial(D):
                s[0] += xs[j] * xs[j]
            rstd = T.rsqrt(s[0] / float(D) + 1e-5)
            for j in T.Parallel(D):
                Y[bx, j] = xs[j] * rstd * W[j]

    block_r = 4

    @T.prim_func
    def rms_tiled(X: T.Tensor((R, D), f32), W: T.Tensor((D,), f32), Y: T.Tensor((R, D), f32)):
        with T.Kernel(T.ceildiv(R, block_r), threads=128) as (bx,):
            xs = T.alloc_shared((block_r, D), f32)
            sq = T.alloc_fragment((block_r, D), f32)
            out = T.alloc_fragment((block_r, D), f32)
            s = T.alloc_fragment((block_r,), f32)
            T.copy(X[bx * block_r, 0], xs)
            for i, j in T.Parallel(block_r, D):
                sq[i, j] = xs[i, j] * xs[i, j]
            T.reduce_sum(sq, s, dim=1)
            for i, j in T.Parallel(block_r, D):
                rstd = T.rsqrt(s[i] / float(D) + 1e-5)
                out[i, j] = xs[i, j] * rstd * W[j]
            T.copy(out, Y[bx * block_r, 0])

    k_ser = tilelang.compile(rms_serial, out_idx=[2], target="cuda")
    k_par = tilelang.compile(rms_tiled, out_idx=[2], target="cuda")
    _TL_CACHE[key] = (k_ser, k_par)
    return k_ser, k_par


def _get_tl_reduction_kernels(K: int):
    key = ("red", K)
    if key in _TL_CACHE:
        return _TL_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    R = T.dynamic("rows")
    f32 = "float32"

    @T.prim_func
    def red_serial(X: T.Tensor((R, K), f32), Y: T.Tensor((R,), f32)):
        with T.Kernel(R, threads=32) as (bx,):
            acc = T.alloc_fragment((1,), f32)
            T.fill(acc, 0.0)
            for j in T.serial(K):
                acc[0] += X[bx, j]
            Y[bx] = acc[0]

    block_r = 4
    block_k = 256 if K >= 256 else K

    @T.prim_func
    def red_tiled(X: T.Tensor((R, K), f32), Y: T.Tensor((R,), f32)):
        with T.Kernel(T.ceildiv(R, block_r), threads=128) as (bx,):
            xs = T.alloc_shared((block_r, block_k), f32)
            acc = T.alloc_fragment((block_r, block_k), f32)
            out = T.alloc_fragment((block_r,), f32)
            T.clear(acc)
            for ko in T.serial(T.ceildiv(K, block_k)):
                T.copy(X[bx * block_r, ko * block_k], xs)
                for i, j in T.Parallel(block_r, block_k):
                    acc[i, j] += xs[i, j]
            T.reduce_sum(acc, out, dim=1)
            T.copy(out, Y[bx * block_r])

    k_ser = tilelang.compile(red_serial, out_idx=[1], target="cuda")
    k_par = tilelang.compile(red_tiled, out_idx=[1], target="cuda")
    _TL_CACHE[key] = (k_ser, k_par)
    return k_ser, k_par


def _get_tl_fused_linear_relu(K: int, N: int, block_m=32, block_n=64, block_k=16):
    key = ("flr", K, N, block_m, block_n, block_k)
    if key in _TL_CACHE:
        return _TL_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    M = T.dynamic("m")
    f32 = "float32"

    @T.prim_func
    def fused_lin_relu(
        X: T.Tensor((M, K), f32),
        Wt: T.Tensor((K, N), f32),
        Bias: T.Tensor((N,), f32),
        Y: T.Tensor((M, N), f32),
    ):
        with T.Kernel(T.ceildiv(N, block_n), T.ceildiv(M, block_m), threads=128) as (bx, by):
            As = T.alloc_shared((block_m, block_k), f32)
            Bs = T.alloc_shared((block_k, block_n), f32)
            Cl = T.alloc_fragment((block_m, block_n), f32)
            T.clear(Cl)
            for ko in T.Pipelined(T.ceildiv(K, block_k), num_stages=2):
                T.copy(X[by * block_m, ko * block_k], As)
                T.copy(Wt[ko * block_k, bx * block_n], Bs)
                for k in T.serial(block_k):
                    for i, j in T.Parallel(block_m, block_n):
                        Cl[i, j] += As[i, k] * Bs[k, j]
            for i, j in T.Parallel(block_m, block_n):
                v = Cl[i, j] + Bias[bx * block_n + j]
                Cl[i, j] = T.max(v, 0.0)
            T.copy(Cl, Y[by * block_m, bx * block_n])

    kern = tilelang.compile(fused_lin_relu, out_idx=[3], target="cuda")
    _TL_CACHE[key] = kern
    return kern


def _get_tl_flash_attn_fp32(L: int, D: int, block_m=32, block_n=32):
    """Strict FP32 TileLang FlashAttention (explicit FP32 loops, no TF32 T.gemm)."""
    key = ("tl_fa", L, D, block_m, block_n)
    if key in _TL_CACHE:
        return _TL_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    BH = T.dynamic("bh")
    f32 = "float32"
    scale = 1.0 / math.sqrt(D)
    n_tiles = L // block_n

    @T.prim_func
    def flash_attn_fp32(
        Q: T.Tensor((BH, L, D), f32),
        K: T.Tensor((BH, L, D), f32),
        V: T.Tensor((BH, L, D), f32),
        Out: T.Tensor((BH, L, D), f32),
    ):
        with T.Kernel(T.ceildiv(L, block_m), BH, threads=128) as (bx, by):
            Qs = T.alloc_shared((block_m, D), f32)
            Ks = T.alloc_shared((block_n, D), f32)
            Vs = T.alloc_shared((block_n, D), f32)
            Ps = T.alloc_shared((block_m, block_n), f32)
            acc_s = T.alloc_fragment((block_m, block_n), f32)
            acc_o = T.alloc_fragment((block_m, D), f32)
            m_i = T.alloc_fragment((block_m,), f32)
            m_prev = T.alloc_fragment((block_m,), f32)
            m_tile = T.alloc_fragment((block_m,), f32)
            alpha = T.alloc_fragment((block_m,), f32)
            l_tile = T.alloc_fragment((block_m,), f32)
            l_i = T.alloc_fragment((block_m,), f32)

            T.copy(Q[by, bx * block_m : (bx + 1) * block_m, 0:D], Qs)
            T.clear(acc_o)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1e30)

            for tk in T.serial(n_tiles):
                T.copy(K[by, tk * block_n : (tk + 1) * block_n, 0:D], Ks)
                T.copy(V[by, tk * block_n : (tk + 1) * block_n, 0:D], Vs)
                T.clear(acc_s)
                for d in T.serial(D):
                    for i, j in T.Parallel(block_m, block_n):
                        acc_s[i, j] += Qs[i, d] * Ks[j, d]
                for i, j in T.Parallel(block_m, block_n):
                    acc_s[i, j] = acc_s[i, j] * scale

                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_tile, dim=1)
                for i in T.Parallel(block_m):
                    m_i[i] = T.max(m_prev[i], m_tile[i])
                    alpha[i] = T.exp(m_prev[i] - m_i[i])
                for i, j in T.Parallel(block_m, block_n):
                    acc_s[i, j] = T.exp(acc_s[i, j] - m_i[i])
                T.reduce_sum(acc_s, l_tile, dim=1)
                for i in T.Parallel(block_m):
                    l_i[i] = l_i[i] * alpha[i] + l_tile[i]
                for i, d in T.Parallel(block_m, D):
                    acc_o[i, d] = acc_o[i, d] * alpha[i]
                T.copy(acc_s, Ps)
                for j in T.serial(block_n):
                    for i, d in T.Parallel(block_m, D):
                        acc_o[i, d] += Ps[i, j] * Vs[j, d]

            for i, d in T.Parallel(block_m, D):
                acc_o[i, d] = acc_o[i, d] / l_i[i]
            T.copy(acc_o, Out[by, bx * block_m : (bx + 1) * block_m, 0:D])

    kern = tilelang.compile(flash_attn_fp32, out_idx=[3], target="cuda")
    _TL_CACHE[key] = kern
    return kern


# ----------------------------------------------------------------------------
# Kernel evaluation specifications
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class KernelSpec:
    subject_id: str
    kernel_family: str          # GEMM | LayerNorm | RMSNorm | Attention | FlashAttention | Reduction | FusedOp
    kernel_name: str
    ref_system: str             # Triton | TileLang
    opt_system: str             # Triton | TileLang
    opt_config_p1: str
    opt_config_p2: str
    scale_label: str
    params: Dict[str, Any]
    in_rq1: bool = True
    in_rq2: bool = True
    in_rq3: bool = True
    rq2_grid_k: Tuple[int, int, int] = (256, 256, 64)
    rq1_budget: Tuple[int, int, int, int] = (20000, 12, 40, 50)


KERNEL_SPECS: List[KernelSpec] = [
    # ---- 1. GEMM (tiling + Split-K reduction reordering) ----
    KernelSpec(
        "triton_gemm_128", "GEMM", "Triton GEMM (Split-K)", "Triton", "Triton",
        "BLOCK_M=64,BLOCK_N=64,BLOCK_K=32,SPLIT_K=1,warps=4 (sequential)",
        "BLOCK_M=64,BLOCK_N=64,BLOCK_K=16,SPLIT_K=4,warps=4 (split-K chunks)",
        "M=128,K=128,N=128", {"kind": "triton_gemm", "M": 128, "K": 128, "N": 128},
        rq2_grid_k=(256, 256, 64), rq1_budget=(30000, 15, 40, 50),
    ),
    KernelSpec(
        "triton_gemm_64", "GEMM", "Triton GEMM (Split-K)", "Triton", "Triton",
        "BLOCK_K=32,SPLIT_K=1", "BLOCK_K=16,SPLIT_K=4",
        "M=64,K=64,N=64", {"kind": "triton_gemm", "M": 64, "K": 64, "N": 64},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "triton_gemm_256", "GEMM", "Triton GEMM (Split-K)", "Triton", "Triton",
        "BLOCK_K=32,SPLIT_K=1", "BLOCK_K=16,SPLIT_K=4",
        "M=256,K=256,N=256", {"kind": "triton_gemm", "M": 256, "K": 256, "N": 256},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "triton_gemm_512", "GEMM", "Triton GEMM (Split-K)", "Triton", "Triton",
        "BLOCK_K=32,SPLIT_K=1", "BLOCK_K=16,SPLIT_K=4",
        "M=512,K=512,N=512", {"kind": "triton_gemm", "M": 512, "K": 512, "N": 512},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "tilelang_gemm_128", "GEMM", "TileLang GEMM (Split-K)", "TileLang", "TileLang",
        "block_m=64,block_n=64,block_k=32,split_k=1,threads=128 (sequential)",
        "block_m=64,block_n=64,block_k=16,split_k=4,threads=128 (split-K chunks)",
        "M=128,K=128,N=128", {"kind": "tilelang_gemm", "M": 128, "K": 128, "N": 128},
        rq2_grid_k=(256, 256, 64), rq1_budget=(20000, 12, 40, 40),
    ),
    KernelSpec(
        "tilelang_gemm_256", "GEMM", "TileLang GEMM (Split-K)", "TileLang", "TileLang",
        "block_k=32,split_k=1", "block_k=16,split_k=4",
        "M=256,K=256,N=256", {"kind": "tilelang_gemm", "M": 256, "K": 256, "N": 256},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "tilelang_gemm_512", "GEMM", "TileLang GEMM (Split-K)", "TileLang", "TileLang",
        "block_k=32,split_k=1", "block_k=16,split_k=4",
        "M=512,K=512,N=512", {"kind": "tilelang_gemm", "M": 512, "K": 512, "N": 512},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "cross_triton_tilelang_gemm_128", "GEMM", "Triton vs TileLang GEMM", "Triton", "TileLang",
        "Triton BLOCK_K=32,SPLIT_K=1 (sequential)",
        "TileLang block_k=16,split_k=4 (split-K chunks)",
        "M=128,K=128,N=128", {"kind": "cross_gemm", "M": 128, "K": 128, "N": 128},
        rq2_grid_k=(256, 256, 64), rq1_budget=(20000, 12, 40, 40),
    ),

    # ---- 2. LayerNorm (serial vs parallel vectorized / tiled reduction) ----
    KernelSpec(
        "triton_layernorm_256", "LayerNorm", "Triton LayerNorm", "Triton", "Triton",
        "2-pass serial row reduction (warps=2)",
        "Vectorized parallel tree reduction (BLOCK_SIZE=256, warps=8)",
        "L=16,D=256", {"kind": "triton_ln", "L": 16, "D": 256},
        rq2_grid_k=(256, 256, 64), rq1_budget=(30000, 15, 40, 50),
    ),
    KernelSpec(
        "triton_layernorm_512", "LayerNorm", "Triton LayerNorm", "Triton", "Triton",
        "2-pass serial row reduction", "Parallel tree reduction (BLOCK_SIZE=512)",
        "L=16,D=512", {"kind": "triton_ln", "L": 16, "D": 512},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "triton_layernorm_768", "LayerNorm", "Triton LayerNorm", "Triton", "Triton",
        "2-pass serial row reduction", "Parallel tree reduction (BLOCK_SIZE=1024)",
        "L=16,D=768", {"kind": "triton_ln", "L": 16, "D": 768},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "tilelang_layernorm_256", "LayerNorm", "TileLang LayerNorm", "TileLang", "TileLang",
        "Serial row reduction (threads=64)",
        "Shared-memory tiled T.reduce_sum (block_r=4, threads=128)",
        "L=16,D=256", {"kind": "tilelang_ln", "L": 16, "D": 256},
        rq2_grid_k=(256, 256, 64), rq1_budget=(20000, 12, 40, 40),
    ),
    KernelSpec(
        "tilelang_layernorm_512", "LayerNorm", "TileLang LayerNorm", "TileLang", "TileLang",
        "Serial row reduction", "Tiled T.reduce_sum",
        "L=16,D=512", {"kind": "tilelang_ln", "L": 16, "D": 512},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),

    # ---- 3. RMSNorm ----
    KernelSpec(
        "triton_rmsnorm_256", "RMSNorm", "Triton RMSNorm", "Triton", "Triton",
        "Serial x^2 loop reduction (warps=2)",
        "Vectorized parallel tl.sum tree reduction (BLOCK_SIZE=256, warps=8)",
        "L=16,D=256", {"kind": "triton_rms", "L": 16, "D": 256},
        rq2_grid_k=(256, 256, 64), rq1_budget=(30000, 15, 40, 50),
    ),
    KernelSpec(
        "triton_rmsnorm_768", "RMSNorm", "Triton RMSNorm", "Triton", "Triton",
        "Serial x^2 loop", "Parallel tl.sum tree (BLOCK_SIZE=1024)",
        "L=16,D=768", {"kind": "triton_rms", "L": 16, "D": 768},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "tilelang_rmsnorm_256", "RMSNorm", "TileLang RMSNorm", "TileLang", "TileLang",
        "Serial x^2 row reduction (threads=64)",
        "Tiled T.reduce_sum (block_r=4, threads=128)",
        "L=16,D=256", {"kind": "tilelang_rms", "L": 16, "D": 256},
        rq2_grid_k=(256, 256, 64), rq1_budget=(20000, 12, 40, 40),
    ),

    # ---- 4. Attention & FlashAttention (strict FP32) ----
    KernelSpec(
        "triton_attention_splitk_64", "Attention", "Triton Attention (Split-K)", "Triton", "Triton",
        "Triton QK/PV GEMM SPLIT_K=1, BLOCK_K=32",
        "Triton QK/PV GEMM SPLIT_K=4, BLOCK_K=16",
        "H=2,L=64,D=64", {"kind": "triton_attn", "H": 2, "L": 64, "D": 64},
        rq2_grid_k=(256, 128, 32), rq1_budget=(15000, 10, 35, 35),
    ),
    KernelSpec(
        "triton_flash_attention_64", "FlashAttention", "Triton FlashAttention (FP32)", "Triton", "Triton",
        "Triton materialized Attention (SPLIT_K=1, standard softmax)",
        "Triton fused FlashAttention (BLOCK_M=32, BLOCK_N=32, online softmax, IEEE FP32)",
        "H=2,L=64,D=64", {"kind": "triton_flash", "H": 2, "L": 64, "D": 64, "bm": 32, "bn": 32},
        rq2_grid_k=(256, 128, 32), rq1_budget=(15000, 10, 35, 35),
    ),
    KernelSpec(
        "triton_flash_attention_128", "FlashAttention", "Triton FlashAttention (FP32)", "Triton", "Triton",
        "Materialized Attention", "Fused FlashAttention (BLOCK_M=32, BLOCK_N=32)",
        "H=2,L=128,D=64", {"kind": "triton_flash", "H": 2, "L": 128, "D": 64, "bm": 32, "bn": 32},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "tilelang_flash_attention_64", "FlashAttention", "TileLang FlashAttention (FP32)", "TileLang", "TileLang",
        "TileLang materialized Attention (split_k=1)",
        "TileLang SRAM-tiled online-softmax FlashAttention (block_m=32, block_n=32, FP32)",
        "H=2,L=64,D=64", {"kind": "tilelang_flash", "H": 2, "L": 64, "D": 64, "bm": 32, "bn": 32},
        rq2_grid_k=(256, 128, 32), rq1_budget=(10000, 8, 30, 30),
    ),
    KernelSpec(
        "tilelang_flash_attention_128", "FlashAttention", "TileLang FlashAttention (FP32)", "TileLang", "TileLang",
        "Materialized Attention", "SRAM-tiled FlashAttention (block_m=32, block_n=32)",
        "H=2,L=128,D=64", {"kind": "tilelang_flash", "H": 2, "L": 128, "D": 64, "bm": 32, "bn": 32},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),

    # ---- 5. Reduction Operations ----
    KernelSpec(
        "triton_reduction_1024", "Reduction", "Triton Reduction (Sum)", "Triton", "Triton",
        "Serial loop reduction (warps=1)",
        "Vectorized block-tree reduction (BLOCK_K=256, warps=4)",
        "M=32,K=1024", {"kind": "triton_red", "M": 32, "K": 1024},
        rq2_grid_k=(256, 256, 64), rq1_budget=(30000, 15, 40, 50),
    ),
    KernelSpec(
        "triton_reduction_4096", "Reduction", "Triton Reduction (Sum)", "Triton", "Triton",
        "Serial loop reduction", "Vectorized block-tree (BLOCK_K=256)",
        "M=32,K=4096", {"kind": "triton_red", "M": 32, "K": 4096},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "tilelang_reduction_1024", "Reduction", "TileLang Reduction (Sum)", "TileLang", "TileLang",
        "Serial loop reduction (threads=32)",
        "Tiled T.reduce_sum (block_r=4, block_k=256, threads=128)",
        "M=32,K=1024", {"kind": "tilelang_red", "M": 32, "K": 1024},
        rq2_grid_k=(256, 256, 64), rq1_budget=(20000, 12, 40, 40),
    ),
    KernelSpec(
        "tilelang_reduction_4096", "Reduction", "TileLang Reduction (Sum)", "TileLang", "TileLang",
        "Serial loop reduction", "Tiled T.reduce_sum (block_k=256)",
        "M=32,K=4096", {"kind": "tilelang_red", "M": 32, "K": 4096},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),

    # ---- 6. Fused Operators (Unfused vs Fused Epilogue) ----
    KernelSpec(
        "triton_fused_linear_relu_256", "FusedOp", "Triton Fused Linear+Bias+ReLU", "Triton", "Triton",
        "Unfused Triton GEMM (SPLIT_K=4, BLOCK_K=16) + separate Bias/ReLU",
        "Fused Triton GEMM+Bias+ReLU epilogue (BLOCK_M=32, BLOCK_N=64, BLOCK_K=16)",
        "M=32,K=256,N=256", {"kind": "triton_fused_act", "M": 32, "K": 256, "N": 256, "act": "relu"},
        rq2_grid_k=(256, 256, 64), rq1_budget=(30000, 15, 40, 50),
    ),
    KernelSpec(
        "triton_fused_linear_relu_512", "FusedOp", "Triton Fused Linear+Bias+ReLU", "Triton", "Triton",
        "Unfused GEMM(SPLIT_K=4)+Bias+ReLU", "Fused GEMM+Bias+ReLU",
        "M=32,K=512,N=512", {"kind": "triton_fused_act", "M": 32, "K": 512, "N": 512, "act": "relu"},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
    KernelSpec(
        "triton_fused_linear_gelu_256", "FusedOp", "Triton Fused Linear+Bias+GELU", "Triton", "Triton",
        "Unfused Triton GEMM (SPLIT_K=4, BLOCK_K=16) + separate Bias/GELU(tanh)",
        "Fused Triton GEMM+Bias+GELU(tanh) epilogue (BLOCK_M=32, BLOCK_N=64, BLOCK_K=16)",
        "M=32,K=256,N=256", {"kind": "triton_fused_act", "M": 32, "K": 256, "N": 256, "act": "gelu"},
        rq2_grid_k=(256, 256, 64), rq1_budget=(25000, 12, 40, 40),
    ),
    KernelSpec(
        "tilelang_fused_linear_relu_256", "FusedOp", "TileLang Fused Linear+Bias+ReLU", "TileLang", "TileLang",
        "Unfused TileLang GEMM (split_k=4, block_k=16) + separate Bias/ReLU",
        "Fused TileLang GEMM+Bias+ReLU epilogue (block_m=32, block_n=64, block_k=16)",
        "M=32,K=256,N=256", {"kind": "tilelang_fused_relu", "M": 32, "K": 256, "N": 256},
        rq2_grid_k=(256, 256, 64), rq1_budget=(20000, 12, 40, 40),
    ),
    KernelSpec(
        "tilelang_fused_linear_relu_512", "FusedOp", "TileLang Fused Linear+Bias+ReLU", "TileLang", "TileLang",
        "Unfused GEMM(split_k=4)+Bias+ReLU", "Fused GEMM+Bias+ReLU",
        "M=32,K=512,N=512", {"kind": "tilelang_fused_relu", "M": 32, "K": 512, "N": 512},
        in_rq1=False, in_rq2=False, in_rq3=True,
    ),
]

KERNEL_SPECS_BY_ID: Dict[str, KernelSpec] = {k.subject_id: k for k in KERNEL_SPECS}


def _wrap_custom(compiler: str, opts: dict, run_fn, model: nn.Module, example_inputs):
    t0 = time.perf_counter()
    with torch.no_grad():
        run_fn(*example_inputs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    return compilers.Compiled(
        compiler,
        opts,
        run_fn,
        secs,
        source_model=model,
        meta={"custom_kernel_all_ops": True},
    )


def build_kernel_pair(
    spec: KernelSpec,
    device: str = "cuda",
    *,
    cache_dir: str = DEFAULT_CACHE_DIR,
    force_recompile: bool = False,
) -> Tuple[nn.Module, Any, Any, utils.InputDomain, Tuple[torch.Tensor, ...], float, float]:
    """Build `(ref_module, prog_1, prog_2, domain, example_inputs, compile_s_1, compile_s_2)`."""
    compilers.strict_fp32()
    utils.set_random_seed(utils.SEED, deterministic=True)
    p = spec.params
    kind = p["kind"]

    if kind in ("triton_gemm", "tilelang_gemm", "cross_gemm"):
        M, K, N = p["M"], p["K"], p["N"]
        model = GemmModule().eval().requires_grad_(False).to(device)
        domain = utils.InputDomain(
            f"kernel_gemm_{M}x{K}x{N}", "box", ["A", "B"],
            [(M, K), (K, N)], [torch.float32, torch.float32], [-1.0, -1.0], [1.0, 1.0],
        )
        gen = torch.Generator().manual_seed(utils.SEED)
        ex = tuple(x.to(device) for x in domain.sample(1, generator=gen))
        shapes = tuple(tuple(x.shape) for x in ex)
        dtypes = tuple(str(x.dtype) for x in ex)

        if kind == "triton_gemm":
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "triton", {"bm": 64, "bn": 64, "bk": 32, "sk": 1}, shapes, dtypes,
                lambda: compilers.compile_triton(model, ex, block_m=64, block_n=64, block_k=32, split_k=1),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "triton", {"bm": 64, "bn": 64, "bk": 16, "sk": 4}, shapes, dtypes,
                lambda: compilers.compile_triton(model, ex, block_m=64, block_n=64, block_k=16, split_k=4),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
        elif kind == "tilelang_gemm":
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "tilelang", {"bm": 64, "bn": 64, "bk": 32, "sk": 1}, shapes, dtypes,
                lambda: compilers.compile_tilelang(model, ex, block_m=64, block_n=64, block_k=32, split_k=1),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "tilelang", {"bm": 64, "bn": 64, "bk": 16, "sk": 4}, shapes, dtypes,
                lambda: compilers.compile_tilelang(model, ex, block_m=64, block_n=64, block_k=16, split_k=4),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
        else:
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "triton", {"bm": 64, "bn": 64, "bk": 32, "sk": 1}, shapes, dtypes,
                lambda: compilers.compile_triton(model, ex, block_m=64, block_n=64, block_k=32, split_k=1),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "tilelang", {"bm": 64, "bn": 64, "bk": 16, "sk": 4}, shapes, dtypes,
                lambda: compilers.compile_tilelang(model, ex, block_m=64, block_n=64, block_k=16, split_k=4),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
        return model, c1, c2, domain, ex, t1, t2

    if kind in ("triton_ln", "tilelang_ln"):
        L, D = p["L"], p["D"]
        model = LayerNormModule(D, eps=1e-5).eval().requires_grad_(False).to(device)
        domain = utils.InputDomain(
            f"kernel_ln_{L}x{D}", "box", ["X"], [(L, D)], [torch.float32], [-1.0], [1.0],
        )
        gen = torch.Generator().manual_seed(utils.SEED)
        ex = tuple(x.to(device) for x in domain.sample(1, generator=gen))
        shapes, dtypes = (tuple(ex[0].shape),), (str(ex[0].dtype),)
        if kind == "triton_ln":
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "triton", {"mode": "serial", "D": D}, shapes, dtypes,
                lambda: _wrap_custom(
                    "triton", {"reduction_order": "sequential", "mode": "serial"},
                    lambda x: _triton_layernorm_serial(x, model.weight, model.bias, model.eps),
                    model, ex,
                ),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "triton", {"mode": "parallel", "D": D}, shapes, dtypes,
                lambda: _wrap_custom(
                    "triton", {"reduction_order": "any_tree", "mode": "parallel"},
                    lambda x: _triton_layernorm_parallel(x, model.weight, model.bias, model.eps),
                    model, ex,
                ),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
        else:
            def _build_tl_ln_ser():
                k_ser, _ = _get_tl_layernorm_kernels(D)
                def _run(x):
                    orig = x.shape
                    x2 = x.contiguous().reshape(-1, D)
                    return k_ser(x2, model.weight.contiguous(), model.bias.contiguous()).reshape(orig)
                return _wrap_custom("tilelang", {"reduction_order": "sequential", "mode": "serial"}, _run, model, ex)

            def _build_tl_ln_par():
                _, k_par = _get_tl_layernorm_kernels(D)
                def _run(x):
                    orig = x.shape
                    x2 = x.contiguous().reshape(-1, D)
                    rows = x2.shape[0]
                    pad = (4 - rows % 4) % 4
                    if pad:
                        x2 = F.pad(x2, (0, 0, 0, pad))
                    out = k_par(x2, model.weight.contiguous(), model.bias.contiguous())
                    return out[:rows].reshape(orig)
                return _wrap_custom("tilelang", {"reduction_order": "any_tree", "mode": "tiled"}, _run, model, ex)

            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "tilelang", {"mode": "serial", "D": D}, shapes, dtypes,
                _build_tl_ln_ser, cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "tilelang", {"mode": "tiled", "D": D}, shapes, dtypes,
                _build_tl_ln_par, cache_dir=cache_dir, force_recompile=force_recompile,
            )
        return model, c1, c2, domain, ex, t1, t2

    if kind in ("triton_rms", "tilelang_rms"):
        L, D = p["L"], p["D"]
        model = RMSNormModule(D, eps=1e-5).eval().requires_grad_(False).to(device)
        domain = utils.InputDomain(
            f"kernel_rms_{L}x{D}", "box", ["X"], [(L, D)], [torch.float32], [-1.0], [1.0],
        )
        gen = torch.Generator().manual_seed(utils.SEED)
        ex = tuple(x.to(device) for x in domain.sample(1, generator=gen))
        shapes, dtypes = (tuple(ex[0].shape),), (str(ex[0].dtype),)
        if kind == "triton_rms":
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "triton", {"mode": "serial", "D": D}, shapes, dtypes,
                lambda: _wrap_custom(
                    "triton", {"reduction_order": "sequential", "mode": "serial"},
                    lambda x: _triton_rmsnorm_serial(x, model.weight, model.eps),
                    model, ex,
                ),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "triton", {"mode": "parallel", "D": D}, shapes, dtypes,
                lambda: _wrap_custom(
                    "triton", {"reduction_order": "any_tree", "mode": "parallel"},
                    lambda x: _triton_rmsnorm_parallel(x, model.weight, model.eps),
                    model, ex,
                ),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
        else:
            def _build_tl_rms_ser():
                k_ser, _ = _get_tl_rmsnorm_kernels(D)
                def _run(x):
                    orig = x.shape
                    x2 = x.contiguous().reshape(-1, D)
                    return k_ser(x2, model.weight.contiguous()).reshape(orig)
                return _wrap_custom("tilelang", {"reduction_order": "sequential", "mode": "serial"}, _run, model, ex)

            def _build_tl_rms_par():
                _, k_par = _get_tl_rmsnorm_kernels(D)
                def _run(x):
                    orig = x.shape
                    x2 = x.contiguous().reshape(-1, D)
                    rows = x2.shape[0]
                    pad = (4 - rows % 4) % 4
                    if pad:
                        x2 = F.pad(x2, (0, 0, 0, pad))
                    return k_par(x2, model.weight.contiguous())[:rows].reshape(orig)
                return _wrap_custom("tilelang", {"reduction_order": "any_tree", "mode": "tiled"}, _run, model, ex)

            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "tilelang", {"mode": "serial", "D": D}, shapes, dtypes,
                _build_tl_rms_ser, cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "tilelang", {"mode": "tiled", "D": D}, shapes, dtypes,
                _build_tl_rms_par, cache_dir=cache_dir, force_recompile=force_recompile,
            )
        return model, c1, c2, domain, ex, t1, t2

    if kind in ("triton_attn", "triton_flash", "tilelang_flash"):
        H, L, D = p["H"], p["L"], p["D"]
        model = AttentionModule(D).eval().requires_grad_(False).to(device)
        domain = utils.InputDomain(
            f"kernel_attn_{H}x{L}x{D}", "box", ["Q", "K", "V"],
            [(H, L, D), (H, L, D), (H, L, D)],
            [torch.float32, torch.float32, torch.float32],
            [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0],
        )
        gen = torch.Generator().manual_seed(utils.SEED)
        ex = tuple(x.to(device) for x in domain.sample(1, generator=gen))
        shapes = tuple(tuple(x.shape) for x in ex)
        dtypes = tuple(str(x.dtype) for x in ex)

        if kind == "triton_attn":
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "triton", {"bm": 32, "bn": 32, "bk": 32, "sk": 1}, shapes, dtypes,
                lambda: compilers.compile_triton(model, ex, block_m=32, block_n=32, block_k=32, split_k=1),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "triton", {"bm": 32, "bn": 32, "bk": 16, "sk": 4}, shapes, dtypes,
                lambda: compilers.compile_triton(model, ex, block_m=32, block_n=32, block_k=16, split_k=4),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
        elif kind == "triton_flash":
            bm, bn = p["bm"], p["bn"]
            n_tiles = max(L // bn, 1)
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "triton", {"bm": 32, "bn": 32, "bk": 32, "sk": 1}, shapes, dtypes,
                lambda: compilers.compile_triton(model, ex, block_m=32, block_n=32, block_k=32, split_k=1),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "triton", {"flash": True, "bm": bm, "bn": bn, "L": L, "D": D}, shapes, dtypes,
                lambda: _wrap_custom(
                    "triton",
                    {"reduction_order": "any_tree", "online_softmax_tiles": n_tiles, "block_m": bm, "block_n": bn},
                    lambda q, k, v: _triton_flash_attn_fp32(q, k, v, block_m=bm, block_n=bn),
                    model, ex,
                ),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
        else:
            bm, bn = p["bm"], p["bn"]
            n_tiles = max(L // bn, 1)
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "tilelang", {"bm": 32, "bn": 32, "bk": 32, "sk": 1}, shapes, dtypes,
                lambda: compilers.compile_tilelang(model, ex, block_m=32, block_n=32, block_k=32, split_k=1),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )

            def _build_tl_fa():
                kern = _get_tl_flash_attn_fp32(L, D, block_m=bm, block_n=bn)
                def _run(q, k, v):
                    B, H_, L_, D_ = q.shape
                    bh = B * H_
                    o = kern(
                        q.contiguous().reshape(bh, L_, D_),
                        k.contiguous().reshape(bh, L_, D_),
                        v.contiguous().reshape(bh, L_, D_),
                    )
                    return o.reshape(B, H_, L_, D_)
                return _wrap_custom(
                    "tilelang",
                    {"reduction_order": "any_tree", "online_softmax_tiles": n_tiles, "block_m": bm, "block_n": bn},
                    _run, model, ex,
                )

            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "tilelang", {"flash": True, "bm": bm, "bn": bn, "L": L, "D": D}, shapes, dtypes,
                _build_tl_fa, cache_dir=cache_dir, force_recompile=force_recompile,
            )
        return model, c1, c2, domain, ex, t1, t2

    if kind in ("triton_red", "tilelang_red"):
        M, K = p["M"], p["K"]
        model = ReductionSumModule().eval().requires_grad_(False).to(device)
        domain = utils.InputDomain(
            f"kernel_red_{M}x{K}", "box", ["X"], [(M, K)], [torch.float32], [-1.0], [1.0],
        )
        gen = torch.Generator().manual_seed(utils.SEED)
        ex = tuple(x.to(device) for x in domain.sample(1, generator=gen))
        shapes, dtypes = (tuple(ex[0].shape),), (str(ex[0].dtype),)
        if kind == "triton_red":
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "triton", {"mode": "serial", "K": K}, shapes, dtypes,
                lambda: _wrap_custom(
                    "triton", {"reduction_order": "sequential", "mode": "serial"},
                    _triton_reduction_serial, model, ex,
                ),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "triton", {"mode": "tree", "K": K, "bk": 256}, shapes, dtypes,
                lambda: _wrap_custom(
                    "triton", {"reduction_order": "any_tree", "mode": "tree", "block_k": 256},
                    lambda x: _triton_reduction_tree(x, block_k=256), model, ex,
                ),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
        else:
            def _build_tl_red_ser():
                k_ser, _ = _get_tl_reduction_kernels(K)
                def _run(x):
                    orig = x.shape
                    x2 = x.contiguous().reshape(-1, K)
                    return k_ser(x2).reshape(orig[:-1])
                return _wrap_custom("tilelang", {"reduction_order": "sequential", "mode": "serial"}, _run, model, ex)

            def _build_tl_red_par():
                _, k_par = _get_tl_reduction_kernels(K)
                def _run(x):
                    orig = x.shape
                    x2 = x.contiguous().reshape(-1, K)
                    rows = x2.shape[0]
                    pad = (4 - rows % 4) % 4
                    if pad:
                        x2 = F.pad(x2, (0, 0, 0, pad))
                    return k_par(x2)[:rows].reshape(orig[:-1])
                return _wrap_custom("tilelang", {"reduction_order": "any_tree", "mode": "tiled"}, _run, model, ex)

            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "tilelang", {"mode": "serial", "K": K}, shapes, dtypes,
                _build_tl_red_ser, cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "tilelang", {"mode": "tiled", "K": K}, shapes, dtypes,
                _build_tl_red_par, cache_dir=cache_dir, force_recompile=force_recompile,
            )
        return model, c1, c2, domain, ex, t1, t2

    if kind in ("triton_fused_act", "tilelang_fused_relu"):
        M, K, N = p["M"], p["K"], p["N"]
        act = p.get("act", "relu")
        model = FusedLinearActModule(K, N, act=act).eval().requires_grad_(False).to(device)
        domain = utils.InputDomain(
            f"kernel_fused_{act}_{M}x{K}x{N}", "box", ["X"], [(M, K)], [torch.float32], [-1.0], [1.0],
        )
        gen = torch.Generator().manual_seed(utils.SEED)
        ex = tuple(x.to(device) for x in domain.sample(1, generator=gen))
        shapes, dtypes = (tuple(ex[0].shape),), (str(ex[0].dtype),)
        if kind == "triton_fused_act":
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "triton", {"unfused": True, "sk": 4, "bk": 16, "act": act}, shapes, dtypes,
                lambda: compilers.compile_triton(model, ex, block_m=32, block_n=64, block_k=16, split_k=4),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "triton", {"fused": True, "bk": 16, "act": act}, shapes, dtypes,
                lambda: _wrap_custom(
                    "triton", {"reduction_order": "sequential", "fused_epilogue": act, "block_k": 16},
                    lambda x: _triton_fused_linear_act(x, model.weight, model.bias, act=act),
                    model, ex,
                ),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
        else:
            c1, t1, _ = get_cached_kernel(
                spec.subject_id + "_p1", "tilelang", {"unfused": True, "sk": 4, "bk": 16}, shapes, dtypes,
                lambda: compilers.compile_tilelang(model, ex, block_m=32, block_n=64, block_k=16, split_k=4),
                cache_dir=cache_dir, force_recompile=force_recompile,
            )

            def _build_tl_fused():
                kern = _get_tl_fused_linear_relu(K, N, block_m=32, block_n=64, block_k=16)
                wt = model.weight.t().contiguous()
                bs = model.bias.contiguous()
                def _run(x):
                    orig = x.shape
                    x2 = x.contiguous().reshape(-1, K)
                    return kern(x2, wt, bs).reshape(*orig[:-1], N)
                return _wrap_custom(
                    "tilelang", {"reduction_order": "sequential", "fused_epilogue": "relu", "block_k": 16},
                    _run, model, ex,
                )

            c2, t2, _ = get_cached_kernel(
                spec.subject_id + "_p2", "tilelang", {"fused": True, "bk": 16}, shapes, dtypes,
                _build_tl_fused, cache_dir=cache_dir, force_recompile=force_recompile,
            )
        return model, c1, c2, domain, ex, t1, t2

    raise ValueError(f"Unknown kernel kind: {kind}")
