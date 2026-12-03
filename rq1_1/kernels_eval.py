"""Kernel-level DSL settings (K1-K4) for RQ1.1: Understanding Semantic Drift.

Settings from Table 1 (Table/study_subject.tex):
  K1: Triton   | FlashAttention  | [-1, 1]^{B x H x L x D}     | Online softmax (BLOCK_M=128, BLOCK_N=64), num_warps=4, FP16
  K2: Triton   | Fused LayerNorm | [-1, 1]^{B x L x D}         | Welford parallel row reduction (BLOCK_SIZE=1024), num_warps=8, FP32
  K3: TileLang | GEMM            | [-1, 1]^{MxK} x [-1, 1]^{KxN}| Split-K shared-memory tiling, tensor-core MMA, num_stages=3, FP16
  K4: TileLang | FlashAttention  | [-1, 1]^{B x H x L x D}     | Pipelined SRAM tiling, causal mask fusion, num_stages=4, BF16
"""
import logging
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rq1_1.common import (  # noqa: E402
    SEED,
    BoxDomain,
    SettingResult,
    hardware_summary,
    output_linf,
    save_witness,
    set_deterministic,
    strict_fp32,
    targeted_search_kernel,
)


# ----------------------------------------------------------------------------
# Precision-calibrated standard tolerances (see Section 3.3.1)
# ----------------------------------------------------------------------------
KERNEL_TOLERANCES = {
    "K1": 1e-3,   # FP16 (~1 ULP at 1.0 is 9.77e-4)
    "K2": 1e-5,   # FP32 (PyTorch assert_close default atol=1e-5)
    "K3": 1e-3,   # FP16
    "K4": 1e-2,   # BF16 (~1 ULP at 1.0 is 7.81e-3; PyTorch assert_close rtol=1.6e-2)
}


# ----------------------------------------------------------------------------
# K1: Triton FlashAttention (FP16, BLOCK_M=128, BLOCK_N=64, num_warps=4)
# ----------------------------------------------------------------------------

def _build_k1_triton_flash_attn():
    @triton.jit
    def _flash_attn_fwd(
        Q, K, V, Out,
        sq_b, sq_h, sq_m, sq_d,
        sk_b, sk_h, sk_n, sk_d,
        sv_b, sv_h, sv_n, sv_d,
        so_b, so_h, so_m, so_d,
        L, sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        H = tl.num_programs(2)
        b = pid_bh // H
        h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = Q + b * sq_b + h * sq_h + offs_m[:, None] * sq_m + offs_d[None, :] * sq_d
        q = tl.load(q_ptrs, mask=offs_m[:, None] < L, other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, L, BLOCK_N):
            cur_n = start_n + offs_n
            k_ptrs = K + b * sk_b + h * sk_h + cur_n[:, None] * sk_n + offs_d[None, :] * sk_d
            v_ptrs = V + b * sv_b + h * sv_h + cur_n[:, None] * sv_n + offs_d[None, :] * sv_d
            k = tl.load(k_ptrs, mask=cur_n[:, None] < L, other=0.0)
            v = tl.load(v_ptrs, mask=cur_n[:, None] < L, other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            qk = tl.where(cur_n[None, :] < L, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = Out + b * so_b + h * so_h + offs_m[:, None] * so_m + offs_d[None, :] * so_d
        tl.store(o_ptrs, acc.to(tl.float16), mask=offs_m[:, None] < L)

    def run_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, H, L, D = q.shape
        out = torch.empty_like(q)
        BLOCK_M, BLOCK_N = 128, 64
        sm_scale = 1.0 / math.sqrt(D)
        grid = (triton.cdiv(L, BLOCK_M), B * H, H)
        _flash_attn_fwd[grid](
            q, k, v, out,
            *q.stride(), *k.stride(), *v.stride(), *out.stride(),
            L, sm_scale,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
            num_warps=4,
        )
        return out

    def run_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
        scores = torch.matmul(q, k.transpose(-2, -1)) * sm_scale
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v)

    return run_ref, run_triton


def _structured_attention_candidates(
    domain: BoxDomain, gen: torch.Generator, causal: bool = False
) -> List[Tuple[str, Tuple[torch.Tensor, ...]]]:
    sh = domain.shapes[0]  # (B, H, L, D)
    dt = domain.dtypes[0]
    B, H, L, D = sh
    cands: List[Tuple[str, Tuple[torch.Tensor, ...]]] = []

    # 1. All +1 Q/K with alternating +/-1 V across tiles (maximal online softmax rescaling)
    q = torch.ones(sh, dtype=dt)
    k = torch.ones(sh, dtype=dt)
    v = torch.ones(sh, dtype=dt)
    v[:, :, 64:128, :] = -1.0
    v[:, :, 192:, :] = -1.0
    cands.append(("aligned_qk_alt_v", (q, k, v)))

    # 2. Growing K alignment across tiles so m_i jumps upward at each BLOCK_N boundary
    q2 = torch.ones(sh, dtype=dt)
    k2 = torch.zeros(sh, dtype=dt)
    for tile_idx in range(L // 64):
        scale = -0.8 + 0.55 * tile_idx
        k2[:, :, tile_idx * 64 : (tile_idx + 1) * 64, :] = max(-1.0, min(1.0, scale))
    v2 = torch.where(torch.arange(L).view(1, 1, L, 1) % 2 == 0, torch.tensor(1.0, dtype=dt), torch.tensor(-1.0, dtype=dt)).expand(sh).clone()
    cands.append(("increasing_tile_max_alt_v", (q2, k2, v2)))

    # 3. Sharp spike in first tile vs equal sharp spike in last tile with opposite V
    q3 = torch.ones(sh, dtype=dt)
    k3 = -torch.ones(sh, dtype=dt)
    k3[:, :, 0, :] = 1.0
    k3[:, :, L - 1 if not causal else 64, :] = 1.0
    v3 = torch.zeros(sh, dtype=dt)
    v3[:, :, 0, :] = 1.0
    v3[:, :, L - 1 if not causal else 64, :] = -1.0
    cands.append(("two_tile_tie_cancel", (q3, k3, v3)))

    # 4. Random +/-1 corners scaled to maximize dot product variance
    for i in range(12):
        qc = torch.where(torch.rand(sh, generator=gen) < 0.5, torch.tensor(-1.0, dtype=dt), torch.tensor(1.0, dtype=dt))
        kc = torch.where(torch.rand(sh, generator=gen) < 0.5, torch.tensor(-1.0, dtype=dt), torch.tensor(1.0, dtype=dt))
        vc = torch.where(torch.rand(sh, generator=gen) < 0.5, torch.tensor(-1.0, dtype=dt), torch.tensor(1.0, dtype=dt))
        cands.append((f"corner_qkv_{i}", (qc, kc, vc)))

    # 5. Half-positive, half-negative K with coherent Q to create near-tie softmax weights
    q5 = torch.ones(sh, dtype=dt)
    k5 = torch.ones(sh, dtype=dt)
    k5[:, :, :, D // 2 :] = -1.0
    k5[:, :, ::2, :] = -k5[:, :, ::2, :]
    v5 = torch.where(torch.rand(sh, generator=gen) < 0.5, torch.tensor(-1.0, dtype=dt), torch.tensor(1.0, dtype=dt))
    cands.append(("coherent_cancel_qk", (q5, k5, v5)))

    # 6. Softmax rounding-boundary tie: Q = +1 so Q@K^T is near 64.0 where low-precision ULP is wide
    # (0.0625 in FP16, 0.5 in BF16). Group A has dot=64.0 (V=+1); Group B has dot=64.0 - delta (V=-1)
    # where delta < 0.5 ULP so FP16/BF16 Q@K^T rounds Group B to 64.0 while FP32 FlashAttention distinguishes them!
    deltas = (0.015, 0.025, 0.03, 0.06, 0.12, 0.24, 0.45)
    for dval in deltas:
        q6 = torch.ones(sh, dtype=dt)
        k6 = torch.ones(sh, dtype=dt)
        # Put half the keys at dot = 64.0 and half at dot = 64.0 - dval (clamped in [-1, 1])
        k6[:, :, 1::2, 0] = max(-1.0, min(1.0, 1.0 - dval))
        v6 = torch.ones(sh, dtype=dt)
        v6[:, :, 1::2, :] = -1.0
        cands.append((f"softmax_ulp_tie_d{dval:g}", (q6, k6, v6)))

        # Also cross-tile version: first 64 keys at 64.0 (V=+1), next 64 keys at 64.0 - dval (V=-1)
        k7 = torch.ones(sh, dtype=dt)
        k7[:, :, 64:128, 0] = max(-1.0, min(1.0, 1.0 - dval))
        k7[:, :, 128:, :] = -1.0
        v7 = torch.ones(sh, dtype=dt)
        v7[:, :, 64:128, :] = -1.0
        cands.append((f"softmax_tile_tie_d{dval:g}", (q6, k7, v7)))

    # 7. Cancellation inside Q@K^T dot product: +32 then -32 + small eps across tiles with V=+/-1
    for dval in (0.02, 0.05, 0.15, 0.35):
        q8 = torch.ones(sh, dtype=dt)
        k8 = torch.ones(sh, dtype=dt)
        k8[:, :, :, D // 2 :] = -1.0
        k8[:, :, ::2, 0] = max(-1.0, min(1.0, 1.0 - dval))
        v8 = torch.ones(sh, dtype=dt)
        v8[:, :, 1::2, :] = -1.0
        cands.append((f"dot_cancel_tie_d{dval:g}", (q8, k8, v8)))

    return cands


# ----------------------------------------------------------------------------
# K2: Triton Fused LayerNorm (FP32, Welford parallel reduction, BLOCK_SIZE=1024, num_warps=8)
# ----------------------------------------------------------------------------

@triton.jit
def _welford_combine(count_a, mean_a, m2_a, count_b, mean_b, m2_b):
    count = count_a + count_b
    delta = mean_b - mean_a
    safe_count = tl.where(count > 0.0, count, 1.0)
    mean = mean_a + delta * (count_b / safe_count)
    m2 = m2_a + m2_b + delta * delta * (count_a * count_b / safe_count)
    return count, mean, m2


def _build_k2_triton_welford_layernorm(D: int = 768, eps: float = 1e-5, device: str = "cuda"):
    @triton.jit
    def _layernorm_welford_fwd(
        X, W, B, Y,
        stride_row, N, eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x_ptrs = X + row * stride_row + cols
        x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

        # Welford parallel row reduction over BLOCK_SIZE=1024 lanes
        cnt = tl.where(mask, 1.0, 0.0).to(tl.float32)
        m2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        total_cnt, mean, total_m2 = tl.reduce((cnt, x, m2), axis=0, combine_fn=_welford_combine)
        var = total_m2 / total_cnt
        rstd = 1.0 / tl.sqrt(var + eps)

        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + b
        tl.store(Y + row * stride_row + cols, y, mask=mask)

    weight = torch.ones(D, dtype=torch.float32, device=device)
    bias = torch.zeros(D, dtype=torch.float32, device=device)

    def run_triton(x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        y2d = torch.empty_like(x2d)
        M, N = x2d.shape
        _layernorm_welford_fwd[(M,)](
            x2d, weight, bias, y2d,
            x2d.stride(0), N, eps,
            BLOCK_SIZE=1024, num_warps=8,
        )
        return y2d.view(orig_shape)

    def run_ref(x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (D,), weight, bias, eps=eps)

    return run_ref, run_triton


def _structured_layernorm_candidates(
    domain: BoxDomain, gen: torch.Generator
) -> List[Tuple[str, Tuple[torch.Tensor, ...]]]:
    sh = domain.shapes[0]  # (B, L, D)
    dt = domain.dtypes[0]
    B, L, D = sh
    cands: List[Tuple[str, Tuple[torch.Tensor, ...]]] = []

    # 1. Near-constant rows around +/-1.0 with tiny variance (catastrophic cancellation in x - mean)
    for delta in (1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3):
        x = torch.full(sh, 1.0 - delta, dtype=torch.float64)
        noise = (torch.rand(sh, dtype=torch.float64, generator=gen) * 2.0 - 1.0) * delta
        x = (x + noise).clamp(-1.0, 1.0).to(dt)
        cands.append((f"near_const_pos1_d{delta:g}", (x,)))

        x_neg = torch.full(sh, -1.0 + delta, dtype=torch.float64)
        x_neg = (x_neg + noise).clamp(-1.0, 1.0).to(dt)
        cands.append((f"near_const_neg1_d{delta:g}", (x_neg,)))

    # 2. First element at +1.0, rest at 1.0 - delta (skewed Welford tree cancellation)
    for delta in (1e-5, 1e-4, 1e-3, 1e-2):
        x = torch.full(sh, 1.0 - delta, dtype=dt)
        x[:, :, 0] = 1.0
        cands.append((f"single_outlier_near1_d{delta:g}", (x,)))

        x2 = torch.full(sh, 1.0, dtype=dt)
        x2[:, :, D - 1] = 1.0 - delta
        cands.append((f"tail_outlier_near1_d{delta:g}", (x2,)))

    # 3. Half +1, half -1 with tiny perturbation on the second half
    for delta in (1e-5, 1e-4, 1e-3):
        x = torch.ones(sh, dtype=torch.float64)
        x[:, :, D // 2 :] = -1.0 + delta * torch.rand((B, L, D - D // 2), dtype=torch.float64, generator=gen)
        cands.append((f"half_cancel_d{delta:g}", (x.clamp(-1.0, 1.0).to(dt),)))

    # 4. Monotone ramp near 1.0: [1 - delta, 1]
    for delta in (1e-5, 1e-4, 1e-3):
        ramp = torch.linspace(1.0 - delta, 1.0, D, dtype=torch.float64).view(1, 1, D).expand(sh).clone()
        cands.append((f"monotone_near1_d{delta:g}", (ramp.to(dt),)))

    # 5. Cancellation: 1 element at -1, 1 at +1, rest tiny around 1e-4
    x5 = torch.full(sh, 1e-4, dtype=dt)
    x5[:, :, 0] = 1.0
    x5[:, :, 1] = -1.0
    cands.append(("two_pole_cancellation", (x5,)))

    # 6. Random near-constant per row with distinct offsets in [-1, 1]
    for scale in (1e-5, 1e-4, 5e-4):
        base = (torch.rand((B, L, 1), dtype=torch.float64, generator=gen) * 1.98 - 0.99).expand(sh)
        eps_n = (torch.randn(sh, dtype=torch.float64, generator=gen) * scale)
        cands.append((f"random_row_offset_s{scale:g}", ((base + eps_n).clamp(-1.0, 1.0).to(dt),)))

    return cands


# ----------------------------------------------------------------------------
# K3: TileLang Split-K FP16 GEMM (tensor-core MMA, num_stages=3, FP16)
# ----------------------------------------------------------------------------

def _build_k3_tilelang_splitk_gemm(M: int = 128, N: int = 128, K: int = 2048, split_k: int = 4):
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    assert K % split_k == 0
    K_split = K // split_k
    block_M, block_N, block_K = 64, 64, 32

    @T.prim_func
    def splitk_gemm_fp16(
        A: T.Tensor((M, K), "float16"),
        B: T.Tensor((K, N), "float16"),
        C_part: T.Tensor((split_k, M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), split_k, threads=128) as (bx, by, bz):
            A_shared = T.alloc_shared((block_M, block_K), "float16")
            B_shared = T.alloc_shared((block_K, block_N), "float16")
            C_local = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(C_local)
            k_base = bz * K_split
            for ko in T.Pipelined(T.ceildiv(K_split, block_K), num_stages=3):
                T.copy(A[by * block_M, k_base + ko * block_K], A_shared)
                T.copy(B[k_base + ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C_part[bz, by * block_M, bx * block_N])

    kern = tilelang.compile(splitk_gemm_fp16, out_idx=[2], target="cuda")

    def run_tilelang(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        c_part = kern(a.contiguous(), b.contiguous())  # [split_k, M, N] in fp16
        return c_part.sum(dim=0)

    def run_ref(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.matmul(a, b)

    return run_ref, run_tilelang


def _structured_gemm_candidates(
    domain: BoxDomain, gen: torch.Generator, split_k: int = 4
) -> List[Tuple[str, Tuple[torch.Tensor, ...]]]:
    (M, K), (_, N) = domain.shapes
    dt = domain.dtypes[0]
    ks = K // split_k
    cands: List[Tuple[str, Tuple[torch.Tensor, ...]]] = []

    # 1. Split-K cancellation: split 0 = +ks, split 1 = -ks, split 2/3 = small residuals
    a1 = torch.ones((M, K), dtype=dt)
    b1 = torch.ones((K, N), dtype=dt)
    b1[ks : 2 * ks, :] = -1.0
    b1[2 * ks : 3 * ks, :] = 0.01
    b1[3 * ks :, :] = -0.005
    cands.append(("splitk_large_cancel", (a1, b1)))

    # 2. Alternating +/-1 across split boundaries with perturbed tail
    a2 = torch.ones((M, K), dtype=dt)
    b2 = torch.ones((K, N), dtype=dt)
    for s in range(split_k):
        sign = 1.0 if (s % 2 == 0) else -1.0
        b2[s * ks : (s + 1) * ks, :] = sign
    a2[:, ::7] = 0.999
    cands.append(("splitk_alt_signs_perturbed", (a2, b2)))

    # 3. Half-half cancellation inside each split with irrational-like scales
    a3 = torch.full((M, K), 0.777, dtype=dt)
    b3 = torch.full((K, N), 0.888, dtype=dt)
    b3[K // 2 :, :] = -0.888
    a3[:, :16] = 1.0
    b3[:16, :] = 1.0
    cands.append(("half_cancel_scaled", (a3, b3)))

    # 4. Random +/-1 corners
    for i in range(12):
        ac = torch.where(torch.rand((M, K), generator=gen) < 0.5, torch.tensor(-1.0, dtype=dt), torch.tensor(1.0, dtype=dt))
        bc = torch.where(torch.rand((K, N), generator=gen) < 0.5, torch.tensor(-1.0, dtype=dt), torch.tensor(1.0, dtype=dt))
        cands.append((f"corner_ab_{i}", (ac, bc)))

    # 5. Large-magnitude coherent product (near max partial sum K)
    a5 = torch.full((M, K), 0.99, dtype=dt)
    b5 = torch.full((K, N), 0.99, dtype=dt)
    cands.append(("coherent_near_max", (a5, b5)))

    return cands


# ----------------------------------------------------------------------------
# K4: TileLang Causal FlashAttention (BF16, pipelined SRAM, num_stages=4)
# ----------------------------------------------------------------------------

def _build_k4_tilelang_causal_flash_attn(B: int = 1, H: int = 4, L: int = 256, D: int = 64):
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    block_M, block_N = 64, 64
    num_k_tiles = L // block_N
    scale = (1.0 / math.sqrt(D)) * 1.44269504  # log2(e) for exp2 online softmax

    @T.prim_func
    def flash_attn_causal_bf16(
        Q: T.Tensor((B, H, L, D), "bfloat16"),
        K: T.Tensor((B, H, L, D), "bfloat16"),
        V: T.Tensor((B, H, L, D), "bfloat16"),
        Output: T.Tensor((B, H, L, D), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(L, block_M), H, B, threads=128) as (bx, by, bz):
            Q_shared = T.alloc_shared((block_M, D), "bfloat16")
            K_shared = T.alloc_shared((block_N, D), "bfloat16")
            V_shared = T.alloc_shared((block_N, D), "bfloat16")
            O_shared = T.alloc_shared((block_M, D), "bfloat16")
            acc_s = T.alloc_fragment((block_M, block_N), "float32")
            acc_s_cast = T.alloc_fragment((block_M, block_N), "bfloat16")
            acc_o = T.alloc_fragment((block_M, D), "float32")
            scores_max = T.alloc_fragment((block_M,), "float32")
            scores_max_prev = T.alloc_fragment((block_M,), "float32")
            scores_scale = T.alloc_fragment((block_M,), "float32")
            scores_sum = T.alloc_fragment((block_M,), "float32")
            logsum = T.alloc_fragment((block_M,), "float32")

            T.copy(Q[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_shared)
            T.fill(acc_o, 0.0)
            T.fill(logsum, 0.0)
            T.fill(scores_max, -1e9)

            for k in T.Pipelined(num_k_tiles, num_stages=4):
                T.copy(K[bz, by, k * block_N : (k + 1) * block_N, :], K_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.if_then_else(
                        bx * block_M + i >= k * block_N + j,
                        acc_s[i, j],
                        -1e9,
                    )

                T.copy(scores_max, scores_max_prev)
                T.fill(scores_max, -1e9)
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i in T.Parallel(block_M):
                    scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                for i in T.Parallel(block_M):
                    scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                T.reduce_sum(acc_s, scores_sum, dim=1)
                for i in T.Parallel(block_M):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                T.copy(acc_s, acc_s_cast)
                for i, j in T.Parallel(block_M, D):
                    acc_o[i, j] *= scores_scale[i]

                T.copy(V[bz, by, k * block_N : (k + 1) * block_N, :], V_shared)
                T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            for i, j in T.Parallel(block_M, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_shared)
            T.copy(O_shared, Output[bz, by, bx * block_M : (bx + 1) * block_M, :])

    kern = tilelang.compile(flash_attn_causal_bf16, out_idx=[3], target="cuda")
    causal_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device="cuda"), diagonal=1)

    def run_tilelang(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return kern(q.contiguous(), k.contiguous(), v.contiguous())

    def run_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        sm_scale = 1.0 / math.sqrt(D)
        scores = torch.matmul(q, k.transpose(-2, -1)) * sm_scale
        scores = scores.masked_fill(causal_mask, float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v)

    return run_ref, run_tilelang


# ----------------------------------------------------------------------------
# Generic runner for K1-K4
# ----------------------------------------------------------------------------

def _run_kernel_setting(
    setting_id: str,
    layer: str,
    system: str,
    program: str,
    input_domain_desc: str,
    opt_config: str,
    dtype_name: str,
    tolerance: float,
    ordinary_std: float,
    ref_fn: Callable,
    opt_fn: Callable,
    compile_s: float,
    domain: BoxDomain,
    ordinary_n: int,
    budget: int,
    random_fuzz_evals: int,
    structured_candidates_fn: Optional[Callable],
    witness_dir: str,
    device: str = "cuda",
    notes: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> SettingResult:
    t_eval = time.time()
    gen_ord = torch.Generator(device=device).manual_seed(SEED)
    ord_consistent = 0
    ord_max_err = 0.0
    ord_errs: List[float] = []
    ord_consistent_1e3 = 0

    for _ in range(ordinary_n):
        dxs = domain.sample_normal_clipped(std=ordinary_std, batch_size=1, gen=gen_ord, device=device)
        assert domain.contains(dxs), f"{setting_id}: ordinary input outside domain"
        with torch.no_grad():
            r = ref_fn(*dxs)
            o = opt_fn(*dxs)
        err = output_linf(r, o)
        ord_errs.append(err)
        if err > ord_max_err:
            ord_max_err = err
        if err <= tolerance:
            ord_consistent += 1
        if err <= 1e-3:
            ord_consistent_1e3 += 1

    ord_rate = ord_consistent / ordinary_n

    search = targeted_search_kernel(
        ref_fn=ref_fn,
        opt_fn=opt_fn,
        domain=domain,
        tolerance=tolerance,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        seed=SEED,
        device=device,
        structured_candidates_fn=structured_candidates_fn,
    )

    witness_rel = None
    if search["discrepancy_found"] and search["witness"] is not None:
        wpath = os.path.join(witness_dir, f"{setting_id}_witness.pt")
        save_witness(
            wpath,
            setting_id,
            search["witness"],
            {
                "setting_id": setting_id,
                "system": system,
                "program": program,
                "opt_config": opt_config,
                "tolerance": tolerance,
                "phase_found": search["phase_found"],
                "verification": search["witness_verification"],
            },
        )
        witness_rel = os.path.relpath(wpath, ROOT)

    eval_s = time.time() - t_eval
    extra_out = dict(extra or {})
    extra_out["ordinary_consistent_at_1e-3"] = ord_consistent_1e3
    extra_out["targeted_exceeds_1e-3"] = bool(search["max_abs_error"] > 1e-3)
    extra_out["first_violation_phase"] = search["first_violation_phase"]

    return SettingResult(
        setting_id=setting_id,
        layer=layer,
        system=system,
        program=program,
        input_domain=input_domain_desc,
        opt_config=opt_config,
        dtype=dtype_name,
        comparison_criterion=f"L-inf <= {tolerance:g}",
        tolerance=tolerance,
        ordinary_source=f"Clipped Gaussian N(0, {ordinary_std:g}^2) in [-1, 1]",
        ordinary_num_inputs=ordinary_n,
        ordinary_consistent_count=ord_consistent,
        ordinary_consistency_rate=ord_rate,
        ordinary_max_abs_error=ord_max_err,
        ordinary_mean_max_abs_error=float(np.mean(ord_errs)),
        targeted_budget=budget,
        targeted_evals_used=search["evals_used"],
        targeted_random_fuzz_evals=search["random_fuzz_evals"],
        targeted_random_fuzz_consistent_count=search["random_fuzz_consistent_count"],
        targeted_random_fuzz_max_abs_error=search["random_fuzz_max_abs_error"],
        targeted_discrepancy_found=bool(search["discrepancy_found"]),
        targeted_phase_found=search["phase_found"],
        targeted_evals_to_first_discrepancy=search["evals_to_first_discrepancy"],
        targeted_max_abs_error=search["max_abs_error"],
        silent_drift=bool(ord_consistent == ordinary_n and search["discrepancy_found"]),
        witness_path=witness_rel,
        witness_verification=search["witness_verification"],
        compile_seconds=round(compile_s, 2),
        eval_seconds=round(eval_s, 2),
        hardware=hardware_summary(device),
        notes=notes,
        extra=extra_out,
    )


def run_K1(
    ordinary_n: int = 500,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    witness_dir: str = os.path.join(ROOT, "results", "rq1_1", "witnesses"),
    device: str = "cuda",
) -> SettingResult:
    set_deterministic(SEED)
    B, H, L, D = 1, 4, 256, 64
    domain = BoxDomain("K1_FlashAttn_FP16", [(B, H, L, D)] * 3, [torch.float16] * 3, -1.0, 1.0, has_batch_dim=False)
    t0 = time.time()
    ref_fn, opt_fn = _build_k1_triton_flash_attn()
    warm = tuple(x.to(device) for x in domain.sample_uniform(1, torch.Generator().manual_seed(1)))
    with torch.no_grad():
        opt_fn(*warm)
    torch.cuda.synchronize()
    compile_s = time.time() - t0
    return _run_kernel_setting(
        setting_id="K1",
        layer="Kernel Language",
        system="Triton",
        program="FlashAttention",
        input_domain_desc=f"[-1, 1]^{{{B}x{H}x{L}x{D}}} (Q, K, V)",
        opt_config="Online softmax tiling (BLOCK_M=128, BLOCK_N=64), num_warps=4, FP16",
        dtype_name="FP16",
        tolerance=KERNEL_TOLERANCES["K1"],
        ordinary_std=0.25,
        ref_fn=ref_fn,
        opt_fn=opt_fn,
        compile_s=compile_s,
        domain=domain,
        ordinary_n=ordinary_n,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        structured_candidates_fn=lambda dom, g: _structured_attention_candidates(dom, g, causal=False),
        witness_dir=witness_dir,
        device=device,
        notes="Reference: PyTorch eager FP16 matmul with FP32 softmax. Optimized: Triton FlashAttention.",
    )


def run_K2(
    ordinary_n: int = 500,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    witness_dir: str = os.path.join(ROOT, "results", "rq1_1", "witnesses"),
    device: str = "cuda",
) -> SettingResult:
    set_deterministic(SEED)
    strict_fp32()
    B, L, D = 1, 128, 768
    domain = BoxDomain("K2_LayerNorm_FP32", [(B, L, D)], [torch.float32], -1.0, 1.0, has_batch_dim=False)
    t0 = time.time()
    ref_fn, opt_fn = _build_k2_triton_welford_layernorm(D=D, eps=1e-5, device=device)
    warm = tuple(x.to(device) for x in domain.sample_uniform(1, torch.Generator().manual_seed(1)))
    with torch.no_grad():
        opt_fn(*warm)
    torch.cuda.synchronize()
    compile_s = time.time() - t0
    return _run_kernel_setting(
        setting_id="K2",
        layer="Kernel Language",
        system="Triton",
        program="Fused LayerNorm",
        input_domain_desc=f"[-1, 1]^{{{B}x{L}x{D}}}",
        opt_config="Welford parallel row reduction (BLOCK_SIZE=1024), num_warps=8, FP32",
        dtype_name="FP32",
        tolerance=KERNEL_TOLERANCES["K2"],
        ordinary_std=0.25,
        ref_fn=ref_fn,
        opt_fn=opt_fn,
        compile_s=compile_s,
        domain=domain,
        ordinary_n=ordinary_n,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        structured_candidates_fn=_structured_layernorm_candidates,
        witness_dir=witness_dir,
        device=device,
        notes="Strict FP32 (TF32 disabled); eps=1e-5; Welford parallel reduction vs PyTorch F.layer_norm.",
    )


def run_K3(
    ordinary_n: int = 500,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    witness_dir: str = os.path.join(ROOT, "results", "rq1_1", "witnesses"),
    device: str = "cuda",
) -> SettingResult:
    set_deterministic(SEED)
    M, N, K, split_k = 128, 128, 2048, 4
    domain = BoxDomain("K3_GEMM_FP16", [(M, K), (K, N)], [torch.float16, torch.float16], -1.0, 1.0, has_batch_dim=False)
    t0 = time.time()
    ref_fn, opt_fn = _build_k3_tilelang_splitk_gemm(M=M, N=N, K=K, split_k=split_k)
    warm = tuple(x.to(device) for x in domain.sample_uniform(1, torch.Generator().manual_seed(1)))
    with torch.no_grad():
        opt_fn(*warm)
    torch.cuda.synchronize()
    compile_s = time.time() - t0
    return _run_kernel_setting(
        setting_id="K3",
        layer="Kernel Language",
        system="TileLang",
        program="GEMM",
        input_domain_desc=f"[-1, 1]^{{{M}x{K}}} x [-1, 1]^{{{K}x{N}}}",
        opt_config=f"Split-K (K_splits={split_k}) shared-memory tiling, tensor-core MMA, num_stages=3, FP16",
        dtype_name="FP16",
        tolerance=KERNEL_TOLERANCES["K3"],
        ordinary_std=1.0 / math.sqrt(K),
        ref_fn=ref_fn,
        opt_fn=opt_fn,
        compile_s=compile_s,
        domain=domain,
        ordinary_n=ordinary_n,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        structured_candidates_fn=lambda dom, g: _structured_gemm_candidates(dom, g, split_k=split_k),
        witness_dir=witness_dir,
        device=device,
        notes="Ordinary inputs use Xavier scale std=1/sqrt(K) so outputs are O(1); Split-K partial sums reduced across splits.",
    )


def run_K4(
    ordinary_n: int = 500,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    witness_dir: str = os.path.join(ROOT, "results", "rq1_1", "witnesses"),
    device: str = "cuda",
) -> SettingResult:
    set_deterministic(SEED)
    B, H, L, D = 1, 4, 256, 64
    domain = BoxDomain("K4_FlashAttn_BF16", [(B, H, L, D)] * 3, [torch.bfloat16] * 3, -1.0, 1.0, has_batch_dim=False)
    t0 = time.time()
    ref_fn, opt_fn = _build_k4_tilelang_causal_flash_attn(B=B, H=H, L=L, D=D)
    warm = tuple(x.to(device) for x in domain.sample_uniform(1, torch.Generator().manual_seed(1)))
    with torch.no_grad():
        opt_fn(*warm)
    torch.cuda.synchronize()
    compile_s = time.time() - t0
    return _run_kernel_setting(
        setting_id="K4",
        layer="Kernel Language",
        system="TileLang",
        program="FlashAttention",
        input_domain_desc=f"[-1, 1]^{{{B}x{H}x{L}x{D}}} (Q, K, V)",
        opt_config="SRAM pipelining, causal mask fusion, num_stages=4, BF16",
        dtype_name="BF16",
        tolerance=KERNEL_TOLERANCES["K4"],
        ordinary_std=0.25,
        ref_fn=ref_fn,
        opt_fn=opt_fn,
        compile_s=compile_s,
        domain=domain,
        ordinary_n=ordinary_n,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        structured_candidates_fn=lambda dom, g: _structured_attention_candidates(dom, g, causal=True),
        witness_dir=witness_dir,
        device=device,
        notes="Reference: PyTorch eager causal BF16 matmul with FP32 softmax. Optimized: TileLang causal FlashAttention.",
    )


KERNEL_RUNNERS = {
    "K1": run_K1,
    "K2": run_K2,
    "K3": run_K3,
    "K4": run_K4,
}
