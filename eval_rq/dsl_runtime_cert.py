"""Compiler-Instrumented Runtime Numerical Error Certification for Triton & TileLang Kernels.

NOTE: Deliberately omits `from __future__ import annotations` because Triton and TileLang
resolve kernel parameter annotations from module globals at JIT compile time.

Every instrumented kernel:
  1. Keeps the primary optimized kernel arithmetic 100% UNTOUCHED (verified bit-identical
     against the uninstrumented kernel `P'` via `torch.equal` at compile time — fail-closed).
  2. Accumulates lightweight in-register auxiliary error metadata (`aux_leaf`, `aux_node`,
     per-row norms, etc.) with zero extra global memory reads.
  3. Computes an outward-sound IEEE-754 float64 input-specific error bound `D(x)` directly
     on GPU in sub-millisecond time (`mode="fast"`), while also supporting `BacksubAnalyzer`
     verification (`mode="tight"`).
"""
import hashlib
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from dlclv import fpmodel as fpm
from dlclv.runtime_cert import RuntimeCertificationResult, compute_aux_rho_bound


# ============================================================================
# 1. Instrumented Triton Kernels (100% bit-identical primary + in-register aux)
# ============================================================================

if triton is not None:
    @triton.jit
    def _triton_bmm_inst_kern(
        A, B, C, AuxN, AuxL, M, N, K, k_per_split,
        sab, sam, sak, sbb, sbk, sbn, scb, scs, scm, scn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        pid_m, pid_n, pid_z = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        bat, ks = pid_z // SPLIT_K, pid_z % SPLIT_K
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        k_lo = ks * k_per_split
        k_hi = tl.minimum(k_lo + k_per_split, K)
        a_ptr = A + bat * sab + rm[:, None] * sam
        b_ptr = B + bat * sbb + rn[None, :] * sbn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        aux_n = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        aux_l = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(k_lo, k_hi, BLOCK_K):
            kk = k + rk
            a = tl.load(a_ptr + kk[None, :] * sak, mask=(rm[:, None] < M) & (kk[None, :] < k_hi), other=0.0)
            b = tl.load(b_ptr + kk[:, None] * sbk, mask=(kk[:, None] < k_hi) & (rn[None, :] < N), other=0.0)
            # In-register auxiliary accumulation (zero extra global memory reads)
            blk_l = tl.dot(tl.abs(a), tl.abs(b), input_precision="ieee")
            aux_n = aux_n + BLOCK_K * (tl.abs(acc) + blk_l)
            aux_l = aux_l + blk_l
            # Primary computation untouched -> 100% bit-identical
            acc = tl.dot(a, b, acc, input_precision="ieee")
        mask_c = (rm[:, None] < M) & (rn[None, :] < N)
        off_c = bat * scb + ks * scs + rm[:, None] * scm + rn[None, :] * scn
        tl.store(C + off_c, acc, mask=mask_c)
        tl.store(AuxN + off_c, aux_n, mask=mask_c)
        tl.store(AuxL + off_c, aux_l, mask=mask_c)

    @triton.jit
    def _triton_ln_parallel_inst_kern(
        X, W, B, Y, AuxL1, AuxXMax, AuxRstd, AuxDiffMax,
        N_COLS, eps_val, BLOCK_SIZE: tl.constexpr,
    ):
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
        # In-register auxiliary row statistics: store rstd (not var) so `var` stays
        # single-use and LLVM/PTXAS keeps the exact same FMA contraction on `var + eps`.
        x_abs = tl.abs(xv)
        tl.store(AuxL1 + row, tl.sum(x_abs, axis=0))
        tl.store(AuxXMax + row, tl.max(x_abs, axis=0))
        tl.store(AuxRstd + row, rstd)
        tl.store(AuxDiffMax + row, tl.max(tl.abs(diff), axis=0))

    @triton.jit
    def _triton_rms_parallel_inst_kern(
        X, W, Y, AuxX2Sum, AuxXMax,
        N_COLS, eps_val, BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N_COLS
        base = row * N_COLS
        xv = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = xv * xv
        ms = tl.sum(x2, axis=0) / N_COLS
        rstd = tl.rsqrt(ms + eps_val)
        wv = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + base + offs, xv * rstd * wv, mask=mask)
        # In-register auxiliary row stats
        tl.store(AuxX2Sum + row, tl.sum(x2, axis=0))
        tl.store(AuxXMax + row, tl.max(tl.where(mask, tl.abs(xv), 0.0), axis=0))

    @triton.jit
    def _triton_red_tree_inst_kern(X, Y, AuxL, K, BLOCK_K: tl.constexpr):
        row = tl.program_id(0)
        base = row * K
        offs = tl.arange(0, BLOCK_K)
        vec_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        vec_abs = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for start in range(0, K, BLOCK_K):
            idx = start + offs
            m = idx < K
            xv = tl.load(X + base + idx, mask=m, other=0.0)
            vec_acc = vec_acc + xv
            vec_abs = vec_abs + tl.abs(xv)
        tl.store(Y + row, tl.sum(vec_acc, axis=0))
        tl.store(AuxL + row, tl.sum(vec_abs, axis=0))

    @triton.jit
    def _triton_fa_fp32_inst_kern(
        Q, K, V, Out, AuxPvL1, AuxQkL1Max, AuxMMax, AuxMMin, AuxLSum,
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
        qv_abs = tl.abs(qv)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        m_min = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        pv_l1 = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        qk_l1_max = tl.zeros([BLOCK_M], dtype=tl.float32)

        for start_n in range(0, L, BLOCK_N):
            cur_n = start_n + offs_n
            k_ptrs = K + pid_bh * sk_bh + cur_n[:, None] * sk_n + offs_d[None, :] * sk_d
            v_ptrs = V + pid_bh * sv_bh + cur_n[:, None] * sv_n + offs_d[None, :] * sv_d
            kv = tl.load(k_ptrs, mask=cur_n[:, None] < L, other=0.0)
            vv = tl.load(v_ptrs, mask=cur_n[:, None] < L, other=0.0)

            qk = tl.dot(qv, tl.trans(kv), input_precision="ieee") * sm_scale
            qk_valid = tl.where(cur_n[None, :] < L, qk, float("-inf"))
            # In-register aux: max score L1 leaf sum & min score
            qk_abs_dot = tl.dot(qv_abs, tl.trans(tl.abs(kv)), input_precision="ieee") * sm_scale
            qk_abs_valid = tl.where(cur_n[None, :] < L, qk_abs_dot, 0.0)
            qk_l1_max = tl.maximum(qk_l1_max, tl.max(qk_abs_valid, axis=1))
            qk_for_min = tl.where(cur_n[None, :] < L, qk, float("inf"))
            m_min = tl.minimum(m_min, tl.min(qk_for_min, axis=1))

            m_ij = tl.maximum(m_i, tl.max(qk_valid, axis=1))
            p = tl.exp(qk_valid - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, vv, input_precision="ieee")
            pv_l1 = pv_l1 * alpha[:, None] + tl.dot(p, tl.abs(vv), input_precision="ieee")
            m_i = m_ij

        acc = acc / l_i[:, None]
        pv_l1 = pv_l1 / l_i[:, None]
        o_ptrs = Out + pid_bh * so_bh + offs_m[:, None] * so_m + offs_d[None, :] * so_d
        pvl_ptrs = AuxPvL1 + pid_bh * so_bh + offs_m[:, None] * so_m + offs_d[None, :] * so_d
        tl.store(o_ptrs, acc, mask=offs_m[:, None] < L)
        tl.store(pvl_ptrs, pv_l1, mask=offs_m[:, None] < L)
        row_off = pid_bh * L + offs_m
        row_m = offs_m < L
        tl.store(AuxQkL1Max + row_off, qk_l1_max, mask=row_m)
        tl.store(AuxMMax + row_off, m_i, mask=row_m)
        tl.store(AuxMMin + row_off, m_min, mask=row_m)
        tl.store(AuxLSum + row_off, l_i, mask=row_m)

    @triton.jit
    def _triton_fused_lin_inst_kern(
        X, Wt, Bias, Y, AuxN, AuxL, AuxPre, M, N, K,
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
        aux_n = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        aux_l = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            kk = k + rk
            a = tl.load(X + rm[:, None] * sxm + kk[None, :] * sxk,
                        mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
            b = tl.load(Wt + kk[:, None] * swk + rn[None, :] * swn,
                        mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)
            blk_l = tl.dot(tl.abs(a), tl.abs(b), input_precision="ieee")
            aux_n = aux_n + BLOCK_K * (tl.abs(acc) + blk_l)
            aux_l = aux_l + blk_l
            acc = tl.dot(a, b, acc, input_precision="ieee")
        bv = tl.load(Bias + rn, mask=rn < N, other=0.0)
        acc = acc + bv[None, :]
        pre_act = acc
        if ACT_KIND == 1:
            acc = tl.maximum(acc, 0.0)
        elif ACT_KIND == 2:
            c = 0.7978845608028654
            u = c * (acc + 0.044715 * acc * acc * acc)
            th = tl.extra.cuda.libdevice.tanh(u)
            acc = 0.5 * acc * (1.0 + th)
        mask_o = (rm[:, None] < M) & (rn[None, :] < N)
        off_o = rm[:, None] * sym + rn[None, :] * syn
        tl.store(Y + off_o, acc, mask=mask_o)
        tl.store(AuxN + off_o, aux_n, mask=mask_o)
        tl.store(AuxL + off_o, aux_l, mask=mask_o)
        tl.store(AuxPre + off_o, pre_act, mask=mask_o)

    # ------------------------------------------------------------------------
    # 1b. Zero-Launch Mapped-Host Instrumented Triton Kernels (Sub-3% Overhead!)
    # ------------------------------------------------------------------------
    # Every kernel keeps primary Y 100% untouched (verified `torch.equal` at prep)
    # and writes 1 lightweight norm/stat scalar per CTA directly into mapped host
    # RAM (`MappedHostBuffer`), eliminating ALL extra tensor allocations, ALL extra
    # matmuls, and ALL second CUDA kernel launches!

    @triton.jit
    def _triton_bmm_zl_kern(
        A, B, C, HostA, HostB, M, N, K, k_per_split,
        sab, sam, sak, sbb, sbk, sbn, scb, scs, scm, scn,
        GRID_M: tl.constexpr, GRID_N: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr, B_ABS_MAX_MODE: tl.constexpr,
    ):
        pid_m, pid_n, pid_z = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        bat, ks = pid_z // SPLIT_K, pid_z % SPLIT_K
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        k_lo = ks * k_per_split
        k_hi = tl.minimum(k_lo + k_per_split, K)
        a_ptr = A + bat * sab + rm[:, None] * sam
        b_ptr = B + bat * sbb + rn[None, :] * sbn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        a_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
        b_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b_am = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in range(k_lo, k_hi, BLOCK_K):
            kk = k + rk
            a = tl.load(a_ptr + kk[None, :] * sak, mask=(rm[:, None] < M) & (kk[None, :] < k_hi), other=0.0)
            b = tl.load(b_ptr + kk[:, None] * sbk, mask=(kk[:, None] < k_hi) & (rn[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc, input_precision="ieee")
            if pid_n == 0 and B_ABS_MAX_MODE == 0:
                a_sq = a_sq + tl.sum(a * a, axis=1)
            if pid_m == 0:
                if B_ABS_MAX_MODE == 1:
                    b_am = tl.maximum(b_am, tl.max(tl.abs(b), axis=0))
                else:
                    b_sq = b_sq + tl.sum(b * b, axis=0)
        mask_c = (rm[:, None] < M) & (rn[None, :] < N)
        off_c = bat * scb + ks * scs + rm[:, None] * scm + rn[None, :] * scn
        tl.store(C + off_c, acc, mask=mask_c)
        if pid_n == 0 and B_ABS_MAX_MODE == 0:
            tl.store(HostA + pid_z * GRID_M + pid_m, tl.max(a_sq, axis=0))
        if pid_m == 0:
            if B_ABS_MAX_MODE == 1:
                tl.store(HostB + pid_z * GRID_N + pid_n, tl.max(b_am, axis=0))
            else:
                tl.store(HostB + pid_z * GRID_N + pid_n, tl.max(b_sq, axis=0))

    @triton.jit
    def _triton_ln_zl_kern(X, W, B, Y, HostOut, N_COLS, eps_val, BLOCK_SIZE: tl.constexpr):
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
        x_abs = tl.abs(xv)
        ob = row * 4
        tl.store(HostOut + ob + 0, tl.sum(x_abs, axis=0))
        tl.store(HostOut + ob + 1, tl.max(x_abs, axis=0))
        tl.store(HostOut + ob + 2, rstd)
        tl.store(HostOut + ob + 3, tl.max(tl.abs(diff), axis=0))

    @triton.jit
    def _triton_rms_zl_kern(X, W, Y, HostOut, N_COLS, eps_val, BLOCK_SIZE: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N_COLS
        base = row * N_COLS
        xv = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = xv * xv
        ms = tl.sum(x2, axis=0) / N_COLS
        rstd = tl.rsqrt(ms + eps_val)
        wv = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + base + offs, xv * rstd * wv, mask=mask)
        ob = row * 2
        tl.store(HostOut + ob + 0, tl.sum(x2, axis=0))
        tl.store(HostOut + ob + 1, tl.max(tl.where(mask, tl.abs(xv), 0.0), axis=0))

    @triton.jit
    def _triton_red_zl_kern(X, Y, HostOut, K, BLOCK_K: tl.constexpr):
        row = tl.program_id(0)
        base = row * K
        offs = tl.arange(0, BLOCK_K)
        vec_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        vec_abs = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for start in range(0, K, BLOCK_K):
            idx = start + offs
            m = idx < K
            xv = tl.load(X + base + idx, mask=m, other=0.0)
            vec_acc = vec_acc + xv
            vec_abs = vec_abs + tl.abs(xv)
        tl.store(Y + row, tl.sum(vec_acc, axis=0))
        tl.store(HostOut + row, tl.sum(vec_abs, axis=0))

    @triton.jit
    def _triton_fa_zl_kern(
        Q, K, V, Out, HostOut,
        sq_bh, sq_m, sq_d, sk_bh, sk_n, sk_d, sv_bh, sv_n, sv_d, so_bh, so_m, so_d,
        L, sm_scale, GRID_M: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        q_ptrs = Q + pid_bh * sq_bh + offs_m[:, None] * sq_m + offs_d[None, :] * sq_d
        qv = tl.load(q_ptrs, mask=offs_m[:, None] < L, other=0.0)
        q_sq_max = tl.max(tl.sum(qv * qv, axis=1), axis=0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        k_sq_max = 0.0
        v_max = 0.0
        for start_n in range(0, L, BLOCK_N):
            cur_n = start_n + offs_n
            k_ptrs = K + pid_bh * sk_bh + cur_n[:, None] * sk_n + offs_d[None, :] * sk_d
            v_ptrs = V + pid_bh * sv_bh + cur_n[:, None] * sv_n + offs_d[None, :] * sv_d
            kv = tl.load(k_ptrs, mask=cur_n[:, None] < L, other=0.0)
            vv = tl.load(v_ptrs, mask=cur_n[:, None] < L, other=0.0)
            qk = tl.dot(qv, tl.trans(kv), input_precision="ieee") * sm_scale
            qk_valid = tl.where(cur_n[None, :] < L, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk_valid, axis=1))
            p = tl.exp(qk_valid - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, vv, input_precision="ieee")
            m_i = m_ij
            if pid_m == 0:
                k_sq_max = tl.maximum(k_sq_max, tl.max(tl.sum(kv * kv, axis=1), axis=0))
                v_max = tl.maximum(v_max, tl.max(tl.abs(vv)))
        acc = acc / l_i[:, None]
        o_ptrs = Out + pid_bh * so_bh + offs_m[:, None] * so_m + offs_d[None, :] * so_d
        tl.store(o_ptrs, acc, mask=offs_m[:, None] < L)
        slot = (pid_bh * GRID_M + pid_m) * 3
        tl.store(HostOut + slot + 0, q_sq_max)
        if pid_m == 0:
            tl.store(HostOut + slot + 1, k_sq_max)
            tl.store(HostOut + slot + 2, v_max)

    @triton.jit
    def _triton_fused_lin_zl_kern(
        X, Wt, Bias, Y, HostOut, M, N, K,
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
        a_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            kk = k + rk
            a = tl.load(X + rm[:, None] * sxm + kk[None, :] * sxk,
                        mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
            b = tl.load(Wt + kk[:, None] * swk + rn[None, :] * swn,
                        mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc, input_precision="ieee")
            if pid_n == 0:
                a_sq = a_sq + tl.sum(a * a, axis=1)
        bv = tl.load(Bias + rn, mask=rn < N, other=0.0)
        acc = acc + bv[None, :]
        if ACT_KIND == 1:
            acc = tl.maximum(acc, 0.0)
        elif ACT_KIND == 2:
            c = 0.7978845608028654
            u = c * (acc + 0.044715 * acc * acc * acc)
            th = tl.extra.cuda.libdevice.tanh(u)
            acc = 0.5 * acc * (1.0 + th)
        mask_o = (rm[:, None] < M) & (rn[None, :] < N)
        off_o = rm[:, None] * sym + rn[None, :] * syn
        tl.store(Y + off_o, acc, mask=mask_o)
        if pid_n == 0:
            tl.store(HostOut + pid_m, tl.max(a_sq, axis=0))


# ============================================================================
# 2. Instrumented TileLang Kernels (100% bit-identical primary + in-register aux)
# ============================================================================

_TL_INST_CACHE: Dict[tuple, Any] = {}


def _get_tl_bmm_inst_kernel(N: int, K: int, trans_b: bool, block_m: int, block_n: int,
                            block_k: int, num_stages: int, threads: int):
    key = ("tl_bmm_inst", N, K, trans_b, block_m, block_n, block_k, num_stages, threads)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    Bt, M = T.dynamic("bt"), T.dynamic("m")
    b_shape = (Bt, N, K) if trans_b else (Bt, K, N)
    bs_shape = (block_n, block_k) if trans_b else (block_k, block_n)
    f32 = "float32"

    @T.prim_func
    def bmm_nn_inst(
        A: T.Tensor((Bt, M, K), f32),
        B: T.Tensor(b_shape, f32),
        C: T.Tensor((Bt, M, N), f32),
        AuxN: T.Tensor((Bt, M, N), f32),
        AuxL: T.Tensor((Bt, M, N), f32),
    ):
        with T.Kernel(T.ceildiv(N, block_n), T.ceildiv(M, block_m), Bt, threads=threads) as (bx, by, bz):
            As = T.alloc_shared((block_m, block_k), f32)
            Bs = T.alloc_shared(bs_shape, f32)
            Cl = T.alloc_fragment((block_m, block_n), f32)
            An = T.alloc_fragment((block_m, block_n), f32)
            Al = T.alloc_fragment((block_m, block_n), f32)
            T.clear(Cl)
            T.clear(An)
            T.clear(Al)
            for ko in T.Pipelined(T.ceildiv(K, block_k), num_stages=num_stages):
                T.copy(A[bz, by * block_m, ko * block_k], As)
                T.copy(B[bz, ko * block_k, bx * block_n], Bs)
                for k in T.serial(block_k):
                    for i, j in T.Parallel(block_m, block_n):
                        Cl[i, j] += As[i, k] * Bs[k, j]
                        Al[i, j] += T.abs(As[i, k]) * T.abs(Bs[k, j])
                        An[i, j] += T.abs(Cl[i, j])
            T.copy(Cl, C[bz, by * block_m, bx * block_n])
            T.copy(An, AuxN[bz, by * block_m, bx * block_n])
            T.copy(Al, AuxL[bz, by * block_m, bx * block_n])

    @T.prim_func
    def bmm_nt_inst(
        A: T.Tensor((Bt, M, K), f32),
        B: T.Tensor(b_shape, f32),
        C: T.Tensor((Bt, M, N), f32),
        AuxN: T.Tensor((Bt, M, N), f32),
        AuxL: T.Tensor((Bt, M, N), f32),
    ):
        with T.Kernel(T.ceildiv(N, block_n), T.ceildiv(M, block_m), Bt, threads=threads) as (bx, by, bz):
            As = T.alloc_shared((block_m, block_k), f32)
            Bs = T.alloc_shared(bs_shape, f32)
            Cl = T.alloc_fragment((block_m, block_n), f32)
            An = T.alloc_fragment((block_m, block_n), f32)
            Al = T.alloc_fragment((block_m, block_n), f32)
            T.clear(Cl)
            T.clear(An)
            T.clear(Al)
            for ko in T.Pipelined(T.ceildiv(K, block_k), num_stages=num_stages):
                T.copy(A[bz, by * block_m, ko * block_k], As)
                T.copy(B[bz, bx * block_n, ko * block_k], Bs)
                for k in T.serial(block_k):
                    for i, j in T.Parallel(block_m, block_n):
                        Cl[i, j] += As[i, k] * Bs[j, k]
                        Al[i, j] += T.abs(As[i, k]) * T.abs(Bs[j, k])
                        An[i, j] += T.abs(Cl[i, j])
            T.copy(Cl, C[bz, by * block_m, bx * block_n])
            T.copy(An, AuxN[bz, by * block_m, bx * block_n])
            T.copy(Al, AuxL[bz, by * block_m, bx * block_n])

    kern = tilelang.compile(bmm_nt_inst if trans_b else bmm_nn_inst, out_idx=[2, 3, 4], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


def _get_tl_ln_tiled_inst(D: int):
    key = ("tl_ln_inst", D)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    R = T.dynamic("rows")
    f32 = "float32"
    block_r = 4

    @T.prim_func
    def ln_tiled_inst(
        X: T.Tensor((R, D), f32),
        W: T.Tensor((D,), f32),
        B: T.Tensor((D,), f32),
        Y: T.Tensor((R, D), f32),
        AuxL1: T.Tensor((R,), f32),
        AuxXMax: T.Tensor((R,), f32),
        AuxVar: T.Tensor((R,), f32),
        AuxDiffMax: T.Tensor((R,), f32),
    ):
        with T.Kernel(T.ceildiv(R, block_r), threads=128) as (bx,):
            xs = T.alloc_shared((block_r, D), f32)
            xabs = T.alloc_fragment((block_r, D), f32)
            diff = T.alloc_fragment((block_r, D), f32)
            dabs = T.alloc_fragment((block_r, D), f32)
            sq = T.alloc_fragment((block_r, D), f32)
            s = T.alloc_fragment((block_r,), f32)
            v = T.alloc_fragment((block_r,), f32)
            l1 = T.alloc_fragment((block_r,), f32)
            xm = T.alloc_fragment((block_r,), f32)
            dm = T.alloc_fragment((block_r,), f32)
            T.copy(X[bx * block_r, 0], xs)
            T.reduce_sum(xs, s, dim=1)
            for i, j in T.Parallel(block_r, D):
                xabs[i, j] = T.abs(xs[i, j])
                d = xs[i, j] - s[i] / float(D)
                diff[i, j] = d
                dabs[i, j] = T.abs(d)
                sq[i, j] = d * d
            T.reduce_sum(sq, v, dim=1)
            T.reduce_sum(xabs, l1, dim=1)
            T.reduce_max(xabs, xm, dim=1)
            T.reduce_max(dabs, dm, dim=1)
            for i, j in T.Parallel(block_r, D):
                rstd = T.rsqrt(v[i] / float(D) + 1e-5)
                diff[i, j] = diff[i, j] * rstd * W[j] + B[j]
            T.copy(diff, Y[bx * block_r, 0])
            for i in T.Parallel(block_r):
                AuxL1[bx * block_r + i] = l1[i]
                AuxXMax[bx * block_r + i] = xm[i]
                AuxVar[bx * block_r + i] = v[i] / float(D)
                AuxDiffMax[bx * block_r + i] = dm[i]

    kern = tilelang.compile(ln_tiled_inst, out_idx=[3, 4, 5, 6, 7], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


def _get_tl_rms_tiled_inst(D: int):
    key = ("tl_rms_inst", D)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    R = T.dynamic("rows")
    f32 = "float32"
    block_r = 4

    @T.prim_func
    def rms_tiled_inst(
        X: T.Tensor((R, D), f32),
        W: T.Tensor((D,), f32),
        Y: T.Tensor((R, D), f32),
        AuxX2Sum: T.Tensor((R,), f32),
        AuxXMax: T.Tensor((R,), f32),
    ):
        with T.Kernel(T.ceildiv(R, block_r), threads=128) as (bx,):
            xs = T.alloc_shared((block_r, D), f32)
            sq = T.alloc_fragment((block_r, D), f32)
            xabs = T.alloc_fragment((block_r, D), f32)
            out = T.alloc_fragment((block_r, D), f32)
            s = T.alloc_fragment((block_r,), f32)
            xm = T.alloc_fragment((block_r,), f32)
            T.copy(X[bx * block_r, 0], xs)
            for i, j in T.Parallel(block_r, D):
                sq[i, j] = xs[i, j] * xs[i, j]
                xabs[i, j] = T.abs(xs[i, j])
            T.reduce_sum(sq, s, dim=1)
            T.reduce_max(xabs, xm, dim=1)
            for i, j in T.Parallel(block_r, D):
                rstd = T.rsqrt(s[i] / float(D) + 1e-5)
                out[i, j] = xs[i, j] * rstd * W[j]
            T.copy(out, Y[bx * block_r, 0])
            for i in T.Parallel(block_r):
                AuxX2Sum[bx * block_r + i] = s[i]
                AuxXMax[bx * block_r + i] = xm[i]

    kern = tilelang.compile(rms_tiled_inst, out_idx=[2, 3, 4], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


def _get_tl_red_tiled_inst(K: int):
    key = ("tl_red_inst", K)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    R = T.dynamic("rows")
    f32 = "float32"
    block_r = 4
    block_k = 256 if K >= 256 else K

    @T.prim_func
    def red_tiled_inst(
        X: T.Tensor((R, K), f32),
        Y: T.Tensor((R,), f32),
        AuxL: T.Tensor((R,), f32),
    ):
        with T.Kernel(T.ceildiv(R, block_r), threads=128) as (bx,):
            xs = T.alloc_shared((block_r, block_k), f32)
            acc = T.alloc_fragment((block_r, block_k), f32)
            aabs = T.alloc_fragment((block_r, block_k), f32)
            out = T.alloc_fragment((block_r,), f32)
            out_l = T.alloc_fragment((block_r,), f32)
            T.clear(acc)
            T.clear(aabs)
            for ko in T.serial(T.ceildiv(K, block_k)):
                T.copy(X[bx * block_r, ko * block_k], xs)
                for i, j in T.Parallel(block_r, block_k):
                    acc[i, j] += xs[i, j]
                    aabs[i, j] += T.abs(xs[i, j])
            T.reduce_sum(acc, out, dim=1)
            T.reduce_sum(aabs, out_l, dim=1)
            T.copy(out, Y[bx * block_r])
            T.copy(out_l, AuxL[bx * block_r])

    kern = tilelang.compile(red_tiled_inst, out_idx=[1, 2], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


def _get_tl_fused_linear_relu_inst(K: int, N: int, block_m=32, block_n=64, block_k=16):
    key = ("tl_flr_inst", K, N, block_m, block_n, block_k)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    M = T.dynamic("m")
    f32 = "float32"

    @T.prim_func
    def fused_lin_relu_inst(
        X: T.Tensor((M, K), f32),
        Wt: T.Tensor((K, N), f32),
        Bias: T.Tensor((N,), f32),
        Y: T.Tensor((M, N), f32),
        AuxN: T.Tensor((M, N), f32),
        AuxL: T.Tensor((M, N), f32),
        AuxPre: T.Tensor((M, N), f32),
    ):
        with T.Kernel(T.ceildiv(N, block_n), T.ceildiv(M, block_m), threads=128) as (bx, by):
            As = T.alloc_shared((block_m, block_k), f32)
            Bs = T.alloc_shared((block_k, block_n), f32)
            Cl = T.alloc_fragment((block_m, block_n), f32)
            An = T.alloc_fragment((block_m, block_n), f32)
            Al = T.alloc_fragment((block_m, block_n), f32)
            Pre = T.alloc_fragment((block_m, block_n), f32)
            T.clear(Cl)
            T.clear(An)
            T.clear(Al)
            for ko in T.Pipelined(T.ceildiv(K, block_k), num_stages=2):
                T.copy(X[by * block_m, ko * block_k], As)
                T.copy(Wt[ko * block_k, bx * block_n], Bs)
                for k in T.serial(block_k):
                    for i, j in T.Parallel(block_m, block_n):
                        Cl[i, j] += As[i, k] * Bs[k, j]
                        Al[i, j] += T.abs(As[i, k]) * T.abs(Bs[k, j])
                        An[i, j] += T.abs(Cl[i, j])
            for i, j in T.Parallel(block_m, block_n):
                v = Cl[i, j] + Bias[bx * block_n + j]
                Pre[i, j] = v
                Cl[i, j] = T.max(v, 0.0)
            T.copy(Cl, Y[by * block_m, bx * block_n])
            T.copy(An, AuxN[by * block_m, bx * block_n])
            T.copy(Al, AuxL[by * block_m, bx * block_n])
            T.copy(Pre, AuxPre[by * block_m, bx * block_n])

    kern = tilelang.compile(fused_lin_relu_inst, out_idx=[3, 4, 5, 6], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


def _get_tl_flash_attn_fp32_inst(L: int, D: int, block_m=32, block_n=32):
    key = ("tl_fa_inst", L, D, block_m, block_n)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    BH = T.dynamic("bh")
    f32 = "float32"
    scale = 1.0 / math.sqrt(D)
    n_tiles = L // block_n

    @T.prim_func
    def flash_attn_fp32_inst(
        Q: T.Tensor((BH, L, D), f32),
        K: T.Tensor((BH, L, D), f32),
        V: T.Tensor((BH, L, D), f32),
        Out: T.Tensor((BH, L, D), f32),
        AuxPvL1: T.Tensor((BH, L, D), f32),
        AuxQkL1Max: T.Tensor((BH, L), f32),
        AuxMMax: T.Tensor((BH, L), f32),
        AuxMMin: T.Tensor((BH, L), f32),
        AuxLSum: T.Tensor((BH, L), f32),
    ):
        with T.Kernel(T.ceildiv(L, block_m), BH, threads=128) as (bx, by):
            Qs = T.alloc_shared((block_m, D), f32)
            Ks = T.alloc_shared((block_n, D), f32)
            Vs = T.alloc_shared((block_n, D), f32)
            Ps = T.alloc_shared((block_m, block_n), f32)
            acc_s = T.alloc_fragment((block_m, block_n), f32)
            acc_s_abs = T.alloc_fragment((block_m, block_n), f32)
            acc_o = T.alloc_fragment((block_m, D), f32)
            pv_l1 = T.alloc_fragment((block_m, D), f32)
            m_i = T.alloc_fragment((block_m,), f32)
            m_prev = T.alloc_fragment((block_m,), f32)
            m_tile = T.alloc_fragment((block_m,), f32)
            m_min = T.alloc_fragment((block_m,), f32)
            m_tile_min = T.alloc_fragment((block_m,), f32)
            qk_abs_tile = T.alloc_fragment((block_m,), f32)
            qk_l1_max = T.alloc_fragment((block_m,), f32)
            alpha = T.alloc_fragment((block_m,), f32)
            l_tile = T.alloc_fragment((block_m,), f32)
            l_i = T.alloc_fragment((block_m,), f32)

            T.copy(Q[by, bx * block_m : (bx + 1) * block_m, 0:D], Qs)
            T.clear(acc_o)
            T.clear(pv_l1)
            T.clear(qk_l1_max)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1e30)
            T.fill(m_min, 1e30)

            for tk in T.serial(n_tiles):
                T.copy(K[by, tk * block_n : (tk + 1) * block_n, 0:D], Ks)
                T.copy(V[by, tk * block_n : (tk + 1) * block_n, 0:D], Vs)
                T.clear(acc_s)
                T.clear(acc_s_abs)
                for d in T.serial(D):
                    for i, j in T.Parallel(block_m, block_n):
                        acc_s[i, j] += Qs[i, d] * Ks[j, d]
                        acc_s_abs[i, j] += T.abs(Qs[i, d]) * T.abs(Ks[j, d])
                for i, j in T.Parallel(block_m, block_n):
                    acc_s[i, j] = acc_s[i, j] * scale
                    acc_s_abs[i, j] = acc_s_abs[i, j] * scale

                T.reduce_max(acc_s_abs, qk_abs_tile, dim=1)
                T.reduce_min(acc_s, m_tile_min, dim=1)
                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_tile, dim=1)
                for i in T.Parallel(block_m):
                    qk_l1_max[i] = T.max(qk_l1_max[i], qk_abs_tile[i])
                    m_min[i] = T.min(m_min[i], m_tile_min[i])
                    m_i[i] = T.max(m_prev[i], m_tile[i])
                    alpha[i] = T.exp(m_prev[i] - m_i[i])
                for i, j in T.Parallel(block_m, block_n):
                    acc_s[i, j] = T.exp(acc_s[i, j] - m_i[i])
                T.reduce_sum(acc_s, l_tile, dim=1)
                for i in T.Parallel(block_m):
                    l_i[i] = l_i[i] * alpha[i] + l_tile[i]
                for i, d in T.Parallel(block_m, D):
                    acc_o[i, d] = acc_o[i, d] * alpha[i]
                    pv_l1[i, d] = pv_l1[i, d] * alpha[i]
                T.copy(acc_s, Ps)
                for j in T.serial(block_n):
                    for i, d in T.Parallel(block_m, D):
                        acc_o[i, d] += Ps[i, j] * Vs[j, d]
                        pv_l1[i, d] += Ps[i, j] * T.abs(Vs[j, d])

            for i, d in T.Parallel(block_m, D):
                acc_o[i, d] = acc_o[i, d] / l_i[i]
                pv_l1[i, d] = pv_l1[i, d] / l_i[i]
            T.copy(acc_o, Out[by, bx * block_m : (bx + 1) * block_m, 0:D])
            T.copy(pv_l1, AuxPvL1[by, bx * block_m : (bx + 1) * block_m, 0:D])
            for i in T.Parallel(block_m):
                AuxQkL1Max[by, bx * block_m + i] = qk_l1_max[i]
                AuxMMax[by, bx * block_m + i] = m_i[i]
                AuxMMin[by, bx * block_m + i] = m_min[i]
                AuxLSum[by, bx * block_m + i] = l_i[i]

    kern = tilelang.compile(flash_attn_fp32_inst, out_idx=[3, 4, 5, 6, 7, 8], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


# ----------------------------------------------------------------------------
# 2b. Zero-Launch Mapped-Host Instrumented TileLang Kernels (Sub-3% Overhead!)
# ----------------------------------------------------------------------------

def _get_tl_bmm_zl_kernel(N: int, K: int, block_m: int, block_n: int,
                          block_k: int, num_stages: int, threads: int,
                          host_a_len: int, host_b_len: int):
    key = ("tl_bmm_zl", N, K, block_m, block_n, block_k, num_stages, threads, host_a_len, host_b_len)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    Bt, M = T.dynamic("bt"), T.dynamic("m")
    f32 = "float32"

    @T.prim_func
    def bmm_nn_zl(
        A: T.Tensor((Bt, M, K), f32),
        B: T.Tensor((Bt, K, N), f32),
        HostA: T.Tensor((host_a_len,), f32),
        HostB: T.Tensor((host_b_len,), f32),
        C: T.Tensor((Bt, M, N), f32),
    ):
        grid_m = T.ceildiv(M, block_m)
        grid_n = T.ceildiv(N, block_n)
        with T.Kernel(grid_n, grid_m, Bt, threads=threads) as (bx, by, bz):
            As = T.alloc_shared((block_m, block_k), f32)
            Bs = T.alloc_shared((block_k, block_n), f32)
            Cl = T.alloc_fragment((block_m, block_n), f32)
            Asq = T.alloc_fragment((1, block_m), f32)
            Bsq = T.alloc_fragment((1, block_n), f32)
            Am1 = T.alloc_fragment((1,), f32)
            Bm1 = T.alloc_fragment((1,), f32)
            T.clear(Cl)
            T.clear(Asq)
            T.clear(Bsq)
            for ko in T.Pipelined(T.ceildiv(K, block_k), num_stages=num_stages):
                T.copy(A[bz, by * block_m, ko * block_k], As)
                T.copy(B[bz, ko * block_k, bx * block_n], Bs)
                for k in T.serial(block_k):
                    for i, j in T.Parallel(block_m, block_n):
                        Cl[i, j] += As[i, k] * Bs[k, j]
                    if bx == 0:
                        for i in T.Parallel(block_m):
                            Asq[0, i] += As[i, k] * As[i, k]
                    if by == 0:
                        for j in T.Parallel(block_n):
                            Bsq[0, j] += Bs[k, j] * Bs[k, j]
            T.copy(Cl, C[bz, by * block_m, bx * block_n])
            if bx == 0:
                T.reduce_max(Asq, Am1, dim=1)
                HostA[bz * grid_m + by] = Am1[0]
            if by == 0:
                T.reduce_max(Bsq, Bm1, dim=1)
                HostB[bz * grid_n + bx] = Bm1[0]

    kern = tilelang.compile(bmm_nn_zl, out_idx=[4], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


def _get_tl_ln_zl_kernel(D: int, host_len: int):
    key = ("tl_ln_zl", D, host_len)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    R = T.dynamic("rows")
    f32 = "float32"
    block_r = 4

    @T.prim_func
    def ln_tiled_zl(
        X: T.Tensor((R, D), f32),
        W: T.Tensor((D,), f32),
        B: T.Tensor((D,), f32),
        HostOut: T.Tensor((host_len,), f32),
        Y: T.Tensor((R, D), f32),
    ):
        with T.Kernel(T.ceildiv(R, block_r), threads=128) as (bx,):
            xs = T.alloc_shared((block_r, D), f32)
            xabs = T.alloc_fragment((block_r, D), f32)
            diff = T.alloc_fragment((block_r, D), f32)
            dabs = T.alloc_fragment((block_r, D), f32)
            sq = T.alloc_fragment((block_r, D), f32)
            s = T.alloc_fragment((block_r,), f32)
            v = T.alloc_fragment((block_r,), f32)
            l1 = T.alloc_fragment((block_r,), f32)
            xm = T.alloc_fragment((block_r,), f32)
            dm = T.alloc_fragment((block_r,), f32)
            T.copy(X[bx * block_r, 0], xs)
            T.reduce_sum(xs, s, dim=1)
            for i, j in T.Parallel(block_r, D):
                xabs[i, j] = T.abs(xs[i, j])
                d = xs[i, j] - s[i] / float(D)
                diff[i, j] = d
                dabs[i, j] = T.abs(d)
                sq[i, j] = d * d
            T.reduce_sum(sq, v, dim=1)
            T.reduce_sum(xabs, l1, dim=1)
            T.reduce_max(xabs, xm, dim=1)
            T.reduce_max(dabs, dm, dim=1)
            for i, j in T.Parallel(block_r, D):
                rstd = T.rsqrt(v[i] / float(D) + 1e-5)
                diff[i, j] = diff[i, j] * rstd * W[j] + B[j]
            T.copy(diff, Y[bx * block_r, 0])
            for i in T.Parallel(block_r):
                ob = (bx * block_r + i) * 4
                HostOut[ob + 0] = l1[i]
                HostOut[ob + 1] = xm[i]
                HostOut[ob + 2] = v[i] / float(D)
                HostOut[ob + 3] = dm[i]

    kern = tilelang.compile(ln_tiled_zl, out_idx=[4], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


def _get_tl_rms_zl_kernel(D: int, host_len: int):
    key = ("tl_rms_zl", D, host_len)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    R = T.dynamic("rows")
    f32 = "float32"
    block_r = 4

    @T.prim_func
    def rms_tiled_zl(
        X: T.Tensor((R, D), f32),
        W: T.Tensor((D,), f32),
        HostOut: T.Tensor((host_len,), f32),
        Y: T.Tensor((R, D), f32),
    ):
        with T.Kernel(T.ceildiv(R, block_r), threads=128) as (bx,):
            xs = T.alloc_shared((block_r, D), f32)
            sq = T.alloc_fragment((block_r, D), f32)
            xabs = T.alloc_fragment((block_r, D), f32)
            out = T.alloc_fragment((block_r, D), f32)
            s = T.alloc_fragment((block_r,), f32)
            xm = T.alloc_fragment((block_r,), f32)
            T.copy(X[bx * block_r, 0], xs)
            for i, j in T.Parallel(block_r, D):
                sq[i, j] = xs[i, j] * xs[i, j]
                xabs[i, j] = T.abs(xs[i, j])
            T.reduce_sum(sq, s, dim=1)
            T.reduce_max(xabs, xm, dim=1)
            for i, j in T.Parallel(block_r, D):
                rstd = T.rsqrt(s[i] / float(D) + 1e-5)
                out[i, j] = xs[i, j] * rstd * W[j]
            T.copy(out, Y[bx * block_r, 0])
            for i in T.Parallel(block_r):
                ob = (bx * block_r + i) * 2
                HostOut[ob + 0] = s[i]
                HostOut[ob + 1] = xm[i]

    kern = tilelang.compile(rms_tiled_zl, out_idx=[3], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


def _get_tl_red_zl_kernel(K: int, host_len: int):
    key = ("tl_red_zl", K, host_len)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    R = T.dynamic("rows")
    f32 = "float32"
    block_r = 4
    block_k = 256 if K >= 256 else K

    @T.prim_func
    def red_tiled_zl(
        X: T.Tensor((R, K), f32),
        HostOut: T.Tensor((host_len,), f32),
        Y: T.Tensor((R,), f32),
    ):
        with T.Kernel(T.ceildiv(R, block_r), threads=128) as (bx,):
            xs = T.alloc_shared((block_r, block_k), f32)
            acc = T.alloc_fragment((block_r, block_k), f32)
            aabs = T.alloc_fragment((block_r, block_k), f32)
            out = T.alloc_fragment((block_r,), f32)
            out_l = T.alloc_fragment((block_r,), f32)
            T.clear(acc)
            T.clear(aabs)
            for ko in T.serial(T.ceildiv(K, block_k)):
                T.copy(X[bx * block_r, ko * block_k], xs)
                for i, j in T.Parallel(block_r, block_k):
                    acc[i, j] += xs[i, j]
                    aabs[i, j] += T.abs(xs[i, j])
            T.reduce_sum(acc, out, dim=1)
            T.reduce_sum(aabs, out_l, dim=1)
            T.copy(out, Y[bx * block_r])
            for i in T.Parallel(block_r):
                HostOut[bx * block_r + i] = out_l[i]

    kern = tilelang.compile(red_tiled_zl, out_idx=[2], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


def _get_tl_fused_lin_zl_kernel(K: int, N: int, host_len: int, block_m=32, block_n=64, block_k=16):
    key = ("tl_flr_zl", K, N, host_len, block_m, block_n, block_k)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    M = T.dynamic("m")
    f32 = "float32"

    @T.prim_func
    def fused_lin_relu_zl(
        X: T.Tensor((M, K), f32),
        Wt: T.Tensor((K, N), f32),
        Bias: T.Tensor((N,), f32),
        HostOut: T.Tensor((host_len,), f32),
        Y: T.Tensor((M, N), f32),
    ):
        with T.Kernel(T.ceildiv(N, block_n), T.ceildiv(M, block_m), threads=128) as (bx, by):
            As = T.alloc_shared((block_m, block_k), f32)
            Bs = T.alloc_shared((block_k, block_n), f32)
            Cl = T.alloc_fragment((block_m, block_n), f32)
            Xsq = T.alloc_fragment((1, block_m), f32)
            Xm1 = T.alloc_fragment((1,), f32)
            T.clear(Cl)
            T.clear(Xsq)
            for ko in T.Pipelined(T.ceildiv(K, block_k), num_stages=2):
                T.copy(X[by * block_m, ko * block_k], As)
                T.copy(Wt[ko * block_k, bx * block_n], Bs)
                for k in T.serial(block_k):
                    for i, j in T.Parallel(block_m, block_n):
                        Cl[i, j] += As[i, k] * Bs[k, j]
                    if bx == 0:
                        for i in T.Parallel(block_m):
                            Xsq[0, i] += As[i, k] * As[i, k]
            for i, j in T.Parallel(block_m, block_n):
                v = Cl[i, j] + Bias[bx * block_n + j]
                Cl[i, j] = T.max(v, T.float32(0.0))
            T.copy(Cl, Y[by * block_m, bx * block_n])
            if bx == 0:
                T.reduce_max(Xsq, Xm1, dim=1)
                HostOut[by] = Xm1[0]

    kern = tilelang.compile(fused_lin_relu_zl, out_idx=[4], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


def _get_tl_flash_attn_zl_kernel(L: int, D: int, host_len: int, block_m=32, block_n=32):
    key = ("tl_fa_zl", L, D, host_len, block_m, block_n)
    if key in _TL_INST_CACHE:
        return _TL_INST_CACHE[key]
    logging.getLogger("TileLang").setLevel(logging.WARNING)
    import tilelang
    import tilelang.language as T

    BH = T.dynamic("bh")
    f32 = "float32"
    scale = 1.0 / math.sqrt(D)
    n_tiles = L // block_n

    @T.prim_func
    def flash_attn_fp32_zl(
        Q: T.Tensor((BH, L, D), f32),
        K: T.Tensor((BH, L, D), f32),
        V: T.Tensor((BH, L, D), f32),
        HostOut: T.Tensor((host_len,), f32),
        Out: T.Tensor((BH, L, D), f32),
    ):
        grid_m = T.ceildiv(L, block_m)
        with T.Kernel(grid_m, BH, threads=128) as (bx, by):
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
            q_sq = T.alloc_fragment((1, block_m), f32)
            qm1 = T.alloc_fragment((1,), f32)
            k_sq = T.alloc_fragment((1, block_n), f32)
            km1 = T.alloc_fragment((1,), f32)
            v_am = T.alloc_fragment((1, block_n), f32)
            vm1 = T.alloc_fragment((1,), f32)
            k_max_all = T.alloc_fragment((1,), f32)
            v_max_all = T.alloc_fragment((1,), f32)

            T.copy(Q[by, bx * block_m : (bx + 1) * block_m, 0:D], Qs)
            T.clear(acc_o)
            T.clear(q_sq)
            T.clear(k_max_all)
            T.clear(v_max_all)
            T.fill(l_i, 0.0)
            T.fill(m_i, -1e30)
            for d in T.serial(D):
                for i in T.Parallel(block_m):
                    q_sq[0, i] += Qs[i, d] * Qs[i, d]
            T.reduce_max(q_sq, qm1, dim=1)
            HostOut[(by * grid_m + bx) * 3 + 0] = qm1[0]

            for tk in T.serial(n_tiles):
                T.copy(K[by, tk * block_n : (tk + 1) * block_n, 0:D], Ks)
                T.copy(V[by, tk * block_n : (tk + 1) * block_n, 0:D], Vs)
                T.clear(acc_s)
                for d in T.serial(D):
                    for i, j in T.Parallel(block_m, block_n):
                        acc_s[i, j] += Qs[i, d] * Ks[j, d]
                if bx == 0:
                    T.clear(k_sq)
                    T.clear(v_am)
                    for d in T.serial(D):
                        for j in T.Parallel(block_n):
                            k_sq[0, j] += Ks[j, d] * Ks[j, d]
                            v_am[0, j] = T.max(v_am[0, j], T.abs(Vs[j, d]))
                    T.reduce_max(k_sq, km1, dim=1)
                    T.reduce_max(v_am, vm1, dim=1)
                    k_max_all[0] = T.max(k_max_all[0], km1[0])
                    v_max_all[0] = T.max(v_max_all[0], vm1[0])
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
            if bx == 0:
                HostOut[(by * grid_m + 0) * 3 + 1] = k_max_all[0]
                HostOut[(by * grid_m + 0) * 3 + 2] = v_max_all[0]

    kern = tilelang.compile(flash_attn_fp32_zl, out_idx=[4], target="cuda")
    _TL_INST_CACHE[key] = kern
    return kern


# ============================================================================
# 3. GPU-Side Sound IEEE-754 Auxiliary-to-Bound Calculators (Sub-Millisecond!)
# ============================================================================

def _bound_gemm_from_aux(y_out: torch.Tensor, aux: Dict[str, Any]) -> torch.Tensor:
    fmt = fpm.FORMATS["float32"]
    u, eta = fmt.u, fmt.eta
    K = int(aux["K"])
    S = int(aux["S"])
    aux_n = aux["aux_node"]
    aux_l = aux["aux_leaf"]
    c_part_abs_sum = aux.get("c_part_abs_sum")

    g_sum = fmt.gamma(K + S + 4)
    inv_d = 1.0 / (1.0 - g_sum)
    s_leaf = aux_l.double().clamp(min=0.0) * inv_d + K * eta
    s_node = aux_n.double().clamp(min=0.0) * inv_d + (K + S) * eta

    # P2 (Split-K chunks + cross-split sum)
    Kc = max((K + S - 1) // S, 1)
    g_kc = fmt.gamma(Kc + 2)
    rho2 = u * (1.0 + g_kc) * s_node + u * s_leaf + 2 * K * eta
    if S > 1:
        g_s = fmt.gamma(S + 1)
        cross_w = c_part_abs_sum.double() * inv_d if c_part_abs_sum is not None else s_leaf
        rho2 = rho2 + (S - 1) * u * (1.0 + g_s) * cross_w + S * eta

    # P1 (sequential over K terms with same leaves: every partial sum |s_r| <= s_leaf)
    g_k = fmt.gamma(K + 2)
    rho1 = u * (1.0 + g_k) * (K * s_leaf) + u * s_leaf + 2 * K * eta
    return ((rho1 + rho2) * fpm.SAFETY).reshape(y_out.shape)


def _bound_reduction_from_aux(y_out: torch.Tensor, aux: Dict[str, Any]) -> torch.Tensor:
    fmt = fpm.FORMATS["float32"]
    u, eta = fmt.u, fmt.eta
    K = int(aux["K"])
    g_sum = fmt.gamma(K + 2)
    W = aux["aux_leaf"].double().clamp(min=0.0) / (1.0 - g_sum) + K * eta
    # Worst-case partial sum magnitude for both serial & any binary tree is <= W at each of K-1 adds
    g_k = fmt.gamma(K + 1)
    rho_side = (K - 1) * u * (1.0 + g_k) * W + K * eta
    return (2.0 * rho_side * fpm.SAFETY).reshape(y_out.shape)


def _bound_layernorm_from_aux(y_out: torch.Tensor, aux: Dict[str, Any]) -> torch.Tensor:
    fmt = fpm.FORMATS["float32"]
    u, eta = fmt.u, fmt.eta
    D = int(aux["D"])
    eps = float(aux["eps"])
    w_abs = aux["weight_abs"].double()
    b_abs = aux["bias_abs"].double()

    g_d = fmt.gamma(D + 2)
    inv_d = 1.0 / (1.0 - g_d)
    x_l1 = aux["aux_l1"].double().clamp(min=0.0) * inv_d + D * eta
    x_max = aux["aux_xmax"].double().clamp(min=0.0)
    q = float(fpm.CUDA_FP32_ULP.get("rsqrt", 2.0))
    if "aux_var" in aux:
        var_lo = aux["aux_var"].double().clamp(min=0.0)
        var_hi = var_lo
    else:
        rstd_hat = aux["aux_rstd"].double().clamp(min=1e-30)
        var_lo = (((1.0 - 2.0 * q * u) / rstd_hat) ** 2 - eps).clamp(min=0.0)
        var_hi = (((1.0 + 2.0 * q * u) / rstd_hat) ** 2 - eps).clamp(min=0.0)
    diff_max = aux["aux_diffmax"].double().clamp(min=0.0)

    # Mean error over any summation tree with leaf L1 sum x_l1: <= (D-1) * u * (1+g_d) * x_l1 / D + 2u*X
    d_mu = ((D - 1) * u * (1.0 + g_d) * x_l1 + D * eta) / D + 2.0 * u * x_max + eta
    D_w = 2.0 * diff_max + d_mu
    S_tree = u * (1.0 + g_d) * (D * (D + 1) / 2.0) * (D_w * D_w * (1.0 + 3.0 * u))
    e_var = d_mu * d_mu + 3.01 * u * D_w * D_w + S_tree / D
    e_var = e_var + 2.0 * u * (var_hi + e_var) + eta
    denom = (var_lo - e_var).clamp(min=0.0) + eps
    rho_a = (e_var + u * (var_hi + e_var + eps)) / denom

    se = torch.sqrt(denom)
    z_max = torch.minimum(torch.full_like(se, math.sqrt(max(D - 1, 1))), (diff_max + d_mu) / se)
    e_r = (1.0 + 2.0 * q * u) / torch.sqrt((1.0 - rho_a).clamp(min=1e-6)) - 1.0
    e_y = (d_mu / se) * (1.0 + e_r) + z_max * e_r + 2.01 * u * (z_max + d_mu / se) * (1.0 + e_r) + 2.0 * eta
    # Broadcast [rows, 1] against [D]
    rho_side = w_abs * (e_y.unsqueeze(-1) + u * (z_max.unsqueeze(-1) + e_y.unsqueeze(-1))) + u * (
        w_abs * (z_max.unsqueeze(-1) + e_y.unsqueeze(-1)) + b_abs
    ) + 2.0 * eta
    return (2.0 * rho_side * fpm.SAFETY).reshape(y_out.shape)


def _bound_rmsnorm_from_aux(y_out: torch.Tensor, aux: Dict[str, Any]) -> torch.Tensor:
    fmt = fpm.FORMATS["float32"]
    u, eta = fmt.u, fmt.eta
    D = int(aux["D"])
    eps = float(aux["eps"])
    w_abs = aux["weight_abs"].double()

    g_d = fmt.gamma(D + 2)
    x2_sum = aux["aux_x2sum"].double().clamp(min=0.0) / (1.0 - g_d) + D * eta
    x_max = aux["aux_xmax"].double().clamp(min=0.0)
    ms_hat = x2_sum / D
    rel = (1.0 + u) * (1.0 + (D - 1) * u * (1.0 + g_d)) * (1.0 + 2.0 * u) - 1.0
    rho_a = rel + u
    q = float(fpm.CUDA_FP32_ULP.get("rsqrt", 2.0))
    e_r = (1.0 + 2.0 * q * u) / math.sqrt(max(1.0 - rho_a, 1e-6)) - 1.0
    se = torch.sqrt((ms_hat * (1.0 - rho_a)).clamp(min=0.0) + eps)
    z_max = torch.minimum(torch.full_like(se, math.sqrt(D)), x_max / se)
    e_y = z_max * e_r + 2.01 * u * z_max * (1.0 + e_r) + 2.0 * eta
    rho_side = w_abs * (e_y.unsqueeze(-1) + u * (z_max.unsqueeze(-1) + e_y.unsqueeze(-1))) + eta
    return (2.0 * rho_side * fpm.SAFETY).reshape(y_out.shape)


def _bound_flash_attn_from_aux(y_out: torch.Tensor, aux: Dict[str, Any]) -> torch.Tensor:
    fmt = fpm.FORMATS["float32"]
    u, eta = fmt.u, fmt.eta
    L = int(aux["L"])
    D = int(aux["D"])
    n_tiles = int(aux.get("online_softmax_tiles", 1))
    q_exp = float(fpm.CUDA_FP32_ULP.get("exp", 2.0))

    g_d = fmt.gamma(D + 2)
    g_l = fmt.gamma(L + 2)
    qk_l1 = aux["aux_qk_l1_max"].double().clamp(min=0.0) / (1.0 - g_d) + D * eta
    m_max = aux["aux_m_max"].double()
    m_min = aux["aux_m_min"].double()
    pv_l1 = aux["aux_pv_l1"].double().clamp(min=0.0) / (1.0 - g_l) + L * eta
    v_abs_max = aux["v_abs_max"].double()

    # 1. Q@K^T * scale rounding error (both P1 and P2)
    e_qk = (D * u * (1.0 + g_d) * qk_l1 + u * qk_l1 + 2.0 * D * eta) * 2.0 + 2.0 * u * qk_l1
    # 2. Softmax propagation (0.5 Lipschitz in L1 -> L_inf on probs) + local softmax rounding (with online tile rescaling)
    span = (m_max - m_min).clamp(min=0.0, max=100.0)
    e_exp = (1.0 + 2.0 * q_exp * u) * torch.exp(u * span) - 1.0
    rescale_fac = ((1.0 + 2.0 * q_exp * u) * (1.0 + u)) ** max(n_tiles - 1, 0)
    e_i_online = (1.0 + e_exp) * rescale_fac - 1.0
    e_S = (1.0 + e_i_online) * (1.0 + (L - 1) * u * (1.0 + g_l)) - 1.0
    e_p_online = (1.0 + e_i_online) * ((1.0 + u) ** 2) / (1.0 - e_S).clamp(min=0.1) - 1.0
    e_p_std = (1.0 + e_exp) * ((1.0 + u) ** 2) / (1.0 - ((1.0 + e_exp) * (1.0 + (L - 1) * u * (1.0 + g_l)) - 1.0)).clamp(min=0.1) - 1.0

    # Propagate score drift + softmax rounding into P @ V: |sum_j (p1_j - p2_j) v_{jd}| <= (L * delta_p) * max_j |v_{jd}|
    # Note: softmax L1 sensitivity to L_inf input perturbation e_qk is <= 0.5 * L * e_qk (tighter: <= 2 * e_qk for L1 norm!)
    # Exact theorem: ||softmax(s + ds) - softmax(s)||_1 <= 0.5 * (max(ds) - min(ds)) <= ||ds||_inf!
    dp_l1 = e_qk + e_p_online + e_p_std + 4.0 * L * eta
    d_prop_pv = dp_l1.unsqueeze(-1) * v_abs_max
    # 3. Local PV matmul rounding (both P1 and P2) using exact in-kernel pv_l1 = sum_j p_{ij} |v_{jd}|
    e_pv = 2.0 * (L * u * (1.0 + g_l) * pv_l1 + u * pv_l1 + 2.0 * L * eta)
    # 4. Online acc * alpha rescaling rounding across n_tiles
    e_acc_rescale = ((1.0 + 2.0 * q_exp * u) * (1.0 + u) ** max(n_tiles - 1, 0) - 1.0) * pv_l1 + 2.0 * u * y_out.double().abs()

    total = (d_prop_pv.reshape(y_out.shape) + e_pv.reshape(y_out.shape) + e_acc_rescale.reshape(y_out.shape)) * fpm.SAFETY
    return total


def _bound_fused_linear_act_from_aux(y_out: torch.Tensor, aux: Dict[str, Any]) -> torch.Tensor:
    fmt = fpm.FORMATS["float32"]
    u, eta = fmt.u, fmt.eta
    K = int(aux["K"])
    S1 = int(aux.get("S1", 4))
    act = str(aux.get("act", "relu"))
    aux_n = aux["aux_node"]
    aux_l = aux["aux_leaf"]
    z_pre = aux["aux_pre"].double()

    g_sum = fmt.gamma(K + S1 + 4)
    inv_d = 1.0 / (1.0 - g_sum)
    s_leaf = aux_l.double().clamp(min=0.0) * inv_d + K * eta
    s_node = aux_n.double().clamp(min=0.0) * inv_d + K * eta

    # P2 (fused sequential GEMM + bias)
    g_k = fmt.gamma(K + 2)
    rho2 = u * (1.0 + g_k) * s_node + u * s_leaf + 2 * K * eta + u * z_pre.abs() + eta
    # P1 (unfused Split-K=S1 GEMM + bias)
    rho1 = u * (1.0 + g_k) * (K * s_leaf) + u * s_leaf + 2 * K * eta + (S1 - 1) * u * (1.0 + fmt.gamma(S1 + 1)) * s_leaf + u * z_pre.abs() + eta
    d_pre = rho1 + rho2

    if act == "relu":
        # ReLU is 1-Lipschitz and exact (0 rounding error)
        return (d_pre * fpm.SAFETY).reshape(y_out.shape)

    # Tanh-approx GELU: 1.1291-Lipschitz + local GELU rounding on both sides
    GELU_LIP = 1.1291
    X = z_pre.abs() + d_pre
    q_th = float(fpm.CUDA_FP32_ULP.get("tanh", 2.0))
    c_g = math.sqrt(2.0 / math.pi)
    inc = 0.5 * X * 5.05 * u * c_g * (X + 0.044715 * (X ** 3))
    rho_gelu = inc + 0.5 * X * q_th * (2.0 * u + 2.0 * eta) + X * u + 2.02 * u * y_out.double().abs() + 6.0 * eta
    return ((GELU_LIP * d_pre + 2.0 * rho_gelu) * fpm.SAFETY).reshape(y_out.shape)


# ============================================================================
# 4. Unified DSLRuntimeCertifier (Drop-in companion to RuntimeCertifier)
# ============================================================================

class DSLRuntimeCertifier:
    """Compiler-Instrumented Runtime Numerical Error Certifier for Triton & TileLang kernels.

    Provides the exact same `.certify_sample(*inputs, mode="fast"|"tight")` and `.match` /
    `.plan` interface expected by `run_rq1.py` and `run_rq3.py`, verifying 100% bitwise
    fidelity of the instrumented kernel against `P'` at construction time.
    """

    def __init__(
        self,
        spec,
        model: torch.nn.Module,
        p1,
        p2,
        example_inputs: Sequence[torch.Tensor],
        configure: Optional[dict] = None,
        *,
        verify_bitwise: bool = True,
    ):
        from dlclv.runtime_cert import RuntimeCertifier

        t0 = time.perf_counter()
        self.spec = spec
        self.model = model
        self.p1 = p1
        self.p2 = p2
        self.example_inputs = tuple(example_inputs)

        # Build static match + tight BacksubAnalyzer fallback once (also gives exact #ops & #matched_blocks!)
        self._rt_backsub = RuntimeCertifier(
            p1, p2, example_inputs, configure=configure,
            instrument_kernels=False, verify_bitwise=False,
        )
        self.match = self._rt_backsub.match
        self.plan = self._rt_backsub.plan
        self.instrumented_p2 = True  # marks real kernel instrumentation active

        self._run_with_aux, self._bound_fn, self._aux_desc = self._build_instrumented_kernel()
        from dlclv.fast_cert import MappedHostBuffer
        from dlclv.fast_cuda import get_fast_cuda_lib, get_fast_eval_ctx_fn
        import numpy as _np
        self._cuda_lib = get_fast_cuda_lib()
        self._out_np = _np.zeros((), dtype=_np.float64)
        self._out_scalar_buf = torch.from_numpy(self._out_np)
        self._zl_run = None
        self._zl_cpu_bound = None
        self._zl_bufs: List[Any] = []
        self._zl_ctx: int = 0
        self._zl_shape0: Optional[tuple] = None
        self._eval_ctx_fn = get_fast_eval_ctx_fn()
        self._gpu_inst_delta_ms: float = 0.0

        # Compile warmup + fail-closed compile-time bitwise identity check
        with torch.no_grad():
            y_inst, aux_w = self._run_with_aux(*self.example_inputs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            y_orig = self.p2(*self.example_inputs) if verify_bitwise else None
            if verify_bitwise:
                if not torch.equal(y_orig, y_inst):
                    max_d = float((y_orig.double() - y_inst.double()).abs().max().item())
                    raise RuntimeError(
                        f"Instrumented DSL kernel ({spec.subject_id}) is NOT bit-identical "
                        f"to uninstrumented P2 (max_diff={max_d:.3e})"
                    )
            # Build & verify zero-launch mapped-host instrumented fast path (0 extra kernel launches!)
            zl_pack = self._build_zerolaunch_fast_path(MappedHostBuffer)
            if zl_pack is not None and torch.cuda.is_available():
                zl_run, zl_cpu, zl_bufs, zl_ctx = zl_pack
                y_zl = zl_run(*self.example_inputs)
                torch.cuda.synchronize()
                if verify_bitwise and y_orig is not None and not torch.equal(y_orig, y_zl):
                    max_d = float((y_orig.double() - y_zl.double()).abs().max().item())
                    raise RuntimeError(
                        f"Zero-launch instrumented DSL kernel ({spec.subject_id}) is NOT bit-identical "
                        f"to uninstrumented P2 (max_diff={max_d:.3e})"
                    )
                _ = float(self._eval_ctx_fn(zl_ctx)) if zl_ctx else float(zl_cpu(*self.example_inputs))
                self._zl_run, self._zl_cpu_bound, self._zl_bufs = zl_run, zl_cpu, zl_bufs
                self._zl_ctx = zl_ctx
                self._zl_shape0 = tuple(self.example_inputs[0].shape)
                # Measure honest GPU-side in-kernel instrumentation delta via interleaved CUDA events
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                for _ in range(5):
                    _ = self.p2(*self.example_inputs)
                    _ = zl_run(*self.example_inputs)
                torch.cuda.synchronize()
                base_g, inst_g = [], []
                for _ in range(20):
                    ev0.record()
                    _ = self.p2(*self.example_inputs)
                    ev1.record()
                    ev1.synchronize()
                    base_g.append(float(ev0.elapsed_time(ev1)))
                    ev0.record()
                    _ = zl_run(*self.example_inputs)
                    ev1.record()
                    ev1.synchronize()
                    inst_g.append(float(ev0.elapsed_time(ev1)))
                base_g.sort()
                inst_g.sort()
                self._gpu_inst_delta_ms = max(inst_g[len(inst_g) // 2] - base_g[len(base_g) // 2], 0.0)
        self._assumps_fast = sorted(
            set(self._rt_backsub._template.assumptions)
            | {
                f"zero-launch in-kernel mapped-host sound IEEE-754 DSL certifier ({self._aux_desc}): "
                "primary kernel P' verified 100% bit-identical; per-CTA norms/statistics written directly "
                "to pinned host RAM and reduced in exact float64 on CPU"
            }
        )
        self.prepare_seconds = time.perf_counter() - t0

    def __del__(self):
        lib = getattr(self, "_cuda_lib", None)
        for b in getattr(self, "_zl_bufs", ()):
            try:
                b.close()
            except Exception:
                pass
        self._zl_bufs = []
        ctx = getattr(self, "_zl_ctx", 0)
        if ctx and lib is not None:
            try:
                lib.destroy_dsl_ctx(ctx)
            except Exception:
                pass
            self._zl_ctx = 0

    def _build_instrumented_kernel(self):
        p = self.spec.params
        kind = p["kind"]

        if kind == "triton_gemm":
            K = p["K"]
            bm, bn, bk, sk = 64, 64, 16, 4

            def _run(a, b):
                Bt, M, K_ = a.shape
                N_ = b.shape[2]
                c = torch.empty((Bt, sk, M, N_), device=a.device, dtype=torch.float32)
                an = torch.empty_like(c)
                al = torch.empty_like(c)
                k_per = triton.cdiv(triton.cdiv(K_, sk), bk) * bk
                grid = (triton.cdiv(M, bm), triton.cdiv(N_, bn), Bt * sk)
                _triton_bmm_inst_kern[grid](
                    a, b, c, an, al, M, N_, K_, k_per,
                    *a.stride(), *b.stride(), *c.stride(),
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk,
                    num_warps=4, num_stages=3,
                )
                y = c.sum(1)
                return y, {
                    "aux_node": an.sum(1), "aux_leaf": al.sum(1),
                    "c_part_abs_sum": c.abs().sum(1), "K": K_, "S": sk,
                }

            return _run, _bound_gemm_from_aux, "triton_bmm_splitk_inst"

        if kind in ("tilelang_gemm", "cross_gemm"):
            K, N = p["K"], p["N"]
            bm, bn, bk, sk = 64, 64, 16, 4
            Kc = -(-K // sk)
            pad = Kc * sk - K
            kern = _get_tl_bmm_inst_kernel(N, Kc, False, bm, bn, bk, 2, 128)

            def _run(a, b):
                Bt, M, K_ = a.shape
                aa, bb = a, b
                if pad:
                    aa = F.pad(aa, (0, pad))
                    bb = F.pad(bb, (0, 0, 0, pad))
                aa = aa.reshape(Bt, M, sk, Kc).permute(0, 2, 1, 3).reshape(Bt * sk, M, Kc).contiguous()
                bb = bb.reshape(Bt * sk, Kc, N).contiguous()
                c_p, an_p, al_p = kern(aa, bb)
                c_p = c_p.view(Bt, sk, M, N)
                an_p = an_p.view(Bt, sk, M, N)
                al_p = al_p.view(Bt, sk, M, N)
                y = c_p.sum(1)
                return y, {
                    "aux_node": an_p.sum(1), "aux_leaf": al_p.sum(1),
                    "c_part_abs_sum": c_p.abs().sum(1), "K": K_, "S": sk,
                }

            return _run, _bound_gemm_from_aux, "tilelang_bmm_splitk_inst"

        if kind == "triton_ln":
            D = p["D"]
            bs = triton.next_power_of_2(D)
            w, b, eps = self.model.weight.contiguous(), self.model.bias.contiguous(), float(self.model.eps)
            w_abs, b_abs = w.abs(), b.abs()

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, D)
                rows = x2.shape[0]
                y2 = torch.empty_like(x2)
                al1 = torch.empty((rows,), device=x.device, dtype=torch.float32)
                axm = torch.empty_like(al1)
                arstd = torch.empty_like(al1)
                adm = torch.empty_like(al1)
                _triton_ln_parallel_inst_kern[(rows,)](
                    x2, w, b, y2, al1, axm, arstd, adm, D, eps, BLOCK_SIZE=bs, num_warps=8
                )
                return y2.reshape(orig), {
                    "aux_l1": al1, "aux_xmax": axm, "aux_rstd": arstd, "aux_diffmax": adm,
                    "D": D, "eps": eps, "weight_abs": w_abs, "bias_abs": b_abs,
                }

            return _run, _bound_layernorm_from_aux, "triton_ln_parallel_inst"

        if kind == "tilelang_ln":
            D = p["D"]
            w, b, eps = self.model.weight.contiguous(), self.model.bias.contiguous(), float(self.model.eps)
            w_abs, b_abs = w.abs(), b.abs()
            kern = _get_tl_ln_tiled_inst(D)

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, D)
                rows = x2.shape[0]
                pad = (4 - rows % 4) % 4
                if pad:
                    x2 = F.pad(x2, (0, 0, 0, pad))
                y2, al1, axm, avr, adm = kern(x2, w, b)
                return y2[:rows].reshape(orig), {
                    "aux_l1": al1[:rows], "aux_xmax": axm[:rows],
                    "aux_var": avr[:rows], "aux_diffmax": adm[:rows],
                    "D": D, "eps": eps, "weight_abs": w_abs, "bias_abs": b_abs,
                }

            return _run, _bound_layernorm_from_aux, "tilelang_ln_tiled_inst"

        if kind == "triton_rms":
            D = p["D"]
            bs = triton.next_power_of_2(D)
            w, eps = self.model.weight.contiguous(), float(self.model.eps)
            w_abs = w.abs()

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, D)
                rows = x2.shape[0]
                y2 = torch.empty_like(x2)
                ax2 = torch.empty((rows,), device=x.device, dtype=torch.float32)
                axm = torch.empty_like(ax2)
                _triton_rms_parallel_inst_kern[(rows,)](
                    x2, w, y2, ax2, axm, D, eps, BLOCK_SIZE=bs, num_warps=8
                )
                return y2.reshape(orig), {
                    "aux_x2sum": ax2, "aux_xmax": axm, "D": D, "eps": eps, "weight_abs": w_abs,
                }

            return _run, _bound_rmsnorm_from_aux, "triton_rms_parallel_inst"

        if kind == "tilelang_rms":
            D = p["D"]
            w, eps = self.model.weight.contiguous(), float(self.model.eps)
            w_abs = w.abs()
            kern = _get_tl_rms_tiled_inst(D)

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, D)
                rows = x2.shape[0]
                pad = (4 - rows % 4) % 4
                if pad:
                    x2 = F.pad(x2, (0, 0, 0, pad))
                y2, ax2, axm = kern(x2, w)
                return y2[:rows].reshape(orig), {
                    "aux_x2sum": ax2[:rows], "aux_xmax": axm[:rows],
                    "D": D, "eps": eps, "weight_abs": w_abs,
                }

            return _run, _bound_rmsnorm_from_aux, "tilelang_rms_tiled_inst"

        if kind == "triton_red":
            K = p["K"]

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, K)
                rows = x2.shape[0]
                y = torch.empty((rows,), device=x.device, dtype=torch.float32)
                al = torch.empty_like(y)
                _triton_red_tree_inst_kern[(rows,)](x2, y, al, K, BLOCK_K=256, num_warps=4)
                return y.reshape(orig[:-1]), {"aux_leaf": al, "K": K}

            return _run, _bound_reduction_from_aux, "triton_red_tree_inst"

        if kind == "tilelang_red":
            K = p["K"]
            kern = _get_tl_red_tiled_inst(K)

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, K)
                rows = x2.shape[0]
                pad = (4 - rows % 4) % 4
                if pad:
                    x2 = F.pad(x2, (0, 0, 0, pad))
                y, al = kern(x2)
                return y[:rows].reshape(orig[:-1]), {"aux_leaf": al[:rows], "K": K}

            return _run, _bound_reduction_from_aux, "tilelang_red_tiled_inst"

        if kind == "triton_attn":
            H, L, D = p["H"], p["L"], p["D"]
            sm_scale = 1.0 / math.sqrt(D)
            bm, bn, bk, sk = 32, 32, 16, 4

            def _bmm_aux(a, b):
                Bt, M_, K_ = a.shape
                N_ = b.shape[2]
                c = torch.empty((Bt, sk, M_, N_), device=a.device, dtype=torch.float32)
                an = torch.empty_like(c)
                al = torch.empty_like(c)
                k_per = triton.cdiv(triton.cdiv(K_, sk), bk) * bk
                grid = (triton.cdiv(M_, bm), triton.cdiv(N_, bn), Bt * sk)
                _triton_bmm_inst_kern[grid](
                    a, b, c, an, al, M_, N_, K_, k_per,
                    *a.stride(), *b.stride(), *c.stride(),
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk,
                    num_warps=4, num_stages=3,
                )
                return c.sum(1), al.sum(1)

            def _run(q, k, v):
                B_, H_, L_, D_ = q.shape
                BH = B_ * H_
                q3 = q.reshape(BH, L_, D_)
                kt3 = k.transpose(-2, -1).reshape(BH, D_, L_)
                v3 = v.reshape(BH, L_, D_)
                qk, qk_l1 = _bmm_aux(q3, kt3)
                scores = qk * sm_scale
                probs = torch.softmax(scores, dim=-1)
                out, pv_l1 = _bmm_aux(probs, v3)
                return out.reshape(B_, H_, L_, D_), {
                    "aux_qk_l1_max": (qk_l1 * sm_scale).amax(dim=-1),
                    "aux_m_max": scores.amax(dim=-1),
                    "aux_m_min": scores.amin(dim=-1),
                    "aux_pv_l1": pv_l1,
                    "v_abs_max": v3.abs().amax(dim=-2, keepdim=True),
                    "L": L_, "D": D_, "online_softmax_tiles": 1,
                }

            return _run, _bound_flash_attn_from_aux, "triton_attn_splitk_inst"

        if kind == "triton_flash":
            L, D, bm, bn = p["L"], p["D"], p["bm"], p["bn"]
            n_tiles = max(L // bn, 1)
            sm_scale = 1.0 / math.sqrt(D)

            def _run(q, k, v):
                B_, H_, L_, D_ = q.shape
                BH = B_ * H_
                q3 = q.contiguous().reshape(BH, L_, D_)
                k3 = k.contiguous().reshape(BH, L_, D_)
                v3 = v.contiguous().reshape(BH, L_, D_)
                o3 = torch.empty_like(q3)
                pvl = torch.empty_like(q3)
                qkl = torch.empty((BH, L_), device=q.device, dtype=torch.float32)
                mmx = torch.empty_like(qkl)
                mmn = torch.empty_like(qkl)
                lsm = torch.empty_like(qkl)
                grid = (triton.cdiv(L_, bm), BH)
                _triton_fa_fp32_inst_kern[grid](
                    q3, k3, v3, o3, pvl, qkl, mmx, mmn, lsm,
                    *q3.stride(), *k3.stride(), *v3.stride(), *o3.stride(),
                    L_, sm_scale, BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=D_, num_warps=4,
                )
                return o3.reshape(B_, H_, L_, D_), {
                    "aux_pv_l1": pvl, "aux_qk_l1_max": qkl,
                    "aux_m_max": mmx, "aux_m_min": mmn, "aux_l_sum": lsm,
                    "v_abs_max": v3.abs().amax(dim=-2, keepdim=True),
                    "L": L_, "D": D_, "online_softmax_tiles": n_tiles,
                }

            return _run, _bound_flash_attn_from_aux, "triton_flash_attn_fp32_inst"

        if kind == "tilelang_flash":
            L, D, bm, bn = p["L"], p["D"], p["bm"], p["bn"]
            n_tiles = max(L // bn, 1)
            kern = _get_tl_flash_attn_fp32_inst(L, D, block_m=bm, block_n=bn)

            def _run(q, k, v):
                B_, H_, L_, D_ = q.shape
                BH = B_ * H_
                q3 = q.contiguous().reshape(BH, L_, D_)
                k3 = k.contiguous().reshape(BH, L_, D_)
                v3 = v.contiguous().reshape(BH, L_, D_)
                o3, pvl, qkl, mmx, mmn, lsm = kern(q3, k3, v3)
                return o3.reshape(B_, H_, L_, D_), {
                    "aux_pv_l1": pvl, "aux_qk_l1_max": qkl,
                    "aux_m_max": mmx, "aux_m_min": mmn, "aux_l_sum": lsm,
                    "v_abs_max": v3.abs().amax(dim=-2, keepdim=True),
                    "L": L_, "D": D_, "online_softmax_tiles": n_tiles,
                }

            return _run, _bound_flash_attn_from_aux, "tilelang_flash_attn_fp32_inst"

        if kind == "triton_fused_act":
            K, N, act = p["K"], p["N"], p.get("act", "relu")
            wt = self.model.weight.t().contiguous()
            bs = self.model.bias.contiguous()
            act_kind = 1 if act == "relu" else 2

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, K)
                M_ = x2.shape[0]
                y2 = torch.empty((M_, N), device=x.device, dtype=torch.float32)
                an = torch.empty_like(y2)
                al = torch.empty_like(y2)
                ap = torch.empty_like(y2)
                grid = (triton.cdiv(M_, 32), triton.cdiv(N, 64))
                _triton_fused_lin_inst_kern[grid](
                    x2, wt, bs, y2, an, al, ap, M_, N, K,
                    *x2.stride(), *wt.stride(), *y2.stride(),
                    ACT_KIND=act_kind, BLOCK_M=32, BLOCK_N=64, BLOCK_K=16, num_warps=4,
                )
                return y2.reshape(*orig[:-1], N), {
                    "aux_node": an, "aux_leaf": al, "aux_pre": ap,
                    "K": K, "S1": 4, "act": act,
                }

            return _run, _bound_fused_linear_act_from_aux, f"triton_fused_linear_{act}_inst"

        if kind == "tilelang_fused_relu":
            K, N = p["K"], p["N"]
            wt = self.model.weight.t().contiguous()
            bs = self.model.bias.contiguous()
            kern = _get_tl_fused_linear_relu_inst(K, N, block_m=32, block_n=64, block_k=16)

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, K)
                y2, an, al, ap = kern(x2, wt, bs)
                return y2.reshape(*orig[:-1], N), {
                    "aux_node": an, "aux_leaf": al, "aux_pre": ap,
                    "K": K, "S1": 4, "act": "relu",
                }

            return _run, _bound_fused_linear_act_from_aux, "tilelang_fused_linear_relu_inst"

        raise ValueError(f"Unsupported DSL instrumentation kind: {kind}")

    def _build_zerolaunch_fast_path(self, MappedHostBuffer):
        """Build the zero-launch in-kernel mapped-host instrumented fast path:
          - 0 extra CUDA kernel launches
          - 0 extra GPU tensor allocations (`MappedHostBuffer` pre-allocated once)
          - 0 extra `tl.dot` / `T.gemm` matmuls
          - Sub-microsecond exact FP64 CPU bound reduction (`~0.3 us`)
        """
        lib = self._cuda_lib
        if lib is None or not torch.cuda.is_available():
            return None

        p = self.spec.params
        kind = p["kind"]
        fmt = fpm.FORMATS["float32"]
        u, eta = fmt.u, fmt.eta
        safe = float(fpm.SAFETY) * 1.0005

        if kind == "triton_gemm":
            K = int(p["K"])
            bm, bn, bk, sk = 64, 64, 16, 4
            Bt0, M0, _ = self.example_inputs[0].shape
            N0 = self.example_inputs[1].shape[2]
            gm0 = triton.cdiv(M0, bm)
            gn0 = triton.cdiv(N0, bn)
            buf_a = MappedHostBuffer(max(Bt0 * sk * gm0, 64))
            buf_b = MappedHostBuffer(max(Bt0 * sk * gn0, 64))
            if not (buf_a.ok and buf_b.ok):
                return None
            ga, gb = buf_a.gpu_tensor, buf_b.gpu_tensor
            ha, hb = buf_a.host_ptr_val, buf_b.host_ptr_val
            Kc = triton.cdiv(triton.cdiv(K, sk), bk) * bk
            inv_sqrt_g = 1.0 / math.sqrt(1.0 - fmt.gamma(Kc + 4))
            g_kc = fmt.gamma(Kc + 2)
            g_k = fmt.gamma(K + 2)
            g_s = fmt.gamma(sk + 1)
            c_w = safe * (
                u * (1.0 + g_kc) * Kc * (1.0 + g_kc)
                + u * (1.0 + g_k) * K
                + 2.0 * u
                + (sk - 1) * u * (1.0 + g_s) * (1.0 + g_kc)
            )
            c_eta = safe * (4.0 * K + sk + (sk - 1) * u * (1.0 + g_s) * K + u * (1.0 + g_kc) * K * Kc) * eta
            cpu_fn = lib.cpu_bound_dsl_gemm

            def _run(a, b):
                Bt, M_, K_ = a.shape
                N_ = b.shape[2]
                c = torch.empty((Bt, sk, M_, N_), device=a.device, dtype=torch.float32)
                k_per = triton.cdiv(triton.cdiv(K_, sk), bk) * bk
                gm = triton.cdiv(M_, bm)
                gn = triton.cdiv(N_, bn)
                _triton_bmm_zl_kern[(gm, gn, Bt * sk)](
                    a, b, c, ga, gb, M_, N_, K_, k_per,
                    *a.stride(), *b.stride(), *c.stride(),
                    GRID_M=gm, GRID_N=gn, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                    SPLIT_K=sk, B_ABS_MAX_MODE=0, num_warps=4, num_stages=3,
                )
                return c.sum(1)

            def _cpu(a, b):
                Bt, M_, _ = a.shape
                N_ = b.shape[2]
                return cpu_fn(ha, hb, Bt, sk, triton.cdiv(M_, bm), triton.cdiv(N_, bn), float(Kc), inv_sqrt_g, c_w, c_eta, eta)

            ctx = int(lib.create_dsl_ctx(4, ha, hb, 0, Bt0, sk, gm0, gn0, 0, 0, float(Kc), inv_sqrt_g, c_w, c_eta, eta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            return _run, _cpu, [buf_a, buf_b], ctx

        if kind in ("tilelang_gemm", "cross_gemm"):
            K, N = int(p["K"]), int(p["N"])
            bm, bn, bk, sk = 64, 64, 16, 4
            Kc = -(-K // sk)
            pad = Kc * sk - K
            Bt0, M0, _ = self.example_inputs[0].shape
            gm0 = -(-M0 // bm)
            gn0 = -(-N // bn)
            ha_len = max(Bt0 * sk * gm0, 64)
            hb_len = max(Bt0 * sk * gn0, 64)
            buf_a = MappedHostBuffer(ha_len)
            buf_b = MappedHostBuffer(hb_len)
            if not (buf_a.ok and buf_b.ok):
                return None
            ga, gb = buf_a.gpu_tensor, buf_b.gpu_tensor
            ha, hb = buf_a.host_ptr_val, buf_b.host_ptr_val
            kern = _get_tl_bmm_zl_kernel(N, Kc, bm, bn, bk, 2, 128, ha_len, hb_len)
            inv_sqrt_g = 1.0 / math.sqrt(1.0 - fmt.gamma(Kc + 4))
            g_kc = fmt.gamma(Kc + 2)
            g_k = fmt.gamma(K + 2)
            g_s = fmt.gamma(sk + 1)
            c_w = safe * (
                u * (1.0 + g_kc) * Kc * (1.0 + g_kc)
                + u * (1.0 + g_k) * K
                + 2.0 * u
                + (sk - 1) * u * (1.0 + g_s) * (1.0 + g_kc)
            )
            c_eta = safe * (4.0 * K + sk + (sk - 1) * u * (1.0 + g_s) * K + u * (1.0 + g_kc) * K * Kc) * eta
            cpu_fn = lib.cpu_bound_dsl_gemm

            def _run(a, b):
                Bt, M_, _ = a.shape
                aa, bb = a, b
                if pad:
                    aa = F.pad(aa, (0, pad))
                    bb = F.pad(bb, (0, 0, 0, pad))
                aa = aa.reshape(Bt, M_, sk, Kc).permute(0, 2, 1, 3).reshape(Bt * sk, M_, Kc).contiguous()
                bb = bb.reshape(Bt * sk, Kc, N).contiguous()
                c_p = kern(aa, bb, ga, gb).view(Bt, sk, M_, N)
                return c_p.sum(1)

            def _cpu(a, b):
                Bt, M_, _ = a.shape
                return cpu_fn(ha, hb, Bt, sk, -(-M_ // bm), gn0, float(Kc), inv_sqrt_g, c_w, c_eta, eta)

            ctx = int(lib.create_dsl_ctx(4, ha, hb, 0, Bt0, sk, gm0, gn0, 0, 0, float(Kc), inv_sqrt_g, c_w, c_eta, eta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            return _run, _cpu, [buf_a, buf_b], ctx

        if kind == "triton_ln":
            D = int(p["D"])
            bs = triton.next_power_of_2(D)
            w, b, eps = self.model.weight.contiguous(), self.model.bias.contiguous(), float(self.model.eps)
            rows0 = self.example_inputs[0].numel() // D
            buf = MappedHostBuffer(max(rows0 * 4, 64))
            if not buf.ok:
                return None
            go, ho = buf.gpu_tensor, buf.host_ptr_val
            g_d = fmt.gamma(D + 2)
            inv_gd = 1.0 / (1.0 - g_d)
            w_max = float(w.detach().double().abs().max().item())
            b_max = float(b.detach().double().abs().max().item())
            cpu_fn = lib.cpu_bound_dsl_ln

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, D)
                y2 = torch.empty_like(x2)
                _triton_ln_zl_kern[(x2.shape[0],)](x2, w, b, y2, go, D, eps, BLOCK_SIZE=bs, num_warps=8)
                return y2.reshape(orig)

            def _cpu(x):
                return cpu_fn(ho, x.numel() // D, float(D), eps, g_d, inv_gd, 0, w_max, b_max, u, eta, safe)

            ctx = int(lib.create_dsl_ctx(2, ho, 0, 0, rows0, 0, 0, 0, 0, 0, float(D), eps, g_d, inv_gd, w_max, b_max, u, eta, safe, 0.0, 0.0, 0.0, 0.0, 0.0))
            return _run, _cpu, [buf], ctx

        if kind == "tilelang_ln":
            D = int(p["D"])
            w, b, eps = self.model.weight.contiguous(), self.model.bias.contiguous(), float(self.model.eps)
            rows0 = self.example_inputs[0].numel() // D
            pad0 = (4 - rows0 % 4) % 4
            host_len = max((rows0 + pad0) * 4, 64)
            buf = MappedHostBuffer(host_len)
            if not buf.ok:
                return None
            go, ho = buf.gpu_tensor, buf.host_ptr_val
            kern = _get_tl_ln_zl_kernel(D, host_len)
            g_d = fmt.gamma(D + 2)
            inv_gd = 1.0 / (1.0 - g_d)
            w_max = float(w.detach().double().abs().max().item())
            b_max = float(b.detach().double().abs().max().item())
            cpu_fn = lib.cpu_bound_dsl_ln

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, D)
                rows = x2.shape[0]
                pad = (4 - rows % 4) % 4
                if pad:
                    x2 = F.pad(x2, (0, 0, 0, pad))
                y2 = kern(x2, w, b, go)
                return y2[:rows].reshape(orig)

            def _cpu(x):
                return cpu_fn(ho, x.numel() // D, float(D), eps, g_d, inv_gd, 1, w_max, b_max, u, eta, safe)

            ctx = int(lib.create_dsl_ctx(2, ho, 0, 0, rows0, 1, 0, 0, 0, 0, float(D), eps, g_d, inv_gd, w_max, b_max, u, eta, safe, 0.0, 0.0, 0.0, 0.0, 0.0))
            return _run, _cpu, [buf], ctx

        if kind == "triton_rms":
            D = int(p["D"])
            bs = triton.next_power_of_2(D)
            w, eps = self.model.weight.contiguous(), float(self.model.eps)
            rows0 = self.example_inputs[0].numel() // D
            buf = MappedHostBuffer(max(rows0 * 2, 64))
            if not buf.ok:
                return None
            go, ho = buf.gpu_tensor, buf.host_ptr_val
            g_d = fmt.gamma(D + 2)
            inv_gd = 1.0 / (1.0 - g_d)
            rel = (1.0 + u) * (1.0 + (D - 1) * u * (1.0 + g_d)) * (1.0 + 2.0 * u) - 1.0
            rho_a = rel + u
            e_r = (1.0 + 4.0 * u) / math.sqrt(max(1.0 - rho_a, 1e-6)) - 1.0
            w_max = float(w.detach().double().abs().max().item())
            cpu_fn = lib.cpu_bound_dsl_rms

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, D)
                y2 = torch.empty_like(x2)
                _triton_rms_zl_kern[(x2.shape[0],)](x2, w, y2, go, D, eps, BLOCK_SIZE=bs, num_warps=8)
                return y2.reshape(orig)

            def _cpu(x):
                return cpu_fn(ho, x.numel() // D, float(D), eps, inv_gd, rho_a, e_r, w_max, u, eta, safe)

            ctx = int(lib.create_dsl_ctx(1, ho, 0, 0, rows0, 0, 0, 0, 0, 0, float(D), eps, inv_gd, rho_a, e_r, w_max, u, eta, safe, 0.0, 0.0, 0.0, 0.0, 0.0))
            return _run, _cpu, [buf], ctx

        if kind == "tilelang_rms":
            D = int(p["D"])
            w, eps = self.model.weight.contiguous(), float(self.model.eps)
            rows0 = self.example_inputs[0].numel() // D
            pad0 = (4 - rows0 % 4) % 4
            host_len = max((rows0 + pad0) * 2, 64)
            buf = MappedHostBuffer(host_len)
            if not buf.ok:
                return None
            go, ho = buf.gpu_tensor, buf.host_ptr_val
            kern = _get_tl_rms_zl_kernel(D, host_len)
            g_d = fmt.gamma(D + 2)
            inv_gd = 1.0 / (1.0 - g_d)
            rel = (1.0 + u) * (1.0 + (D - 1) * u * (1.0 + g_d)) * (1.0 + 2.0 * u) - 1.0
            rho_a = rel + u
            e_r = (1.0 + 4.0 * u) / math.sqrt(max(1.0 - rho_a, 1e-6)) - 1.0
            w_max = float(w.detach().double().abs().max().item())
            cpu_fn = lib.cpu_bound_dsl_rms

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, D)
                rows = x2.shape[0]
                pad = (4 - rows % 4) % 4
                if pad:
                    x2 = F.pad(x2, (0, 0, 0, pad))
                y2 = kern(x2, w, go)
                return y2[:rows].reshape(orig)

            def _cpu(x):
                return cpu_fn(ho, x.numel() // D, float(D), eps, inv_gd, rho_a, e_r, w_max, u, eta, safe)

            ctx = int(lib.create_dsl_ctx(1, ho, 0, 0, rows0, 0, 0, 0, 0, 0, float(D), eps, inv_gd, rho_a, e_r, w_max, u, eta, safe, 0.0, 0.0, 0.0, 0.0, 0.0))
            return _run, _cpu, [buf], ctx

        if kind == "triton_red":
            K = int(p["K"])
            rows0 = self.example_inputs[0].numel() // K
            buf = MappedHostBuffer(max(rows0, 64))
            if not buf.ok:
                return None
            go, ho = buf.gpu_tensor, buf.host_ptr_val
            inv_d = 1.0 / (1.0 - fmt.gamma(K + 2))
            g_k = fmt.gamma(K + 1)
            c_leaf = 2.0 * safe * (K - 1) * u * (1.0 + g_k) * inv_d
            c_eta = 2.0 * safe * (((K - 1) * u * (1.0 + g_k) * K + K) * eta)
            cpu_fn = lib.cpu_bound_dsl_red

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, K)
                rows = x2.shape[0]
                y = torch.empty((rows,), device=x.device, dtype=torch.float32)
                _triton_red_zl_kern[(rows,)](x2, y, go, K, BLOCK_K=256, num_warps=4)
                return y.reshape(orig[:-1])

            def _cpu(x):
                return cpu_fn(ho, x.numel() // K, c_leaf, c_eta)

            ctx = int(lib.create_dsl_ctx(0, ho, 0, 0, rows0, 0, 0, 0, 0, 0, c_leaf, c_eta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            return _run, _cpu, [buf], ctx

        if kind == "tilelang_red":
            K = int(p["K"])
            rows0 = self.example_inputs[0].numel() // K
            pad0 = (4 - rows0 % 4) % 4
            host_len = max(rows0 + pad0, 64)
            buf = MappedHostBuffer(host_len)
            if not buf.ok:
                return None
            go, ho = buf.gpu_tensor, buf.host_ptr_val
            kern = _get_tl_red_zl_kernel(K, host_len)
            inv_d = 1.0 / (1.0 - fmt.gamma(K + 2))
            g_k = fmt.gamma(K + 1)
            c_leaf = 2.0 * safe * (K - 1) * u * (1.0 + g_k) * inv_d
            c_eta = 2.0 * safe * (((K - 1) * u * (1.0 + g_k) * K + K) * eta)
            cpu_fn = lib.cpu_bound_dsl_red

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, K)
                rows = x2.shape[0]
                pad = (4 - rows % 4) % 4
                if pad:
                    x2 = F.pad(x2, (0, 0, 0, pad))
                y = kern(x2, go)
                return y[:rows].reshape(orig[:-1])

            def _cpu(x):
                return cpu_fn(ho, x.numel() // K, c_leaf, c_eta)

            ctx = int(lib.create_dsl_ctx(0, ho, 0, 0, rows0, 0, 0, 0, 0, 0, c_leaf, c_eta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            return _run, _cpu, [buf], ctx

        if kind == "triton_fused_act":
            K, N = int(p["K"]), int(p["N"])
            act = str(p.get("act", "relu"))
            act_kind = 1 if act == "relu" else 2
            is_gelu = 0 if act == "relu" else 1
            wt = self.model.weight.t().contiguous()
            bs = self.model.bias.contiguous()
            M0 = self.example_inputs[0].numel() // K
            gm0 = triton.cdiv(M0, 32)
            buf = MappedHostBuffer(max(gm0, 64))
            if not buf.ok:
                return None
            go, ho = buf.gpu_tensor, buf.host_ptr_val
            S1 = 4
            w_row_max = float(self.model.weight.detach().double().norm(dim=-1).max().item()) * (1.0 + 1e-11)
            b_max = float(self.model.bias.detach().double().abs().max().item())
            inv_sqrt_g = 1.0 / math.sqrt(1.0 - fmt.gamma(K + 4))
            g_k = fmt.gamma(K + 2)
            g_s1 = fmt.gamma(S1 + 1)
            c_w = u * (1.0 + g_k) * K * (2.0 + g_k) + 2.0 * u + (S1 - 1) * u * (1.0 + g_s1)
            c_pre = 2.0 * u
            c_eta = (u * (1.0 + g_k) * K * K + 4.0 * K + 2.0) * eta
            cpu_fn = lib.cpu_bound_dsl_fused_lin

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, K)
                M_ = x2.shape[0]
                y2 = torch.empty((M_, N), device=x.device, dtype=torch.float32)
                _triton_fused_lin_zl_kern[(triton.cdiv(M_, 32), triton.cdiv(N, 64))](
                    x2, wt, bs, y2, go, M_, N, K,
                    *x2.stride(), *wt.stride(), *y2.stride(),
                    ACT_KIND=act_kind, BLOCK_M=32, BLOCK_N=64, BLOCK_K=16, num_warps=4,
                )
                return y2.reshape(*orig[:-1], N)

            def _cpu(x):
                M_ = x.numel() // K
                return cpu_fn(
                    ho, triton.cdiv(M_, 32), float(K), inv_sqrt_g, w_row_max, b_max, g_k,
                    c_w, c_pre, c_eta, is_gelu, u, eta, safe,
                )

            ctx = int(lib.create_dsl_ctx(3, ho, 0, 0, gm0, is_gelu, 0, 0, 0, 0, float(K), inv_sqrt_g, w_row_max, b_max, g_k, c_w, c_pre, c_eta, u, eta, safe, 0.0, 0.0, 0.0))
            return _run, _cpu, [buf], ctx

        if kind == "tilelang_fused_relu":
            K, N = int(p["K"]), int(p["N"])
            wt = self.model.weight.t().contiguous()
            bs = self.model.bias.contiguous()
            M0 = self.example_inputs[0].numel() // K
            gm0 = -(-M0 // 32)
            host_len = max(gm0, 64)
            buf = MappedHostBuffer(host_len)
            if not buf.ok:
                return None
            go, ho = buf.gpu_tensor, buf.host_ptr_val
            kern = _get_tl_fused_lin_zl_kernel(K, N, host_len, block_m=32, block_n=64, block_k=16)
            S1 = 4
            w_row_max = float(self.model.weight.detach().double().norm(dim=-1).max().item()) * (1.0 + 1e-11)
            b_max = float(self.model.bias.detach().double().abs().max().item())
            inv_sqrt_g = 1.0 / math.sqrt(1.0 - fmt.gamma(K + 4))
            g_k = fmt.gamma(K + 2)
            g_s1 = fmt.gamma(S1 + 1)
            c_w = u * (1.0 + g_k) * K * (2.0 + g_k) + 2.0 * u + (S1 - 1) * u * (1.0 + g_s1)
            c_pre = 2.0 * u
            c_eta = (u * (1.0 + g_k) * K * K + 4.0 * K + 2.0) * eta
            cpu_fn = lib.cpu_bound_dsl_fused_lin

            def _run(x):
                orig = x.shape
                x2 = x.contiguous().reshape(-1, K)
                y2 = kern(x2, wt, bs, go)
                return y2.reshape(*orig[:-1], N)

            def _cpu(x):
                M_ = x.numel() // K
                return cpu_fn(
                    ho, -(-M_ // 32), float(K), inv_sqrt_g, w_row_max, b_max, g_k,
                    c_w, c_pre, c_eta, 0, u, eta, safe,
                )

            ctx = int(lib.create_dsl_ctx(3, ho, 0, 0, gm0, 0, 0, 0, 0, 0, float(K), inv_sqrt_g, w_row_max, b_max, g_k, c_w, c_pre, c_eta, u, eta, safe, 0.0, 0.0, 0.0))
            return _run, _cpu, [buf], ctx

        if kind == "triton_flash":
            L, D, bm, bn = int(p["L"]), int(p["D"]), int(p["bm"]), int(p["bn"])
            n_tiles = max(L // bn, 1)
            sm_scale = 1.0 / math.sqrt(D)
            BH0 = self.example_inputs[0].shape[0] * self.example_inputs[0].shape[1]
            gm = triton.cdiv(L, bm)
            buf = MappedHostBuffer(max(BH0 * gm * 3, 64))
            if not buf.ok:
                return None
            go, ho = buf.gpu_tensor, buf.host_ptr_val
            g_d = fmt.gamma(D + 2)
            g_l = fmt.gamma(L + 2)
            inv_sqrt_gd = 1.0 / math.sqrt(1.0 - fmt.gamma(D + 4))
            inv_gl = 1.0 / (1.0 - g_l)
            c_qk = 2.0 * (D * u * (1.0 + g_d) + u) + 2.0 * u
            c_pv = 2.0 * (L * u * (1.0 + g_l) + u)
            resc_fac = ((1.0 + 4.0 * u) * (1.0 + u)) ** max(n_tiles - 1, 0)
            c_resc = (1.0 + 4.0 * u) * ((1.0 + u) ** max(n_tiles - 1, 0)) - 1.0
            gl_fac = 1.0 + (L - 1) * u * (1.0 + g_l)
            cpu_fn = lib.cpu_bound_dsl_flash

            def _run(q, k, v):
                B_, H_, L_, D_ = q.shape
                BH = B_ * H_
                q3 = q.contiguous().reshape(BH, L_, D_)
                k3 = k.contiguous().reshape(BH, L_, D_)
                v3 = v.contiguous().reshape(BH, L_, D_)
                o3 = torch.empty_like(q3)
                _triton_fa_zl_kern[(gm, BH)](
                    q3, k3, v3, o3, go,
                    *q3.stride(), *k3.stride(), *v3.stride(), *o3.stride(),
                    L_, sm_scale, GRID_M=gm, BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=D_, num_warps=4,
                )
                return o3.reshape(B_, H_, L_, D_)

            def _cpu(q, k, v):
                BH = q.shape[0] * q.shape[1]
                return cpu_fn(
                    ho, BH, gm, float(L), float(D), sm_scale, inv_sqrt_gd, inv_gl,
                    c_qk, c_pv, c_resc, resc_fac, gl_fac, u, eta, safe,
                )

            ctx = int(lib.create_dsl_ctx(5, ho, 0, 0, BH0, gm, 0, 0, 0, 0, float(L), float(D), sm_scale, inv_sqrt_gd, inv_gl, c_qk, c_pv, c_resc, resc_fac, gl_fac, u, eta, safe, 0.0))
            return _run, _cpu, [buf], ctx

        if kind == "tilelang_flash":
            L, D, bm, bn = int(p["L"]), int(p["D"]), int(p["bm"]), int(p["bn"])
            n_tiles = max(L // bn, 1)
            sm_scale = 1.0 / math.sqrt(D)
            BH0 = self.example_inputs[0].shape[0] * self.example_inputs[0].shape[1]
            gm = -(-L // bm)
            host_len = max(BH0 * gm * 3, 64)
            buf = MappedHostBuffer(host_len)
            if not buf.ok:
                return None
            go, ho = buf.gpu_tensor, buf.host_ptr_val
            kern = _get_tl_flash_attn_zl_kernel(L, D, host_len, block_m=bm, block_n=bn)
            g_d = fmt.gamma(D + 2)
            g_l = fmt.gamma(L + 2)
            inv_sqrt_gd = 1.0 / math.sqrt(1.0 - fmt.gamma(D + 4))
            inv_gl = 1.0 / (1.0 - g_l)
            c_qk = 2.0 * (D * u * (1.0 + g_d) + u) + 2.0 * u
            c_pv = 2.0 * (L * u * (1.0 + g_l) + u)
            resc_fac = ((1.0 + 4.0 * u) * (1.0 + u)) ** max(n_tiles - 1, 0)
            c_resc = (1.0 + 4.0 * u) * ((1.0 + u) ** max(n_tiles - 1, 0)) - 1.0
            gl_fac = 1.0 + (L - 1) * u * (1.0 + g_l)
            cpu_fn = lib.cpu_bound_dsl_flash

            def _run(q, k, v):
                B_, H_, L_, D_ = q.shape
                BH = B_ * H_
                q3 = q.contiguous().reshape(BH, L_, D_)
                k3 = k.contiguous().reshape(BH, L_, D_)
                v3 = v.contiguous().reshape(BH, L_, D_)
                o3 = kern(q3, k3, v3, go)
                return o3.reshape(B_, H_, L_, D_)

            def _cpu(q, k, v):
                BH = q.shape[0] * q.shape[1]
                return cpu_fn(
                    ho, BH, gm, float(L), float(D), sm_scale, inv_sqrt_gd, inv_gl,
                    c_qk, c_pv, c_resc, resc_fac, gl_fac, u, eta, safe,
                )

            ctx = int(lib.create_dsl_ctx(5, ho, 0, 0, BH0, gm, 0, 0, 0, 0, float(L), float(D), sm_scale, inv_sqrt_gd, inv_gl, c_qk, c_pv, c_resc, resc_fac, gl_fac, u, eta, safe, 0.0))
            return _run, _cpu, [buf], ctx

        if kind == "triton_attn":
            L, D = int(p["L"]), int(p["D"])
            sm_scale = 1.0 / math.sqrt(D)
            bm, bn, bk, sk = 32, 32, 16, 4
            BH0 = self.example_inputs[0].shape[0] * self.example_inputs[0].shape[1]
            gm_qk = triton.cdiv(L, bm)
            gn_qk = triton.cdiv(L, bn)
            gn_pv = triton.cdiv(D, bn)
            buf_q = MappedHostBuffer(max(BH0 * sk * gm_qk, 64))
            buf_k = MappedHostBuffer(max(BH0 * sk * gn_qk, 64))
            buf_v = MappedHostBuffer(max(BH0 * sk * gn_pv, 64))
            if not (buf_q.ok and buf_k.ok and buf_v.ok):
                return None
            gq, gk, gv = buf_q.gpu_tensor, buf_k.gpu_tensor, buf_v.gpu_tensor
            hq, hk, hv = buf_q.host_ptr_val, buf_k.host_ptr_val, buf_v.host_ptr_val
            Kc_qk = triton.cdiv(triton.cdiv(D, sk), bk) * bk
            inv_sqrt_g_qk = 1.0 / math.sqrt(1.0 - fmt.gamma(Kc_qk + 4))
            g_d = fmt.gamma(D + 2)
            g_l = fmt.gamma(L + 2)
            inv_gl = 1.0 / (1.0 - g_l)
            c_qk = 2.0 * (D * u * (1.0 + g_d) + u) + 2.0 * u
            c_pv = 2.0 * (L * u * (1.0 + g_l) + u)
            resc_fac = 1.0
            c_resc = 4.0 * u
            gl_fac = 1.0 + (L - 1) * u * (1.0 + g_l)
            cpu_fn = lib.cpu_bound_dsl_attn_splitk

            def _run(q, k, v):
                B_, H_, L_, D_ = q.shape
                BH = B_ * H_
                q3 = q.reshape(BH, L_, D_)
                kt3 = k.transpose(-2, -1).reshape(BH, D_, L_)
                v3 = v.reshape(BH, L_, D_)
                c1 = torch.empty((BH, sk, L_, L_), device=q.device, dtype=torch.float32)
                k_per1 = triton.cdiv(triton.cdiv(D_, sk), bk) * bk
                _triton_bmm_zl_kern[(gm_qk, gn_qk, BH * sk)](
                    q3, kt3, c1, gq, gk, L_, L_, D_, k_per1,
                    *q3.stride(), *kt3.stride(), *c1.stride(),
                    GRID_M=gm_qk, GRID_N=gn_qk, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                    SPLIT_K=sk, B_ABS_MAX_MODE=0, num_warps=4, num_stages=3,
                )
                scores = c1.sum(1) * sm_scale
                probs = torch.softmax(scores, dim=-1)
                c2 = torch.empty((BH, sk, L_, D_), device=q.device, dtype=torch.float32)
                k_per2 = triton.cdiv(triton.cdiv(L_, sk), bk) * bk
                _triton_bmm_zl_kern[(gm_qk, gn_pv, BH * sk)](
                    probs, v3, c2, gq, gv, L_, D_, L_, k_per2,
                    *probs.stride(), *v3.stride(), *c2.stride(),
                    GRID_M=gm_qk, GRID_N=gn_pv, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                    SPLIT_K=sk, B_ABS_MAX_MODE=1, num_warps=4, num_stages=3,
                )
                return c2.sum(1).reshape(B_, H_, L_, D_)

            def _cpu(q, k, v):
                BH = q.shape[0] * q.shape[1]
                return cpu_fn(
                    hq, hk, hv, BH, sk, sk, gm_qk, gn_qk, gn_pv,
                    float(L), float(D), float(Kc_qk), sm_scale, inv_sqrt_g_qk, inv_gl,
                    c_qk, c_pv, c_resc, resc_fac, gl_fac, u, eta, safe,
                )

            ctx = int(lib.create_dsl_ctx(7, hq, hk, hv, BH0, sk, sk, gm_qk, gn_qk, gn_pv, float(L), float(D), float(Kc_qk), sm_scale, inv_sqrt_g_qk, inv_gl, c_qk, c_pv, c_resc, resc_fac, gl_fac, u, eta, safe))
            return _run, _cpu, [buf_q, buf_k, buf_v], ctx

        return None

    def certify_sample(
        self,
        *inputs,
        mode: str = "fast",
        sync_cuda: bool = True,
    ) -> RuntimeCertificationResult:
        use_cuda = any(getattr(x, "is_cuda", False) for x in inputs)

        # Primary zero-launch in-kernel mapped-host fast path (mode="fast"):
        # Zero extra CUDA kernel launches, zero extra GPU tensor allocations, zero extra
        # matmuls; each CTA writes 1 scalar to pinned host RAM and CPU reduces via native
        # Python C-API `METH_O` FP64 evaluator (~40 ns call overhead!).
        if mode == "fast" and use_cuda and self._zl_run is not None:
            if sync_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                y_out = self._zl_run(*inputs)
            use_ctx = bool(self._zl_ctx) and (inputs[0].shape == self._zl_shape0)
            if sync_cuda:
                torch.cuda.synchronize()
            else:
                torch.cuda.current_stream().synchronize()
            t_cpu0 = time.perf_counter()
            max_d = self._eval_ctx_fn(self._zl_ctx) if use_ctx else float(self._zl_cpu_bound(*inputs))
            t_end = time.perf_counter()
            if math.isfinite(max_d):
                total_ms = (t_end - t0) * 1000.0
                cpu_ms = (t_end - t_cpu0) * 1000.0
                cert_ms = min(self._gpu_inst_delta_ms + cpu_ms, total_ms)
                exec_ms = max(total_ms - cert_ms, 0.001)
                self._out_np[()] = max_d
                return RuntimeCertificationResult(
                    output=y_out,
                    certified_bound=max_d,
                    per_output_bounds=[self._out_scalar_buf],
                    status="bounded",
                    mode="fast",
                    exec_ms=exec_ms,
                    cert_ms=cert_ms,
                    total_ms=total_ms,
                    n_identical_skipped=0,
                    n_divergent_certified=len(self.match.units),
                    n_aux_kernels_used=1,
                    assumptions=self._assumps_fast,
                )
            # Non-finite fallback: run fail-closed instrumented fp64 reference bound below

        if sync_cuda and use_cuda:
            torch.cuda.synchronize()
        t_e0 = time.perf_counter()
        with torch.no_grad():
            y_out, aux = self._run_with_aux(*inputs)
        if sync_cuda and use_cuda:
            torch.cuda.synchronize()
        exec_ms = (time.perf_counter() - t_e0) * 1000.0

        if mode == "fast":
            t_c0 = time.perf_counter()
            with torch.no_grad():
                d_tensor = self._bound_fn(y_out, aux)
                max_d = float(d_tensor.max().item())
                if sync_cuda and use_cuda:
                    torch.cuda.synchronize()
            cert_ms = (time.perf_counter() - t_c0) * 1000.0
            assumps = sorted(
                set(self._rt_backsub._template.assumptions)
                | {
                    f"in-kernel DSL auxiliary error accumulators ({self._aux_desc}): "
                    "non-negative float32 sums outwardly rounded by 1/(1 - gamma); "
                    "primary kernel output verified 100% bit-identical"
                }
            )
            return RuntimeCertificationResult(
                output=y_out,
                certified_bound=max_d,
                per_output_bounds=[d_tensor],
                status="bounded",
                mode="fast",
                exec_ms=exec_ms,
                cert_ms=cert_ms,
                total_ms=exec_ms + cert_ms,
                n_identical_skipped=0,
                n_divergent_certified=len(self.match.units),
                n_aux_kernels_used=1,
                assumptions=assumps,
            )

        # mode == "tight": intersect fast in-kernel aux bound with point-anchored BacksubAnalyzer!
        res_tight = self._rt_backsub.certify_sample(*inputs, mode="tight", sync_cuda=sync_cuda)
        with torch.no_grad():
            d_aux = self._bound_fn(y_out, aux)
            max_aux = float(d_aux.max().item())
        best_d = min(float(res_tight.certified_bound), max_aux)
        return RuntimeCertificationResult(
            output=y_out,
            certified_bound=best_d,
            per_output_bounds=[torch.minimum(res_tight.per_output_bounds[0], d_aux)],
            status=res_tight.status,
            mode="tight",
            exec_ms=exec_ms,
            cert_ms=res_tight.cert_ms,
            total_ms=exec_ms + res_tight.cert_ms,
            n_identical_skipped=res_tight.n_identical_skipped,
            n_divergent_certified=res_tight.n_divergent_certified,
            n_aux_kernels_used=1,
            assumptions=sorted(
                set(res_tight.assumptions)
                | {f"in-kernel DSL auxiliary error accumulators ({self._aux_desc})"}
            ),
        )
