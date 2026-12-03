"""Agentic kernel optimizer settings (A1-A2) for RQ1.1: Understanding Semantic Drift.

Settings from Table 1 (Table/study_subject.tex):
  A1: KernelAgent-style 10-round search | Fused MatMul + ReLU | [-1, 1]^{MxK} x [-1, 1]^{KxN} | FP32
  A2: KernelAgent-style 20-round search | Conv2D + Bias       | [-1, 1]^{BxCxHxW}             | FP32

Note on reproducibility (documented in Section 3.3.1):
Because external LLM API credentials for meta-pytorch/KernelAgent are not required or assumed
in this self-contained evaluation environment, we implement a deterministic generate-verify-profile
Triton kernel search loop (10 rounds for A1, 20 rounds for A2) that mirrors KernelAgent's workflow:
each round proposes a candidate Triton kernel schedule (tiling, split-K, warp/stage configuration,
and fused epilogue), verifies numerical correctness against PyTorch eager on ordinary random inputs
using KernelAgent's standard tolerance (atol=1e-3, rtol=1e-3), benchmarks GPU latency with CUDA
events, and retains the fastest verified kernel as P'.
"""
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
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
from rq1_1.kernels_eval import _run_kernel_setting, _structured_gemm_candidates  # noqa: E402


AGENTIC_TOLERANCES = {
    "A1": 1e-5,   # FP32 (PyTorch assert_close default atol=1e-5)
    "A2": 1e-5,   # FP32 (PyTorch assert_close default atol=1e-5)
}


def _benchmark_cuda_ms(fn: Callable, inputs: Tuple[torch.Tensor, ...], warmup: int = 5, repeats: int = 20) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn(*inputs)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(repeats):
            start.record()
            fn(*inputs)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
    return float(np.median(times))


# ----------------------------------------------------------------------------
# A1: Fused MatMul + ReLU (10-round Triton kernel search, FP32)
# ----------------------------------------------------------------------------

def _make_triton_matmul_relu_candidate(
    block_m: int,
    block_n: int,
    block_k: int,
    split_k: int,
    num_warps: int,
    num_stages: int,
    reverse_k: bool = False,
):
    @triton.jit
    def _matmul_relu_kernel(
        A, B, C, M, N, K, k_per_split,
        sam, sak, sbk, sbn, scs, scm, scn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        APPLY_RELU: tl.constexpr,
        REVERSE_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)

        k_lo = pid_k * k_per_split
        k_hi = tl.minimum(k_lo + k_per_split, K)
        n_tiles = tl.cdiv(k_hi - k_lo, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ti in range(0, n_tiles):
            tile_idx = (n_tiles - 1 - ti) if REVERSE_K else ti
            k = k_lo + tile_idx * BLOCK_K
            kk = k + rk
            a = tl.load(
                A + rm[:, None] * sam + kk[None, :] * sak,
                mask=(rm[:, None] < M) & (kk[None, :] < k_hi),
                other=0.0,
            )
            b = tl.load(
                B + kk[:, None] * sbk + rn[None, :] * sbn,
                mask=(kk[:, None] < k_hi) & (rn[None, :] < N),
                other=0.0,
            )
            acc = tl.dot(a, b, acc, input_precision="ieee")

        if APPLY_RELU:
            acc = tl.maximum(acc, 0.0)

        c_ptr = C + pid_k * scs + rm[:, None] * scm + rn[None, :] * scn
        tl.store(c_ptr, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

    def run(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        M, K = a.shape
        _, N = b.shape
        c = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32)
        k_per = triton.cdiv(triton.cdiv(K, split_k), block_k) * block_k
        grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), split_k)
        _matmul_relu_kernel[grid](
            a, b, c, M, N, K, k_per,
            *a.stride(), *b.stride(), *c.stride(),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
            SPLIT_K=split_k, APPLY_RELU=(split_k == 1), REVERSE_K=reverse_k,
            num_warps=num_warps, num_stages=num_stages,
        )
        if split_k == 1:
            return c[0]
        return torch.relu(c.sum(dim=0))

    return run


def search_A1_kernel(
    M: int, N: int, K: int, ordinary_std: float, device: str = "cuda"
) -> Tuple[Callable, Callable, Dict[str, Any], float]:
    """10-round correctness-verified latency search for Fused MatMul + ReLU."""
    def ref_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.relu(torch.matmul(a, b))

    # 10-round candidate schedule pool (tiling, split-K, reverse-K, warps/stages)
    candidates = [
        {"round": 1, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 1, "num_warps": 4, "num_stages": 2, "reverse_k": False},
        {"round": 2, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 2, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 3, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 4, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 4, "block_m": 64, "block_n": 64, "block_k": 64, "split_k": 4, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 5, "block_m": 64, "block_n": 128, "block_k": 32, "split_k": 4, "num_warps": 8, "num_stages": 3, "reverse_k": False},
        {"round": 6, "block_m": 128, "block_n": 64, "block_k": 32, "split_k": 4, "num_warps": 8, "num_stages": 3, "reverse_k": False},
        {"round": 7, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 8, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 8, "block_m": 32, "block_n": 64, "block_k": 32, "split_k": 8, "num_warps": 4, "num_stages": 4, "reverse_k": False},
        {"round": 9, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 8, "num_warps": 4, "num_stages": 3, "reverse_k": True},
        {"round": 10, "block_m": 32, "block_n": 32, "block_k": 64, "split_k": 8, "num_warps": 4, "num_stages": 3, "reverse_k": False},
    ]

    gen = torch.Generator().manual_seed(SEED + 701)
    val_inputs = [
        (
            (torch.randn((M, K), generator=gen) * ordinary_std).clamp(-1.0, 1.0).to(device),
            (torch.randn((K, N), generator=gen) * ordinary_std).clamp(-1.0, 1.0).to(device),
        )
        for _ in range(5)
    ]

    t0 = time.time()
    best_fn = None
    best_cfg = None
    best_ms = float("inf")
    history = []

    for cfg in candidates:
        rec = dict(cfg)
        try:
            cand_fn = _make_triton_matmul_relu_candidate(
                block_m=cfg["block_m"],
                block_n=cfg["block_n"],
                block_k=cfg["block_k"],
                split_k=cfg["split_k"],
                num_warps=cfg["num_warps"],
                num_stages=cfg["num_stages"],
                reverse_k=cfg["reverse_k"],
            )
            max_val_err = 0.0
            passed = True
            with torch.no_grad():
                for a, b in val_inputs:
                    r = ref_fn(a, b)
                    o = cand_fn(a, b)
                    err = output_linf(r, o)
                    max_val_err = max(max_val_err, err)
                    if not torch.allclose(r, o, rtol=1e-3, atol=1e-3):
                        passed = False
            ms = _benchmark_cuda_ms(cand_fn, val_inputs[0]) if passed else float("inf")
            rec.update(passed=passed, val_max_abs_error=max_val_err, median_ms=round(ms, 4))
            if passed and ms < best_ms:
                best_ms = ms
                best_fn = cand_fn
                best_cfg = cfg
        except Exception as e:
            rec.update(passed=False, error=f"{type(e).__name__}: {str(e)[:120]}")
        history.append(rec)

    search_s = time.time() - t0
    assert best_fn is not None, "A1 search found no valid Triton kernel"
    ref_ms = _benchmark_cuda_ms(ref_fn, val_inputs[0])
    search_meta = {
        "rounds": len(candidates),
        "selected_config": best_cfg,
        "selected_median_ms": round(best_ms, 4),
        "ref_median_ms": round(ref_ms, 4),
        "round_history": history,
    }
    return ref_fn, best_fn, search_meta, search_s


# ----------------------------------------------------------------------------
# A2: Conv2D + Bias (20-round Triton implicit-GEMM kernel search, FP32)
# ----------------------------------------------------------------------------

def _make_triton_conv2d_bias_candidate(
    weight: torch.Tensor,
    bias: torch.Tensor,
    block_m: int,
    block_n: int,
    block_k: int,
    split_k: int,
    num_warps: int,
    num_stages: int,
    reverse_k: bool = False,
):
    # weight: [C_out, C_in, 3, 3] -> W_mat: [C_out, K_eff]
    C_out, C_in, KH, KW = weight.shape
    K_eff = C_in * KH * KW
    w_mat = weight.detach().reshape(C_out, K_eff).contiguous()
    b_vec = bias.detach().contiguous()

    @triton.jit
    def _conv2d_bias_gemm_kernel(
        W_ptr, Col_ptr, Bias_ptr, Out_ptr,
        M, N, K, k_per_split,
        sw_m, sw_k, sc_k, sc_n, so_s, so_m, so_n,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        ADD_BIAS: tl.constexpr,
        REVERSE_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)

        k_lo = pid_k * k_per_split
        k_hi = tl.minimum(k_lo + k_per_split, K)
        n_tiles = tl.cdiv(k_hi - k_lo, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ti in range(0, n_tiles):
            tile_idx = (n_tiles - 1 - ti) if REVERSE_K else ti
            k = k_lo + tile_idx * BLOCK_K
            kk = k + rk
            w_tile = tl.load(
                W_ptr + rm[:, None] * sw_m + kk[None, :] * sw_k,
                mask=(rm[:, None] < M) & (kk[None, :] < k_hi),
                other=0.0,
            )
            c_tile = tl.load(
                Col_ptr + kk[:, None] * sc_k + rn[None, :] * sc_n,
                mask=(kk[:, None] < k_hi) & (rn[None, :] < N),
                other=0.0,
            )
            acc = tl.dot(w_tile, c_tile, acc, input_precision="ieee")

        if ADD_BIAS:
            bv = tl.load(Bias_ptr + rm, mask=rm < M, other=0.0)
            acc = acc + bv[:, None]

        out_ptr = Out_ptr + pid_k * so_s + rm[:, None] * so_m + rn[None, :] * so_n
        tl.store(out_ptr, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

    def run(x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # im2col for 3x3 stride=1 padding=1 -> [B, K_eff, H*W] -> [K_eff, B*H*W]
        cols = F.unfold(x, kernel_size=(KH, KW), padding=1, stride=1)  # [B, K_eff, L]
        L = cols.shape[-1]
        col_mat = cols.permute(1, 0, 2).reshape(K_eff, B * L).contiguous()
        M = C_out
        N = B * L
        out_part = torch.empty((split_k, M, N), device=x.device, dtype=torch.float32)
        k_per = triton.cdiv(triton.cdiv(K_eff, split_k), block_k) * block_k
        grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), split_k)
        _conv2d_bias_gemm_kernel[grid](
            w_mat, col_mat, b_vec, out_part,
            M, N, K_eff, k_per,
            *w_mat.stride(), *col_mat.stride(), *out_part.stride(),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
            SPLIT_K=split_k, ADD_BIAS=(split_k == 1), REVERSE_K=reverse_k,
            num_warps=num_warps, num_stages=num_stages,
        )
        if split_k == 1:
            out_2d = out_part[0]
        else:
            out_2d = out_part.sum(dim=0) + b_vec[:, None]
        return out_2d.view(C_out, B, H, W).permute(1, 0, 2, 3).contiguous()

    return run


def search_A2_kernel(
    B: int, C_in: int, C_out: int, H: int, W: int, ordinary_std: float, device: str = "cuda"
) -> Tuple[Callable, Callable, torch.Tensor, torch.Tensor, Dict[str, Any], float]:
    """20-round correctness-verified latency search for Conv2D + Bias."""
    gen_w = torch.Generator().manual_seed(SEED + 801)
    # Standard Kaiming uniform initialization for 3x3 Conv2D
    bound = 1.0 / math.sqrt(C_in * 9)
    weight = (torch.rand((C_out, C_in, 3, 3), generator=gen_w) * 2.0 - 1.0).mul(bound).to(device)
    bias = (torch.rand((C_out,), generator=gen_w) * 2.0 - 1.0).mul(bound).to(device)

    def ref_fn(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, weight, bias, stride=1, padding=1)

    # 20-round candidate schedule pool
    candidates = [
        {"round": 1, "block_m": 32, "block_n": 32, "block_k": 32, "split_k": 1, "num_warps": 4, "num_stages": 2, "reverse_k": False},
        {"round": 2, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 1, "num_warps": 4, "num_stages": 2, "reverse_k": False},
        {"round": 3, "block_m": 64, "block_n": 128, "block_k": 32, "split_k": 1, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 4, "block_m": 128, "block_n": 64, "block_k": 32, "split_k": 1, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 5, "block_m": 64, "block_n": 64, "block_k": 64, "split_k": 1, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 6, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 2, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 7, "block_m": 64, "block_n": 128, "block_k": 32, "split_k": 2, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 8, "block_m": 64, "block_n": 128, "block_k": 32, "split_k": 2, "num_warps": 8, "num_stages": 3, "reverse_k": False},
        {"round": 9, "block_m": 128, "block_n": 64, "block_k": 32, "split_k": 2, "num_warps": 8, "num_stages": 3, "reverse_k": False},
        {"round": 10, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 4, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 11, "block_m": 64, "block_n": 128, "block_k": 32, "split_k": 4, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 12, "block_m": 64, "block_n": 128, "block_k": 32, "split_k": 4, "num_warps": 8, "num_stages": 3, "reverse_k": False},
        {"round": 13, "block_m": 32, "block_n": 128, "block_k": 32, "split_k": 4, "num_warps": 4, "num_stages": 4, "reverse_k": False},
        {"round": 14, "block_m": 64, "block_n": 64, "block_k": 64, "split_k": 4, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 15, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 8, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 16, "block_m": 32, "block_n": 64, "block_k": 32, "split_k": 8, "num_warps": 4, "num_stages": 3, "reverse_k": False},
        {"round": 17, "block_m": 64, "block_n": 128, "block_k": 32, "split_k": 1, "num_warps": 8, "num_stages": 4, "reverse_k": True},
        {"round": 18, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 2, "num_warps": 4, "num_stages": 3, "reverse_k": True},
        {"round": 19, "block_m": 64, "block_n": 64, "block_k": 32, "split_k": 4, "num_warps": 4, "num_stages": 3, "reverse_k": True},
        {"round": 20, "block_m": 32, "block_n": 128, "block_k": 64, "split_k": 2, "num_warps": 4, "num_stages": 3, "reverse_k": False},
    ]

    gen = torch.Generator().manual_seed(SEED + 802)
    val_inputs = [
        ((torch.randn((B, C_in, H, W), generator=gen) * ordinary_std).clamp(-1.0, 1.0).to(device),)
        for _ in range(5)
    ]

    t0 = time.time()
    best_fn = None
    best_cfg = None
    best_ms = float("inf")
    history = []

    for cfg in candidates:
        rec = dict(cfg)
        try:
            cand_fn = _make_triton_conv2d_bias_candidate(
                weight=weight,
                bias=bias,
                block_m=cfg["block_m"],
                block_n=cfg["block_n"],
                block_k=cfg["block_k"],
                split_k=cfg["split_k"],
                num_warps=cfg["num_warps"],
                num_stages=cfg["num_stages"],
                reverse_k=cfg["reverse_k"],
            )
            max_val_err = 0.0
            passed = True
            with torch.no_grad():
                for (x,) in val_inputs:
                    r = ref_fn(x)
                    o = cand_fn(x)
                    err = output_linf(r, o)
                    max_val_err = max(max_val_err, err)
                    if not torch.allclose(r, o, rtol=1e-3, atol=1e-3):
                        passed = False
            ms = _benchmark_cuda_ms(cand_fn, val_inputs[0]) if passed else float("inf")
            rec.update(passed=passed, val_max_abs_error=max_val_err, median_ms=round(ms, 4))
            if passed and ms < best_ms:
                best_ms = ms
                best_fn = cand_fn
                best_cfg = cfg
        except Exception as e:
            rec.update(passed=False, error=f"{type(e).__name__}: {str(e)[:120]}")
        history.append(rec)

    search_s = time.time() - t0
    assert best_fn is not None, "A2 search found no valid Triton kernel"
    ref_ms = _benchmark_cuda_ms(ref_fn, val_inputs[0])
    search_meta = {
        "rounds": len(candidates),
        "selected_config": best_cfg,
        "selected_median_ms": round(best_ms, 4),
        "ref_median_ms": round(ref_ms, 4),
        "round_history": history,
    }
    return ref_fn, best_fn, weight, bias, search_meta, search_s


def _structured_conv2d_candidates(
    domain: BoxDomain, gen: torch.Generator, weight_cpu: torch.Tensor
) -> List[Tuple[str, Tuple[torch.Tensor, ...]]]:
    sh = domain.shapes[0]  # (B, C_in, H, W)
    dt = domain.dtypes[0]
    B, C_in, H, W = sh
    cands: List[Tuple[str, Tuple[torch.Tensor, ...]]] = []

    # 1. Sign-aligned with filter channels to maximize partial sums before cancellation
    for oc in range(min(16, weight_cpu.shape[0])):
        # Tile 3x3 sign pattern of filter oc across spatial HxW
        w_sign = torch.sign(weight_cpu[oc])  # [C_in, 3, 3]
        w_sign = torch.where(w_sign == 0, torch.ones_like(w_sign), w_sign)
        x = torch.zeros(sh, dtype=dt)
        for dy in range(3):
            for dx in range(3):
                x[:, :, dy::3, dx::3] = w_sign[:, dy, dx].view(1, C_in, 1, 1)
        cands.append((f"filter_sign_aligned_{oc}", (x,)))

        # Half positive, half negative channels for cancellation
        x_cancel = x.clone()
        x_cancel[:, C_in // 2 :, :, :] = -x_cancel[:, C_in // 2 :, :, :]
        cands.append((f"filter_half_cancel_{oc}", (x_cancel,)))

    # 2. High-frequency spatial checkerboard (maximizes Winograd transform cancellation in cuDNN)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    chk = torch.where((yy + xx) % 2 == 0, torch.tensor(1.0, dtype=dt), torch.tensor(-1.0, dtype=dt))
    x_chk = chk.view(1, 1, H, W).expand(sh).clone()
    cands.append(("spatial_checkerboard", (x_chk,)))

    # Row-alternating and column-alternating +/-1
    row_alt = torch.where(yy % 2 == 0, torch.tensor(1.0, dtype=dt), torch.tensor(-1.0, dtype=dt)).view(1, 1, H, W).expand(sh).clone()
    col_alt = torch.where(xx % 2 == 0, torch.tensor(1.0, dtype=dt), torch.tensor(-1.0, dtype=dt)).view(1, 1, H, W).expand(sh).clone()
    cands.append(("row_alternating", (row_alt,)))
    cands.append(("col_alternating", (col_alt,)))

    # 3. Uniform +/-1 corners
    cands.append(("all_ones", (torch.ones(sh, dtype=dt),)))
    for i in range(12):
        xc = torch.where(torch.rand(sh, generator=gen) < 0.5, torch.tensor(-1.0, dtype=dt), torch.tensor(1.0, dtype=dt))
        cands.append((f"corner_conv_{i}", (xc,)))

    return cands


# ----------------------------------------------------------------------------
# Public runners A1, A2
# ----------------------------------------------------------------------------

def run_A1(
    ordinary_n: int = 500,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    witness_dir: str = os.path.join(ROOT, "results", "rq1_1", "witnesses"),
    device: str = "cuda",
) -> SettingResult:
    set_deterministic(SEED)
    strict_fp32()
    M, N, K = 256, 256, 2048
    ordinary_std = 1.0 / math.sqrt(K)
    domain = BoxDomain("A1_MatMulReLU_FP32", [(M, K), (K, N)], [torch.float32, torch.float32], -1.0, 1.0, has_batch_dim=False)
    ref_fn, opt_fn, search_meta, search_s = search_A1_kernel(M, N, K, ordinary_std, device=device)
    sel = search_meta["selected_config"]
    return _run_kernel_setting(
        setting_id="A1",
        layer="Agentic Optimizer",
        system="KernelAgent-Search",
        program="Fused MatMul + ReLU",
        input_domain_desc=f"[-1, 1]^{{{M}x{K}}} x [-1, 1]^{{{K}x{N}}}",
        opt_config=f"10-round Triton search -> best round {sel['round']} (BM={sel['block_m']}, BN={sel['block_n']}, BK={sel['block_k']}, split_k={sel['split_k']})",
        dtype_name="FP32",
        tolerance=AGENTIC_TOLERANCES["A1"],
        ordinary_std=ordinary_std,
        ref_fn=ref_fn,
        opt_fn=opt_fn,
        compile_s=search_s,
        domain=domain,
        ordinary_n=ordinary_n,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        structured_candidates_fn=lambda dom, g: _structured_gemm_candidates(dom, g, split_k=max(2, sel["split_k"])),
        witness_dir=witness_dir,
        device=device,
        notes=(
            "Strict FP32 (TF32 disabled). Deterministic 10-round Triton generate-verify-profile loop "
            "(validating candidates at atol=1e-3, rtol=1e-3 on ordinary inputs) replicating KernelAgent without external LLM API keys."
        ),
        extra={"search_meta": search_meta},
    )


def run_A2(
    ordinary_n: int = 500,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    witness_dir: str = os.path.join(ROOT, "results", "rq1_1", "witnesses"),
    device: str = "cuda",
) -> SettingResult:
    set_deterministic(SEED)
    strict_fp32()
    B, C_in, C_out, H, W = 1, 128, 128, 32, 32
    ordinary_std = 0.25
    domain = BoxDomain("A2_Conv2DBias_FP32", [(B, C_in, H, W)], [torch.float32], -1.0, 1.0, has_batch_dim=False)
    ref_fn, opt_fn, weight, bias, search_meta, search_s = search_A2_kernel(
        B, C_in, C_out, H, W, ordinary_std, device=device
    )
    sel = search_meta["selected_config"]
    w_cpu = weight.detach().cpu()
    return _run_kernel_setting(
        setting_id="A2",
        layer="Agentic Optimizer",
        system="KernelAgent-Search",
        program="Conv2D + Bias",
        input_domain_desc=f"[-1, 1]^{{{B}x{C_in}x{H}x{W}}} (3x3, C_out={C_out})",
        opt_config=f"20-round Triton search -> best round {sel['round']} (BM={sel['block_m']}, BN={sel['block_n']}, BK={sel['block_k']}, split_k={sel['split_k']})",
        dtype_name="FP32",
        tolerance=AGENTIC_TOLERANCES["A2"],
        ordinary_std=ordinary_std,
        ref_fn=ref_fn,
        opt_fn=opt_fn,
        compile_s=search_s,
        domain=domain,
        ordinary_n=ordinary_n,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        structured_candidates_fn=lambda dom, g: _structured_conv2d_candidates(dom, g, w_cpu),
        witness_dir=witness_dir,
        device=device,
        notes=(
            "Strict FP32 (TF32 disabled). Deterministic 20-round Triton generate-verify-profile loop "
            "(validating candidates at atol=1e-3, rtol=1e-3 on ordinary inputs) replicating KernelAgent without external LLM API keys."
        ),
        extra={"search_meta": search_meta},
    )


AGENTIC_RUNNERS = {
    "A1": run_A1,
    "A2": run_A2,
}
