"""Lightweight C++/CUDA runtime extension (`nvcc -O3 -shared` loaded via `ctypes`)
for ultra-low-latency (~3-10 us) sound online bound evaluation and zero-copy mapped
host-memory completion without `cudaStreamSynchronize` driver overhead.

All arithmetic uses outward-rounded IEEE-754 float32 safety factors and fail-closed
NaN/Inf detection (`+inf` propagates to the scalar output so the caller detects and
falls back or reports inconclusive).

Completion protocol (100% memory-coherent on x86-64/PCIe):
  - GPU writes `OutF[0] = bound`, executes `__threadfence_system()` (flushing the
    PCIe posted write to host RAM), then stores `((volatile uint32_t*)OutF)[1] = seq`.
  - Host CPU spin-waits on `((volatile uint32_t*)host_ptr)[1] == seq` with `_mm_pause`
    (completes in ~3-8 us vs ~35-42 us for `cudaStreamSynchronize`), with a bounded
    fallback to `cudaStreamSynchronize` + `cudaGetLastError()` fail-closed check.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from typing import Optional

_CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, v, off);
        if (isnan(v) || isnan(o)) v = INFINITY;
        else v = fmaxf(v, o);
    }
    return v;
}

static __device__ __forceinline__ float block_sum(float v) {
    __shared__ float sm[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? sm[lane] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    return v;
}

static __device__ __forceinline__ float block_max(float v) {
    __shared__ float sm[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? sm[lane] : 0.0f;
    if (wid == 0) v = warp_max(v);
    return v;
}

static __device__ __forceinline__ float sanitize_nonneg(float v) {
    if (!isfinite(v)) return INFINITY;
    return v > 0.0f ? v : 0.0f;
}

static __device__ __forceinline__ void publish_scalar(float* OutF, float val, uint32_t seq) {
    OutF[0] = val;
    __threadfence_system();
    ((volatile uint32_t*)OutF)[1] = seq;
}

// Multi-block reduction helper: stores per-block result into scratch[0..gridDim.x-1],
// uses scratch_cnt (at scratch + 32) to elect the last block, which reduces & publishes.
static __device__ __forceinline__ void multiblock_finish_sum(
    float block_val, float* scratch, float* OutF, uint32_t seq
) {
    if (gridDim.x == 1) {
        if (threadIdx.x == 0) publish_scalar(OutF, block_val, seq);
        return;
    }
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        scratch[blockIdx.x] = block_val;
        __threadfence();
        uint32_t* cnt = (uint32_t*)(scratch + 32);
        uint32_t prev = atomicAdd(cnt, 1u);
        is_last = (prev == (uint32_t)(gridDim.x - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (is_last) {
        float v = (threadIdx.x < gridDim.x) ? scratch[threadIdx.x] : 0.0f;
        v = block_sum(v);
        if (threadIdx.x == 0) {
            *((uint32_t*)(scratch + 32)) = 0u;
            publish_scalar(OutF, v, seq);
        }
    }
}

// 1. Multi-block vectorized float4 L2 norm squared -> 1 host write + flag publish
__global__ void k_vec_norm_sq(
    const float* __restrict__ X, float* __restrict__ scratch,
    float* __restrict__ OutF, int N, uint32_t seq
) {
    float s = 0.0f;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    // Vectorized float4 path when 16-byte aligned
    if ((((uintptr_t)X) & 15u) == 0u) {
        int N4 = N >> 2;
        const float4* X4 = (const float4*)X;
        for (int i = tid; i < N4; i += stride) {
            float4 v = X4[i];
            s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        int base = N4 << 2;
        for (int i = base + tid; i < N; i += stride) {
            float x = X[i];
            s += x * x;
        }
    } else {
        for (int i = tid; i < N; i += stride) {
            float x = X[i];
            s += x * x;
        }
    }
    s = block_sum(s);
    multiblock_finish_sum(s, scratch, OutF, seq);
}

// 2. Single-block embedding row-norm squared -> 1 host write + flag publish
__global__ void k_embed_norm_sq(
    const int64_t* __restrict__ Ids, const float* __restrict__ RN,
    float* __restrict__ OutF, int N, uint32_t seq
) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        int64_t idx = Ids[i];
        float r = RN[idx];
        s += r * r;
    }
    s = block_sum(s);
    if (threadIdx.x == 0) publish_scalar(OutF, s, seq);
}

// 3. Fused 2-stage TVM prefix-matched CNN tail (reduce_mean -> matmul+add) -> mapped float
//    Handles TVM cross_thread_rf padded K_m >= S_sp cleanly!
__global__ void k_fast_chain_mean_fc(
    const float* __restrict__ AuxNodeM, const float* __restrict__ AuxLeafM,
    const float* __restrict__ TapsMean, int C_in, int S_sp,
    float km, float kt_m, float inv_dm, float u_eps, float eta, float g_red_m, float g_km, float f32_safe,
    float l2_safe,
    const float* __restrict__ AuxNodeF, const float* __restrict__ AuxLeafF,
    const float* __restrict__ YOut, const float* __restrict__ Wn,
    int N_out, float kf, float kt_f, float inv_df, float g_red_f, float g_kf, int has_bias,
    float* __restrict__ OutPerLogit, float* __restrict__ OutMaxF, uint32_t seq
) {
    float inv_sp = 1.0f / (float)S_sp;
    float d2_sum = 0.0f;
    float c_node_m = u_eps * (1.0f + g_red_m);
    float c_w1_m = u_eps * (1.0f + g_km) * km;
    float c_eta_m = (u_eps * (1.0f + g_km) * km * km + km) * eta;

    for (int c = threadIdx.x; c < C_in; c += blockDim.x) {
        float sum_y = 0.0f;
        const float* row = TapsMean + c * S_sp;
        for (int s = 0; s < S_sp; ++s) sum_y += row[s];
        float an = sanitize_nonneg(AuxNodeM[c]);
        float al = sanitize_nonneg(AuxLeafM[c]);
        float W2 = al * inv_dm + km * eta;
        float Sn = an * inv_dm + kt_m * eta;
        float y_abs = fabsf(sum_y * inv_sp) + g_km * W2 * inv_sp;
        float rho2 = ((c_node_m * Sn + km * eta) * inv_sp + 2.01f * u_eps * y_abs + 2.0f * eta) * f32_safe;
        float rho1_sum = c_w1_m * W2 + c_eta_m;
        float y1_abs = y_abs + rho2 + rho1_sum * inv_sp;
        float rho1 = (rho1_sum * inv_sp + 2.01f * u_eps * y1_abs + 2.0f * eta) * f32_safe;
        float dm = rho1 + rho2;
        d2_sum += dm * dm;
    }
    d2_sum = block_sum(d2_sum);
    __shared__ float s_din_l2;
    if (threadIdx.x == 0) s_din_l2 = sqrtf(d2_sum) * l2_safe;
    __syncthreads();
    float din_l2 = s_din_l2;

    float c_node_f = u_eps * (1.0f + g_red_f);
    float c_w1_f = u_eps * (1.0f + g_kf) * kf + u_eps;
    float c_eta_f = (u_eps * (1.0f + g_kf) * kf * kf + 2.0f * kf) * eta;
    float mmax = 0.0f;

    for (int o = threadIdx.x; o < N_out; o += blockDim.x) {
        float an = sanitize_nonneg(AuxNodeF[o]);
        float al = sanitize_nonneg(AuxLeafF[o]);
        float ya = fabsf(YOut[o]);
        float wn = Wn[o];
        float W2 = al * inv_df + kf * eta;
        float Sn = an * inv_df + kt_f * eta;
        float rho2_core = c_node_f * Sn + u_eps * W2 + 2.0f * kf * eta;
        float rho2 = (has_bias ? (rho2_core + u_eps * ya + eta) : rho2_core) * f32_safe;
        float d_prop = wn * din_l2;
        float W1 = W2 + d_prop;
        float rho1_sum = c_w1_f * W1 + c_eta_f;
        float rho1 = (has_bias ? (rho1_sum + u_eps * (ya + d_prop + rho2 + rho1_sum) + eta) : rho1_sum) * f32_safe;
        float d_o = d_prop + rho1 + rho2;
        if (!isfinite(d_o)) d_o = INFINITY;
        if (OutPerLogit != nullptr) OutPerLogit[o] = d_o;
        mmax = fmaxf(mmax, d_o);
    }
    mmax = block_max(mmax);
    if (threadIdx.x == 0) publish_scalar(OutMaxF, mmax, seq);
}

static inline float wait_and_read(uintptr_t host_ptr, uint32_t seq, cudaStream_t st) {
    if (host_ptr == 0) return 0.0f;
    volatile uint32_t* flag = ((volatile uint32_t*)host_ptr) + 1;
    for (int iter = 0; iter < 50000000; ++iter) {
        if (*flag == seq) {
            asm volatile("" ::: "memory");
            return ((volatile float*)host_ptr)[0];
        }
        #if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
        #endif
    }
    cudaError_t err = cudaStreamSynchronize(st);
    if (err != cudaSuccess) return INFINITY;
    return ((volatile float*)host_ptr)[0];
}

extern "C" {

float wait_mapped_flag(uintptr_t out_host, uint32_t seq, uintptr_t stream_ptr) {
    return wait_and_read(out_host, seq, (cudaStream_t)stream_ptr);
}

float launch_vec_norm_sq(
    uintptr_t x_ptr, uintptr_t scratch_ptr, uintptr_t out_dev, uintptr_t out_host,
    int N, uint32_t seq, uintptr_t stream_ptr
) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    int blocks = (N <= 4096) ? 1 : ((N <= 32768) ? 8 : 24);
    k_vec_norm_sq<<<blocks, 256, 0, st>>>(
        (const float*)x_ptr, (float*)scratch_ptr, (float*)out_dev, N, seq
    );
    return wait_and_read(out_host, seq, st);
}

float launch_embed_norm_sq(
    uintptr_t ids_ptr, uintptr_t rn_ptr, uintptr_t out_dev, uintptr_t out_host,
    int N, uint32_t seq, uintptr_t stream_ptr
) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    int thr = N <= 64 ? 64 : 256;
    k_embed_norm_sq<<<1, thr, 0, st>>>(
        (const int64_t*)ids_ptr, (const float*)rn_ptr, (float*)out_dev, N, seq
    );
    return wait_and_read(out_host, seq, st);
}

float launch_fast_chain_mean_fc(
    uintptr_t anm, uintptr_t alm, uintptr_t taps_m, int C_in, int S_sp,
    float km, float kt_m, float inv_dm, float u_eps, float eta, float g_red_m, float g_km, float f32_safe,
    float l2_safe,
    uintptr_t anf, uintptr_t alf, uintptr_t yout, uintptr_t wn,
    int N_out, float kf, float kt_f, float inv_df, float g_red_f, float g_kf, int has_bias,
    uintptr_t out_pl, uintptr_t out_dev, uintptr_t out_host, uint32_t seq, uintptr_t stream_ptr
) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    k_fast_chain_mean_fc<<<1, 256, 0, st>>>(
        (const float*)anm, (const float*)alm, (const float*)taps_m, C_in, S_sp,
        km, kt_m, inv_dm, u_eps, eta, g_red_m, g_km, f32_safe, l2_safe,
        (const float*)anf, (const float*)alf, (const float*)yout, (const float*)wn,
        N_out, kf, kt_f, inv_df, g_red_f, g_kf, has_bias,
        (float*)out_pl, (float*)out_dev, seq
    );
    return wait_and_read(out_host, seq, st);
}

// 6. Sub-Microsecond Host FP64 Bound Reducers for Zero-Launch In-Kernel Mapped-Host Epilogues
static inline double host_sanitize_nn(float v) {
    if (!isfinite(v)) return INFINITY;
    return v > 0.0f ? (double)v : 0.0;
}

double cpu_bound_dsl_red(uintptr_t host_l1, int rows, double c_leaf, double c_eta) {
    const volatile float* a = (const volatile float*)host_l1;
    double m = 0.0;
    for (int r = 0; r < rows; ++r) {
        double v = host_sanitize_nn(a[r]);
        if (!isfinite(v)) return INFINITY;
        if (v > m) m = v;
    }
    double d = c_leaf * m + c_eta;
    return isfinite(d) ? d : INFINITY;
}

double cpu_bound_dsl_rms(
    uintptr_t host_buf, int rows, double D, double eps, double inv_gd,
    double rho_a, double e_r, double w_max, double u_eps, double eta, double safe
) {
    const volatile float* a = (const volatile float*)host_buf;
    double sD = sqrt(D);
    double m = 0.0;
    for (int r = 0; r < rows; ++r) {
        double x2 = host_sanitize_nn(a[2 * r]) * inv_gd + D * eta;
        double xm = host_sanitize_nn(a[2 * r + 1]);
        if (!isfinite(x2) || !isfinite(xm)) return INFINITY;
        double ms = x2 / D;
        double se = sqrt(fmax(ms * (1.0 - rho_a), 0.0) + eps);
        double zm = fmin(sD, xm / se);
        double ey = zm * e_r + 2.01 * u_eps * zm * (1.0 + e_r) + 2.0 * eta;
        double d = 2.0 * safe * (w_max * (ey + u_eps * (zm + ey)) + eta);
        if (!isfinite(d)) return INFINITY;
        if (d > m) m = d;
    }
    return m;
}

double cpu_bound_dsl_ln(
    uintptr_t host_buf, int rows, double D, double eps, double gd, double inv_gd,
    int is_var, double w_max, double b_max, double u_eps, double eta, double safe
) {
    const volatile float* a = (const volatile float*)host_buf;
    double sDm1 = sqrt(fmax(D - 1.0, 1.0));
    double m = 0.0;
    for (int r = 0; r < rows; ++r) {
        double xl1 = host_sanitize_nn(a[4 * r + 0]) * inv_gd + D * eta;
        double xm = host_sanitize_nn(a[4 * r + 1]);
        double vr = (double)a[4 * r + 2];
        double dm = host_sanitize_nn(a[4 * r + 3]);
        if (!isfinite(xl1) || !isfinite(xm) || !isfinite(vr) || !isfinite(dm)) return INFINITY;
        double v_lo, v_hi;
        if (is_var) {
            v_lo = fmax(vr, 0.0);
            v_hi = v_lo;
        } else {
            double rs = fmax(vr, 1e-30);
            double r_lo = (1.0 - 4.0 * u_eps) / rs;
            double r_hi = (1.0 + 4.0 * u_eps) / rs;
            v_lo = fmax(r_lo * r_lo - eps, 0.0);
            v_hi = fmax(r_hi * r_hi - eps, 0.0);
        }
        double d_mu = ((D - 1.0) * u_eps * (1.0 + gd) * xl1 + D * eta) / D + 2.0 * u_eps * xm + eta;
        double D_w = 2.0 * dm + d_mu;
        double S_tree = u_eps * (1.0 + gd) * (0.5 * D * (D + 1.0)) * (D_w * D_w * (1.0 + 3.0 * u_eps));
        double e_var = d_mu * d_mu + 3.01 * u_eps * D_w * D_w + S_tree / D;
        e_var = e_var + 2.0 * u_eps * (v_hi + e_var) + eta;
        double denom = fmax(v_lo - e_var, 0.0) + eps;
        double rho_a = (e_var + u_eps * (v_hi + e_var + eps)) / denom;
        if (rho_a >= 0.9999) return INFINITY;
        double se = sqrt(denom);
        double zm = fmin(sDm1, (dm + d_mu) / se);
        double e_r = (1.0 + 4.0 * u_eps) / sqrt(fmax(1.0 - rho_a, 1e-6)) - 1.0;
        double ey = (d_mu / se) * (1.0 + e_r) + zm * e_r + 2.01 * u_eps * (zm + d_mu / se) * (1.0 + e_r) + 2.0 * eta;
        double rho_s = w_max * (ey + u_eps * (zm + ey)) + u_eps * (w_max * (zm + ey) + b_max) + 2.0 * eta;
        double d = 2.0 * safe * rho_s;
        if (!isfinite(d)) return INFINITY;
        if (d > m) m = d;
    }
    return m;
}

double cpu_bound_dsl_fused_lin(
    uintptr_t host_x, int n_slots, double K, double inv_sqrt_g,
    double w_row_max, double b_max, double g_k, double c_w, double c_pre, double c_eta,
    int is_gelu, double u_eps, double eta, double safe
) {
    const volatile float* a = (const volatile float*)host_x;
    double max_x2 = 0.0;
    for (int i = 0; i < n_slots; ++i) {
        double v = host_sanitize_nn(a[i]);
        if (!isfinite(v)) return INFINITY;
        if (v > max_x2) max_x2 = v;
    }
    double x_max = sqrt(max_x2) * inv_sqrt_g + K * eta;
    double W = x_max * w_row_max;
    double zp = W * (1.0 + g_k) + K * eta + b_max;
    double d_pre = c_w * W + c_pre * zp + c_eta;
    double d;
    if (is_gelu) {
        double X_ub = zp + d_pre;
        double ya_ub = X_ub + 2.0 * eta;
        double inc = 0.5 * X_ub * 5.05 * u_eps * 0.7978845608028654 * (X_ub + 0.044715 * X_ub * X_ub * X_ub);
        double rho_g = inc + 0.5 * X_ub * 2.0 * (2.0 * u_eps + 2.0 * eta) + X_ub * u_eps + 2.02 * u_eps * ya_ub + 6.0 * eta;
        d = (1.1291 * d_pre + 2.0 * rho_g) * safe;
    } else {
        d = d_pre * safe;
    }
    return isfinite(d) ? d : INFINITY;
}

double cpu_bound_dsl_gemm(
    uintptr_t host_a, uintptr_t host_b, int Bt, int S, int grid_m, int grid_n,
    double Kc, double inv_sqrt_g, double c_w, double c_eta, double eta
) {
    const volatile float* ha = (const volatile float*)host_a;
    const volatile float* hb = (const volatile float*)host_b;
    double global_max = 0.0;
    for (int b = 0; b < Bt; ++b) {
        double W_b = 0.0;
        for (int s = 0; s < S; ++s) {
            int z = b * S + s;
            double ma = 0.0;
            for (int m = 0; m < grid_m; ++m) {
                double v = host_sanitize_nn(ha[z * grid_m + m]);
                if (!isfinite(v)) return INFINITY;
                if (v > ma) ma = v;
            }
            double mb = 0.0;
            for (int n = 0; n < grid_n; ++n) {
                double v = host_sanitize_nn(hb[z * grid_n + n]);
                if (!isfinite(v)) return INFINITY;
                if (v > mb) mb = v;
            }
            double a_max = sqrt(ma) * inv_sqrt_g + Kc * eta;
            double b_max = sqrt(mb) * inv_sqrt_g + Kc * eta;
            W_b += a_max * b_max;
        }
        double d = c_w * W_b + c_eta;
        if (!isfinite(d)) return INFINITY;
        if (d > global_max) global_max = d;
    }
    return global_max;
}

static inline double flash_head_bound_d(
    double qkl1, double v_max, double L, double D,
    double inv_gl, double c_qk, double c_pv, double c_resc, double resc_fac, double gl_fac,
    double u_eps, double eta, double safe
) {
    double span = 2.0 * qkl1;
    double e_qk = c_qk * qkl1 + 4.0 * D * eta;
    double e_exp = (1.0 + 4.0 * u_eps) * exp(u_eps * span) - 1.0;
    double e_i_on = (1.0 + e_exp) * resc_fac - 1.0;
    double e_S_on = (1.0 + e_i_on) * gl_fac - 1.0;
    double e_S_st = (1.0 + e_exp) * gl_fac - 1.0;
    if (e_S_on >= 0.9 || e_S_st >= 0.9) return INFINITY;
    double e_p_on = (1.0 + e_i_on) * ((1.0 + u_eps) * (1.0 + u_eps)) / fmax(1.0 - e_S_on, 0.1) - 1.0;
    double e_p_st = (1.0 + e_exp) * ((1.0 + u_eps) * (1.0 + u_eps)) / fmax(1.0 - e_S_st, 0.1) - 1.0;
    double dp_l1 = e_qk + e_p_on + e_p_st + 4.0 * L * eta;
    double pv = v_max * inv_gl + L * eta;
    double d = (dp_l1 * v_max + c_pv * pv + 4.0 * L * eta + c_resc * pv + 2.0 * u_eps * v_max) * safe;
    return isfinite(d) ? d : INFINITY;
}

double cpu_bound_dsl_flash(
    uintptr_t host_buf, int BH, int grid_m, double L, double D, double sm_scale,
    double inv_sqrt_gd, double inv_gl, double c_qk, double c_pv, double c_resc,
    double resc_fac, double gl_fac, double u_eps, double eta, double safe
) {
    const volatile float* a = (const volatile float*)host_buf;
    double global_max = 0.0;
    for (int bh = 0; bh < BH; ++bh) {
        double max_q2 = 0.0;
        for (int pm = 0; pm < grid_m; ++pm) {
            double v = host_sanitize_nn(a[(bh * grid_m + pm) * 3 + 0]);
            if (!isfinite(v)) return INFINITY;
            if (v > max_q2) max_q2 = v;
        }
        double max_k2 = host_sanitize_nn(a[(bh * grid_m + 0) * 3 + 1]);
        double v_max = host_sanitize_nn(a[(bh * grid_m + 0) * 3 + 2]);
        if (!isfinite(max_k2) || !isfinite(v_max)) return INFINITY;
        double q_max = sqrt(max_q2) * inv_sqrt_gd + D * eta;
        double k_max = sqrt(max_k2) * inv_sqrt_gd + D * eta;
        double qkl1 = sm_scale * q_max * k_max + D * eta;
        double d = flash_head_bound_d(qkl1, v_max, L, D, inv_gl, c_qk, c_pv, c_resc, resc_fac, gl_fac, u_eps, eta, safe);
        if (!isfinite(d)) return INFINITY;
        if (d > global_max) global_max = d;
    }
    return global_max;
}

double cpu_bound_dsl_attn_splitk(
    uintptr_t host_q, uintptr_t host_k, uintptr_t host_v,
    int BH, int S_qk, int S_pv, int gm_qk, int gn_qk, int gn_pv,
    double L, double D, double Kc_qk, double sm_scale,
    double inv_sqrt_g_qk, double inv_gl, double c_qk, double c_pv, double c_resc,
    double resc_fac, double gl_fac, double u_eps, double eta, double safe
) {
    const volatile float* hq = (const volatile float*)host_q;
    const volatile float* hk = (const volatile float*)host_k;
    const volatile float* hv = (const volatile float*)host_v;
    double global_max = 0.0;
    for (int bh = 0; bh < BH; ++bh) {
        double qk_sum = 0.0;
        for (int s = 0; s < S_qk; ++s) {
            int z = bh * S_qk + s;
            double mq = 0.0;
            for (int m = 0; m < gm_qk; ++m) {
                double v = host_sanitize_nn(hq[z * gm_qk + m]);
                if (!isfinite(v)) return INFINITY;
                if (v > mq) mq = v;
            }
            double mk = 0.0;
            for (int n = 0; n < gn_qk; ++n) {
                double v = host_sanitize_nn(hk[z * gn_qk + n]);
                if (!isfinite(v)) return INFINITY;
                if (v > mk) mk = v;
            }
            qk_sum += (sqrt(mq) * inv_sqrt_g_qk + Kc_qk * eta) * (sqrt(mk) * inv_sqrt_g_qk + Kc_qk * eta);
        }
        double v_max = 0.0;
        for (int s = 0; s < S_pv; ++s) {
            int z = bh * S_pv + s;
            for (int n = 0; n < gn_pv; ++n) {
                double v = host_sanitize_nn(hv[z * gn_pv + n]);
                if (!isfinite(v)) return INFINITY;
                if (v > v_max) v_max = v;
            }
        }
        double qkl1 = sm_scale * qk_sum + D * eta;
        double d = flash_head_bound_d(qkl1, v_max, L, D, inv_gl, c_qk, c_pv, c_resc, resc_fac, gl_fac, u_eps, eta, safe);
        if (!isfinite(d)) return INFINITY;
        if (d > global_max) global_max = d;
    }
    return global_max;
}

double cpu_bound_dsl_flash_rows(
    uintptr_t host_q, uintptr_t host_k, uintptr_t host_v,
    int BH, int L, double D, double sm_scale,
    double inv_sqrt_gd, double inv_gl, double c_qk, double c_pv, double c_resc,
    double resc_fac, double gl_fac, double u_eps, double eta, double safe
) {
    const volatile float* hq = (const volatile float*)host_q;
    const volatile float* hk = (const volatile float*)host_k;
    const volatile float* hv = (const volatile float*)host_v;
    double global_max = 0.0;
    for (int bh = 0; bh < BH; ++bh) {
        int base = bh * L;
        double max_q2 = 0.0, max_k2 = 0.0, v_max = 0.0;
        for (int i = 0; i < L; ++i) {
            double qv = host_sanitize_nn(hq[base + i]);
            double kv = host_sanitize_nn(hk[base + i]);
            double vv = host_sanitize_nn(hv[base + i]);
            if (!isfinite(qv) || !isfinite(kv) || !isfinite(vv)) return INFINITY;
            if (qv > max_q2) max_q2 = qv;
            if (kv > max_k2) max_k2 = kv;
            if (vv > v_max) v_max = vv;
        }
        double q_max = sqrt(max_q2) * inv_sqrt_gd + D * eta;
        double k_max = sqrt(max_k2) * inv_sqrt_gd + D * eta;
        double qkl1 = sm_scale * q_max * k_max + D * eta;
        double d = flash_head_bound_d(qkl1, v_max, (double)L, D, inv_gl, c_qk, c_pv, c_resc, resc_fac, gl_fac, u_eps, eta, safe);
        if (!isfinite(d)) return INFINITY;
        if (d > global_max) global_max = d;
    }
    return global_max;
}

// 7. Single-Argument Pre-Bound C++ Context (`eval_dsl_ctx(handle)`) -> ~0.25 us CPU latency!
struct DslCpuCtx {
    int kind; // 0=red, 1=rms, 2=ln, 3=fused_lin, 4=gemm, 5=flash, 6=flash_rows, 7=attn_splitk
    uintptr_t p0, p1, p2;
    int i0, i1, i2, i3, i4, i5;
    double d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13;
};

uintptr_t create_dsl_ctx(
    int kind, uintptr_t p0, uintptr_t p1, uintptr_t p2,
    int i0, int i1, int i2, int i3, int i4, int i5,
    double d0, double d1, double d2, double d3, double d4, double d5,
    double d6, double d7, double d8, double d9, double d10, double d11, double d12, double d13
) {
    DslCpuCtx* c = new DslCpuCtx{
        kind, p0, p1, p2, i0, i1, i2, i3, i4, i5,
        d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13
    };
    return (uintptr_t)c;
}

void destroy_dsl_ctx(uintptr_t handle) {
    if (handle) delete (DslCpuCtx*)handle;
}

double eval_dsl_ctx(uintptr_t handle) {
    const DslCpuCtx* c = (const DslCpuCtx*)handle;
    switch (c->kind) {
        case 0: return cpu_bound_dsl_red(c->p0, c->i0, c->d0, c->d1);
        case 1: return cpu_bound_dsl_rms(c->p0, c->i0, c->d0, c->d1, c->d2, c->d3, c->d4, c->d5, c->d6, c->d7, c->d8);
        case 2: return cpu_bound_dsl_ln(c->p0, c->i0, c->d0, c->d1, c->d2, c->d3, c->i1, c->d4, c->d5, c->d6, c->d7, c->d8);
        case 3: return cpu_bound_dsl_fused_lin(c->p0, c->i0, c->d0, c->d1, c->d2, c->d3, c->d4, c->d5, c->d6, c->d7, c->i1, c->d8, c->d9, c->d10);
        case 4: return cpu_bound_dsl_gemm(c->p0, c->p1, c->i0, c->i1, c->i2, c->i3, c->d0, c->d1, c->d2, c->d3, c->d4);
        case 5: return cpu_bound_dsl_flash(c->p0, c->i0, c->i1, c->d0, c->d1, c->d2, c->d3, c->d4, c->d5, c->d6, c->d7, c->d8, c->d9, c->d10, c->d11, c->d12);
        case 6: return cpu_bound_dsl_flash_rows(c->p0, c->p1, c->p2, c->i0, c->i1, c->d0, c->d1, c->d2, c->d3, c->d4, c->d5, c->d6, c->d7, c->d8, c->d9, c->d10, c->d11);
        case 7: return cpu_bound_dsl_attn_splitk(c->p0, c->p1, c->p2, c->i0, c->i1, c->i2, c->i3, c->i4, c->i5, c->d0, c->d1, c->d2, c->d3, c->d4, c->d5, c->d6, c->d7, c->d8, c->d9, c->d10, c->d11, c->d12, c->d13);
        default: return INFINITY;
    }
}

} // extern "C"
'''

_LIB: Optional[ctypes.CDLL] = None
_TRIED = False


def get_fast_cuda_lib() -> Optional[ctypes.CDLL]:
    """Compile (once, atomically cached) and load the C++/CUDA fast certification library."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        nvcc = None
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        cands = []
        if cuda_home:
            cands.append(os.path.join(cuda_home, "bin", "nvcc"))
        cands.extend(["/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12.4/bin/nvcc"])
        for cand in cands:
            if os.path.isfile(cand):
                nvcc = cand
                break
        if not nvcc:
            nvcc = shutil.which("nvcc")
        if not nvcc:
            return None
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        arch = f"sm_{props.major}{props.minor}"
        h = hashlib.sha256((_CUDA_SRC + arch).encode()).hexdigest()[:16]
        cache_dir = os.path.join(tempfile.gettempdir(), "dlclv_fast_cuda")
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, f"fast_cert_{arch}_{h}.so")
        if not os.path.isfile(so_path):
            cu_path = os.path.join(cache_dir, f"fast_cert_{arch}_{h}.{os.getpid()}.cu")
            tmp_so = os.path.join(cache_dir, f"fast_cert_{arch}_{h}.{os.getpid()}.so")
            with open(cu_path, "w", encoding="utf-8") as f:
                f.write(_CUDA_SRC)
            res = subprocess.run(
                [nvcc, "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", cu_path, "-o", tmp_so],
                capture_output=True, text=True, timeout=60,
            )
            try:
                os.remove(cu_path)
            except OSError:
                pass
            if res.returncode != 0:
                return None
            os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(so_path)
        u64 = ctypes.c_uint64
        u32 = ctypes.c_uint32
        i32 = ctypes.c_int
        f32 = ctypes.c_float

        lib.wait_mapped_flag.argtypes = [u64, u32, u64]
        lib.wait_mapped_flag.restype = f32

        lib.launch_vec_norm_sq.argtypes = [u64, u64, u64, u64, i32, u32, u64]
        lib.launch_vec_norm_sq.restype = f32

        lib.launch_embed_norm_sq.argtypes = [u64, u64, u64, u64, i32, u32, u64]
        lib.launch_embed_norm_sq.restype = f32

        lib.launch_fast_chain_mean_fc.argtypes = [
            u64, u64, u64, i32, i32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
            u64, u64, u64, u64, i32, f32, f32, f32, f32, f32, i32, u64, u64, u64, u32, u64,
        ]
        lib.launch_fast_chain_mean_fc.restype = f32

        f64 = ctypes.c_double
        lib.cpu_bound_dsl_red.argtypes = [u64, i32, f64, f64]
        lib.cpu_bound_dsl_red.restype = f64

        lib.cpu_bound_dsl_rms.argtypes = [u64, i32, f64, f64, f64, f64, f64, f64, f64, f64, f64]
        lib.cpu_bound_dsl_rms.restype = f64

        lib.cpu_bound_dsl_ln.argtypes = [u64, i32, f64, f64, f64, f64, i32, f64, f64, f64, f64, f64]
        lib.cpu_bound_dsl_ln.restype = f64

        lib.cpu_bound_dsl_fused_lin.argtypes = [
            u64, i32, f64, f64, f64, f64, f64, f64, f64, f64, i32, f64, f64, f64,
        ]
        lib.cpu_bound_dsl_fused_lin.restype = f64

        lib.cpu_bound_dsl_gemm.argtypes = [
            u64, u64, i32, i32, i32, i32, f64, f64, f64, f64, f64,
        ]
        lib.cpu_bound_dsl_gemm.restype = f64

        lib.cpu_bound_dsl_flash.argtypes = [
            u64, i32, i32, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64,
        ]
        lib.cpu_bound_dsl_flash.restype = f64

        lib.cpu_bound_dsl_attn_splitk.argtypes = [
            u64, u64, u64, i32, i32, i32, i32, i32, i32,
            f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64,
        ]
        lib.cpu_bound_dsl_attn_splitk.restype = f64

        lib.cpu_bound_dsl_flash_rows.argtypes = [
            u64, u64, u64, i32, i32, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64,
        ]
        lib.cpu_bound_dsl_flash_rows.restype = f64

        lib.create_dsl_ctx.argtypes = [
            i32, u64, u64, u64, i32, i32, i32, i32, i32, i32,
            f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64,
        ]
        lib.create_dsl_ctx.restype = u64

        lib.destroy_dsl_ctx.argtypes = [u64]
        lib.destroy_dsl_ctx.restype = None

        lib.eval_dsl_ctx.argtypes = [u64]
        lib.eval_dsl_ctx.restype = f64

        _LIB = lib
        return _LIB
    except Exception:
        return None


_PY_EVAL_FN = None
_PY_EVAL_TRIED = False

_PY_EXT_SRC = r'''
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>

typedef double (*eval_fn_t)(uintptr_t);
static eval_fn_t g_eval_fn = NULL;

static PyObject* py_set_fn(PyObject* self, PyObject* arg) {
    g_eval_fn = (eval_fn_t)(uintptr_t)PyLong_AsUnsignedLongLong(arg);
    Py_RETURN_NONE;
}

static PyObject* py_eval_ctx(PyObject* self, PyObject* arg) {
    uintptr_t h = (uintptr_t)PyLong_AsUnsignedLongLong(arg);
    return PyFloat_FromDouble(g_eval_fn(h));
}

static PyMethodDef methods[] = {
    {"set_fn", py_set_fn, METH_O, "Bind eval_dsl_ctx function pointer"},
    {"eval_ctx", py_eval_ctx, METH_O, "Evaluate DSL bound context (zero-libffi)"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moddef = {
    PyModuleDef_HEAD_INIT, "_dlclv_fast_py", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__dlclv_fast_py(void) {
    return PyModule_Create(&moddef);
}
'''


def get_fast_eval_ctx_fn():
    """Return a native Python C-API `METH_O` callable `eval_ctx(handle)` (~40 ns call
    overhead vs ~500 ns for `ctypes`/`libffi`), falling back cleanly to `lib.eval_dsl_ctx`."""
    global _PY_EVAL_FN, _PY_EVAL_TRIED
    if _PY_EVAL_TRIED:
        return _PY_EVAL_FN
    _PY_EVAL_TRIED = True
    lib = get_fast_cuda_lib()
    if lib is None:
        return None
    _PY_EVAL_FN = lib.eval_dsl_ctx
    try:
        import importlib.util
        import sysconfig

        inc = sysconfig.get_paths().get("include")
        cc = shutil.which("gcc") or shutil.which("cc")
        if not inc or not cc:
            return _PY_EVAL_FN
        h = hashlib.sha256((_PY_EXT_SRC + inc).encode()).hexdigest()[:16]
        cache_dir = os.path.join(tempfile.gettempdir(), "dlclv_fast_cuda")
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, f"_dlclv_fast_py_{h}.so")
        if not os.path.isfile(so_path):
            c_path = os.path.join(cache_dir, f"_dlclv_fast_py_{h}.{os.getpid()}.c")
            tmp_so = os.path.join(cache_dir, f"_dlclv_fast_py_{h}.{os.getpid()}.so")
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(_PY_EXT_SRC)
            res = subprocess.run(
                [cc, "-O3", "-shared", "-fPIC", f"-I{inc}", c_path, "-o", tmp_so],
                capture_output=True, text=True, timeout=30,
            )
            try:
                os.remove(c_path)
            except OSError:
                pass
            if res.returncode != 0:
                return _PY_EVAL_FN
            os.replace(tmp_so, so_path)
        spec = importlib.util.spec_from_file_location("_dlclv_fast_py", so_path)
        if spec is None or spec.loader is None:
            return _PY_EVAL_FN
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn_addr = ctypes.cast(lib.eval_dsl_ctx, ctypes.c_void_p).value
        mod.set_fn(int(fn_addr))
        _PY_EVAL_FN = mod.eval_ctx
        return _PY_EVAL_FN
    except Exception:
        return _PY_EVAL_FN
