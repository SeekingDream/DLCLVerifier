# Semantic Drift Certification Evaluation (RQ1, RQ2, RQ3)

This directory contains the reproducible evaluation harness, persistent compilation cache, crash-safe checkpointing infrastructure, and final experimental results (`RQ1.csv`, `RQ2.csv`, `RQ3.csv`) for evaluating the per-sample semantic drift certification algorithm across **compiler-based optimizations** (PyTorch Eager, TVM Relax, IREE MLIR, ONNX Runtime) and **language-based GPU kernel optimizations** (Triton, TileLang).

---

## 1. Research Objectives and Experimental Methodology

All experiments evaluate **per-sample semantic drift certification** (with full white-box compiler/kernel instrumentation across every white-box setting) for three research questions:

### RQ1 — Soundness (`RQ1.csv`)
- **Objective:** Empirically validate whether the certified upper bound consistently covers the maximum numerical discrepancy observed between the reference program $P$ and optimized program $P'$ under extensive differential fuzzing.
- **Methodology:**
  1. Construct the valid input domain $\mathcal{D}$ for each subject (continuous box for CV models and GPU kernels; bounded integer token sequences for NLP models).
  2. Perform multi-stage differential fuzzing over $\mathcal{D}$ combining structured adversarial patterns, large-scale batched random sampling, and gradient-based search (PGD) for differentiable continuous subjects.
  3. Select the top-discrepancy discovered inputs (plus the global worst input and diverse random/corner samples) and compute the **per-sample certified upper bound** via `RuntimeCertifier` (compiler models) or `DSLRuntimeCertifier` (Triton/TileLang kernels).
  4. Compare the observed $L_\infty$ discrepancy against the certified upper bound on every certified sample and record any violation.
- **Empirical Soundness Validation vs. Theoretical Soundness Guarantee:**
  - *Theoretical soundness* is established mathematically by sound IEEE-754 floating-point error models (unit roundoff $u = 2^{-24}$, underflow $\eta = 2^{-149}$, CUDA transcendental ULP tables, summation-tree/reduction-order error bounds, and fail-closed `InconclusiveError` checks whenever assumptions cannot be proven).
  - *Empirical soundness validation (RQ1)* stress-tests both the implementation and the mathematical model against thousands of adversarial, random, and gradient-maximized inputs. Passing RQ1 with zero bound violations provides strong empirical corroboration, while **not** replacing the theoretical soundness proof (fuzzing cannot exhaustively cover an uncountable continuous domain).

### RQ2 — Tightness (`RQ2.csv`)
- **Objective:** Measure how close the certified upper bound is to the exact maximum numerical discrepancy over restricted input domains where exhaustive enumeration is tractable.
- **Methodology:**
  1. Fix all input dimensions except $k \in \{1, 2, 3\}$ selected variable dimensions.
  2. Define an explicit finite grid of $M$ admissible values per variable dimension, yielding $M^k$ discrete input points.
  3. Exhaustively evaluate $P$ and $P'$ on all $M^k$ points in GPU batches to compute the exact enumerated maximum discrepancy $d_{\text{enum}}$.
  4. Construct the **exact matching restricted `InputDomain`** (`l_i = u_i = c_i` on every fixed dimension $i$, and `[l_j, u_j]` on every variable dimension $j$) and recompute the certified upper bound $B_{\text{cert}}$ via `TensorProgramCertifier`.
  5. Repeat each $(k)$ across **2 independent trials** (`trial_id` $\in \{0, 1\}$) using different variable coordinates and different fixed base values to reduce selection bias.
- **Continuous Interval Certification vs. Discrete Grid Enumeration:**
  - For continuous CV models ($[0, 1]$) and GPU kernels ($[-1, 1]$), `TensorProgramCertifier` certifies the **entire continuous sub-box** $[l_j, u_j]^k$, whereas enumeration evaluates a finite $M^k$ discrete grid (`linspace(l_j, u_j, M)`). Because the true continuous supremum satisfies $\sup_{x \in \text{box}} \|P(x)-P'(x)\|_\infty \ge \max_{x \in \text{grid}} \|P(x)-P'(x)\|_\infty$, a portion of the reported tightness ratio reflects continuous-over-discrete coverage rather than pure relaxation looseness. This distinction is recorded explicitly in the `domain_continuous_vs_discrete` column (`continuous_interval_vs_discrete_grid` vs. `exact_discrete_integer_interval` for integer token domains).
- **Tightness Ratio and Zero-Denominator Handling:**
  $$\text{Tightness Ratio} = \frac{B_{\text{cert}}}{d_{\text{enum}}}$$
  Closer to $1.0$ indicates a tighter bound. Whenever $d_{\text{enum}} = 0$, `zero_denom_flag` is set to `True`, and `tightness_ratio` is recorded explicitly as `1.0` if $B_{\text{cert}} = 0$ or `inf` if $B_{\text{cert}} > 0$ (never silently dropped or divided by zero).

### RQ3 — Scalability and Efficiency (`RQ3.csv`)
- **Objective:** Quantify computational overhead and memory scaling across model sizes, kernel input sizes, compiler/DSL systems, and certification settings.
- **Measured Components (separated cleanly):**
  1. **Compilation/optimization overhead:** `compile_time_p1_s_mean`, `compile_time_p2_s_mean`, `compile_time_total_s_mean` (recorded during initial cold compilation and reused via persistent disk cache).
  2. **Certification preparation overhead:** `cert_prepare_time_s_mean` (graph extraction, structural matching, divergence classification, white-box kernel instrumentation compilation + compile-time bit-identity & aux non-negativity/determinism verification, and precomputed operator-norm / 64-point monotone LUT compilation).
  3. **Online per-sample certification overhead:** Measured after warmup across `num_repeats = 5` synchronized repeats (mean $\pm$ std):
     - `runtime_exec_ms_mean`: primary uninstrumented program execution time.
     - `runtime_cert_fast_ms_mean`: **ultra-low-overhead sound online certification (`mode="fast"`)**, using:
       - Custom compiled CUDA extension ([fast_cuda.py](../src/dlclv/fast_cuda.py)) with vectorized `float4` multi-block input norm kernels, a fused 2-stage TVM CNN tail kernel (`k_fast_chain_mean_fc`), and zero-copy pipelined DSL bound reductions (`k_dsl_*`).
       - Dedicated non-blocking CUDA stream concurrency + `__threadfence_system()` mapped-pinned sequence spin-wait (`MappedPinnedScalar` / `CompiledNormCertifier` in [fast_cert.py](../src/dlclv/fast_cert.py)), eliminating `cudaStreamSynchronize` driver waits and per-layer Python overhead.
       - FMA-preserving TVM TIR auxiliary instrumentation (`_tir_fabs_no_cse` in [runtime_cert.py](../src/dlclv/runtime_cert.py), v3 cache) guaranteeing bit-identical primary outputs (`torch.equal`) with compile-time aux non-negativity and determinism verification.
     - `runtime_cert_tight_ms_mean` / `cert_time_s_mean`: online tight certification (`mode="tight"`), intersecting instrumented bounds with full per-sample `BacksubAnalyzer`.
  4. **End-to-end overhead:** `end_to_end_time_s_mean = compile_time_total_s + cert_prepare_time_s + cert_time_s`.
  5. **Memory & Ratios:** Peak CPU RSS (`peak_cpu_mb_mean`), peak GPU allocated memory (`peak_gpu_mb_mean`), and `cert_to_compile_ratio = (cert_prepare_time_s + cert_time_s) / compile_time_total_s`.

### Per-Logit Top-1 Prediction-Flip Invariance (`Prediction_Flip.csv`)
- **Objective:** Evaluate whether certified per-output-logit bounds $b \in \mathbb{R}_{\ge 0}^C$ prove that an optimized program $P'$ cannot flip the top-1 argmax prediction relative to reference $P$ (`run_pred_flip.py`).
- **Soundness Criterion:** Let $y = P'(x) \in \mathbb{R}^C$ with top-1 class $c^* = \arg\max_c y_c$ and runner-up $c_2 = \arg\max_{c \ne c^*} y_c$. Since $|P(x)_c - y_c| \le b_c$ for every class $c$, a top-1 prediction flip is **mathematically impossible** whenever:
  $$\min_{c \ne c^*} \big((y_{c^*} - y_c) - (b_{c^*} + b_c)\big) > 0.$$
  We compare this exact **per-logit criterion** against the uniform $L_\infty$ criterion ($y_{c^*} - y_{c_2} > 2 \|b\|_\infty$) and single-bound margin ($y_{c^*} - y_{c_2} > \|b\|_\infty$), while verifying per-logit soundness $|P(x)_c - P'(x)_c| \le b_c$ across every class and sample.

---

## 2. Evaluation Subjects and Selection Criteria

### 2.1 Compiler-Based Optimization (13 Models $\times$ 7 Settings)

Models were selected from `utils.py` (plus two compact controlled reference architectures, `LeNet-5` and `TinyTransformer-2L`) to span **Computer Vision (CV)** and **Natural Language Processing (NLP)** across 3.5 orders of magnitude in parameter count (`62K`–`134.5M`), spatial/sequence resolutions (`32×32` to `224×224`, `L=32` to `L=128`), and operator compositions (standard Conv+ReLU, Fire/concat modules, depthwise-separable Conv+Hardtanh, residual bottlenecks, multi-head self-attention, LayerNorm, Softmax, GELU):

| Subject ID | Model | Category | Input Shape | Params | RQs |
|---|---|---|---|---:|---|
| `lenet5_32` | LeNet-5 | CV | `(1, 3, 32, 32)` | 285,226 | RQ1, RQ2, RQ3 |
| `squeezenet_1_1_224` | SqueezeNet-1.1 | CV | `(1, 3, 224, 224)` | 1,235,496 | RQ1, RQ2, RQ3 |
| `mobilenet_v2_224` | MobileNetV2 | CV | `(1, 3, 224, 224)` | 3,504,872 | RQ1, RQ2, RQ3 |
| `resnet18_64` | ResNet-18 (64×64) | CV | `(1, 3, 64, 64)` | 11,689,512 | RQ1, RQ2, RQ3 |
| `resnet18_224` | ResNet-18 (224×224) | CV | `(1, 3, 224, 224)` | 11,689,512 | RQ1, RQ2, RQ3 |
| `resnet50_224` | ResNet-50 | CV | `(1, 3, 224, 224)` | 25,557,032 | RQ1, RQ2, RQ3 |
| `vit_b_16_224` | ViT-B/16 | CV | `(1, 3, 224, 224)` | 86,567,656 | RQ1, RQ2, RQ3 |
| `tiny_nlp_transformer_s32` | TinyTransformer-2L (L=32) | NLP | `(1, 32)` tokens | 1,316,098 | RQ1, RQ2, RQ3 |
| `all_minilm_l6_v2_s32` | all-MiniLM-L6-v2 (L=32) | NLP | `(1, 32)` tokens | 22,713,216 | RQ1, RQ2, RQ3 |
| `all_minilm_l6_v2_s128` | all-MiniLM-L6-v2 (L=128) | NLP | `(1, 128)` tokens | 22,713,216 | RQ3 |
| `distilbert_sst2_s32` | DistilBERT-SST2 (L=32) | NLP | `(1, 32)` tokens | 66,955,010 | RQ1, RQ2, RQ3 |
| `gpt2_s32` | GPT-2 (L=32) | NLP | `(1, 32)` tokens | 124,439,808 | RQ1, RQ2, RQ3 |
| `smollm2_135m_s32` | SmolLM2-135M (L=32) | NLP | `(1, 32)` tokens | 134,515,008 | RQ1, RQ3 |

#### Certification Settings and TVM Optimization Pass Configurations

| Setting ID | Mode | Reference $P$ | Optimized $P'$ | Documented Compiler Passes & Schedule |
|---|---|---|---|---|
| `bb_eager_vs_tvm` | Black-box | PyTorch Eager | TVM (`opt3`) | PyTorch Eager FP32 (TF32=off, cuDNN deterministic) vs. TVM Relax `opt_level=3, fuse=True, schedule="reduction"` |
| `wb_tvm_opt0_vs_opt3` | White-box (Instrumented) | TVM (`opt0`) | TVM (`opt3`) | **Opt-A (`opt0_nofuse_fallback`):** `opt_level=0, fuse=False` (`LegalizeOps` $\to$ `dlight.gpu.Fallback`, unfused kernels, serial per-thread reductions) vs. **Opt-B (`opt3_fuse_reduction`):** `opt_level=3, fuse=True` (`LegalizeOps` $\to$ `AnnotateTIROpPattern` $\to$ `FoldConstant` $\to$ `FuseOps` $\to$ `FuseTIR` $\to$ `DeadCodeElimination` $\to$ `dlight.gpu.{Reduction, GeneralReduction, Fallback}`) |
| `wb_tvm_opt2_vs_opt3` | White-box (Instrumented) | TVM (`opt2`) | TVM (`opt3`) | **Opt-A (`opt2_fuse_fallback`):** `opt_level=2, fuse=True` (`LegalizeOps` $\to$ `AnnotateTIROpPattern` $\to$ `FoldConstant` $\to$ `FuseOps` $\to$ `FuseTIR` $\to$ `dlight.gpu.Fallback`) vs. **Opt-B (`opt3_fuse_reduction`):** adds `DeadCodeElimination` + parallel warp-shuffle `dlight.gpu.{Reduction, GeneralReduction}` |
| `bb_eager_vs_mlir` | Black-box | PyTorch Eager | MLIR (IREE CUDA O3) | PyTorch Eager FP32 (TF32=off, cuDNN deterministic) vs. IREE MLIR `3.14.0` (ONNX opset 17 $\to$ `torch`/`linalg`/`gpu`/`nvvm` MLIR $\to$ CUDA `sm_89` VMFB, `--iree-opt-level=O3`) |
| `wb_tvm_vs_mlir` | White-box | TVM (`opt3`) | MLIR (IREE CUDA O3) | Cross-compiler certification: TVM Relax `opt_level=3, fuse=True, schedule="reduction"` vs. IREE MLIR `3.14.0` CUDA `sm_89` `O3` |
| `bb_eager_vs_ort` | Black-box | PyTorch Eager | ONNX Runtime (`all`) | PyTorch Eager FP32 (TF32=off) vs. ONNX Runtime `1.21.1` CUDA EP (`ORT_ENABLE_ALL`, `use_tf32=0`, `conv_algo_search=EXHAUSTIVE`) |
| `wb_ort_disable_vs_all` | White-box | ONNX Runtime (`disable`) | ONNX Runtime (`all`) | ONNX Runtime `1.21.1` CUDA EP `ORT_DISABLE_ALL` vs. `ORT_ENABLE_ALL` (using `OnnxFrontend` directly on `ort_optimized_{level}.onnx` for the 8 exact-matchable models and `TorchExportFrontend` with conservative `weight_folding=True` accounting on the 5 scalar-folded NLP models) |

All white-box TVM settings run with `instrument_kernels=True` in `RuntimeCertifier` (instrumenting divergent TVM Scheduled-TIR + Relax blocks and persistently caching the compiled instrumented `.so` alongside the base binary).

### 2.2 Language-Based Optimization (30 White-Box Triton & TileLang Kernel Configurations)

All language-based kernels are evaluated in **white-box certification mode only**, with real compiled in-kernel auxiliary instrumentation (`DSLRuntimeCertifier` in [dsl_runtime_cert.py](file:///Users/cm/Desktop/Research/26Fall/OSDI2027_CompilerVerification/code_repo/eval_rq/dsl_runtime_cert.py)) verified **100% bit-identical (`torch.equal`)** to the uninstrumented $P'$ kernel at preparation time. 15 representative base kernels are evaluated across RQ1, RQ2, and RQ3; 15 additional scaled sizes are evaluated in RQ3 for scalability analysis:

| Family | DSL(s) | Reference $P$ vs. Optimized $P'$ Strategy | Base Scale (RQ1/2/3) | Additional RQ3 Scales |
|---|---|---|---|---|
| **GEMM** | Triton, TileLang, Cross-DSL (Triton vs. TileLang) | Tiling & Split-K reduction reordering (`BLOCK_K=32, SPLIT_K=1` sequential vs. `BLOCK_K=16, SPLIT_K=4` split-K chunks) | `128×128×128` | `64³` (Triton), `256³`, `512³` |
| **LayerNorm** | Triton, TileLang | Serial row reduction vs. vectorized parallel tree reduction / shared-memory tiled `T.reduce_sum` | `L=16, D=256` | `D=512`, `D=768` (Triton) |
| **RMSNorm** | Triton, TileLang | Serial $x^2$ loop reduction vs. vectorized parallel `tl.sum` tree / tiled `T.reduce_sum` | `L=16, D=256` | `D=768` (Triton) |
| **Attention & FlashAttention (FP32)** | Triton, TileLang | Materialized attention (`SPLIT_K=1`, standard softmax) vs. Split-K Attention (`SPLIT_K=4`) and fused SRAM-tiled online-softmax FlashAttention (`BLOCK_M=32, BLOCK_N=32`, IEEE FP32) | `H=2, L=64, D=64` | `L=128` |
| **Reduction (Sum)** | Triton, TileLang | Serial loop reduction vs. vectorized block-tree (`BLOCK_K=256`) / tiled `T.reduce_sum` | `M=32, K=1024` | `K=4096` |
| **Fused Operators** | Triton, TileLang | Unfused Split-K GEMM + separate Bias + ReLU/GELU(tanh) vs. fused GEMM+Bias+ReLU / GEMM+Bias+GELU epilogue | `M=32, K=256, N=256` | `K=512, N=512` |

---

## 3. Hardware and Software Environment

All experiments were executed on the remote GPU server `rtos`:

- **GPU:** 8 $\times$ NVIDIA RTX 6000 Ada Generation (49,140 MiB VRAM each, compute capability 8.9)
- **CPU:** AMD EPYC 7543 32-Core Processor (64 logical CPUs)
- **Host RAM:** 2.0 TiB
- **OS / Kernel:** Ubuntu Linux `5.15.0-151-generic` (`x86_64`)
- **NVIDIA Driver / CUDA / cuDNN:** Driver `580.178.04`, CUDA `12.4`, cuDNN `9.1.0` (`90100`)
- **Python Environment:** Conda env `DLCLVerifier`, Python `3.11.18`
- **Core Packages:**
  - PyTorch `2.6.0+cu124`
  - Apache TVM `0.25.dev0` (Relax + DLight GPU scheduling)
  - IREE MLIR `3.14.0` (`iree-base-compiler 3.14.0` / `LLVM 24.0.0git`, `iree-base-runtime 3.14.0`, CUDA `sm_89`)
  - ONNX Runtime `1.21.1` (`onnxruntime-gpu` CUDA EP, `use_tf32=0`) + `onnx 1.17.0`
  - Triton `3.2.0`
  - TileLang `0.1.15`
  - HuggingFace Transformers `4.57.6`
  - NumPy `2.4.6`

---

## 4. Input Domains, Numerical Precision, and Discrepancy Metrics

- **Strict IEEE-754 FP32 Precision:** Enforced globally via `compilers.strict_fp32()`:
  - `torch.backends.cuda.matmul.allow_tf32 = False`
  - `torch.backends.cudnn.allow_tf32 = False`
  - `torch.set_float32_matmul_precision("highest")`
  - `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`
  - Triton dot products explicitly pass `input_precision="ieee"`.
- **Input Domains:**
  - **CV models:** Continuous unit hypercube $[0, 1]^{1 \times 3 \times H \times W}$ in `float32`.
  - **GPU kernels:** Continuous box $[-1, 1]^{\text{shape}}$ in `float32` (for all input tensors, e.g., $(A, B)$ for GEMM, $(Q, K, V)$ for Attention/FlashAttention).
  - **NLP models:** Discrete integer `input_ids` in valid vocabulary range $[100, \min(V - 10, 29000)]$ with all-ones `attention_mask` (`int64`).
- **Numerical Discrepancy Metric:** Elementwise maximum absolute difference ($L_\infty$ norm) computed in `float64` to avoid subtraction rounding artifacts:
  $$d(x) = \max_i \left| \mathrm{fp64}(P(x)_i) - \mathrm{fp64}(P'(x)_i) \right|.$$

---

## 5. Fuzzing, Enumeration, and Timing Protocols

### 5.1 RQ1 Differential Fuzzing (`run_rq1.py`)
- **Seed:** Base deterministic seed `utils.SEED = 20261031` (explicitly recorded in `random_seed`).
- **Search Strategy:** Three complementary stages:
  1. **Structured adversarial seeds (22 patterns for continuous domains; 20 patterns for tokens):** all-min, all-max, all-mid, alternating parity, split-4 alternating, half-cancellation, split-K cancellation perturbed, 8 random extreme corners, 4 ULP/softmax near-tie perturbations (`1e-4` to `5e-2`), and 3 high-frequency sinusoids (`f=1, 7, 31`).
  2. **Batched random exploration:** Mix of uniform, bimodal extreme-biased, and boundary-perturbed batches on GPU (`1,000`–`10,000` samples for CV/NLP models; `10,000`–`30,000` samples for GPU kernels).
  3. **Gradient-based search (PGD, continuous domains):** Multi-restart projected gradient ascent (`4`–`15` restarts $\times$ `15`–`40` steps) using surrogate/finite-difference gradients to directly maximize $\|P(x) - P'(x)\|_\infty$ inside the box domain.
- **Per-sample Certification:** Certifies the top-discrepancy inputs discovered across all stages plus diverse samples (`15`–`50` certified samples per config). Progress (evaluated count, RNG state, running max discrepancy, worst input tensor) is atomically checkpointed every chunk.

### 5.2 RQ2 Exhaustive Restricted-Domain Enumeration (`run_rq2.py`)
- **Variable Dimensions:** $k \in \{1, 2, 3\}$ with 2 trials (`trial_id` $\in \{0, 1\}$) selecting distinct coordinates and distinct fixed values:
  - **CV models:** Trial 0 fixes all non-variable pixels to `1.0` (variable coords near image center); Trial 1 fixes them to `0.5` (variable coords off-center). Grid sizes $M$ for $(k=1, 2, 3)$: `(256, 64, 16)` on LeNet-5, `(256, 48, 16)` on ResNet-18 64×64, `(256, 32, 12)` on SqueezeNet/MobileNetV2, `(256, 32, 10)` on ResNet-18 224×224, `(128, 24, 8)` on ResNet-50.
  - **GPU kernels:** Trial 0 uses a deterministic high-variance sinusoidal non-uniform fixed base; Trial 1 uses a seeded uniform sample base (avoiding degenerate all-constant cancellation zeros). Grid sizes: `(256, 256, 64)` ($256, 65{,}536, 262{,}144$ points per trial, i.e., $655{,}872$ total enumerated points per kernel!) for GEMM/Norm/Reduction/FusedOp, and `(256, 128, 32)` ($98{,}816$ points per kernel) for Attention/FlashAttention.
  - **NLP models:** Fixed seeded valid token sequence except $k$ positions ranging over contiguous discrete integers $[b, b + M - 1]$.

### 5.3 RQ3 Timing Methodology (`run_rq3.py`)
- **Isolation:** Each worker process is pinned to a single dedicated GPU (`CUDA_VISIBLE_DEVICES=<id>`), `OMP_NUM_THREADS=4`, and an isolated `/dev/shm` `TMPDIR`.
- **Repetitions:** 1 untimed warmup execution followed by **5 synchronized measurement repeats** (`torch.cuda.synchronize()`, `torch.cuda.reset_peak_memory_stats()`), reporting mean and standard deviation across all 5 repeats.

---

## 6. Persistent Caching and Atomic Checkpointing

- **Compilation & Artifact Caching (`cache.py`, `runtime_cert.py`):**
  - Stored under `work_dir/rq_eval_cache/` (configurable via `DLCLV_RQ_CACHE_DIR`).
  - Cache key is a 24-hex-character SHA-256 digest of: `subject_id`, `compiler`, `compiler_version`, `opt_config`, `input_shapes`, `input_dtypes`, target hardware (`gpu_name`, compute capability, `cuda_version`, `torch_version`), and weight/model digest.
  - Persists TVM Relax `executable.so`, `lowered.json`, `cuda_source.cu`, `meta.json` (including initial cold `compile_seconds`), plus instrumented TVM Relax `inst_<hash>.so` + `.json`.
  - Domain-dependent certification bounds are **never** cached across domains; every RQ2 domain or RQ1 sample recomputes its bound fresh.
- **Crash-Safe Checkpointing & Resumption (`checkpoint.py`):**
  - Every configuration writes an atomic JSON checkpoint (`write temp -> flush -> fsync -> os.replace`) under `eval_rq/checkpoints/{rq1,rq2,rq3}/<config_id>.json`.
  - Completed, failed, unsupported, and timed-out configurations are automatically skipped on restart; in-progress RQ1 fuzzing and RQ2 enumeration checkpoints resume from their last saved chunk/RNG state.
  - `RQ1.csv`, `RQ2.csv`, and `RQ3.csv` are rebuilt atomically under an exclusive `fcntl.flock` lock, deduplicated by `config_id`, preventing concurrent corruption or duplicate rows.

---

## 7. Summary of Experimental Results

All three RQ deliverables are reorganized in the **Table 4 style** of [arXiv:2509.11173](https://arxiv.org/abs/2509.11173) (grouped 2-column row index `Setting` $\times$ `Subject ID` paired with a 3-level hierarchical column header) via [format_tables.py](./format_tables.py), while the untouched long-format audit logs are preserved under [`raw/`](./raw/) (`RQ1_raw.csv`, `RQ2_raw.csv`, `RQ3_raw.csv`). Both raw and formatted CSVs pass `validate_deliverables.py` with **0 failed configurations, 0 duplicate rows, 0 timeouts, 0 RQ1 bound violations, and 0 RQ2 uncovered configurations** (and the full unit test suite `pytest tests/` passes **`349 passed, 4 skipped`**):

| Deliverable | Raw Audit File | Shape (`rows × cols`) | Completed (`100%`) | Unsupported | Failed | Timeouts | Key Verification Check |
|---|---|---|---:|---:|---:|---:|---|
| [`RQ1.csv`](./RQ1.csv) | [`raw/RQ1_raw.csv`](./raw/RQ1_raw.csv) | `99 × 16` (+3-row header) | **99** (84 compiler + 15 kernel) | **0** | **0** | 0 | **0 bound violations** across **583,731** fuzzed/PGD inputs (`2,331` certified samples) |
| [`RQ2.csv`](./RQ2.csv) | [`raw/RQ2_raw.csv`](./raw/RQ2_raw.csv) | `92 × 24` (+3-row header, pivoting 552 trials) | **552** (462 compiler + 90 kernel) | **0** | **0** | 0 | **552 / 552 (100%)** bounds cover enumerated max |
| [`RQ3.csv`](./RQ3.csv) | [`raw/RQ3_raw.csv`](./raw/RQ3_raw.csv) | `121 × 22` (+3-row header) | **121** (91 compiler + 30 kernel) | **0** | **0** | 0 | **Median `2.11%`** compiler / **`1.10%`** kernel online cert overhead (**`30/30` kernels `< 1.80%`**, `110/121 < 10%`) |
| [`Prediction_Flip.csv`](./Prediction_Flip.csv) | [`raw/Prediction_Flip_raw.csv`](./raw/Prediction_Flip_raw.csv) | `95 × 22` (+3-row header) | **95** (77 `fast` + 18 `tight`) | **0** | **0** | 0 | **0 per-logit violations**, **0 empirical flips** across **4,750** inputs; **`98%–100%`** certified no-flip on `WB: TVM Opt2→3` CNNs |

### Key Highlights from Executed Measurements

- **RQ1 (Soundness):** Zero bound violations across **583,731 fuzzed/PGD inputs** and all **99/99** completed compiler & kernel configurations (covering all 12 RQ1 CV/NLP models across all 7 compiler settings—TVM, IREE MLIR, and ONNX Runtime—plus all 15 base Triton/TileLang kernels):
  - **IREE MLIR (`bb_eager_vs_mlir` & `wb_tvm_vs_mlir`, 24/24 completed):** `65,612` total fuzzed/PGD inputs, **0 violations**; max observed FP32 discrepancy `3.25e-3` (`bb_eager_vs_mlir`) and `2.73e-3` (`wb_tvm_vs_mlir`).
  - **ONNX Runtime (`bb_eager_vs_ort` & `wb_ort_disable_vs_all`, 24/24 completed):** `64,488` total fuzzed/PGD inputs, **0 violations**; max observed FP32 discrepancy `1.45e-2` (`bb_eager_vs_ort`) and `5.93e-4` (`wb_ort_disable_vs_all`).
  - **White-box TVM CNNs (`opt2` vs. `opt3`, prefix-matched + TIR instrumented):** Tight empirical-to-certified ratios:
    - `resnet18_224`: max observed `1.14e-5`, certified bound `1.50e-4` (`obs/bnd = 7.64%`, ~13× overapprox)
    - `resnet50_224`: max observed `2.67e-5`, certified bound `5.10e-4` (`obs/bnd = 5.24%`, ~19× overapprox)
    - `mobilenet_v2_224`: max observed `1.14e-5`, certified bound `2.84e-4` (`obs/bnd = 4.03%`, ~25× overapprox)
  - **Transformers & LLMs (all 3 TVM settings: `bb_eager_vs_tvm`, `wb_tvm_opt0_vs_opt3`, `wb_tvm_opt2_vs_opt3`):** 100% sound finite certification with 0 violations:
    - `tiny_nlp_transformer_s32`: max obs `3.58e-7–1.43e-6`, bound `7.53e+2`
    - `distilbert_sst2_s32` (67M): max obs `9.40e-6–2.34e-5`, bound `2.26e+3–2.27e+3`
    - `vit_b_16_224` (86.6M): max obs `2.22e-5–5.39e-5`, bound `3.50e+3`
    - `gpt2_s32` (124M): max obs `8.24e-4–3.71e-3`, bound `3.55e+4`
    - `smollm2_135m_s32` (134.5M, 30-layer Llama): max obs `1.82e-3–1.94e-2`, bound `1.05e+4`
    - `all_minilm_l6_v2_s32` (22.7M): max obs `1.49e-7–3.58e-7`, bound `3.03e+29` (reflecting the final `F.normalize` division by `clamp_min(||x||_2, 1e-12)` whose conservative denominator lower bound `1e-12` introduces a $10^{24}$ Jacobian factor)
  - **White-box Triton & TileLang GPU kernels (15/15):** Extremely tight bounds across all 6 kernel families:
    - GEMM (Triton, TileLang, Cross-DSL `128³`): max observed `2.29e-4`, certified bound `4.17e-4` (**1.82×**, `obs/bnd = 54.9%`)
    - Fused Linear+ReLU / Linear+GELU (`256×256`): `obs/bnd = 14.2%–14.4%` (**~7×**)
    - RMSNorm (`D=256`): `obs/bnd = 12.8%–18.0%` (**5.6×–7.8×**)
    - LayerNorm (`D=256`): `obs/bnd = 15.1%` (**6.6×**)
    - Reduction Sum (`K=1024`): `obs/bnd = 16.5%` (**6.1×**)
    - Attention & FlashAttention FP32 (`L=64`): `obs/bnd = 1.7%–2.3%` (**43×–59×**)
- **RQ2 (Tightness):** 100% coverage across all **552/552** completed restricted-domain trials (`92` Table 4 rows across all 7 compiler settings and 15 base GPU kernels).
  - **GPU kernels (90/90 completed):** Median tightness ratios are **7.7×** for GEMM (Triton/TileLang/Cross-DSL), **12.6×–12.9×** for Fused Linear+ReLU/GELU, **37.3×** for RMSNorm, **62.6×–105.0×** for Attention/FlashAttention, **280×–296×** for Reduction Sum, and **566×–873×** for LayerNorm.
  - **Compiler CNNs:** White-box `opt2` vs. `opt3` tightens restricted-domain bounds by **$10^3\times$–$10^5\times$** compared to black-box Eager vs. TVM and unfused `opt0` vs. `opt3` (e.g., ResNet-18 `224×224`: `2.3e13×` vs. `2.0e16×`).
  - **Compiler Transformers & LLMs:** Median restricted-domain tightness ratios are **`9.97e+7×–1.02e+8×`** on `gpt2_s32`, **`3.88e+8×–1.12e+9×`** on `distilbert_sst2_s32`, **`4.41e+8×–1.01e+9×`** on `vit_b_16_224`, **`1.45e+9×–2.59e+9×`** on `tiny_nlp_transformer_s32`, and **`1.40e+36×–3.80e+36×`** on `all_minilm_l6_v2_s32` (driven by the `1e-12` `F.normalize` clamp denominator).
- **RQ3 (Scalability & Low-Overhead Online Certification — 121/121 completed):**
  - **Compiler Models (91/91 across TVM, IREE MLIR, ONNX Runtime):**
    - Online fast certification (`runtime_cert_fast_ms_mean`) takes **`0.025–0.205 ms`** (**median `0.080 ms`**, down from `0.16–60.8 s` tight back-substitution — up to **2,100,000× speedup**!).
    - Relative to primary inference latency (`cert_fast_ms / exec_ms`): **median `2.11%`** (`min 0.011%`, `p90 10.90%`), with **`55/91 (60.4%) < 3%`**, **`64/91 (70.3%) < 5%`**, and **`80/91 (87.9%) < 10%`**:
      - `BB: Eager → MLIR`: median **`1.05%`** (`12/13 < 3%`, `13/13 < 10%`)
      - `WB: TVM → MLIR`: median **`1.09%`** (`11/13 < 3%`, `13/13 < 10%`)
      - `WB: TVM Opt0 → Opt3`: median **`1.82%`** (`11/13 < 3%`, `12/13 < 10%`)
      - `BB: Eager → TVM`: median **`2.02%`** (`9/13 < 3%`, `11/13 < 10%`)
      - `WB: TVM Opt2 → Opt3`: median **`2.13%`** (`8/13 < 3%`, `12/13 < 10%`), including fused-tail prefix-matched CNNs (`ResNet-50 224`: `0.10 ms` / `2.0%`; `ResNet-18 64`: `0.06 ms` / `2.1%`; `ResNet-18 224`: `0.07 ms` / `2.7%`; `MobileNetV2 224`: `0.08 ms` / `5.1%`)
      - `BB: Eager → ORT`: median **`8.46%`** (`9/13 < 10%`, `0.03–0.20 ms` cert vs. ultra-fast `0.23–9.49 ms` ORT inference)
      - `WB: ORT Disable → All`: median **`8.82%`** (`10/13 < 10%`, `0.04–0.14 ms` cert)
  - **White-Box Triton & TileLang GPU Kernels (30/30):**
    - Zero-launch in-kernel mapped-host epilogues (`MappedHostBuffer` + 1-scalar-per-CTA stores + native Python C-API `METH_O` FP64 reducer `_dlclv_fast_py`, with zero extra kernel launches, zero extra GPU tensor allocations, and zero extra `tl.dot`/`T.gemm` matmuls) reduce online certification overhead to **`0.0010–0.0021 ms`** (**median `0.0014 ms`**, down from `0.13–0.72 ms` — **up to 500× speedup**, 100% bit-identical, 0 violations across 4,620 adversarial/random tests):
      - **Overall (30/30):** **median `1.10%`** (`min 0.56%`, `max 1.80%`, **`30/30 (100%) < 3%`**)
      - **Triton (17/17):** **median `1.10%`** (`0.56%–1.54%`, **`17/17 < 3%`**)
      - **Cross-DSL Triton → TileLang (1/1):** **`0.79%`**
      - **TileLang (12/12):** **median `1.21%`** (`0.74%–1.80%`, **`12/12 < 3%`**)
- **Per-Logit Top-1 Prediction-Flip Invariance ([`Prediction_Flip.csv`](./Prediction_Flip.csv) — 95/95 rows, 4,750 samples):**
  - **100% Per-Logit Soundness:** **0 per-logit bound violations** across all 4,750 evaluated samples and millions of individual output logits; **0 empirical prediction flips**.
  - **White-Box Prefix-Matched CNNs (`WB: TVM Opt2 → Opt3`, `fast` mode at `1.44%–4.11%` online overhead):**
    - `ResNet-18 (64×64)`: **`50/50 (100%)`** certified flip-free (`b_top1+b_top2 = 1.36e-3` vs. median margin `1.78`, `2.16%` overhead)
    - `ResNet-18 (224×224)`: **`50/50 (100%)`** certified flip-free (`b_top1+b_top2 = 1.15e-3` vs. median margin `0.94`, `2.26%` overhead)
    - `ResNet-50 (224×224)`: **`50/50 (100%)`** certified flip-free (`b_top1+b_top2 = 5.00e-3` vs. median margin `1.00`, `1.44%` overhead)
    - `MobileNetV2 (224×224)`: **`49/50 (98%)`** certified flip-free (`b_top1+b_top2 = 2.87e-3` vs. median margin `0.27`, `4.11%` overhead)
  - **Per-Logit Advantage over Uniform $L_\infty$:**
    - On `LeNet-5` (`tight` mode across all 7 compiler settings), per-logit bounds certify **`+8/50 (+16.0%)`** more inputs flip-free than uniform $L_\infty$ (`38/50 = 76.0%` vs. `30/50 = 60.0%` on Eager/MLIR/ORT; `42/50 = 84.0%` vs. `38/50 = 76.0%`, `+8.0%`, on `WB: TVM Opt0/Opt2 → Opt3`).
    - On large-vocabulary LLMs (`fast` mode), per-logit top-2 bounds (`b_top1 + b_top2`) are **`2.76×` tighter** than `2 * b_max` on `SmolLM2-135M` (`4,918.6` vs. `13,561.8`) and **`1.83×` tighter** on `GPT-2` (`113,560` vs. `207,660`).
    - On deep black-box models without shared prefixes, spectral-norm compounding yields `fast` bounds larger than the logit margin despite `< 5%` runtime overhead, demonstrating the direct value of white-box prefix-matching and per-logit analysis.

---

## 8. Commands for Reproducing and Resuming Experiments

Run all commands from the repository root (`code_repo/`) with the `DLCLVerifier` environment activated:

```bash
# 1. Fast end-to-end smoke test (verifies caching, checkpointing, and all 3 CSVs)
PYTHONPATH=.:src OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -P eval_rq/run_all_6gpu.py --gpus 0,1,2,3,4,5 --smoke --timeout 600

# 2. Full evaluation (resumes automatically from eval_rq/checkpoints/ & work_dir/rq_eval_cache/)
#    Add --shard-rq2 to dynamically shard individual RQ2 tasks across all GPUs at the tail.
PYTHONPATH=.:src OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -P eval_rq/run_all_6gpu.py --gpus 0,1,2,3,4,5,6,7 --shard-rq2 --timeout 7200

# 3. Targeted resumption (specific paradigm, subject, setting, or RQ)
PYTHONPATH=.:src OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -P eval_rq/run_all_6gpu.py --gpus 0,1 --paradigm compiler --subjects gpt2_s32 --settings wb_tvm_opt2_vs_opt3 --rqs rq1,rq3

# 4. Reformat raw CSVs into Table 4 style (arXiv:2509.11173) & validate all deliverables
python eval_rq/format_tables.py
PYTHONPATH=.:src python eval_rq/validate_deliverables.py

# 5. Run per-logit top-1 prediction-flip invariance evaluation across all 7 compiler settings
PYTHONPATH=.:src OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -P eval_rq/run_pred_flip.py --samples 50 --output eval_rq/Prediction_Flip.csv

# 6. Run full unit test suite (349 passed, 4 skipped)
PYTHONPATH=.:src pytest -q tests/
```

---

## 9. Engineering Fixes, Known Limitations, and Deviations

1. **Per-Sample Certification Scope:** Per explicit experimental scope, RQ1 and RQ3 evaluate **per-sample certification** (rather than whole-input-space worst-case certification), while RQ2 evaluates exact restricted-domain certification over $k \in \{1, 2, 3\}$ variable dimensions with `l_i = u_i` on fixed coordinates.
2. **GPU Count:** Originally scoped for up to 6 GPUs; updated during execution per user approval to utilize all 8 GPUs (`0–7`) on `rtos`, with strict 1-worker-per-GPU isolation to avoid timing contention.
3. **Full MLIR (IREE `3.14.0`) & ONNX Runtime (`1.21.1`) Support:** Installed `iree-base-compiler 3.14.0` + `iree-base-runtime 3.14.0` on `rtos`, added `compile_mlir` (`compilers.py`) and persistent caches (`get_cached_mlir`, `get_cached_ort` in `eval_rq/cache.py`), modeled `"mlir"` and fused `"onnxruntime_gpu"` conservatively in `dlclv/absint.py` and `dlclv/backsub.py` (including sound `weight_folding=True` error accounting for Conv+BN / `FusedMatMul` constant folding), and achieved **100% completion (0 unsupported, 0 failures, 0 violations)** across all 13 models for `bb_eager_vs_mlir`, `wb_tvm_vs_mlir`, `bb_eager_vs_ort`, and `wb_ort_disable_vs_all`.
4. **Soundness-Preserving Fixes Applied for Full Transformer & LLM Coverage (100% Supported Completion):**
   - **Traceable HF Causal Masks ([extract.py](file:///Users/cm/Desktop/Research/26Fall/OSDI2027_CompilerVerification/code_repo/src/dlclv/frontend/extract.py)):** Replaced `transformers.masking_utils._vmap_for_bhqkv` with bit-equivalent 4D tensor broadcasting during `torch.export` so `gpt2_s32` and `smollm2_135m_s32` export cleanly without `vmap` tensor-escape errors.
   - **Canonical Op Lowering & Idiom Recognition ([canonical.py](file:///Users/cm/Desktop/Research/26Fall/OSDI2027_CompilerVerification/code_repo/src/dlclv/canonical.py)):** Added lowerings for `aten.linalg_vector_norm`, `aten.clamp_min`/`aten.clamp_max`, and single-axis integer `aten.index` (lowering to `gather`), plus `_recognize_rms_norm` so Llama's decomposed `x * rsqrt(mean(x^2) + eps) * w` maps to the bounded canonical `rms_norm` operator (recognizing all 61 RMSNorm blocks in `smollm2_135m_s32`).
   - **Sound Normalization, Softmax, `sqrt`, and Backsub Guards ([backsub.py](file:///Users/cm/Desktop/Research/26Fall/OSDI2027_CompilerVerification/code_repo/src/dlclv/backsub.py), [runtime_cert.py](file:///Users/cm/Desktop/Research/26Fall/OSDI2027_CompilerVerification/code_repo/src/dlclv/runtime_cert.py), [certifier.py](file:///Users/cm/Desktop/Research/26Fall/OSDI2027_CompilerVerification/code_repo/src/dlclv/certifier.py)):**
     - Fixed two-pass raw input binding in `_side_rho` (excluding already-bound canonical inputs), resolving `distilbert_sst2_s32` unit `u12`.
     - Eliminated spurious `K64` rounding error on exact representable constants (`Fraction(float(exact)) == exact`) and exact `{0, ±1}` multiplications, preventing false `1e+22` blow-ups in masked attention.
     - Fixed `ibp(softmax)` `0.0 / 0.0` underflow `NaN`, added sound $L_2$ orthogonal-projection variance bounds + Higham Theorem 4.2 + Cauchy-Schwarz / simplex fallbacks in `_rho_norm` / `_rho_softmax`, added provable IEEE-754 non-negative lower-bound tracking (`_compute_pos_lb`) and 1/2-Hölder `sqrt` handling at `lo == 0`, guarded `backsub` tightening against `float32` overflow `NaN` overwriting finite forward bounds, and added fail-closed `torch.isfinite` checks so `NaN`/`inf` can never be masked.
   - **TVM `opt_level=0` 0-Loop Scalar PrimFunc Binding ([cache.py](file:///Users/cm/Desktop/Research/26Fall/OSDI2027_CompilerVerification/code_repo/eval_rq/cache.py)):** Added `_bind_unbound_scalar_primfuncs` to bind 0-loop scalar `T_full` PrimFuncs (which `dlight.gpu.Fallback` leaves unbound when `fuse=False`) to a 1-thread `blockIdx.x` GPU launch, resolving TVM `VerifyMemory` failures on `gpt2_s32` `wb_tvm_opt0_vs_opt3`.
   - **Triton LayerNorm `D=768` FMA Contraction Preservation ([dsl_runtime_cert.py](file:///Users/cm/Desktop/Research/26Fall/OSDI2027_CompilerVerification/code_repo/eval_rq/dsl_runtime_cert.py)):** Stored `rstd` rather than `var` in `_triton_ln_parallel_inst_kern` to preserve PTXAS FMA contraction on `var + eps`, achieving 100% bit-identity (`torch.equal == True`, `max_diff = 0.0`) across all 30 GPU kernels.
5. **Conservative `all_minilm_l6_v2` `F.normalize` Bound:** `all_minilm_l6_v2` applies a final L2 normalization `x / clamp_min(||x||_2, 1e-12)`. Under compositional interval/error propagation without a dedicated fused `l2_normalize` abstract transformer, the conservative denominator lower bound `1e-12` introduces a $1/(10^{-12})^2 = 10^{24}$ Jacobian factor, yielding finite, 100% sound but loose bounds (`~3.03e+29`). We intentionally keep the general compositional rule rather than adding model-specific special cases.
6. **Low-Overhead Sound Online Certification & TVM 0.25 FFI / FMA Instrumentation Fixes ([fast_cuda.py](../src/dlclv/fast_cuda.py), [fast_cert.py](../src/dlclv/fast_cert.py), [runtime_cert.py](../src/dlclv/runtime_cert.py), [dsl_runtime_cert.py](./dsl_runtime_cert.py)):**
   - **Zero-Driver-Wait CUDA Extension:** Compiled native CUDA extension (`nvcc -O3 -arch=sm_89`) providing multi-block vectorized `float4` norm kernels, a 1-launch fused 2-stage TVM CNN tail kernel (`k_fast_chain_mean_fc`, supporting padded TVM `cross_thread_rf` extents `K_m >= S_sp`), 6 zero-copy pipelined DSL bound reductions (`k_dsl_*`), dedicated non-blocking stream concurrency, `__threadfence_system()` mapped-pinned sequence spin-wait completion, and in-C++ CUDA event timing.
   - **TVM 0.25 FFI `.same_as(...)` & FMA-Preserving Aux Instrumentation (`v3` cache):** Replaced Python `is` identity comparisons on TVM `SBlockRealize` nodes with `.same_as(...)`, handled `T.IfThenElse` and `tvm.ir.Range.from_min_extent`, added `_tir_fabs_no_cse` (rewriting `|a * b|` as `|a| * |b|` so `nvcc` preserves FMA contraction on primary `acc += a * b` for 100% bit-identity), and added fail-closed compile-time determinism + non-negativity checks on all instrumented TVM auxiliary buffers.
