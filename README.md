# DLCLVerifier

Automatic, **100% sound** numerical drift and top-1 prediction-invariance certification tool for deep-learning compilers (**Apache TVM**, **IREE MLIR**, **ONNX Runtime**) and GPU kernel DSLs (**Triton**, **TileLang**).

- **Ultra-Low Online Overhead:** Median **`2.11%`** across 91 compiler configurations (`0.025–0.205 ms`) and **`1.10%`** across all 30 Triton/TileLang GPU kernels (**`30/30 < 1.80%`**, `0.0010–0.0021 ms`).
- **100% Sound & Bit-Identical:** Zero bound violations across **583,731** RQ1 fuzzed/PGD inputs (`99/99`), **552/552** RQ2 exhaustive restricted-domain trials, **4,750** per-logit prediction-flip samples (`95/95`), and **4,620** GPU kernel stress tests (`30/30` bit-identical primary outputs verified via `torch.equal`).
- **Per-Logit Top-1 Prediction-Flip Invariance:** Certifies **`98%–100%`** of inputs flip-free on white-box prefix-matched TVM CNNs (`ResNet-18`, `ResNet-50`, `MobileNetV2`) at `1.44%–4.11%` overhead.

---

## Installation

```bash
conda create -n DLCLVerifier python=3.11 -c conda-forge --override-channels
conda activate DLCLVerifier
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-eval.txt
pip install -e . --no-build-isolation --no-deps
```

Installing in editable mode registers the `dlclv` console command (equivalent to `python -m dlclv`).

---

## Quick Start: Automatic CLI (`dlclv`)

```bash
# 1. List all built-in compiler models (13), compiler settings (7), and GPU kernels (30)
dlclv list

# 2. Automatically compile, instrument, verify bit-identity, and certify a compiler model
dlclv certify --subject resnet50_224 --setting wb_tvm_opt2_vs_opt3 --mode fast --samples 20 --check-flip

# 3. Automatically certify a Triton or TileLang GPU kernel (<1.8% online overhead)
dlclv certify --subject triton_gemm_128 --mode fast --samples 20
dlclv certify --subject tilelang_flash_attention_64 --mode fast --samples 20

# 4. Certify any custom PyTorch model factory (`module:fn` returning `(model, example_inputs)`)
dlclv certify --factory my_pkg.models:build_net --ref eager --opt tvm:opt3 --mode fast --check-flip --json-out cert.json

# 5. Run the automated multi-GPU evaluation suite and regenerate Table 4 CSVs
dlclv eval --rqs rq1,rq2,rq3,pred_flip --gpus 0,1,2,3,4,5,6,7 --shard-rq2

# 6. Audit and validate all result deliverables (RQ1, RQ2, RQ3, Prediction_Flip)
dlclv verify-results
```

---

## Quick Start: 1-Line Python API

```python
import torch
import dlclv

# Automatically compiles `model` under strict FP32, instruments kernels (white-box TVM),
# verifies compile-time bitwise identity, and wraps `P'` with <2% sound online certification.
cert_prog = dlclv.wrap_certified(
    model,
    target="tvm:opt3",          # or "mlir", "ort", "triton", "tilelang", or an already-compiled program
    ref="tvm:opt2",             # or "eager", "tvm:opt0", "ort:disable"
    example_inputs=x,
    mode="fast",                # "fast" (<2% online) or "tight" (BacksubAnalyzer intersection)
    check_prediction_flip=True, # per-logit top-1 argmax invariance check
)

y, res = cert_prog(x)
print(res.summary())
# status=bounded | mode=fast | bound=5.00e-03 | exec=4.57ms | cert=0.066ms (1.44%) | no_flip=True
```

One-shot certification (including static whole-domain certification over an `InputDomain`):

```python
res = dlclv.certify(prog_1, prog_2, x, mode="fast", epsilon=1e-2, check_prediction_flip=True)
res_static = dlclv.certify(prog_1, prog_2, x, domain=input_domain, mode="static")
```

---

## Repository Layout

| Path | Description |
|---|---|
| [`src/dlclv/auto.py`](src/dlclv/auto.py) | Automatic `wrap_certified()` / `certify()` / `CertifiedProgram` Python API |
| [`src/dlclv/cli.py`](src/dlclv/cli.py) | Unified `dlclv` CLI (`certify`, `eval`, `list`, `verify-results`, `status`, `validate`) |
| [`src/dlclv/runtime_cert.py`](src/dlclv/runtime_cert.py) | White-box TVM TIR/Relax FMA-preserving instrumentation & online `RuntimeCertifier` |
| [`src/dlclv/fast_cert.py`](src/dlclv/fast_cert.py) | `CompiledNormCertifier`, `MappedHostBuffer`, `MappedPinnedScalar`, per-logit flip certifier |
| [`src/dlclv/fast_cuda.py`](src/dlclv/fast_cuda.py) | Native CUDA extension (`nvcc`) + C-API `METH_O` FP64 reducer (`_dlclv_fast_py`) |
| [`src/dlclv/certifier.py`](src/dlclv/certifier.py), [`backsub.py`](src/dlclv/backsub.py), [`absint.py`](src/dlclv/absint.py) | Sound IEEE-754 abstract interpretation, differential back-substitution, and static certifier |
| [`src/dlclv/frontend/`](src/dlclv/frontend/) | Unified graph & arithmetic tree extraction (PyTorch, TVM, MLIR, ORT, Triton, TileLang) |
| [`eval_rq/`](eval_rq/README.md) | Reproducible RQ1/RQ2/RQ3/Prediction-Flip harness, `DSLRuntimeCertifier`, and Table 4 CSVs |
| [`tests/`](tests/) | Unit & integration test suite (`pytest tests/`) |

---

## Experimental Deliverables ([`eval_rq/README.md`](eval_rq/README.md))

| Deliverable | Raw Audit Log | Scope | Headline Result |
|---|---|---|---|
| [`eval_rq/RQ1.csv`](eval_rq/RQ1.csv) | [`RQ1_raw.csv`](eval_rq/raw/RQ1_raw.csv) | 99 configs (84 compiler + 15 kernel) | **0 violations** across 583,731 fuzzed/PGD inputs |
| [`eval_rq/RQ2.csv`](eval_rq/RQ2.csv) | [`RQ2_raw.csv`](eval_rq/raw/RQ2_raw.csv) | 92 rows (552 trials) | **552/552 (100%)** cover exhaustive enumerated max |
| [`eval_rq/RQ3.csv`](eval_rq/RQ3.csv) | [`RQ3_raw.csv`](eval_rq/raw/RQ3_raw.csv) | 121 configs (91 compiler + 30 kernel) | Median **`2.11%`** compiler / **`1.10%`** kernel (**`30/30 < 1.80%`**) |
| [`eval_rq/Prediction_Flip.csv`](eval_rq/Prediction_Flip.csv) | [`Prediction_Flip_raw.csv`](eval_rq/raw/Prediction_Flip_raw.csv) | 95 rows (4,750 samples) | **0 violations**, **`98%–100%`** flip-free on `WB: TVM Opt2→3` CNNs |

---

## Running Tests

```bash
PYTHONPATH=.:src pytest -q tests/
```
