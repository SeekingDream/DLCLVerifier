"""Compiler-based evaluation subjects (CV & NLP models) and certification settings.

Covers:
  - Black-box: PyTorch Eager vs TVM, PyTorch Eager vs MLIR
  - White-box: TVM (Opt-A) vs TVM (Opt-B), TVM vs MLIR

Optimization configurations for TVM:
  - TVM_opt0_nofuse_fallback:
      opt_level=0, fuse=False, schedule="fallback"
      Passes: LegalizeOps -> dlight.gpu.Fallback (unfused, serial per-thread reductions)
  - TVM_opt2_fuse_fallback:
      opt_level=2, fuse=True, schedule="fallback"
      Passes: LegalizeOps -> AnnotateTIROpPattern -> FoldConstant -> FuseOps -> FuseTIR
              -> dlight.gpu.Fallback (fused kernels, serial reductions)
  - TVM_opt3_fuse_reduction:
      opt_level=3, fuse=True, schedule="reduction"
      Passes: LegalizeOps -> AnnotateTIROpPattern -> FoldConstant -> FuseOps -> FuseTIR
              -> DeadCodeElimination -> dlight.gpu.{Reduction, GeneralReduction, Fallback}
              (full fusion, constant folding, DCE, cross-thread warp-shuffle reductions)
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import compilers  # noqa: E402
import utils  # noqa: E402
from eval_rq.cache import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    get_cached_mlir,
    get_cached_ort,
    get_cached_tvm,
)

# Models where OnnxFrontend directly matches ort_optimized_disable.onnx vs
# ort_optimized_all.onnx with 100% complete structural units (including FusedConv,
# BiasGelu, SkipLayerNormalization). Other NLP models where ORT applies non-exact
# scalar constant folding (e.g. 1/sqrt(32) in FusedMatMul) fall back to torch_export
# with conservative weight_folding=True error accounting.
ORT_WB_ONNX_FRONTEND_MODELS = {
    "lenet5_32",
    "squeezenet_1_1_224",
    "mobilenet_v2_224",
    "resnet18_64",
    "resnet18_224",
    "resnet50_224",
    "vit_b_16_224",
    "distilbert_sst2_s32",
}


class LeNet5(nn.Module):
    """Compact deterministic 5-layer CNN (3x32x32 -> 10 logits) for fast high-coverage sweeps."""

    def __init__(self, seed: int = 20261031):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(64, 10)
        with torch.no_grad():
            for p in self.parameters():
                if p.dim() >= 2:
                    fan_in = p[0].numel()
                    std = (2.0 / max(fan_in, 1)) ** 0.5
                    p.copy_(torch.randn(p.shape, generator=gen) * std)
                else:
                    p.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.reshape(x.shape[0], -1)
        x = self.relu3(self.fc1(x))
        x = self.relu4(self.fc2(x))
        return self.fc3(x)


class TinyNLPTransformer(nn.Module):
    """Compact deterministic 2-layer Transformer Encoder for NLP classification
    (Embedding -> 2x [LayerNorm + Multi-Head Self-Attention + GELU FFN] -> MeanPool -> Classifier)."""

    def __init__(self, vocab_size: int = 8192, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 2, n_classes: int = 2, seed: int = 20261031):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / (self.d_head ** 0.5)
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, 32, d_model))
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(d_model, eps=1e-5),
                "qkv": nn.Linear(d_model, 3 * d_model),
                "proj": nn.Linear(d_model, d_model),
                "ln2": nn.LayerNorm(d_model, eps=1e-5),
                "fc1": nn.Linear(d_model, 2 * d_model),
                "fc2": nn.Linear(2 * d_model, d_model),
            })
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, n_classes)
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(self.emb.weight.shape, generator=gen) * 0.25)
            self.pos_emb.copy_(torch.randn(self.pos_emb.shape, generator=gen) * 0.05)
            for blk in self.layers:
                for nm in ("qkv", "proj", "fc1", "fc2"):
                    w = blk[nm].weight
                    w.copy_(torch.randn(w.shape, generator=gen) * (0.5 / (w.shape[1] ** 0.5)))
                    blk[nm].bias.zero_()
            self.head.weight.copy_(torch.randn(self.head.weight.shape, generator=gen) * 0.1)
            self.head.bias.zero_()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        x = self.emb(input_ids) + self.pos_emb[:, :L, :]
        for blk in self.layers:
            h = blk["ln1"](x)
            qkv = blk["qkv"](h).reshape(B, L, 3, self.n_heads, self.d_head)
            q = qkv[:, :, 0].permute(0, 2, 1, 3)
            k = qkv[:, :, 1].permute(0, 2, 1, 3)
            v = qkv[:, :, 2].permute(0, 2, 1, 3)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v).permute(0, 2, 1, 3).reshape(B, L, self.d_model)
            x = x + blk["proj"](ctx)
            h2 = blk["ln2"](x)
            x = x + blk["fc2"](torch.nn.functional.gelu(blk["fc1"](h2), approximate="tanh"))
        x = self.ln_f(x)
        m = attention_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


@dataclass(frozen=True)
class ModelSpec:
    subject_id: str
    model_name: str
    category: str           # CV | NLP
    task_id: Optional[int]  # utils.TASKS id, or None for custom (LeNet5)
    input_size: int         # image spatial H=W for CV, or seq_len for NLP
    scale_label: str
    in_rq1: bool = True
    in_rq2: bool = True
    in_rq3: bool = True
    # RQ2 grid sizes M for k=1, 2, 3 (total M^k inputs enumerated)
    rq2_grid_k: Tuple[int, int, int] = (256, 32, 16)
    # RQ1 fuzzing counts: (random_samples, pgd_restarts, pgd_steps, certified_samples)
    rq1_budget: Tuple[int, int, int, int] = (2000, 5, 25, 25)


COMPILER_MODELS: List[ModelSpec] = [
    # ---- Computer Vision (small -> large) ----
    ModelSpec(
        "lenet5_32", "LeNet-5", "CV", None, 32, "3x32x32 (62K)",
        rq2_grid_k=(256, 64, 16), rq1_budget=(10000, 10, 40, 40),
    ),
    ModelSpec(
        "squeezenet_1_1_224", "SqueezeNet-1.1", "CV", 0, 224, "3x224x224 (1.2M)",
        rq2_grid_k=(256, 32, 12), rq1_budget=(2000, 6, 25, 25),
    ),
    ModelSpec(
        "mobilenet_v2_224", "MobileNetV2", "CV", 1, 224, "3x224x224 (3.5M)",
        rq2_grid_k=(256, 32, 12), rq1_budget=(2000, 6, 25, 25),
    ),
    ModelSpec(
        "resnet18_64", "ResNet-18 (64x64)", "CV", 2, 64, "3x64x64 (11.7M)",
        rq2_grid_k=(256, 48, 16), rq1_budget=(5000, 8, 30, 30),
    ),
    ModelSpec(
        "resnet18_224", "ResNet-18 (224x224)", "CV", 2, 224, "3x224x224 (11.7M)",
        rq2_grid_k=(256, 32, 10), rq1_budget=(1500, 5, 20, 20),
    ),
    ModelSpec(
        "resnet50_224", "ResNet-50", "CV", 4, 224, "3x224x224 (25.6M)",
        rq2_grid_k=(128, 24, 8), rq1_budget=(1000, 4, 15, 15),
    ),
    ModelSpec(
        "vit_b_16_224", "ViT-B/16", "CV", 7, 224, "3x224x224 (86.6M)",
        rq2_grid_k=(128, 16, 8), rq1_budget=(500, 3, 12, 10),
    ),
    # ---- Natural Language Processing (encoder + decoder, seq scaling) ----
    ModelSpec(
        "tiny_nlp_transformer_s32", "TinyTransformer-2L (L=32)", "NLP", None, 32, "L=32 (1.3M)",
        rq2_grid_k=(256, 32, 12), rq1_budget=(3000, 0, 0, 25),
    ),
    ModelSpec(
        "all_minilm_l6_v2_s32", "all-MiniLM-L6-v2 (L=32)", "NLP", 3, 32, "L=32 (22.7M)",
        rq2_grid_k=(256, 32, 12), rq1_budget=(2000, 0, 0, 20),
    ),
    ModelSpec(
        "all_minilm_l6_v2_s128", "all-MiniLM-L6-v2 (L=128)", "NLP", 3, 128, "L=128 (22.7M)",
        in_rq1=False, in_rq2=False, in_rq3=True,
        rq2_grid_k=(128, 16, 8), rq1_budget=(1000, 0, 0, 15),
    ),
    ModelSpec(
        "distilbert_sst2_s32", "DistilBERT-SST2 (L=32)", "NLP", 6, 32, "L=32 (67.0M)",
        rq2_grid_k=(128, 24, 8), rq1_budget=(1000, 0, 0, 15),
    ),
    ModelSpec(
        "gpt2_s32", "GPT-2 (L=32)", "NLP", 10, 32, "L=32 (124.4M)",
        rq2_grid_k=(64, 16, 6), rq1_budget=(500, 0, 0, 10),
    ),
    ModelSpec(
        "smollm2_135m_s32", "SmolLM2-135M (L=32)", "NLP", 8, 32, "L=32 (134.5M)",
        in_rq1=True, in_rq2=False, in_rq3=True,
        rq2_grid_k=(64, 16, 6), rq1_budget=(300, 0, 0, 8),
    ),
]

MODEL_SPECS_BY_ID: Dict[str, ModelSpec] = {m.subject_id: m for m in COMPILER_MODELS}


@dataclass(frozen=True)
class CompilerSettingSpec:
    setting_id: str
    certification_setting: str   # Black-box | White-box
    ref_system: str
    opt_system: str
    opt_config_p1: str
    opt_config_p2: str
    p1_kind: str                 # eager | tvm_opt0 | tvm_opt2
    p2_kind: str                 # tvm_opt3 | mlir
    supported: bool = True
    unsupported_reason: str = ""


COMPILER_SETTINGS: List[CompilerSettingSpec] = [
    CompilerSettingSpec(
        setting_id="bb_eager_vs_tvm",
        certification_setting="Black-box",
        ref_system="PyTorch Eager",
        opt_system="TVM",
        opt_config_p1="PyTorch Eager FP32 (TF32=off, cuDNN deterministic)",
        opt_config_p2="TVM Relax opt_level=3, fuse=True (FoldConstant+FuseOps+FuseTIR+DCE), schedule=reduction (dlight.gpu.Reduction+GeneralReduction+Fallback)",
        p1_kind="eager",
        p2_kind="tvm_opt3",
        supported=True,
    ),
    CompilerSettingSpec(
        setting_id="wb_tvm_opt0_vs_opt3",
        certification_setting="White-box",
        ref_system="TVM (Opt-A: opt0_nofuse_fallback)",
        opt_system="TVM (Opt-B: opt3_fuse_reduction)",
        opt_config_p1="TVM Relax opt_level=0, fuse=False (LegalizeOps only), schedule=fallback (serial dlight.gpu.Fallback)",
        opt_config_p2="TVM Relax opt_level=3, fuse=True (FoldConstant+FuseOps+FuseTIR+DCE), schedule=reduction (dlight.gpu.Reduction+GeneralReduction+Fallback)",
        p1_kind="tvm_opt0",
        p2_kind="tvm_opt3",
        supported=True,
    ),
    CompilerSettingSpec(
        setting_id="wb_tvm_opt2_vs_opt3",
        certification_setting="White-box",
        ref_system="TVM (Opt-A: opt2_fuse_fallback)",
        opt_system="TVM (Opt-B: opt3_fuse_reduction)",
        opt_config_p1="TVM Relax opt_level=2, fuse=True (FoldConstant+FuseOps+FuseTIR), schedule=fallback (serial dlight.gpu.Fallback)",
        opt_config_p2="TVM Relax opt_level=3, fuse=True (FoldConstant+FuseOps+FuseTIR+DCE), schedule=reduction (dlight.gpu.Reduction+GeneralReduction+Fallback)",
        p1_kind="tvm_opt2",
        p2_kind="tvm_opt3",
        supported=True,
    ),
    CompilerSettingSpec(
        setting_id="bb_eager_vs_mlir",
        certification_setting="Black-box",
        ref_system="PyTorch Eager",
        opt_system="MLIR (IREE CUDA O3)",
        opt_config_p1="PyTorch Eager FP32 (TF32=off, cuDNN deterministic)",
        opt_config_p2="IREE MLIR 3.14.0 (ONNX opset 17 -> torch/linalg/gpu/nvvm MLIR -> CUDA sm_89 VMFB, --iree-opt-level=O3)",
        p1_kind="eager",
        p2_kind="mlir",
        supported=True,
    ),
    CompilerSettingSpec(
        setting_id="wb_tvm_vs_mlir",
        certification_setting="White-box",
        ref_system="TVM (Opt-B: opt3_fuse_reduction)",
        opt_system="MLIR (IREE CUDA O3)",
        opt_config_p1="TVM Relax opt_level=3, fuse=True (FoldConstant+FuseOps+FuseTIR+DCE), schedule=reduction",
        opt_config_p2="IREE MLIR 3.14.0 (ONNX opset 17 -> torch/linalg/gpu/nvvm MLIR -> CUDA sm_89 VMFB, --iree-opt-level=O3)",
        p1_kind="tvm_opt3",
        p2_kind="mlir",
        supported=True,
    ),
    CompilerSettingSpec(
        setting_id="bb_eager_vs_ort",
        certification_setting="Black-box",
        ref_system="PyTorch Eager",
        opt_system="ONNX Runtime (all)",
        opt_config_p1="PyTorch Eager FP32 (TF32=off, cuDNN deterministic)",
        opt_config_p2="ONNX Runtime 1.21.1 CUDA EP (ORT_ENABLE_ALL, use_tf32=0, conv_algo_search=EXHAUSTIVE)",
        p1_kind="eager",
        p2_kind="ort_all",
        supported=True,
    ),
    CompilerSettingSpec(
        setting_id="wb_ort_disable_vs_all",
        certification_setting="White-box",
        ref_system="ONNX Runtime (disable)",
        opt_system="ONNX Runtime (all)",
        opt_config_p1="ONNX Runtime 1.21.1 CUDA EP (ORT_DISABLE_ALL, use_tf32=0, conv_algo_search=EXHAUSTIVE)",
        opt_config_p2="ONNX Runtime 1.21.1 CUDA EP (ORT_ENABLE_ALL, use_tf32=0, conv_algo_search=EXHAUSTIVE)",
        p1_kind="ort_disable",
        p2_kind="ort_all",
        supported=True,
    ),
]

SETTINGS_BY_ID: Dict[str, CompilerSettingSpec] = {s.setting_id: s for s in COMPILER_SETTINGS}


def load_compiler_model_and_domain(
    spec: ModelSpec,
    device: str = "cuda",
) -> Tuple[nn.Module, utils.InputDomain, Tuple[torch.Tensor, ...], int]:
    """Load model in strict FP32 eval mode, its InputDomain, deterministic example inputs,
    and total parameter count."""
    compilers.strict_fp32()
    utils.set_random_seed(utils.SEED, deterministic=True)
    # Prefer local HuggingFace cache so workers never block on network
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if spec.subject_id == "lenet5_32":
        model = LeNet5(seed=utils.SEED).eval().requires_grad_(False).to(device)
        domain = utils.image_domain(32)
    elif spec.subject_id == "tiny_nlp_transformer_s32":
        model = TinyNLPTransformer(seed=utils.SEED).eval().requires_grad_(False).to(device)
        domain = utils.token_domain(8192, spec.input_size, token_type=False)
    else:
        assert spec.task_id is not None
        model = utils.load_model(spec.task_id, device=device)
        if spec.category == "CV":
            domain = utils.image_domain(spec.input_size)
        else:
            # Infer vocab size from model config
            cfg = getattr(getattr(model, "net", model), "config", None)
            vocab_size = int(getattr(cfg, "vocab_size", 30522))
            domain = utils.token_domain(vocab_size, spec.input_size, token_type=False)

    param_count = sum(p.numel() for p in model.parameters())
    gen = torch.Generator().manual_seed(utils.SEED)
    example_inputs = tuple(x.to(device) for x in domain.sample(1, generator=gen))
    # For NLP models, ensure attention_mask has all 1s (valid non-empty token sequence)
    if spec.category == "NLP" and len(example_inputs) >= 2:
        ids = example_inputs[0].clamp(min=100, max=min(domain.meta.get("vocab_size", 30000) - 10, 29000))
        mask = torch.ones_like(example_inputs[1])
        example_inputs = (ids, mask) + example_inputs[2:]
    return model, domain, example_inputs, int(param_count)


def compile_pair_for_setting(
    spec: ModelSpec,
    setting: CompilerSettingSpec,
    model: nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    *,
    cache_dir: str = DEFAULT_CACHE_DIR,
    force_recompile: bool = False,
) -> Tuple[Any, Any, float, float]:
    """Return `(prog_1, prog_2, compile_s_1, compile_s_2)` using persistent caching."""

    def _build(kind: str):
        if kind == "eager":
            p = compilers.compile_eager(model, example_inputs)
            return p, 0.0
        if kind == "tvm_opt0":
            p, _ = get_cached_tvm(
                spec.subject_id, model, example_inputs,
                schedule="fallback", fuse=False, opt_level=0,
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            return p, float(p.compile_seconds)
        if kind == "tvm_opt2":
            p, _ = get_cached_tvm(
                spec.subject_id, model, example_inputs,
                schedule="fallback", fuse=True, opt_level=2,
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            return p, float(p.compile_seconds)
        if kind == "tvm_opt3":
            p, _ = get_cached_tvm(
                spec.subject_id, model, example_inputs,
                schedule="reduction", fuse=True, opt_level=3,
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            return p, float(p.compile_seconds)
        if kind == "mlir":
            p, _ = get_cached_mlir(
                spec.subject_id, model, example_inputs,
                opt_level=3, opset=17,
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            return p, float(p.compile_seconds)
        if kind in ("ort_disable", "ort_all"):
            lvl = "disable" if kind == "ort_disable" else "all"
            if (setting.setting_id == "wb_ort_disable_vs_all"
                    and spec.subject_id in ORT_WB_ONNX_FRONTEND_MODELS):
                emode = None  # Use OnnxFrontend directly on ort_optimized_{level}.onnx
            else:
                emode = "torch_export"
            p, _ = get_cached_ort(
                spec.subject_id, model, example_inputs,
                graph_optimization=lvl, conv_algo_search="EXHAUSTIVE",
                extract_mode=emode,
                cache_dir=cache_dir, force_recompile=force_recompile,
            )
            return p, float(p.compile_seconds)
        raise ValueError(f"Unsupported backend kind: {kind}")

    p1, t1 = _build(setting.p1_kind)
    p2, t2 = _build(setting.p2_kind)
    return p1, p2, t1, t2


def certifier_config_for_setting(setting: CompilerSettingSpec, spec: ModelSpec) -> Dict[str, Any]:
    # Keep full-depth backsub (window=0) for white-box prefix-matched TVM & compact models;
    # use windowed backsub (window=4) on deep 224x224 black-box / unfused-vs-fused CNNs/ViTs.
    use_window = (
        4
        if (setting.setting_id != "wb_tvm_opt2_vs_opt3" and spec.input_size >= 224)
        else 0
    )
    cfg: Dict[str, Any] = {
        "method": "backsub",
        "check_extraction": True,
        "zonotope_generators": 0,
        "backsub_memory": 1.2e9,
        "backsub_batch": 32 if spec.input_size >= 224 else 64,
        "backsub_window": use_window,
        "fast_l2": True,
    }
    if setting.p1_kind == "eager":
        cfg["reference"] = "eager"
        cfg["assume_sum_of_products_conv"] = True
        cfg["probe_orders"] = False
    else:
        cfg["reference"] = "program_1"
        if setting.p1_kind in ("ort_disable", "ort_all", "mlir") or setting.p2_kind in ("ort_disable", "ort_all", "mlir"):
            cfg["assume_sum_of_products_conv"] = True
            cfg["probe_orders"] = False
    return cfg
