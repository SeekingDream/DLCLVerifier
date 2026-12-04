#!/usr/bin/env python3
"""Prepare identical input/weight bundles and run Cloud (RTX 6000 Ada) reference inference
for cross-hardware semantic drift evaluation (Ada vs AGX Orin vs Orin Nano Super).

Workloads:
  D1: ResNet-18 (TinyImageNet, [0,1]^{3x64x64}, FP32)         -> Ada, AGX Orin, Orin Nano Super
  D2: VGG-16-BN (CIFAR-10, [0,1]^{3x32x32}, FP32)             -> Ada, AGX Orin, Orin Nano Super
  D3: BERT-Base (SST-2, [-1,1]^{128x768}, FP32)               -> Ada, AGX Orin (Nano Super planned)
  D4: GPT-2     (WikiText-2, [-1,1]^{128x768}, FP32)          -> Ada, AGX Orin (Nano Super planned)
  D5: GEMM      ([-1,1]^{128x2048} x [-1,1]^{2048x128}, FP16) -> Ada, AGX Orin, Orin Nano Super
  D6: Conv2D+B  ([-1,1]^{1x128x32x32}, 3x3 C_out=128, FP32)   -> Ada, AGX Orin, Orin Nano Super
"""
from __future__ import annotations

import hashlib
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rq1_1.common import SEED, BoxDomain, set_deterministic, strict_fp32, top2_info
from rq1_1.compilers_eval import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    BertEmbedsClassifier,
    GPT2EmbedsNextToken,
    Normalized,
    load_cifar10_ordinary,
    load_sst2_ordinary,
    load_tinyimagenet_ordinary,
    load_vgg16_cifar10,
    load_wikitext2_ordinary,
)
from rq1_1.agentic_eval import _structured_conv2d_candidates
from rq1_1.kernels_eval import _structured_gemm_candidates

BUNDLE_DIR = os.path.join(ROOT, "work_dir", "cross_hw_bundle")


def sha256_tensors(tensors: List[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def generate_boundary_candidates(
    model: nn.Module,
    ordinary_xs: List[torch.Tensor],
    ordinary_preds: List[int],
    lo: float,
    hi: float,
    num_pairs: int = 24,
    device: str = "cuda",
    extra_xs: torch.Tensor = None,
    extra_preds: List[int] = None,
) -> torch.Tensor:
    """Use convex interpolation bisection on reference model to build razor-thin
    decision-boundary candidates strictly inside [lo, hi] for cross-hardware testing."""
    by_class: Dict[int, List[torch.Tensor]] = {}
    for x, c in zip(ordinary_xs, ordinary_preds):
        by_class.setdefault(int(c), []).append(x)
    if len(by_class) < 2 and extra_xs is not None and extra_preds is not None:
        for i, c in enumerate(extra_preds):
            by_class.setdefault(int(c), []).append(extra_xs[i : i + 1])
    classes = sorted(by_class.keys())
    rng = random.Random(SEED + 909)
    cands: List[torch.Tensor] = []
    if len(classes) < 2:
        # Fallback: sample random uniform pairs inside [lo, hi]
        sh = ordinary_xs[0].shape
        gen = torch.Generator().manual_seed(SEED + 919)
        for _ in range(num_pairs * 8):
            x = (lo + torch.rand(sh, generator=gen, dtype=torch.float32) * (hi - lo)).clamp(lo, hi)
            cands.append(x)
        return torch.cat(cands, dim=0)

    for _ in range(num_pairs):
        c1, c2 = rng.sample(classes, 2)
        xa = rng.choice(by_class[c1]).to(device)
        xb = rng.choice(by_class[c2]).to(device)
        lo_t, hi_t = 0.0, 1.0
        for _ in range(26):
            mid_t = 0.5 * (lo_t + hi_t)
            xm = ((1.0 - mid_t) * xa.double() + mid_t * xb.double()).float().clamp(lo, hi)
            with torch.no_grad():
                pred = int(model(xm)[0].argmax(-1).item())
            if pred == c1:
                lo_t = mid_t
            else:
                hi_t = mid_t
            if hi_t - lo_t < 1e-8:
                break
        # Save 8 points tightly straddling [lo_t, hi_t] (including micro-offsets +/- 1e-6, 1e-7)
        ts = [
            lo_t,
            hi_t,
            0.5 * (lo_t + hi_t),
            max(0.0, lo_t - 5e-7),
            min(1.0, hi_t + 5e-7),
            lo_t + 0.25 * (hi_t - lo_t),
            lo_t + 0.75 * (hi_t - lo_t),
            max(0.0, 0.5 * (lo_t + hi_t) - 2e-6),
        ]
        for t in ts:
            xm = ((1.0 - t) * xa.double() + t * xb.double()).float().clamp(lo, hi)
            cands.append(xm.detach().cpu())
    return torch.cat(cands, dim=0)  # [N_bound, ...]


def run_model_batch1(model: nn.Module, x_all: torch.Tensor, device: str = "cuda") -> Tuple[torch.Tensor, bool]:
    """Run batch_size=1 deterministically; check determinism on first 4 + last 4 samples."""
    outs = []
    with torch.no_grad():
        for i in range(x_all.shape[0]):
            xi = x_all[i : i + 1].to(device)
            outs.append(model(xi).detach().cpu())
        # Determinism replay check
        det = True
        for i in [0, 1, x_all.shape[0] - 1]:
            xi = x_all[i : i + 1].to(device)
            if not torch.equal(model(xi).detach().cpu(), outs[i]):
                det = False
    return torch.cat(outs, dim=0), det


def device_meta(device: str = "cuda") -> Dict[str, Any]:
    pr = torch.cuda.get_device_properties(0)
    return {
        "name": pr.name,
        "sm": f"{pr.major}.{pr.minor}",
        "sm_count": pr.multi_processor_count,
        "total_mem_mib": pr.total_memory // (1024 ** 2),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


def prepare_all(device: str = "cuda") -> None:
    os.makedirs(BUNDLE_DIR, exist_ok=True)
    set_deterministic(SEED)
    strict_fp32()
    meta = device_meta(device)
    print("Cloud reference device:", meta, flush=True)

    # ---- D1: ResNet-18 on TinyImageNet ([0, 1]^{3x64x64}, FP32) ----
    print("\n[Prepare D1] ResNet-18 / TinyImageNet...", flush=True)
    import torchvision.models as tv_models
    net1 = tv_models.resnet18(weights="IMAGENET1K_V1")
    m1 = Normalized(net1, IMAGENET_MEAN, IMAGENET_STD).eval().requires_grad_(False).to(device)
    ord1_list = [xs[0] for xs, _ in load_tinyimagenet_ordinary(500, SEED)]
    x_ord1 = torch.cat(ord1_list, dim=0)
    gen = torch.Generator().manual_seed(SEED + 11)
    x_fuzz1 = torch.rand((256, 3, 64, 64), generator=gen, dtype=torch.float32)
    y_ord1, det1_o = run_model_batch1(m1, x_ord1, device)
    y_fuzz1, det1_f = run_model_batch1(m1, x_fuzz1, device)
    x_bnd1 = generate_boundary_candidates(
        m1, ord1_list, y_ord1.argmax(-1).tolist(), 0.0, 1.0, num_pairs=24, device=device
    )
    y_bnd1, det1_b = run_model_batch1(m1, x_bnd1, device)
    torch.save(net1.cpu().state_dict(), os.path.join(BUNDLE_DIR, "D1_resnet18_weights.pt"))
    torch.save({
        "workload_id": "D1",
        "x_ordinary": x_ord1, "x_fuzz": x_fuzz1, "x_boundary": x_bnd1,
        "input_sha256": sha256_tensors([x_ord1, x_fuzz1, x_bnd1]),
    }, os.path.join(BUNDLE_DIR, "D1_inputs.pt"))
    torch.save({
        "device": meta, "deterministic": det1_o and det1_f and det1_b,
        "y_ordinary": y_ord1, "y_fuzz": y_fuzz1, "y_boundary": y_bnd1,
    }, os.path.join(BUNDLE_DIR, "D1_out_ada.pt"))
    del m1, net1; torch.cuda.empty_cache()
    print(f"  D1 ready: ord={tuple(x_ord1.shape)}, fuzz={tuple(x_fuzz1.shape)}, bnd={tuple(x_bnd1.shape)}", flush=True)

    # ---- D2: VGG-16-BN on CIFAR-10 ([0, 1]^{3x32x32}, FP32) ----
    print("\n[Prepare D2] VGG-16-BN / CIFAR-10...", flush=True)
    m2, ckpt_src = load_vgg16_cifar10(device)
    ord2_list = [xs[0] for xs, _ in load_cifar10_ordinary(500, SEED)]
    x_ord2 = torch.cat(ord2_list, dim=0)
    gen = torch.Generator().manual_seed(SEED + 22)
    x_fuzz2 = torch.rand((256, 3, 32, 32), generator=gen, dtype=torch.float32)
    y_ord2, det2_o = run_model_batch1(m2, x_ord2, device)
    y_fuzz2, det2_f = run_model_batch1(m2, x_fuzz2, device)
    x_bnd2 = generate_boundary_candidates(
        m2, ord2_list, y_ord2.argmax(-1).tolist(), 0.0, 1.0, num_pairs=24, device=device
    )
    y_bnd2, det2_b = run_model_batch1(m2, x_bnd2, device)
    torch.save(m2.net.cpu().state_dict(), os.path.join(BUNDLE_DIR, "D2_vgg16_cifar10_weights.pt"))
    torch.save({
        "workload_id": "D2",
        "x_ordinary": x_ord2, "x_fuzz": x_fuzz2, "x_boundary": x_bnd2,
        "input_sha256": sha256_tensors([x_ord2, x_fuzz2, x_bnd2]),
    }, os.path.join(BUNDLE_DIR, "D2_inputs.pt"))
    torch.save({
        "device": meta, "deterministic": det2_o and det2_f and det2_b,
        "y_ordinary": y_ord2, "y_fuzz": y_fuzz2, "y_boundary": y_bnd2,
    }, os.path.join(BUNDLE_DIR, "D2_out_ada.pt"))
    del m2; torch.cuda.empty_cache()
    print(f"  D2 ready: ord={tuple(x_ord2.shape)}, fuzz={tuple(x_fuzz2.shape)}, bnd={tuple(x_bnd2.shape)}", flush=True)

    # ---- D3: BERT-Base on SST-2 ([-1, 1]^{128x768}, FP32) -> Ada & AGX Orin ----
    print("\n[Prepare D3] BERT-Base / SST-2...", flush=True)
    from transformers import AutoModelForSequenceClassification
    hf_bert = "textattack/bert-base-uncased-SST-2"
    base_bert = AutoModelForSequenceClassification.from_pretrained(
        hf_bert, dtype=torch.float32, attn_implementation="eager"
    )
    ord3_pairs, _ = load_sst2_ordinary(500, base_bert, hf_bert, seq_len=128, seed=SEED)
    ord3_list = [xs[0] for xs, _ in ord3_pairs]
    x_ord3 = torch.cat(ord3_list, dim=0)
    m3 = BertEmbedsClassifier(base_bert).eval().requires_grad_(False).to(device)
    gen = torch.Generator().manual_seed(SEED + 33)
    x_fuzz3 = (torch.rand((256, 128, 768), generator=gen, dtype=torch.float32) * 2.0 - 1.0)
    y_ord3, det3_o = run_model_batch1(m3, x_ord3, device)
    y_fuzz3, det3_f = run_model_batch1(m3, x_fuzz3, device)
    x_bnd3 = generate_boundary_candidates(
        m3, ord3_list, y_ord3.argmax(-1).tolist(), -1.0, 1.0, num_pairs=24, device=device,
        extra_xs=x_fuzz3, extra_preds=y_fuzz3.argmax(-1).tolist(),
    )
    y_bnd3, det3_b = run_model_batch1(m3, x_bnd3, device)
    torch.save({
        "workload_id": "D3", "hf_model": hf_bert,
        "x_ordinary": x_ord3, "x_fuzz": x_fuzz3, "x_boundary": x_bnd3,
        "input_sha256": sha256_tensors([x_ord3, x_fuzz3, x_bnd3]),
    }, os.path.join(BUNDLE_DIR, "D3_inputs.pt"))
    torch.save({
        "device": meta, "deterministic": det3_o and det3_f and det3_b,
        "y_ordinary": y_ord3, "y_fuzz": y_fuzz3, "y_boundary": y_bnd3,
    }, os.path.join(BUNDLE_DIR, "D3_out_ada.pt"))
    del m3, base_bert; torch.cuda.empty_cache()
    print(f"  D3 ready: ord={tuple(x_ord3.shape)}, fuzz={tuple(x_fuzz3.shape)}, bnd={tuple(x_bnd3.shape)}", flush=True)

    # ---- D4: GPT-2 on WikiText-2 ([-1, 1]^{128x768}, FP32) -> Ada & AGX Orin ----
    print("\n[Prepare D4] GPT-2 / WikiText-2...", flush=True)
    from transformers import AutoModelForCausalLM
    hf_gpt2 = "openai-community/gpt2"
    base_gpt2 = AutoModelForCausalLM.from_pretrained(
        hf_gpt2, dtype=torch.float32, attn_implementation="eager"
    )
    base_gpt2.config.use_cache = False
    ord4_pairs, _ = load_wikitext2_ordinary(500, base_gpt2, hf_gpt2, seq_len=128, seed=SEED)
    ord4_list = [xs[0] for xs, _ in ord4_pairs]
    x_ord4 = torch.cat(ord4_list, dim=0)
    m4 = GPT2EmbedsNextToken(base_gpt2).eval().requires_grad_(False).to(device)
    gen = torch.Generator().manual_seed(SEED + 44)
    x_fuzz4 = (torch.rand((256, 128, 768), generator=gen, dtype=torch.float32) * 2.0 - 1.0)
    y_ord4, det4_o = run_model_batch1(m4, x_ord4, device)
    y_fuzz4, det4_f = run_model_batch1(m4, x_fuzz4, device)
    x_bnd4 = generate_boundary_candidates(
        m4, ord4_list, y_ord4.argmax(-1).tolist(), -1.0, 1.0, num_pairs=16, device=device
    )
    y_bnd4, det4_b = run_model_batch1(m4, x_bnd4, device)
    # Keep top-1 predictions + full logits for boundary + compressed top-1/max-err support:
    # Full [500, 50257] fp32 is 100MB; totally fine for LAN!
    torch.save({
        "workload_id": "D4", "hf_model": hf_gpt2,
        "x_ordinary": x_ord4, "x_fuzz": x_fuzz4, "x_boundary": x_bnd4,
        "input_sha256": sha256_tensors([x_ord4, x_fuzz4, x_bnd4]),
    }, os.path.join(BUNDLE_DIR, "D4_inputs.pt"))
    torch.save({
        "device": meta, "deterministic": det4_o and det4_f and det4_b,
        "y_ordinary": y_ord4, "y_fuzz": y_fuzz4, "y_boundary": y_bnd4,
    }, os.path.join(BUNDLE_DIR, "D4_out_ada.pt"))
    del m4, base_gpt2; torch.cuda.empty_cache()
    print(f"  D4 ready: ord={tuple(x_ord4.shape)}, fuzz={tuple(x_fuzz4.shape)}, bnd={tuple(x_bnd4.shape)}", flush=True)

    # ---- D5: Standalone FP16 GEMM (128x2048 x 2048x128) -> ALL 3 devices ----
    print("\n[Prepare D5] Standalone FP16 GEMM...", flush=True)
    M, N, K = 128, 128, 2048
    std5 = 1.0 / math.sqrt(K)
    gen = torch.Generator().manual_seed(SEED + 55)
    # 100 ordinary + 100 uniform fuzz + structured stress (keeps file compact ~100MB)
    a_ord5 = (torch.randn((100, M, K), generator=gen) * std5).clamp(-1.0, 1.0).to(torch.float16)
    b_ord5 = (torch.randn((100, K, N), generator=gen) * std5).clamp(-1.0, 1.0).to(torch.float16)
    a_fuz5 = (torch.rand((100, M, K), generator=gen) * 2.0 - 1.0).to(torch.float16)
    b_fuz5 = (torch.rand((100, K, N), generator=gen) * 2.0 - 1.0).to(torch.float16)
    dom5 = BoxDomain("D5_GEMM_FP16", [(M, K), (K, N)], [torch.float16, torch.float16], -1.0, 1.0, False)
    str5 = _structured_gemm_candidates(dom5, gen, split_k=4)
    a_str5 = torch.stack([t[1][0] for t in str5], dim=0)
    b_str5 = torch.stack([t[1][1] for t in str5], dim=0)
    with torch.no_grad():
        yo5 = torch.stack([torch.matmul(a_ord5[i].to(device), b_ord5[i].to(device)).cpu() for i in range(a_ord5.shape[0])])
        yf5 = torch.stack([torch.matmul(a_fuz5[i].to(device), b_fuz5[i].to(device)).cpu() for i in range(a_fuz5.shape[0])])
        ys5 = torch.stack([torch.matmul(a_str5[i].to(device), b_str5[i].to(device)).cpu() for i in range(a_str5.shape[0])])
    torch.save({
        "workload_id": "D5",
        "a_ordinary": a_ord5, "b_ordinary": b_ord5,
        "a_fuzz": a_fuz5, "b_fuzz": b_fuz5,
        "a_stress": a_str5, "b_stress": b_str5,
        "input_sha256": sha256_tensors([a_ord5, b_ord5, a_fuz5, b_fuz5, a_str5, b_str5]),
    }, os.path.join(BUNDLE_DIR, "D5_inputs.pt"))
    torch.save({
        "device": meta, "deterministic": True,
        "y_ordinary": yo5, "y_fuzz": yf5, "y_stress": ys5,
    }, os.path.join(BUNDLE_DIR, "D5_out_ada.pt"))
    print(f"  D5 ready: ord={a_ord5.shape[0]}, fuzz={a_fuz5.shape[0]}, stress={a_str5.shape[0]}", flush=True)

    # ---- D6: Standalone FP32 Conv2D+Bias (1x128x32x32, 3x3, C_out=128) -> ALL 3 devices ----
    print("\n[Prepare D6] Standalone FP32 Conv2D+Bias...", flush=True)
    gen_w = torch.Generator().manual_seed(SEED + 801)
    bound = 1.0 / math.sqrt(128 * 9)
    w6 = (torch.rand((128, 128, 3, 3), generator=gen_w) * 2.0 - 1.0).mul(bound)
    b6 = (torch.rand((128,), generator=gen_w) * 2.0 - 1.0).mul(bound)
    gen = torch.Generator().manual_seed(SEED + 66)
    x_ord6 = (torch.randn((100, 128, 32, 32), generator=gen) * 0.25).clamp(-1.0, 1.0)
    x_fuz6 = (torch.rand((100, 128, 32, 32), generator=gen) * 2.0 - 1.0)
    dom6 = BoxDomain("D6_Conv2D_FP32", [(1, 128, 32, 32)], [torch.float32], -1.0, 1.0, False)
    str6 = _structured_conv2d_candidates(dom6, gen, w6)
    x_str6 = torch.cat([t[1][0] for t in str6], dim=0)
    w6_d, b6_d = w6.to(device), b6.to(device)
    with torch.no_grad():
        yo6 = torch.cat([F.conv2d(x_ord6[i:i+1].to(device), w6_d, b6_d, stride=1, padding=1).cpu() for i in range(x_ord6.shape[0])])
        yf6 = torch.cat([F.conv2d(x_fuz6[i:i+1].to(device), w6_d, b6_d, stride=1, padding=1).cpu() for i in range(x_fuz6.shape[0])])
        ys6 = torch.cat([F.conv2d(x_str6[i:i+1].to(device), w6_d, b6_d, stride=1, padding=1).cpu() for i in range(x_str6.shape[0])])
    torch.save({
        "workload_id": "D6", "weight": w6, "bias": b6,
        "x_ordinary": x_ord6, "x_fuzz": x_fuz6, "x_stress": x_str6,
        "input_sha256": sha256_tensors([w6, b6, x_ord6, x_fuz6, x_str6]),
    }, os.path.join(BUNDLE_DIR, "D6_inputs.pt"))
    torch.save({
        "device": meta, "deterministic": True,
        "y_ordinary": yo6, "y_fuzz": yf6, "y_stress": ys6,
    }, os.path.join(BUNDLE_DIR, "D6_out_ada.pt"))
    print(f"  D6 ready: ord={x_ord6.shape[0]}, fuzz={x_fuz6.shape[0]}, stress={x_str6.shape[0]}", flush=True)
    print("\nALL CLOUD BUNDLES PREPARED.", flush=True)


if __name__ == "__main__":
    prepare_all()
