#!/usr/bin/env python3
"""Independent fresh-process witness replay verifier for all RQ1.1 saved witnesses."""
from __future__ import annotations

import json
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rq1_1.agentic_eval import (
    AGENTIC_TOLERANCES,
    _make_triton_conv2d_bias_candidate,
    _make_triton_matmul_relu_candidate,
)
from rq1_1.common import (
    SEED,
    BoxDomain,
    set_deterministic,
    strict_fp32,
    verify_witness_classifier,
    verify_witness_kernel,
    write_json,
)
from rq1_1.compilers_eval import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    BertEmbedsClassifier,
    GPT2EmbedsNextToken,
    Normalized,
    compile_torch_inductor,
    compile_tvm_relax_cached,
    load_vgg16_cifar10,
)
from rq1_1.kernels_eval import (
    KERNEL_TOLERANCES,
    _build_k1_triton_flash_attn,
    _build_k2_triton_welford_layernorm,
    _build_k3_tilelang_splitk_gemm,
    _build_k4_tilelang_causal_flash_attn,
)

WITNESS_DIR = os.path.join(ROOT, "results", "rq1_1", "witnesses")
OUT_PATH = os.path.join(ROOT, "results", "rq1_1", "raw", "witness_replay_verification.json")


def replay_all(device: str = "cuda") -> None:
    report = {}

    def load_w(sid: str):
        p = os.path.join(WITNESS_DIR, f"{sid}_witness.pt")
        payload = torch.load(p, map_location="cpu", weights_only=False)
        return tuple(payload["inputs"]), p

    # C1
    set_deterministic(SEED); strict_fp32()
    import torchvision.models as tv_models
    xs, p = load_w("C1")
    m = Normalized(tv_models.resnet18(weights="IMAGENET1K_V1"), IMAGENET_MEAN, IMAGENET_STD).eval().to(device)
    opt, _, _ = compile_tvm_relax_cached(m, xs, opt_level=3, cache_tag="C1_resnet18_64", device=device)
    dom = BoxDomain("TinyImageNet", [(3, 64, 64)], [torch.float32], 0.0, 1.0, True)
    report["C1"] = verify_witness_classifier(m, opt, xs, dom, device)
    del m, opt; torch.cuda.empty_cache()

    # C2
    set_deterministic(SEED); strict_fp32()
    from transformers import AutoModelForSequenceClassification
    xs, p = load_w("C2")
    base = AutoModelForSequenceClassification.from_pretrained("textattack/bert-base-uncased-SST-2", dtype=torch.float32, attn_implementation="eager")
    m = BertEmbedsClassifier(base).eval().to(device)
    opt, _, _ = compile_tvm_relax_cached(m, xs, opt_level=2, cache_tag="C2_bert_base_sst2", device=device)
    dom = BoxDomain("SST2", [(128, 768)], [torch.float32], -1.0, 1.0, True)
    report["C2"] = verify_witness_classifier(m, opt, xs, dom, device)
    del m, base, opt; torch.cuda.empty_cache()

    # C3
    set_deterministic(SEED); strict_fp32()
    xs, p = load_w("C3")
    m, _ = load_vgg16_cifar10(device)
    opt, _ = compile_torch_inductor(m, xs, mode="default", device=device)
    dom = BoxDomain("CIFAR10", [(3, 32, 32)], [torch.float32], 0.0, 1.0, True)
    report["C3"] = verify_witness_classifier(m, opt, xs, dom, device)
    del m, opt; torch.cuda.empty_cache()

    # C4
    set_deterministic(SEED); strict_fp32()
    from transformers import AutoModelForCausalLM
    xs, p = load_w("C4")
    base = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", dtype=torch.float32, attn_implementation="eager")
    base.config.use_cache = False
    m = GPT2EmbedsNextToken(base).eval().to(device)
    opt, _ = compile_torch_inductor(m, xs, mode="default", device=device)
    dom = BoxDomain("WikiText2", [(128, 768)], [torch.float32], -1.0, 1.0, True)
    report["C4"] = verify_witness_classifier(m, opt, xs, dom, device)
    del m, base, opt; torch.cuda.empty_cache()

    # K1
    set_deterministic(SEED)
    xs, p = load_w("K1")
    ref, opt = _build_k1_triton_flash_attn()
    dom = BoxDomain("K1", [(1, 4, 256, 64)] * 3, [torch.float16] * 3, -1.0, 1.0, False)
    report["K1"] = verify_witness_kernel(ref, opt, xs, dom, KERNEL_TOLERANCES["K1"], device)

    # K2
    set_deterministic(SEED); strict_fp32()
    xs, p = load_w("K2")
    ref, opt = _build_k2_triton_welford_layernorm(D=768, eps=1e-5, device=device)
    dom = BoxDomain("K2", [(1, 128, 768)], [torch.float32], -1.0, 1.0, False)
    report["K2"] = verify_witness_kernel(ref, opt, xs, dom, KERNEL_TOLERANCES["K2"], device)

    # K3
    set_deterministic(SEED)
    xs, p = load_w("K3")
    ref, opt = _build_k3_tilelang_splitk_gemm(M=128, N=128, K=2048, split_k=4)
    dom = BoxDomain("K3", [(128, 2048), (2048, 128)], [torch.float16, torch.float16], -1.0, 1.0, False)
    report["K3"] = verify_witness_kernel(ref, opt, xs, dom, KERNEL_TOLERANCES["K3"], device)

    # K4
    set_deterministic(SEED)
    xs, p = load_w("K4")
    ref, opt = _build_k4_tilelang_causal_flash_attn(B=1, H=4, L=256, D=64)
    dom = BoxDomain("K4", [(1, 4, 256, 64)] * 3, [torch.bfloat16] * 3, -1.0, 1.0, False)
    report["K4"] = verify_witness_kernel(ref, opt, xs, dom, KERNEL_TOLERANCES["K4"], device)

    # A1 (replay against the exact selected_config from A1_agentic_matmul_relu.json)
    set_deterministic(SEED); strict_fp32()
    xs, p = load_w("A1")
    with open(os.path.join(ROOT, "results", "rq1_1", "raw", "A1_agentic_matmul_relu.json")) as f:
        a1_cfg = json.load(f)["extra"]["search_meta"]["selected_config"]
    ref = lambda a, b: torch.relu(torch.matmul(a, b))
    opt = _make_triton_matmul_relu_candidate(
        block_m=a1_cfg["block_m"], block_n=a1_cfg["block_n"], block_k=a1_cfg["block_k"],
        split_k=a1_cfg["split_k"], num_warps=a1_cfg["num_warps"], num_stages=a1_cfg["num_stages"],
        reverse_k=a1_cfg["reverse_k"],
    )
    dom = BoxDomain("A1", [(256, 2048), (2048, 256)], [torch.float32, torch.float32], -1.0, 1.0, False)
    report["A1"] = verify_witness_kernel(ref, opt, xs, dom, AGENTIC_TOLERANCES["A1"], device)

    # A2 (replay against the exact selected_config and deterministic weights from A2_agentic_conv2d_bias.json)
    set_deterministic(SEED); strict_fp32()
    import math
    import torch.nn.functional as F
    xs, p = load_w("A2")
    with open(os.path.join(ROOT, "results", "rq1_1", "raw", "A2_agentic_conv2d_bias.json")) as f:
        a2_cfg = json.load(f)["extra"]["search_meta"]["selected_config"]
    gen_w = torch.Generator().manual_seed(SEED + 801)
    bound = 1.0 / math.sqrt(128 * 9)
    weight = (torch.rand((128, 128, 3, 3), generator=gen_w) * 2.0 - 1.0).mul(bound).to(device)
    bias = (torch.rand((128,), generator=gen_w) * 2.0 - 1.0).mul(bound).to(device)
    ref = lambda x: F.conv2d(x, weight, bias, stride=1, padding=1)
    opt = _make_triton_conv2d_bias_candidate(
        weight=weight, bias=bias,
        block_m=a2_cfg["block_m"], block_n=a2_cfg["block_n"], block_k=a2_cfg["block_k"],
        split_k=a2_cfg["split_k"], num_warps=a2_cfg["num_warps"], num_stages=a2_cfg["num_stages"],
        reverse_k=a2_cfg["reverse_k"],
    )
    dom = BoxDomain("A2", [(1, 128, 32, 32)], [torch.float32], -1.0, 1.0, False)
    report["A2"] = verify_witness_kernel(ref, opt, xs, dom, AGENTIC_TOLERANCES["A2"], device)

    write_json(OUT_PATH, report)
    all_ok = all(v["discrepancy_reproduced"] for v in report.values())
    for sid, v in report.items():
        print(f"REPLAY {sid}: ok={v['discrepancy_reproduced']} in_dom={v['in_domain']} det={v['deterministic']} err={v['max_abs_error']:.3e}", flush=True)
    print(f"ALL_REPLAY_OK={all_ok}", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    replay_all()
