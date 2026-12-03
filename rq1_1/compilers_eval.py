"""Program-level compiler settings (C1-C4) for RQ1.1: Understanding Semantic Drift.

Settings from Table 1 (Table/study_subject.tex):
  C1: TVM (opt_level=3)       | ResNet-18 | TinyImageNet ([0, 1]^{3x64x64})     | FP32
  C2: TVM (opt_level=2)       | BERT-Base | SST-2 ([-1, 1]^{128x768})           | FP32
  C3: torch.compile (inductor)| VGG-16    | CIFAR-10 ([0, 1]^{3x32x32})         | FP32
  C4: torch.compile (inductor)| GPT-2     | WikiText-2 ([-1, 1]^{128x768})      | FP32
"""
from __future__ import annotations

import copy
import hashlib
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import compilers as repo_compilers  # noqa: E402
from rq1_1.common import (  # noqa: E402
    SEED,
    BoxDomain,
    SettingResult,
    hardware_summary,
    output_linf,
    save_witness,
    set_deterministic,
    strict_fp32,
    targeted_search_classifier,
    top2_info,
    verify_witness_classifier,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)

CACHE_DIR = os.path.join(ROOT, "work_dir", "rq1_1_cache")


class Normalized(nn.Module):
    def __init__(self, net: nn.Module, mean: Tuple[float, ...], std: Tuple[float, ...]):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


class VGG16BNCifar10(nn.Module):
    """VGG-16-BN architecture matching the pretrained CIFAR-10 checkpoint."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        import torchvision.models as tv_models
        base = tv_models.vgg16_bn(weights=None)
        self.features = base.features
        self.head = nn.Module()
        self.head.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        h = h.flatten(1)
        return self.head.fc(h)


class BertEmbedsClassifier(nn.Module):
    """BERT-Base SST-2 classifier taking continuous embeddings in [-1, 1]^{B x 128 x 768}."""

    def __init__(self, hf_model: nn.Module):
        super().__init__()
        self.net = hf_model

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        return self.net(inputs_embeds=inputs_embeds).logits


class GPT2EmbedsNextToken(nn.Module):
    """GPT-2 LM taking continuous embeddings in [-1, 1]^{B x 128 x 768}, returning final-token logits."""

    def __init__(self, hf_model: nn.Module):
        super().__init__()
        self.net = hf_model

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        return self.net(inputs_embeds=inputs_embeds).logits[:, -1, :]


def compile_tvm_relax_cached(
    model: nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    opt_level: int = 3,
    cache_tag: str = "",
    device: str = "cuda",
) -> Tuple[Callable, float, str]:
    """Compile a PyTorch model with TVM Relax for CUDA under PassContext(opt_level=opt_level).

    Uses TVM's Relax legalization, constant folding, FuseOps + FuseTIR (for opt_level >= 2),
    and dlight GPU scheduling. Caches the compiled shared library on disk for instant replay.
    """
    tvm = repo_compilers._import_tvm()
    repo_compilers._cuda_toolkit_on_path()
    from tvm import relax
    from tvm.relax.frontend.torch import from_exported_program
    from tvm.s_tir import dlight
    import tvm.relax.backend.cuda.pipeline as cuda_pipeline

    dev = torch.device(device)
    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()
    sig = f"{cache_tag}_opt{opt_level}_tvm{tvm.__version__}_sh" + "_".join(
        str(tuple(x.shape)) for x in example_inputs
    )
    h = hashlib.sha1(sig.encode()).hexdigest()[:12]
    so_path = os.path.join(CACHE_DIR, f"tvm_{cache_tag}_opt{opt_level}_{h}.so")
    os.makedirs(CACHE_DIR, exist_ok=True)

    t0 = time.time()
    if os.path.isfile(so_path):
        rt_mod = tvm.runtime.load_module(so_path)
        vm = relax.VirtualMachine(rt_mod, tvm.cuda(dev_id))
        compile_s = time.time() - t0
    else:
        cpu_model = copy.deepcopy(model).cpu().eval()
        torch._dynamo.reset()
        with torch.no_grad():
            ep = torch.export.export(
                cpu_model, tuple(x.detach().cpu() for x in example_inputs), strict=True
            )
        mod = from_exported_program(ep, keep_params_as_input=False)
        target = tvm.target.Target("cuda")
        passes = list(cuda_pipeline.library_dispatch_passes(target)) + [
            relax.transform.LegalizeOps(),
        ]
        if opt_level >= 2:
            passes += [
                relax.transform.AnnotateTIROpPattern(),
                relax.transform.FoldConstant(),
                relax.transform.FuseOps(),
                relax.transform.FuseTIR(),
            ]
        if opt_level >= 3:
            passes += [
                relax.transform.DeadCodeElimination(),
            ]
        passes.append(dlight.ApplyDefaultSchedule(dlight.gpu.Fallback()))

        with tvm.transform.PassContext(opt_level=opt_level), target:
            lowered = tvm.transform.Sequential(passes)(mod)

        @tvm.transform.module_pass(opt_level=opt_level)
        def finish(m, _ctx):
            with tvm.transform.PassContext(opt_level=opt_level), target:
                return tvm.transform.Sequential(
                    list(cuda_pipeline.dataflow_lower_passes(target))
                    + list(cuda_pipeline.finalize_passes(target))
                )(m)

        with tvm.transform.PassContext(opt_level=opt_level):
            executable = relax.build(lowered, target, relax_pipeline=finish)
        tmp_so = so_path + ".tmp.so"
        executable.export_library(tmp_so)
        os.replace(tmp_so, so_path)
        vm = relax.VirtualMachine(executable, tvm.cuda(dev_id))
        compile_s = time.time() - t0

    main = vm["main"]

    def run(*inputs: torch.Tensor) -> torch.Tensor:
        out = main(*[tvm.runtime.from_dlpack(x.to(dev).contiguous()) for x in inputs])
        outs = [out] if hasattr(out, "numpy") else list(out)
        res = [torch.from_dlpack(o).clone() for o in outs]
        return res[0] if len(res) == 1 else tuple(res)

    # Warmup
    with torch.no_grad():
        run(*tuple(x.to(dev) for x in example_inputs))
    torch.cuda.synchronize()
    return run, compile_s, so_path


def compile_torch_inductor(
    model: nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    mode: str = "default",
    device: str = "cuda",
) -> Tuple[Callable, float]:
    torch._dynamo.reset()
    t0 = time.time()
    fn = torch.compile(model, backend="inductor", mode=mode, dynamic=False)

    def run(*inputs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            torch.compiler.cudagraph_mark_step_begin()
            out = fn(*tuple(x.to(device) for x in inputs))
            return out.clone() if isinstance(out, torch.Tensor) else out

    run(*example_inputs)
    torch.cuda.synchronize()
    compile_s = time.time() - t0
    return run, compile_s


# ----------------------------------------------------------------------------
# Dataset loaders for ordinary inputs (held-out validation/test sets)
# ----------------------------------------------------------------------------

def load_tinyimagenet_ordinary(n: int = 500, seed: int = SEED) -> List[Tuple[Tuple[torch.Tensor, ...], int]]:
    from datasets import load_dataset
    import torchvision.transforms as T

    tfm = T.Compose([T.Resize((64, 64)), T.ToTensor()])
    ds = load_dataset("zh-plus/tiny-imagenet", split="valid", streaming=True)
    rows = list(ds.shuffle(seed=seed, buffer_size=5000).take(n))
    samples = []
    for r in rows:
        img = tfm(r["image"].convert("RGB")).float().clamp(0.0, 1.0).unsqueeze(0)
        samples.append(((img,), int(r["label"])))
    return samples


def load_sst2_ordinary(
    n: int,
    hf_model: nn.Module,
    model_name: str = "textattack/bert-base-uncased-SST-2",
    seq_len: int = 128,
    seed: int = SEED,
) -> Tuple[List[Tuple[Tuple[torch.Tensor, ...], int]], Dict[str, Any]]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    ds = load_dataset("stanfordnlp/sst2", split="validation", streaming=True)
    rows = list(ds.shuffle(seed=seed, buffer_size=1000).take(n))
    emb_layer = hf_model.bert.embeddings.word_embeddings.cpu()
    samples = []
    max_raw = 0.0
    clipped_elems = 0
    total_elems = 0
    with torch.no_grad():
        for r in rows:
            enc = tok(
                r["sentence"],
                padding="max_length",
                truncation=True,
                max_length=seq_len,
                return_tensors="pt",
            )
            e = emb_layer(enc["input_ids"]).float()  # (1, 128, 768)
            raw_m = float(e.abs().max().item())
            max_raw = max(max_raw, raw_m)
            clipped_elems += int((e.abs() > 1.0).sum().item())
            total_elems += e.numel()
            e_clamped = e.clamp(-1.0, 1.0)
            samples.append(((e_clamped,), int(r["label"])))
    stats = {
        "max_raw_embedding_abs": max_raw,
        "clipped_element_fraction": clipped_elems / max(1, total_elems),
    }
    return samples, stats


def load_cifar10_ordinary(n: int = 500, seed: int = SEED) -> List[Tuple[Tuple[torch.Tensor, ...], int]]:
    from datasets import load_dataset
    import torchvision.transforms as T

    tfm = T.ToTensor()
    ds = load_dataset("uoft-cs/cifar10", split="test", streaming=True)
    rows = list(ds.shuffle(seed=seed, buffer_size=5000).take(n))
    samples = []
    for r in rows:
        img = tfm(r["img"].convert("RGB")).float().clamp(0.0, 1.0).unsqueeze(0)
        samples.append(((img,), int(r["label"])))
    return samples


def load_wikitext2_ordinary(
    n: int,
    hf_model: nn.Module,
    model_name: str = "openai-community/gpt2",
    seq_len: int = 128,
    seed: int = SEED,
) -> Tuple[List[Tuple[Tuple[torch.Tensor, ...], int]], Dict[str, Any]]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    # Concatenate non-empty text lines into a token stream and slice 128-token blocks
    token_ids: List[int] = []
    needed = (n + 50) * seq_len
    for row in ds:
        txt = row["text"].strip()
        if not txt:
            continue
        ids = tok.encode(txt, add_special_tokens=False)
        token_ids.extend(ids)
        if len(token_ids) >= needed:
            break
    blocks = [
        torch.tensor(token_ids[i * seq_len : (i + 1) * seq_len], dtype=torch.long).unsqueeze(0)
        for i in range(len(token_ids) // seq_len)
    ]
    rng = np.random.RandomState(seed)
    chosen = rng.permutation(len(blocks))[:n]
    wte = hf_model.transformer.wte.cpu()
    samples = []
    max_raw = 0.0
    clipped_elems = 0
    total_elems = 0
    with torch.no_grad():
        for idx in chosen:
            e = wte(blocks[int(idx)]).float()  # (1, 128, 768)
            raw_m = float(e.abs().max().item())
            max_raw = max(max_raw, raw_m)
            clipped_elems += int((e.abs() > 1.0).sum().item())
            total_elems += e.numel()
            samples.append(((e.clamp(-1.0, 1.0),), -1))
    stats = {
        "max_raw_embedding_abs": max_raw,
        "clipped_element_fraction": clipped_elems / max(1, total_elems),
    }
    return samples, stats


# ----------------------------------------------------------------------------
# Generic runner for C1-C4
# ----------------------------------------------------------------------------

def _run_model_setting(
    setting_id: str,
    system: str,
    program: str,
    input_domain_desc: str,
    opt_config: str,
    ordinary_source: str,
    model: nn.Module,
    opt_fn: Callable,
    compile_s: float,
    domain: BoxDomain,
    ordinary_samples: List[Tuple[Tuple[torch.Tensor, ...], int]],
    budget: int,
    random_fuzz_evals: int,
    witness_dir: str,
    device: str = "cuda",
    notes: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> SettingResult:
    t_eval = time.time()
    ord_consistent = 0
    ord_max_err = 0.0
    ord_errs: List[float] = []
    ord_with_ref_pred: List[Tuple[Tuple[torch.Tensor, ...], int]] = []
    ord_label_correct = 0
    ord_labeled_total = 0

    for xs, true_label in ordinary_samples:
        assert domain.contains(xs), f"{setting_id}: ordinary sample outside domain"
        dxs = tuple(x.to(device) for x in xs)
        with torch.no_grad():
            r = model(*dxs)
            o = opt_fn(*dxs)
        err = output_linf(r, o)
        ord_errs.append(err)
        if err > ord_max_err:
            ord_max_err = err
        r_pred = int(r[0].argmax(-1).item())
        o_pred = int(o[0].argmax(-1).item())
        if r_pred == o_pred:
            ord_consistent += 1
        if true_label >= 0:
            ord_labeled_total += 1
            if r_pred == true_label:
                ord_label_correct += 1
        ord_with_ref_pred.append((xs, r_pred))

    ord_n = len(ordinary_samples)
    ord_rate = ord_consistent / ord_n

    search = targeted_search_classifier(
        ref_fn=model,
        opt_fn=opt_fn,
        domain=domain,
        ordinary_samples=ord_with_ref_pred,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        seed=SEED,
        device=device,
        eager_model=model,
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
                "phase_found": search["phase_found"],
                "verification": search["witness_verification"],
            },
        )
        witness_rel = os.path.relpath(wpath, ROOT)

    eval_s = time.time() - t_eval
    extra_out = dict(extra or {})
    if ord_labeled_total > 0:
        extra_out["ref_ordinary_accuracy"] = ord_label_correct / ord_labeled_total
    extra_out["min_margin_seen"] = search["min_margin_seen"]

    return SettingResult(
        setting_id=setting_id,
        layer="Program Compiler",
        system=system,
        program=program,
        input_domain=input_domain_desc,
        opt_config=opt_config,
        dtype="FP32",
        comparison_criterion="Top-1 predicted label agreement",
        tolerance=None,
        ordinary_source=ordinary_source,
        ordinary_num_inputs=ord_n,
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
        silent_drift=bool(ord_consistent == ord_n and search["discrepancy_found"]),
        witness_path=witness_rel,
        witness_verification=search["witness_verification"],
        compile_seconds=round(compile_s, 2),
        eval_seconds=round(eval_s, 2),
        hardware=hardware_summary(device),
        notes=notes,
        extra=extra_out,
    )


def run_C1(
    ordinary_n: int = 500,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    witness_dir: str = os.path.join(ROOT, "results", "rq1_1", "witnesses"),
    device: str = "cuda",
) -> SettingResult:
    set_deterministic(SEED)
    strict_fp32()
    import torchvision.models as tv_models

    net = tv_models.resnet18(weights="IMAGENET1K_V1")
    model = Normalized(net, IMAGENET_MEAN, IMAGENET_STD).eval().requires_grad_(False).to(device)
    domain = BoxDomain("TinyImageNet_[0,1]", [(3, 64, 64)], [torch.float32], 0.0, 1.0, has_batch_dim=True)
    samples = load_tinyimagenet_ordinary(ordinary_n, SEED)
    opt_fn, compile_s, so_path = compile_tvm_relax_cached(
        model, samples[0][0], opt_level=3, cache_tag="C1_resnet18_64", device=device
    )
    return _run_model_setting(
        setting_id="C1",
        system="TVM",
        program="ResNet-18",
        input_domain_desc="TinyImageNet ([0, 1]^{3x64x64})",
        opt_config="opt_level=3 (Relax CUDA, FuseOps+FuseTIR+FoldConstant)",
        ordinary_source="zh-plus/tiny-imagenet valid split",
        model=model,
        opt_fn=opt_fn,
        compile_s=compile_s,
        domain=domain,
        ordinary_samples=samples,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        witness_dir=witness_dir,
        device=device,
        notes=f"Strict FP32 (TF32 disabled); TVM Relax artifact cached at {os.path.basename(so_path)}.",
    )


def run_C2(
    ordinary_n: int = 500,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    witness_dir: str = os.path.join(ROOT, "results", "rq1_1", "witnesses"),
    device: str = "cuda",
) -> SettingResult:
    set_deterministic(SEED)
    strict_fp32()
    from transformers import AutoModelForSequenceClassification

    hf_name = "textattack/bert-base-uncased-SST-2"
    base = AutoModelForSequenceClassification.from_pretrained(
        hf_name, dtype=torch.float32, attn_implementation="eager"
    )
    samples, emb_stats = load_sst2_ordinary(ordinary_n, base, hf_name, seq_len=128, seed=SEED)
    model = BertEmbedsClassifier(base).eval().requires_grad_(False).to(device)
    domain = BoxDomain("SST2_embeds_[-1,1]", [(128, 768)], [torch.float32], -1.0, 1.0, has_batch_dim=True)
    opt_fn, compile_s, so_path = compile_tvm_relax_cached(
        model, samples[0][0], opt_level=2, cache_tag="C2_bert_base_sst2", device=device
    )
    return _run_model_setting(
        setting_id="C2",
        system="TVM",
        program="BERT-Base",
        input_domain_desc="SST-2 ([-1, 1]^{128x768})",
        opt_config="opt_level=2 (Relax CUDA, FuseOps+FuseTIR+FoldConstant)",
        ordinary_source="stanfordnlp/sst2 validation split (token embeddings)",
        model=model,
        opt_fn=opt_fn,
        compile_s=compile_s,
        domain=domain,
        ordinary_samples=samples,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        witness_dir=witness_dir,
        device=device,
        notes=f"Strict FP32 (TF32 disabled); checkpoint={hf_name}; TVM Relax artifact {os.path.basename(so_path)}.",
        extra=emb_stats,
    )


def load_vgg16_cifar10(device: str = "cuda") -> Tuple[nn.Module, str]:
    ckpt_path = "/home/zli/.cache/torch/hub/checkpoints/vgg16_bn_cifar10.pth"
    if os.path.isfile(ckpt_path):
        net = VGG16BNCifar10(num_classes=10)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(sd, strict=True)
        model = Normalized(net, CIFAR10_MEAN, CIFAR10_STD).eval().requires_grad_(False).to(device)
        return model, ckpt_path
    import torchvision.models as tv_models
    net = tv_models.vgg16_bn(weights="IMAGENET1K_V1")
    model = Normalized(net, IMAGENET_MEAN, IMAGENET_STD).eval().requires_grad_(False).to(device)
    return model, "torchvision:vgg16_bn(IMAGENET1K_V1)"


def run_C3(
    ordinary_n: int = 500,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    witness_dir: str = os.path.join(ROOT, "results", "rq1_1", "witnesses"),
    device: str = "cuda",
) -> SettingResult:
    set_deterministic(SEED)
    strict_fp32()
    model, ckpt_src = load_vgg16_cifar10(device)
    domain = BoxDomain("CIFAR10_[0,1]", [(3, 32, 32)], [torch.float32], 0.0, 1.0, has_batch_dim=True)
    samples = load_cifar10_ordinary(ordinary_n, SEED)
    opt_fn, compile_s = compile_torch_inductor(model, samples[0][0], mode="default", device=device)
    return _run_model_setting(
        setting_id="C3",
        system="torch.compile",
        program="VGG-16",
        input_domain_desc="CIFAR-10 ([0, 1]^{3x32x32})",
        opt_config='backend="inductor" (default mode)',
        ordinary_source="CIFAR-10 test split",
        model=model,
        opt_fn=opt_fn,
        compile_s=compile_s,
        domain=domain,
        ordinary_samples=samples,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        witness_dir=witness_dir,
        device=device,
        notes=f"Strict FP32 (TF32 disabled); weights={ckpt_src}.",
    )


def run_C4(
    ordinary_n: int = 500,
    budget: int = 2000,
    random_fuzz_evals: int = 256,
    witness_dir: str = os.path.join(ROOT, "results", "rq1_1", "witnesses"),
    device: str = "cuda",
) -> SettingResult:
    set_deterministic(SEED)
    strict_fp32()
    from transformers import AutoModelForCausalLM

    hf_name = "openai-community/gpt2"
    base = AutoModelForCausalLM.from_pretrained(hf_name, dtype=torch.float32, attn_implementation="eager")
    base.config.use_cache = False
    samples, emb_stats = load_wikitext2_ordinary(ordinary_n, base, hf_name, seq_len=128, seed=SEED)
    model = GPT2EmbedsNextToken(base).eval().requires_grad_(False).to(device)
    domain = BoxDomain("WikiText2_embeds_[-1,1]", [(128, 768)], [torch.float32], -1.0, 1.0, has_batch_dim=True)
    opt_fn, compile_s = compile_torch_inductor(model, samples[0][0], mode="default", device=device)
    return _run_model_setting(
        setting_id="C4",
        system="torch.compile",
        program="GPT-2",
        input_domain_desc="WikiText-2 ([-1, 1]^{128x768})",
        opt_config='backend="inductor" (default mode)',
        ordinary_source="Salesforce/wikitext (wikitext-2-raw-v1) test split (token embeddings)",
        model=model,
        opt_fn=opt_fn,
        compile_s=compile_s,
        domain=domain,
        ordinary_samples=samples,
        budget=budget,
        random_fuzz_evals=random_fuzz_evals,
        witness_dir=witness_dir,
        device=device,
        notes=f"Strict FP32 (TF32 disabled); top-1 next-token prediction at final sequence position (pos 127); checkpoint={hf_name}.",
        extra=emb_stats,
    )


COMPILER_RUNNERS = {
    "C1": run_C1,
    "C2": run_C2,
    "C3": run_C3,
    "C4": run_C4,
}
