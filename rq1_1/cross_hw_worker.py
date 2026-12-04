#!/usr/bin/env python3
"""Standalone edge-device inference worker for cross-hardware semantic drift evaluation.

Runs on Jetson AGX Orin and Jetson Orin Nano Super with identical weights, inputs,
strict FP32 (TF32 disabled), cuDNN deterministic=True, benchmark=False, batch_size=1.
"""
import argparse
import hashlib
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 20261031
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)


def setup_strict():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def sha256_tensors(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


class Normalized(nn.Module):
    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


class VGG16BNCifar10(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        import torchvision.models as tv_models
        base = tv_models.vgg16_bn(weights=None)
        self.features = base.features
        self.head = nn.Module()
        self.head.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.head.fc(self.features(x).flatten(1))


def run_batch1(model, x_all, device="cuda"):
    outs = []
    with torch.no_grad():
        for i in range(x_all.shape[0]):
            xi = x_all[i : i + 1].to(device)
            outs.append(model(xi).detach().cpu())
        det = True
        for i in [0, 1, x_all.shape[0] - 1]:
            xi = x_all[i : i + 1].to(device)
            if not torch.equal(model(xi).detach().cpu(), outs[i]):
                det = False
    return torch.cat(outs, dim=0), det


def device_meta():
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workloads", nargs="+", default=["D1", "D2", "D5", "D6"])
    args = ap.parse_args()

    setup_strict()
    meta = device_meta()
    print(f"[{args.tag}] Device: {meta}", flush=True)

    for wid in args.workloads:
        t0 = time.time()
        in_path = os.path.join(args.bundle_dir, f"{wid}_inputs.pt")
        out_path = os.path.join(args.bundle_dir, f"{wid}_out_{args.tag}.pt")
        inp = torch.load(in_path, map_location="cpu", weights_only=False)

        if wid == "D1":
            import torchvision.models as tv_models
            assert sha256_tensors([inp["x_ordinary"], inp["x_fuzz"], inp["x_boundary"]]) == inp["input_sha256"]
            net = tv_models.resnet18(weights=None)
            sd = torch.load(os.path.join(args.bundle_dir, "D1_resnet18_weights.pt"), map_location="cpu", weights_only=False)
            net.load_state_dict(sd, strict=True)
            model = Normalized(net, IMAGENET_MEAN, IMAGENET_STD).eval().requires_grad_(False).cuda()
            yo, do = run_batch1(model, inp["x_ordinary"])
            yf, df = run_batch1(model, inp["x_fuzz"])
            yb, db = run_batch1(model, inp["x_boundary"])
            torch.save({"device": meta, "deterministic": do and df and db, "y_ordinary": yo, "y_fuzz": yf, "y_boundary": yb, "wall_s": round(time.time() - t0, 2)}, out_path)
            del model, net

        elif wid == "D2":
            assert sha256_tensors([inp["x_ordinary"], inp["x_fuzz"], inp["x_boundary"]]) == inp["input_sha256"]
            net = VGG16BNCifar10(num_classes=10)
            sd = torch.load(os.path.join(args.bundle_dir, "D2_vgg16_cifar10_weights.pt"), map_location="cpu", weights_only=False)
            net.load_state_dict(sd, strict=True)
            model = Normalized(net, CIFAR10_MEAN, CIFAR10_STD).eval().requires_grad_(False).cuda()
            yo, do = run_batch1(model, inp["x_ordinary"])
            yf, df = run_batch1(model, inp["x_fuzz"])
            yb, db = run_batch1(model, inp["x_boundary"])
            torch.save({"device": meta, "deterministic": do and df and db, "y_ordinary": yo, "y_fuzz": yf, "y_boundary": yb, "wall_s": round(time.time() - t0, 2)}, out_path)
            del model, net

        elif wid == "D3":
            from transformers import AutoModelForSequenceClassification
            assert sha256_tensors([inp["x_ordinary"], inp["x_fuzz"], inp["x_boundary"]]) == inp["input_sha256"]
            base = AutoModelForSequenceClassification.from_pretrained(
                inp["hf_model"], torch_dtype=torch.float32, attn_implementation="eager"
            ).eval().requires_grad_(False).cuda()
            model = lambda x: base(inputs_embeds=x).logits
            yo, do = run_batch1(model, inp["x_ordinary"])
            yf, df = run_batch1(model, inp["x_fuzz"])
            yb, db = run_batch1(model, inp["x_boundary"])
            torch.save({"device": meta, "deterministic": do and df and db, "y_ordinary": yo, "y_fuzz": yf, "y_boundary": yb, "wall_s": round(time.time() - t0, 2)}, out_path)
            del base

        elif wid == "D4":
            from transformers import AutoModelForCausalLM
            assert sha256_tensors([inp["x_ordinary"], inp["x_fuzz"], inp["x_boundary"]]) == inp["input_sha256"]
            base = AutoModelForCausalLM.from_pretrained(
                inp["hf_model"], torch_dtype=torch.float32, attn_implementation="eager"
            ).eval().requires_grad_(False).cuda()
            base.config.use_cache = False
            model = lambda x: base(inputs_embeds=x).logits[:, -1, :]
            yo, do = run_batch1(model, inp["x_ordinary"])
            yf, df = run_batch1(model, inp["x_fuzz"])
            yb, db = run_batch1(model, inp["x_boundary"])
            torch.save({"device": meta, "deterministic": do and df and db, "y_ordinary": yo, "y_fuzz": yf, "y_boundary": yb, "wall_s": round(time.time() - t0, 2)}, out_path)
            del base

        elif wid == "D5":
            assert sha256_tensors([inp["a_ordinary"], inp["b_ordinary"], inp["a_fuzz"], inp["b_fuzz"], inp["a_stress"], inp["b_stress"]]) == inp["input_sha256"]
            with torch.no_grad():
                yo = torch.stack([torch.matmul(inp["a_ordinary"][i].cuda(), inp["b_ordinary"][i].cuda()).cpu() for i in range(inp["a_ordinary"].shape[0])])
                yf = torch.stack([torch.matmul(inp["a_fuzz"][i].cuda(), inp["b_fuzz"][i].cuda()).cpu() for i in range(inp["a_fuzz"].shape[0])])
                ys = torch.stack([torch.matmul(inp["a_stress"][i].cuda(), inp["b_stress"][i].cuda()).cpu() for i in range(inp["a_stress"].shape[0])])
                det = bool(torch.equal(torch.matmul(inp["a_stress"][0].cuda(), inp["b_stress"][0].cuda()).cpu(), ys[0]))
            torch.save({"device": meta, "deterministic": det, "y_ordinary": yo, "y_fuzz": yf, "y_stress": ys, "wall_s": round(time.time() - t0, 2)}, out_path)

        elif wid == "D6":
            assert sha256_tensors([inp["weight"], inp["bias"], inp["x_ordinary"], inp["x_fuzz"], inp["x_stress"]]) == inp["input_sha256"]
            w = inp["weight"].cuda()
            b = inp["bias"].cuda()
            with torch.no_grad():
                yo = torch.cat([F.conv2d(inp["x_ordinary"][i:i+1].cuda(), w, b, stride=1, padding=1).cpu() for i in range(inp["x_ordinary"].shape[0])])
                yf = torch.cat([F.conv2d(inp["x_fuzz"][i:i+1].cuda(), w, b, stride=1, padding=1).cpu() for i in range(inp["x_fuzz"].shape[0])])
                ys = torch.cat([F.conv2d(inp["x_stress"][i:i+1].cuda(), w, b, stride=1, padding=1).cpu() for i in range(inp["x_stress"].shape[0])])
                det = bool(torch.equal(F.conv2d(inp["x_stress"][0:1].cuda(), w, b, stride=1, padding=1).cpu(), ys[0:1]))
            torch.save({"device": meta, "deterministic": det, "y_ordinary": yo, "y_fuzz": yf, "y_stress": ys, "wall_s": round(time.time() - t0, 2)}, out_path)

        torch.cuda.empty_cache()
        print(f"[{args.tag}] DONE {wid} in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
