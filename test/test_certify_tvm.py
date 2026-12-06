"""Certify and fuzz "PyTorch vs TVM" and "TVM-opt2 vs TVM-opt3" pairs.

Usage:
    CUDA_VISIBLE_DEVICES=0 python test/test_certify_tvm.py --models lenet5 squeezenet1_1
    CUDA_VISIBLE_DEVICES=1 python test/test_certify_tvm.py --models resnet18_64 resnet18_224 mobilenet_v2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

import compilers  # noqa: E402
import utils  # noqa: E402
from dlclv.certifier import TensorProgramCertifier  # noqa: E402


class LeNet5ReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def load_subject(name: str):
    if name == "lenet5":
        torch.manual_seed(0)
        model = LeNet5ReLU().cuda().eval()
        box = utils.InputDomain("lenet_pixels", "box", ["pixels"], [(1, 32, 32)],
                                [torch.float32], [0.0], [1.0])
        x = tuple(t.cuda() for t in box.sample(1, torch.Generator().manual_seed(0)))
        domains = [
            ("point", utils.local_domain(box, tuple(t[0] for t in x), 0.0)),
            ("ball 1/255", utils.local_domain(box, tuple(t[0] for t in x), 1.0 / 255.0)),
            ("box [0,1]", box),
        ]
        return model, x, domains
    if name == "squeezenet1_1":
        model = utils.load_model(0, device="cuda").eval()
        box = utils.image_domain(224)
        x = tuple(t.cuda() for t in box.sample(1, torch.Generator().manual_seed(0)))
        domains = [
            ("point", utils.local_domain(box, tuple(t[0] for t in x), 0.0)),
            ("ball 1/255", utils.local_domain(box, tuple(t[0] for t in x), 1.0 / 255.0)),
        ]
        return model, x, domains
    if name == "resnet18_64":
        model = utils.load_model(2, device="cuda").eval()
        box = utils.image_domain(64)
        x = tuple(t.cuda() for t in box.sample(1, torch.Generator().manual_seed(0)))
        domains = [
            ("point", utils.local_domain(box, tuple(t[0] for t in x), 0.0)),
            ("ball 1/255", utils.local_domain(box, tuple(t[0] for t in x), 1.0 / 255.0)),
            ("box", box),
        ]
        return model, x, domains
    if name == "resnet18_224":
        model = utils.load_model(2, device="cuda").eval()
        box = utils.image_domain(224)
        x = tuple(t.cuda() for t in box.sample(1, torch.Generator().manual_seed(0)))
        domains = [
            ("point", utils.local_domain(box, tuple(t[0] for t in x), 0.0)),
        ]
        return model, x, domains
    if name == "mobilenet_v2":
        model = utils.load_model(1, device="cuda").eval()
        box = utils.image_domain(224)
        x = tuple(t.cuda() for t in box.sample(1, torch.Generator().manual_seed(0)))
        domains = [
            ("point", utils.local_domain(box, tuple(t[0] for t in x), 0.0)),
        ]
        return model, x, domains
    raise ValueError(f"Unknown model subject: {name}")


def eval_pair(model_name, pair_name, p1, p2, dom_name, dom, x, samples, extra_cfg, base_model):
    t0 = time.time()
    cfg = {"example_inputs": x, **extra_cfg}
    row = {
        "model": model_name,
        "pair": pair_name,
        "domain": dom_name,
        "config": {k: v for k, v in extra_cfg.items()},
    }
    try:
        cert = TensorProgramCertifier(p1, p2, dom, cfg)
        res = cert.certify()
        row["cert_status"] = res.status
        row["cert_reason"] = res.inconclusive_reason.value if res.inconclusive_reason else None
        row["cert_detail"] = res.detail[:300]
        row["cert_bound"] = res.certified_bound
        row["cert_notes"] = res.notes
        row["assumptions_count"] = len(res.assumptions)
        row["assumptions_digest"] = res.assumptions_digest
    except Exception as e:
        traceback.print_exc()
        row["cert_status"] = "error"
        row["cert_detail"] = f"{type(e).__name__}: {e}"[:300]
        row["cert_bound"] = None
    row["cert_seconds"] = round(time.time() - t0, 2)

    t1 = time.time()
    if dom_name == "point":
        with torch.no_grad():
            y1 = p1(*x).double()
            y2 = p2(*x).double()
            obs = float((y1 - y2).abs().max().item())
        row["fuzz_max"] = obs
        row["fuzz_uniform"] = obs
        row["fuzz_phase"] = "point"
    else:
        det = utils.search_max_diff(p1, p2, dom, samples, model=base_model, return_details=True)
        row["fuzz_max"] = float(det["max_abs_error"])
        row["fuzz_uniform"] = float(det["uniform_max"])
        row["fuzz_phase"] = det["phase"]
    row["fuzz_seconds"] = round(time.time() - t1, 2)

    cb = row["cert_bound"]
    obs = row["fuzz_max"]
    row["sound"] = (cb is None) or (obs <= cb)
    row["ratio"] = (cb / obs) if (cb is not None and obs > 0) else None
    cb_str = "-" if cb is None else f"{cb:.3e}"
    rt_str = "-" if row["ratio"] is None else f"{row['ratio']:.2e}"
    print(
        f"[{model_name:<13}] {pair_name:<34} {dom_name:<10} | "
        f"cert={cb_str:>10} ({row['cert_status']}) | "
        f"fuzz={obs:.3e} (unif={row['fuzz_uniform']:.3e}, {row['fuzz_phase']}) | "
        f"ratio={rt_str:>9} | "
        f"{'OK' if row['sound'] else 'UNSOUND'} ({row['cert_seconds']}s+{row['fuzz_seconds']}s)",
        flush=True,
    )
    if row["cert_status"] != "bounded" and row.get("cert_detail"):
        print(f"    detail: {row['cert_detail']}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lenet5", "squeezenet1_1", "resnet18_64"])
    ap.add_argument("--domains", nargs="+", default=None,
                    help="Substring filter on domain names (e.g. box, point, ball)")
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "runs", "certify_tvm.json"))
    args = ap.parse_args()

    compilers.strict_fp32()
    torch.set_num_threads(4)

    rows = []
    for mname in args.models:
        print(f"\n================ {mname} ================", flush=True)
        model, x, domains = load_subject(mname)
        t_c = time.time()
        tvm_opt2_fb = compilers.compile_tvm(model, x, schedule="fallback", opt_level=2)
        tvm_opt3_fb = compilers.compile_tvm(model, x, schedule="fallback", opt_level=3)
        tvm_opt3_rd = compilers.compile_tvm(model, x, schedule="reduction", opt_level=3)
        print(
            f"Compiled TVM variants in {time.time() - t_c:.1f}s: "
            f"opt2_fb={tvm_opt2_fb.meta['tvm_tir_summary']}, "
            f"opt3_fb={tvm_opt3_fb.meta['tvm_tir_summary']}, "
            f"opt3_rd={tvm_opt3_rd.meta['tvm_tir_summary']}",
            flush=True,
        )

        pairs = [
            ("PyTorch vs TVM-opt3 (fallback)", model, tvm_opt3_fb,
             {"assume_sum_of_products_conv": True}),
            ("PyTorch vs TVM-opt3 (probed-lin)", model, tvm_opt3_fb,
             {"assume_sum_of_products_conv": True, "reference": "eager"}),
            ("PyTorch vs TVM-opt2 (fallback)", model, tvm_opt2_fb,
             {"assume_sum_of_products_conv": True}),
            ("TVM-opt2 vs TVM-opt3 (fallback)", tvm_opt2_fb, tvm_opt3_fb, {}),
            ("TVM-opt2 vs TVM-opt3 (reduction)", tvm_opt2_fb, tvm_opt3_rd, {}),
        ]
        for dname, dom in domains:
            if args.domains and not any(f in dname for f in args.domains):
                continue
            for pname, p1, p2, ecfg in pairs:
                rows.append(eval_pair(mname, pname, p1, p2, dname, dom, x, args.samples, ecfg, model))

        del model, tvm_opt2_fb, tvm_opt3_fb, tvm_opt3_rd
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    unsound = [r for r in rows if not r["sound"]]
    print(f"\nDONE: {len(rows)} rows, {len(unsound)} unsound -> {args.out}", flush=True)
    sys.exit(1 if unsound else 0)


if __name__ == "__main__":
    main()
