"""Unified automatic CLI for DLCLVerifier (`dlclv` / `python -m dlclv`).

Subcommands:
  dlclv certify         Automatically compile, instrument, and certify a model or GPU kernel
  dlclv eval            Run multi-GPU RQ1/RQ2/RQ3/Prediction-Flip evaluation & format tables
  dlclv list            List built-in compiler models, settings, and Triton/TileLang kernels
  dlclv verify-results  Reformat and validate RQ1/RQ2/RQ3/Prediction_Flip CSV deliverables
  dlclv status          Show benchmark/config registry status
  dlclv validate        Validate YAML benchmark/compiler configs
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

from . import __version__, config


def _repo_root() -> str:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def _cmd_status(_args: argparse.Namespace) -> int:
    c = collections.Counter()
    for kind, name, st in config.rows():
        c[(kind, st)] += 1
        print(f"{kind:<11}{st:<15}{name}")
    print("\nTOTAL", {f"{k}/{s}": n for (k, s), n in sorted(c.items())})
    return 0


def _cmd_validate(_args: argparse.Namespace) -> int:
    bad = config.validate()
    print("\n".join(bad) or "configs valid")
    return 1 if bad else 0


def _cmd_list(args: argparse.Namespace) -> int:
    _repo_root()
    from eval_rq.kernels_suite import KERNEL_SPECS
    from eval_rq.models_suite import COMPILER_MODELS, COMPILER_SETTINGS

    kind = args.kind
    if kind in ("all", "models"):
        print(f"=== Built-in Compiler Models ({len(COMPILER_MODELS)}) ===")
        for m in COMPILER_MODELS:
            print(f"  {m.subject_id:<28s} {m.category:<5s} {m.scale_label:<22s} {m.model_name}")
    if kind in ("all", "settings"):
        print(f"\n=== Built-in Compiler Optimization Settings ({len(COMPILER_SETTINGS)}) ===")
        for s in COMPILER_SETTINGS:
            print(f"  {s.setting_id:<24s} [{s.certification_setting:<9s}] {s.reference_system} -> {s.optimized_system}")
    if kind in ("all", "kernels"):
        print(f"\n=== Built-in GPU Kernels ({len(KERNEL_SPECS)}) ===")
        for k in KERNEL_SPECS:
            print(f"  {k.subject_id:<34s} {k.kernel_family:<15s} {k.scale_label}")
    return 0


def _cmd_verify_results(args: argparse.Namespace) -> int:
    root = _repo_root()
    eval_dir = os.path.join(root, "eval_rq")
    if args.reformat:
        rc = subprocess.call([sys.executable, os.path.join(eval_dir, "format_tables.py")])
        if rc != 0:
            return rc
    return subprocess.call([sys.executable, os.path.join(eval_dir, "validate_deliverables.py")])


def _sample_inputs_from_domain(ex: tuple, domain: Any, n_samples: int, seed: int = 20261031) -> List[tuple]:
    import torch

    samples: List[tuple] = [ex]
    if n_samples <= 1:
        return samples
    dev = ex[0].device
    gen = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(n_samples - 1):
        row = []
        for idx, t in enumerate(ex):
            if t.is_floating_point():
                lo, hi = -1.0, 1.0
                if domain is not None and hasattr(domain, "low") and domain.low is not None:
                    try:
                        lo = float(domain.low.min().item()) if isinstance(domain.low, torch.Tensor) else float(domain.low)
                        hi = float(domain.high.max().item()) if isinstance(domain.high, torch.Tensor) else float(domain.high)
                    except Exception:
                        pass
                row.append(torch.empty_like(t).uniform_(lo, hi, generator=gen))
            elif t.dtype in (torch.int32, torch.int64) and idx == 0:
                hi_tok = max(int(t.max().item()) + 1, 1000)
                row.append(torch.randint(100, min(hi_tok, 29000), t.shape, dtype=t.dtype, device=dev, generator=gen))
            else:
                row.append(t.clone())
        samples.append(tuple(row))
    return samples


def _load_factory(spec: str, device: str):
    if ":" not in spec:
        raise ValueError("--factory must have the form 'module.path:callable_name'")
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    out = fn(device=device)
    if isinstance(out, tuple) and len(out) == 2:
        return out[0], out[1], None
    if isinstance(out, tuple) and len(out) == 3:
        return out[0], out[1], out[2]
    raise ValueError(f"Factory {spec} must return (model, example_inputs) or (model, example_inputs, domain)")


def _cmd_certify(args: argparse.Namespace) -> int:
    _repo_root()
    import torch
    import compilers
    from .auto import CertifiedProgram, wrap_certified

    compilers.strict_fp32()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    domain = None
    certified_prog: CertifiedProgram
    label: str

    if args.factory:
        model, ex, domain = _load_factory(args.factory, device)
        label = f"{args.factory} ({args.ref} -> {args.opt})"
        certified_prog = wrap_certified(
            model,
            target=args.opt,
            example_inputs=ex,
            ref=args.ref,
            mode="fast" if args.mode == "static" else args.mode,
            epsilon=args.epsilon,
            check_prediction_flip=args.check_flip,
            verify_bitwise=not args.no_verify_bitwise,
        )
    else:
        from eval_rq.cache import DEFAULT_CACHE_DIR
        from eval_rq.dsl_runtime_cert import DSLRuntimeCertifier
        from eval_rq.kernels_suite import KERNEL_SPECS_BY_ID, build_kernel_pair
        from eval_rq.models_suite import (
            MODEL_SPECS_BY_ID,
            SETTINGS_BY_ID,
            certifier_config_for_setting,
            compile_pair_for_setting,
            load_compiler_model_and_domain,
        )

        subj = args.subject
        cache_dir = args.cache_dir or DEFAULT_CACHE_DIR

        if subj in KERNEL_SPECS_BY_ID:
            kspec = KERNEL_SPECS_BY_ID[subj]
            label = f"{kspec.subject_id} ({kspec.ref_system} -> {kspec.opt_system})"
            model, p1, p2, domain, ex, _, _ = build_kernel_pair(kspec, device=device, cache_dir=cache_dir)
            cfg = {"method": "backsub", "check_extraction": True, "zonotope_generators": 0, "reference": "program_1"}
            if args.epsilon is not None:
                cfg["epsilon"] = float(args.epsilon)
            dsl_rt = DSLRuntimeCertifier(
                kspec, model, p1, p2, ex, configure=cfg, verify_bitwise=not args.no_verify_bitwise
            )
            certified_prog = CertifiedProgram(
                p1, p2, dsl_rt, ex,
                default_mode="fast" if args.mode == "static" else args.mode,
                check_prediction_flip=args.check_flip,
                epsilon=args.epsilon,
                configure=cfg,
            )
        elif subj in MODEL_SPECS_BY_ID:
            mspec = MODEL_SPECS_BY_ID[subj]
            model, domain, ex, _ = load_compiler_model_and_domain(mspec, device=device)
            if args.setting:
                if args.setting not in SETTINGS_BY_ID:
                    raise SystemExit(f"Unknown setting {args.setting!r}. Run `dlclv list --kind settings`.")
                sspec = SETTINGS_BY_ID[args.setting]
                label = f"{mspec.subject_id} [{sspec.setting_id}]"
                p1, p2, _, _ = compile_pair_for_setting(mspec, sspec, model, ex, cache_dir=cache_dir)
                cfg = certifier_config_for_setting(sspec, mspec)
                certified_prog = wrap_certified(
                    model,
                    target=p2,
                    example_inputs=ex,
                    ref=p1,
                    mode="fast" if args.mode == "static" else args.mode,
                    epsilon=args.epsilon,
                    check_prediction_flip=args.check_flip,
                    verify_bitwise=not args.no_verify_bitwise,
                    configure=cfg,
                )
            else:
                label = f"{mspec.subject_id} ({args.ref} -> {args.opt})"
                certified_prog = wrap_certified(
                    model,
                    target=args.opt,
                    example_inputs=ex,
                    ref=args.ref,
                    mode="fast" if args.mode == "static" else args.mode,
                    epsilon=args.epsilon,
                    check_prediction_flip=args.check_flip,
                    verify_bitwise=not args.no_verify_bitwise,
                )
        else:
            raise SystemExit(f"Unknown subject {subj!r}. Run `dlclv list` to see available models & kernels.")

    if args.mode == "static":
        if domain is None:
            raise SystemExit("Static mode requires a subject with an InputDomain.")
        res = certified_prog.certify_domain(domain, epsilon=args.epsilon)
        report = {"subject": label, **res.to_dict()}
        print(f"[DLCLVerifier] {label}")
        print(f"  {res.summary()}")
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        return 0 if res.status in ("verified", "bounded") else 1

    # Warmup once before timing
    certified_prog.certify_sample(*certified_prog.example_inputs, mode=args.mode, check_prediction_flip=args.check_flip)
    samples = _sample_inputs_from_domain(certified_prog.example_inputs, domain, args.samples, seed=args.seed)
    emp = certified_prog.verify_empirical(samples, mode=args.mode, check_prediction_flip=args.check_flip)
    report = {"subject": label, "mode": args.mode, "epsilon": args.epsilon, **emp}

    print(f"[DLCLVerifier] {label} (mode={args.mode}, samples={emp['num_samples']})")
    print(f"  Soundness:      {'PASS' if emp['soundness_pass'] else 'FAIL'} (violations={emp['violations']})")
    print(f"  Max Obs Drift:  {emp['max_observed_drift']:.4e}")
    print(f"  Cert Bound:     median={emp['median_certified_bound']:.4e}, max={emp['max_certified_bound']:.4e}")
    print(
        f"  Online Latency: exec={emp['exec_ms_median']:.3f} ms, cert={emp['cert_ms_median']:.4f} ms "
        f"(overhead={emp['overhead_pct']:.2f}%)"
    )
    if args.check_flip:
        print(
            f"  Top-1 Flip:     certified_no_flip={emp['certified_no_flip_count']}/{emp['num_samples']}, "
            f"empirical_flips={emp['empirical_flip_count']}/{emp['num_samples']}"
        )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    eps_ok = (args.epsilon is None) or (emp["max_certified_bound"] <= args.epsilon)
    return 0 if (emp["soundness_pass"] and eps_ok) else 1


def _cmd_eval(args: argparse.Namespace) -> int:
    root = _repo_root()
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{root}:{os.path.join(root, 'src')}" + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    env.setdefault("OMP_NUM_THREADS", "4")

    rqs = [x.strip().lower() for x in args.rqs.split(",") if x.strip()]
    if "all" in rqs:
        rqs = ["rq1", "rq2", "rq3", "pred_flip"]
    core_rqs = [r for r in rqs if r in ("rq1", "rq2", "rq3")]
    do_pf = "pred_flip" in rqs

    gpus = args.gpus
    if not gpus:
        try:
            import torch
            n = torch.cuda.device_count()
            gpus = ",".join(str(i) for i in range(max(n, 1)))
        except Exception:
            gpus = "0"

    if core_rqs:
        cmd = [
            sys.executable, "-P", os.path.join(root, "eval_rq", "run_all_6gpu.py"),
            "--gpus", gpus,
            "--paradigm", args.paradigm,
            "--rqs", ",".join(core_rqs),
            "--timeout", str(args.timeout),
        ]
        if args.subjects:
            cmd.extend(["--subjects", args.subjects])
        if args.settings:
            cmd.extend(["--settings", args.settings])
        if args.smoke:
            cmd.append("--smoke")
        if args.shard_rq2:
            cmd.append("--shard-rq2")
        rc = subprocess.call(cmd, cwd=root, env=env)
        if rc != 0:
            return rc

    if do_pf:
        cmd_pf = [
            sys.executable, "-P", os.path.join(root, "eval_rq", "run_pred_flip.py"),
            "--samples", str(args.flip_samples),
            "--output", os.path.join(root, "eval_rq", "raw", "Prediction_Flip_raw.csv"),
        ]
        if args.subjects:
            cmd_pf.extend(["--models", args.subjects])
        if args.settings:
            cmd_pf.extend(["--settings", args.settings])
        rc = subprocess.call(cmd_pf, cwd=root, env=env)
        if rc != 0:
            return rc

    if args.format:
        rc = subprocess.call([sys.executable, os.path.join(root, "eval_rq", "format_tables.py")], cwd=root, env=env)
        if rc != 0:
            return rc
        rc = subprocess.call([sys.executable, os.path.join(root, "eval_rq", "validate_deliverables.py")], cwd=root, env=env)
        if rc != 0:
            return rc
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dlclv",
        description="DLCLVerifier: Automatic sound numerical drift & prediction-invariance certifier",
    )
    p.add_argument("--version", action="version", version=f"dlclv {__version__}")
    sub = p.add_subparsers(dest="command")

    # status / validate (backward-compatible with `python -m dlclv status | validate`)
    s_st = sub.add_parser("status", help="Show YAML benchmark/compiler config status")
    s_st.set_defaults(func=_cmd_status)

    s_val = sub.add_parser("validate", help="Validate YAML benchmark/compiler configs")
    s_val.set_defaults(func=_cmd_validate)

    # list
    s_ls = sub.add_parser("list", help="List built-in models, optimization settings, and GPU kernels")
    s_ls.add_argument("--kind", choices=["all", "models", "settings", "kernels"], default="all")
    s_ls.set_defaults(func=_cmd_list)

    # certify
    s_cert = sub.add_parser("certify", help="Automatically compile, instrument, and certify a model or kernel")
    g_src = s_cert.add_mutually_exclusive_group(required=True)
    g_src.add_argument("--subject", help="Built-in model or GPU kernel subject ID (see `dlclv list`)")
    g_src.add_argument("--factory", help="Custom Python factory `module:fn` returning (model, example_inputs[, domain])")
    s_cert.add_argument("--setting", default=None, help="Built-in compiler setting ID (e.g., wb_tvm_opt2_vs_opt3)")
    s_cert.add_argument("--ref", default="eager", help="Reference compiler spec when --setting is omitted (default: eager)")
    s_cert.add_argument("--opt", default="tvm:opt3", help="Target compiler spec when --setting is omitted (default: tvm:opt3)")
    s_cert.add_argument("--mode", choices=["fast", "tight", "static"], default="fast", help="Certification mode (default: fast)")
    s_cert.add_argument("--samples", type=int, default=10, help="Number of samples to certify & empirically verify")
    s_cert.add_argument("--seed", type=int, default=20261031, help="Random seed for sample generation")
    s_cert.add_argument("--check-flip", action="store_true", help="Certify per-logit top-1 prediction-flip invariance")
    s_cert.add_argument("--epsilon", type=float, default=None, help="Optional drift threshold epsilon")
    s_cert.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    s_cert.add_argument("--cache-dir", default=None, help="Persistent compiler artifact cache directory")
    s_cert.add_argument("--no-verify-bitwise", action="store_true", help="Skip compile-time bitwise check")
    s_cert.add_argument("--json-out", default=None, help="Write JSON certificate report to file")
    s_cert.set_defaults(func=_cmd_certify)

    # eval
    s_ev = sub.add_parser("eval", help="Run automated multi-GPU evaluation (RQ1/RQ2/RQ3/Prediction-Flip)")
    s_ev.add_argument("--rqs", default="rq1,rq2,rq3", help="Comma-separated: rq1,rq2,rq3,pred_flip or all")
    s_ev.add_argument("--paradigm", default="all", choices=["all", "compiler", "kernel"])
    s_ev.add_argument("--subjects", default=None, help="Optional comma-separated subject IDs")
    s_ev.add_argument("--settings", default=None, help="Optional comma-separated setting IDs")
    s_ev.add_argument("--gpus", default=None, help="Comma-separated GPU IDs (auto-detected if omitted)")
    s_ev.add_argument("--smoke", action="store_true", help="Run fast smoke benchmark")
    s_ev.add_argument("--shard-rq2", action="store_true", help="Shard RQ2 trials across GPUs")
    s_ev.add_argument("--timeout", type=int, default=7200, help="Per-bundle timeout in seconds")
    s_ev.add_argument("--flip-samples", type=int, default=50, help="Samples per pair for pred_flip")
    s_ev.add_argument("--no-format", dest="format", action="store_false", help="Skip Table 4 formatting & validation")
    s_ev.set_defaults(format=True, func=_cmd_eval)

    # verify-results
    s_vr = sub.add_parser("verify-results", help="Reformat and validate RQ1/RQ2/RQ3/Prediction_Flip deliverables")
    s_vr.add_argument("--reformat", action="store_true", help="Re-run Table 4 formatting before validation")
    s_vr.set_defaults(func=_cmd_verify_results)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not getattr(args, "command", None):
        return _cmd_status(args)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
