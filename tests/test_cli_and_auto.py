"""Tests for the automatic Python API (`dlclv.auto`) and unified CLI (`dlclv.cli`)."""
from __future__ import annotations

import json
import os
import sys
import types

import pytest
import torch
import torch.nn as nn

import dlclv
from dlclv.auto import _parse_compiler_spec
from dlclv.cli import main as cli_main


class _TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 4),
        )

    def forward(self, x):
        return self.net(x)


def test_parse_compiler_spec():
    assert _parse_compiler_spec("eager") == ("eager", {})
    assert _parse_compiler_spec("tvm") == ("tvm", {"opt_level": 3, "fuse": True, "schedule": "reduction"})
    assert _parse_compiler_spec("tvm:opt2") == ("tvm", {"opt_level": 2, "fuse": True, "schedule": "fallback"})
    assert _parse_compiler_spec("tvm:opt0") == ("tvm", {"opt_level": 0, "fuse": False, "schedule": "fallback"})
    assert _parse_compiler_spec("mlir") == ("mlir", {"opt_level": "O3"})
    assert _parse_compiler_spec("ort") == ("onnxruntime_gpu", {"graph_optimization": "all"})
    assert _parse_compiler_spec("ort:disable") == ("onnxruntime_gpu", {"graph_optimization": "disable"})
    assert _parse_compiler_spec("triton", {"split_k": 4}) == ("triton", {"split_k": 4})
    with pytest.raises(ValueError):
        _parse_compiler_spec("unknown_backend")


def test_wrap_certified_and_one_shot_certify_cpu():
    torch.manual_seed(0)
    m = _TinyClassifier().eval()
    x = torch.randn(1, 8)

    wrapped = dlclv.wrap_certified(
        m, target=m, ref=m, example_inputs=x, mode="fast", check_prediction_flip=True
    )
    y, res = wrapped(x)
    assert y.shape == (1, 4)
    assert res.status in ("bounded", "verified")
    assert res.certified_bound >= 0.0
    assert res.prediction_invariant in (True, False)
    assert "bound=" in res.summary()
    d = res.to_dict()
    assert d["certified_bound"] == res.certified_bound

    # Empirical verification across 5 random inputs -> 0 violations
    samples = [(torch.randn(1, 8),) for _ in range(5)]
    emp = wrapped.verify_empirical(samples, mode="tight", check_prediction_flip=True)
    assert emp["violations"] == 0
    assert emp["soundness_pass"] is True
    assert emp["num_samples"] == 5

    # One-shot certify()
    res2 = dlclv.certify(m, m, x, mode="tight", epsilon=1.0, check_prediction_flip=True)
    assert res2.status == "verified"
    assert res2.certified_bound <= 1.0


def test_cli_status_validate_list_verify_results(capsys):
    assert cli_main(["validate"]) == 0
    out = capsys.readouterr().out
    assert "configs valid" in out

    assert cli_main(["status"]) == 0
    out = capsys.readouterr().out
    assert "TOTAL" in out

    assert cli_main(["list", "--kind", "models"]) == 0
    out = capsys.readouterr().out
    assert "resnet50_224" in out

    assert cli_main(["list", "--kind", "kernels"]) == 0
    out = capsys.readouterr().out
    assert "triton_gemm_128" in out
    assert "tilelang_flash_attention_64" in out

    assert cli_main(["verify-results"]) == 0


def test_cli_certify_custom_factory(tmp_path, monkeypatch, capsys):
    mod = types.ModuleType("_dlclv_tmp_factory_mod")

    def build_tiny(device="cpu"):
        torch.manual_seed(7)
        m = _TinyClassifier().to(device).eval()
        x = torch.randn(1, 8, device=device)
        return m, x

    mod.build_tiny = build_tiny
    monkeypatch.setitem(sys.modules, "_dlclv_tmp_factory_mod", mod)

    json_out = tmp_path / "cert.json"
    rc = cli_main([
        "certify",
        "--factory", "_dlclv_tmp_factory_mod:build_tiny",
        "--ref", "eager",
        "--opt", "eager",
        "--mode", "tight",
        "--samples", "4",
        "--check-flip",
        "--device", "cpu",
        "--json-out", str(json_out),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Soundness:" in out and "PASS" in out
    assert json_out.is_file()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["violations"] == 0
    assert data["soundness_pass"] is True
    assert data["num_samples"] == 4
