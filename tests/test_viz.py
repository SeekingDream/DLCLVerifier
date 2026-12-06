"""Tests for mathematical computational-tree visualization (text, Mermaid, DOT, HTML/SVG).

Verifies the core structural invariant for every reconstructed kernel:
* Root node = output tensor (`kind == "output"`).
* Internal nodes = mathematical operations only (`fma`, `+`, `-`, `*`, `/`, `max`, `min`, `where`, ...).
* Leaf nodes = input tensor elements and constants (`kind in {"leaf", "zero", "const"}`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dlclv.fpmodel import SumTree
from dlclv.frontend import (
    TreeNode,
    extract_tree,
    kernel_to_tree,
    program_to_spec,
    render_text,
    save_html,
    sum_tree_to_node,
    to_dot,
    to_html,
    to_mermaid,
    visualize,
)
from dlclv.frontend.eager_lowering import batch_norm_candidates
from dlclv.frontend.lowering import LoweredOp


def assert_valid_math_tree(root: TreeNode):
    """Verify: root is output tensor, internal nodes are math ops, leaves are inputs/consts."""
    assert root.kind == "output", f"Root must be output tensor, got {root.kind}: {root.label}"

    def walk(node: TreeNode, is_root: bool):
        if not node.children:
            if not is_root:
                assert node.kind in ("leaf", "zero", "const", "ellipsis"), (
                    f"Leaf node must be input tensor or const, got {node.kind}: {node.label}"
                )
        else:
            if not is_root:
                assert node.kind in ("fma", "add", "mul", "div", "op", "ellipsis"), (
                    f"Internal node must be a math operation, got {node.kind}: {node.label}"
                )
            for ch in node.children:
                walk(ch, is_root=False)

    walk(root, is_root=True)


# --------------------------------------------------------------------------------------------
# Unit tests on SumTree and synthetic LoweredOp trees (no torch required)
# --------------------------------------------------------------------------------------------

def test_sum_tree_sequential_and_pairwise_all_formats():
    seq = SumTree.sequential(6)
    pw = SumTree.pairwise(8)
    for tree in (seq, pw):
        root = sum_tree_to_node(tree, output_label="y")
        assert_valid_math_tree(root)
        txt = render_text(tree)
        mmd = to_mermaid(tree)
        dot = to_dot(tree)
        htm = to_html(tree)
        assert "[OUT] output" in txt
        assert "x[0]" in txt
        assert mmd.startswith("flowchart BT")
        assert "classDef fma" in mmd
        assert "rankdir=BT" in dot
        assert "<svg" in htm and "</html>" in htm


def test_sum_tree_dot_fma_and_zero_init():
    tree = SumTree.sequential(5)
    fused = [False, True, True, False, True]
    zero_init = [True, False, False, False, False]
    root = sum_tree_to_node(
        tree, a_name="x", b_name="W", bias_name="b", output_label="y",
        fused=fused, zero_init=zero_init, zero_root=True, bias=True,
    )
    assert_valid_math_tree(root)
    txt = render_text(root)
    assert "[OUT] y" in txt
    assert "fma" in txt
    assert "+0.0" in txt
    assert "x[3]" in txt and "W[3]" in txt and "b" in txt


def test_sum_tree_collapses_large_chain_and_balanced_tree():
    big_seq = SumTree.sequential(128)
    node_seq = sum_tree_to_node(big_seq, output_label="y", max_leaves=10)
    assert_valid_math_tree(node_seq)
    txt_seq = render_text(node_seq)
    assert "more add steps" in txt_seq
    assert node_seq.count_nodes() < 40

    big_pw = SumTree.pairwise(128)
    node_pw = sum_tree_to_node(big_pw, output_label="y", max_leaves=10)
    assert_valid_math_tree(node_pw)
    txt_pw = render_text(node_pw)
    assert "subtree (" in txt_pw
    assert node_pw.count_nodes() < 60


def test_dsl_gemm_split_k_and_eager_trees():
    combine = SumTree.pairwise(4)
    lop_dsl = LoweredOp(
        fn=lambda *a: a[0],
        kernel="triton GEMM kernel {'block_k': 16, 'split_k': 4}",
        description="linear -> bmm",
        level="known",
        tree={
            "kind": "dsl_gemm",
            "backend": "triton",
            "op": "linear",
            "bmm_shape": [1, 4, 64, 8],
            "K": 64,
            "split_k": 4,
            "block_k": 16,
            "k_ranges": [(0, 16, False), (16, 32, False), (32, 48, False), (48, 64, True)],
            "combine_tree": combine,
            "combine_zero_init": False,
            "im2col": False,
            "bias": True,
        },
    )
    dsl_tree = kernel_to_tree(lop_dsl, node_name="linear", input_names=["x", "fc_weight", "fc_bias"], max_leaves=16)
    assert_valid_math_tree(dsl_tree)
    txt = render_text(dsl_tree)
    assert "[OUT] linear" in txt
    assert "fma" in txt
    assert "x[0]" in txt and "fc_weight[0]" in txt and "fc_bias" in txt

    # All 10 batch-norm candidates parse into valid pure math trees
    for desc, _ in batch_norm_candidates():
        lop_bn = LoweredOp(
            fn=lambda x: x,
            kernel="batch_norm",
            description=desc,
            level="validated",
            tree={"kind": "batch_norm", "op": "batch_norm", "formula": desc, "channels": 8, "eps": 1e-5},
        )
        tnode = kernel_to_tree(lop_bn, node_name="bn1")
        assert_valid_math_tree(tnode)
        assert tnode.count_nodes() >= 5

    # MaxPool2d tree
    lop_mp = LoweredOp(
        fn=lambda x: x,
        kernel="max_pool2d",
        description="max_pool2d",
        level="known",
        tree={"kind": "max_pool", "op": "max_pool2d", "kernel_size": [2, 2], "stride": [2, 2],
              "padding": [0, 0], "dilation": [1, 1]},
    )
    mp_tree = kernel_to_tree(lop_mp, node_name="pool", input_names=["feat"])
    assert_valid_math_tree(mp_tree)
    mp_txt = render_text(mp_tree)
    assert "feat[h+0, w+0]" in mp_txt and "feat[h+1, w+1]" in mp_txt


def test_invalid_format_raises():
    with pytest.raises(ValueError):
        visualize(SumTree.sequential(4), format="pdf")


# --------------------------------------------------------------------------------------------
# End-to-end PyTorch reconstruction & visualization tests
# --------------------------------------------------------------------------------------------

def test_pure_primitive_program_visualization(tmp_path):
    torch = pytest.importorskip("torch")

    class PureModel(torch.nn.Module):
        def forward(self, x):
            return (x * 2.0) + 1.0

    x = torch.randn(2, 4)
    ct = extract_tree(PureModel().eval(), (x,), name="pure_affine")
    assert not ct.opaque
    assert ct.kernel_names == []

    txt = ct.visualize("text")
    assert "pure_affine" in txt
    assert "Program Graph" in txt

    mmd = ct.visualize("mermaid")
    assert "flowchart BT" in mmd

    dot = ct.visualize("dot")
    assert "digraph ComputationalTree" in dot

    out_html = tmp_path / "pure.html"
    ct.visualize("html", output_path=out_html)
    assert out_html.exists()
    assert "<svg" in out_html.read_text(encoding="utf-8")


def test_probed_linear_relu_visualization(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    class TinyMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(8, 4)
            self.relu = torch.nn.ReLU()
            self.fc2 = torch.nn.Linear(4, 2)

        def forward(self, x):
            return self.fc2(self.relu(self.fc1(x)))

    x = torch.randn(2, 8)
    ct = extract_tree(TinyMLP().eval(), (x,), name="tiny_mlp", probe_kernels=True)
    assert not ct.opaque
    assert len(ct.kernel_names) >= 3
    json.dumps(ct.report)

    spec = program_to_spec(ct)
    for kname, ktree in spec["kernels"].items():
        assert_valid_math_tree(ktree)

    first_kernel = ct.kernel_names[0]
    k_txt = ct.visualize_kernel(first_kernel, "text")
    assert f"[OUT] {first_kernel}" in k_txt
    assert ct.reconstructed.visualize_kernel(first_kernel, "text") == k_txt

    mmd = ct.visualize("mermaid")
    assert f"Kernel: {first_kernel}" in mmd
    dot = ct.visualize("dot")
    assert "subgraph cluster_k0" in dot

    html_path = save_html(ct, tmp_path / "tiny_mlp.html")
    html_text = html_path.read_text(encoding="utf-8")
    assert f'id="kernel-{first_kernel}"' in html_text
    assert "focusKernel(" in html_text

    with pytest.raises(KeyError):
        ct.visualize_kernel("nonexistent_kernel")


def test_opaque_program_visualization():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    class LinearModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(6, 3)

        def forward(self, x):
            return self.fc(x)

    x = torch.randn(2, 6)
    ct = extract_tree(LinearModel().eval(), (x,), name="opaque_fc", probe_kernels=False, allow_opaque=True)
    assert ct.opaque
    txt = ct.visualize("text")
    assert "status=opaque" in txt
    assert "[opaque]" in txt
    mmd = ct.visualize("mermaid")
    assert ":::opaque" in mmd
    htm = ct.visualize("html")
    assert "OPAQUE" in htm


def test_probed_bn_relu_maxpool_avgpool_visualization():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    class TinyEagerBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = torch.nn.BatchNorm2d(3)
            self.relu = torch.nn.ReLU()
            self.pool = torch.nn.MaxPool2d(2)
            self.gap = torch.nn.AdaptiveAvgPool2d(1)

        def forward(self, x):
            return self.gap(self.pool(self.relu(self.bn(x))))

    m = TinyEagerBlock().eval()
    x = torch.randn(1, 3, 6, 6)
    ct = extract_tree(m, (x,), name="tiny_eager_block", probe_kernels=True)
    assert not ct.opaque, ct.opaque_reason
    json.dumps(ct.report)

    spec = program_to_spec(ct, max_leaves=12)
    for kname, ktree in spec["kernels"].items():
        assert_valid_math_tree(ktree)

    txt = ct.visualize("text", max_leaves=12)
    assert "max" in txt
    assert "/" in txt


def test_tvm_tir_visualization_gpu(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    try:
        from compilers import compile_tvm
    except Exception:
        pytest.skip("compilers.compile_tvm not available")

    torch.manual_seed(0)

    class SmallNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(16, 8)
            self.relu = torch.nn.ReLU()
            self.fc2 = torch.nn.Linear(8, 4)

        def forward(self, x):
            return self.fc2(self.relu(self.fc1(x)))

    model = SmallNet().eval().cuda()
    x = torch.randn(2, 16, device="cuda")
    try:
        comp = compile_tvm(model, (x,), opt_level=2, schedule="fallback")
    except Exception as exc:
        pytest.skip(f"TVM unavailable: {exc}")

    ct = extract_tree(comp, (x,), name="tvm_small_net")
    assert not ct.opaque
    assert len(ct.kernel_names) >= 2
    json.dumps(ct.report)

    # Every reconstructed TVM kernel must be a pure mathematical tree (no loops/blocks/stores)
    spec = program_to_spec(ct, max_leaves=8)
    for kname, ktree in spec["kernels"].items():
        assert_valid_math_tree(ktree)

    txt = ct.visualize("text", max_leaves=8)
    assert "[LOOP]" not in txt
    assert "store " not in txt
    assert "fma" in txt
    assert "max" in txt

    mmd = ct.visualize("mermaid", max_leaves=8)
    assert "flowchart BT" in mmd
    dot = ct.visualize("dot", max_leaves=8)
    assert "rankdir=BT" in dot
    out = save_html(ct, tmp_path / "tvm_small_net.html", max_leaves=8)
    assert "<svg" in out.read_text(encoding="utf-8")
