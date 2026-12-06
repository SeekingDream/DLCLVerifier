"""Computational-tree visualization for reconstructed tensor programs and per-kernel trees.

Every reconstructed kernel is represented as a pure mathematical expression tree:

* **Root node**: the output tensor (e.g. ``linear[m, n] [2, 4]`` or ``out[v0, v1] [2, 8]``).
* **Internal nodes**: mathematical operations only (``fma``, ``+``, ``-``, ``*``, ``/``,
  ``max``, ``min``, ``where``, ``sqrt``, ...).
* **Leaf nodes**: input tensor elements and constants (e.g. ``x[m, 0]``, ``weight[n, 0]``,
  ``bias[n]``, ``+0.0``).

Supports four zero-dependency output formats:

* ``text``    — Unicode box-drawing trees for terminals, notebooks, and logs.
* ``mermaid`` — Mermaid ``flowchart BT`` (leaves at bottom -> math ops -> output root at top).
* ``dot``     — Graphviz DOT (``rankdir=BT``) with per-kernel ``subgraph cluster_*`` blocks.
* ``html``    — Self-contained interactive HTML5 + inline SVG viewer (no external JS/CSS).
"""
from __future__ import annotations

import html as _html
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..fpmodel import SumTree


# --------------------------------------------------------------------------------------------
# Uniform mathematical computational-tree representation
# --------------------------------------------------------------------------------------------

@dataclass
class TreeNode:
    """One node in a mathematical computational tree."""

    label: str
    kind: str = "op"   # output | fma | add | mul | div | op | leaf | zero | const | input | kernel | opaque | ellipsis
    children: List["TreeNode"] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def count_nodes(self) -> int:
        return 1 + sum(c.count_nodes() for c in self.children)

    def max_depth(self) -> int:
        if not self.children:
            return 0
        return 1 + max(c.max_depth() for c in self.children)


# Consistent color palette shared by Mermaid, Graphviz DOT, and HTML/SVG.
KIND_STYLE: Dict[str, Dict[str, str]] = {
    "output":   {"fill": "#DCFCE7", "stroke": "#15803D", "text": "#14532D", "badge": "OUT"},
    "kernel":   {"fill": "#DCFCE7", "stroke": "#15803D", "text": "#14532D", "badge": "KERNEL"},
    "fma":      {"fill": "#FEF3C7", "stroke": "#D97706", "text": "#78350F", "badge": "FMA"},
    "add":      {"fill": "#DBEAFE", "stroke": "#2563EB", "text": "#1E3A8A", "badge": "ADD"},
    "mul":      {"fill": "#E0E7FF", "stroke": "#4F46E5", "text": "#312E81", "badge": "MUL"},
    "div":      {"fill": "#FCE7F3", "stroke": "#DB2777", "text": "#831843", "badge": "DIV"},
    "op":       {"fill": "#F3E8FF", "stroke": "#7C3AED", "text": "#4C1D95", "badge": "OP"},
    "leaf":     {"fill": "#EFF6FF", "stroke": "#1D4ED8", "text": "#1E3A8A", "badge": "IN"},
    "input":    {"fill": "#EFF6FF", "stroke": "#1D4ED8", "text": "#1E3A8A", "badge": "IN"},
    "zero":     {"fill": "#CCFBF1", "stroke": "#0D9488", "text": "#134E4A", "badge": "CONST"},
    "const":    {"fill": "#ECFEFF", "stroke": "#0891B2", "text": "#164E63", "badge": "CONST"},
    "opaque":   {"fill": "#FEE2E2", "stroke": "#DC2626", "text": "#7F1D1D", "badge": "OPAQUE"},
    "ellipsis": {"fill": "#F1F5F9", "stroke": "#94A3B8", "text": "#475569", "badge": "..."},
}


# --------------------------------------------------------------------------------------------
# Converters: SumTree / LoweredOp / ReconstructedProgram / ComputationalTree -> TreeNode & DAG
# --------------------------------------------------------------------------------------------

def _build_chain_node(
    items: Sequence[Any],
    make_step: Any,
    base_node: TreeNode,
    *,
    max_leaves: int = 16,
    ellipsis_unit: str = "fma steps",
) -> TreeNode:
    """Build a left-deep sequential chain over `items`, collapsing the middle if long."""
    total = len(items)
    if total == 0:
        return base_node
    if max_leaves > 0 and total > max_leaves:
        tail_n = max(2, max_leaves // 2)
        head_n = max(2, max_leaves - tail_n)
        if head_n + tail_n < total:
            acc = base_node
            for it in items[:head_n]:
                acc = make_step(it, acc)
            skipped = total - head_n - tail_n
            first_skip, last_skip = items[head_n], items[total - tail_n - 1]
            acc = TreeNode(
                label=f"... {skipped} more {ellipsis_unit} ({first_skip}..{last_skip}) ...",
                kind="ellipsis",
                children=[acc],
                meta={"skipped": skipped, "range": [first_skip, last_skip]},
            )
            for it in items[total - tail_n:]:
                acc = make_step(it, acc)
            return acc
    acc = base_node
    for it in items:
        acc = make_step(it, acc)
    return acc


def sum_tree_to_node(
    tree: SumTree,
    *,
    leaf_prefix: str = "x",
    a_name: Optional[str] = None,
    b_name: Optional[str] = None,
    bias_name: str = "bias",
    output_label: Optional[str] = None,
    fused: Optional[Sequence[bool]] = None,
    zero_init: Optional[Any] = None,
    zero_root: bool = False,
    bias: bool = False,
    divide_by: Optional[int] = None,
    max_leaves: int = 16,
) -> TreeNode:
    """Convert a `SumTree` (plain sum or dot-product tree) into a mathematical `TreeNode`.

    * Internal nodes are strictly math operations (``+``, ``*``, ``fma``, ``/``).
    * Leaf nodes are input tensor elements (e.g. ``x[0]``, ``W[0]``, ``bias``) and constants.
    * If `output_label` is provided, wraps the top math expression under an ``output`` root node.
    """
    n = tree.n
    n_total = tree.n_total
    is_dot = fused is not None
    fused_flags = list(fused) if fused is not None else [False] * n
    a_lbl = a_name or f"{leaf_prefix}_a"
    b_lbl = b_name or f"{leaf_prefix}_b"
    if isinstance(zero_init, (list, tuple)):
        z_flags = list(zero_init)
        scalar_zero_init = False
    else:
        z_flags = [False] * n
        scalar_zero_init = bool(zero_init)

    leaf_counts: Dict[int, int] = {}
    depths: Dict[int, int] = {}
    leaf_min: Dict[int, Optional[int]] = {}
    leaf_max: Dict[int, Optional[int]] = {}
    for i in range(n):
        leaf_counts[i] = 1
        depths[i] = 0
        leaf_min[i] = i
        leaf_max[i] = i
    for i in range(n, n_total):
        leaf_counts[i] = 0
        depths[i] = 0
        leaf_min[i] = None
        leaf_max[i] = None
    for idx, ch in enumerate(tree.children):
        nid = n_total + idx
        leaf_counts[nid] = sum(leaf_counts[c] for c in ch)
        depths[nid] = 1 + max((depths[c] for c in ch), default=0)
        mins = [leaf_min[c] for c in ch if leaf_min[c] is not None]
        maxs = [leaf_max[c] for c in ch if leaf_max[c] is not None]
        leaf_min[nid] = min(mins) if mins else None
        leaf_max[nid] = max(maxs) if maxs else None

    def make_leaf(idx: int) -> TreeNode:
        if idx >= n:
            return TreeNode("+0.0", kind="zero")
        if is_dot:
            prod = TreeNode(
                "*",
                kind="mul",
                children=[
                    TreeNode(f"{a_lbl}[{idx}]", kind="leaf", meta={"index": idx}),
                    TreeNode(f"{b_lbl}[{idx}]", kind="leaf", meta={"index": idx}),
                ],
                meta={"index": idx},
            )
            if idx < len(z_flags) and z_flags[idx]:
                return TreeNode(
                    "+",
                    kind="add",
                    children=[TreeNode("+0.0", kind="zero"), prod],
                    meta={"index": idx, "zero_init": True},
                )
            return prod
        return TreeNode(f"{leaf_prefix}[{idx}]", kind="leaf", meta={"index": idx})

    def make_internal_step(nid: int, child_nodes: List[TreeNode], raw_children: Tuple[int, ...]) -> TreeNode:
        if is_dot and len(raw_children) == 2:
            c0, c1 = raw_children
            f0 = c0 < n and fused_flags[c0]
            f1 = c1 < n and fused_flags[c1]
            if f0 ^ f1:
                f_idx = c0 if f0 else c1
                other_node = child_nodes[1] if f0 else child_nodes[0]
                return TreeNode(
                    "fma",
                    kind="fma",
                    children=[
                        TreeNode(f"{a_lbl}[{f_idx}]", kind="leaf", meta={"index": f_idx}),
                        TreeNode(f"{b_lbl}[{f_idx}]", kind="leaf", meta={"index": f_idx}),
                        other_node,
                    ],
                    meta={"fused_index": f_idx, "node_id": nid},
                )
        label = "+" if len(raw_children) == 2 else f"sum_{len(raw_children)}"
        return TreeNode(label, kind="add", children=child_nodes, meta={"node_id": nid})

    def detect_chain(nid: int) -> Optional[Tuple[int, List[Tuple[int, int]]]]:
        steps: List[Tuple[int, int]] = []
        cur = nid
        while cur >= n_total:
            ch = tree.children[cur - n_total]
            if len(ch) != 2:
                return None
            a, b = ch
            if a >= n_total and b < n_total:
                steps.append((cur, b))
                cur = a
            elif b >= n_total and a < n_total:
                steps.append((cur, a))
                cur = b
            else:
                if a < n_total and b < n_total:
                    steps.append((cur, b))
                    cur = a
                    break
                return None
        steps.reverse()
        return (cur, steps) if len(steps) >= 3 else None

    def build_node(nid: int, budget: int) -> TreeNode:
        if nid < n_total:
            return make_leaf(nid)
        ch = tree.children[nid - n_total]
        if max_leaves > 0 and leaf_counts[nid] > budget:
            chain = detect_chain(nid)
            if chain is not None:
                base_id, steps = chain
                tail_n = max(2, budget // 2)
                head_n = max(1, budget - tail_n)
                if head_n + tail_n < len(steps):
                    acc = make_leaf(base_id)
                    for step_idx, (step_nid, leaf_id) in enumerate(steps[:head_n]):
                        raw_pair = (base_id, leaf_id) if step_idx == 0 else (n_total, leaf_id)
                        acc = make_internal_step(step_nid, [acc, make_leaf(leaf_id)], raw_pair)
                    skipped = steps[head_n:len(steps) - tail_n]
                    skip_ids = [lid for _, lid in skipped if lid < n]
                    r_lo = min(skip_ids) if skip_ids else 0
                    r_hi = max(skip_ids) if skip_ids else 0
                    unit = "fma/add steps" if is_dot else "add steps"
                    acc = TreeNode(
                        f"... {len(skipped)} more {unit} (indices {r_lo}..{r_hi}) ...",
                        kind="ellipsis",
                        children=[acc],
                        meta={"skipped": len(skipped), "index_range": [r_lo, r_hi]},
                    )
                    for step_nid, leaf_id in steps[len(steps) - tail_n:]:
                        acc = make_internal_step(step_nid, [acc, make_leaf(leaf_id)], (n_total, leaf_id))
                    return acc
        if max_leaves > 0 and budget <= 1 and leaf_counts[nid] > 1:
            lo, hi = leaf_min[nid], leaf_max[nid]
            rng = f" [{lo}..{hi}]" if lo is not None else ""
            return TreeNode(
                f"... subtree ({leaf_counts[nid]} leaves, depth {depths[nid]}{rng}) ...",
                kind="ellipsis",
                meta={"leaves": leaf_counts[nid], "depth": depths[nid],
                      "index_range": [lo, hi] if lo is not None else None},
            )
        total_ch_leaves = max(1, sum(max(1, leaf_counts[c]) for c in ch))
        built_children: List[TreeNode] = []
        for c in ch:
            if max_leaves <= 0:
                c_budget = 0
            else:
                c_budget = max(1, round(budget * max(1, leaf_counts[c]) / total_ch_leaves))
            built_children.append(build_node(c, c_budget))
        return make_internal_step(nid, built_children, tuple(ch))

    if not tree.children:
        expr = make_leaf(0) if n >= 1 else TreeNode("+0.0", kind="zero")
    else:
        root_id = n_total + len(tree.children) - 1
        expr = build_node(root_id, max_leaves)

    if scalar_zero_init or zero_root:
        expr = TreeNode("+", kind="add", children=[TreeNode("+0.0", kind="zero"), expr])
    if divide_by is not None:
        expr = TreeNode("/", kind="div", children=[expr, TreeNode(str(divide_by), kind="const")])
    if bias:
        expr = TreeNode("+", kind="add", children=[expr, TreeNode(bias_name, kind="leaf")])

    if output_label is not None:
        return TreeNode(output_label, kind="output", children=[expr])
    return expr


def _dsl_gemm_to_node(
    spec: Dict[str, Any],
    *,
    output_label: str,
    input_names: Optional[List[str]] = None,
    max_leaves: int = 16,
) -> TreeNode:
    """Pure mathematical expression tree for Triton / TileLang GEMM (including split-K)."""
    ranges = spec.get("k_ranges") or []
    split_k = int(spec.get("split_k", 1))
    im2col = bool(spec.get("im2col", False))
    bias = bool(spec.get("bias", False))
    op = spec.get("op", "gemm")

    if input_names and len(input_names) >= 2:
        if op == "addmm" and len(input_names) >= 3:
            bias_lbl, a_lbl, b_lbl = input_names[0], input_names[1], input_names[2]
        else:
            a_lbl, b_lbl = input_names[0], input_names[1]
            bias_lbl = input_names[2] if len(input_names) >= 3 else "bias"
    else:
        a_lbl = "im2col(x)" if im2col else "A"
        b_lbl = "W" if im2col else "B"
        bias_lbl = "bias"

    per_split_budget = max(4, max_leaves // max(1, split_k)) if max_leaves > 0 else 0

    def build_split_chain(lo: int, hi: int, padded: bool, split_idx: int) -> TreeNode:
        ks = list(range(lo, hi))
        base = TreeNode("+0.0", kind="zero", meta={"split": split_idx})

        def step(k: int, acc: TreeNode) -> TreeNode:
            return TreeNode(
                "fma",
                kind="fma",
                children=[
                    TreeNode(f"{a_lbl}[{k}]", kind="leaf", meta={"k": k}),
                    TreeNode(f"{b_lbl}[{k}]", kind="leaf", meta={"k": k}),
                    acc,
                ],
                meta={"k": k, "split": split_idx},
            )

        node = _build_chain_node(ks, step, base, max_leaves=per_split_budget, ellipsis_unit="fma steps")
        if padded:
            node = TreeNode(
                "fma",
                kind="fma",
                children=[TreeNode("+0.0", kind="zero"), TreeNode("+0.0", kind="zero"), node],
                meta={"masked_tail": True},
            )
        return node

    if split_k <= 1 and ranges:
        lo, hi, padded = ranges[0]
        expr = build_split_chain(lo, hi, padded, 0)
    elif split_k > 1 and ranges:
        partials = [build_split_chain(lo, hi, padded, s) for s, (lo, hi, padded) in enumerate(ranges)]
        ct: Optional[SumTree] = spec.get("combine_tree")
        if isinstance(ct, SumTree) and ct.children:
            nodes_by_id: List[TreeNode] = list(partials) + [
                TreeNode("+0.0", kind="zero") for _ in range(ct.n_zero)
            ]
            for lhs, rhs in ct.children:
                nodes_by_id.append(TreeNode("+", kind="add", children=[nodes_by_id[lhs], nodes_by_id[rhs]]))
            expr = nodes_by_id[-1]
            if spec.get("combine_zero_init"):
                expr = TreeNode("+", kind="add", children=[TreeNode("+0.0", kind="zero"), expr])
        else:
            expr = TreeNode("+", kind="add", children=partials)
    else:
        expr = TreeNode("+0.0", kind="zero")

    if bias:
        expr = TreeNode("+", kind="add", children=[expr, TreeNode(bias_lbl, kind="leaf")])

    return TreeNode(output_label, kind="output", children=[expr], meta=dict(spec))


def _dict_to_tree_node(d: Dict[str, Any]) -> TreeNode:
    return TreeNode(
        label=str(d.get("label", "")),
        kind=str(d.get("kind", "op")),
        children=[_dict_to_tree_node(c) for c in (d.get("children") or ())],
        meta={k: v for k, v in d.items() if k not in ("label", "kind", "children")},
    )


def _parse_batch_norm_formula(formula: str, input_names: Optional[List[str]] = None) -> TreeNode:
    """Parse one of `batch_norm_candidates()` descriptions into a pure math expression tree."""
    x_name = input_names[0] if input_names and len(input_names) >= 1 else "x"
    w_name = input_names[1] if input_names and len(input_names) >= 2 else "weight"
    b_name = input_names[2] if input_names and len(input_names) >= 3 else "bias"
    m_name = input_names[3] if input_names and len(input_names) >= 4 else "running_mean"

    expr = formula.split(", alpha =")[0].strip()

    x = lambda: TreeNode(x_name, kind="leaf")
    m = lambda: TreeNode(m_name, kind="leaf")
    neg_m = lambda: TreeNode("-", kind="op", children=[m()])
    w = lambda: TreeNode(w_name, kind="leaf")
    b = lambda: TreeNode(b_name, kind="leaf")
    s = lambda: TreeNode("invstd", kind="const")
    sub_xm = lambda: TreeNode("-", kind="add", children=[x(), m()])
    alpha = lambda: TreeNode("*", kind="mul", children=[s(), w()])

    known = {
        "fma(fl(fl(x - mean) * w), invstd, b)": lambda: TreeNode(
            "fma", kind="fma",
            children=[TreeNode("*", kind="mul", children=[sub_xm(), w()]), s(), b()],
        ),
        "fma(x, alpha, fma(-mean, alpha, b))": lambda: TreeNode(
            "fma", kind="fma",
            children=[x(), alpha(), TreeNode("fma", kind="fma", children=[neg_m(), alpha(), b()])],
        ),
        "fma(x, alpha, fl(b - fl(mean * alpha)))": lambda: TreeNode(
            "fma", kind="fma",
            children=[x(), alpha(), TreeNode("-", kind="add",
                                             children=[b(), TreeNode("*", kind="mul", children=[m(), alpha()])])],
        ),
        "fl(fl(x * alpha) + fl(b - fl(mean * alpha)))": lambda: TreeNode(
            "+", kind="add",
            children=[
                TreeNode("*", kind="mul", children=[x(), alpha()]),
                TreeNode("-", kind="add", children=[b(), TreeNode("*", kind="mul", children=[m(), alpha()])]),
            ],
        ),
        "fl(fl(x * alpha) + fma(-mean, alpha, b))": lambda: TreeNode(
            "+", kind="add",
            children=[
                TreeNode("*", kind="mul", children=[x(), alpha()]),
                TreeNode("fma", kind="fma", children=[neg_m(), alpha(), b()]),
            ],
        ),
        "fl(fl(fl(fl(x - mean) * w) * invstd) + b)": lambda: TreeNode(
            "+", kind="add",
            children=[TreeNode("*", kind="mul",
                               children=[TreeNode("*", kind="mul", children=[sub_xm(), w()]), s()]), b()],
        ),
        "fma(fl(fl(x - mean) * invstd), w, b)": lambda: TreeNode(
            "fma", kind="fma",
            children=[TreeNode("*", kind="mul", children=[sub_xm(), s()]), w(), b()],
        ),
        "fl(fl(fl(fl(x - mean) * invstd) * w) + b)": lambda: TreeNode(
            "+", kind="add",
            children=[TreeNode("*", kind="mul",
                               children=[TreeNode("*", kind="mul", children=[sub_xm(), s()]), w()]), b()],
        ),
        "fma(fl(x - mean), fl(invstd * w), b)": lambda: TreeNode(
            "fma", kind="fma",
            children=[sub_xm(), alpha(), b()],
        ),
        "fl(fl(fl(x - mean) * fl(invstd * w)) + b)": lambda: TreeNode(
            "+", kind="add",
            children=[TreeNode("*", kind="mul", children=[sub_xm(), alpha()]), b()],
        ),
    }
    if expr in known:
        return known[expr]()
    return TreeNode(formula, kind="op", children=[x(), alpha()])


def _eager_to_node(
    spec: Dict[str, Any],
    *,
    output_label: str,
    input_names: Optional[List[str]] = None,
    max_leaves: int = 16,
) -> TreeNode:
    kind = spec.get("kind")
    in_name = input_names[0] if input_names else "x"

    if kind == "clamp":
        lo, hi = spec.get("lo"), spec.get("hi")
        cur = TreeNode(in_name, kind="leaf")
        if lo is not None:
            cur = TreeNode("max", kind="op", children=[cur, TreeNode(f"{lo:g}", kind="const")])
        if hi is not None:
            cur = TreeNode("min", kind="op", children=[cur, TreeNode(f"{hi:g}", kind="const")])
        return TreeNode(output_label, kind="output", children=[cur], meta=dict(spec))

    if kind == "max_pool":
        kh, kw = spec.get("kernel_size", [1, 1])
        coords = [(i, j) for i in range(kh) for j in range(kw)]
        base = TreeNode("-inf", kind="const")

        def step(coord: Tuple[int, int], acc: TreeNode) -> TreeNode:
            i, j = coord
            return TreeNode(
                "max",
                kind="op",
                children=[TreeNode(f"{in_name}[h+{i}, w+{j}]", kind="leaf"), acc],
            )

        expr = _build_chain_node(coords, step, base, max_leaves=max_leaves, ellipsis_unit="max steps")
        return TreeNode(output_label, kind="output", children=[expr], meta=dict(spec))

    if kind == "batch_norm":
        expr = _parse_batch_norm_formula(spec.get("formula", ""), input_names=input_names)
        return TreeNode(output_label, kind="output", children=[expr], meta=dict(spec))

    return TreeNode(output_label, kind="output", children=[TreeNode(in_name, kind="leaf")])


def kernel_to_tree(
    lop: Any,
    *,
    node_name: str = "",
    input_names: Optional[List[str]] = None,
    output_shape: str = "",
    max_leaves: int = 16,
) -> TreeNode:
    """Convert one `LoweredOp` into a pure mathematical computational tree:

    * **Root node**: output tensor (``kind="output"``)
    * **Internal nodes**: mathematical operations (``fma``, ``+``, ``-``, ``*``, ``/``, ``max``, ...)
    * **Leaf nodes**: input tensor elements and constants
    """
    spec = getattr(lop, "tree", None)
    level = getattr(lop, "level", "")
    kernel_label = getattr(lop, "kernel", "")
    desc = getattr(lop, "description", "")
    base_out = node_name or (spec.get("op", "output") if isinstance(spec, dict) else "output")
    out_label = f"{base_out} ({output_shape})" if output_shape else base_out

    if not isinstance(spec, dict):
        leaves = [TreeNode(n, kind="leaf") for n in (input_names or ["x"])]
        op_node = TreeNode(desc or kernel_label or "op", kind="op", children=leaves)
        return TreeNode(
            out_label,
            kind="output",
            children=[op_node],
            meta={"level": level, "kernel": kernel_label, "description": desc},
        )

    skind = spec.get("kind")
    if skind == "sum_tree":
        trees: List[SumTree] = spec.get("trees") or []
        in_lbl = input_names[0] if input_names else "x"
        if len(trees) == 1:
            root = sum_tree_to_node(
                trees[0],
                leaf_prefix=in_lbl,
                output_label=out_label,
                fused=None,
                zero_init=spec.get("zero_init", False),
                divide_by=spec.get("divide_by"),
                max_leaves=max_leaves,
            )
        else:
            branches = []
            for idx, t in enumerate(trees):
                st = sum_tree_to_node(
                    t,
                    leaf_prefix=in_lbl,
                    fused=None,
                    zero_init=spec.get("zero_init", False),
                    divide_by=spec.get("divide_by"),
                    max_leaves=max_leaves,
                )
                branches.append(TreeNode(f"where(pos_class=={idx})", kind="op", children=[st]))
            root = TreeNode(out_label, kind="output", children=branches)
        root.meta.update({"level": level, "kernel": kernel_label, "description": desc, "kind": skind})
        return root

    if skind in ("dot_tree", "conv_dot_tree"):
        t: SumTree = spec["tree"]
        op = spec.get("op", "linear")
        if input_names and len(input_names) >= 2:
            if op == "addmm" and len(input_names) >= 3:
                bias_lbl, a_lbl, b_lbl = input_names[0], input_names[1], input_names[2]
            else:
                a_lbl, b_lbl = input_names[0], input_names[1]
                bias_lbl = input_names[2] if len(input_names) >= 3 else "bias"
        else:
            a_lbl = "im2col(x)" if skind == "conv_dot_tree" else "x"
            b_lbl = "W"
            bias_lbl = "bias"
        root = sum_tree_to_node(
            t,
            a_name=a_lbl,
            b_name=b_lbl,
            bias_name=bias_lbl,
            output_label=out_label,
            fused=spec.get("fused"),
            zero_init=spec.get("zero_init"),
            zero_root=bool(spec.get("zero_root", False)),
            bias=bool(spec.get("bias", False)),
            max_leaves=max_leaves,
        )
        root.meta.update({"level": level, "kernel": kernel_label, "description": desc, "kind": skind})
        return root

    if skind == "dsl_gemm":
        root = _dsl_gemm_to_node(spec, output_label=out_label, input_names=input_names, max_leaves=max_leaves)
        root.meta.update({"level": level, "kernel": kernel_label, "description": desc})
        return root

    if skind == "tir_tree":
        from .tir_lowering import build_tir_expr_tree
        func = spec.get("func")
        model_obj = spec.get("model_obj")
        n_out = int(spec.get("n_out", 1))
        if func is not None and model_obj is not None:
            d = build_tir_expr_tree(
                func, model_obj, n_out,
                max_leaves=max_leaves,
                input_names=input_names,
                output_name=node_name or spec.get("name"),
            )
            root = _dict_to_tree_node(d)
        else:
            root = TreeNode(out_label, kind="output", children=[])
        root.meta.update({
            "level": level, "kernel": kernel_label, "description": desc,
            "model": spec.get("model", ""), "kind": skind,
        })
        return root

    if skind in ("clamp", "max_pool", "batch_norm"):
        root = _eager_to_node(spec, output_label=out_label, input_names=input_names, max_leaves=max_leaves)
        root.meta.update({"level": level, "kernel": kernel_label, "description": desc})
        return root

    leaves = [TreeNode(n, kind="leaf") for n in (input_names or ["x"])]
    return TreeNode(
        out_label,
        kind="output",
        children=[TreeNode(desc or "op", kind="op", children=leaves)],
        meta={"level": level, "kernel": kernel_label, "description": desc},
    )


def _format_shape(specs: Sequence[tuple]) -> str:
    if not specs:
        return ""
    parts = []
    for sp in specs:
        sh, dt = sp[0], sp[1]
        dts = str(dt).replace("torch.", "")
        parts.append(f"{dts}{list(sh)}")
    return ", ".join(parts)


def _fx_node_inputs(fx_node) -> List[str]:
    seen: List[str] = []

    def walk(v):
        if hasattr(v, "op") and hasattr(v, "name") and hasattr(v, "args"):
            if v.name not in seen:
                seen.append(v.name)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)

    walk(fx_node.args)
    walk(fx_node.kwargs)
    return seen


def program_to_spec(target: Any, *, max_leaves: int = 16) -> Dict[str, Any]:
    """Extract a uniform program DAG + per-kernel mathematical expression trees."""
    from .reconstruction import ReconstructedProgram
    from .tree import ComputationalTree

    rec: Optional[ReconstructedProgram] = None
    ct: Optional[ComputationalTree] = None
    if isinstance(target, ComputationalTree):
        ct = target
        rec = target.reconstructed
    elif isinstance(target, ReconstructedProgram):
        rec = target
    else:
        raise TypeError(f"Expected ComputationalTree or ReconstructedProgram, got {type(target).__name__}")

    nodes: List[Dict[str, Any]] = []
    kernels: Dict[str, TreeNode] = {}

    if rec is not None:
        title = (ct.graph.name if ct is not None and ct.graph.name else "") or rec.report.get("source", "program")
        backend = ct.backend if ct is not None else rec.report.get("source", "pytorch")
        status = "opaque" if (ct is not None and ct.opaque) or rec._preserved else "explicit-primitive"
        opaque_reason = ct.opaque_reason if ct is not None else (
            f"{len(rec._preserved)} preserved opaque kernel(s)" if rec._preserved else ""
        )
        # Map FX node name -> friendly tensor name (e.g. get_attr target name like fc1.weight)
        friendly_name: Dict[str, str] = {}
        for n in rec._gm.graph.nodes:
            if n.op == "get_attr":
                friendly_name[n.name] = str(n.target)
            else:
                friendly_name[n.name] = n.name

        for n in rec._gm.graph.nodes:
            inputs = _fx_node_inputs(n)
            in_labels = [friendly_name.get(i, i) for i in inputs]
            specs = rec._node_specs.get(n.name, [])
            shape_str = _format_shape(specs)
            if n.op == "placeholder":
                nodes.append({
                    "id": n.name, "label": n.name, "role": "input", "kind": "input",
                    "shape": shape_str, "inputs": [], "target": "placeholder", "level": "", "description": "",
                })
            elif n.op == "get_attr":
                nodes.append({
                    "id": n.name, "label": str(n.target), "role": "const", "kind": "const",
                    "shape": shape_str, "inputs": [], "target": str(n.target), "level": "", "description": "",
                })
            elif n.op == "output":
                nodes.append({
                    "id": n.name, "label": "output", "role": "output", "kind": "output",
                    "shape": shape_str, "inputs": inputs, "target": "output", "level": "", "description": "",
                })
            else:
                lop = rec._lowered.get(n.name)
                raw_tgt = rec._functional.get(n.name, rec._targets.get(n.name, n.target))
                tgt = (getattr(raw_tgt, "__name__", None)
                       if callable(raw_tgt) and not str(raw_tgt).startswith("aten.")
                       else str(raw_tgt)) or str(raw_tgt)
                short_tgt = tgt.replace("aten.", "").replace(".default", "").replace(".Tensor", "")
                nd_label = n.name if short_tgt == n.name else f"{n.name}: {short_tgt}"
                if lop is not None:
                    ktree = kernel_to_tree(
                        lop,
                        node_name=n.name,
                        input_names=in_labels,
                        output_shape=shape_str,
                        max_leaves=max_leaves,
                    )
                    kernels[n.name] = ktree
                    nodes.append({
                        "id": n.name, "label": nd_label, "role": "lowered",
                        "kind": "kernel", "shape": shape_str, "inputs": inputs, "target": tgt,
                        "level": lop.level, "kernel": lop.kernel, "description": lop.description,
                    })
                elif str(raw_tgt) in rec._preserved:
                    nodes.append({
                        "id": n.name, "label": f"{nd_label} [opaque]", "role": "opaque",
                        "kind": "opaque", "shape": shape_str, "inputs": inputs, "target": tgt,
                        "level": "opaque", "description": "preserved opaque library kernel",
                    })
                else:
                    nodes.append({
                        "id": n.name, "label": nd_label, "role": "primitive",
                        "kind": "op", "shape": shape_str, "inputs": inputs, "target": tgt,
                        "level": "primitive", "description": f"explicit primitive ({tgt})",
                    })
        return {
            "title": str(title),
            "backend": str(backend),
            "status": status,
            "opaque_reason": opaque_reason,
            "levels": list(rec.report.get("lowering_levels") or []),
            "nodes": nodes,
            "kernels": kernels,
        }

    # Opaque ComputationalTree without ReconstructedProgram: visualize TensorGraph.
    assert ct is not None
    g = ct.graph
    for vid in g.inputs:
        v = g.values.get(vid)
        sh = f"{v.dtype}{list(v.shape)}" if v is not None else ""
        nodes.append({
            "id": vid, "label": (v.name or vid) if v is not None else vid,
            "role": "input", "kind": "input",
            "shape": sh, "inputs": [], "target": "input", "level": "", "description": "",
        })
    val_to_node: Dict[str, str] = {vid: vid for vid in g.inputs}
    for nid, gnode in g.nodes.items():
        primary_out = gnode.outputs[0] if gnode.outputs else nid
        v = g.values.get(primary_out)
        sh = f"{v.dtype}{list(v.shape)}" if v is not None else ""
        in_ids: List[str] = []
        for iv in gnode.inputs:
            if iv is None:
                continue
            iv_obj = g.values.get(iv)
            if iv_obj is not None and iv_obj.kind == "const":
                continue
            src_id = val_to_node.get(iv, iv)
            if src_id not in in_ids:
                in_ids.append(src_id)
        for ov in gnode.outputs:
            val_to_node[ov] = nid
        nodes.append({
            "id": nid,
            "label": f"{nid}: {gnode.op} [opaque]",
            "role": "opaque",
            "kind": "opaque",
            "shape": sh,
            "inputs": in_ids,
            "target": gnode.op,
            "level": "opaque",
            "description": ct.opaque_reason or "opaque backend operator",
        })
    out_inputs = [val_to_node.get(ov, ov) for ov in g.outputs]
    nodes.append({
        "id": "__output__",
        "label": "output",
        "role": "output",
        "kind": "output",
        "shape": "",
        "inputs": out_inputs,
        "target": "output",
        "level": "",
        "description": "",
    })
    return {
        "title": g.name or ct.backend,
        "backend": ct.backend,
        "status": "opaque",
        "opaque_reason": ct.opaque_reason,
        "levels": [],
        "nodes": nodes,
        "kernels": {},
    }


def _resolve_target(target: Any, *, kernel: Optional[str] = None, max_leaves: int = 16):
    """Return `(mode, payload)` where mode is `'tree'` (TreeNode) or `'program'` (program_spec dict)."""
    from .lowering import LoweredOp
    if isinstance(target, TreeNode):
        return "tree", target
    if isinstance(target, SumTree):
        return "tree", sum_tree_to_node(target, output_label="output", max_leaves=max_leaves)
    if isinstance(target, LoweredOp):
        return "tree", kernel_to_tree(target, node_name=kernel or "", max_leaves=max_leaves)
    spec = program_to_spec(target, max_leaves=max_leaves)
    if kernel is not None:
        if kernel not in spec["kernels"]:
            avail = sorted(spec["kernels"].keys())
            raise KeyError(f"Kernel {kernel!r} not found in lowered kernels (available: {avail})")
        return "tree", spec["kernels"][kernel]
    return "program", spec


# --------------------------------------------------------------------------------------------
# 1. Terminal / Unicode ASCII-art renderer
# --------------------------------------------------------------------------------------------

def _render_tree_lines(node: TreeNode, prefix: str = "", is_last: bool = True, is_root: bool = True) -> List[str]:
    connector = "" if is_root else ("└── " if is_last else "├── ")
    if is_root and node.kind == "output":
        line = f"[OUT] {node.label}"
    elif node.kind == "fma":
        line = f"{prefix}{connector}fma" if node.label == "fma" else f"{prefix}{connector}{node.label}"
    else:
        line = f"{prefix}{connector}{node.label}"
    lines = [line]
    child_prefix = "" if is_root else (prefix + ("    " if is_last else "│   "))
    for i, ch in enumerate(node.children):
        lines.extend(_render_tree_lines(ch, child_prefix, i == len(node.children) - 1, is_root=False))
    return lines


def render_text(target: Any, *, kernel: Optional[str] = None, max_leaves: int = 16) -> str:
    """Render a computational tree (root = output tensor, internal = math ops, leaves = input tensors)."""
    mode, payload = _resolve_target(target, kernel=kernel, max_leaves=max_leaves)
    if mode == "tree":
        return "\n".join(_render_tree_lines(payload))

    spec = payload
    lines = [
        f"=== Computational Tree: {spec['title']} (backend={spec['backend']}, status={spec['status']}) ===",
    ]
    if spec.get("opaque_reason"):
        lines.append(f"  Note: {spec['opaque_reason']}")
    if spec.get("levels"):
        lines.append(f"  Evidence levels: {', '.join(spec['levels'])}")
    lines.append("")
    lines.append("Program Graph (inputs -> operations -> output):")
    for nd in spec["nodes"]:
        if nd["role"] == "const":
            continue
        sh = f" -> {nd['shape']}" if nd["shape"] else ""
        ins = f"  <- ({', '.join(nd['inputs'])})" if nd["inputs"] else ""
        badge = f"[{nd['level'] or nd['role']}]"
        lines.append(f"  {badge:<11} {nd['label']}{sh}{ins}")

    if spec["kernels"]:
        lines.append("")
        lines.append(f"Per-Kernel Computational Trees ({len(spec['kernels'])}) [Root=output tensor, Internal=math ops, Leaves=input tensors]:")
        for kname, ktree in spec["kernels"].items():
            lvl = ktree.meta.get("level", "")
            hdr = f"--- {kname} [{lvl}] ---" if lvl else f"--- {kname} ---"
            lines.append("")
            lines.append(hdr)
            lines.extend(_render_tree_lines(ktree))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# 2. Mermaid renderer (Bottom-to-Top dataflow: input leaves -> math ops -> output root)
# --------------------------------------------------------------------------------------------

def _m_esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', "'").replace("\n", " ")


def _m_id(raw: str, prefix: str = "n") -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", raw)
    return f"{prefix}_{clean}"


def _emit_mermaid_tree(
    node: TreeNode,
    lines: List[str],
    counter: List[int],
    prefix: str = "t",
    dataflow_up: bool = True,
) -> str:
    nid = f"{prefix}{counter[0]}"
    counter[0] += 1
    lbl = _m_esc(node.label)
    cls = node.kind if node.kind in KIND_STYLE else "op"
    if cls in ("leaf", "zero", "const", "output", "input"):
        lines.append(f'    {nid}(["{lbl}"]):::{cls}')
    elif cls in ("fma", "add", "mul", "div", "op"):
        lines.append(f'    {nid}(("{lbl}")):::{cls}')
    elif cls == "ellipsis":
        lines.append(f'    {nid}{{"{lbl}"}}:::{cls}')
    else:
        lines.append(f'    {nid}["{lbl}"]:::{cls}')
    for ch in node.children:
        cid = _emit_mermaid_tree(ch, lines, counter, prefix, dataflow_up=dataflow_up)
        if dataflow_up:
            # Dataflow direction: input leaves -> math ops -> output root
            lines.append(f"    {cid} --> {nid}")
        else:
            lines.append(f"    {nid} --> {cid}")
    return nid


def _mermaid_classdefs() -> List[str]:
    out = []
    for k, st in KIND_STYLE.items():
        out.append(f"    classDef {k} fill:{st['fill']},stroke:{st['stroke']},color:{st['text']},stroke-width:1.5px;")
    return out


def to_mermaid(
    target: Any,
    *,
    kernel: Optional[str] = None,
    max_leaves: int = 16,
    direction: str = "BT",
    include_kernels: bool = True,
) -> str:
    """Render a computational tree or program graph as a Mermaid ``flowchart``.

    Defaults to ``direction="BT"`` (Bottom-to-Top): input tensor leaves sit at the bottom,
    mathematical operations in the middle, and the output tensor root at the top, with arrows
    pointing in the direction of data flow (inputs -> math ops -> output).
    """
    mode, payload = _resolve_target(target, kernel=kernel, max_leaves=max_leaves)
    lines = [f"flowchart {direction}"]
    counter = [0]
    dataflow_up = direction.upper() in ("BT", "RL")
    if mode == "tree":
        _emit_mermaid_tree(payload, lines, counter, prefix="t", dataflow_up=dataflow_up)
        lines.extend(_mermaid_classdefs())
        return "\n".join(lines)

    spec = payload
    visible = [nd for nd in spec["nodes"] if nd["role"] != "const"]
    visible_ids = {nd["id"] for nd in visible}
    lines.append(f'    subgraph prog["{_m_esc(spec["title"])} ({_m_esc(spec["backend"])})"]')
    for nd in visible:
        mid = _m_id(nd["id"], "p")
        sh = f" ({nd['shape']})" if nd["shape"] else ""
        lvl = f" [{nd['level']}]" if nd["level"] and nd["role"] == "lowered" else ""
        lbl = _m_esc(f"{nd['label']}{lvl}{sh}")
        cls = nd["kind"] if nd["kind"] in KIND_STYLE else "op"
        if cls in ("input", "output"):
            lines.append(f'        {mid}(["{lbl}"]):::{cls}')
        else:
            lines.append(f'        {mid}["{lbl}"]:::{cls}')
    for nd in visible:
        dst = _m_id(nd["id"], "p")
        for src in nd["inputs"]:
            if src in visible_ids:
                lines.append(f"        {_m_id(src, 'p')} --> {dst}")
    lines.append("    end")

    if include_kernels and spec["kernels"]:
        for kidx, (kname, ktree) in enumerate(spec["kernels"].items()):
            sg_id = _m_id(kname, f"k{kidx}")
            lines.append(f'    subgraph {sg_id}["Kernel: {_m_esc(kname)}"]')
            root_id = _emit_mermaid_tree(ktree, lines, counter, prefix=f"k{kidx}_", dataflow_up=dataflow_up)
            lines.append("    end")
            if kname in visible_ids:
                lines.append(f"    {_m_id(kname, 'p')} -.-> {root_id}")

    lines.extend(_mermaid_classdefs())
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# 3. Graphviz DOT renderer (rankdir=BT: input leaves at bottom -> math ops -> output root at top)
# --------------------------------------------------------------------------------------------

def _dot_esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _emit_dot_tree(node: TreeNode, lines: List[str], counter: List[int], prefix: str = "t", indent: str = "  ") -> str:
    nid = f"{prefix}{counter[0]}"
    counter[0] += 1
    st = KIND_STYLE.get(node.kind, KIND_STYLE["op"])
    if node.kind in ("fma", "add", "mul", "div", "op"):
        shape = "circle" if len(node.label) <= 3 else "ellipse"
    elif node.kind == "ellipsis":
        shape = "note"
    else:
        shape = "box"
    style = "filled,dashed" if node.kind == "ellipsis" else "filled,rounded"
    lines.append(
        f'{indent}{nid} [label="{_dot_esc(node.label)}", shape={shape}, style="{style}", '
        f'fillcolor="{st["fill"]}", color="{st["stroke"]}", fontcolor="{st["text"]}"];'
    )
    for ch in node.children:
        cid = _emit_dot_tree(ch, lines, counter, prefix, indent)
        # Dataflow edge: child (input/operand) -> parent (math op / output)
        lines.append(f"{indent}{cid} -> {nid};")
    return nid


def to_dot(
    target: Any,
    *,
    kernel: Optional[str] = None,
    max_leaves: int = 16,
    include_kernels: bool = True,
) -> str:
    """Render a computational tree or program graph as Graphviz DOT (``rankdir=BT``)."""
    mode, payload = _resolve_target(target, kernel=kernel, max_leaves=max_leaves)
    lines = [
        "digraph ComputationalTree {",
        '  rankdir=BT;',
        '  graph [fontname="Helvetica", fontsize=11, labelloc=t];',
        '  node  [fontname="Helvetica", fontsize=10];',
        '  edge  [color="#64748B", arrowsize=0.7];',
    ]
    counter = [0]
    if mode == "tree":
        _emit_dot_tree(payload, lines, counter, prefix="t")
        lines.append("}")
        return "\n".join(lines)

    spec = payload
    lines.append(f'  label="{_dot_esc(spec["title"])} ({_dot_esc(spec["backend"])} — {_dot_esc(spec["status"])})";')
    visible = [nd for nd in spec["nodes"] if nd["role"] != "const"]
    visible_ids = {nd["id"] for nd in visible}

    lines.append('  subgraph cluster_program {')
    lines.append('    label="Program Graph"; style="rounded,filled"; fillcolor="#FAFAFA"; color="#CBD5E1";')
    for nd in visible:
        did = _m_id(nd["id"], "p")
        st = KIND_STYLE.get(nd["kind"], KIND_STYLE["op"])
        sh = f"\\n{nd['shape']}" if nd["shape"] else ""
        lvl = f" [{nd['level']}]" if nd["level"] and nd["role"] == "lowered" else ""
        lbl = f"{_dot_esc(nd['label'])}{_dot_esc(lvl)}{sh}"
        shape = "box"
        lines.append(
            f'    {did} [label="{lbl}", shape={shape}, style="filled,rounded", '
            f'fillcolor="{st["fill"]}", color="{st["stroke"]}", fontcolor="{st["text"]}"];'
        )
    for nd in visible:
        dst = _m_id(nd["id"], "p")
        for src in nd["inputs"]:
            if src in visible_ids:
                lines.append(f"    {_m_id(src, 'p')} -> {dst};")
    lines.append("  }")

    if include_kernels and spec["kernels"]:
        for kidx, (kname, ktree) in enumerate(spec["kernels"].items()):
            lines.append(f'  subgraph cluster_k{kidx} {{')
            lines.append(f'    label="Kernel: {_dot_esc(kname)}"; style="rounded,filled"; fillcolor="#FFFFFF"; color="#94A3B8";')
            root_id = _emit_dot_tree(ktree, lines, counter, prefix=f"k{kidx}_", indent="    ")
            lines.append("  }")
            if kname in visible_ids:
                lines.append(f'  {_m_id(kname, "p")} -> {root_id} [style=dashed, color="#15803D"];')

    lines.append("}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# 4. Self-contained Interactive HTML5 + SVG renderer
# --------------------------------------------------------------------------------------------

def _layout_tree_svg(root: TreeNode) -> str:
    """Tidy SVG tree layout: output root at top, math ops in middle, input tensor leaves at bottom,
    with upward dataflow arrowheads from leaves -> math ops -> output root."""
    node_w = 176
    node_h = 44
    h_gap = 20
    v_gap = 56
    pad = 24

    positions: Dict[int, Tuple[float, float]] = {}
    nodes_flat: List[Tuple[int, TreeNode]] = []
    edges: List[Tuple[int, int]] = []
    leaf_cursor = [0]

    def assign(node: TreeNode, depth: int) -> Tuple[int, float]:
        idx = len(nodes_flat)
        nodes_flat.append((idx, node))
        y = pad + depth * (node_h + v_gap)
        if not node.children:
            x = pad + leaf_cursor[0] * (node_w + h_gap)
            leaf_cursor[0] += 1
            positions[idx] = (x, y)
            return idx, x
        child_xs = []
        for ch in node.children:
            cidx, cx = assign(ch, depth + 1)
            edges.append((cidx, idx))   # dataflow: child -> parent
            child_xs.append(cx)
        x = (child_xs[0] + child_xs[-1]) / 2.0
        positions[idx] = (x, y)
        return idx, x

    assign(root, 0)
    max_x = max((x for x, _ in positions.values()), default=0) + node_w + pad
    max_y = max((y for _, y in positions.values()), default=0) + node_h + pad

    svg_parts = [
        f'<svg class="tree-svg" viewBox="0 0 {max_x:.0f} {max_y:.0f}" '
        f'width="{max_x:.0f}" height="{max_y:.0f}" xmlns="http://www.w3.org/2000/svg">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B"/></marker></defs>',
    ]
    # Dataflow edges: child (bottom) -> parent (top)
    for src_id, dst_id in edges:
        sx, sy = positions[src_id]
        dx, dy = positions[dst_id]
        x1, y1 = sx + node_w / 2.0, sy
        x2, y2 = dx + node_w / 2.0, dy + node_h + 2
        my = (y1 + y2) / 2.0
        svg_parts.append(
            f'<path d="M {x1:.1f} {y1:.1f} C {x1:.1f} {my:.1f}, {x2:.1f} {my:.1f}, {x2:.1f} {y2:.1f}" '
            f'fill="none" stroke="#64748B" stroke-width="1.5" marker-end="url(#arr)"/>'
        )
    # Nodes
    for idx, node in nodes_flat:
        x, y = positions[idx]
        st = KIND_STYLE.get(node.kind, KIND_STYLE["op"])
        dash = ' stroke-dasharray="5,3"' if node.kind == "ellipsis" else ""
        is_op = node.kind in ("fma", "add", "mul", "div", "op")
        rx = "22" if is_op else "8"
        disp = node.label if len(node.label) <= 24 else node.label[:21] + "..."
        tip = _html.escape(node.label)
        badge = _html.escape(st["badge"])
        svg_parts.append(
            f'<g class="t-node" transform="translate({x:.1f},{y:.1f})">'
            f'<title>{tip}</title>'
            f'<rect width="{node_w}" height="{node_h}" rx="{rx}" ry="{rx}" '
            f'fill="{st["fill"]}" stroke="{st["stroke"]}" stroke-width="1.6"{dash}/>'
            f'<text x="10" y="14" font-size="8.5" font-weight="700" fill="{st["stroke"]}">{badge}</text>'
            f'<text x="{node_w / 2:.1f}" y="31" text-anchor="middle" font-size="12" '
            f'font-weight="600" fill="{st["text"]}">{_html.escape(disp)}</text>'
            f'</g>'
        )
    svg_parts.append("</svg>")
    return "\n".join(svg_parts)


def _layout_program_dag_svg(nodes: List[Dict[str, Any]]) -> str:
    """Layered bottom-to-top SVG layout for the program DAG (inputs at bottom -> output at top)."""
    visible = [nd for nd in nodes if nd["role"] != "const"]
    if not visible:
        return ""
    layer: Dict[str, int] = {}
    for nd in visible:
        ins = [layer[i] for i in nd["inputs"] if i in layer]
        layer[nd["id"]] = (max(ins) + 1) if ins else 0
    max_layer = max(layer.values(), default=0)

    buckets: Dict[int, List[Dict[str, Any]]] = {}
    for nd in visible:
        # Invert y-layer so output (max_layer) is at top (row 0) and inputs (0) at bottom.
        buckets.setdefault(max_layer - layer[nd["id"]], []).append(nd)

    node_w, node_h = 210, 50
    h_gap, v_gap, pad = 26, 48, 24
    max_cols = max((len(b) for b in buckets.values()), default=1)
    total_w = max_cols * node_w + (max_cols - 1) * h_gap + 2 * pad
    total_h = len(buckets) * node_h + max(0, len(buckets) - 1) * v_gap + 2 * pad

    pos: Dict[str, Tuple[float, float]] = {}
    for row_idx, row in sorted(buckets.items()):
        row_w = len(row) * node_w + (len(row) - 1) * h_gap
        start_x = (total_w - row_w) / 2.0
        y = pad + row_idx * (node_h + v_gap)
        for j, nd in enumerate(row):
            pos[nd["id"]] = (start_x + j * (node_w + h_gap), y)

    parts = [
        f'<svg class="dag-svg" viewBox="0 0 {total_w:.0f} {total_h:.0f}" '
        f'width="{total_w:.0f}" height="{total_h:.0f}" xmlns="http://www.w3.org/2000/svg">',
        '<defs><marker id="darr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B"/></marker></defs>',
    ]
    for nd in visible:
        dx, dy = pos[nd["id"]]
        for src in nd["inputs"]:
            if src in pos:
                sx, sy = pos[src]
                x1, y1 = sx + node_w / 2.0, sy
                x2, y2 = dx + node_w / 2.0, dy + node_h + 2
                my = (y1 + y2) / 2.0
                parts.append(
                    f'<path d="M {x1:.1f} {y1:.1f} C {x1:.1f} {my:.1f}, {x2:.1f} {my:.1f}, {x2:.1f} {y2:.1f}" '
                    f'fill="none" stroke="#64748B" stroke-width="1.6" marker-end="url(#darr)"/>'
                )
    for nd in visible:
        x, y = pos[nd["id"]]
        st = KIND_STYLE.get(nd["kind"], KIND_STYLE["op"])
        lbl = nd["label"] if len(nd["label"]) <= 28 else nd["label"][:25] + "..."
        sub = nd["shape"] or nd["level"] or nd["role"]
        if len(sub) > 30:
            sub = sub[:27] + "..."
        onclick = f' onclick="focusKernel(\'{_html.escape(nd["id"])}\')" style="cursor:pointer"' if nd["role"] == "lowered" else ""
        tip = _html.escape(f"{nd['label']} ({nd['shape']})\n{nd.get('description', '')}")
        parts.append(
            f'<g class="dag-node" transform="translate({x:.1f},{y:.1f})"{onclick}>'
            f'<title>{tip}</title>'
            f'<rect width="{node_w}" height="{node_h}" rx="10" ry="10" '
            f'fill="{st["fill"]}" stroke="{st["stroke"]}" stroke-width="1.8"/>'
            f'<text x="{node_w / 2:.1f}" y="22" text-anchor="middle" font-size="12" '
            f'font-weight="700" fill="{st["text"]}">{_html.escape(lbl)}</text>'
            f'<text x="{node_w / 2:.1f}" y="38" text-anchor="middle" font-size="10" '
            f'fill="{st["stroke"]}">{_html.escape(sub)}</text>'
            f'</g>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def to_html(
    target: Any,
    *,
    kernel: Optional[str] = None,
    max_leaves: int = 16,
    title: Optional[str] = None,
) -> str:
    """Render a self-contained interactive HTML5 + inline SVG viewer."""
    mode, payload = _resolve_target(target, kernel=kernel, max_leaves=max_leaves)

    legend_items = []
    for k in ("output", "fma", "add", "mul", "div", "op", "leaf", "const", "opaque", "ellipsis"):
        st = KIND_STYLE[k]
        legend_items.append(
            f'<span class="leg" style="background:{st["fill"]};border-color:{st["stroke"]};color:{st["text"]}">'
            f'{st["badge"]}</span>'
        )
    legend_html = "\n".join(legend_items)

    sections = []
    if mode == "tree":
        page_title = title or f"Computational Tree — {payload.label}"
        header_meta = f"Root: output tensor &middot; Leaves: input tensors &middot; Nodes: {payload.count_nodes()} &middot; Depth: {payload.max_depth()}"
        svg = _layout_tree_svg(payload)
        ascii_txt = _html.escape("\n".join(_render_tree_lines(payload)))
        sections.append(
            f'<section class="card">'
            f'<div class="card-head"><h2>{_html.escape(payload.label)}</h2>'
            f'<div class="controls"><button onclick="zoomCard(this,1.2)">+</button>'
            f'<button onclick="zoomCard(this,0.8)">-</button>'
            f'<button onclick="resetZoom(this)">Reset</button></div></div>'
            f'<div class="svg-wrap" data-scale="1">{svg}</div>'
            f'<details><summary>Text tree</summary><pre>{ascii_txt}</pre></details>'
            f'</section>'
        )
    else:
        spec = payload
        page_title = title or f"Computational Tree — {spec['title']}"
        status_cls = "badge-ok" if spec["status"] == "explicit-primitive" else "badge-warn"
        levels_str = ", ".join(spec["levels"]) if spec["levels"] else "none"
        header_meta = (
            f'Backend: <b>{_html.escape(spec["backend"])}</b> &middot; '
            f'Status: <span class="badge {status_cls}">{_html.escape(spec["status"])}</span> &middot; '
            f'Evidence: <b>{_html.escape(levels_str)}</b> &middot; '
            f'Lowered kernels: <b>{len(spec["kernels"])}</b>'
        )
        if spec.get("opaque_reason"):
            header_meta += f'<div class="warn-box">{_html.escape(spec["opaque_reason"])}</div>'
        dag_svg = _layout_program_dag_svg(spec["nodes"])
        sections.append(
            f'<section class="card">'
            f'<div class="card-head"><h2>Program Graph (inputs at bottom &rarr; output at top; click a kernel to inspect its tree)</h2>'
            f'<div class="controls"><button onclick="zoomCard(this,1.2)">+</button>'
            f'<button onclick="zoomCard(this,0.8)">-</button>'
            f'<button onclick="resetZoom(this)">Reset</button></div></div>'
            f'<div class="svg-wrap" data-scale="1">{dag_svg}</div>'
            f'</section>'
        )
        for kname, ktree in spec["kernels"].items():
            svg = _layout_tree_svg(ktree)
            ascii_txt = _html.escape("\n".join(_render_tree_lines(ktree)))
            desc = _html.escape(str(ktree.meta.get("description", "")))
            lvl = _html.escape(str(ktree.meta.get("level", "")))
            sections.append(
                f'<section class="card kernel-card" id="kernel-{_html.escape(kname)}">'
                f'<div class="card-head"><div><h2>Kernel: {_html.escape(kname)} '
                f'<span class="badge badge-ok">{lvl}</span></h2>'
                f'<div class="sub">{desc}</div></div>'
                f'<div class="controls"><button onclick="zoomCard(this,1.2)">+</button>'
                f'<button onclick="zoomCard(this,0.8)">-</button>'
                f'<button onclick="resetZoom(this)">Reset</button></div></div>'
                f'<div class="svg-wrap" data-scale="1">{svg}</div>'
                f'<details><summary>Text tree ({ktree.count_nodes()} nodes, depth {ktree.max_depth()})</summary>'
                f'<pre>{ascii_txt}</pre></details>'
                f'</section>'
            )

    body_html = "\n".join(sections)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{_html.escape(page_title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         margin: 0; padding: 24px; background: #F8FAFC; color: #0F172A; }}
  header {{ max-width: 1400px; margin: 0 auto 20px auto; }}
  h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  .meta {{ color: #475569; font-size: 13.5px; margin-bottom: 12px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
  .leg {{ font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; border: 1.5px solid; }}
  .badge {{ font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 6px; }}
  .badge-ok {{ background: #DCFCE7; color: #166534; }}
  .badge-warn {{ background: #FEE2E2; color: #991B1B; }}
  .warn-box {{ margin-top: 8px; padding: 8px 12px; background: #FEF2F2; border: 1px solid #FECACA;
               border-radius: 8px; color: #991B1B; font-size: 13px; }}
  .card {{ max-width: 1400px; margin: 0 auto 20px auto; background: #FFFFFF;
           border: 1px solid #E2E8F0; border-radius: 12px; padding: 16px 20px;
           box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .card.flash {{ box-shadow: 0 0 0 3px #22C55E; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 10px; }}
  .card-head h2 {{ margin: 0; font-size: 16px; }}
  .sub {{ font-size: 12.5px; color: #64748B; margin-top: 4px; }}
  .controls button {{ border: 1px solid #CBD5E1; background: #F8FAFC; border-radius: 6px;
                      padding: 4px 10px; margin-left: 4px; cursor: pointer; font-weight: 600; }}
  .controls button:hover {{ background: #E2E8F0; }}
  .svg-wrap {{ overflow: auto; border: 1px solid #F1F5F9; border-radius: 8px; background: #FFFFFF;
               padding: 8px; max-height: 640px; }}
  .svg-wrap svg {{ transform-origin: 0 0; transition: transform 0.12s ease; display: block; }}
  details {{ margin-top: 10px; }}
  summary {{ cursor: pointer; font-size: 12.5px; color: #475569; font-weight: 600; }}
  pre {{ background: #0F172A; color: #E2E8F0; padding: 12px; border-radius: 8px;
         overflow: auto; font-size: 12px; line-height: 1.45; }}
</style>
</head>
<body>
<header>
  <h1>{_html.escape(page_title)}</h1>
  <div class="meta">{header_meta}</div>
  <div class="legend">{legend_html}</div>
</header>
{body_html}
<script>
function zoomCard(btn, factor) {{
  const wrap = btn.closest('.card').querySelector('.svg-wrap');
  const svg = wrap.querySelector('svg');
  const next = Math.max(0.25, Math.min(3.5, parseFloat(wrap.dataset.scale || '1') * factor));
  wrap.dataset.scale = String(next);
  svg.style.transform = 'scale(' + next + ')';
}}
function resetZoom(btn) {{
  const wrap = btn.closest('.card').querySelector('.svg-wrap');
  wrap.dataset.scale = '1';
  wrap.querySelector('svg').style.transform = 'scale(1)';
}}
function focusKernel(name) {{
  const el = document.getElementById('kernel-' + name);
  if (!el) return;
  el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  el.classList.add('flash');
  setTimeout(() => el.classList.remove('flash'), 1200);
}}
</script>
</body>
</html>
"""


def save_html(
    target: Any,
    path: str | os.PathLike,
    *,
    kernel: Optional[str] = None,
    max_leaves: int = 16,
    title: Optional[str] = None,
) -> Path:
    """Write the interactive HTML/SVG computational-tree visualization to `path`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(to_html(target, kernel=kernel, max_leaves=max_leaves, title=title), encoding="utf-8")
    return p


# --------------------------------------------------------------------------------------------
# Unified dispatch
# --------------------------------------------------------------------------------------------

def visualize(
    target: Any,
    *,
    format: str = "text",
    kernel: Optional[str] = None,
    max_leaves: int = 16,
    output_path: Optional[str | os.PathLike] = None,
    **kwargs,
) -> str:
    """Visualize a reconstructed program, `ComputationalTree`, `LoweredOp`, or `SumTree`.

    Parameters
    ----------
    target : ComputationalTree | ReconstructedProgram | LoweredOp | SumTree | TreeNode
        Object to visualize.
    format : {"text", "mermaid", "dot", "html"}
        Output format (default ``"text"``).
    kernel : str, optional
        If set, visualize only the reconstructed computational tree for that FX node name.
    max_leaves : int
        Collapse chains/subtrees larger than this threshold (default 16; ``<= 0`` disables collapse).
    output_path : str | PathLike, optional
        If provided, write the rendered output to this file and also return the string.
    """
    fmt = format.lower().strip()
    if fmt == "text":
        out = render_text(target, kernel=kernel, max_leaves=max_leaves)
    elif fmt == "mermaid":
        out = to_mermaid(target, kernel=kernel, max_leaves=max_leaves, **kwargs)
    elif fmt == "dot":
        out = to_dot(target, kernel=kernel, max_leaves=max_leaves, **kwargs)
    elif fmt == "html":
        out = to_html(target, kernel=kernel, max_leaves=max_leaves, **kwargs)
    else:
        raise ValueError(f"Unsupported visualization format {format!r}; expected one of: text, mermaid, dot, html")
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(out, encoding="utf-8")
    return out
