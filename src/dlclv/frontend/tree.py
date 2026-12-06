"""Unified computational-tree extraction from tensor programs.

`extract_tree(program, example_inputs, ...)` is the single frontend entry point that extracts
both:

1. the source-level `TensorGraph` (`tree.graph`) used by canonical lowering, cross-program
   matching, and drift certification (`TensorProgramCertifier`); and
2. the explicit arithmetic computational tree (`tree.reconstructed`, built from `primitives`
   alone) whenever the implementation is inspectable (non-opaque: TVM scheduled TIR, Triton,
   TileLang, pure primitive PyTorch) or when kernel order probing is enabled
   (`probe_kernels=True`).

When a program contains kernels whose arithmetic tree cannot be extracted under the requested
mode (for example, unprobed PyTorch cuDNN/cuBLAS, TorchInductor, or ONNX Runtime), the frontend
records `tree.opaque = True` and `tree.opaque_reason` (or raises `UnsupportedReconstruction`
when `allow_opaque=False`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from ..graph import TensorGraph
from .extract import extract_graph
from .reconstruction import (ExecutionMismatch, ReconstructedProgram,
                             UnsupportedReconstruction, reconstruct)


@dataclass
class ComputationalTree:
    """Extracted computational representation of a tensor program for fixed example shapes."""

    graph: TensorGraph
    backend: str
    reconstructed: Optional[ReconstructedProgram] = None
    opaque: bool = False
    opaque_reason: str = ""
    lowered_kernels: List[Dict[str, Any]] = field(default_factory=list)
    reduction_orders: Dict[str, Any] = field(default_factory=dict)

    @property
    def code(self) -> Optional[str]:
        """Explicit primitive computational-tree code, or None if opaque."""
        return self.reconstructed.code if self.reconstructed is not None else None

    @property
    def report(self) -> Dict[str, Any]:
        """Reconstruction report (empty dict if opaque)."""
        return dict(self.reconstructed.report) if self.reconstructed is not None else {}

    @property
    def kernel_names(self) -> List[str]:
        """Names of reconstructed kernels whose computational trees can be inspected."""
        if self.reconstructed is None:
            return []
        return list(self.reconstructed._lowered.keys())

    def visualize(self, format: str = "text", *, kernel: Optional[str] = None,
                  max_leaves: int = 16, output_path=None, **kwargs) -> str:
        """Render the program graph and reconstructed per-kernel computational trees.

        Supported formats: ``"text"``, ``"mermaid"``, ``"dot"``, ``"html"``.
        """
        from .viz import visualize as _visualize
        return _visualize(self, format=format, kernel=kernel, max_leaves=max_leaves,
                          output_path=output_path, **kwargs)

    def visualize_kernel(self, node_name: str, format: str = "text", *,
                         max_leaves: int = 16, output_path=None, **kwargs) -> str:
        """Render the reconstructed computational tree for one named kernel."""
        return self.visualize(format=format, kernel=node_name, max_leaves=max_leaves,
                              output_path=output_path, **kwargs)

    def summary(self) -> str:
        """One-paragraph human-readable summary of the extracted computational tree."""
        status = "opaque" if self.opaque else "explicit-primitive"
        lines = [
            f"ComputationalTree[{self.graph.name or self.backend}]: "
            f"backend={self.backend}, status={status}, "
            f"graph_nodes={len(self.graph.nodes)}, lowered_kernels={len(self.lowered_kernels)}"
        ]
        if self.opaque and self.opaque_reason:
            lines.append(f"  opaque_reason: {self.opaque_reason}")
        if self.reconstructed is not None:
            rep = self.reconstructed.report
            levels = rep.get("lowering_levels") or []
            preserved = rep.get("preserved_kernels") or []
            if levels:
                lines.append(f"  evidence_levels: {', '.join(levels)}")
            if preserved:
                lines.append(f"  preserved_kernels: {len(preserved)}")
        tir = self.graph.meta.get("tvm_tir_summary")
        if tir:
            lines.append(
                f"  tvm_tir: primfuncs={tir.get('n_primfuncs')}, "
                f"all_serial={tir.get('all_serial_reductions')}, "
                f"no_extern_libs={tir.get('no_extern_libs')}"
            )
        return "\n".join(lines)


def _infer_backend(program, graph: TensorGraph) -> str:
    compiler = getattr(program, "compiler", None)
    if compiler:
        return str(compiler)
    impl = graph.meta.get("impl") or {}
    if impl.get("backend"):
        return str(impl["backend"])
    return str(graph.frontend)


def _collect_lowering_metadata(rec: ReconstructedProgram):
    lowered_info = []
    orders = {}
    for entry in rec.report.get("lowered_kernels") or ():
        node_name = entry["node"]
        ev = dict(entry.get("evidence") or {})
        lop = rec._lowered.get(node_name)
        lowered_info.append({
            "node": node_name,
            "kernel": entry.get("kernel", ""),
            "level": entry.get("level", ""),
            "description": entry.get("arithmetic", ""),
        })
        if lop is not None and getattr(lop, "tree", None) is not None:
            orders[node_name] = lop.tree
        elif "tree" in ev:
            orders[node_name] = ev["tree"]
        elif "tir" in ev:
            orders[node_name] = ev["tir"]
        elif "order" in ev:
            orders[node_name] = ev["order"]
    return lowered_info, orders


def extract_tree(program, example_inputs: Sequence, *, name: str = "", check: bool = True,
                 mode: str = "primitive", probe_kernels: bool = False,
                 allow_opaque: bool = True,
                 extract_primitives: bool = True) -> ComputationalTree:
    """Extract the computational graph and explicit arithmetic tree from `program`.

    Parameters
    ----------
    program : nn.Module | Compiled | TensorGraph | onnx.ModelProto | str
        Original or compiled tensor program.
    example_inputs : Sequence[torch.Tensor]
        Concrete example inputs fixing shapes and dtypes.
    name : str
        Optional label for the extracted graph.
    check : bool
        Run fidelity check comparing extracted graph against `program` (default True).
    mode : {"primitive", "eager-kernel"}
        Reconstruction mode passed to `reconstruct()`.
    probe_kernels : bool
        Enable dynamic FPRev/candidate probing for PyTorch library kernels (default False).
    allow_opaque : bool
        When True (default), opaque programs still return a `ComputationalTree` with
        `graph` populated and `opaque=True`; when False, raise `UnsupportedReconstruction`.
    extract_primitives : bool
        Set False to extract only the source-level `TensorGraph` without running primitive
        reconstruction (marks `opaque=True` unless already a pure graph).
    """
    graph = extract_graph(program, example_inputs, name=name, check=check)
    backend = _infer_backend(program, graph)
    if not extract_primitives or isinstance(program, TensorGraph):
        return ComputationalTree(
            graph=graph, backend=backend, reconstructed=None,
            opaque=not isinstance(program, TensorGraph),
            opaque_reason="" if isinstance(program, TensorGraph) else "primitive extraction skipped",
        )
    try:
        rec = reconstruct(program, example_inputs, mode=mode, probe_kernels=probe_kernels)
    except (UnsupportedReconstruction, ExecutionMismatch, TypeError, NotImplementedError) as exc:
        if not allow_opaque:
            raise
        return ComputationalTree(
            graph=graph, backend=backend, reconstructed=None,
            opaque=True, opaque_reason=str(exc),
        )
    lowered_info, orders = _collect_lowering_metadata(rec)
    preserved = rec.report.get("preserved_kernels") or []
    is_opaque = bool(preserved)
    reason = f"{len(preserved)} preserved opaque kernel(s)" if is_opaque else ""
    return ComputationalTree(
        graph=graph,
        backend=backend,
        reconstructed=rec,
        opaque=is_opaque,
        opaque_reason=reason,
        lowered_kernels=lowered_info,
        reduction_orders=orders,
    )
