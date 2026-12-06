"""Unified frontend package for extracting computational graphs and explicit arithmetic trees.

Modules:
- `extract`: source-level `TensorGraph` extraction (`PyTorch`, `TVM`, `Triton`, `TileLang`,
  `ONNX`/`ORT`, `torch.compile`/Inductor).
- `tree`: `ComputationalTree` and `extract_tree()` combining `TensorGraph` extraction with
  explicit arithmetic tree reconstruction and opacity classification.
- `reconstruction`: fail-closed primitive reconstruction (`reconstruct`, `ReconstructionFrontend`).
- `lowering` / `eager_lowering` / `tir_lowering`: kernel-to-primitive lowerings for Triton/TileLang,
  PyTorch eager, and TVM scheduled TIR.
- `primitives`: exact IEEE/FMA arithmetic primitives and `PrimitiveGuard`.
- `viz`: computational-tree visualizers (Unicode text, Mermaid, Graphviz DOT, interactive HTML/SVG).
"""
from .extract import (AotGraphFrontend, ExtractionError, KernelTraceLabels,
                      OnnxFrontend, TorchExportFrontend, aten_name,
                      call_key, check_fidelity, extract_graph)
from .reconstruction import (ExecutionConfig, ExecutionMismatch,
                             ReconstructedProgram, ReconstructionFrontend,
                             UnsupportedReconstruction, reconstruct)
from .tree import ComputationalTree, extract_tree
from .viz import (TreeNode, kernel_to_tree, program_to_spec, render_text,
                  save_html, sum_tree_to_node, to_dot, to_html, to_mermaid,
                  visualize)

__all__ = [
    "AotGraphFrontend",
    "ComputationalTree",
    "ExecutionConfig",
    "ExecutionMismatch",
    "ExtractionError",
    "KernelTraceLabels",
    "OnnxFrontend",
    "ReconstructedProgram",
    "ReconstructionFrontend",
    "TorchExportFrontend",
    "TreeNode",
    "UnsupportedReconstruction",
    "aten_name",
    "call_key",
    "check_fidelity",
    "extract_graph",
    "extract_tree",
    "kernel_to_tree",
    "program_to_spec",
    "reconstruct",
    "render_text",
    "save_html",
    "sum_tree_to_node",
    "to_dot",
    "to_html",
    "to_mermaid",
    "visualize",
]
