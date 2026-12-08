"""DLCLVerifier: differential floating-point verification and computational-tree extraction.

Architecture:
- `dlclv.frontend`: unified frontend package extracting computational graphs (`extract_graph`)
  and explicit arithmetic computational trees (`extract_tree`, `reconstruct`) from PyTorch,
  TVM Relax/TIR, Triton/TileLang DSL kernels, ONNX/ORT, and TorchInductor.
- `dlclv.canonical` / `dlclv.matching`: canonical operator lowering and cross-program unit matching.
- `dlclv.fpmodel` / `dlclv.fprev`: floating-point rounding models and FPRev accumulation-order probes.
- `dlclv.absint` / `dlclv.backsub` / `dlclv.certifier`: sound abstract interpretation, differential
  back-substitution (CROWN + ReluDiff/NeuroDiff + certified L2 spectral norms), and certifier driver.
"""
__version__ = "0.2.0"


def __getattr__(name):
    # Lazy so that `python -m dlclv` and config tests do not import torch or onnx.
    if name in ("wrap_certified", "certify", "CertifiedProgram", "AutoCertificationResult"):
        from . import auto
        return getattr(auto, name)
    if name in ("TensorProgramCertifier", "CertifierConfig", "CertificationResult"):
        from . import certifier
        return getattr(certifier, name)
    if name in ("RuntimeCertifier", "RuntimeCertificationResult", "InstrumentedTVMProgram",
                "instrument_tvm_program", "compute_aux_rho_bound"):
        from . import runtime_cert
        return getattr(runtime_cert, name)
    if name in ("certify_prediction_invariance", "MappedPinnedScalar", "MappedHostBuffer"):
        from . import fast_cert
        return getattr(fast_cert, name)
    if name in ("ComputationalTree", "extract_tree", "extract_graph", "reconstruct", "visualize"):
        from . import frontend
        return getattr(frontend, name)
    raise AttributeError(name)
