"""Compatibility re-export; canonical module is `dlclv.frontend.tir_lowering`."""
from .frontend import tir_lowering as _impl
from .frontend.tir_lowering import *  # noqa: F401, F403


def __getattr__(name):
    return getattr(_impl, name)
