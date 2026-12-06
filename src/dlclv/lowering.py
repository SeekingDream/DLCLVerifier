"""Compatibility re-export; canonical module is `dlclv.frontend.lowering`."""
from .frontend import lowering as _impl
from .frontend.lowering import *  # noqa: F401, F403


def __getattr__(name):
    return getattr(_impl, name)
