"""Compatibility re-export; canonical module is `dlclv.frontend.primitives`."""
from .frontend import primitives as _impl
from .frontend.primitives import *  # noqa: F401, F403


def __getattr__(name):
    return getattr(_impl, name)
