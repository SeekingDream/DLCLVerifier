"""Compatibility re-export; canonical module is `dlclv.frontend.eager_lowering`."""
from .frontend import eager_lowering as _impl
from .frontend.eager_lowering import *  # noqa: F401, F403


def __getattr__(name):
    return getattr(_impl, name)
