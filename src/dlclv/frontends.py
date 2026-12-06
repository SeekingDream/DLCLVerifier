"""Compatibility re-export; canonical module is `dlclv.frontend.extract`."""
from .frontend import extract as _impl
from .frontend.extract import *  # noqa: F401, F403


def __getattr__(name):
    return getattr(_impl, name)
