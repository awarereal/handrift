"""Mask registry.

Masks register themselves by name; main.py only ever asks for one by name and
cycles through `names()`. Dropping a new mask in is a file in this package
plus `@register` -- no change to tracking, gesture, scaling or the frame loop.
"""
from .base import Mask, RenderContext

_REGISTRY = {}


def register(cls):
    _REGISTRY[cls.name] = cls
    return cls


def names():
    """Registered mask names, in registration order."""
    return list(_REGISTRY)


def create(name):
    if name not in _REGISTRY:
        raise KeyError(f"unknown mask {name!r}; have {', '.join(_REGISTRY)}")
    return _REGISTRY[name]()


def next_name(current):
    """The next mask in the cycle, wrapping."""
    order = names()
    if current not in order:
        return order[0]
    return order[(order.index(current) + 1) % len(order)]


from . import cyberpunk, lattice  # noqa: E402,F401  (import registers them)

__all__ = ["Mask", "RenderContext", "create", "names", "next_name", "register"]
