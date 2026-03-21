"""Minimal compatibility shim for the optional `torch-runstats` dependency.

Some upstream HamGNN components import ``torch_runstats.scatter`` for simple
scatter reductions.  To keep HamNext runnable in lightweight environments
without extra compiled deps, we provide a small pure-PyTorch implementation.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.0.0+hamnext_fallback"

