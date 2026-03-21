"""Pure-PyTorch fallback for the :mod:`torch_scatter` API used by HamGNN.

The upstream `torch-scatter` project provides optimized C++/CUDA kernels.
On some clusters the prebuilt wheels may be incompatible with the system
GLIBC, causing import-time failures (e.g. `GLIBC_2.32 not found`).

HamGNN (and some torch-geometric utilities) only require the high-level
``scatter`` function for reductions like sum/mean.  We implement a small,
compatible subset using native PyTorch ops so HamNext can run without the
compiled extensions when performance is not critical.
"""

from __future__ import annotations

from typing import Optional

import torch

__all__ = [
    "scatter",
    "scatter_add",
    "scatter_sum",
    "scatter_mean",
]

__version__ = "0.0.0+hamnext_fallback"


def _broadcast(index: torch.Tensor, src: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 0:
        dim = src.dim() + dim
    if index.dim() == 1:
        for _ in range(dim):
            index = index.unsqueeze(0)
    for _ in range(index.dim(), src.dim()):
        index = index.unsqueeze(-1)
    return index.expand_as(src)


def scatter(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: Optional[torch.Tensor] = None,
    dim_size: Optional[int] = None,
    reduce: str = "sum",
) -> torch.Tensor:
    """Mimic ``torch_scatter.scatter`` for the reduce modes used in HamGNN.

    Supported ``reduce`` values: ``sum``/``add`` and ``mean``.
    """
    reduce_norm = str(reduce).lower()
    if reduce_norm in {"sum", "add"}:
        return scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)
    if reduce_norm == "mean":
        return scatter_mean(src, index, dim=dim, out=out, dim_size=dim_size)
    raise NotImplementedError(
        f"torch_scatter fallback only supports reduce in {{'sum','add','mean'}} (got {reduce!r})"
    )


def scatter_add(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: Optional[torch.Tensor] = None,
    dim_size: Optional[int] = None,
) -> torch.Tensor:
    index = _broadcast(index, src, dim)
    if out is None:
        size = list(src.size())
        if dim_size is not None:
            size[dim] = int(dim_size)
        elif index.numel() == 0:
            size[dim] = 0
        else:
            size[dim] = int(index.max()) + 1
        out = torch.zeros(size, dtype=src.dtype, device=src.device)
    return out.scatter_add_(dim, index, src)


def scatter_sum(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: Optional[torch.Tensor] = None,
    dim_size: Optional[int] = None,
) -> torch.Tensor:
    return scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)


def scatter_mean(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: Optional[torch.Tensor] = None,
    dim_size: Optional[int] = None,
) -> torch.Tensor:
    out_sum = scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)

    if dim < 0:
        dim = src.dim() + dim
    index_b = _broadcast(index, src, dim)

    ones = torch.ones_like(src, dtype=out_sum.dtype)
    count = scatter_add(ones, index_b, dim=dim, out=None, dim_size=out_sum.size(dim))
    count = count.clamp_min_(1)
    return out_sum / count

