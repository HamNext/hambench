from __future__ import annotations

"""Shared HamKit task-name normalization helpers."""

from collections.abc import Sequence
from typing import Any


TASK_ALIASES = {
    "band_structure": "band",
    "berry_curvature": "berry",
    "dos": "pdos",
    "optical": "optical_conductivity",
    "transport": "boltz_transport",
    "mass": "effective_mass",
    "fatband": "fat_band",
    "spintexture": "spin_texture",
    "bandunfolding_spintexture": "bandunfolding_spin_texture",
    "findnodes": "find_nodes",
    "wilsonloop": "wilson_loop",
    "shiftcurrent": "shift_current",
    "chern": "chern_number",
    "bcd": "berry_curvature_dipole",
    "shg": "second_harmonic_generation",
}


def normalize_hamkit_task_name(task: Any) -> str:
    """Return the canonical task name used across Hambench."""
    normalized = str(task).strip().lower().replace("-", "_")
    return TASK_ALIASES.get(normalized, normalized)


def normalize_hamkit_tasks(
    value: Any,
    *,
    default: Sequence[str] | None = None,
    allow_empty: bool = True,
    allow_scalar: bool = False,
    field: str = "tasks",
) -> list[str]:
    """Normalize task strings/lists while preserving first-seen order."""
    if value is None:
        raw_tasks = list(default or [])
    elif isinstance(value, str):
        raw_tasks = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        raw_tasks = [str(item).strip() for item in value if str(item).strip()]
    elif allow_scalar:
        raw_tasks = [str(value).strip()]
    else:
        raise ValueError(f"{field} must be a comma-separated string or YAML list")

    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_tasks:
        task = normalize_hamkit_task_name(raw)
        if not task or task in seen:
            continue
        out.append(task)
        seen.add(task)

    if not out and not allow_empty:
        raise ValueError(f"{field} must contain at least one task")
    return out
