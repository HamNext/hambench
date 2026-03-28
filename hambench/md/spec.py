from __future__ import annotations

"""Configuration normalization helpers for optional MD case expansion."""

from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_MD_TEMPERATURES = tuple(range(250, 341, 10))
DEFAULT_MD_TIMESTEP_FS = 2.0
DEFAULT_MD_WARMUP_STEPS = 100
DEFAULT_MD_SNAPSHOT_INTERVAL_STEPS = 20
DEFAULT_MD_SNAPSHOT_COUNT = 10
DEFAULT_MD_SEED_BASE = 12345
DEFAULT_MD_LAMMPS_EXEC = Path("/data/home/hzshi/build-lammps-mace-kk/lmp")
DEFAULT_MD_POTENTIAL_MODEL = Path("/data/home/hzshi/mace-mpa-0-medium.model-mliap_lammps_nocueq.pt")
DEFAULT_MD_ACTIVATE_COMMAND = "source /ssd/app/anaconda3/bin/activate deepmd"
DEFAULT_MD_PYTHONPATH = "/data/home/hzshi/local-py/mace-mliap-py312"
DEFAULT_MD_POTENTIAL_NAME = "mace_universal"


_MD_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "molecular_dynamics": ("Molecular_Dynamics",),
    "md_temperature": ("MD_Temperature",),
    "md_temperature_values": ("MD_Temperature_Values", "md_temperatures", "MD_Temperatures"),
    "md_timestep_fs": ("MD_TimeStep_fs", "md_timestep", "MD_TimeStep"),
    "md_warmup_steps": ("MD_Warmup_Steps",),
    "md_snapshot_interval_steps": ("MD_Snapshot_Interval_Steps",),
    "md_snapshot_count": ("MD_Snapshot_Count",),
    "md_seed_base": ("MD_Seed_Base", "md_seed", "MD_Seed"),
    "md_temperature_index": ("MD_Temperature_Index",),
    "md_lammps_exec": ("MD_LAMMPS_Exec",),
    "md_potential_model": ("MD_Potential_Model", "md_potential_path", "MD_Potential_Path"),
    "md_activate_command": ("MD_Activate_Command",),
    "md_pythonpath": ("MD_PYTHONPATH", "md_python_path"),
}


def _canonical_key(name: str) -> str:
    return name.strip().replace("-", "_").lower()


_MISSING = object()


def _lookup(payload: Mapping[str, Any], *names: str, default: Any = _MISSING) -> Any:
    lowered = {_canonical_key(str(key)): value for key, value in payload.items()}
    for name in names:
        key = _canonical_key(name)
        if key in lowered:
            return lowered[key]
    if default is _MISSING:
        raise KeyError(names[0] if names else "key")
    return default


def normalize_md_keys(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Copy known MD aliases into their canonical key names."""
    out = dict(payload)
    for canonical, aliases in _MD_KEY_ALIASES.items():
        try:
            value = _lookup(payload, canonical, *aliases)
        except KeyError:
            continue
        out[canonical] = value
    return out


def as_bool(value: Any) -> bool:
    """Coerce common truthy/falsy representations into ``bool``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    return bool(value)


def md_requested(payload: Mapping[str, Any]) -> bool:
    """Return whether MD expansion is enabled for a submission/workflow."""
    normalized = normalize_md_keys(payload)
    return as_bool(_lookup(normalized, "molecular_dynamics", default=False))


def md_temperature_values(payload: Mapping[str, Any]) -> list[float]:
    """Return the normalized list of MD temperatures to run."""
    normalized = normalize_md_keys(payload)
    raw = _lookup(normalized, "md_temperature_values", default=None)
    if raw in (None, "", []):
        return [float(item) for item in DEFAULT_MD_TEMPERATURES]
    if isinstance(raw, str):
        values = [item.strip() for item in raw.split(",") if item.strip()]
        return [float(item) for item in values]
    if isinstance(raw, Sequence):
        return [float(item) for item in raw]
    raise TypeError("md_temperature_values must be a sequence or comma-separated string")


def md_task_specs(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand MD config into one concrete task spec per temperature snapshot."""
    normalized = normalize_md_keys(payload)
    temperatures = md_temperature_values(normalized)
    seed_base = int(_lookup(normalized, "md_seed_base", default=DEFAULT_MD_SEED_BASE))
    snapshot_count = int(_lookup(normalized, "md_snapshot_count", default=DEFAULT_MD_SNAPSHOT_COUNT))
    if snapshot_count <= 0:
        raise ValueError(f"md_snapshot_count must be positive, got: {snapshot_count}")
    specs: list[dict[str, Any]] = []
    for index, temperature in enumerate(temperatures):
        temperature_label = format_temperature_label(temperature)
        seed = int(seed_base + index)
        for snapshot_index in range(snapshot_count):
            specs.append(
                {
                    "temperature": float(temperature),
                    "temperature_index": int(index),
                    "temperature_label": temperature_label,
                    "seed": seed,
                    "snapshot_index": int(snapshot_index),
                    "snapshot_label": format_snapshot_label(snapshot_index, snapshot_count=snapshot_count),
                    "snapshot_count": int(snapshot_count),
                }
            )
    return specs


def format_temperature_label(temperature: float) -> str:
    """Format one temperature as a stable directory-friendly label."""
    rounded = float(temperature)
    if abs(rounded - round(rounded)) < 1.0e-9:
        return f"{int(round(rounded)):03d}K"
    text = f"{rounded:.3f}".rstrip("0").rstrip(".")
    return f"{text}K"


def format_snapshot_label(snapshot_index: int, *, snapshot_count: int) -> str:
    """Format one snapshot index as a stable directory-friendly label."""
    if snapshot_index < 0:
        raise ValueError(f"snapshot_index must be non-negative, got: {snapshot_index}")
    if snapshot_count <= 0:
        raise ValueError(f"snapshot_count must be positive, got: {snapshot_count}")
    width = max(2, len(str(snapshot_count - 1)))
    return f"s{snapshot_index:0{width}d}"


def sanitize_case_id(name: str) -> str:
    """Make a case identifier safe to use in filenames and directories."""
    clean = "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in str(name).strip())
    return clean or "case"
