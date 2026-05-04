from __future__ import annotations

"""Validation and normalization for Hambench's public submit schema.

The project deliberately exposes a strict whitelist of user-facing config keys.
This module enforces that boundary before anything reaches the orchestrator.
"""

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..hamkit_tasks import normalize_hamkit_tasks


HAMNET_ARTIFACT_SUFFIX = ".hamnet.pt"

MD_SUBMIT_CONFIG_KEYS = frozenset(
    {
        "md_temperature_values",
        "md_timestep_fs",
        "md_warmup_steps",
        "md_snapshot_interval_steps",
        "md_snapshot_count",
        "md_seed_base",
        "md_lammps_exec",
        "md_potential_model",
        "md_activate_command",
        "md_pythonpath",
    }
)


ALLOWED_SUBMIT_CONFIG_KEYS = frozenset(
    {
        "mode",
        "structures",
        "model",
        "nao_max",
        "out",
        "input_source",
        "supercell",
        "openmx_scf_max_iter",
        "openmx_ncpus",
        "prepare_ntasks",
        "molecular_dynamics",
        "hamkit_tasks",
        "hamkit_task_options",
        "infer_partition",
    }
) | MD_SUBMIT_CONFIG_KEYS
REQUIRED_SUBMIT_CONFIG_KEYS = ("mode", "structures", "out")
ALLOWED_SUBMIT_REQUEST_KEYS = frozenset({"config", "upload_dir"})
OPENMX_DFT_FORBIDDEN_CONFIG_KEYS = (
    "supercell",
    "openmx_scf_max_iter",
    "openmx_ncpus",
    "prepare_ntasks",
    "molecular_dynamics",
    *tuple(sorted(MD_SUBMIT_CONFIG_KEYS)),
)


def infer_submission_kind(payload: dict[str, Any], *, command_container: str) -> str:
    """Validate a submit payload and return the internal submission kind."""
    del command_container
    validate_submit_payload(payload)
    return "workflow"


def select_submit_section(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract the config section from wrapped or direct submit payloads."""
    mapping = _as_mapping(payload, field="submit request")
    config = mapping.get("config")
    if config is not None:
        return _as_mapping(config, field="submit config")
    return mapping


def validate_submit_payload(payload: Mapping[str, Any]) -> None:
    """Reject any unknown public request or config keys."""
    mapping = _as_mapping(payload, field="submit request")
    config = mapping.get("config")
    if config is not None:
        unknown = sorted(str(key) for key in mapping if key not in ALLOWED_SUBMIT_REQUEST_KEYS)
        if unknown:
            raise ValueError(f"unknown submit request key(s): {', '.join(unknown)}")
        _validate_submit_config_keys(_as_mapping(config, field="submit config"))
        return
    _validate_submit_config_keys(mapping)


def normalize_submit_config(
    section: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
    include_internal_fields: bool = True,
) -> dict[str, Any]:
    """Normalize the public submit config into Hambench's internal schema."""
    config = _as_mapping(section, field="submit config")
    _validate_submit_config_keys(config)
    mode = _normalize_mode(config.get("mode"))
    input_source = _normalize_input_source(config.get("input_source"))

    normalized: dict[str, Any] = {
        "mode": mode,
        "structures": str(_resolve_path(config["structures"], base_dir=base_dir)),
        "out": str(_resolve_path(config["out"], base_dir=base_dir)),
        "input_source": input_source,
    }

    if input_source == "openmx_dft":
        _reject_openmx_dft_options(config)
    else:
        normalized["supercell"] = _normalize_supercell(config.get("supercell"))
        normalized["molecular_dynamics"] = _coerce_bool(
            config.get("molecular_dynamics", False),
            field="molecular_dynamics",
        )
        _normalize_md_submit_options(config, normalized, base_dir=base_dir)

    openmx_scf_max_iter: int | None = None
    if config.get("openmx_scf_max_iter") not in (None, ""):
        openmx_scf_max_iter = _coerce_int(
            config["openmx_scf_max_iter"],
            field="openmx_scf_max_iter",
            minimum=0,
        )
        normalized["openmx_scf_max_iter"] = openmx_scf_max_iter
    if config.get("openmx_ncpus") not in (None, ""):
        normalized["openmx_ncpus"] = _coerce_int(
            config["openmx_ncpus"],
            field="openmx_ncpus",
            minimum=1,
        )
    if config.get("prepare_ntasks") not in (None, ""):
        normalized["prepare_ntasks"] = _coerce_int(
            config["prepare_ntasks"],
            field="prepare_ntasks",
            minimum=1,
        )
    if config.get("hamkit_tasks") not in (None, ""):
        normalized["hamkit_tasks"] = normalize_hamkit_tasks(
            config["hamkit_tasks"],
            allow_empty=False,
            field="hamkit_tasks",
        )
    if config.get("hamkit_task_options") not in (None, ""):
        normalized["hamkit_task_options"] = _as_mapping(
            config["hamkit_task_options"],
            field="hamkit_task_options",
        )
    if config.get("infer_partition") not in (None, ""):
        normalized["infer_partition"] = str(config["infer_partition"]).strip()

    model_raw = config.get("model")
    nao_max_raw = config.get("nao_max")
    if mode == "predict":
        if model_raw in (None, ""):
            raise ValueError("predict mode requires model")
        if nao_max_raw not in (None, ""):
            raise ValueError("predict mode does not accept nao_max")
        model_path = _resolve_path(model_raw, base_dir=base_dir)
        _require_hamnet_artifact_path(model_path, field="model")
        normalized["model"] = str(model_path)
        return normalized

    if model_raw not in (None, "") and nao_max_raw not in (None, ""):
        raise ValueError("train mode accepts either model or nao_max, not both")
    if model_raw in (None, "") and nao_max_raw in (None, ""):
        raise ValueError("train mode requires either model or nao_max")
    if input_source != "openmx_dft" and (openmx_scf_max_iter is None or openmx_scf_max_iter <= 0):
        raise ValueError("train mode requires openmx_scf_max_iter > 0")

    if model_raw not in (None, ""):
        model_path = _resolve_path(model_raw, base_dir=base_dir)
        _require_hamnet_artifact_path(model_path, field="model")
        normalized["model"] = str(model_path)
        if include_internal_fields:
            normalized["train_init"] = "fine_tune"
        return normalized

    nao_max = _coerce_int(nao_max_raw, field="nao_max", minimum=1)
    if nao_max not in {14, 19, 26}:
        raise ValueError(f"nao_max must be one of 14, 19, 26 for OpenMX, got: {nao_max}")
    normalized["nao_max"] = nao_max
    if include_internal_fields:
        normalized["openmx_nao_max"] = nao_max
        normalized["train_init"] = "fresh"
    return normalized


def _validate_submit_config_keys(config: Mapping[str, Any]) -> None:
    unknown = sorted(str(key) for key in config if key not in ALLOWED_SUBMIT_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"unknown config key(s): {', '.join(unknown)}")

    missing = [key for key in REQUIRED_SUBMIT_CONFIG_KEYS if config.get(key) in (None, "")]
    if missing:
        raise ValueError(f"workflow config missing required key(s): {', '.join(missing)}")


def _reject_openmx_dft_options(config: Mapping[str, Any]) -> None:
    invalid = [key for key in OPENMX_DFT_FORBIDDEN_CONFIG_KEYS if key in config]
    if invalid:
        raise ValueError(
            "input_source=openmx_dft does not accept config key(s): "
            + ", ".join(invalid)
        )


def _as_mapping(value: Any, *, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return dict(value)


def _resolve_path(value: Any, *, base_dir: Path | None) -> Path:
    raw = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(raw)
    if not path.is_absolute():
        path = (base_dir or Path.cwd()) / path
    return path.resolve()


def _require_hamnet_artifact_path(path: Path, *, field: str) -> Path:
    if not path.name.endswith(HAMNET_ARTIFACT_SUFFIX):
        raise ValueError(f"{field} must end with '{HAMNET_ARTIFACT_SUFFIX}', got: {path}")
    return path


def _coerce_bool(value: Any, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"", "0", "false", "no", "off"}:
            return False
        if normalized in {"1", "true", "yes", "on"}:
            return True
    raise ValueError(f"invalid boolean value for {field}: {value!r}")


def _coerce_int(value: Any, *, field: str, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"invalid integer value for {field}: {value!r}")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = int(value.strip())
        except ValueError as exc:
            raise ValueError(f"invalid integer value for {field}: {value!r}") from exc
    else:
        raise ValueError(f"invalid integer value for {field}: {value!r}")
    if parsed < minimum:
        raise ValueError(f"{field} must be >= {minimum}")
    return parsed


def _coerce_float(value: Any, *, field: str, minimum: float | None = None) -> float:
    if isinstance(value, bool):
        raise ValueError(f"invalid float value for {field}: {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid float value for {field}: {value!r}") from exc
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{field} must be >= {minimum:g}")
    return parsed


def _normalize_md_submit_options(
    config: Mapping[str, Any],
    normalized: dict[str, Any],
    *,
    base_dir: Path | None,
) -> None:
    if config.get("md_temperature_values") not in (None, ""):
        normalized["md_temperature_values"] = _normalize_float_list(
            config["md_temperature_values"],
            field="md_temperature_values",
        )
    if config.get("md_timestep_fs") not in (None, ""):
        normalized["md_timestep_fs"] = _coerce_float(
            config["md_timestep_fs"],
            field="md_timestep_fs",
            minimum=0.0,
        )
    for field, minimum in (
        ("md_warmup_steps", 0),
        ("md_snapshot_interval_steps", 1),
        ("md_snapshot_count", 1),
        ("md_seed_base", 0),
    ):
        if config.get(field) not in (None, ""):
            normalized[field] = _coerce_int(config[field], field=field, minimum=minimum)
    for field in ("md_lammps_exec", "md_potential_model"):
        if config.get(field) not in (None, ""):
            normalized[field] = str(_resolve_path(config[field], base_dir=base_dir))
    for field in ("md_activate_command", "md_pythonpath"):
        if config.get(field) not in (None, ""):
            normalized[field] = str(config[field]).strip()


def _normalize_float_list(value: Any, *, field: str) -> list[float]:
    if isinstance(value, str):
        raw_values = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        raw_values = list(value)
    else:
        raise ValueError(f"{field} must be a comma-separated string or YAML list")
    if not raw_values:
        raise ValueError(f"{field} must contain at least one value")
    return [_coerce_float(item, field=field, minimum=0.0) for item in raw_values]


def _normalize_supercell(value: Any) -> list[int]:
    if value in (None, ""):
        return [1, 1, 1]
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("supercell must be a YAML list of exactly 3 positive integers")
    if len(value) != 3:
        raise ValueError(f"supercell must contain exactly 3 integers, got {len(value)}")
    return [
        _coerce_int(value[0], field="supercell[0]", minimum=1),
        _coerce_int(value[1], field="supercell[1]", minimum=1),
        _coerce_int(value[2], field="supercell[2]", minimum=1),
    ]


def _normalize_mode(value: Any) -> str:
    if value in (None, ""):
        raise ValueError("workflow config missing required key(s): mode")
    normalized = str(value).strip().lower()
    if normalized not in {"predict", "train"}:
        raise ValueError(f"mode must be 'predict' or 'train', got: {value!r}")
    return normalized


def _normalize_input_source(value: Any) -> str:
    if value in (None, ""):
        return "structure"
    normalized = str(value).strip().lower()
    if normalized not in {"structure", "openmx_dft"}:
        raise ValueError(f"input_source must be 'structure' or 'openmx_dft', got: {value!r}")
    return normalized
