from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch


logger = logging.getLogger(__name__)

_SUPPORTED_UPSTREAM_GNNS = frozenset({"hamgnnconv", "hamgnnpre", "hamgnn_pre"})
_SOURCE_PICKLE_SUFFIXES = frozenset({".pkl", ".pickle"})
_HAMNET_ARTIFACT_SUFFIX = ".hamnet.pt"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _vendor_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_paths() -> None:
    for candidate in (
        _vendor_root(),
        _project_root(),
        _project_root() / "hamnet",
    ):
        if not candidate.exists():
            continue
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


def _load_uni_hamgnn_predictor(model_path: Path, *, device: str) -> Any:
    _ensure_paths()
    from .predictor_runtime import load_model_predictor

    return load_model_predictor(str(model_path), device=device)


def _default_output_path(model_path: Path) -> Path:
    return model_path.with_suffix(_HAMNET_ARTIFACT_SUFFIX)


def _require_source_pickle_path(model_path: Path) -> Path:
    if model_path.suffix.lower() not in _SOURCE_PICKLE_SUFFIXES:
        raise ValueError(
            f"unsupported Uni-HamGNN source file: {model_path} "
            "(expected '.pkl' or '.pickle')"
        )
    return model_path


def _require_hamnet_artifact_output_path(output_path: Path) -> Path:
    if not output_path.name.endswith(_HAMNET_ARTIFACT_SUFFIX):
        raise ValueError(
            f"output_path must end with '{_HAMNET_ARTIFACT_SUFFIX}', got: {output_path}"
        )
    return output_path


def _lookup(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _require(obj: Any, key: str, *, context: str) -> Any:
    value = _lookup(obj, key, None)
    if value is None:
        raise KeyError(f"missing required field {context}.{key}")
    return value


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if hasattr(value, "items") and callable(value.items):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    if isinstance(value, torch.dtype):
        return str(value).replace("torch.", "")
    return value


def _normalize_radial_mlp(value: Any) -> list[int]:
    if value is None:
        return [64, 64, 64]
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    raise TypeError(f"radial_MLP must be list/tuple, got {type(value)}")


def _build_hamnet_model_config_from_predictor(predictor: Any) -> dict[str, Any]:
    model = _require(predictor, "non_soc_model", context="predictor")
    representation = _require(model, "representation", context="predictor.non_soc_model")
    output_module = _require(model, "output_module", context="predictor.non_soc_model")
    config_nonsoc = _require(predictor, "config_nonsoc", context="predictor")
    rep_cfg_obj = _lookup(_lookup(config_nonsoc, "representation_nets", {}), "HamGNN_pre", {})

    setup = _lookup(config_nonsoc, "setup", {})
    gnn_name = str(_lookup(setup, "GNN_Net", "hamgnnconv")).strip().lower()
    if gnn_name not in _SUPPORTED_UPSTREAM_GNNS:
        raise NotImplementedError(
            "Only HamGNNConv-based Uni-HamGNN predictors can be converted to hamnet artifacts "
            f"(got GNN_Net={gnn_name!r})."
        )

    representation_cfg = {
        "num_types": int(_require(representation, "num_types", context="representation")),
        "irreps_node_features": str(_require(representation, "irreps_node_features", context="representation")),
        "irreps_edge_sh": str(_require(representation, "irreps_edge_sh", context="representation")),
        "edge_sh_normalization": str(_lookup(representation, "edge_sh_normalization", "component")),
        "edge_sh_normalize": bool(_lookup(representation, "edge_sh_normalize", True)),
        "rbf_func": str(_lookup(representation, "rbf_func", "bessel")),
        "cutoff": float(_require(representation, "cutoff", context="representation")),
        "num_radial": int(_require(representation, "num_radial", context="representation")),
        "num_layers": int(_require(representation, "num_layers", context="representation")),
        "radial_MLP": _normalize_radial_mlp(_lookup(representation, "radial_MLP", None)),
        "use_kan": bool(_lookup(rep_cfg_obj, "use_kan", False)),
        "use_corr_prod": bool(_lookup(representation, "use_corr_prod", False)),
        "correlation": int(_lookup(rep_cfg_obj, "correlation", 3)),
        "num_hidden_features": int(_lookup(rep_cfg_obj, "num_hidden_features", 32)),
        "lite_mode": bool(_lookup(representation, "lite_mode", False)),
    }

    output_cfg = {
        "irreps_in_node": representation_cfg["irreps_node_features"],
        "irreps_in_edge": representation_cfg["irreps_node_features"],
        "nao_max": int(_require(output_module, "nao_max", context="output_module")),
        "ham_type": str(_require(output_module, "ham_type", context="output_module")),
        "ham_only": bool(_lookup(output_module, "ham_only", True)),
        "symmetrize": bool(_lookup(output_module, "symmetrize", True)),
        "soc_switch": bool(_lookup(output_module, "soc_switch", False)),
        "soc_basis": str(_lookup(output_module, "soc_basis", "so3")),
        "nonlinearity_type": str(_lookup(output_module, "nonlinearity_type", "gate")),
        "add_H0": bool(_lookup(output_module, "add_H0", False)),
        "spin_constrained": bool(_lookup(output_module, "spin_constrained", False)),
        "use_learned_weight": bool(_lookup(output_module, "use_learned_weight", True)),
        "collinear_spin": bool(_lookup(output_module, "collinear_spin", False)),
        "add_H_nonsoc": bool(_lookup(output_module, "add_H_nonsoc", False)),
        "add_quartic": bool(_lookup(output_module, "add_quartic", False)),
    }

    model_config = {
        "representation": _json_safe(representation_cfg),
        "output": _json_safe(output_cfg),
    }
    json.dumps(model_config)
    return model_config


def _filter_legacy_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v for k, v in state_dict.items() if "cg_" not in k}


def _infer_weight_dtype(state_dict: dict[str, torch.Tensor]) -> torch.dtype | None:
    for tensor in state_dict.values():
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
            return tensor.dtype
    return None


def _build_hamnet_model(model_config: dict[str, Any]) -> Any:
    _ensure_paths()
    from hamnet.core import build_hamnet_core

    return build_hamnet_core(model_config)


def _save_hamnet_artifact(
    *,
    model: Any,
    model_config: dict[str, Any],
    output_path: Path,
    provenance: dict[str, Any],
    capabilities: dict[str, Any],
    resource_hints: dict[str, Any],
    extensions: dict[str, Any],
) -> Path:
    _ensure_paths()
    from hamnet.artifact import save_inference_artifact

    return save_inference_artifact(
        model,
        model_config,
        output_path,
        provenance=provenance,
        capabilities=capabilities,
        resource_hints=resource_hints,
        extensions=extensions,
    )


def _convert_predictor_to_hamnet_artifact(
    predictor: Any,
    *,
    source_path: Path,
    output_path: Path,
) -> Path:
    legacy_model = _require(predictor, "non_soc_model", context="predictor")
    model_config = _build_hamnet_model_config_from_predictor(predictor)
    legacy_state_dict = _filter_legacy_state_dict(dict(legacy_model.state_dict()))

    model = _build_hamnet_model(model_config)
    weight_dtype = _infer_weight_dtype(legacy_state_dict)
    if weight_dtype is not None:
        model = model.to(dtype=weight_dtype)

    expected_keys = set(model.state_dict().keys())
    actual_keys = set(legacy_state_dict.keys())
    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise RuntimeError(
            "Uni-HamGNN -> hamnet conversion failed due to state_dict key mismatch. "
            f"missing={missing[:10]} extra={extra[:10]}"
        )

    model.load_state_dict(legacy_state_dict, strict=True)
    model.eval()

    output_cfg = model_config["output"]
    source_soc_enabled = bool(_lookup(predictor, "soc_enabled", False))
    uses_soc_weights = bool(output_cfg.get("soc_switch", False))
    if source_soc_enabled and not uses_soc_weights:
        logger.warning(
            "Uni-HamGNN predictor is SOC-enabled, but conversion exports the non-SOC branch only: %s",
            source_path,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    return _save_hamnet_artifact(
        model=model,
        model_config=model_config,
        output_path=output_path,
        provenance={
            "model_id": output_path.name,
            "created_by": "hambench-uni-hamgnn-converter",
            "source_model_path": str(source_path),
            "source_model_format": "uni-hamgnn-pkl",
        },
        capabilities={
            "ham_types": [str(output_cfg.get("ham_type", "openmx"))],
            "soc": uses_soc_weights,
            "overlap": not bool(output_cfg.get("ham_only", True)),
        },
        resource_hints={
            "device": "cpu",
            "dtype": str(weight_dtype).replace("torch.", "") if weight_dtype is not None else "float32",
        },
        extensions={
            "source_model": {
                "format": "uni-hamgnn-pkl",
                "path": str(source_path),
                "soc_enabled": source_soc_enabled,
                "converted_branch": "non_soc",
            }
        },
    )


def convert_uni_hamgnn_pickle_to_hamnet_artifact(
    model_path: str | Path,
    *,
    output_path: str | Path | None = None,
    device: str = "cpu",
    force: bool = False,
) -> Path:
    source_path = _require_source_pickle_path(Path(model_path).expanduser().resolve())
    if not source_path.exists():
        raise FileNotFoundError(f"Uni-HamGNN pickle not found: {source_path}")

    artifact_path = _require_hamnet_artifact_output_path(
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else _default_output_path(source_path)
    )

    if not force and artifact_path.exists() and artifact_path.stat().st_mtime >= source_path.stat().st_mtime:
        return artifact_path

    predictor = _load_uni_hamgnn_predictor(source_path, device=device)
    return _convert_predictor_to_hamnet_artifact(
        predictor,
        source_path=source_path,
        output_path=artifact_path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a Uni-HamGNN pickle (.pkl/.pickle) into a HamNet inference artifact (.hamnet.pt)"
    )
    parser.add_argument("model_path", help="Path to the Uni-HamGNN pickle file (.pkl or .pickle)")
    parser.add_argument(
        "-o",
        "--output",
        dest="output_path",
        default=None,
        help="Output HamNet artifact path (.hamnet.pt). Defaults to <input_stem>.hamnet.pt",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device used to load the source predictor during conversion. Default: cpu",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite and reconvert even if the target artifact already exists and is newer than the source pickle",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    artifact_path = convert_uni_hamgnn_pickle_to_hamnet_artifact(
        args.model_path,
        output_path=args.output_path,
        device=str(args.device),
        force=bool(args.force),
    )
    print(str(artifact_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
