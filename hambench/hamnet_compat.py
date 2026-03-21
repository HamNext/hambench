from __future__ import annotations

import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_local_hamnet_on_path() -> None:
    for candidate in (_project_root(), _project_root() / "hamnet"):
        if not candidate.exists():
            continue
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


@lru_cache(maxsize=1)
def get_hamnet_schema_version() -> str:
    ensure_local_hamnet_on_path()
    from hamnet.schema import SCHEMA_VERSION

    return str(SCHEMA_VERSION)


def validate_graph_data_mapping(data: Mapping[str, Any]) -> Any:
    ensure_local_hamnet_on_path()
    from hamnet.schema import validate_graph_data

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"ham_type 'openmx' is not officially supported.*",
            category=UserWarning,
        )
        return validate_graph_data(data)


def write_pair_prediction_files(
    output: Mapping[str, Any],
    graph_data: Mapping[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    ensure_local_hamnet_on_path()
    from hamnet.io import write_prediction

    prediction_path, graph_path = write_prediction(output, graph_data, output_dir, format="pair")
    return Path(prediction_path).resolve(), Path(graph_path).resolve()
