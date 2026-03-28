from __future__ import annotations

"""Thin compatibility helpers for importing and validating local HamNet artifacts.

This module isolates the path bootstrapping and schema bridging required by the
rest of Hambench, so workflow code does not have to know how HamNet is laid out
inside the repository.
"""

import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping


def _project_root() -> Path | None:
    """Return the repository root so sibling packages can be imported locally.

    Hambench lives under ``<repo>/hambench/hambench`` while HamNet lives under
    ``<repo>/hamnet/hamnet``. The orchestrator worker may start from an
    arbitrary working directory, so this lookup must be based on ``__file__``
    rather than the process CWD.
    """
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "hamnet" / "hamnet" / "__init__.py").exists():
            return parent
    return None


def ensure_local_hamnet_on_path() -> None:
    """Prepend local HamNet source roots to ``sys.path`` when they exist."""
    project_root = _project_root()
    if project_root is None:
        return
    for candidate in (project_root / "hamnet", project_root):
        if not candidate.exists():
            continue
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


@lru_cache(maxsize=1)
def get_hamnet_schema_version() -> str:
    """Read and cache the graph schema version exported by HamNet."""
    ensure_local_hamnet_on_path()
    from hamnet.schema import SCHEMA_VERSION

    return str(SCHEMA_VERSION)


def validate_graph_data_mapping(data: Mapping[str, Any]) -> Any:
    """Validate a graph payload with HamNet's schema checker.

    Hambench intentionally suppresses the known OpenMX support warning here
    because the unified workflow deliberately relies on that data source.
    """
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
    """Write HamNet pair-format prediction artifacts and return absolute paths."""
    ensure_local_hamnet_on_path()
    from hamnet.io import write_prediction

    prediction_path, graph_path = write_prediction(output, graph_data, output_dir, format="pair")
    return Path(prediction_path).resolve(), Path(graph_path).resolve()
