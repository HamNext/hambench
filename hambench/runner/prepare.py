from __future__ import annotations

"""Prepare raw structures for HamNet inference via mandatory OpenMX preprocessing.

This module turns an input structure into a normalized ``graph_data.npz`` that
contains the exact fields required by the rest of the unified Hambench workflow.
"""

import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator, Sequence

import numpy as np

from .. import DEFAULT_OPENMX_MODULE
from ..integrations.hamnet import get_hamnet_schema_version, validate_graph_data_mapping

ANGSTROM_TO_BOHR = 1.8897259886


STRUCTURE_FILE_NAMES = {"POSCAR", "STRU"}
STRUCTURE_SUFFIXES = {".cif", ".stru", ".vasp", ".xsf", ".xyz"}
GENERATED_GRAPH_RELATIVE_PATH = Path("graph") / "graph_data.npz"
OPENMX_DFT_REQUIRED_FILES = ("POSCAR", "openmx.dat", "overlap.scfout")

logger = logging.getLogger(__name__)


def _resolve_openmx_runtime_root() -> Path:
    """Locate the bundled OpenMX helper runtime shipped with Hambench."""
    root = Path(__file__).resolve().parents[1] / "vendor" / "flow"
    utils_dir = root / "openmx-flow" / "utils_openmx"
    if utils_dir.exists():
        return root
    raise FileNotFoundError(
        "bundled OpenMX runtime missing: "
        f"{utils_dir}. HamNext/hambench is incomplete."
    )


def _resolve_openmx_runtime_path(*parts: str) -> Path:
    return _resolve_openmx_runtime_root().joinpath(*parts)


@dataclass
class CaseInput:
    """Minimal description of one case entering the prepare stage."""

    case_id: str
    source_path: Path
    structure_path: Path | None = None
    graph_data_path: Path | None = None
    openmx_scf_dir: Path | None = None
    openmx_dat_file: str | None = None
    openmx_system_name: str | None = None
    input_source: str = "structure"


@dataclass
class PrepareConfig:
    """Normalized OpenMX prepare configuration for one case."""

    ham_type: str = "openmx"
    units: dict[str, str] = field(
        default_factory=lambda: {"energy": "Hartree", "length": "Bohr"}
    )
    schema_version: str = field(default_factory=get_hamnet_schema_version)
    openmx_scf_dir: Path | None = None
    openmx_dat_file: str | None = None
    openmx_read_openmx_path: Path | None = None
    openmx_data_path: Path | None = None
    openmx_nao_max: int | None = None
    openmx_soc_switch: bool = False
    openmx_scf_max_iter: int = 0
    openmx_ifscf: bool = False
    openmx_system_name: str | None = None
    openmx_module: str | None = DEFAULT_OPENMX_MODULE
    openmx_ncpus: int = 4


@dataclass
class PreparedCase:
    """Prepare-stage output consumed by later inference and postprocess steps."""

    case: CaseInput
    inference_input: dict[str, Any]
    raw_graph: dict[str, Any]
    notes: list[str] = field(default_factory=list)


def discover_cases(structures: Path) -> list[CaseInput]:
    """Discover one or more cases from a file or a directory tree.

    A directory only acts as a container. Hambench does not treat the directory
    itself as an implicit case anymore.
    """
    structures = structures.resolve()
    if not structures.exists():
        raise FileNotFoundError(f"structures path not found: {structures}")
    if structures.is_file():
        case = _build_case_for_path(structures)
        if case is None:
            raise ValueError(f"unsupported input file: {structures}")
        return [case]

    direct_cases: list[CaseInput] = []
    for entry in sorted(structures.iterdir()):
        if entry.is_dir():
            child = _build_case_for_directory(entry)
            if child is not None:
                direct_cases.append(child)
            continue
        child = _build_case_for_path(entry)
        if child is not None:
            direct_cases.append(child)

    if direct_cases:
        return _dedupe_case_ids(direct_cases)
    raise ValueError(f"no supported cases found under: {structures}")


def discover_openmx_dft_cases(structures: Path) -> list[CaseInput]:
    """Discover case directories that already contain reusable OpenMX outputs."""
    cases = list(iter_openmx_dft_cases(structures))
    if cases:
        return cases
    raise ValueError(f"no valid openmx_dft cases found under: {structures.resolve()}")


def iter_openmx_dft_cases(structures: Path) -> Iterator[CaseInput]:
    """Yield reusable OpenMX DFT case directories without materializing the full tree."""
    structures = structures.resolve()
    if not structures.exists():
        raise FileNotFoundError(f"structures path not found: {structures}")
    if structures.is_file():
        raise ValueError(f"openmx_dft input requires a directory tree, got file: {structures}")

    seen: dict[str, int] = {}
    for dirpath, dirnames, filenames in os.walk(structures):
        dirnames.sort()
        if not _looks_like_openmx_dft_case_files(filenames):
            continue
        path = Path(dirpath).resolve()
        root = structures.parent if path == structures else structures
        yield _dedupe_one_case_id(
            _build_openmx_dft_case_from_filenames(path, root=root, filenames=filenames),
            seen,
        )


def materialize_supercell_cases(
    cases: Sequence[CaseInput],
    *,
    supercell: Sequence[int] | None,
    out_root: Path,
) -> list[CaseInput]:
    """Write supercell-expanded structures and return updated case inputs."""
    factors = _normalize_supercell_factors(supercell)
    if factors == (1, 1, 1):
        return list(cases)
    return [
        _materialize_supercell_case(case, supercell=factors, out_root=out_root)
        for case in cases
    ]


def prepare_case(
    case: CaseInput,
    workdir: Path,
    config: PrepareConfig,
) -> PreparedCase:
    """Run the full prepare stage for one case.

    Hambench deliberately requires structure-driven OpenMX preprocessing now, so
    this function always regenerates graph data from the provided structure.
    """
    notes: list[str] = []

    if case.structure_path is None:
        raise FileNotFoundError(
            f"case {case.case_id} has no structure file for OpenMX preprocessing; "
            "HamNext now requires structure-based OpenMX preprocessing."
        )

    reused_existing_openmx = _case_reuses_existing_openmx_outputs(case=case, config=config)
    logger.info("%s | prepare_backend=openmx | generating_graph_data", case.case_id)
    generated = _try_generate_graph_data(case, workdir, config)
    if generated is not None:
        case = CaseInput(
            case_id=case.case_id,
            source_path=case.source_path,
            structure_path=case.structure_path,
            graph_data_path=generated,
            openmx_scf_dir=case.openmx_scf_dir,
            openmx_dat_file=case.openmx_dat_file,
            openmx_system_name=case.openmx_system_name,
            input_source=case.input_source,
        )
        if reused_existing_openmx:
            notes.append("graph_data generated via openmx using existing openmx outputs")
        else:
            notes.append("graph_data generated via openmx")
        logger.info("%s | graph_data_path=%s", case.case_id, generated)

    if case.graph_data_path is None:
        raise FileNotFoundError(
            f"case {case.case_id} did not produce graph_data after OpenMX preprocessing"
        )

    # OpenMX helper scripts and HamNet do not share exactly the same graph
    # conventions. Canonicalization is the contract boundary that makes the
    # downstream pipeline deterministic.
    raw_graph = _canonicalize_graph_for_hamnet(
        load_graph_data_any(case.graph_data_path),
        config=config,
    )
    write_graph_data_flat(case.graph_data_path, raw_graph)
    inference_input = graph_to_inference_input(raw_graph)
    return PreparedCase(case=case, inference_input=inference_input, raw_graph=raw_graph, notes=notes)


def load_graph_data_any(path: Path) -> dict[str, Any]:
    """Load a flat ``npz`` graph file into a plain Python dictionary."""
    with np.load(path, allow_pickle=True) as npz:
        return {k: _to_numpy(npz[k]) for k in npz.files}


def write_graph_data_flat(path: Path, graph: dict[str, Any]) -> Path:
    """Write a normalized graph dictionary back to a flat ``npz`` file."""
    payload = {
        str(key): _to_numpy(value)
        for key, value in graph.items()
        if value is not None
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    return path.resolve()


def graph_to_inference_input(graph: dict[str, Any]) -> dict[str, Any]:
    """Extract the subset of graph fields that HamNet inference actually reads."""
    required = ("z", "pos", "edge_index", "nbr_shift", "inv_edge_idx")
    missing = [k for k in required if k not in graph]
    if missing:
        raise ValueError(f"graph_data missing required inference fields: {missing}")

    fields = {k: graph[k] for k in required}
    for key in (
        "batch",
        "Hon0",
        "Hoff0",
        "Son",
        "Soff",
        "Lon",
        "Loff",
        "iHon0",
        "iHoff0",
        "Hon_nonsoc",
        "Hoff_nonsoc",
        "cell_shift",
        "cell",
        "spin_length",
        "spin_vec",
    ):
        if key in graph:
            fields[key] = graph[key]
    return fields


def _canonicalize_graph_for_hamnet(graph: dict[str, Any], *, config: PrepareConfig) -> dict[str, Any]:
    """Normalize OpenMX graph data into Hambench/HamNet canonical field names."""
    canonical = {str(key): _to_numpy(value) for key, value in graph.items()}
    edge_index = canonical.get("edge_index")
    if edge_index is not None:
        edge_index_array = np.asarray(edge_index)
        num_edges = int(edge_index_array.shape[1]) if edge_index_array.ndim == 2 else 0
    else:
        num_edges = 0

    if canonical.get("cell") is None:
        canonical["cell"] = np.eye(3, dtype=np.float32)
    if canonical.get("cell_shift") is None:
        canonical["cell_shift"] = np.zeros((num_edges, 3), dtype=np.int64)

    if canonical.get("nao_max") in (None, ""):
        canonical["nao_max"] = _infer_nao_max_from_graph(canonical, hint=config.openmx_nao_max)
    else:
        canonical["nao_max"] = int(canonical["nao_max"])

    canonical["ham_type"] = str(canonical.get("ham_type") or config.ham_type)
    _canonicalize_prepare_overlap_and_r(
        canonical,
        nao_max=int(canonical["nao_max"]),
        ham_type=str(canonical["ham_type"]),
    )

    units = canonical.get("units")
    canonical["units"] = dict(units) if isinstance(units, dict) else dict(config.units)
    canonical["schema_version"] = str(
        canonical.get("schema_version") or config.schema_version or get_hamnet_schema_version()
    )

    schema_keys = (
        "z",
        "pos",
        "cell",
        "edge_index",
        "cell_shift",
        "nbr_shift",
        "inv_edge_idx",
        "nao_max",
        "ham_type",
        "units",
        "schema_version",
        "Hon",
        "Hoff",
        "Son",
        "Soff",
        "Hon0",
        "Hoff0",
        "iHon",
        "iHoff",
    )
    validated = validate_graph_data_mapping(
        {
            key: canonical[key]
            for key in schema_keys
            if key in canonical and canonical[key] is not None
        }
    )
    for key in type(validated).model_fields:
        value = getattr(validated, key)
        if value is not None:
            canonical[key] = _to_numpy(value)
    return canonical


def _canonicalize_prepare_overlap_and_r(graph: dict[str, Any], *, nao_max: int, ham_type: str) -> None:
    z = np.asarray(graph.get("z"))
    edge_index = np.asarray(graph.get("edge_index"))
    if z.ndim != 1:
        raise ValueError(f"graph_data field 'z' must have shape [N], got {list(z.shape)}")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"graph_data field 'edge_index' must have shape [2, E], got {list(edge_index.shape)}"
        )

    num_nodes = int(z.shape[0])
    num_edges = int(edge_index.shape[1])
    block_dim = int(nao_max * nao_max)

    overlap = _require_prepare_overlap(graph, rows=num_nodes + num_edges, block_dim=block_dim)
    _validate_prepare_onsite_overlap(
        overlap,
        z=z,
        nao_max=nao_max,
        ham_type=ham_type,
    )
    graph["overlap"] = overlap
    graph["Son"] = overlap[:num_nodes]
    graph["Soff"] = overlap[num_nodes:]
    graph.pop("S", None)

    r_matrix = _require_prepare_r_matrix(graph, rows=num_nodes + num_edges, block_dim=block_dim)
    graph["R"] = r_matrix
    graph.pop("rR", None)


def _require_prepare_overlap(
    graph: dict[str, Any],
    *,
    rows: int,
    block_dim: int,
) -> np.ndarray:
    overlap = graph.get("overlap")
    if overlap is None:
        raise ValueError(
            "prepared graph_data missing required overlap matrix 'overlap'; "
            "Hambench now requires physical overlap from prepare and does not synthesize it."
        )
    arr = np.asarray(overlap, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"graph_data field 'overlap' must be 2-D, got {arr.ndim}-D")
    if arr.shape != (rows, block_dim):
        raise ValueError(
            f"graph_data field 'overlap' must have shape [{rows}, {block_dim}], "
            f"got {list(arr.shape)}"
        )
    return arr


def _validate_prepare_onsite_overlap(
    overlap: np.ndarray,
    *,
    z: np.ndarray,
    nao_max: int,
    ham_type: str,
    invalid_eps: float = 1.0e-8,
    diag_absdev_tol: float = 2.0e-1,
) -> None:
    """Reject graph data whose real onsite overlap diagonal is unusable."""
    mats = np.asarray(overlap, dtype=np.float32).reshape(overlap.shape[0], nao_max, nao_max)
    z_arr = np.asarray(z, dtype=np.int64).reshape(-1)
    basis_def = _get_prepare_basis_def(nao_max=nao_max, ham_type=ham_type)

    for atom_index, atom_z_raw in enumerate(z_arr):
        atom_z = int(atom_z_raw)
        diag = np.diagonal(mats[atom_index], axis1=0, axis2=1).astype(np.float64, copy=False)
        if basis_def is None:
            active_diag = diag[np.isfinite(diag) & (np.abs(diag) > float(invalid_eps))]
            if active_diag.size == 0:
                raise ValueError(
                    "prepared graph_data has invalid onsite overlap diagonal: "
                    f"atom {atom_index} (Z={atom_z}) has no non-padding diagonal entries"
                )
            continue

        if atom_z not in basis_def:
            raise ValueError(
                "prepared graph_data onsite overlap validation failed: "
                f"no basis definition for Z={atom_z}, nao_max={nao_max}, ham_type={ham_type}"
            )
        active_orbitals = np.asarray(basis_def[atom_z], dtype=np.int64).reshape(-1)
        if active_orbitals.size == 0:
            raise ValueError(
                "prepared graph_data onsite overlap validation failed: "
                f"empty basis definition for Z={atom_z}, nao_max={nao_max}, ham_type={ham_type}"
            )
        if np.any((active_orbitals < 0) | (active_orbitals >= int(nao_max))):
            raise ValueError(
                "prepared graph_data onsite overlap validation failed: "
                f"basis indices out of range for Z={atom_z}, nao_max={nao_max}"
            )

        active_diag = diag[active_orbitals]
        absdev = np.abs(active_diag - 1.0)
        invalid = (
            ~np.isfinite(active_diag)
            | (active_diag <= float(invalid_eps))
            | (absdev > float(diag_absdev_tol))
        )
        if np.any(invalid):
            finite = active_diag[np.isfinite(active_diag)]
            if finite.size:
                diag_range = f"min={float(np.min(finite)):.6g}, max={float(np.max(finite)):.6g}"
                max_absdev = float(np.max(np.abs(finite - 1.0)))
            else:
                diag_range = "all values are non-finite"
                max_absdev = float("nan")
            raise ValueError(
                "prepared graph_data has invalid onsite overlap diagonal: "
                f"atom {atom_index} (Z={atom_z}) has {int(np.count_nonzero(invalid))}/"
                f"{int(active_diag.size)} invalid active entries "
                f"({diag_range}, max|diag-1|={max_absdev:.6g}). "
                "This usually means read_openmx/prepare used a bad overlap source."
            )


def _get_prepare_basis_def(*, nao_max: int, ham_type: str) -> dict[int, np.ndarray] | None:
    try:
        from hamkit.postprocess import basis

        return basis.get_basis_def(int(nao_max), ham_type=str(ham_type or "openmx"))
    except NotImplementedError:
        return None


def _require_prepare_r_matrix(
    graph: dict[str, Any],
    *,
    rows: int,
    block_dim: int,
) -> np.ndarray:
    r_matrix = graph.get("R")
    if r_matrix is None:
        raise ValueError(
            "prepared graph_data missing required real-space matrix 'R'; "
            "Hambench now requires prepare to generate real-space R and does not synthesize it. "
            "Current OpenMX SOC graphs are therefore not supported here."
        )
    arr = np.asarray(r_matrix, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"graph_data field 'R' must be 3-D, got {arr.ndim}-D")
    if arr.shape == (rows, 3, block_dim):
        arr = np.transpose(arr, (1, 0, 2))
    if arr.shape != (3, rows, block_dim):
        raise ValueError(
            f"graph_data field 'R' must have shape [3, {rows}, {block_dim}], "
            f"got {list(arr.shape)}"
        )
    return arr


def _infer_nao_max_from_graph(graph: dict[str, Any], *, hint: int | None) -> int:
    if hint is not None:
        return int(hint)
    if graph.get("nao_max") not in (None, ""):
        return int(graph["nao_max"])

    for key in ("Hon", "Hoff", "Son", "Soff", "Hon0", "Hoff0", "hamiltonian", "overlap", "S", "R", "rR"):
        value = graph.get(key)
        if value is None:
            continue
        array = np.asarray(value)
        if array.ndim == 3:
            block_dim = int(array.shape[-1])
        elif array.ndim >= 2:
            block_dim = int(array.shape[-1])
        else:
            continue
        nao_max = _infer_square_dim(block_dim)
        if nao_max is not None:
            return nao_max

    raise ValueError("graph_data missing nao_max and no square block field is available to infer it")


def _infer_square_dim(block_dim: int) -> int | None:
    if block_dim <= 0:
        return None
    nao = int(math.isqrt(int(block_dim)))
    if nao * nao != int(block_dim):
        return None
    return nao


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _build_case_for_path(path: Path) -> CaseInput | None:
    if _is_structure_file(path):
        if path.name in STRUCTURE_FILE_NAMES:
            case_name = path.parent.name or path.stem
        else:
            case_name = path.stem
        return CaseInput(
            case_id=_sanitize_case_id(case_name),
            source_path=path,
            structure_path=path,
        )
    return None


def _build_case_for_directory(path: Path) -> CaseInput | None:
    struct_files = sorted([p for p in path.iterdir() if p.is_file() and _is_structure_file(p)])

    if struct_files:
        return CaseInput(
            case_id=_sanitize_case_id(path.name),
            source_path=path,
            structure_path=struct_files[0],
        )
    return None


def _is_structure_file(path: Path) -> bool:
    if path.name in STRUCTURE_FILE_NAMES:
        return True
    return path.suffix.lower() in STRUCTURE_SUFFIXES


def _dedupe_case_ids(cases: list[CaseInput]) -> list[CaseInput]:
    seen: dict[str, int] = {}
    out: list[CaseInput] = []
    for case in cases:
        out.append(_dedupe_one_case_id(case, seen))
    return out


def _dedupe_one_case_id(case: CaseInput, seen: dict[str, int]) -> CaseInput:
    idx = seen.get(case.case_id, 0)
    seen[case.case_id] = idx + 1
    if idx == 0:
        return case
    return CaseInput(
        case_id=f"{case.case_id}_{idx}",
        source_path=case.source_path,
        structure_path=case.structure_path,
        graph_data_path=case.graph_data_path,
        openmx_scf_dir=case.openmx_scf_dir,
        openmx_dat_file=case.openmx_dat_file,
        openmx_system_name=case.openmx_system_name,
        input_source=case.input_source,
    )


def _sanitize_case_id(name: str) -> str:
    clean = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in name.strip())
    return clean or "case"


def _normalize_supercell_factors(supercell: Sequence[int] | None) -> tuple[int, int, int]:
    if supercell in (None, ()):
        return (1, 1, 1)
    if len(supercell) != 3:
        raise ValueError(f"supercell must contain exactly 3 integers, got {len(supercell)}")
    factors = tuple(int(value) for value in supercell)
    if any(value <= 0 for value in factors):
        raise ValueError(f"supercell entries must be positive integers, got {list(factors)}")
    return factors


def _materialize_supercell_case(
    case: CaseInput,
    *,
    supercell: tuple[int, int, int],
    out_root: Path,
) -> CaseInput:
    if case.structure_path is None:
        raise FileNotFoundError(
            f"case {case.case_id} has no structure file; supercell expansion requires structure input"
        )
    try:
        from pymatgen.io.vasp import Poscar  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("supercell expansion requires pymatgen") from exc

    structure = _load_pymatgen_structure_any(case.structure_path)
    expanded = structure.copy()
    expanded.make_supercell(list(supercell))

    out_dir = (out_root / "inputs" / case.case_id).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = (out_dir / "POSCAR").resolve()
    Poscar(expanded).write_file(str(out_path))

    return CaseInput(
        case_id=case.case_id,
        source_path=case.source_path,
        structure_path=out_path,
        graph_data_path=None,
        input_source=case.input_source,
    )


def _try_generate_graph_data(case: CaseInput, workdir: Path, config: PrepareConfig) -> Path | None:
    """Run the configured graph-generation backend for one case, if supported."""
    if case.structure_path is None:
        return None
    return _generate_graph_data_openmx(case, workdir, config)


def _generate_graph_data_openmx(case: CaseInput, workdir: Path, config: PrepareConfig) -> Path:
    """Drive the bundled OpenMX helper workflow and return ``graph_data.npz``."""
    if config.openmx_nao_max is None:
        raise ValueError("openmx requires openmx_nao_max; set it in config or enable model-based defaulting")

    script = _resolve_openmx_runtime_path("openmx-flow", "utils_openmx", "graph_data_gen.py")
    if not script.exists():
        raise FileNotFoundError(f"openmx graph_data_gen.py not found: {script}")

    configured_source_scf_dir = config.openmx_scf_dir or case.openmx_scf_dir
    source_scf_dir = (
        configured_source_scf_dir.expanduser().resolve()
        if configured_source_scf_dir is not None
        else None
    )
    if source_scf_dir is not None:
        source_scf_dir.mkdir(parents=True, exist_ok=True)
        logger.info("%s | openmx | source_scf_dir=%s", case.case_id, source_scf_dir)

    with tempfile.TemporaryDirectory(prefix=f"hambench_openmx_{case.case_id}_") as tmpdir:
        runtime_root = Path(tmpdir).resolve()
        effective_source_scf_dir = source_scf_dir or (runtime_root / "openmx_source")
        effective_source_scf_dir.mkdir(parents=True, exist_ok=True)
        dat_file = config.openmx_dat_file or case.openmx_dat_file
        if dat_file is None:
            dat_candidates = sorted(effective_source_scf_dir.glob("*.dat"))
            if dat_candidates:
                dat_file = dat_candidates[0].name
            else:
                dat_file = "openmxDTA.dat"

        runtime_scf_dir = _prepare_openmx_runtime_scf_dir(
            case=case,
            workdir=runtime_root,
            config=config,
            source_scf_dir=effective_source_scf_dir,
            dat_file=dat_file,
        )
        logger.info("%s | openmx | runtime_scf_dir=%s", case.case_id, runtime_scf_dir)

        dat_path = runtime_scf_dir / dat_file
        if not dat_path.exists():
            if case.structure_path is None:
                raise FileNotFoundError(
                    "openmx requires a structure file to generate .dat inputs"
                )
            logger.info("%s | openmx | generating_dat=%s", case.case_id, dat_path)
            _generate_openmx_input_from_structure(case.structure_path, dat_path, config)

        logger.info(
            "%s | openmx | ensuring_outputs | scf=%s | max_iter=%d",
            case.case_id,
            _openmx_requires_scf(config),
            int(_effective_openmx_scf_max_iter(config)),
        )
        _ensure_openmx_outputs(case=case, scf_dir=runtime_scf_dir, dat_path=dat_path, config=config)
        expected_scfout = _expected_openmx_reference_path(runtime_scf_dir, config, case=case)
        logger.info("%s | openmx | openmx_done | reference=%s", case.case_id, expected_scfout)

        graph_out = workdir / GENERATED_GRAPH_RELATIVE_PATH
        graph_out.parent.mkdir(parents=True, exist_ok=True)
        system_name = _effective_openmx_system_name(case=case, config=config)

        logger.info("%s | openmx | running_graph_data_gen", case.case_id)
        cmd = [
            sys.executable,
            str(script),
            "--graph_data_save_path",
            str(graph_out),
            "--scf_path",
            str(runtime_scf_dir),
            "--dat_file_name",
            dat_file,
            "--nao_max",
            str(config.openmx_nao_max),
            "--soc_switch",
            str(config.openmx_soc_switch),
            "--system_name",
            system_name,
            "--ifscf",
            str(_openmx_requires_scf(config)),
        ]
        if config.openmx_read_openmx_path is not None:
            cmd.extend(["--read_openmx_path", str(config.openmx_read_openmx_path)])

        if config.openmx_module:
            proc = _run_openmx_python(cmd, cwd=runtime_scf_dir, config=config)
        else:
            proc = subprocess.run(cmd, cwd=str(runtime_scf_dir), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                "openmx graph generation failed.\n"
                f"cmd: {' '.join(cmd)}\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}"
            )
        if not graph_out.exists():
            raise FileNotFoundError(f"generated graph_data not found: {graph_out}")
        preserved_dir = workdir / "openmx"
        preserved_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dat_path, preserved_dir / "openmx.dat")
        logger.info("%s | openmx | graph_done | graph=%s", case.case_id, graph_out)
        return graph_out


def _looks_like_openmx_dft_case_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        filenames = [item.name for item in path.iterdir() if item.is_file()]
    except OSError:
        return False
    return _looks_like_openmx_dft_case_files(filenames)


def _looks_like_openmx_dft_case_files(filenames: Sequence[str]) -> bool:
    names = set(str(name) for name in filenames)
    if any(required not in names for required in OPENMX_DFT_REQUIRED_FILES):
        return False
    non_overlap_scfouts = [
        name for name in names
        if name.endswith(".scfout") and name != "overlap.scfout"
    ]
    return len(non_overlap_scfouts) == 1


def _build_openmx_dft_case(path: Path, *, root: Path) -> CaseInput:
    path = path.resolve()
    structure_path = (path / "POSCAR").resolve()
    if not structure_path.exists():
        raise FileNotFoundError(f"openmx_dft case missing POSCAR: {path}")
    dat_path = (path / "openmx.dat").resolve()
    if not dat_path.exists():
        raise FileNotFoundError(f"openmx_dft case missing openmx.dat: {path}")
    overlap_path = (path / "overlap.scfout").resolve()
    if not overlap_path.exists():
        raise FileNotFoundError(f"openmx_dft case missing overlap.scfout: {path}")

    non_overlap_scfouts = sorted(item for item in path.glob("*.scfout") if item.name != "overlap.scfout")
    if len(non_overlap_scfouts) != 1:
        raise ValueError(
            f"openmx_dft case must contain exactly one non-overlap .scfout file, got {len(non_overlap_scfouts)}: {path}"
        )
    system_name = non_overlap_scfouts[0].stem
    relative_parts = path.relative_to(root).parts
    case_id = _sanitize_case_id("__".join(relative_parts))
    return CaseInput(
        case_id=case_id,
        source_path=path,
        structure_path=structure_path,
        openmx_scf_dir=path,
        openmx_dat_file=dat_path.name,
        openmx_system_name=system_name,
        input_source="openmx_dft",
    )


def _build_openmx_dft_case_from_filenames(path: Path, *, root: Path, filenames: Sequence[str]) -> CaseInput:
    path = path.resolve()
    names = [str(name) for name in filenames]
    non_overlap_scfouts = sorted(
        name for name in names
        if name.endswith(".scfout") and name != "overlap.scfout"
    )
    if len(non_overlap_scfouts) != 1:
        raise ValueError(
            f"openmx_dft case must contain exactly one non-overlap .scfout file, got {len(non_overlap_scfouts)}: {path}"
        )
    system_name = Path(non_overlap_scfouts[0]).stem
    relative_parts = path.relative_to(root).parts
    case_id = _sanitize_case_id("__".join(relative_parts))
    return CaseInput(
        case_id=case_id,
        source_path=path,
        structure_path=(path / "POSCAR").resolve(),
        openmx_scf_dir=path,
        openmx_dat_file="openmx.dat",
        openmx_system_name=system_name,
        input_source="openmx_dft",
    )


def _case_reuses_existing_openmx_outputs(*, case: CaseInput, config: PrepareConfig) -> bool:
    scf_dir = config.openmx_scf_dir or case.openmx_scf_dir
    if case.input_source != "openmx_dft" or scf_dir is None:
        return False
    outputs = _required_openmx_outputs(scf_dir, config, case=case)
    return all(path.exists() for path in outputs.values())


def _effective_openmx_scf_max_iter(config: PrepareConfig) -> int:
    raw = int(getattr(config, "openmx_scf_max_iter", 0) or 0)
    if raw > 0:
        return raw
    return 1 if bool(getattr(config, "openmx_ifscf", False)) else 0


def _openmx_requires_scf(config: PrepareConfig) -> bool:
    return _effective_openmx_scf_max_iter(config) > 0


def _effective_openmx_system_name(*, case: CaseInput | None = None, config: PrepareConfig | None = None) -> str:
    configured = getattr(config, "openmx_system_name", None) if config is not None else None
    case_name = getattr(case, "openmx_system_name", None) if case is not None else None
    return str(configured or case_name or "SystemName")


def _expected_openmx_reference_path(scf_dir: Path, config: PrepareConfig, *, case: CaseInput | None = None) -> Path:
    if _openmx_requires_scf(config):
        name = _effective_openmx_system_name(case=case, config=config)
        return scf_dir / f"{name}.scfout"
    return scf_dir / "overlap.scfout"


def _required_openmx_outputs(
    scf_dir: Path,
    config: PrepareConfig,
    *,
    case: CaseInput | None = None,
) -> dict[str, Path]:
    outputs = {"overlap": scf_dir / "overlap.scfout"}
    if _openmx_requires_scf(config):
        name = _effective_openmx_system_name(case=case, config=config)
        outputs["scf"] = scf_dir / f"{name}.scfout"
    return outputs


def _ensure_openmx_outputs(*, case: CaseInput, scf_dir: Path, dat_path: Path, config: PrepareConfig) -> None:
    """Verify that mandatory OpenMX outputs exist before graph extraction starts."""
    requires_scf = _openmx_requires_scf(config)
    outputs = _required_openmx_outputs(scf_dir, config, case=case)
    missing = {key: path for key, path in outputs.items() if not path.exists()}
    if not missing:
        return

    modes_to_run = ["scf", "postprocess"] if requires_scf else ["postprocess"]

    for mode in modes_to_run:
        target = _required_openmx_outputs(scf_dir, config, case=case)
        if mode == "scf" and target.get("scf", None) is not None and target["scf"].exists():
            continue
        if mode == "postprocess" and target["overlap"].exists():
            continue
        logger.info(
            "%s | openmx | running_openmx | mode=%s | stdout=%s",
            case.case_id,
            mode,
            _openmx_mode_log_paths(scf_dir=scf_dir, config=config, mode=mode)[0],
        )
        _run_openmx_mode(scf_dir=scf_dir, dat_path=dat_path, config=config, mode=mode)

    missing_after = {
        key: path
        for key, path in _required_openmx_outputs(scf_dir, config, case=case).items()
        if not path.exists()
    }
    if missing_after:
        missing_text = ", ".join(f"{key}={path}" for key, path in missing_after.items())
        raise FileNotFoundError(f"openmx required outputs not found after automatic generation: {missing_text}")


def _prepare_openmx_runtime_scf_dir(
    *,
    case: CaseInput,
    workdir: Path,
    config: PrepareConfig,
    source_scf_dir: Path,
    dat_file: str,
) -> Path:
    runtime_scf_dir = _resolve_openmx_runtime_scf_dir(source_scf_dir=source_scf_dir, workdir=workdir)
    if runtime_scf_dir == source_scf_dir:
        runtime_scf_dir.mkdir(parents=True, exist_ok=True)
        return runtime_scf_dir

    shutil.rmtree(runtime_scf_dir, ignore_errors=True)
    runtime_scf_dir.mkdir(parents=True, exist_ok=True)

    source_dat_path = source_scf_dir / dat_file
    if source_dat_path.exists():
        _materialize_openmx_runtime_file(source=source_dat_path, target=runtime_scf_dir / dat_file, copy=True)

    for source_path in _required_openmx_outputs(source_scf_dir, config, case=case).values():
        if source_path.exists():
            _materialize_openmx_runtime_file(
                source=source_path,
                target=runtime_scf_dir / source_path.name,
                copy=False,
            )

    return runtime_scf_dir


def _resolve_openmx_runtime_scf_dir(*, source_scf_dir: Path, workdir: Path) -> Path:
    source_scf_dir = source_scf_dir.expanduser().resolve()
    workdir = workdir.expanduser().resolve()
    try:
        source_scf_dir.relative_to(workdir)
    except ValueError:
        return (workdir / "openmx").resolve()
    return source_scf_dir


def _materialize_openmx_runtime_file(*, source: Path, target: Path, copy: bool) -> None:
    source = source.expanduser().resolve()
    target = target.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if source == target:
        return
    if target.exists() or target.is_symlink():
        target.unlink()
    if copy:
        shutil.copy2(source, target)
        return
    try:
        target.symlink_to(source)
    except OSError:
        shutil.copy2(source, target)


def _generate_openmx_input_from_structure(structure_path: Path, dat_path: Path, config: PrepareConfig) -> None:
    script = _resolve_openmx_runtime_path("openmx-flow", "utils_openmx", "poscar2openmx.py")
    if not script.exists():
        raise FileNotFoundError(f"openmx poscar2openmx.py not found: {script}")

    dat_path.parent.mkdir(parents=True, exist_ok=True)
    structure_for_openmx = _materialize_structure_for_openmx(structure_path, dat_path.parent)

    system_name = config.openmx_system_name or "SystemName"
    cmd = [
        sys.executable,
        str(script),
        "--structure",
        str(structure_for_openmx),
        "--system_name",
        system_name,
        "--filename",
        str(dat_path),
        "--maxIter",
        str(max(1, _effective_openmx_scf_max_iter(config))),
    ]
    if config.openmx_data_path is not None:
        cmd.extend(["--data_path", str(config.openmx_data_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "openmx poscar2openmx.py failed.\n"
            f"cmd: {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
    if not dat_path.exists():
        raise FileNotFoundError(f"openmx input .dat file not generated: {dat_path}")


def _materialize_structure_for_openmx(structure_path: Path, out_dir: Path) -> Path:
    """Ensure structure file is readable by bundled OpenMX poscar2openmx.

    - POSCAR/CIF/etc: copy into out_dir so auxiliary outputs are contained.
    - ABACUS STRU: parse and write a POSCAR into out_dir.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = structure_path.suffix.lower()
    if structure_path.name == "STRU" or suffix == ".stru":
        try:
            from pymatgen.io.vasp import Poscar  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("STRU->POSCAR conversion requires pymatgen") from exc
        structure = _load_pymatgen_structure_any(structure_path)
        out_path = out_dir / "POSCAR"
        Poscar(structure).write_file(str(out_path))
        return out_path

    out_path = out_dir / structure_path.name
    if out_path.resolve() == structure_path.resolve():
        return out_path
    out_path.write_bytes(structure_path.read_bytes())
    return out_path


def _run_openmx_mode(*, scf_dir: Path, dat_path: Path, config: PrepareConfig, mode: str) -> None:
    """Run one OpenMX helper mode and stream logs into deterministic file paths."""
    mode = str(mode or "none").strip().lower()
    if mode not in {"postprocess", "scf"}:
        raise RuntimeError(f"unsupported OpenMX mode: {mode}")
    flow_dir = _resolve_openmx_runtime_root()
    gsl_dir = flow_dir / "gsl"
    if not gsl_dir.exists():
        raise FileNotFoundError(f"openmx gsl directory not found: {gsl_dir}")

    if mode == "postprocess":
        binary = flow_dir / "binr" / "openmx_postprocess"
        if not binary.exists():
            binary = flow_dir / "bin" / "openmx_postprocess"
    else:
        binary = flow_dir / "bin" / "openmx"
    if not binary.exists():
        raise FileNotFoundError(f"openmx binary not found: {binary}")

    ncpus = int(config.openmx_ncpus)
    if ncpus <= 0:
        raise ValueError(f"invalid openmx_ncpus: {config.openmx_ncpus}")
    slurm_ntasks_raw = str(os.environ.get("SLURM_NTASKS") or "").strip()
    if slurm_ntasks_raw:
        slurm_ntasks = int(slurm_ntasks_raw)
        if slurm_ntasks <= 0:
            raise ValueError(f"invalid SLURM_NTASKS: {slurm_ntasks_raw}")
        if slurm_ntasks != ncpus:
            raise RuntimeError(
                "OpenMX MPI rank count does not match allocated Slurm tasks: "
                f"openmx_ncpus={ncpus}, SLURM_NTASKS={slurm_ntasks}"
            )
        mpi_ranks = slurm_ntasks
    else:
        mpi_ranks = ncpus
    omp_threads_raw = str(os.environ.get("OMP_NUM_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK") or "1").strip()
    omp_threads = int(omp_threads_raw)
    if omp_threads <= 0:
        raise ValueError(f"invalid OMP thread count: {omp_threads_raw}")

    stdout_file, stderr_file = _openmx_mode_log_paths(scf_dir=scf_dir, config=config, mode=mode)

    module_line = ""
    if config.openmx_module:
        module_line = f"module purge >/dev/null 2>&1 || true\nmodule load {config.openmx_module}"

    bash_script = "\n".join(
        [
            "set -euo pipefail",
            module_line,
            f"export LD_LIBRARY_PATH={shlex_quote(str(gsl_dir / 'lib'))}:${{LD_LIBRARY_PATH:-}}",
            "ulimit -s unlimited || true",
            f"export OMP_NUM_THREADS={omp_threads}",
            f"cd {shlex_quote(str(scf_dir))}",
            (
                f"mpirun -np {mpi_ranks} {shlex_quote(str(binary))} {shlex_quote(dat_path.name)}"
                f" > {shlex_quote(str(stdout_file))} 2> {shlex_quote(str(stderr_file))}"
            ),
        ]
    ).strip()

    t0 = perf_counter()
    proc = subprocess.run(["bash", "-lc", bash_script], capture_output=True, text=True)
    if proc.returncode != 0:
        # Include both captured stderr and the OpenMX stderr file (if written).
        openmx_err = ""
        if stderr_file.exists():
            openmx_err = stderr_file.read_text(encoding="utf-8", errors="ignore")[-2000:]
        raise RuntimeError(
            "OpenMX run failed.\n"
            f"mode: {mode}\n"
            f"scf_dir: {scf_dir}\n"
            f"cmd: {bash_script}\n"
            f"stdout(captured):\n{proc.stdout}\n"
            f"stderr(captured):\n{proc.stderr}\n"
            f"stderr(file tail):\n{openmx_err}\n"
        )
    logger.info(
        "openmx | openmx_finished | mode=%s | sec=%.2f | workdir=%s",
        mode,
        perf_counter() - t0,
        scf_dir,
    )


def _openmx_mode_log_paths(*, scf_dir: Path, config: PrepareConfig, mode: str) -> tuple[Path, Path]:
    system_name = config.openmx_system_name or "SystemName"
    if str(mode).strip().lower() == "scf":
        return scf_dir / f"{system_name}.std", scf_dir / f"{system_name}.err"
    return scf_dir / f"{system_name}.postprocess.std", scf_dir / f"{system_name}.postprocess.err"


def _run_openmx_python(cmd: list[str], *, cwd: Path, config: PrepareConfig) -> subprocess.CompletedProcess[str]:
    flow_dir = _resolve_openmx_runtime_root()
    gsl_dir = flow_dir / "gsl"
    if not gsl_dir.exists():
        raise FileNotFoundError(f"openmx gsl directory not found: {gsl_dir}")

    if not config.openmx_module:
        return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)

    module_line = f"module purge >/dev/null 2>&1 || true\nmodule load {config.openmx_module}"
    cmd_str = " ".join(shlex_quote(part) for part in cmd)
    bash_script = "\n".join(
        [
            "set -euo pipefail",
            module_line,
            f"export LD_LIBRARY_PATH={shlex_quote(str(gsl_dir / 'lib'))}:${{LD_LIBRARY_PATH:-}}",
            f"cd {shlex_quote(str(cwd))}",
            cmd_str,
        ]
    ).strip()
    return subprocess.run(["bash", "-lc", bash_script], capture_output=True, text=True)


def shlex_quote(text: str) -> str:
    import shlex

    return shlex.quote(text)


def _graph_to_dict(graph_obj: Any) -> dict[str, Any]:
    if isinstance(graph_obj, dict):
        return {k: _to_numpy(v) for k, v in graph_obj.items()}
    if hasattr(graph_obj, "keys"):
        keys = graph_obj.keys() if callable(graph_obj.keys) else graph_obj.keys
        return {k: _to_numpy(getattr(graph_obj, k)) for k in keys}
    if hasattr(graph_obj, "__dict__"):
        return {k: _to_numpy(v) for k, v in graph_obj.__dict__.items() if not k.startswith("_")}
    raise TypeError(f"unsupported graph payload type: {type(graph_obj)}")


def _strip_inline_comment(line: str) -> str:
    line = line.split("#", 1)[0]
    line = line.split("//", 1)[0]
    return line.strip()


def _parse_abacus_stru(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse ABACUS STRU file into (z, pos_angstrom, cell_angstrom)."""
    try:
        from pymatgen.core.periodic_table import Element  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("ABACUS STRU parsing requires pymatgen") from exc

    raw_lines = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = _strip_inline_comment(line)
        if stripped:
            raw_lines.append(stripped)

    def _find(title: str) -> int:
        try:
            return raw_lines.index(title)
        except ValueError as exc:
            raise ValueError(f"ABACUS STRU missing section: {title}") from exc

    lat_idx = _find("LATTICE_CONSTANT")
    vec_idx = _find("LATTICE_VECTORS")
    pos_idx = _find("ATOMIC_POSITIONS")

    if lat_idx + 1 >= len(raw_lines):
        raise ValueError("ABACUS STRU LATTICE_CONSTANT missing value line")
    latconst = float(raw_lines[lat_idx + 1])
    scale_angstrom = latconst / ANGSTROM_TO_BOHR

    vecs: list[list[float]] = []
    for i in range(3):
        row = raw_lines[vec_idx + 1 + i].split()
        if len(row) < 3:
            raise ValueError("ABACUS STRU LATTICE_VECTORS requires 3 floats per line")
        vecs.append([float(row[0]), float(row[1]), float(row[2])])
    cell_ang = np.asarray(vecs, dtype=np.float32) * np.float32(scale_angstrom)

    if pos_idx + 1 >= len(raw_lines):
        raise ValueError("ABACUS STRU ATOMIC_POSITIONS missing mode line")
    mode = raw_lines[pos_idx + 1].strip().lower()
    is_direct = mode.startswith("d")

    cursor = pos_idx + 2
    zs: list[int] = []
    pos_blocks: list[np.ndarray] = []
    while cursor < len(raw_lines):
        sym = raw_lines[cursor].split()[0]
        cursor += 1
        if cursor >= len(raw_lines):
            break
        cursor += 1  # skip mag line
        if cursor >= len(raw_lines):
            raise ValueError("ABACUS STRU atomic positions truncated (missing atom count)")
        try:
            atom_num = int(raw_lines[cursor].split()[0])
        except ValueError as exc:
            raise ValueError(f"ABACUS STRU invalid atom count line: {raw_lines[cursor]!r}") from exc
        cursor += 1

        coords: list[list[float]] = []
        for _ in range(atom_num):
            if cursor >= len(raw_lines):
                raise ValueError("ABACUS STRU atomic positions truncated (missing coordinates)")
            parts = raw_lines[cursor].split()
            if len(parts) < 3:
                raise ValueError(f"ABACUS STRU invalid coordinate line: {raw_lines[cursor]!r}")
            coords.append([float(parts[0]), float(parts[1]), float(parts[2])])
            cursor += 1

        coord_arr = np.asarray(coords, dtype=np.float32)
        if is_direct:
            pos_cart = coord_arr @ cell_ang
        else:
            pos_cart = coord_arr * np.float32(scale_angstrom)
        pos_blocks.append(pos_cart)

        try:
            z_val = int(Element(sym).Z)
        except Exception as exc:
            raise ValueError(f"ABACUS STRU unknown element symbol: {sym}") from exc
        zs.extend([z_val] * atom_num)

    if not pos_blocks:
        raise ValueError("ABACUS STRU parsed zero atoms")
    pos_ang = np.concatenate(pos_blocks, axis=0).astype(np.float32)
    z = np.asarray(zs, dtype=np.int64)
    if pos_ang.shape != (z.shape[0], 3):
        raise ValueError("ABACUS STRU parsed atom count mismatch")
    return z, pos_ang, cell_ang


def _load_pymatgen_structure_any(path: Path) -> Any:
    """Load a periodic pymatgen Structure from POSCAR/CIF/STRU/etc.

    - STRU is parsed with a local parser.
    - Other formats are loaded via ``Structure.from_file``.
    - If pymatgen cannot parse the file, fall back to ASE (if available).
    """
    from pymatgen.core.structure import Structure  # type: ignore[import-not-found]

    if path.name == "STRU" or path.suffix.lower() == ".stru":
        z, pos_ang, cell_ang = _parse_abacus_stru(path)
        return Structure(lattice=cell_ang, species=z.tolist(), coords=pos_ang, coords_are_cartesian=True)

    try:
        return Structure.from_file(str(path))
    except Exception:
        try:
            from ase.io import read as ase_read  # type: ignore[import-not-found]
        except Exception as exc:
            raise ValueError(
                f"pymatgen failed to parse structure file: {path}. "
                "Install ase to enable fallback parsing."
            ) from exc

        atoms = ase_read(str(path))
        cell_ang = np.asarray(atoms.cell.array, dtype=np.float32)
        if cell_ang.shape != (3, 3):
            raise ValueError(f"ASE parsed {path} but cell has shape {cell_ang.shape}, expected (3, 3)")
        det = float(np.linalg.det(cell_ang))
        if not np.isfinite(det) or abs(det) < 1e-8:
            raise ValueError(
                f"ASE parsed {path} but did not provide a valid periodic cell (det={det}); "
                "use CIF/POSCAR/STRU for periodic structures."
            )
        z = np.asarray(atoms.numbers, dtype=np.int64)
        pos_ang = np.asarray(atoms.positions, dtype=np.float32)
        return Structure(lattice=cell_ang, species=z.tolist(), coords=pos_ang, coords_are_cartesian=True)


def _to_numpy(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        # Unbox 0-d arrays (e.g., saved dicts/scalars) into python objects.
        if value.shape == ():
            return value.item()
        return value
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return value
