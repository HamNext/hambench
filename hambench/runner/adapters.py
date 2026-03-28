from __future__ import annotations

"""Adapters between Hambench and external runtime libraries.

This module wraps HamNet model loading/inference and HamKit postprocessing so
the rest of the codebase can speak in terms of plain dictionaries and paths.
"""

import itertools
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch

from ..integrations.hamnet import write_pair_prediction_files

INT_FIELDS = {"z", "edge_index", "cell_shift", "inv_edge_idx", "batch"}
HAMNET_ARTIFACT_SUFFIX = ".hamnet.pt"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedModel:
    """A loaded inference model together with its resolved runtime metadata."""

    kind: str
    model: Any
    nao_max: int
    device: str


@dataclass
class PredictionArtifacts:
    """Files produced after Hambench serializes one HamNet inference result."""

    prediction_hamiltonian_path: Path
    graph_data_path: Path
    hamiltonian_output_npz_path: Path
    prediction_h: np.ndarray
    raw_output: dict[str, np.ndarray]


@dataclass
class HamkitRunResult:
    """Compact summary of one HamKit postprocess invocation."""

    outputs: dict[str, str]
    report_path: Path
    backend_used: str


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _vendor_root() -> Path:
    return Path(__file__).resolve().parents[1] / "vendor"


def _local_pythonpath_entries() -> list[str]:
    repo_root = _project_root()
    candidates = (
        _vendor_root(),
        repo_root / "hambench",
        repo_root / "hamnet",
        repo_root / "hamkit",
        repo_root,
    )
    entries: list[str] = []
    for candidate in candidates:
        if not candidate.exists():
            continue
        candidate_str = str(candidate)
        if candidate_str not in entries:
            entries.append(candidate_str)
    return entries


def ensure_local_deps_on_path() -> None:
    """Expose local vendor, HamNet, and HamKit packages on ``sys.path``."""
    for candidate_str in _local_pythonpath_entries():
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


def _ensure_mpi4py_or_stub() -> None:
    """Provide a serial ``mpi4py`` stub when the real package is unavailable."""
    try:
        from mpi4py import MPI  # type: ignore  # noqa: F401
        return
    except Exception:
        for key in list(sys.modules.keys()):
            if key == "mpi4py" or key.startswith("mpi4py."):
                sys.modules.pop(key, None)

    class _SerialComm:
        def Get_size(self) -> int:
            return 1

        def Get_rank(self) -> int:
            return 0

        def Barrier(self) -> None:
            return None

        def bcast(self, obj: Any, root: int = 0) -> Any:
            _ = root
            return obj

        def reduce(self, obj: Any, root: int = 0, op: Any = None) -> Any:
            _ = (root, op)
            return obj

        def allreduce(self, obj: Any, op: Any = None) -> Any:
            _ = op
            return obj

    class _SerialOp:
        @staticmethod
        def Create(fn: Any, commute: bool = False) -> None:
            _ = (fn, commute)
            return None

    class _SerialMPI:
        COMM_WORLD = _SerialComm()
        SUM = None
        Op = _SerialOp

    stub = ModuleType("mpi4py")
    stub.MPI = _SerialMPI  # type: ignore[attr-defined]
    sys.modules["mpi4py"] = stub


def load_hamnet_model(model_path: Path, device: str = "cpu") -> Any:
    """Load a HamNet inference artifact on the requested device."""
    ensure_local_deps_on_path()
    from hamnet.api import load_model

    return load_model(model_path, device=device)


def inspect_hamnet_model_nao_max(model_path: Path) -> int:
    """Read ``nao_max`` from a HamNet artifact without loading full weights."""
    ensure_local_deps_on_path()
    from hamnet.api import inspect_artifact

    meta = inspect_artifact(model_path)
    try:
        nao_max = meta["model"]["model_config"]["output"]["nao_max"]
    except Exception as exc:  # pragma: no cover - depends on artifact schema
        raise RuntimeError(f"failed to read model nao_max from artifact: {model_path}") from exc
    try:
        return int(nao_max)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"invalid nao_max in model artifact: {model_path} (nao_max={nao_max!r})") from exc


def _require_hamnet_artifact_path(model_path: Path) -> Path:
    if not model_path.name.endswith(HAMNET_ARTIFACT_SUFFIX):
        raise ValueError(
            f"unsupported model file: {model_path} "
            f"(expected HamNet artifact '{HAMNET_ARTIFACT_SUFFIX}')"
        )
    return model_path


def _infer_nao_max_from_loaded_model(model: Any) -> int:
    try:
        nao = getattr(getattr(model, "output_module", None), "nao_max", None)
        if nao is not None:
            return int(nao)
    except Exception:
        pass

    raise RuntimeError(f"failed to infer nao_max from loaded model object: {type(model)}")


def inspect_model_nao_max(model_path: Path) -> int:
    return inspect_hamnet_model_nao_max(_require_hamnet_artifact_path(model_path))


def load_model_any(model_path: Path, device: str = "cpu") -> LoadedModel:
    """Load the supported model artifact type used by Hambench."""
    model_path = _require_hamnet_artifact_path(model_path)
    normalized_device = _normalize_device_string(device)
    model = load_hamnet_model(model_path, device=normalized_device)
    return LoadedModel(
        kind="hamnet",
        model=model,
        nao_max=_infer_nao_max_from_loaded_model(model),
        device=_model_runtime_device(model, fallback=normalized_device),
    )


def run_hamnet_inference(
    model: Any,
    inference_input: dict[str, Any],
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """Run HamNet prediction and convert tensor outputs back to NumPy arrays."""
    ensure_local_deps_on_path()
    from hamnet.api import predict_hamiltonian

    model_device = _model_runtime_device(model)
    resolved_device = _normalize_device_string(device, default=model_device)
    if resolved_device != model_device:
        raise RuntimeError(
            "loaded model is already pinned to a different device: "
            f"model_device={model_device}, requested_device={resolved_device}"
        )

    torch_input = {k: _to_torch(v, key=k) for k, v in inference_input.items()}
    if resolved_device is not None:
        torch_input = {
            k: v.to(resolved_device) if isinstance(v, torch.Tensor) else v
            for k, v in torch_input.items()
        }

    out = predict_hamiltonian(model, torch_input, device=None)
    return {k: v.detach().cpu().numpy() for k, v in out.items()}


def run_model_inference(
    loaded: LoadedModel,
    *,
    inference_input: dict[str, Any],
    device: str,
) -> dict[str, np.ndarray]:
    """Dispatch inference to the concrete model backend carried by ``LoadedModel``."""
    requested_device = _normalize_device_string(device, default=loaded.device)
    if requested_device != loaded.device:
        raise RuntimeError(
            "inference request device does not match loaded model device: "
            f"loaded_device={loaded.device}, requested_device={requested_device}"
        )

    if loaded.kind != "hamnet":
        raise ValueError(f"unsupported model kind: {loaded.kind}")
    return run_hamnet_inference(loaded.model, inference_input, device=loaded.device)


def _normalize_device_string(
    device: str | torch.device | None,
    *,
    default: str | None = None,
) -> str | None:
    if device is None:
        return default
    return str(torch.device(device))


def _model_runtime_device(model: Any, *, fallback: str = "cpu") -> str:
    try:
        tensors = itertools.chain(model.parameters(), model.buffers())
        first_tensor = next(tensors, None)
        if first_tensor is not None:
            return str(first_tensor.device)
    except Exception:
        pass
    return fallback


def save_prediction_artifacts(
    output: dict[str, np.ndarray],
    out_dir: Path,
    *,
    graph_data: dict[str, Any],
) -> PredictionArtifacts:
    """Persist the prediction pair files and the raw Hamiltonian numpy output."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = out_dir / "prediction"
    graph_dir = out_dir / "graph"
    staging_dir = out_dir / "_pair_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)
    pair_output = dict(output)
    pair_output.pop("Son", None)
    pair_output.pop("Soff", None)
    pred_path_staging, graph_path_staging = write_pair_prediction_files(pair_output, graph_data, staging_dir)
    pred_path = prediction_dir / pred_path_staging.name
    graph_path = graph_dir / graph_path_staging.name
    shutil.move(str(pred_path_staging), str(pred_path))
    shutil.move(str(graph_path_staging), str(graph_path))
    shutil.rmtree(staging_dir, ignore_errors=True)
    prediction_h = np.load(pred_path, allow_pickle=False)

    out_npz = prediction_dir / "hamiltonian_output.npz"
    np.savez(out_npz, **output)
    return PredictionArtifacts(
        prediction_hamiltonian_path=pred_path.resolve(),
        graph_data_path=graph_path.resolve(),
        hamiltonian_output_npz_path=out_npz.resolve(),
        prediction_h=prediction_h,
        raw_output=output,
    )


def run_hamkit_postprocess(
    *,
    prediction_hamiltonian_path: Path,
    graph_data_path: Path,
    structure_path: Path | None,
    output_dir: Path,
    ham_type: str,
    tasks: list[str],
    model_id: str,
) -> HamkitRunResult:
    """Run HamKit postprocessing in an isolated interpreter per invocation."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = _run_hamkit_postprocess_subprocess(
        request={
            "prediction_hamiltonian_path": str(Path(prediction_hamiltonian_path).expanduser().resolve()),
            "graph_data_path": str(Path(graph_data_path).expanduser().resolve()),
            "structure_path": (
                str(Path(structure_path).expanduser().resolve())
                if structure_path not in (None, "")
                else None
            ),
            "output_dir": str(output_dir),
            "ham_type": str(ham_type),
            "tasks": [str(item) for item in tasks],
            "model_id": str(model_id),
        },
        output_dir=output_dir,
    )
    outputs = payload.get("outputs")
    report_path = payload.get("report_path")
    if not isinstance(outputs, dict) or report_path in (None, ""):
        raise RuntimeError("hamkit subprocess returned an invalid result payload")
    return HamkitRunResult(
        outputs={str(key): str(value) for key, value in outputs.items()},
        report_path=Path(str(report_path)).expanduser().resolve(),
        backend_used=str(payload.get("backend_used") or "pyatb"),
    )


def _run_hamkit_postprocess_local(
    *,
    prediction_hamiltonian_path: Path,
    graph_data_path: Path,
    structure_path: Path | None,
    output_dir: Path,
    ham_type: str,
    tasks: list[str],
    model_id: str,
) -> HamkitRunResult:
    """Execute one HamKit postprocess call inside the current interpreter."""
    ensure_local_deps_on_path()
    _ensure_mpi4py_or_stub()
    symbols = _import_hamkit_symbols()
    PostprocessConfig = symbols["PostprocessConfig"]
    HamGNNPostProcessor = symbols["HamGNNPostProcessor"]

    cfg = PostprocessConfig(output_dir=str(output_dir))
    cfg.tasks = tasks
    cfg.ham_type = ham_type
    cfg.model_id = model_id
    _configure_hamkit_band(cfg, structure_path=structure_path, graph_data_path=graph_data_path)

    processor = HamGNNPostProcessor(config=cfg)
    result = processor.run(
        str(prediction_hamiltonian_path),
        str(graph_data_path),
        str(structure_path) if structure_path else None,
    )
    _align_band_outputs_midgap(
        outputs=result.outputs,
        graph_data_path=graph_data_path,
        ham_type=ham_type,
        nspin=int(getattr(cfg, "nspin", 1)),
    )
    return HamkitRunResult(
        outputs=result.outputs,
        report_path=Path(result.report_path),
        backend_used="pyatb",
    )


def _run_hamkit_postprocess_subprocess(*, request: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    request_path, result_path = _hamkit_subprocess_ipc_paths(output_dir)
    try:
        request_path.write_text(json.dumps(request, indent=2, sort_keys=True), encoding="utf-8")
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "hambench.runner.hamkit_worker",
                "--request",
                str(request_path),
                "--result",
                str(result_path),
            ],
            cwd=str(output_dir),
            env=_subprocess_env_with_local_deps(),
            capture_output=True,
            text=True,
            check=False,
        )
        result_payload = _load_hamkit_subprocess_payload(result_path)
        if completed.returncode == 0:
            if not isinstance(result_payload, dict):
                raise RuntimeError("hamkit subprocess succeeded but did not write a result payload")
            if str(result_payload.get("status", "")).strip().lower() != "success":
                raise RuntimeError("hamkit subprocess reported success without a success payload")
            result = result_payload.get("result")
            if not isinstance(result, dict):
                raise RuntimeError("hamkit subprocess returned an invalid result payload")
            return result

        if isinstance(result_payload, dict) and result_payload.get("error"):
            detail = str(result_payload["error"])
            tb_text = str(result_payload.get("traceback") or "").strip()
            if tb_text:
                detail = f"{detail}\n{tb_text}"
            raise RuntimeError(detail)

        stderr_text = str(completed.stderr or "").strip()
        stdout_text = str(completed.stdout or "").strip()
        detail = stderr_text or stdout_text or f"exit code {completed.returncode}"
        raise RuntimeError(f"hamkit subprocess failed: {detail}")
    finally:
        request_path.unlink(missing_ok=True)
        result_path.unlink(missing_ok=True)


def _hamkit_subprocess_ipc_paths(output_dir: Path) -> tuple[Path, Path]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".request.json",
        prefix=".hambench_hamkit_",
        dir=output_dir,
        delete=False,
        encoding="utf-8",
    ) as handle:
        request_path = Path(handle.name).resolve()
    result_path = request_path.with_suffix(".result.json")
    return request_path, result_path


def _subprocess_env_with_local_deps() -> dict[str, str]:
    env = dict(os.environ)
    existing = str(env.get("PYTHONPATH") or "").strip()
    entries = list(_local_pythonpath_entries())
    if existing:
        entries.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(entries)
    return env


def _load_hamkit_subprocess_payload(result_path: Path) -> dict[str, Any] | None:
    if not result_path.exists():
        return None
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return payload
    return None


def _configure_hamkit_band(cfg: Any, *, structure_path: Path | None, graph_data_path: Path) -> None:
    """Configure HamKit band k-points.

    Prefer line-mode (high-symmetry path) when we can generate a k-path.
    Fall back to Monkhorst-Pack grid when that is not possible.
    """
    if "band" not in {t.lower() for t in getattr(cfg, "tasks", [])}:
        return

    try:
        kpath = _try_build_pymatgen_kpath(structure_path=structure_path, graph_data_path=graph_data_path)
    except Exception as exc:
        logger.warning("hamkit band: failed to build kpath; falling back to mp grid (%s)", exc)
        kpath = None

    if kpath is not None:
        cfg.band.kpoint_mode = "line"
        cfg.band.high_symmetry_kpoint = kpath["high_symmetry_kpoint"]
        cfg.band.kpoint_num_in_line = kpath["kpoint_num_in_line"]
        cfg.band.kpoint_label = kpath["kpoint_label"]
        cfg.band.generate_plot = True
        return

    cfg.band.kpoint_mode = "mp"
    if cfg.band.mp_grid is None:
        cfg.band.mp_grid = (8, 8, 8)


def _try_build_pymatgen_kpath(
    *,
    structure_path: Path | None,
    graph_data_path: Path,
    points_per_segment: int = 40,
) -> dict[str, Any] | None:
    try:
        from pymatgen.symmetry.bandstructure import HighSymmKpath  # type: ignore[import-not-found]
    except Exception:  # pragma: no cover
        return None

    structure = _load_structure_for_kpath(structure_path=structure_path, graph_data_path=graph_data_path)
    if structure is None:
        return None

    kpath = HighSymmKpath(structure).kpath
    segments: list[list[str]] = list(kpath.get("path") or [])
    kpoints: dict[str, list[float]] = dict(kpath.get("kpoints") or {})
    if not segments or not kpoints:
        return None

    points_per_segment = int(points_per_segment)
    if points_per_segment < 2:
        points_per_segment = 2

    node_labels: list[str] = []
    node_kpts: list[list[float]] = []
    line_counts: list[int] = []

    def _add_node(label: str) -> None:
        if label not in kpoints:
            raise KeyError(f"kpath missing kpoint: {label}")
        node_labels.append(str(label))
        coord = kpoints[label]
        node_kpts.append([float(coord[0]), float(coord[1]), float(coord[2])])

    for seg in segments:
        if not seg:
            continue
        if not node_labels:
            _add_node(seg[0])
        else:
            start = seg[0]
            if start != node_labels[-1]:
                # Insert a discontinuity: zero-length separator in the band plot.
                line_counts.append(1)
                _add_node(start)
        for label in seg[1:]:
            line_counts.append(points_per_segment)
            _add_node(label)

    if len(node_labels) < 2:
        return None

    # PyATB expects kpoint_num_in_line length == num_nodes (last entry unused).
    if len(line_counts) != len(node_labels) - 1:
        return None
    kpoint_num_in_line = [int(x) for x in line_counts] + [1]

    return {
        "high_symmetry_kpoint": node_kpts,
        "kpoint_num_in_line": kpoint_num_in_line,
        "kpoint_label": node_labels,
    }


def _load_structure_for_kpath(*, structure_path: Path | None, graph_data_path: Path) -> Any | None:
    if structure_path is not None:
        try:
            from .prepare import _load_pymatgen_structure_any  # type: ignore
        except Exception:
            _load_pymatgen_structure_any = None  # type: ignore[assignment]
        if _load_pymatgen_structure_any is not None:
            return _load_pymatgen_structure_any(structure_path)
        try:
            from pymatgen.core.structure import Structure  # type: ignore[import-not-found]
        except Exception:
            return None
        return Structure.from_file(str(structure_path))

    try:
        from pymatgen.core.structure import Structure  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        from .prepare import load_graph_data_any
    except Exception:
        return None

    graph = load_graph_data_any(graph_data_path)
    z = np.asarray(graph.get("z"))
    pos = np.asarray(graph.get("pos"))
    cell = np.asarray(graph.get("cell"))
    units = graph.get("units") if isinstance(graph.get("units"), dict) else {"length": "Bohr"}

    if z.ndim != 1 or pos.shape[-1] != 3:
        return None
    if cell.shape == (1, 3, 3):
        cell = cell[0]
    if cell.shape != (3, 3):
        return None

    # Values are usually in Bohr; scaling does not affect symmetry, but we keep
    # pymatgen's convention (Angstrom) for readability.
    length_unit = str(units.get("length", "Bohr")).strip().lower()
    factor = 1.0
    if length_unit in ("bohr", "au"):
        factor = 1.0 / 1.8897259886
    pos_ang = np.asarray(pos, dtype=float) * factor
    cell_ang = np.asarray(cell, dtype=float) * factor
    return Structure(lattice=cell_ang, species=z.tolist(), coords=pos_ang, coords_are_cartesian=True)


def _import_hamkit_symbols() -> dict[str, Any]:
    try:
        from hamkit.postprocess.core import HamGNNPostProcessor
        from hamkit.postprocess.types import PostprocessConfig

        return {
            "HamGNNPostProcessor": HamGNNPostProcessor,
            "PostprocessConfig": PostprocessConfig,
        }
    except Exception:
        from postprocess.core import HamGNNPostProcessor
        from postprocess.types import PostprocessConfig

        return {
            "HamGNNPostProcessor": HamGNNPostProcessor,
            "PostprocessConfig": PostprocessConfig,
        }

def _align_band_outputs_midgap(
    *,
    outputs: dict[str, str],
    graph_data_path: Path,
    ham_type: str,
    nspin: int,
) -> None:
    band_dir_raw = outputs.get("band")
    if not band_dir_raw:
        return

    band_dir = Path(band_dir_raw).resolve()
    if not (band_dir / "band.dat").exists():
        return

    try:
        from .prepare import load_graph_data_any

        graph = load_graph_data_any(graph_data_path)
        z = np.asarray(graph.get("z"), dtype=np.int64).reshape(-1)
        if z.size == 0:
            return
        _rewrite_band_outputs_midgap(
            band_dir,
            z=z,
            ham_type=ham_type,
            nspin=nspin,
        )
    except Exception as exc:
        logger.warning("hamkit band midgap alignment failed (%s)", exc)


@lru_cache(maxsize=4)
def _valence_map_for_ham_type(ham_type: str) -> dict[int, int]:
    ensure_local_deps_on_path()
    try:
        from hamkit.postprocess.utils import num_valence_abacus, num_valence_openmx
    except Exception:
        from postprocess.utils import num_valence_abacus, num_valence_openmx  # type: ignore

    ham_type_norm = str(ham_type or "").strip().lower()
    if ham_type_norm.startswith("abacus"):
        return {int(key): int(value) for key, value in num_valence_abacus.items()}
    return {int(key): int(value) for key, value in num_valence_openmx.items()}


def _count_valence_electrons(z: np.ndarray, ham_type: str) -> int:
    atomic_numbers = np.asarray(z, dtype=np.int64).reshape(-1)
    valence_map = _valence_map_for_ham_type(ham_type)
    missing = sorted({int(item) for item in atomic_numbers.tolist() if int(item) not in valence_map})
    if missing:
        raise KeyError(f"missing valence electron mapping for atomic numbers: {missing} (ham_type={ham_type})")
    return int(sum(valence_map[int(item)] for item in atomic_numbers.tolist()))


def _rewrite_band_outputs_midgap(
    band_dir: Path,
    *,
    z: np.ndarray,
    ham_type: str,
    nspin: int,
) -> float | None:
    band_dir = Path(band_dir).resolve()
    band_path = band_dir / "band.dat"
    if not band_path.exists():
        return None

    eig = np.loadtxt(band_path)
    eig = np.asarray(eig, dtype=np.float64)
    if eig.ndim == 1:
        eig = eig.reshape(-1, 1)
    if eig.ndim != 2:
        return None

    kpoint_num, band_num = int(eig.shape[0]), int(eig.shape[1])
    if kpoint_num <= 0 or band_num <= 1:
        return None

    electron_num = _count_valence_electrons(z=z, ham_type=ham_type)
    electrons_per_band = 1 if int(nspin) == 2 else 2
    occ_band = int(math.ceil(float(electron_num) / float(electrons_per_band)))
    if not (1 <= occ_band < band_num):
        raise ValueError(
            f"invalid occ_band={occ_band} derived from electrons={electron_num} "
            f"(nspin={nspin}, band_num={band_num})"
        )

    occupied = eig[:, :occ_band]
    unoccupied = eig[:, occ_band:]
    vbm = float(np.max(occupied))
    cbm = float(np.min(unoccupied))
    fermi_energy = 0.5 * (vbm + cbm)
    gap = float(cbm - vbm)

    info_lines = [
        f"{'Fermi Energy (eV):':>31}{fermi_energy:10.4f}",
        "",
        f"{'Band gap (eV):':>31}{gap:10.4f}",
        f"{'Eigenvalue of VBM (eV):':>31}{vbm:10.4f}",
        f"{'Eigenvalue of CBM (eV):':>31}{cbm:10.4f}",
    ]

    kpt_path = band_dir / "kpt.dat"
    if kpt_path.exists():
        try:
            kvec = np.loadtxt(kpt_path)
            kvec = np.asarray(kvec, dtype=np.float64)
            if kvec.ndim == 1:
                kvec = kvec.reshape(1, -1)
            if kvec.ndim == 2 and kvec.shape == (kpoint_num, 3):
                tol = 1.0e-6
                vbm_pos = np.column_stack(np.where(np.isclose(occupied, vbm, rtol=tol, atol=tol)))
                cbm_pos = np.column_stack(np.where(np.isclose(unoccupied, cbm, rtol=tol, atol=tol)))
                for idx, (ik, ib) in enumerate(vbm_pos.tolist(), start=1):
                    k = np.asarray(kvec[int(ik)], dtype=np.float64)
                    info_lines.append(
                        " VBM "
                        f"{idx} (band index and k coor):{int(ib):10d}"
                        f" {k[0]:10.6f}{k[1]:10.6f}{k[2]:10.6f}"
                    )
                for idx, (ik, ib) in enumerate(cbm_pos.tolist(), start=1):
                    k = np.asarray(kvec[int(ik)], dtype=np.float64)
                    info_lines.append(
                        " CBM "
                        f"{idx} (band index and k coor):{int(ib) + occ_band:10d}"
                        f" {k[0]:10.6f}{k[1]:10.6f}{k[2]:10.6f}"
                    )
        except Exception:
            pass

    (band_dir / "band_info.dat").write_text("\n".join(info_lines) + "\n", encoding="utf-8")
    _rewrite_band_plot_script_fermi(band_dir=band_dir, fermi_energy=fermi_energy)
    logger.info(
        "band midgap alignment | dir=%s | electrons=%d | occ_band=%d | gap=%.4f eV | fermi_midgap=%.6f eV",
        band_dir,
        int(electron_num),
        int(occ_band),
        float(gap),
        float(fermi_energy),
    )
    return float(fermi_energy)


def _rewrite_band_plot_script_fermi(*, band_dir: Path, fermi_energy: float) -> None:
    script_path = band_dir / "plot_band.py"
    if not script_path.exists():
        return

    text = script_path.read_text(encoding="utf-8")
    replacement = f"fermi_energy = {fermi_energy:.8f} # eV"
    updated, count = re.subn(r"^fermi_energy\s*=\s*.*?#\s*eV\s*$", replacement, text, flags=re.M)
    if count == 0:
        updated, count = re.subn(r"^fermi_energy\s*=\s*.*?$", replacement, text, flags=re.M)
    if count == 0:
        return

    script_path.write_text(updated, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, script_path.name],
        cwd=str(band_dir),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.warning(
            "band plot regeneration failed after midgap alignment (rc=%d): %s",
            int(result.returncode),
            (result.stderr or result.stdout).strip(),
        )


def _to_torch(value: Any, key: str) -> Any:
    if isinstance(value, torch.Tensor):
        if key in INT_FIELDS:
            return value.long()
        return value.float() if value.is_floating_point() else value
    if isinstance(value, np.ndarray):
        t = torch.from_numpy(value)
        if key in INT_FIELDS:
            return t.long()
        return t.float() if t.is_floating_point() else t
    if isinstance(value, (list, tuple)):
        arr = np.asarray(value)
        return _to_torch(arr, key)
    return value
