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
from copy import deepcopy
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
    hamiltonian_output_npz_path: Path | None
    prediction_h: np.ndarray
    raw_output: dict[str, np.ndarray]


@dataclass(frozen=True)
class InferenceBatchSegment:
    """One graph's slice boundaries inside a merged batched inference payload."""

    num_nodes: int
    num_edges: int


@dataclass
class HamkitRunResult:
    """Compact summary of one HamKit postprocess invocation."""

    outputs: dict[str, str]
    report_path: Path
    backend_used: str
    fermi_energy: float | None = None
    valence_band_maximum: float | None = None
    electron_num: int | None = None
    fermi_energy_path: Path | None = None
    diagnostics: dict[str, Any] | None = None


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


def merge_inference_inputs(
    inference_inputs: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[InferenceBatchSegment]]:
    """Merge multiple single-graph inference inputs into one batched payload."""
    if not inference_inputs:
        raise ValueError("cannot merge an empty inference input list")
    if len(inference_inputs) == 1:
        single = dict(inference_inputs[0])
        if "batch" not in single:
            z = np.asarray(single["z"])
            single["batch"] = np.zeros(z.shape[0], dtype=np.int64)
        edge_index = np.asarray(single["edge_index"])
        return (
            single,
            [
                InferenceBatchSegment(
                    num_nodes=int(np.asarray(single["z"]).shape[0]),
                    num_edges=int(edge_index.shape[1]) if edge_index.ndim == 2 else 0,
                )
            ],
        )

    ensure_local_deps_on_path()
    from hamnet.data.dataset import HamNetData
    from torch_geometric.data import Batch

    graphs = [HamNetData.from_mapping(item, validate=False) for item in inference_inputs]
    merged = Batch.from_data_list(graphs).to_dict()
    segments = [
        InferenceBatchSegment(
            num_nodes=int(graph.z.shape[0]),
            num_edges=int(graph.edge_index.shape[1]) if getattr(graph, "edge_index", None) is not None else 0,
        )
        for graph in graphs
    ]
    return merged, segments


def split_model_outputs(
    output: dict[str, np.ndarray],
    segments: list[InferenceBatchSegment],
) -> list[dict[str, np.ndarray]]:
    """Split a merged batched model output back into one dictionary per graph."""
    if not segments:
        raise ValueError("cannot split model outputs without batch segments")
    if len(segments) == 1:
        return [dict(output)]

    total_nodes = sum(int(segment.num_nodes) for segment in segments)
    total_edges = sum(int(segment.num_edges) for segment in segments)
    num_graphs = len(segments)
    node_offsets = np.cumsum([int(segment.num_nodes) for segment in segments[:-1]], dtype=np.int64)
    edge_offsets = np.cumsum([int(segment.num_edges) for segment in segments[:-1]], dtype=np.int64)
    split_outputs = [{} for _ in segments]

    for key, value in output.items():
        array = np.asarray(value)
        if array.ndim == 0:
            raise ValueError(f"batched output field {key!r} must have rank >= 1, got scalar")
        axis0 = int(array.shape[0])
        if axis0 == total_nodes:
            parts = np.split(array, node_offsets.tolist(), axis=0)
        elif axis0 == total_edges:
            parts = np.split(array, edge_offsets.tolist(), axis=0)
        elif axis0 == num_graphs:
            parts = [array[index : index + 1] for index in range(num_graphs)]
        else:
            raise ValueError(
                f"cannot split batched output field {key!r}: leading dimension {axis0} "
                f"does not match total_nodes={total_nodes}, total_edges={total_edges}, or num_graphs={num_graphs}"
            )
        for item, part in zip(split_outputs, parts):
            item[key] = np.asarray(part)
    return split_outputs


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
    return PredictionArtifacts(
        prediction_hamiltonian_path=pred_path.resolve(),
        graph_data_path=graph_path.resolve(),
        hamiltonian_output_npz_path=None,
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
    task_options: dict[str, Any] | None = None,
) -> HamkitRunResult:
    """Run HamKit postprocessing in an isolated interpreter per invocation."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    request = {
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
    }
    if task_options:
        request["task_options"] = dict(task_options)
    payload = _run_hamkit_postprocess_subprocess(
        request=request,
        output_dir=output_dir,
    )
    outputs = payload.get("outputs")
    report_path = payload.get("report_path")
    if not isinstance(outputs, dict) or report_path in (None, ""):
        raise RuntimeError("hamkit subprocess returned an invalid result payload")
    fermi_energy_path = payload.get("fermi_energy_path")
    report = Path(str(report_path)).expanduser().resolve()
    diagnostics = payload.get("diagnostics")
    if not isinstance(diagnostics, dict):
        diagnostics = _load_hamkit_report_diagnostics(report)
    return HamkitRunResult(
        outputs={str(key): str(value) for key, value in outputs.items()},
        report_path=report,
        backend_used=str(payload.get("backend_used") or "pyatb"),
        fermi_energy=_float_or_none(payload.get("fermi_energy")),
        valence_band_maximum=_float_or_none(payload.get("valence_band_maximum")),
        electron_num=_int_or_none(payload.get("electron_num")),
        fermi_energy_path=(
            Path(str(fermi_energy_path)).expanduser().resolve()
            if fermi_energy_path not in (None, "")
            else None
        ),
        diagnostics=diagnostics,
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
    task_options: dict[str, Any] | None = None,
) -> HamkitRunResult:
    """Execute one HamKit postprocess call inside the current interpreter."""
    ensure_local_deps_on_path()
    _ensure_mpi4py_or_stub()
    symbols = _import_hamkit_symbols()
    PostprocessConfig = symbols["PostprocessConfig"]
    HamGNNPostProcessor = symbols["HamGNNPostProcessor"]

    normalized_tasks = _normalize_hamkit_tasks(tasks)
    task_options = task_options or {}
    cfg = PostprocessConfig(output_dir=str(output_dir))
    cfg.tasks = normalized_tasks
    cfg.ham_type = ham_type
    cfg.model_id = model_id
    _configure_hamkit_top_level_options(cfg, task_options)
    _configure_hamkit_band(cfg, structure_path=structure_path, graph_data_path=graph_data_path)
    _configure_hamkit_fermi_options(cfg, task_options)
    if _should_calculate_fermi_energy(normalized_tasks):
        _apply_default_hamkit_fermi_guess(cfg, task_options)
    fermi_metadata = _calculate_hamkit_fermi_energy(
        cfg=cfg,
        processor_cls=HamGNNPostProcessor,
        prediction_hamiltonian_path=prediction_hamiltonian_path,
        graph_data_path=graph_data_path,
        structure_path=structure_path,
        ham_type=ham_type,
        tasks=normalized_tasks,
    )
    if fermi_metadata.get("fermi_energy") is not None:
        _apply_hamkit_fermi_energy(cfg, float(fermi_metadata["fermi_energy"]))
    electron_num = _int_or_none(fermi_metadata.get("electron_num"))
    if electron_num is None and _should_infer_electron_num_for_tasks(normalized_tasks):
        electron_num = _infer_hamkit_electron_num(graph_data_path=graph_data_path, ham_type=ham_type)
    task_options = _ensure_polarization_valence_e_options(
        task_options,
        tasks=normalized_tasks,
        graph_data_path=graph_data_path,
        ham_type=ham_type,
    )
    _configure_hamkit_task_options(
        cfg,
        task_options,
        electron_num=electron_num,
    )

    run_tasks = [task for task in normalized_tasks if task != "fermi_energy"]
    if not run_tasks:
        return HamkitRunResult(
            outputs={"fermi_energy": str(fermi_metadata["path"])},
            report_path=Path(str(fermi_metadata["report_path"])),
            backend_used="pyatb",
            fermi_energy=_float_or_none(fermi_metadata.get("fermi_energy")),
            valence_band_maximum=_float_or_none(fermi_metadata.get("valence_band_maximum")),
            electron_num=electron_num,
            fermi_energy_path=Path(str(fermi_metadata["path"])),
            diagnostics=None,
        )

    cfg.tasks = run_tasks

    processor = HamGNNPostProcessor(config=cfg)
    result = processor.run(
        str(prediction_hamiltonian_path),
        str(graph_data_path),
        str(structure_path) if structure_path else None,
    )
    outputs = {str(key): str(value) for key, value in result.outputs.items()}
    if fermi_metadata.get("path") is not None:
        outputs["fermi_energy"] = str(fermi_metadata["path"])
    report_path = Path(result.report_path)
    return HamkitRunResult(
        outputs=outputs,
        report_path=report_path,
        backend_used="pyatb",
        fermi_energy=_float_or_none(fermi_metadata.get("fermi_energy")),
        valence_band_maximum=_float_or_none(fermi_metadata.get("valence_band_maximum")),
        electron_num=electron_num,
        fermi_energy_path=Path(str(fermi_metadata["path"])) if fermi_metadata.get("path") is not None else None,
        diagnostics=_load_hamkit_report_diagnostics(report_path),
    )


def _load_hamkit_report_diagnostics(report_path: Path | str | None) -> dict[str, Any] | None:
    if report_path in (None, ""):
        return None
    try:
        payload = json.loads(Path(str(report_path)).expanduser().read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    diagnostics = payload.get("diagnostics")
    if isinstance(diagnostics, dict):
        return diagnostics
    return None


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


def _normalize_hamkit_tasks(tasks: list[str]) -> list[str]:
    """Normalize task names while preserving user order."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in tasks:
        task = str(raw).strip().lower().replace("-", "_")
        if task == "dos":
            task = "pdos"
        elif task == "optical":
            task = "optical_conductivity"
        if not task or task in seen:
            continue
        out.append(task)
        seen.add(task)
    return out


def _configure_hamkit_top_level_options(cfg: Any, task_options: dict[str, Any]) -> None:
    if task_options.get("nspin") not in (None, "") and hasattr(cfg, "nspin"):
        cfg.nspin = int(task_options["nspin"])
    orbital_paths = task_options.get("orbital_paths", task_options.get("orb"))
    if orbital_paths not in (None, "") and hasattr(cfg, "orbital_paths"):
        cfg.orbital_paths = [str(item) for item in _coerce_sequence(orbital_paths, field="orbital_paths")]
    if task_options.get("openmx_optpao_set") not in (None, "") and hasattr(cfg, "openmx_optpao_set"):
        cfg.openmx_optpao_set = _coerce_openmx_optpao_set(task_options["openmx_optpao_set"])


def _coerce_openmx_optpao_set(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if "=" not in text:
            return int(text)
        out: dict[str, int] = {}
        for item in text.split(","):
            if not item.strip():
                continue
            key, raw_val = item.split("=", 1)
            out[key.strip()] = int(raw_val.strip())
        return out
    return value


def _should_infer_electron_num_for_tasks(tasks: list[str]) -> bool:
    return any(task in {"optical_conductivity", "polarization"} for task in tasks)


def _infer_hamkit_electron_num(*, graph_data_path: Path, ham_type: str) -> int:
    from .prepare import load_graph_data_any

    graph = load_graph_data_any(graph_data_path)
    z = np.asarray(graph.get("z"), dtype=np.int64).reshape(-1)
    if z.size == 0:
        raise ValueError("cannot infer occupied bands without graph atomic numbers")
    return _count_valence_electrons(z=z, ham_type=ham_type)


def _ensure_polarization_valence_e_options(
    task_options: dict[str, Any],
    *,
    tasks: list[str],
    graph_data_path: Path,
    ham_type: str,
) -> dict[str, Any]:
    if "polarization" not in tasks:
        return task_options
    section = _hamkit_option_section(task_options, "polarization")
    raw_valence = section.get("valence_e")
    if raw_valence not in (None, "") and not (
        isinstance(raw_valence, str) and raw_valence.strip().lower() == "auto"
    ):
        return task_options
    updated = deepcopy(task_options)
    polarization = _hamkit_option_section(updated, "polarization")
    polarization["valence_e"] = _infer_polarization_valence_e(graph_data_path=graph_data_path, ham_type=ham_type)
    updated["polarization"] = polarization
    return updated


def _infer_polarization_valence_e(*, graph_data_path: Path, ham_type: str) -> list[float]:
    from .prepare import load_graph_data_any

    graph = load_graph_data_any(graph_data_path)
    z = np.asarray(graph.get("z"), dtype=np.int64).reshape(-1)
    if z.size == 0:
        raise ValueError("polarization requires valence_e, and graph_data has no atomic numbers to infer it")
    valence_map = _valence_map_for_ham_type(ham_type)
    species_order: list[int] = []
    for atomic_number in z.tolist():
        z_int = int(atomic_number)
        if z_int not in species_order:
            species_order.append(z_int)
    missing = [z_int for z_int in species_order if z_int not in valence_map]
    if missing:
        raise KeyError(f"missing valence electron mapping for polarization species: {missing} (ham_type={ham_type})")
    return [float(valence_map[z_int]) for z_int in species_order]


def _calculate_hamkit_fermi_energy(
    *,
    cfg: Any,
    processor_cls: Any,
    prediction_hamiltonian_path: Path,
    graph_data_path: Path,
    structure_path: Path | None,
    ham_type: str,
    tasks: list[str],
) -> dict[str, Any]:
    """Run HamKit's Fermi-energy task before downstream physics tasks."""
    if not _should_calculate_fermi_energy(tasks):
        return {}

    from .prepare import load_graph_data_any

    graph = load_graph_data_any(graph_data_path)
    z = np.asarray(graph.get("z"), dtype=np.int64).reshape(-1)
    if z.size == 0:
        raise ValueError("cannot calculate Fermi energy without graph atomic numbers")
    electron_num = _count_valence_electrons(z=z, ham_type=ham_type)

    if not hasattr(cfg, "fermi_energy"):
        raise RuntimeError("installed HamKit does not expose PostprocessConfig.fermi_energy")

    cfg.fermi_energy.electron_num = float(electron_num)
    if getattr(cfg.fermi_energy, "grid", None) is None:
        cfg.fermi_energy.grid = (8, 8, 8)
    cfg.tasks = ["fermi_energy"]

    processor = processor_cls(config=cfg)
    result = processor.run(
        str(prediction_hamiltonian_path),
        str(graph_data_path),
        str(structure_path) if structure_path else None,
    )
    fermi_dir_raw = result.outputs.get("fermi_energy")
    if not fermi_dir_raw:
        raise RuntimeError("HamKit Fermi-energy task completed without an output directory")
    fermi_dir = Path(str(fermi_dir_raw)).expanduser().resolve()
    fermi_path = fermi_dir / "fermi_energy.dat"
    parsed = _parse_hamkit_fermi_energy_file(fermi_path)
    if parsed.get("fermi_energy") is None:
        raise RuntimeError(f"failed to parse HamKit Fermi energy from {fermi_path}")
    parsed.update(
        {
            "path": fermi_path,
            "output_dir": fermi_dir,
            "report_path": Path(result.report_path).expanduser().resolve(),
            "electron_num": int(electron_num),
            "grid": tuple(int(item) for item in getattr(cfg.fermi_energy, "grid", (8, 8, 8))),
            "temperature": float(getattr(cfg.fermi_energy, "temperature", 0.01)),
            "epsilon": float(getattr(cfg.fermi_energy, "epsilon", 1.0e-6)),
        }
    )
    logger.info(
        "hamkit fermi energy | dir=%s | electrons=%d | ef=%.9f eV",
        fermi_dir,
        int(electron_num),
        float(parsed["fermi_energy"]),
    )
    return parsed


def _should_calculate_fermi_energy(tasks: list[str]) -> bool:
    if not tasks:
        return False
    # Calculate E_F for HamKit tasks that use a fermi_energy reference.
    fermi_reference_tasks = {
        "fermi_energy",
        "band",
        "band_structure",
        "berry",
        "berry_curvature",
        "bandunfolding",
        "bandunfolding_spin_texture",
        "bandunfolding_spintexture",
        "fermi_surface",
        "boltz_transport",
        "transport",
        "effective_mass",
        "mass",
        "pdos",
        "fat_band",
        "fatband",
        "spin_texture",
        "spintexture",
        "ahc",
        "chern",
        "chern_number",
        "chirality",
        "second_harmonic_generation",
        "shg",
    }
    return any(task in fermi_reference_tasks for task in tasks)


def _apply_hamkit_fermi_energy(cfg: Any, fermi_energy: float) -> None:
    """Use the computed Fermi energy as the reference for all HamKit tasks."""
    for value in vars(cfg).values():
        if value is getattr(cfg, "fermi_energy", None):
            continue
        if hasattr(value, "fermi_energy"):
            setattr(value, "fermi_energy", float(fermi_energy))


def _configure_hamkit_fermi_options(cfg: Any, task_options: dict[str, Any]) -> None:
    """Apply shared Fermi-energy solver options before the Fermi task runs."""
    section = _hamkit_option_section(task_options, "fermi_energy")
    if not section or not hasattr(cfg, "fermi_energy"):
        return
    if section.get("grid") not in (None, ""):
        cfg.fermi_energy.grid = _coerce_int_tuple3(section["grid"], field="fermi_energy.grid")
    for attr in ("temperature", "epsilon", "fermi_energy"):
        if section.get(attr) not in (None, ""):
            value = section[attr]
            if attr == "fermi_energy":
                value = _normalize_hamkit_fermi_guess(value)
            setattr(cfg.fermi_energy, attr, value)


def _apply_default_hamkit_fermi_guess(cfg: Any, task_options: dict[str, Any]) -> None:
    """Default HamKit's Fermi solver to its spectrum-derived initial guess."""
    if not hasattr(cfg, "fermi_energy"):
        return
    section = _hamkit_option_section(task_options, "fermi_energy")
    if section.get("fermi_energy") in (None, ""):
        cfg.fermi_energy.fermi_energy = "Auto"


def _normalize_hamkit_fermi_guess(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "Auto"
    return value


def _configure_hamkit_task_options(
    cfg: Any,
    task_options: dict[str, Any],
    *,
    electron_num: int | None,
) -> None:
    """Configure HamKit task sub-configs without clobbering HamKit defaults."""
    effective_mass = _hamkit_option_section(task_options, "effective_mass")
    if effective_mass and hasattr(cfg, "effective_mass"):
        if _has_hamkit_option(effective_mass, "mode"):
            cfg.effective_mass.mode = str(effective_mass["mode"]).strip().lower() or getattr(
                cfg.effective_mass, "mode", "kpoint"
            )
        if _has_hamkit_option(effective_mass, "kpoint"):
            cfg.effective_mass.kpoint = _coerce_float_tuple3(
                effective_mass["kpoint"],
                field="effective_mass.kpoint",
            )
        if _has_hamkit_option(effective_mass, "dk"):
            cfg.effective_mass.dk = float(effective_mass["dk"])
        if _has_hamkit_option(effective_mass, "carrier"):
            cfg.effective_mass.carrier = str(effective_mass["carrier"]).strip().lower()
        if _has_hamkit_option(effective_mass, "band_index"):
            cfg.effective_mass.band_index = int(effective_mass["band_index"])
        if _has_hamkit_option(effective_mass, "fermi_energy"):
            cfg.effective_mass.fermi_energy = _normalize_hamkit_fermi_guess(effective_mass["fermi_energy"])
        if _has_hamkit_option(effective_mass, "edge_target"):
            cfg.effective_mass.edge_target = str(effective_mass["edge_target"]).strip().lower()
        if _has_hamkit_option(effective_mass, "search_grid"):
            cfg.effective_mass.search_grid = _coerce_int_tuple3(
                effective_mass["search_grid"],
                field="effective_mass.search_grid",
            )
        if _has_hamkit_option(effective_mass, "gap_tolerance"):
            cfg.effective_mass.gap_tolerance = float(effective_mass["gap_tolerance"])
        if _has_hamkit_option(effective_mass, "refine_extrema"):
            cfg.effective_mass.refine_extrema = _coerce_bool(effective_mass["refine_extrema"])
        if _has_hamkit_option(effective_mass, "refine_max_iter"):
            cfg.effective_mass.refine_max_iter = int(effective_mass["refine_max_iter"])
        if _has_hamkit_option(effective_mass, "refine_step_tolerance"):
            cfg.effective_mass.refine_step_tolerance = float(effective_mass["refine_step_tolerance"])
        if _has_hamkit_option(effective_mass, "enumerate_valleys"):
            cfg.effective_mass.enumerate_valleys = _coerce_bool(effective_mass["enumerate_valleys"])
        if _has_hamkit_option(effective_mass, "valley_energy_tolerance"):
            cfg.effective_mass.valley_energy_tolerance = float(effective_mass["valley_energy_tolerance"])

    boltz = _hamkit_option_section(task_options, "boltz_transport")
    if hasattr(cfg, "boltz_transport"):
        if electron_num is not None and boltz.get("electron_num") in (None, ""):
            cfg.boltz_transport.electron_num = float(electron_num)
        elif boltz.get("electron_num") not in (None, ""):
            cfg.boltz_transport.electron_num = float(boltz["electron_num"])
        if _has_hamkit_option(boltz, "fermi_energy"):
            cfg.boltz_transport.fermi_energy = _normalize_hamkit_fermi_guess(boltz["fermi_energy"])
        if _has_hamkit_option(boltz, "transport_coeff_cal"):
            cfg.boltz_transport.transport_coeff_cal = _coerce_bool(boltz["transport_coeff_cal"])
        if _has_hamkit_option(boltz, "effective_mass_cal"):
            cfg.boltz_transport.effective_mass_cal = _coerce_bool(boltz["effective_mass_cal"])
        if _has_hamkit_option(boltz, "transport_method"):
            cfg.boltz_transport.transport_method = str(boltz["transport_method"]).strip().upper() or "CRTA"
        if _has_hamkit_option(boltz, "grid"):
            cfg.boltz_transport.grid = _coerce_int_tuple3(boltz["grid"], field="boltz_transport.grid")
        if _has_hamkit_option(boltz, "delta_mu_range"):
            cfg.boltz_transport.delta_mu_range = _coerce_float_tuple2(
                boltz["delta_mu_range"],
                field="boltz_transport.delta_mu_range",
            )
        if _has_hamkit_option(boltz, "mu_step"):
            cfg.boltz_transport.mu_step = float(boltz["mu_step"])
        if _has_hamkit_option(boltz, "temperature_range"):
            cfg.boltz_transport.temperature_range = _coerce_float_tuple2(
                boltz["temperature_range"],
                field="boltz_transport.temperature_range",
            )
        if _has_hamkit_option(boltz, "temperature_step"):
            cfg.boltz_transport.temperature_step = float(boltz["temperature_step"])
        if _has_hamkit_option(boltz, "eta"):
            cfg.boltz_transport.eta = float(boltz["eta"])
        if _has_hamkit_option(boltz, "window_policy") and hasattr(cfg.boltz_transport, "window_policy"):
            cfg.boltz_transport.window_policy = str(boltz["window_policy"]).strip().lower() or getattr(
                cfg.boltz_transport, "window_policy", "none"
            )
        if _has_hamkit_option(boltz, "relax_time"):
            cfg.boltz_transport.relax_time = float(boltz["relax_time"])
        if _has_hamkit_option(boltz, "def_pot"):
            cfg.boltz_transport.def_pot = float(boltz["def_pot"])
        if _has_hamkit_option(boltz, "young_mod"):
            cfg.boltz_transport.young_mod = float(boltz["young_mod"])

    _apply_hamkit_passthrough_task_options(
        cfg,
        task_options,
        skip_sections={"effective_mass", "boltz_transport", "fermi_energy"},
    )
    _apply_hamkit_auto_occ_band_defaults(cfg, task_options, electron_num=electron_num)


def _hamkit_option_section(task_options: dict[str, Any], name: str) -> dict[str, Any]:
    value = task_options.get(name)
    if isinstance(value, dict):
        return {str(key).strip().replace("-", "_"): item for key, item in value.items()}
    return {}


def _has_hamkit_option(section: dict[str, Any], key: str) -> bool:
    return key in section and section[key] not in (None, "")


def _apply_hamkit_auto_occ_band_defaults(cfg: Any, task_options: dict[str, Any], *, electron_num: int | None) -> None:
    for section_name in ("optical_conductivity", "polarization"):
        section_cfg = getattr(cfg, section_name, None)
        if section_cfg is None or not hasattr(section_cfg, "occ_band"):
            continue
        section = _hamkit_option_section(task_options, section_name)
        if not section and section_name == "optical_conductivity":
            section = _hamkit_option_section(task_options, "optical")
        explicit_occ = _has_hamkit_option(section, "occ_band")
        current = getattr(section_cfg, "occ_band", None)
        current_is_auto = isinstance(current, str) and current.strip().lower() == "auto"
        if current_is_auto:
            if electron_num is None:
                raise ValueError(f"{section_name}.occ_band=auto requires atomic numbers in graph_data")
            section_cfg.occ_band = _derive_auto_occ_band(electron_num=electron_num, nspin=int(getattr(cfg, "nspin", 1)))
            continue
        if not explicit_occ and electron_num is not None and _int_or_none(current) in (None, 1):
            section_cfg.occ_band = _derive_auto_occ_band(electron_num=electron_num, nspin=int(getattr(cfg, "nspin", 1)))


def _derive_auto_occ_band(*, electron_num: int, nspin: int) -> int:
    if int(electron_num) <= 0:
        raise ValueError(f"cannot derive occ_band from non-positive electron count: {electron_num}")
    if int(nspin) == 1:
        return max(1, int(math.ceil(float(electron_num) / 2.0)))
    if int(nspin) == 4:
        return max(1, int(electron_num))
    raise ValueError(f"occ_band=auto is only supported for nspin=1 or nspin=4, got nspin={nspin}")


_HAMKIT_OPTION_SECTION_ALIASES = {
    "dos": "pdos",
    "fatband": "fat_band",
    "spintexture": "spin_texture",
    "bandunfolding_spintexture": "bandunfolding_spin_texture",
    "transport": "boltz_transport",
    "mass": "effective_mass",
    "chern": "chern_number",
    "shg": "second_harmonic_generation",
}

_HAMKIT_INT_TUPLE2_FIELDS = {"band_range", "nbands"}
_HAMKIT_FLOAT_TUPLE2_FIELDS = {"omega", "delta_mu_range", "temperature_range", "energy_range", "e_range"}
_HAMKIT_GRID_TUPLE3_FIELDS = {"grid", "mp_grid", "integrate_grid", "adaptive_grid", "initial_grid", "search_grid"}
_HAMKIT_FLOAT_TUPLE3_FIELDS = {"kpoint", "k_start", "k_vect", "k_vect1", "k_vect2", "k_vect3"}
_HAMKIT_BOOL_FIELDS = {
    "wf_collect",
    "generate_plot",
    "transport_coeff_cal",
    "effective_mass_cal",
    "refine_extrema",
    "enumerate_valleys",
    "e_range_relative",
}
_HAMKIT_INT_FIELDS = {
    "method",
    "occ_band",
    "band_index",
    "refine_max_iter",
    "nk1",
    "nk2",
    "nk3",
    "point_num",
    "smearing_method",
}
_HAMKIT_FLOAT_FIELDS = {
    "temperature",
    "epsilon",
    "electron_num",
    "domega",
    "de",
    "sigma",
    "eta",
    "mu_step",
    "temperature_step",
    "relax_time",
    "def_pot",
    "young_mod",
    "dk",
    "gap_tolerance",
    "refine_step_tolerance",
    "valley_energy_tolerance",
    "radius",
    "bar",
    "initial_threshold",
    "adaptive_threshold",
    "adaptive_grid_threshold",
    "absolute_error",
    "relative_error",
    "ecut",
}
_HAMKIT_FLOAT_LIST_FIELDS = {"valence_e"}


def _apply_hamkit_passthrough_task_options(
    cfg: Any,
    task_options: dict[str, Any],
    *,
    skip_sections: set[str],
) -> None:
    """Forward explicit HamKit-style task options that Hambench does not own."""
    for raw_name, raw_section in task_options.items():
        if not isinstance(raw_section, dict):
            continue
        section_name = str(raw_name).strip().lower().replace("-", "_")
        section_name = _HAMKIT_OPTION_SECTION_ALIASES.get(section_name, section_name)
        if section_name in skip_sections:
            continue
        section_cfg = getattr(cfg, section_name, None)
        if section_cfg is None:
            logger.warning("ignoring unsupported HamKit task option section: %s", raw_name)
            continue
        for raw_attr, raw_value in raw_section.items():
            attr = str(raw_attr).strip().replace("-", "_")
            if raw_value in (None, ""):
                continue
            if not hasattr(section_cfg, attr):
                logger.warning("ignoring unsupported HamKit option: %s.%s", section_name, attr)
                continue
            setattr(section_cfg, attr, _coerce_hamkit_passthrough_value(attr, raw_value))


def _coerce_hamkit_passthrough_value(attr: str, value: Any) -> Any:
    if attr == "fermi_energy":
        return _normalize_hamkit_fermi_guess(value)
    if isinstance(value, str) and value.strip().lower() == "auto" and attr in _HAMKIT_INT_FIELDS:
        return "Auto"
    if attr in _HAMKIT_BOOL_FIELDS:
        return _coerce_bool(value)
    if attr in _HAMKIT_INT_FIELDS:
        return int(value)
    if attr in _HAMKIT_FLOAT_FIELDS:
        return float(value)
    if attr in _HAMKIT_FLOAT_LIST_FIELDS:
        return [float(item) for item in _coerce_sequence(value, field=attr)]
    if attr in _HAMKIT_INT_TUPLE2_FIELDS:
        return _coerce_int_tuple2(value, field=attr)
    if attr in _HAMKIT_FLOAT_TUPLE2_FIELDS:
        return _coerce_float_tuple2(value, field=attr)
    if attr in _HAMKIT_GRID_TUPLE3_FIELDS:
        return _coerce_int_tuple3(value, field=attr)
    if attr in _HAMKIT_FLOAT_TUPLE3_FIELDS:
        return _coerce_float_tuple3(value, field=attr)
    return value


def _coerce_bool(value: Any) -> bool:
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
    return bool(value)


def _coerce_int_tuple3(value: Any, *, field: str) -> tuple[int, int, int]:
    parts = _coerce_sequence(value, field=field)
    if len(parts) != 3:
        raise ValueError(f"{field} must contain exactly 3 values")
    out = tuple(int(item) for item in parts)
    if any(item <= 0 for item in out):
        raise ValueError(f"{field} values must be positive")
    return out


def _coerce_float_tuple2(value: Any, *, field: str) -> tuple[float, float]:
    parts = _coerce_sequence(value, field=field)
    if len(parts) != 2:
        raise ValueError(f"{field} must contain exactly 2 values")
    return (float(parts[0]), float(parts[1]))


def _coerce_int_tuple2(value: Any, *, field: str) -> tuple[int, int]:
    parts = _coerce_sequence(value, field=field)
    if len(parts) != 2:
        raise ValueError(f"{field} must contain exactly 2 values")
    return (int(parts[0]), int(parts[1]))


def _coerce_float_tuple3(value: Any, *, field: str) -> tuple[float, float, float]:
    parts = _coerce_sequence(value, field=field)
    if len(parts) != 3:
        raise ValueError(f"{field} must contain exactly 3 values")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def _coerce_sequence(value: Any, *, field: str) -> list[Any]:
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        return list(value)
    raise ValueError(f"{field} must be a comma-separated string or sequence")


def _parse_hamkit_fermi_energy_file(path: Path) -> dict[str, float | None]:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        return {"fermi_energy": None, "valence_band_maximum": None}

    fermi_values: list[float] = []
    vbm_values: list[float] = []
    number = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)"
    fermi_re = re.compile(rf"fermi\s+energy\s+is\s+{number}", re.IGNORECASE)
    vbm_re = re.compile(rf"valence\s+band\s+maximum\s+is\s+{number}", re.IGNORECASE)
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        fermi_match = fermi_re.search(line)
        if fermi_match:
            fermi_values.append(float(fermi_match.group(1)))
        vbm_match = vbm_re.search(line)
        if vbm_match:
            vbm_values.append(float(vbm_match.group(1)))
    return {
        "fermi_energy": fermi_values[-1] if fermi_values else None,
        "valence_band_maximum": vbm_values[-1] if vbm_values else None,
    }


def _float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric):
        return None
    return numeric


def _int_or_none(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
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
        convention = str(kpath.get("convention", "unknown"))
        logger.info("hamkit band: using %s high-symmetry k-path", convention)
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

    for convention in ("hinuma", "latimer_munro", "setyawan_curtarolo"):
        try:
            high_symm = HighSymmKpath(structure, path_type=convention)
        except TypeError:
            if convention != "setyawan_curtarolo":
                logger.warning("hamkit band: pymatgen does not support path_type=%s", convention)
                continue
            high_symm = HighSymmKpath(structure)
        except Exception as exc:
            logger.warning("hamkit band: failed to build %s k-path (%s)", convention, exc)
            continue

        kpath = getattr(high_symm, "kpath", None)
        if not isinstance(kpath, dict):
            continue

        segments: list[list[str]] = list(kpath.get("path") or [])
        kpoints: dict[str, list[float]] = dict(kpath.get("kpoints") or {})
        if not segments or not kpoints:
            continue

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
            continue

        # PyATB expects kpoint_num_in_line length == num_nodes (last entry unused).
        if len(line_counts) != len(node_labels) - 1:
            continue
        kpoint_num_in_line = [int(x) for x in line_counts] + [1]

        return {
            "convention": convention,
            "high_symmetry_kpoint": node_kpts,
            "kpoint_num_in_line": kpoint_num_in_line,
            "kpoint_label": node_labels,
        }

    return None


def _load_structure_for_kpath(*, structure_path: Path | None, graph_data_path: Path) -> Any | None:
    if structure_path is not None:
        try:
            from .prepare import _load_pymatgen_structure_any  # type: ignore
        except Exception:
            _load_pymatgen_structure_any = None  # type: ignore[assignment]
        if _load_pymatgen_structure_any is not None:
            try:
                return _load_pymatgen_structure_any(structure_path)
            except Exception as exc:
                logger.info("hamkit band: cannot parse %s for k-path; falling back to graph_data (%s)", structure_path, exc)
        else:
            try:
                from pymatgen.core.structure import Structure  # type: ignore[import-not-found]

                return Structure.from_file(str(structure_path))
            except Exception as exc:
                logger.info("hamkit band: cannot parse %s for k-path; falling back to graph_data (%s)", structure_path, exc)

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
