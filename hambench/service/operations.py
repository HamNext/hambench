from __future__ import annotations

"""Stage job implementations used by both Slurm workers and hot infer services.

Each public stage entry point in this module is deliberately self-contained so a
job can be serialized to disk, launched elsewhere, and reconstructed safely.
"""

import json
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import DEFAULT_HAMKIT_TASKS, DEFAULT_OPENMX_MODULE
from ..integrations.hamnet import get_hamnet_schema_version
from ..md import (
    DEFAULT_MD_ACTIVATE_COMMAND,
    DEFAULT_MD_LAMMPS_EXEC,
    DEFAULT_MD_POTENTIAL_MODEL,
    DEFAULT_MD_PYTHONPATH,
    DEFAULT_MD_SNAPSHOT_COUNT,
    DEFAULT_MD_SNAPSHOT_INTERVAL_STEPS,
    DEFAULT_MD_SEED_BASE,
    DEFAULT_MD_TIMESTEP_FS,
    DEFAULT_MD_WARMUP_STEPS,
    MD_FAILURE_FILENAME,
    MD_REPORT_FILENAME,
    MDConfig,
    build_md_case_result,
    load_md_report,
    normalize_md_keys,
    run_md_simulation,
)
from ..runner.adapters import LoadedModel, inspect_model_nao_max, run_hamkit_postprocess
from ..runner.pipeline import (
    _compare_with_dft_berry_curvature,
    _compare_with_dft_hamiltonian,
    _reset_output_dir,
    _resolve_openmx_ncpus,
    _save_reference_hamiltonian,
    _write_band_comparison_plot,
    _write_band_overlay_plot,
)
from ..runner.prepare import (
    CaseInput,
    PrepareConfig,
    _expected_openmx_reference_path,
    _required_openmx_outputs,
    discover_cases,
    dump_json,
    graph_to_inference_input,
    load_graph_data_any,
    prepare_case,
)
from ..runner.adapters import load_model_any, run_model_inference, save_prediction_artifacts
from ..runner.train import run_training_job


def run_stage_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one serialized stage-job specification and return its result."""
    job_type = str(spec.get("job_type") or "").strip().lower()
    if not job_type:
        raise ValueError("stage job spec missing job_type")

    base_dir = _resolve_dir(spec.get("base_dir"), default=Path.cwd())
    job_dir = _resolve_dir(spec.get("job_dir"), default=Path.cwd())
    payload = spec.get("payload") or {}
    if not isinstance(payload, dict):
        raise TypeError("stage job payload must be a mapping")

    if job_type == "md":
        result = _run_md_job(payload, base_dir=base_dir, job_dir=job_dir)
    elif job_type == "prepare":
        result = _run_prepare_job(payload, base_dir=base_dir, job_dir=job_dir)
    elif job_type == "infer":
        result = _run_infer_job(payload, base_dir=base_dir, job_dir=job_dir)
    elif job_type == "postprocess":
        result = _run_postprocess_job(payload, base_dir=base_dir, job_dir=job_dir)
    elif job_type == "train":
        result = _run_train_job(payload, base_dir=base_dir, job_dir=job_dir)
    else:
        raise ValueError(f"unsupported stage job type: {job_type}")

    return {
        "job_type": job_type,
        "status": "success",
        "result": result,
    }


def run_stage_job_from_paths(spec_path: Path, result_path: Path) -> int:
    """Load a stage spec from disk, execute it, and write the result JSON."""
    spec_path = spec_path.resolve()
    result_path = result_path.resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    try:
        payload = run_stage_job(spec)
        dump_json(result_path, payload)
        return 0
    except Exception as exc:
        dump_json(
            result_path,
            {
                "job_type": spec.get("job_type"),
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        return 1


def _run_prepare_job(payload: dict[str, Any], *, base_dir: Path, job_dir: Path) -> dict[str, Any]:
    """Execute the prepare stage and summarize generated graph/OpenMX artifacts."""
    section = _normalize_mapping(payload.get("prepare") if isinstance(payload.get("prepare"), dict) else payload)
    case = _build_single_case(section, base_dir=base_dir)
    output_dir = _resolve_optional_path(section.get("output_dir"), base_dir=base_dir, default=job_dir / "artifacts")
    _prepare_output_dir(
        output_dir,
        protected_paths=[case.source_path, case.structure_path, case.graph_data_path],
        clean_output=section.get("clean_output"),
    )

    cfg = _build_prepare_config(section, base_dir=base_dir, case=case)
    prepared = prepare_case(case=case, workdir=output_dir, config=cfg)

    graph = prepared.raw_graph
    z = np.asarray(graph["z"]).reshape(-1) if "z" in graph else np.asarray([], dtype=np.int64)
    edge_index = np.asarray(graph["edge_index"]) if "edge_index" in graph else np.asarray([], dtype=np.int64)
    num_edges = int(edge_index.shape[1]) if edge_index.ndim == 2 else 0

    artifacts: dict[str, str] = {}
    if prepared.case.graph_data_path is not None:
        artifacts["graph_data_npz"] = str(Path(prepared.case.graph_data_path).resolve())
    if prepared.case.structure_path is not None:
        artifacts["structure"] = str(Path(prepared.case.structure_path).resolve())

    if case.structure_path is not None:
        scf_dir = (cfg.openmx_scf_dir or (output_dir / "openmx")).resolve()
        artifacts["openmx_scf_dir"] = str(scf_dir)
        dat_name = cfg.openmx_dat_file
        if dat_name is None:
            dat_candidates = sorted(scf_dir.glob("*.dat"))
            dat_name = dat_candidates[0].name if dat_candidates else "openmxDTA.dat"
        dat_path = scf_dir / dat_name
        if dat_path.exists():
            artifacts["openmx_dat"] = str(dat_path)
        for name, path in _required_openmx_outputs(scf_dir, cfg).items():
            if path.exists():
                artifacts[f"openmx_{name}"] = str(path)
        reference = _expected_openmx_reference_path(scf_dir, cfg)
        if reference.exists():
            artifacts["openmx_reference"] = str(reference)

    return {
        "case_id": prepared.case.case_id,
        "workdir": str(output_dir.resolve()),
        "notes": list(prepared.notes),
        "artifacts": artifacts,
        "graph_summary": {
            "num_atoms": int(z.shape[0]),
            "num_edges": num_edges,
            "has_h0": int("Hon0" in graph and "Hoff0" in graph),
            "has_overlap": int("Son" in graph and "Soff" in graph),
        },
    }


def _run_md_job(payload: dict[str, Any], *, base_dir: Path, job_dir: Path) -> dict[str, Any]:
    """Execute the optional MD stage for one structure."""
    section = normalize_md_keys(_normalize_mapping(payload.get("md") if isinstance(payload.get("md"), dict) else payload))
    structure_path = _resolve_required_path(
        section.get("structure_path"),
        base_dir=base_dir,
        field="structure_path",
    )
    output_dir = _resolve_optional_path(section.get("output_dir"), base_dir=base_dir, default=job_dir / "artifacts")

    config = MDConfig(
        temperature=float(section["md_temperature"]),
        temperature_index=int(section.get("md_temperature_index", 0)),
        seed=int(section.get("md_seed", section.get("md_seed_base", DEFAULT_MD_SEED_BASE))),
        timestep_fs=float(section.get("md_timestep_fs", DEFAULT_MD_TIMESTEP_FS)),
        warmup_steps=int(section.get("md_warmup_steps", DEFAULT_MD_WARMUP_STEPS)),
        snapshot_interval_steps=int(
            section.get("md_snapshot_interval_steps", DEFAULT_MD_SNAPSHOT_INTERVAL_STEPS)
        ),
        snapshot_count=int(section.get("md_snapshot_count", DEFAULT_MD_SNAPSHOT_COUNT)),
        lammps_exec=_resolve_optional_path(section.get("md_lammps_exec"), base_dir=base_dir, default=None)
        or DEFAULT_MD_LAMMPS_EXEC,
        potential_model_path=_resolve_optional_path(
            section.get("md_potential_model", section.get("md_potential_path")),
            base_dir=base_dir,
            default=None,
        )
        or DEFAULT_MD_POTENTIAL_MODEL,
        activate_command=str(section.get("md_activate_command", DEFAULT_MD_ACTIVATE_COMMAND)),
        pythonpath=(
            str(section["md_pythonpath"])
            if section.get("md_pythonpath") not in (None, "")
            else DEFAULT_MD_PYTHONPATH
        ),
    )
    case_id = str(section.get("case_id") or structure_path.stem or "case")
    shared_report = _ensure_md_sampling_report(
        structure_path=structure_path,
        output_dir=output_dir,
        config=config,
        clean_output=section.get("clean_output"),
    )
    return build_md_case_result(
        shared_report,
        snapshot_index=int(section.get("md_snapshot_index", 0)),
        case_id=case_id,
    )


def _run_postprocess_job(payload: dict[str, Any], *, base_dir: Path, job_dir: Path) -> dict[str, Any]:
    """Execute HamKit postprocessing and optional DFT comparison generation."""
    section = _normalize_mapping(payload.get("postprocess") if isinstance(payload.get("postprocess"), dict) else payload)
    prediction_hamiltonian_path = _resolve_required_path(
        section.get("prediction_hamiltonian_path"),
        base_dir=base_dir,
        field="prediction_hamiltonian_path",
    )
    graph_data_path = _resolve_required_path(section.get("graph_data_path"), base_dir=base_dir, field="graph_data_path")
    structure_path = _resolve_optional_path(section.get("structure_path"), base_dir=base_dir, default=None)
    output_dir = _resolve_optional_path(section.get("output_dir"), base_dir=base_dir, default=job_dir / "artifacts")
    raw_graph_data_path = _resolve_optional_path(section.get("raw_graph_data_path"), base_dir=base_dir, default=None)
    clean_root_dir = output_dir.parent if output_dir.name == "nn" else output_dir

    _prepare_output_dir(
        clean_root_dir,
        protected_paths=[prediction_hamiltonian_path, graph_data_path, raw_graph_data_path, structure_path],
        clean_output=section.get("clean_output"),
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = _parse_tasks(section.get("tasks", list(DEFAULT_HAMKIT_TASKS)))
    ham_type = str(section.get("ham_type", "openmx"))
    model_id = str(section.get("model_id", "service-postprocess"))
    result = run_hamkit_postprocess(
        prediction_hamiltonian_path=prediction_hamiltonian_path,
        graph_data_path=graph_data_path,
        structure_path=structure_path,
        output_dir=output_dir,
        ham_type=ham_type,
        tasks=tasks,
        model_id=model_id,
    )
    artifacts = {f"task_{key}": value for key, value in result.outputs.items()}
    artifacts["hamkit_report"] = str(result.report_path.resolve())
    response: dict[str, Any] = {
        "output_dir": str(output_dir.resolve()),
        "backend_used": result.backend_used,
        "tasks": tasks,
        "outputs": result.outputs,
        "artifacts": artifacts,
    }

    openmx_scf_max_iter = int(section.get("openmx_scf_max_iter", 0) or 0)
    if openmx_scf_max_iter > 0 and raw_graph_data_path is not None and raw_graph_data_path.exists():
        raw_graph = load_graph_data_any(raw_graph_data_path)
        if "hamiltonian" in raw_graph:
            compare_root = output_dir.parent / "comparison"
            hamiltonian_compare_dir = compare_root / "hamiltonian"
            band_compare_dir = compare_root / "band"
            berry_compare_dir = compare_root / "berry"
            dft_output_dir = output_dir.parent / "dft"
            prediction_h = np.load(prediction_hamiltonian_path, allow_pickle=False)

            dft_hamiltonian_path = _save_reference_hamiltonian(
                raw_graph,
                hamiltonian_compare_dir / "dft_hamiltonian_reference.npy",
            )
            comparison = _compare_with_dft_hamiltonian(
                raw_graph=raw_graph,
                prediction_h=prediction_h,
                ham_type=ham_type,
                out_dir=hamiltonian_compare_dir,
            )
            artifacts["dft_hamiltonian_reference"] = str(dft_hamiltonian_path.resolve())
            artifacts["dft_hamiltonian_comparison_npz"] = str(Path(comparison["npz_path"]).resolve())
            artifacts["dft_hamiltonian_comparison_json"] = str(Path(comparison["json_path"]).resolve())
            if comparison.get("heatmap_path") is not None:
                artifacts["hamiltonian_heatmap_plot"] = str(Path(comparison["heatmap_path"]).resolve())
            if comparison.get("scatter_path") is not None:
                artifacts["hamiltonian_scatter_plot"] = str(Path(comparison["scatter_path"]).resolve())
            response.setdefault("metrics", {})["dft_hamiltonian"] = comparison["metrics"]

            dft_tasks = [
                task_name
                for task_name in ("band", "berry")
                if any(str(task).strip().lower() == task_name for task in tasks)
            ]
            if dft_tasks:
                dft_result = run_hamkit_postprocess(
                    prediction_hamiltonian_path=dft_hamiltonian_path,
                    graph_data_path=graph_data_path,
                    structure_path=structure_path,
                    output_dir=dft_output_dir,
                    ham_type=ham_type,
                    tasks=dft_tasks,
                    model_id="openmx_dft",
                )
                artifacts["hamkit_dft_report"] = str(dft_result.report_path.resolve())
                for task_name, task_path in dft_result.outputs.items():
                    artifacts[f"hamkit_dft_{task_name}"] = task_path
                response["dft_outputs"] = dft_result.outputs

                predicted_band_dir = result.outputs.get("band")
                dft_band_dir = dft_result.outputs.get("band")
                if predicted_band_dir and dft_band_dir:
                    band_compare_path = _write_band_comparison_plot(
                        predicted_band_dir=Path(predicted_band_dir),
                        dft_band_dir=Path(dft_band_dir),
                        out_path=band_compare_dir / "band_comparison.png",
                    )
                    band_overlay_path = _write_band_overlay_plot(
                        predicted_band_dir=Path(predicted_band_dir),
                        dft_band_dir=Path(dft_band_dir),
                        out_path=band_compare_dir / "band_overlay.png",
                    )
                    artifacts["band_comparison_plot"] = str(band_compare_path.resolve())
                    artifacts["band_overlay_plot"] = str(band_overlay_path.resolve())

                predicted_berry_dir = result.outputs.get("berry")
                dft_berry_dir = dft_result.outputs.get("berry")
                if predicted_berry_dir and dft_berry_dir:
                    berry_comparison = _compare_with_dft_berry_curvature(
                        predicted_berry_dir=Path(predicted_berry_dir),
                        dft_berry_dir=Path(dft_berry_dir),
                        out_dir=berry_compare_dir,
                    )
                    artifacts["dft_berry_comparison_npz"] = str(Path(berry_comparison["npz_path"]).resolve())
                    artifacts["dft_berry_comparison_json"] = str(Path(berry_comparison["json_path"]).resolve())
                    artifacts["berry_heatmap_plot"] = str(Path(berry_comparison["heatmap_path"]).resolve())
                    response.setdefault("metrics", {})["dft_berry"] = berry_comparison["metrics"]

    return response


def _run_train_job(payload: dict[str, Any], *, base_dir: Path, job_dir: Path) -> dict[str, Any]:
    """Execute HamNet training from prepared graph files."""
    section = _normalize_mapping(payload.get("train") if isinstance(payload.get("train"), dict) else payload)
    output_dir = _resolve_optional_path(section.get("output_dir"), base_dir=base_dir, default=job_dir / "artifacts")
    graph_paths = _resolve_path_list(section.get("graph_data_paths"), base_dir=base_dir, field="graph_data_paths")
    model_path = _resolve_optional_path(section.get("model"), base_dir=base_dir, default=None)
    nao_max = section.get("nao_max")

    protected_paths: list[Path | None] = [model_path]
    protected_paths.extend(graph_paths)
    _prepare_output_dir(
        output_dir,
        protected_paths=protected_paths,
        clean_output=section.get("clean_output"),
    )
    return run_training_job(
        graph_paths=graph_paths,
        output_dir=output_dir,
        model_path=model_path,
        nao_max=(int(nao_max) if nao_max not in (None, "") else None),
    )


def execute_infer_payload(
    payload: dict[str, Any],
    *,
    base_dir: Path,
    job_dir: Path,
    loaded_model: LoadedModel | None = None,
) -> dict[str, Any]:
    """Execute inference, optionally reusing a model already pinned in memory."""
    section = _normalize_mapping(payload.get("infer") if isinstance(payload.get("infer"), dict) else payload)
    model_path = _resolve_required_path(
        section.get("model"),
        base_dir=base_dir,
        field="model",
    )
    output_dir = _resolve_optional_path(section.get("output_dir"), base_dir=base_dir, default=job_dir / "artifacts")
    graph_data_path = _resolve_optional_path(section.get("graph_data_path"), base_dir=base_dir, default=None)
    case = _build_single_case(section, base_dir=base_dir)

    _prepare_output_dir(
        output_dir,
        protected_paths=[case.source_path, case.structure_path, case.graph_data_path, graph_data_path, model_path],
        clean_output=section.get("clean_output"),
    )

    if graph_data_path is not None:
        raw_graph = load_graph_data_any(graph_data_path)
        inference_input = graph_to_inference_input(raw_graph)
        notes = [f"graph_data loaded from prepare stage: {graph_data_path}"]
        prepared_case = case
    else:
        prepare_cfg = _build_prepare_config(section, base_dir=base_dir, case=case)
        prepared = prepare_case(case=case, workdir=output_dir, config=prepare_cfg)
        raw_graph = prepared.raw_graph
        inference_input = prepared.inference_input
        notes = list(prepared.notes)
        prepared_case = prepared.case
    if loaded_model is not None:
        loaded = loaded_model
        device = str(loaded.device)
    else:
        device = _default_infer_device()
        loaded = load_model_any(model_path, device=device)
    pred_output = run_model_inference(
        loaded,
        inference_input=inference_input,
        device=str(loaded.device),
    )
    pred_artifacts = save_prediction_artifacts(
        pred_output,
        output_dir,
        graph_data=raw_graph,
    )

    graph = raw_graph
    z = np.asarray(graph["z"]).reshape(-1) if "z" in graph else np.asarray([], dtype=np.int64)
    edge_index = np.asarray(graph["edge_index"]) if "edge_index" in graph else np.asarray([], dtype=np.int64)
    num_edges = int(edge_index.shape[1]) if edge_index.ndim == 2 else 0

    return {
        "case_id": prepared_case.case_id,
        "output_dir": str(output_dir.resolve()),
        "model_path": str(model_path.resolve()),
        "model_kind": loaded.kind,
        "nao_max": int(loaded.nao_max),
        "device": str(loaded.device),
        "notes": notes,
        "prediction_hamiltonian_path": str(pred_artifacts.prediction_hamiltonian_path.resolve()),
        "hamiltonian_output_npz_path": str(pred_artifacts.hamiltonian_output_npz_path.resolve()),
        "graph_data_path": str(pred_artifacts.graph_data_path.resolve()),
        "structure_path": (
            str(Path(prepared_case.structure_path).resolve()) if prepared_case.structure_path is not None else None
        ),
        "artifacts": {
            "prediction_hamiltonian": str(pred_artifacts.prediction_hamiltonian_path.resolve()),
            "hamiltonian_output_npz": str(pred_artifacts.hamiltonian_output_npz_path.resolve()),
            "graph_data": str(pred_artifacts.graph_data_path.resolve()),
        },
        "graph_summary": {
            "num_atoms": int(z.shape[0]),
            "num_edges": num_edges,
            "has_overlap": int("Son" in graph and "Soff" in graph),
            "has_h0": int("Hon0" in graph and "Hoff0" in graph),
        },
    }


def _run_infer_job(payload: dict[str, Any], *, base_dir: Path, job_dir: Path) -> dict[str, Any]:
    return execute_infer_payload(payload, base_dir=base_dir, job_dir=job_dir)


def _build_single_case(payload: dict[str, Any], *, base_dir: Path) -> CaseInput:
    structure_path = _resolve_optional_path(payload.get("structure_path"), base_dir=base_dir, default=None)
    if structure_path is None:
        raise ValueError("prepare/infer job requires structure_path")

    cases = discover_cases(structure_path)
    if len(cases) != 1:
        raise ValueError(f"prepare/infer job requires exactly 1 case, got {len(cases)} from structure_path")

    case = cases[0]
    case_id_raw = payload.get("case_id")
    if case_id_raw is None:
        return case
    case_id = str(case_id_raw).strip() or case.case_id
    return CaseInput(
        case_id=case_id,
        source_path=case.source_path,
        structure_path=case.structure_path,
        graph_data_path=case.graph_data_path,
    )


def _build_prepare_config(section: dict[str, Any], *, base_dir: Path, case: CaseInput | None = None) -> PrepareConfig:
    openmx_scf_max_iter_raw = section.get("openmx_scf_max_iter")
    openmx_ifscf = bool(section.get("openmx_ifscf", False))
    cfg = PrepareConfig(
        ham_type=str(section.get("ham_type", "openmx")),
        units=dict(section.get("units", {"energy": "Hartree", "length": "Bohr"})),
        schema_version=str(section.get("schema_version", get_hamnet_schema_version())),
        openmx_scf_dir=_resolve_optional_path(section.get("openmx_scf_dir"), base_dir=base_dir, default=None),
        openmx_dat_file=section.get("openmx_dat_file"),
        openmx_read_openmx_path=_resolve_optional_path(
            section.get("openmx_read_openmx_path"),
            base_dir=base_dir,
            default=None,
        ),
        openmx_data_path=_resolve_optional_path(section.get("openmx_data_path"), base_dir=base_dir, default=None),
        openmx_nao_max=(int(section["openmx_nao_max"]) if section.get("openmx_nao_max") is not None else None),
        openmx_soc_switch=bool(section.get("openmx_soc_switch", False)),
        openmx_scf_max_iter=(
            int(openmx_scf_max_iter_raw)
            if openmx_scf_max_iter_raw is not None
            else (1 if openmx_ifscf else 0)
        ),
        openmx_ifscf=openmx_ifscf,
        openmx_system_name=section.get("openmx_system_name"),
        openmx_module=(
            str(section["openmx_module"])
            if section.get("openmx_module") not in (None, "")
            else DEFAULT_OPENMX_MODULE
        ),
        openmx_ncpus=_resolve_openmx_ncpus(section.get("openmx_ncpus")),
    )

    requires_openmx_generation = bool(case is not None and case.structure_path is not None)
    if requires_openmx_generation and cfg.openmx_nao_max is None:
        model_raw = section.get("model")
        if model_raw is None:
            raise ValueError("openmx prepare job requires openmx_nao_max or model")
        model_path = _resolve_required_path(model_raw, base_dir=base_dir, field="model")
        cfg.openmx_nao_max = int(inspect_model_nao_max(model_path))

    if requires_openmx_generation and int(cfg.openmx_nao_max or 0) not in (14, 19, 26):
        raise ValueError(
            f"openmx only supports openmx_nao_max in {{14,19,26}}, got {cfg.openmx_nao_max}"
        )
    return cfg


def _prepare_output_dir(
    output_dir: Path,
    *,
    protected_paths: list[Path | None],
    clean_output: Any,
) -> None:
    should_clean = True if clean_output is None else bool(clean_output)
    if should_clean and output_dir.exists():
        _reset_output_dir(output_dir, protected_paths=protected_paths)
    output_dir.mkdir(parents=True, exist_ok=True)


def _ensure_md_sampling_report(
    *,
    structure_path: Path,
    output_dir: Path,
    config: MDConfig,
    clean_output: Any,
) -> dict[str, Any]:
    """Materialize one shared temperature trajectory and return its report."""
    report_path = output_dir / MD_REPORT_FILENAME
    failure_path = output_dir / MD_FAILURE_FILENAME
    lock_dir = output_dir.parent / f".{output_dir.name}.lock"

    while True:
        report = _try_load_md_report(report_path)
        if report is not None:
            return report
        if failure_path.exists():
            raise RuntimeError(_read_md_failure_message(failure_path))
        try:
            lock_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            if _md_lock_is_stale(lock_dir):
                _release_md_lock(lock_dir)
                continue
            time.sleep(2.0)

    try:
        _prepare_output_dir(
            output_dir,
            protected_paths=[structure_path],
            clean_output=clean_output,
        )
        if failure_path.exists():
            failure_path.unlink()
        return run_md_simulation(
            structure_path=structure_path,
            output_dir=output_dir,
            config=config,
        )
    except Exception as exc:
        _write_json_payload(
            failure_path,
            {
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finally:
        _release_md_lock(lock_dir)


def _normalize_mapping(payload: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(key, str):
            norm = key.strip().replace("-", "_")
        else:
            norm = str(key)
        out[norm] = value
    return out


def _parse_tasks(value: Any) -> list[str]:
    if value is None:
        return list(DEFAULT_HAMKIT_TASKS)
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    raise TypeError("tasks must be a string or list")


def _default_infer_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_dir(value: Any, *, default: Path) -> Path:
    if value in (None, ""):
        return default.resolve()
    return Path(str(value)).expanduser().resolve()


def _resolve_required_path(value: Any, *, base_dir: Path, field: str) -> Path:
    if value in (None, ""):
        raise ValueError(f"missing required field: {field}")
    return _resolve_optional_path(value, base_dir=base_dir, default=None)


def _resolve_optional_path(value: Any, *, base_dir: Path, default: Path | None) -> Path | None:
    if value in (None, ""):
        return default.resolve() if default is not None else None
    path = Path(str(value).strip()).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _resolve_path_list(value: Any, *, base_dir: Path, field: str) -> list[Path]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    out: list[Path] = []
    for item in value:
        out.append(_resolve_required_path(item, base_dir=base_dir, field=field))
    return out


def _try_load_md_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return load_md_report(path)
    except Exception:
        return None


def _read_md_failure_message(path: Path) -> str:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return f"shared md trajectory failed: {path}"
    message = str(payload.get("error") or f"shared md trajectory failed: {path}")
    if payload.get("traceback"):
        return f"{message}\n{payload['traceback']}"
    return message


def _md_lock_is_stale(path: Path, *, stale_after_sec: float = 86400.0) -> bool:
    try:
        age = time.time() - path.stat().st_mtime
    except FileNotFoundError:
        return False
    return age >= float(stale_after_sec)


def _release_md_lock(path: Path) -> None:
    try:
        path.rmdir()
    except FileNotFoundError:
        return
    except OSError:
        return


def _write_json_payload(path: Path, payload: dict[str, Any]) -> None:
    temp_path = path.with_suffix(f"{path.suffix}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(path)
