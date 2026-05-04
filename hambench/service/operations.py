from __future__ import annotations

"""Stage job implementations used by both Slurm workers and hot infer services.

Each public stage entry point in this module is deliberately self-contained so a
job can be serialized to disk, launched elsewhere, and reconstructed safely.
"""

import json
import re
import shutil
import tempfile
import time
import traceback
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .. import DEFAULT_HAMKIT_TASKS, DEFAULT_OPENMX_MODULE
from ..hamkit_tasks import normalize_hamkit_task_name, normalize_hamkit_tasks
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
from ..runner.adapters import HamkitRunResult, LoadedModel, inspect_model_nao_max, run_hamkit_postprocess
from ..runner.pipeline import (
    _compare_effective_mass_outputs,
    _compare_with_dft_absorption,
    _compare_with_dft_berry_curvature,
    _compare_with_dft_band_structure,
    _compare_with_dft_dos,
    _compare_with_dft_hamiltonian,
    _compare_with_dft_polarization,
    _absorption_skip_metrics_if_needed,
    _absorption_window_metadata_from_classification,
    _overlap_quality_metrics,
    _reset_output_dir,
    _resolve_openmx_ncpus,
    _save_reference_hamiltonian,
    _write_band_comparison_plot,
    _write_band_overlay_plot,
)
from ..runner.prepare import (
    CaseInput,
    PrepareConfig,
    _required_openmx_outputs,
    discover_cases,
    dump_json,
    graph_to_inference_input,
    load_graph_data_any,
    prepare_case,
)
from ..runner.adapters import load_model_any, run_model_inference, save_prediction_artifacts
from ..runner.train import run_training_job


@dataclass
class InferPreparedRequest:
    """One fully materialized infer request ready for model execution."""

    case: CaseInput
    prepared_case: CaseInput
    model_path: Path
    output_dir: Path
    raw_graph: dict[str, Any]
    inference_input: dict[str, Any]
    notes: list[str]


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
    reused_existing_openmx = _prepare_reuses_existing_openmx_outputs(case=case, config=cfg)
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
    preserved_openmx_dat = output_dir / "openmx" / "openmx.dat"
    if preserved_openmx_dat.exists():
        artifacts["openmx_dat"] = str(preserved_openmx_dat.resolve())
    if cfg.openmx_data_path is not None:
        artifacts["openmx_data_path"] = str(Path(cfg.openmx_data_path).resolve())
        pao_dir = Path(cfg.openmx_data_path).expanduser().resolve() / "PAO"
        if pao_dir.is_dir():
            artifacts["openmx_pao_dir"] = str(pao_dir.resolve())

    return {
        "case_id": prepared.case.case_id,
        "workdir": str(output_dir.resolve()),
        "notes": list(prepared.notes),
        "reused_existing_openmx_outputs": reused_existing_openmx,
        "artifacts": artifacts,
        "graph_summary": {
            "num_atoms": int(z.shape[0]),
            "num_edges": num_edges,
            "has_h0": int("Hon0" in graph and "Hoff0" in graph),
            "has_overlap": int("Son" in graph and "Soff" in graph),
        },
    }


def _prepare_reuses_existing_openmx_outputs(*, case: CaseInput, config: PrepareConfig) -> bool:
    scf_dir = config.openmx_scf_dir or case.openmx_scf_dir
    if str(case.input_source or "structure").strip().lower() != "openmx_dft" or scf_dir is None:
        return False
    return all(path.exists() for path in _required_openmx_outputs(scf_dir, config).values())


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
    effective_mass_requested = _effective_mass_requested(tasks)
    run_tasks = _tasks_without_effective_mass(tasks)
    if effective_mass_requested and not _has_task(run_tasks, "band"):
        run_tasks.append("band")
    ham_type = str(section.get("ham_type", "openmx"))
    model_id = str(section.get("model_id", "service-postprocess"))
    task_options = _hamkit_postprocess_task_options(section)
    compare_with_dft = _as_bool(section.get("compare_with_dft", False))
    with tempfile.TemporaryDirectory(prefix="hambench_postprocess_") as tmpdir:
        runtime_root = Path(tmpdir).resolve()
        compare_root = output_dir.parent / "comparison"
        hamiltonian_compare_dir = compare_root / "hamiltonian"
        band_compare_dir = compare_root / "band"
        berry_compare_dir = compare_root / "berry"
        raw_graph: dict[str, Any] | None = None
        dft_hamiltonian_path: Path | None = None
        dft_absorption_classification: dict[str, Any] | None = None
        predicted_absorption_classification: dict[str, Any] | None = None
        refined_classification_bundle: dict[str, Any] | None = None
        absorption_skip_metrics: dict[str, Any] | None = None
        skipped_tasks: list[dict[str, Any]] = []

        if raw_graph_data_path is not None and raw_graph_data_path.exists():
            raw_graph = load_graph_data_any(raw_graph_data_path)
        if _has_task(run_tasks, "optical_conductivity"):
            if compare_with_dft and raw_graph is not None and "hamiltonian" in raw_graph:
                dft_hamiltonian_path = _save_reference_hamiltonian(
                    raw_graph,
                    hamiltonian_compare_dir / "dft_hamiltonian_reference.npy",
                )
                refined_classification_bundle = _ensure_refined_electronic_classification(
                    bundle=refined_classification_bundle,
                    prediction_hamiltonian_path=prediction_hamiltonian_path,
                    dft_hamiltonian_path=dft_hamiltonian_path,
                    graph_data_path=graph_data_path,
                    structure_path=structure_path,
                    runtime_root=runtime_root,
                    compare_root=compare_root,
                    ham_type=ham_type,
                    predicted_model_id=model_id,
                    section=section,
                )
                dft_absorption_classification = _absorption_gate_classification(
                    refined_classification_bundle["dft_classification"],
                    model_id="openmx_dft",
                    source="dft_refined_electronic_classification",
                    classification_source=refined_classification_bundle.get("dft_classification_source"),
                )
                predicted_absorption_classification = _absorption_gate_classification(
                    refined_classification_bundle["predicted_classification"],
                    model_id=model_id,
                    source="predicted_refined_electronic_classification",
                    classification_source=refined_classification_bundle.get("predicted_classification_source"),
                )
            else:
                dft_absorption_classification = {
                    "enabled": False,
                    "electronic_type": "unknown",
                    "status": "missing_dft_reference",
                    "source": "dft_refined_electronic_classification",
                    "classification_basis": "hamkit_effective_mass_refined",
                }
                predicted_absorption_classification = {
                    "enabled": False,
                    "electronic_type": "unknown",
                    "status": "not_run_without_dft_reference",
                    "source": "predicted_refined_electronic_classification",
                    "classification_basis": "hamkit_effective_mass_refined",
                }
            absorption_skip_metrics = _absorption_skip_metrics_if_needed(
                dft_classification=dft_absorption_classification,
                predicted_classification=predicted_absorption_classification,
            )
            if absorption_skip_metrics is not None:
                run_tasks = _drop_task(run_tasks, "optical_conductivity")
                skipped_tasks.append(
                    {
                        "task": "optical_conductivity",
                        "status": absorption_skip_metrics.get("status", "skipped"),
                        "reason": absorption_skip_metrics.get(
                            "skip_reason",
                            "absorption requires both DFT and prediction to be nonmetal",
                        ),
                        "dft_classification": dft_absorption_classification,
                        "predicted_classification": predicted_absorption_classification,
                    }
                )
            else:
                task_options = _task_options_with_absorption_window(
                    task_options,
                    dft_classification=dft_absorption_classification,
                )

        if run_tasks:
            result = run_hamkit_postprocess(
                prediction_hamiltonian_path=prediction_hamiltonian_path,
                graph_data_path=graph_data_path,
                structure_path=structure_path,
                output_dir=runtime_root / "nn",
                ham_type=ham_type,
                tasks=run_tasks,
                model_id=model_id,
                task_options=task_options,
            )
        else:
            result = _empty_hamkit_postprocess_result(
                output_dir=runtime_root / "nn",
                skipped_tasks=skipped_tasks,
            )
        artifacts: dict[str, str] = {}
        report_path = _copy_if_exists(result.report_path, output_dir / "report.json")
        if report_path is not None:
            artifacts["hamkit_report"] = str(report_path.resolve())
        fermi_path = _copy_if_exists(result.fermi_energy_path, output_dir / "fermi_energy.dat")
        if fermi_path is not None:
            artifacts["hamkit_fermi_energy"] = str(fermi_path.resolve())
        predicted_physics_dirs = _copy_hamkit_physics_output_dirs(
            result.outputs,
            output_dir,
            role="predicted",
        )
        for key, copied_dir in predicted_physics_dirs.items():
            artifacts[key] = str(copied_dir.resolve())
        hamkit_errors = _hamkit_error_records(getattr(result, "errors", []))
        response: dict[str, Any] = {
            "output_dir": str(output_dir.resolve()),
            "backend_used": result.backend_used,
            "tasks": tasks,
            "completed_tasks": sorted(str(key) for key in result.outputs.keys()),
            "artifacts": artifacts,
        }
        if hamkit_errors:
            response["hamkit_errors"] = hamkit_errors
            response["failed_tasks"] = _hamkit_failed_tasks(hamkit_errors)
        if skipped_tasks:
            response["skipped_tasks"] = skipped_tasks
        if absorption_skip_metrics is not None:
            skip_dir = compare_root / "optical_conductivity"
            skip_dir.mkdir(parents=True, exist_ok=True)
            skip_json = skip_dir / "absorption_comparison.json"
            dump_json(skip_json, absorption_skip_metrics)
            artifacts["dft_absorption_comparison_json"] = str(skip_json.resolve())
            response.setdefault("metrics", {})["dft_absorption"] = absorption_skip_metrics
        fermi_metrics = _hamkit_fermi_metrics(result)
        if fermi_metrics:
            if fermi_path is not None:
                fermi_metrics["fermi_energy_path"] = str(fermi_path.resolve())
            response.setdefault("metrics", {})["fermi_energy"] = fermi_metrics

        if compare_with_dft and raw_graph is not None:
            if "hamiltonian" in raw_graph:
                prediction_h = np.load(prediction_hamiltonian_path, allow_pickle=False)

                if dft_hamiltonian_path is None:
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
                artifacts["dft_hamiltonian_comparison_json"] = str(Path(comparison["json_path"]).resolve())
                if comparison.get("heatmap_path") is not None:
                    artifacts["hamiltonian_heatmap_plot"] = str(Path(comparison["heatmap_path"]).resolve())
                if comparison.get("scatter_path") is not None:
                    artifacts["hamiltonian_scatter_plot"] = str(Path(comparison["scatter_path"]).resolve())
                _remove_if_exists(comparison.get("npz_path"))
                response.setdefault("metrics", {})["dft_hamiltonian"] = comparison["metrics"]

                dft_tasks = [
                    task_name
                    for task_name in ("band", "berry", "pdos", "optical_conductivity", "polarization")
                    if any(_normalize_task_name(task) == task_name for task in run_tasks)
                ]
                if effective_mass_requested and "band" not in dft_tasks:
                    dft_tasks.append("band")
                if dft_tasks:
                    dft_result = run_hamkit_postprocess(
                        prediction_hamiltonian_path=dft_hamiltonian_path,
                        graph_data_path=graph_data_path,
                        structure_path=structure_path,
                        output_dir=runtime_root / "dft",
                        ham_type=ham_type,
                        tasks=dft_tasks,
                        model_id="openmx_dft",
                        task_options=task_options,
                    )
                    dft_fermi_path = _copy_if_exists(
                        dft_result.fermi_energy_path,
                        compare_root / "dft_fermi_energy.dat",
                    )
                    if dft_fermi_path is not None:
                        artifacts["hamkit_dft_fermi_energy"] = str(dft_fermi_path.resolve())
                    dft_fermi_metrics = _hamkit_fermi_metrics(dft_result)
                    if dft_fermi_metrics:
                        if dft_fermi_path is not None:
                            dft_fermi_metrics["fermi_energy_path"] = str(dft_fermi_path.resolve())
                        response.setdefault("metrics", {})["dft_fermi_energy"] = dft_fermi_metrics
                        if result.fermi_energy is not None and dft_result.fermi_energy is not None:
                            response.setdefault("metrics", {})["fermi_energy_error"] = {
                                "enabled": True,
                                "absolute_error": float(abs(result.fermi_energy - dft_result.fermi_energy)),
                                "predicted_fermi_energy": float(result.fermi_energy),
                                "dft_fermi_energy": float(dft_result.fermi_energy),
                            }
                    dft_hamkit_errors = _hamkit_error_records(getattr(dft_result, "errors", []))
                    if dft_hamkit_errors:
                        response["hamkit_dft_errors"] = dft_hamkit_errors
                        response["failed_dft_tasks"] = _hamkit_failed_tasks(dft_hamkit_errors)
                    dft_physics_dirs = _copy_hamkit_physics_output_dirs(
                        dft_result.outputs,
                        compare_root,
                        role="dft",
                    )
                    for key, copied_dir in dft_physics_dirs.items():
                        artifacts[key] = str(copied_dir.resolve())

                    predicted_band_dir = result.outputs.get("band")
                    dft_band_dir = dft_result.outputs.get("band")
                    dft_polarization_classification: dict[str, Any] | None = (
                        dict(dft_absorption_classification)
                        if dft_absorption_classification is not None
                        else None
                    )
                    if predicted_band_dir and dft_band_dir:
                        try:
                            refined_classification_bundle = _ensure_refined_electronic_classification(
                                bundle=refined_classification_bundle,
                                prediction_hamiltonian_path=prediction_hamiltonian_path,
                                dft_hamiltonian_path=dft_hamiltonian_path,
                                graph_data_path=graph_data_path,
                                structure_path=structure_path,
                                runtime_root=runtime_root,
                                compare_root=compare_root,
                                ham_type=ham_type,
                                predicted_model_id=model_id,
                                section=section,
                            )
                            dft_band_classification = _absorption_gate_classification(
                                refined_classification_bundle["dft_classification"],
                                model_id="openmx_dft",
                                source="dft_refined_electronic_classification",
                                classification_source=refined_classification_bundle.get("dft_classification_source"),
                            )
                            predicted_band_classification = _absorption_gate_classification(
                                refined_classification_bundle["predicted_classification"],
                                model_id=model_id,
                                source="predicted_refined_electronic_classification",
                                classification_source=refined_classification_bundle.get("predicted_classification_source"),
                            )
                            if dft_polarization_classification is None:
                                dft_polarization_classification = dict(dft_band_classification)
                            band_compare_path = _write_band_comparison_plot(
                                predicted_band_dir=Path(predicted_band_dir),
                                dft_band_dir=Path(dft_band_dir),
                                out_path=band_compare_dir / "band_comparison.png",
                                predicted_classification=predicted_band_classification,
                                dft_classification=dft_band_classification,
                            )
                            band_overlay_path = _write_band_overlay_plot(
                                predicted_band_dir=Path(predicted_band_dir),
                                dft_band_dir=Path(dft_band_dir),
                                out_path=band_compare_dir / "band_overlay.png",
                                predicted_classification=predicted_band_classification,
                                dft_classification=dft_band_classification,
                            )
                            band_comparison = _compare_with_dft_band_structure(
                                predicted_band_dir=Path(predicted_band_dir),
                                dft_band_dir=Path(dft_band_dir),
                                out_dir=band_compare_dir,
                                predicted_classification=predicted_band_classification,
                                dft_classification=dft_band_classification,
                            )
                            artifacts["band_comparison_plot"] = str(band_compare_path.resolve())
                            artifacts["band_overlay_plot"] = str(band_overlay_path.resolve())
                            artifacts["dft_band_comparison_json"] = str(Path(band_comparison["json_path"]).resolve())
                            response.setdefault("metrics", {})["dft_band"] = band_comparison["metrics"]
                            dft_gap = _float_or_none(band_comparison["metrics"].get("dft_band_gap"))
                            if dft_polarization_classification is None and dft_gap is not None:
                                dft_polarization_classification = {
                                    "enabled": True,
                                    "electronic_type": "semiconductor" if dft_gap > 1.0e-3 else "metal",
                                    "status": "classified_by_band_gap",
                                    "band_gap_eV": float(dft_gap),
                                    "gap_tolerance_eV": 1.0e-3,
                                }
                        except Exception as exc:
                            response.setdefault("metrics", {})["dft_band"] = _optional_comparison_error(exc)

                    predicted_berry_dir = result.outputs.get("berry")
                    dft_berry_dir = dft_result.outputs.get("berry")
                    if predicted_berry_dir and dft_berry_dir:
                        refined_classification_bundle = _ensure_refined_electronic_classification(
                            bundle=refined_classification_bundle,
                            prediction_hamiltonian_path=prediction_hamiltonian_path,
                            dft_hamiltonian_path=dft_hamiltonian_path,
                            graph_data_path=graph_data_path,
                            structure_path=structure_path,
                            runtime_root=runtime_root,
                            compare_root=compare_root,
                            ham_type=ham_type,
                            predicted_model_id=model_id,
                            section=section,
                        )
                        dft_berry_classification = _absorption_gate_classification(
                            refined_classification_bundle["dft_classification"],
                            model_id="openmx_dft",
                            source="dft_refined_electronic_classification",
                            classification_source=refined_classification_bundle.get("dft_classification_source"),
                        )
                        predicted_berry_classification = _absorption_gate_classification(
                            refined_classification_bundle["predicted_classification"],
                            model_id=model_id,
                            source="predicted_refined_electronic_classification",
                            classification_source=refined_classification_bundle.get("predicted_classification_source"),
                        )
                        berry_comparison = _compare_with_dft_berry_curvature(
                            predicted_berry_dir=Path(predicted_berry_dir),
                            dft_berry_dir=Path(dft_berry_dir),
                            out_dir=berry_compare_dir,
                            dft_classification=dft_berry_classification,
                            predicted_classification=predicted_berry_classification,
                        )
                        artifacts["dft_berry_comparison_json"] = str(Path(berry_comparison["json_path"]).resolve())
                        artifacts["berry_heatmap_plot"] = str(Path(berry_comparison["heatmap_path"]).resolve())
                        _remove_if_exists(berry_comparison.get("npz_path"))
                        response.setdefault("metrics", {})["dft_berry"] = berry_comparison["metrics"]

                    predicted_pdos_dir = _path_or_none(
                        predicted_physics_dirs.get("hamkit_pdos") or result.outputs.get("pdos")
                    )
                    dft_pdos_dir = _path_or_none(
                        dft_physics_dirs.get("hamkit_dft_pdos") or dft_result.outputs.get("pdos")
                    )
                    if predicted_pdos_dir is not None and dft_pdos_dir is not None:
                        try:
                            refined_classification_bundle = _ensure_refined_electronic_classification(
                                bundle=refined_classification_bundle,
                                prediction_hamiltonian_path=prediction_hamiltonian_path,
                                dft_hamiltonian_path=dft_hamiltonian_path,
                                graph_data_path=graph_data_path,
                                structure_path=structure_path,
                                runtime_root=runtime_root,
                                compare_root=compare_root,
                                ham_type=ham_type,
                                predicted_model_id=model_id,
                                section=section,
                            )
                            dft_dos_classification = _absorption_gate_classification(
                                refined_classification_bundle["dft_classification"],
                                model_id="openmx_dft",
                                source="dft_refined_electronic_classification",
                                classification_source=refined_classification_bundle.get("dft_classification_source"),
                            )
                            dos_comparison = _compare_with_dft_dos(
                                predicted_pdos_dir=predicted_pdos_dir,
                                dft_pdos_dir=dft_pdos_dir,
                                out_dir=compare_root / "pdos",
                                predicted_fermi_energy=result.fermi_energy,
                                dft_fermi_energy=dft_result.fermi_energy,
                                dft_classification=dft_dos_classification,
                            )
                            artifacts["dft_dos_comparison_json"] = str(Path(dos_comparison["json_path"]).resolve())
                            artifacts["dft_dos_comparison_npz"] = str(Path(dos_comparison["npz_path"]).resolve())
                            if dos_comparison.get("plot_path") is not None:
                                artifacts["dft_dos_comparison_plot"] = str(
                                    Path(dos_comparison["plot_path"]).resolve()
                                )
                            response.setdefault("metrics", {})["dft_dos"] = dos_comparison["metrics"]
                        except Exception as exc:
                            response.setdefault("metrics", {})["dft_dos"] = _optional_comparison_error(exc)

                    predicted_optical_dir = _path_or_none(
                        predicted_physics_dirs.get("hamkit_optical_conductivity")
                        or result.outputs.get("optical_conductivity")
                    )
                    dft_optical_dir = _path_or_none(
                        dft_physics_dirs.get("hamkit_dft_optical_conductivity")
                        or dft_result.outputs.get("optical_conductivity")
                    )
                    if (
                        absorption_skip_metrics is None
                        and predicted_optical_dir is not None
                        and dft_optical_dir is not None
                    ):
                        try:
                            absorption_comparison = _compare_with_dft_absorption(
                                predicted_optical_dir=predicted_optical_dir,
                                dft_optical_dir=dft_optical_dir,
                                out_dir=compare_root / "optical_conductivity",
                                dft_classification=dft_absorption_classification,
                                predicted_classification=predicted_absorption_classification,
                            )
                            artifacts["dft_absorption_comparison_json"] = str(
                                Path(absorption_comparison["json_path"]).resolve()
                            )
                            if absorption_comparison.get("npz_path") is not None:
                                artifacts["dft_absorption_comparison_npz"] = str(
                                    Path(absorption_comparison["npz_path"]).resolve()
                                )
                            if absorption_comparison.get("plot_path") is not None:
                                artifacts["dft_absorption_comparison_plot"] = str(
                                    Path(absorption_comparison["plot_path"]).resolve()
                                )
                            response.setdefault("metrics", {})["dft_absorption"] = absorption_comparison["metrics"]
                        except Exception as exc:
                            response.setdefault("metrics", {})["dft_absorption"] = _optional_comparison_error(exc)

                    predicted_polarization_dir = _path_or_none(
                        predicted_physics_dirs.get("hamkit_polarization") or result.outputs.get("polarization")
                    )
                    dft_polarization_dir = _path_or_none(
                        dft_physics_dirs.get("hamkit_dft_polarization") or dft_result.outputs.get("polarization")
                    )
                    if predicted_polarization_dir is not None and dft_polarization_dir is not None:
                        try:
                            if dft_polarization_classification is None:
                                refined_classification_bundle = _ensure_refined_electronic_classification(
                                    bundle=refined_classification_bundle,
                                    prediction_hamiltonian_path=prediction_hamiltonian_path,
                                    dft_hamiltonian_path=dft_hamiltonian_path,
                                    graph_data_path=graph_data_path,
                                    structure_path=structure_path,
                                    runtime_root=runtime_root,
                                    compare_root=compare_root,
                                    ham_type=ham_type,
                                    predicted_model_id=model_id,
                                    section=section,
                                )
                                dft_polarization_classification = _absorption_gate_classification(
                                    refined_classification_bundle["dft_classification"],
                                    model_id="openmx_dft",
                                    source="dft_refined_electronic_classification",
                                    classification_source=refined_classification_bundle.get("dft_classification_source"),
                                )
                            polarization_comparison = _compare_with_dft_polarization(
                                predicted_polarization_dir=predicted_polarization_dir,
                                dft_polarization_dir=dft_polarization_dir,
                                out_dir=compare_root / "polarization",
                                dft_classification=dft_polarization_classification,
                            )
                            artifacts["dft_polarization_comparison_json"] = str(
                                Path(polarization_comparison["json_path"]).resolve()
                            )
                            response.setdefault("metrics", {})["dft_polarization"] = polarization_comparison["metrics"]
                        except Exception as exc:
                            response.setdefault("metrics", {})["dft_polarization"] = _optional_comparison_error(exc)

                    if effective_mass_requested:
                        mass_comparison = _run_effective_mass_comparison(
                            prediction_hamiltonian_path=prediction_hamiltonian_path,
                            dft_hamiltonian_path=dft_hamiltonian_path,
                            graph_data_path=graph_data_path,
                            structure_path=structure_path,
                            runtime_root=runtime_root,
                            compare_root=compare_root,
                            ham_type=ham_type,
                            predicted_result=result,
                            dft_result=dft_result,
                            section=section,
                            classification_bundle=refined_classification_bundle,
                        )
                        artifacts.update(dict(mass_comparison.get("artifacts") or {}))
                        if mass_comparison.get("metrics"):
                            response.setdefault("metrics", {})["effective_mass"] = mass_comparison["metrics"]
                            completed = set(str(item) for item in response.get("completed_tasks", []))
                            completed.add("effective_mass")
                            response["completed_tasks"] = sorted(completed)

    workflow_root = clean_root_dir.parent.resolve()
    for cleanup_path in (prediction_hamiltonian_path, graph_data_path, raw_graph_data_path):
        candidate = _path_or_none(cleanup_path)
        if candidate is None:
            continue
        try:
            candidate.relative_to(workflow_root)
        except ValueError:
            continue
        _remove_if_exists(candidate)
        _remove_empty_parents(candidate, stop_at=workflow_root)

    return response


def _copy_if_exists(source: Path | None, target: Path) -> Path | None:
    if source is None:
        return None
    source = Path(source).expanduser().resolve()
    if not source.exists():
        return None
    target = target.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def _copy_hamkit_physics_output_dirs(outputs: Mapping[str, Any], root: Path, *, role: str) -> dict[str, Path]:
    """Persist HamKit task directories that are otherwise lost with the runtime tempdir."""
    role_normalized = str(role).strip().lower()
    copied: dict[str, Path] = {}
    for raw_key, raw_source in outputs.items():
        task = normalize_hamkit_task_name(raw_key)
        if task == "fermi_energy":
            continue
        if role_normalized == "dft":
            artifact_key = f"hamkit_dft_{task}"
            target = root / task / "dft"
        else:
            artifact_key = f"hamkit_{task}"
            target = root / task
        copied_dir = _copy_hamkit_output_dir(raw_source, target)
        if copied_dir is not None:
            copied[artifact_key] = copied_dir
    return copied


def _optional_comparison_error(exc: Exception) -> dict[str, Any]:
    return {
        "enabled": True,
        "valid": False,
        "status": "comparison_failed",
        "error": _compact_error_text(str(exc)),
    }


def _hamkit_fermi_metrics(result: Any) -> dict[str, Any]:
    fermi_energy = getattr(result, "fermi_energy", None)
    if fermi_energy is None:
        return {}
    out: dict[str, Any] = {
        "enabled": True,
        "fermi_energy": float(fermi_energy),
        "source": "hamkit",
    }
    vbm = getattr(result, "valence_band_maximum", None)
    if vbm is not None:
        out["valence_band_maximum"] = float(vbm)
    electron_num = getattr(result, "electron_num", None)
    if electron_num is not None:
        out["electron_num"] = int(electron_num)
    fermi_path = getattr(result, "fermi_energy_path", None)
    if fermi_path is not None:
        out["fermi_energy_path"] = str(Path(fermi_path).expanduser().resolve())
    return out


def _hamkit_error_records(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    out: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, Mapping):
            raw_task = item.get("task")
            task = normalize_hamkit_task_name(raw_task) if raw_task not in (None, "") else "unknown"
            error = _compact_error_text(str(item.get("error") or item.get("message") or "HamKit task failed"))
            record: dict[str, Any] = {
                "task": task,
                "error": error,
            }
            if item.get("traceback") not in (None, ""):
                record["traceback"] = str(item["traceback"])
            out.append(record)
        elif item not in (None, ""):
            out.append({"task": "unknown", "error": _compact_error_text(str(item))})
    return out


def _hamkit_failed_tasks(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in errors:
        raw_task = item.get("task")
        task = normalize_hamkit_task_name(raw_task) if raw_task not in (None, "") else "unknown"
        if task in seen:
            continue
        seen.add(task)
        failed.append(
            {
                "task": task,
                "status": "failed",
                "reason": str(item.get("error") or "HamKit task failed"),
            }
        )
    return failed


def _run_effective_mass_comparison(
    *,
    prediction_hamiltonian_path: Path,
    dft_hamiltonian_path: Path,
    graph_data_path: Path,
    structure_path: Path | None,
    runtime_root: Path,
    compare_root: Path,
    ham_type: str,
    predicted_result: Any,
    dft_result: Any,
    section: dict[str, Any],
    classification_bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run effective-mass evaluation with dense-grid classification rescue."""
    bundle = dict(classification_bundle or {})
    options = _normalize_mapping(bundle.get("task_options") or _default_hamkit_metric_options(section))
    mass_options = _normalize_mapping(options.get("effective_mass", {}))
    gap_tolerance = float(mass_options.get("gap_tolerance", 1.0e-3))
    target_temperature = float(
        _normalize_mapping(options.get("boltz_transport", {})).get("target_temperature", 300.0)
    )
    target_mu = float(_normalize_mapping(options.get("boltz_transport", {})).get("target_mu", 0.0))

    predicted_transport_dir: Path | None = None
    dft_transport_dir: Path | None = None
    artifacts: dict[str, str] = {}

    if bundle:
        default_dft_attempt = dict(bundle["default_dft_attempt"])
        default_predicted_attempt = dict(bundle["default_predicted_attempt"])
        dense_dft_attempt = bundle.get("dense_dft_attempt")
        dense_predicted_attempt = bundle.get("dense_predicted_attempt")
        dense_dft_attempt = None if dense_dft_attempt is None else dict(dense_dft_attempt)
        dense_predicted_attempt = None if dense_predicted_attempt is None else dict(dense_predicted_attempt)
        dense_recheck_reason = bundle.get("dense_recheck_reason")
        dft_classification = dict(bundle["dft_classification"])
        predicted_classification = dict(bundle["predicted_classification"])
        dft_band_edge_dir = _path_or_none(bundle.get("dft_band_edge_dir"))
        predicted_band_edge_dir = _path_or_none(bundle.get("predicted_band_edge_dir"))
        dft_classification_source = str(bundle.get("dft_classification_source", "default"))
        predicted_classification_source = str(bundle.get("predicted_classification_source", "default"))
    else:
        bundle = _run_refined_electronic_classification(
            prediction_hamiltonian_path=prediction_hamiltonian_path,
            dft_hamiltonian_path=dft_hamiltonian_path,
            graph_data_path=graph_data_path,
            structure_path=structure_path,
            runtime_root=runtime_root,
            compare_root=compare_root,
            ham_type=ham_type,
            predicted_model_id=str(section.get("model_id", "service-postprocess")),
            section=section,
        )
        default_dft_attempt = dict(bundle["default_dft_attempt"])
        default_predicted_attempt = dict(bundle["default_predicted_attempt"])
        dense_dft_attempt = bundle.get("dense_dft_attempt")
        dense_predicted_attempt = bundle.get("dense_predicted_attempt")
        dense_dft_attempt = None if dense_dft_attempt is None else dict(dense_dft_attempt)
        dense_predicted_attempt = None if dense_predicted_attempt is None else dict(dense_predicted_attempt)
        dense_recheck_reason = bundle.get("dense_recheck_reason")
        dft_classification = dict(bundle["dft_classification"])
        predicted_classification = dict(bundle["predicted_classification"])
        dft_band_edge_dir = _path_or_none(bundle.get("dft_band_edge_dir"))
        predicted_band_edge_dir = _path_or_none(bundle.get("predicted_band_edge_dir"))
        dft_classification_source = str(bundle.get("dft_classification_source", "default"))
        predicted_classification_source = str(bundle.get("predicted_classification_source", "default"))

    reference_type = str(dft_classification.get("electronic_type", "unknown"))
    predicted_type = str(predicted_classification.get("electronic_type", "unknown"))

    if reference_type == "metal":
        dft_transport = _run_hamkit_metric_task_safe(
            prediction_hamiltonian_path=dft_hamiltonian_path,
            graph_data_path=graph_data_path,
            structure_path=structure_path,
            output_dir=runtime_root / "dft_transport_mass",
            ham_type=ham_type,
            tasks=["boltz_transport"],
            model_id="openmx_dft",
            task_options=options,
        )
        dft_transport_dir = _copy_hamkit_output_dir(
            dft_transport.get("outputs", {}).get("boltz_transport"),
            compare_root / "effective_mass" / "dft_transport",
            filenames=("effective-mass.dat",),
        )
        if dft_transport.get("error"):
            dft_classification = dict(dft_classification)
            dft_classification["transport_error"] = _compact_error_text(str(dft_transport["error"]))
        dft_transport_diagnostics = _hamkit_boltz_transport_diagnostics(dft_transport)
        if dft_transport_diagnostics is not None:
            dft_classification = dict(dft_classification)
            dft_classification["transport_diagnostics"] = dft_transport_diagnostics
        if predicted_type == "metal":
            pred_transport = _run_hamkit_metric_task_safe(
                prediction_hamiltonian_path=prediction_hamiltonian_path,
                graph_data_path=graph_data_path,
                structure_path=structure_path,
                output_dir=runtime_root / "nn_transport_mass",
                ham_type=ham_type,
                tasks=["boltz_transport"],
                model_id=str(section.get("model_id", "service-postprocess")),
                task_options=options,
            )
            predicted_transport_dir = _copy_hamkit_output_dir(
                pred_transport.get("outputs", {}).get("boltz_transport"),
                compare_root / "effective_mass" / "predicted_transport",
                filenames=("effective-mass.dat",),
            )
            if pred_transport.get("error"):
                predicted_classification = dict(predicted_classification)
                predicted_classification["transport_error"] = _compact_error_text(str(pred_transport["error"]))
            pred_transport_diagnostics = _hamkit_boltz_transport_diagnostics(pred_transport)
            if pred_transport_diagnostics is not None:
                predicted_classification = dict(predicted_classification)
                predicted_classification["transport_diagnostics"] = pred_transport_diagnostics

    comparison = _compare_effective_mass_outputs(
        predicted_classification=predicted_classification,
        dft_classification=dft_classification,
        out_dir=compare_root / "effective_mass",
        predicted_band_edge_dir=predicted_band_edge_dir,
        dft_band_edge_dir=dft_band_edge_dir,
        predicted_transport_dir=predicted_transport_dir,
        dft_transport_dir=dft_transport_dir,
        target_temperature_k=target_temperature,
        target_mu_ev=target_mu,
    )
    comparison["metrics"]["default_reference_classification"] = dict(default_dft_attempt["classification"])
    comparison["metrics"]["default_predicted_classification"] = dict(default_predicted_attempt["classification"])
    comparison["metrics"]["dense_grid_recheck_performed"] = dense_recheck_reason is not None
    comparison["metrics"]["dense_grid_recheck_reason"] = dense_recheck_reason
    comparison["metrics"]["reference_classification_source"] = dft_classification_source
    comparison["metrics"]["predicted_classification_source"] = predicted_classification_source
    comparison["metrics"]["rescued_by_dense_grid"] = bool(
        dense_recheck_reason is not None
        and comparison["metrics"].get("valid") is True
        and _dense_effective_mass_recheck_reason(
            dft_classification=default_dft_attempt["classification"],
            predicted_classification=default_predicted_attempt["classification"],
        )
        is not None
        and (
            dft_classification_source == "dense"
            or predicted_classification_source == "dense"
        )
    )
    if dense_dft_attempt is not None:
        comparison["metrics"]["dense_reference_classification"] = dict(dense_dft_attempt["classification"])
    if dense_predicted_attempt is not None:
        comparison["metrics"]["dense_predicted_classification"] = dict(dense_predicted_attempt["classification"])
    artifacts["effective_mass_comparison_json"] = str(Path(comparison["json_path"]).resolve())
    for key, path in (
        ("hamkit_effective_mass", predicted_band_edge_dir),
        ("hamkit_dft_effective_mass", dft_band_edge_dir),
        ("hamkit_transport_effective_mass", predicted_transport_dir),
        ("hamkit_dft_transport_effective_mass", dft_transport_dir),
    ):
        if path is not None:
            artifacts[key] = str(path.resolve())
    return {"metrics": comparison["metrics"], "artifacts": artifacts}


def _run_refined_electronic_classification(
    *,
    prediction_hamiltonian_path: Path,
    dft_hamiltonian_path: Path,
    graph_data_path: Path,
    structure_path: Path | None,
    runtime_root: Path,
    compare_root: Path,
    ham_type: str,
    predicted_model_id: str,
    section: dict[str, Any],
) -> dict[str, Any]:
    """Classify DFT and predicted electronic type using HamKit refined band edges."""
    options = _default_hamkit_metric_options(section)
    mass_options = _normalize_mapping(options.get("effective_mass", {}))
    gap_tolerance = float(mass_options.get("gap_tolerance", 1.0e-3))

    default_dft_attempt = _run_effective_mass_classification_attempt(
        prediction_hamiltonian_path=dft_hamiltonian_path,
        graph_data_path=graph_data_path,
        structure_path=structure_path,
        runtime_root=runtime_root,
        compare_root=compare_root,
        ham_type=ham_type,
        model_id="openmx_dft",
        task_options=options,
        gap_tolerance_ev=gap_tolerance,
        role="dft",
        runtime_name="dft_effective_mass",
        compare_name="dft_band_edge",
    )
    default_predicted_attempt = _run_effective_mass_classification_attempt(
        prediction_hamiltonian_path=prediction_hamiltonian_path,
        graph_data_path=graph_data_path,
        structure_path=structure_path,
        runtime_root=runtime_root,
        compare_root=compare_root,
        ham_type=ham_type,
        model_id=predicted_model_id,
        task_options=options,
        gap_tolerance_ev=gap_tolerance,
        role="predicted",
        runtime_name="nn_effective_mass_classify",
        compare_name="predicted_band_edge",
    )

    dense_recheck_reason = _dense_effective_mass_recheck_reason(
        dft_classification=default_dft_attempt["classification"],
        predicted_classification=default_predicted_attempt["classification"],
    )
    dense_dft_attempt: dict[str, Any] | None = None
    dense_predicted_attempt: dict[str, Any] | None = None
    if dense_recheck_reason is not None:
        dense_options = _dense_effective_mass_metric_options(options)
        dense_dft_attempt = _run_effective_mass_classification_attempt(
            prediction_hamiltonian_path=dft_hamiltonian_path,
            graph_data_path=graph_data_path,
            structure_path=structure_path,
            runtime_root=runtime_root,
            compare_root=compare_root,
            ham_type=ham_type,
            model_id="openmx_dft",
            task_options=dense_options,
            gap_tolerance_ev=gap_tolerance,
            role="dft",
            runtime_name="dft_effective_mass_dense",
            compare_name="dft_band_edge_dense",
        )
        dense_predicted_attempt = _run_effective_mass_classification_attempt(
            prediction_hamiltonian_path=prediction_hamiltonian_path,
            graph_data_path=graph_data_path,
            structure_path=structure_path,
            runtime_root=runtime_root,
            compare_root=compare_root,
            ham_type=ham_type,
            model_id=predicted_model_id,
            task_options=dense_options,
            gap_tolerance_ev=gap_tolerance,
            role="predicted",
            runtime_name="nn_effective_mass_classify_dense",
            compare_name="predicted_band_edge_dense",
        )

    dft_classification, dft_band_edge_dir, dft_classification_source = _select_effective_mass_classification_attempt(
        default_attempt=default_dft_attempt,
        dense_attempt=dense_dft_attempt,
    )
    predicted_classification, predicted_band_edge_dir, predicted_classification_source = _select_effective_mass_classification_attempt(
        default_attempt=default_predicted_attempt,
        dense_attempt=dense_predicted_attempt,
    )

    return {
        "task_options": options,
        "gap_tolerance_eV": gap_tolerance,
        "default_dft_attempt": default_dft_attempt,
        "default_predicted_attempt": default_predicted_attempt,
        "dense_dft_attempt": dense_dft_attempt,
        "dense_predicted_attempt": dense_predicted_attempt,
        "dense_recheck_reason": dense_recheck_reason,
        "dft_classification": dft_classification,
        "predicted_classification": predicted_classification,
        "dft_band_edge_dir": dft_band_edge_dir,
        "predicted_band_edge_dir": predicted_band_edge_dir,
        "dft_classification_source": dft_classification_source,
        "predicted_classification_source": predicted_classification_source,
    }


def _ensure_refined_electronic_classification(
    *,
    bundle: Mapping[str, Any] | None,
    prediction_hamiltonian_path: Path,
    dft_hamiltonian_path: Path,
    graph_data_path: Path,
    structure_path: Path | None,
    runtime_root: Path,
    compare_root: Path,
    ham_type: str,
    predicted_model_id: str,
    section: dict[str, Any],
) -> dict[str, Any]:
    if bundle is not None:
        return dict(bundle)
    return _run_refined_electronic_classification(
        prediction_hamiltonian_path=prediction_hamiltonian_path,
        dft_hamiltonian_path=dft_hamiltonian_path,
        graph_data_path=graph_data_path,
        structure_path=structure_path,
        runtime_root=runtime_root,
        compare_root=compare_root,
        ham_type=ham_type,
        predicted_model_id=predicted_model_id,
        section=section,
    )


def _absorption_gate_classification(
    classification: Mapping[str, Any],
    *,
    model_id: str,
    source: str,
    classification_source: Any = None,
) -> dict[str, Any]:
    """Annotate refined electronic classification for absorption applicability."""
    out = dict(classification)
    out["source"] = str(source)
    out["classification_basis"] = "hamkit_effective_mass_refined"
    out["model_id"] = str(model_id)
    if classification_source is not None:
        out["classification_attempt_source"] = str(classification_source)
    if _float_or_none(out.get("band_gap_eV")) is None:
        refined_gap = _float_or_none(out.get("refined_band_gap_eV"))
        sampled_gap = _float_or_none(out.get("sampled_band_gap_eV"))
        if refined_gap is not None:
            out["band_gap_eV"] = refined_gap
            out.setdefault("band_gap_source", "refined")
        elif sampled_gap is not None:
            out["band_gap_eV"] = sampled_gap
            out.setdefault("band_gap_source", "sampled")
    return out


def _task_options_with_absorption_window(
    task_options: dict[str, Any],
    *,
    dft_classification: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Set HamKit optical omega to the benchmark DFT-gap-limited window."""
    window = _absorption_window_metadata_from_classification(dft_classification)
    if window is None:
        return task_options

    updated = deepcopy(task_options)
    optical: dict[str, Any] = {}
    for key in ("optical_conductivity", "optical"):
        value = updated.get(key)
        if isinstance(value, dict):
            optical.update(_normalize_mapping(value))

    upper = float(window["upper_eV"])
    explicit_upper = _optical_omega_upper_or_none(optical.get("omega"))
    if explicit_upper is not None:
        upper = min(upper, explicit_upper)
    if not np.isfinite(upper) or upper <= 0.0:
        return task_options

    optical["omega"] = (0.0, float(upper))
    updated["optical_conductivity"] = optical
    updated.pop("optical", None)
    return updated


def _optical_omega_upper_or_none(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    items: list[Any]
    if isinstance(value, str):
        text = value.strip().strip("[]()")
        items = [part for part in re.split(r"[\s,]+", text) if part]
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        items = list(value)
    else:
        return None
    if len(items) < 2:
        return None
    upper = _float_or_none(items[1])
    if upper is None or upper <= 0.0:
        return None
    return upper


def _run_effective_mass_classification_attempt(
    *,
    prediction_hamiltonian_path: Path,
    graph_data_path: Path,
    structure_path: Path | None,
    runtime_root: Path,
    compare_root: Path,
    ham_type: str,
    model_id: str,
    task_options: dict[str, Any],
    gap_tolerance_ev: float,
    role: str,
    runtime_name: str,
    compare_name: str,
) -> dict[str, Any]:
    result = _run_hamkit_metric_task_safe(
        prediction_hamiltonian_path=prediction_hamiltonian_path,
        graph_data_path=graph_data_path,
        structure_path=structure_path,
        output_dir=runtime_root / runtime_name,
        ham_type=ham_type,
        tasks=["effective_mass"],
        model_id=model_id,
        task_options=task_options,
    )
    band_edge_dir = _copy_hamkit_output_dir(
        result.get("outputs", {}).get("effective_mass"),
        compare_root / "effective_mass" / compare_name,
        filenames=("effective_mass.json", "effective_mass.dat"),
    )
    classification = _classify_effective_mass_attempt(
        result,
        output_dir=band_edge_dir,
        gap_tolerance_ev=gap_tolerance_ev,
        role=role,
    )
    return {
        "result": result,
        "band_edge_dir": band_edge_dir,
        "classification": classification,
    }


def _dense_effective_mass_metric_options(task_options: dict[str, Any]) -> dict[str, Any]:
    dense = deepcopy(task_options)
    effective_mass = _normalize_mapping(
        dense.get("effective_mass", {}) if isinstance(dense.get("effective_mass"), dict) else {}
    )
    fermi = _normalize_mapping(
        dense.get("fermi_energy", {}) if isinstance(dense.get("fermi_energy"), dict) else {}
    )
    effective_mass["search_grid"] = _tuple3_floor(effective_mass.get("search_grid"), floor=(16, 16, 16))
    effective_mass["refine_extrema"] = True
    effective_mass["refine_max_iter"] = max(int(effective_mass.get("refine_max_iter", 10) or 10), 20)
    fermi["grid"] = _tuple3_floor(fermi.get("grid"), floor=(16, 16, 16))
    dense["effective_mass"] = effective_mass
    dense["fermi_energy"] = fermi
    return dense


def _tuple3_floor(value: Any, *, floor: tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            current = tuple(int(item) for item in value)
        except Exception:
            current = floor
    else:
        current = floor
    return tuple(max(int(cur), int(minimum)) for cur, minimum in zip(current, floor))


def _dense_effective_mass_recheck_reason(
    *,
    dft_classification: Mapping[str, Any],
    predicted_classification: Mapping[str, Any],
) -> str | None:
    reference_type = str(dft_classification.get("electronic_type", "unknown"))
    predicted_type = str(predicted_classification.get("electronic_type", "unknown"))
    if reference_type == "unknown":
        return "reference_type_unknown"
    if predicted_type == "unknown":
        return "predicted_type_unknown"
    if reference_type != predicted_type:
        return "type_mismatch"
    return None


def _select_effective_mass_classification_attempt(
    *,
    default_attempt: Mapping[str, Any],
    dense_attempt: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], Path | None, str]:
    default_classification = dict(default_attempt.get("classification", {}))
    default_dir = _path_or_none(default_attempt.get("band_edge_dir"))
    if dense_attempt is None:
        return default_classification, default_dir, "default"

    dense_classification = dict(dense_attempt.get("classification", {}))
    dense_dir = _path_or_none(dense_attempt.get("band_edge_dir"))
    dense_type = str(dense_classification.get("electronic_type", "unknown"))
    if dense_classification.get("enabled") and dense_type != "unknown":
        return dense_classification, dense_dir, "dense"
    return default_classification, default_dir, "default"


def _effective_mass_edge_energy(edge_payload: Mapping[str, Any]) -> float | None:
    for key in ("refined_band_energy_eV", "band_energy_eV", "energy_eV", "coarse_band_energy_eV"):
        value = _float_or_none(edge_payload.get(key))
        if value is not None:
            return value
    return None


def _classify_effective_mass_attempt(
    result: dict[str, Any],
    *,
    output_dir: Path | None,
    gap_tolerance_ev: float,
    role: str,
) -> dict[str, Any]:
    """Classify electronic type from HamKit band-edge effective-mass behavior."""
    error = _compact_error_text(str(result.get("error") or "").strip())
    if output_dir is not None:
        payload_path = output_dir / "effective_mass.json"
        try:
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {
                "enabled": False,
                "electronic_type": "unknown",
                "status": "missing_or_invalid_band_edge_output",
                "role": str(role),
                "gap_tolerance_eV": float(gap_tolerance_ev),
                "error": str(exc),
            }
        if isinstance(payload, dict):
            sampled_gap = _float_or_none(payload.get("band_gap_eV"))
            refined_gap = _float_or_none(payload.get("refined_band_gap_eV"))
            effective_gap = refined_gap if refined_gap is not None else sampled_gap
            gap_source = "refined" if refined_gap is not None else ("sampled" if sampled_gap is not None else "missing")
            vbm_payload = payload.get("vbm") if isinstance(payload.get("vbm"), dict) else {}
            cbm_payload = payload.get("cbm") if isinstance(payload.get("cbm"), dict) else {}
            base = {
                "enabled": True,
                "role": str(role),
                "band_gap_eV": effective_gap,
                "band_gap_source": gap_source,
                "sampled_band_gap_eV": sampled_gap,
                "refined_band_gap_eV": refined_gap,
                "fermi_energy_eV": _float_or_none(payload.get("fermi_energy_eV")),
                "vbm_band_energy_eV": _effective_mass_edge_energy(vbm_payload),
                "cbm_band_energy_eV": _effective_mass_edge_energy(cbm_payload),
                "vbm_refined_band_energy_eV": _float_or_none(vbm_payload.get("refined_band_energy_eV")),
                "cbm_refined_band_energy_eV": _float_or_none(cbm_payload.get("refined_band_energy_eV")),
                "vbm_coarse_band_energy_eV": _float_or_none(vbm_payload.get("coarse_band_energy_eV")),
                "cbm_coarse_band_energy_eV": _float_or_none(cbm_payload.get("coarse_band_energy_eV")),
                "gap_tolerance_eV": float(gap_tolerance_ev),
            }
            if effective_gap is None:
                return {
                    **base,
                    "enabled": False,
                    "electronic_type": "unknown",
                    "status": "missing_band_gap_in_band_edge_output",
                    "error": "HamKit effective_mass.json did not contain band_gap_eV or refined_band_gap_eV",
                }
            if float(effective_gap) <= float(gap_tolerance_ev):
                return {
                    **base,
                    "electronic_type": "metal",
                    "status": "classified_by_band_edge_rejection",
                    "error": (
                        "Band-edge effective mass requires a semiconductor; "
                        f"{gap_source} gap {float(effective_gap):.6e} eV <= "
                        f"gap_tolerance {float(gap_tolerance_ev):.6e} eV"
                    ),
                }
            return {
                **base,
                "electronic_type": "semiconductor",
                "status": "classified_by_band_edges",
            }

    if error and _is_effective_mass_metal_error(error):
        return {
            "enabled": True,
            "electronic_type": "metal",
            "status": "classified_by_band_edge_rejection",
            "role": str(role),
            "gap_tolerance_eV": float(gap_tolerance_ev),
            "error": error,
        }

    return {
        "enabled": False,
        "electronic_type": "unknown",
        "status": "failed" if error else "missing_band_edge_output",
        "role": str(role),
        "gap_tolerance_eV": float(gap_tolerance_ev),
        **({"error": error} if error else {}),
    }


def _is_effective_mass_metal_error(error: str) -> bool:
    text = str(error).lower()
    return (
        "effectivemassmetallicsystemerror" in text
        or "requires a semiconductor" in text
        or ("sampled gap" in text and "gap_tolerance" in text)
        or ("refined gap" in text and "gap_tolerance" in text)
        or "metallic" in text
        or "zero-gap" in text
    )


def _compact_error_text(error: str, *, max_chars: int = 500) -> str:
    text = str(error or "").strip()
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines:
        lower = line.lower()
        if (
            "requires a semiconductor" in lower
            or "sampled gap" in lower
            or "refined gap" in lower
            or "gap_tolerance" in lower
        ):
            return line[:max_chars]
        if "boltz transport l0 precheck" in lower:
            return line[:max_chars]
    compact = lines[-1] if lines else text
    if len(compact) > max_chars:
        compact = compact[: max_chars - 3] + "..."
    return compact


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


def _run_hamkit_metric_task_safe(
    *,
    prediction_hamiltonian_path: Path,
    graph_data_path: Path,
    structure_path: Path | None,
    output_dir: Path,
    ham_type: str,
    tasks: list[str],
    model_id: str,
    task_options: dict[str, Any],
) -> dict[str, Any]:
    try:
        result = run_hamkit_postprocess(
            prediction_hamiltonian_path=prediction_hamiltonian_path,
            graph_data_path=graph_data_path,
            structure_path=structure_path,
            output_dir=output_dir,
            ham_type=ham_type,
            tasks=tasks,
            model_id=model_id,
            task_options=task_options,
        )
    except Exception as exc:
        return {"outputs": {}, "error": str(exc), "diagnostics": None, "hamkit_errors": []}
    return {
        "outputs": dict(result.outputs),
        "error": None,
        "diagnostics": result.diagnostics,
        "hamkit_errors": _hamkit_error_records(getattr(result, "errors", [])),
    }


def _hamkit_boltz_transport_diagnostics(result: Mapping[str, Any]) -> dict[str, Any] | None:
    diagnostics = result.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        return None
    boltz = diagnostics.get("boltz_transport")
    if isinstance(boltz, Mapping):
        return dict(boltz)
    return None


def _copy_hamkit_output_dir(source: Any, target: Path, *, filenames: tuple[str, ...] | None = None) -> Path | None:
    source_path = _path_or_none(source)
    if source_path is None or not source_path.exists() or not source_path.is_dir():
        return None
    target = target.expanduser().resolve()
    if target.exists():
        shutil.rmtree(target)
    if filenames is None:
        shutil.copytree(source_path, target)
        return target
    target.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        source_file = source_path / name
        if source_file.exists() and source_file.is_file():
            shutil.copy2(source_file, target / source_file.name)
    return target


def _hamkit_postprocess_task_options(section: dict[str, Any]) -> dict[str, Any]:
    """Options for ordinary HamKit postprocess tasks.

    Keep these close to HamKit defaults; benchmark-only defaults such as
    transport-mass windows belong in ``_default_hamkit_metric_options``.
    """
    raw = section.get("hamkit_task_options")
    options = deepcopy(raw) if isinstance(raw, dict) else {}
    fermi = _normalize_mapping(options.get("fermi_energy", {}) if isinstance(options.get("fermi_energy"), dict) else {})
    fermi.setdefault("grid", (8, 8, 8))
    fermi.setdefault("fermi_energy", "Auto")
    options["fermi_energy"] = fermi
    return options


def _default_hamkit_metric_options(section: dict[str, Any]) -> dict[str, Any]:
    options = _hamkit_postprocess_task_options(section)
    effective_mass = _normalize_mapping(options.get("effective_mass", {}) if isinstance(options.get("effective_mass"), dict) else {})
    boltz = _normalize_mapping(options.get("boltz_transport", {}) if isinstance(options.get("boltz_transport"), dict) else {})
    fermi = _normalize_mapping(options.get("fermi_energy", {}) if isinstance(options.get("fermi_energy"), dict) else {})

    effective_mass.setdefault("mode", "band_edges")
    effective_mass.setdefault("edge_target", "both")
    effective_mass.setdefault("search_grid", (8, 8, 8))
    effective_mass.setdefault("gap_tolerance", 1.0e-3)
    effective_mass.setdefault("refine_extrema", True)
    effective_mass.setdefault("refine_max_iter", 10)
    effective_mass.setdefault("refine_step_tolerance", 1.0e-6)
    effective_mass.setdefault("enumerate_valleys", False)
    effective_mass.setdefault("valley_energy_tolerance", 1.0e-2)

    boltz.setdefault("transport_coeff_cal", True)
    boltz.setdefault("effective_mass_cal", True)
    boltz.setdefault("transport_method", "CRTA")
    boltz.setdefault("grid", (8, 8, 8))
    boltz.setdefault("delta_mu_range", (-0.5, 0.5))
    boltz.setdefault("mu_step", 0.05)
    boltz.setdefault("temperature_range", (300.0, 300.0))
    boltz.setdefault("temperature_step", 50.0)
    boltz.setdefault("eta", 0.10)
    boltz.setdefault("window_policy", "shrink")
    boltz.setdefault("target_temperature", 300.0)
    boltz.setdefault("target_mu", 0.0)

    fermi.setdefault("grid", (8, 8, 8))
    fermi.setdefault("fermi_energy", "Auto")

    return {
        "effective_mass": effective_mass,
        "boltz_transport": boltz,
        "fermi_energy": fermi,
    }


def _effective_mass_requested(tasks: list[str]) -> bool:
    return any(_normalize_task_name(task) in {"effective_mass", "mass"} for task in tasks)


def _tasks_without_effective_mass(tasks: list[str]) -> list[str]:
    return [task for task in tasks if _normalize_task_name(task) not in {"effective_mass", "mass"}]


def _has_task(tasks: list[str], target: str) -> bool:
    return any(_normalize_task_name(task) == target for task in tasks)


def _drop_task(tasks: list[str], target: str) -> list[str]:
    return [task for task in tasks if _normalize_task_name(task) != target]


def _empty_hamkit_postprocess_result(
    *,
    output_dir: Path,
    skipped_tasks: list[dict[str, Any]],
) -> HamkitRunResult:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    dump_json(
        report_path,
        {
            "outputs": {},
            "diagnostics": {},
            "skipped_tasks": skipped_tasks,
        },
    )
    return HamkitRunResult(outputs={}, report_path=report_path, backend_used="skipped")


def _normalize_task_name(task: Any) -> str:
    return normalize_hamkit_task_name(task)


def _remove_if_exists(path_like: Any) -> None:
    path = _path_or_none(path_like)
    if path is None or not path.exists():
        return
    if path.is_file() or path.is_symlink():
        path.unlink(missing_ok=True)


def _remove_empty_parents(path: Path | None, *, stop_at: Path) -> None:
    if path is None:
        return
    stop_at = stop_at.expanduser().resolve()
    current = path.parent.resolve()
    try:
        current.relative_to(stop_at)
    except ValueError:
        return
    while True:
        if current == stop_at or current == current.parent:
            return
        try:
            current.rmdir()
        except OSError:
            return
        current = current.parent


def _path_or_none(path_like: Any) -> Path | None:
    if path_like in (None, ""):
        return None
    return Path(str(path_like)).expanduser().resolve()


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
    prepared_request = prepare_infer_request(payload, base_dir=base_dir, job_dir=job_dir)
    if loaded_model is not None:
        loaded = loaded_model
        device = str(loaded.device)
    else:
        device = _default_infer_device()
        loaded = load_model_any(prepared_request.model_path, device=device)
    pred_output = run_model_inference(
        loaded,
        inference_input=prepared_request.inference_input,
        device=str(loaded.device),
    )
    return finalize_infer_request_result(prepared_request, pred_output=pred_output, loaded=loaded)


def _run_infer_job(payload: dict[str, Any], *, base_dir: Path, job_dir: Path) -> dict[str, Any]:
    return execute_infer_payload(payload, base_dir=base_dir, job_dir=job_dir)


def prepare_infer_request(
    payload: dict[str, Any],
    *,
    base_dir: Path,
    job_dir: Path,
) -> InferPreparedRequest:
    """Materialize one infer payload up to the point of model execution."""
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

    return InferPreparedRequest(
        case=case,
        prepared_case=prepared_case,
        model_path=model_path,
        output_dir=output_dir,
        raw_graph=raw_graph,
        inference_input=inference_input,
        notes=notes,
    )


def finalize_infer_request_result(
    prepared_request: InferPreparedRequest,
    *,
    pred_output: dict[str, np.ndarray],
    loaded: LoadedModel,
) -> dict[str, Any]:
    """Persist one infer output and return the public result payload."""
    pred_artifacts = save_prediction_artifacts(
        pred_output,
        prepared_request.output_dir,
        graph_data=prepared_request.raw_graph,
    )

    graph = prepared_request.raw_graph
    z = np.asarray(graph["z"]).reshape(-1) if "z" in graph else np.asarray([], dtype=np.int64)
    edge_index = np.asarray(graph["edge_index"]) if "edge_index" in graph else np.asarray([], dtype=np.int64)
    num_edges = int(edge_index.shape[1]) if edge_index.ndim == 2 else 0
    overlap_metrics: dict[str, Any] = {
        "overlap_padding_ratio": 0.0,
        "onsite_overlap_diag_invalid_ratio": 0.0,
        "onsite_overlap_diag_absdev_median": None,
        "onsite_overlap_diag_absdev_p95": None,
    }
    if "overlap" in graph and z.size > 0:
        overlap_metrics = _overlap_quality_metrics(
            np.asarray(graph["overlap"]),
            z=z,
            ham_type=str(graph.get("ham_type") or "openmx"),
        )
    prediction_metrics: dict[str, Any] = {
        "predict_failed": 0,
        "ham_nan": int(np.isnan(pred_artifacts.prediction_h).sum()),
        "ham_inf": int(np.isinf(pred_artifacts.prediction_h).sum()),
    }
    prediction_metrics.update(overlap_metrics)

    return {
        "case_id": prepared_request.prepared_case.case_id,
        "output_dir": str(prepared_request.output_dir.resolve()),
        "model_path": str(prepared_request.model_path.resolve()),
        "model_kind": loaded.kind,
        "nao_max": int(loaded.nao_max),
        "device": str(loaded.device),
        "notes": list(prepared_request.notes),
        "prediction_hamiltonian_path": str(pred_artifacts.prediction_hamiltonian_path.resolve()),
        "graph_data_path": str(pred_artifacts.graph_data_path.resolve()),
        "structure_path": (
            str(Path(prepared_request.prepared_case.structure_path).resolve())
            if prepared_request.prepared_case.structure_path is not None
            else None
        ),
        "report_metrics": prediction_metrics,
        "artifacts": {
            "prediction_hamiltonian": str(pred_artifacts.prediction_hamiltonian_path.resolve()),
            "graph_data": str(pred_artifacts.graph_data_path.resolve()),
        },
        "graph_summary": {
            "num_atoms": int(z.shape[0]),
            "num_edges": num_edges,
            "has_overlap": int("Son" in graph and "Soff" in graph),
            "has_h0": int("Hon0" in graph and "Hoff0" in graph),
        },
    }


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
        openmx_scf_dir=_resolve_optional_path(payload.get("openmx_scf_dir"), base_dir=base_dir, default=None),
        openmx_dat_file=(
            str(payload["openmx_dat_file"]).strip()
            if payload.get("openmx_dat_file") not in (None, "")
            else None
        ),
        openmx_system_name=(
            str(payload["openmx_system_name"]).strip()
            if payload.get("openmx_system_name") not in (None, "")
            else None
        ),
        input_source=str(payload.get("input_source") or case.input_source or "structure").strip().lower(),
    )


def _build_prepare_config(section: dict[str, Any], *, base_dir: Path, case: CaseInput | None = None) -> PrepareConfig:
    openmx_scf_max_iter_raw = section.get("openmx_scf_max_iter")
    openmx_ifscf = bool(section.get("openmx_ifscf", False))
    input_source = str(
        section.get("input_source")
        or (case.input_source if case is not None else "structure")
        or "structure"
    ).strip().lower()
    if openmx_scf_max_iter_raw is not None:
        openmx_scf_max_iter = int(openmx_scf_max_iter_raw)
    elif input_source == "openmx_dft":
        openmx_scf_max_iter = 1
    else:
        openmx_scf_max_iter = 1 if openmx_ifscf else 0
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
        openmx_scf_max_iter=openmx_scf_max_iter,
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


def _as_bool(value: Any) -> bool:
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


def _parse_tasks(value: Any) -> list[str]:
    return normalize_hamkit_tasks(value, default=DEFAULT_HAMKIT_TASKS)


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
