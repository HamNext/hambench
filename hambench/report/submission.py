from __future__ import annotations

"""Aggregate workflow outputs into one submission-level report.

This layer reads the case directories produced by the orchestrated workflow and
turns them into a stable report payload consumed by the CLI and final artifacts.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .. import DEFAULT_HAMKIT_TASKS
from ..integrations.hamnet import get_hamnet_schema_version
from ..runner.pipeline import (
    _aggregate_dft_berry_metrics,
    _aggregate_dft_band_metrics,
    _aggregate_dft_hamiltonian_metrics,
    _compare_with_dft_band_structure,
    _aggregate_p0_metrics,
    _collect_report_warnings,
    _overlap_quality_metrics,
    _write_band_comparison_plot,
    _write_band_overlay_plot,
)
from ..runner.prepare import _load_pymatgen_structure_any, load_graph_data_any
from .writer import write_run_report

_TERMINAL_SUBMISSION_STATES = {"success", "failed", "partial_failed"}
_TEMPERATURE_BUCKET_ORDER = ("zero_k", "finite_t")
_TEMPERATURE_BUCKET_LABELS = {
    "zero_k": "0 K",
    "finite_t": "Finite T",
}
GAPPED_BAND_GAP_THRESHOLD_EV = 0.1


def ensure_submission_report(
    submission: Mapping[str, Any],
    *,
    workflows: Sequence[Mapping[str, Any]] | None = None,
    force: bool = False,
) -> tuple[Path, Path] | None:
    """Return existing report paths or build fresh ones for terminal submissions."""
    state = str(submission.get("state", "")).strip().lower()
    if state not in _TERMINAL_SUBMISSION_STATES:
        return _existing_report_paths(submission)

    out_dir = _submission_out_dir(submission)
    if out_dir is None:
        return None
    existing = _existing_report_paths(submission)
    if not force and existing is not None and all(path.exists() for path in existing):
        return existing

    return write_submission_report(submission, workflows=workflows)


def write_submission_report(
    submission: Mapping[str, Any],
    *,
    workflows: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[Path, Path]:
    """Build and write the aggregated report for one submission."""
    out_dir = _submission_out_dir(submission)
    if out_dir is None:
        raise ValueError("submission config missing out")
    report = build_submission_report(submission, workflows=workflows)
    return write_run_report(out_dir, report)


def build_submission_report(
    submission: Mapping[str, Any],
    *,
    workflows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct the full report payload from submission and workflow snapshots."""
    out_dir = _submission_out_dir(submission)
    config = _mapping(submission.get("config"))
    workflow_map = {
        str(item.get("id")): item
        for item in (workflows or [])
        if isinstance(item, Mapping) and item.get("id") is not None
    }

    case_entries = list(submission.get("cases") or [])
    if not case_entries and out_dir is not None:
        case_entries = _discover_case_entries(out_dir)

    case_reports = [
        _build_case_report(
            case_entry=_mapping(case_entry),
            workflow=_mapping(workflow_map.get(str(_mapping(case_entry).get("workflow_id")))),
        )
        for case_entry in case_entries
    ]

    warnings = _collect_report_warnings(case_reports)
    evaluation = _build_submission_evaluation(case_reports)
    bucketed_case_reports = _bucket_case_reports(case_reports)
    summary = {
        "total": len(case_reports),
        "success": sum(1 for item in case_reports if item.get("status") == "success"),
        "failed": sum(1 for item in case_reports if item.get("status") != "success"),
    }
    if warnings:
        summary["warning_count"] = len(warnings)

    model_path = _path_or_none(config.get("model"))
    case_metric_statistics = _build_case_metric_statistics(case_reports)
    report: dict[str, Any] = {
        "run_id": str(submission.get("id") or submission.get("run_id") or "submission"),
        "schema_version": _infer_schema_version(submission, case_reports),
        "backend": "openmx",
        "summary": summary,
        "metrics": {
            "p0": _aggregate_p0_metrics(case_reports),
            "p1": {},
            "dft_hamiltonian": _aggregate_dft_hamiltonian_metrics(case_reports),
            "dft_band": _aggregate_dft_band_metrics(case_reports),
            "dft_berry": _aggregate_dft_berry_metrics(case_reports),
            "dft_dos": case_metric_statistics["dft_dos"],
            "dft_absorption": case_metric_statistics["dft_absorption"],
            "dft_polarization": case_metric_statistics["dft_polarization"],
            "effective_mass": _metric_distribution(
                case_reports,
                metric_group="effective_mass",
                fields=(
                    "effective_mass_mae_me",
                    "effective_mass_rmse_me",
                    "effective_mass_absolute_error_me",
                    "effective_mass_relative_error",
                    "vbm_principal_mass_mae_me",
                    "cbm_principal_mass_mae_me",
                    "band_gap_absolute_error_eV",
                    "sampled_band_gap_absolute_error_eV",
                    "refined_band_gap_absolute_error_eV",
                ),
            ),
        },
        "evaluation": evaluation,
        "summary_by_bucket": {
            bucket: _build_bucket_summary(bucketed_case_reports.get(bucket, ()))
            for bucket in _TEMPERATURE_BUCKET_ORDER
        },
        "evaluation_by_bucket": {
            bucket: _build_submission_evaluation(bucketed_case_reports.get(bucket, ()))
            for bucket in _TEMPERATURE_BUCKET_ORDER
        },
        "statistics": case_metric_statistics,
        "cases": case_reports,
        "submission": {
            "id": str(submission.get("id", "")),
            "state": str(submission.get("state", "")),
            "created_at": submission.get("created_at"),
        },
        "model": _model_metadata(model_path),
    }
    md_summary = _build_md_summary(submission, case_reports)
    if md_summary:
        report["molecular_dynamics"] = md_summary
    if warnings:
        report["warnings"] = warnings
    if out_dir is not None:
        report["out_dir"] = str(out_dir)
    return report


def _build_case_report(case_entry: Mapping[str, Any], workflow: Mapping[str, Any]) -> dict[str, Any]:
    workdir = _path_or_none(case_entry.get("workdir"))
    success_payload = _load_json(_case_status_file(workdir, "SUCCESS.json")) if workdir is not None else {}
    failure_payload = _load_json(_case_status_file(workdir, "FAILURE.json")) if workdir is not None else {}
    details = _mapping(workflow.get("details"))

    results = _mapping(success_payload.get("results"))
    results.update(_mapping(details.get("results")))

    artifacts = _mapping(success_payload.get("artifacts"))
    artifacts.update(_mapping(details.get("artifacts")))
    if artifacts.get("task_band") and not artifacts.get("hamkit_band"):
        artifacts["hamkit_band"] = artifacts["task_band"]

    case_id = str(
        case_entry.get("case_id")
        or details.get("workflow_params", {}).get("case_id")
        or success_payload.get("results", {}).get("prepare", {}).get("case_id")
        or (workdir.name if workdir is not None else "case")
    )
    source = str(
        case_entry.get("source_path")
        or details.get("structure_file_path")
        or artifacts.get("structure")
        or (workdir if workdir is not None else case_id)
    )
    structure_file = str(
        artifacts.get("md_structure")
        or details.get("structure_file_path")
        or artifacts.get("structure")
        or source
    )
    formula = _infer_case_formula(structure_file)
    temperature_label = _infer_temperature_label(
        case_entry=case_entry,
        case_id=case_id,
        source=source,
        structure_file=structure_file,
    )
    temperature_bucket = _temperature_bucket_from_label(temperature_label)

    workflow_state = str(workflow.get("state", "")).strip().lower()
    if workflow_state == "success" or success_payload.get("stage_code") == "SUCCESS":
        status = "success"
    elif workflow_state == "failed" or failure_payload.get("stage_code") == "FAILED":
        status = "failed"
    else:
        status = "failed"

    errors = _normalize_messages(details.get("errors"))
    errors.extend(_postprocess_hamkit_error_messages(results))
    if status != "success" and not errors and failure_payload:
        errors.append(
            {
                "stage": str(failure_payload.get("stage_name", "workflow")),
                "message": str(failure_payload.get("details", "workflow failed")),
            }
        )

    warnings = _normalize_messages(details.get("warnings"))
    infer_result = _mapping(results.get("infer"))
    prediction_metrics = _prediction_metrics(
        infer_result=infer_result,
        prediction_path=artifacts.get("prediction_hamiltonian"),
        status=status,
    )
    overlap_meta = _overlap_metrics(infer_result=infer_result, graph_data_path=artifacts.get("graph_data"))
    completed_tasks = _completed_postprocess_tasks(results, artifacts)
    requested_tasks = _requested_hamkit_tasks(details, results, artifacts)
    p0_metrics = {
        "predict_failed": prediction_metrics["predict_failed"],
        "band_failed": int("band" in requested_tasks and "band" not in completed_tasks),
        "diag_failed": 0,
        "ham_nan": prediction_metrics["ham_nan"],
        "ham_inf": prediction_metrics["ham_inf"],
        "overlap_padding_ratio": _float_or_none(overlap_meta.get("overlap_padding_ratio")) or 0.0,
        "onsite_overlap_diag_invalid_ratio": (
            _float_or_none(overlap_meta.get("onsite_overlap_diag_invalid_ratio")) or 0.0
        ),
        "onsite_overlap_diag_absdev_median": _float_or_none(overlap_meta.get("onsite_overlap_diag_absdev_median")),
        "onsite_overlap_diag_absdev_p95": _float_or_none(overlap_meta.get("onsite_overlap_diag_absdev_p95")),
    }

    dft_metrics = _extract_dft_metrics(results, artifacts)
    dft_band_metrics = _extract_dft_band_metrics(results, artifacts)
    dft_berry_metrics = _extract_dft_berry_metrics(results, artifacts)
    dft_dos_metrics = _extract_dft_dos_metrics(results, artifacts)
    dft_absorption_metrics = _extract_dft_absorption_metrics(results, artifacts)
    dft_polarization_metrics = _extract_comparison_metric(
        results,
        artifacts,
        "dft_polarization",
        "dft_polarization_comparison_json",
    )
    effective_mass_metrics = _extract_effective_mass_metrics(results, artifacts)
    dft_berry_metrics = _annotate_berry_metrics_from_effective_mass(
        dft_berry_metrics,
        effective_mass_metrics,
    )
    fermi_metrics = _extract_postprocess_metric(results, artifacts, "fermi_energy", "hamkit_fermi_energy")
    dft_fermi_metrics = _extract_postprocess_metric(results, artifacts, "dft_fermi_energy", "hamkit_dft_fermi_energy")
    fermi_error_metrics = _extract_postprocess_metric(results, artifacts, "fermi_energy_error", None)
    case_report: dict[str, Any] = {
        "case_id": case_id,
        "formula": formula,
        "source": source,
        "structure_file": structure_file,
        "temperature_label": temperature_label,
        "temperature_bucket": temperature_bucket,
        "temperature_bucket_label": _TEMPERATURE_BUCKET_LABELS.get(temperature_bucket, ""),
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "artifacts": artifacts,
        "metrics": {
            "p0": p0_metrics,
            "dft_hamiltonian": dft_metrics,
            "dft_band": dft_band_metrics,
            "dft_berry": dft_berry_metrics,
            "dft_dos": dft_dos_metrics,
            "dft_absorption": dft_absorption_metrics,
            "dft_polarization": dft_polarization_metrics,
            "effective_mass": effective_mass_metrics,
            "fermi_energy": fermi_metrics,
            "dft_fermi_energy": dft_fermi_metrics,
            "fermi_energy_error": fermi_error_metrics,
        },
    }
    case_report["evaluation"] = _build_case_evaluation(case_report)

    stage_jobs = _mapping(success_payload.get("stage_jobs"))
    stage_jobs.update(_mapping(details.get("stage_jobs")))
    if stage_jobs:
        case_report["stage_jobs"] = stage_jobs
    md_info = _extract_md_info(case_entry, results, artifacts)
    if md_info:
        case_report["molecular_dynamics"] = md_info
        if md_info.get("temperature_label") not in (None, ""):
            md_temperature_label = str(md_info.get("temperature_label"))
            case_report["temperature_label"] = md_temperature_label
            case_report["temperature_bucket"] = _temperature_bucket_from_label(md_temperature_label)
            case_report["temperature_bucket_label"] = _TEMPERATURE_BUCKET_LABELS.get(
                case_report["temperature_bucket"],
                "",
            )
    return case_report


def _infer_case_formula(structure_file: Any) -> str | None:
    path = _path_or_none(structure_file)
    if path is None or not path.exists():
        return None
    try:
        structure = _load_pymatgen_structure_any(path)
    except Exception:
        return None

    composition = getattr(structure, "composition", None)
    reduced_formula = getattr(composition, "reduced_formula", None)
    if reduced_formula in (None, ""):
        return None
    return str(reduced_formula)


def _infer_temperature_label(
    *,
    case_entry: Mapping[str, Any],
    case_id: str,
    source: str,
    structure_file: str,
) -> str | None:
    for key in ("md_temperature_label", "temperature_label"):
        value = case_entry.get(key)
        if value not in (None, ""):
            return str(value)
    for raw in (structure_file, source, case_id):
        label = _extract_temperature_label_from_text(raw)
        if label is not None:
            return label
    return None


def _extract_temperature_label_from_text(value: Any) -> str | None:
    if value in (None, ""):
        return None
    text = str(value)
    marker = "POSCAR_"
    idx = text.find(marker)
    if idx < 0:
        return None
    suffix = text[idx + len(marker) :]
    label = suffix.split("_", 1)[0].strip()
    if label.endswith("K") and label[:-1]:
        return label
    return None


def _temperature_bucket_from_label(label: Any) -> str:
    if label in (None, ""):
        return "finite_t"
    text = str(label).strip().lower()
    if text == "0k":
        return "zero_k"
    return "finite_t"


def _requested_hamkit_tasks(
    details: Mapping[str, Any],
    results: Mapping[str, Any],
    artifacts: Mapping[str, Any],
) -> set[str]:
    workflow_params = _mapping(details.get("workflow_params"))
    raw = workflow_params.get("hamkit_tasks")
    if raw is None:
        raw = _mapping(results.get("postprocess")).get("tasks")
    tasks: list[str] = []
    if isinstance(raw, str):
        tasks = [item.strip().lower() for item in raw.split(",") if item.strip()]
    elif isinstance(raw, (list, tuple)):
        tasks = [str(item).strip().lower() for item in raw if str(item).strip()]
    if not tasks:
        tasks = sorted(_completed_postprocess_tasks(results, artifacts))
    return set(tasks)


def _postprocess_hamkit_error_messages(results: Mapping[str, Any]) -> list[dict[str, str]]:
    postprocess = _mapping(results.get("postprocess"))
    messages: list[dict[str, str]] = []
    for field, source_label in (
        ("hamkit_errors", "predicted"),
        ("hamkit_dft_errors", "dft"),
    ):
        raw_errors = postprocess.get(field)
        if not isinstance(raw_errors, (list, tuple)):
            continue
        for item in raw_errors:
            if isinstance(item, Mapping):
                task = str(item.get("task") or "unknown").strip() or "unknown"
                message = str(item.get("error") or item.get("message") or "HamKit task failed")
            else:
                task = "unknown"
                message = str(item)
            messages.append(
                {
                    "stage": "4/4: postprocess",
                    "message": f"HamKit {source_label} task {task} failed: {message}",
                }
            )
    return messages


def _completed_postprocess_tasks(results: Mapping[str, Any], artifacts: Mapping[str, Any]) -> set[str]:
    postprocess = _mapping(results.get("postprocess"))
    raw_completed = postprocess.get("completed_tasks")
    if isinstance(raw_completed, (list, tuple)):
        return {
            str(item).strip().lower()
            for item in raw_completed
            if str(item).strip()
        }
    raw_outputs = postprocess.get("outputs")
    if isinstance(raw_outputs, Mapping):
        return {
            str(key).strip().lower()
            for key in raw_outputs.keys()
            if str(key).strip()
        }
    inferred: set[str] = set()
    for task_name in DEFAULT_HAMKIT_TASKS:
        if artifacts.get(f"task_{task_name}") or artifacts.get(f"hamkit_{task_name}"):
            inferred.add(task_name)
    return inferred


def _prediction_metrics(
    *,
    infer_result: Mapping[str, Any],
    prediction_path: Any,
    status: str,
) -> dict[str, int]:
    stored = _mapping(infer_result.get("report_metrics"))
    if stored:
        return {
            "predict_failed": int(stored.get("predict_failed", 0) or 0),
            "ham_nan": int(stored.get("ham_nan", 0) or 0),
            "ham_inf": int(stored.get("ham_inf", 0) or 0),
        }
    path = _path_or_none(prediction_path)
    if path is None or not path.exists():
        return {"predict_failed": 0 if status == "success" else 1, "ham_nan": 0, "ham_inf": 0}

    data = np.load(path, allow_pickle=False)
    return {
        "predict_failed": 0,
        "ham_nan": int(np.isnan(data).sum()),
        "ham_inf": int(np.isinf(data).sum()),
    }


def _overlap_metrics(*, infer_result: Mapping[str, Any], graph_data_path: Any) -> dict[str, Any]:
    stored = _mapping(infer_result.get("report_metrics"))
    keys = (
        "overlap_padding_ratio",
        "onsite_overlap_diag_invalid_ratio",
        "onsite_overlap_diag_absdev_median",
        "onsite_overlap_diag_absdev_p95",
    )
    if any(stored.get(key) is not None for key in keys):
        return {
            key: (_float_or_none(stored.get(key)) if "absdev" in key else float(stored.get(key, 0.0) or 0.0))
            for key in keys
        }
    return _inspect_graph_data(graph_data_path)


def _extract_dft_metrics(results: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
    postprocess = _mapping(results.get("postprocess"))
    metrics = _mapping(_mapping(postprocess.get("metrics")).get("dft_hamiltonian"))
    if metrics.get("enabled"):
        return _augment_dft_hamiltonian_scale_metrics(metrics, artifacts)

    compare_json = _path_or_none(artifacts.get("dft_hamiltonian_comparison_json"))
    compare_payload = _load_json(compare_json) if compare_json is not None else {}
    if compare_payload.get("enabled"):
        return _augment_dft_hamiltonian_scale_metrics(compare_payload, artifacts)
    return {"enabled": False}


def _augment_dft_hamiltonian_scale_metrics(
    metrics: Mapping[str, Any],
    artifacts: Mapping[str, Any],
) -> dict[str, Any]:
    """Add stable Hamiltonian scale-normalized metrics to old and new results."""
    out = dict(metrics)
    if not out.get("enabled"):
        return out

    valid_elements = _int_or_none(out.get("valid_elements"))
    mean_abs = _float_or_none(out.get("dft_hamiltonian_mean_abs"))
    abs_sum = _float_or_none(out.get("dft_hamiltonian_abs_sum"))
    if mean_abs is None and abs_sum is not None and valid_elements is not None and valid_elements > 0:
        mean_abs = float(abs_sum / float(valid_elements))

    if mean_abs is None or not np.isfinite(mean_abs) or mean_abs <= 0.0:
        scale = _dft_hamiltonian_abs_scale_from_artifacts(artifacts, valid_elements=valid_elements)
        if scale is not None:
            abs_sum, mean_abs = scale

    if mean_abs is not None and np.isfinite(mean_abs) and mean_abs > 0.0:
        out["dft_hamiltonian_mean_abs"] = float(mean_abs)
        out.setdefault("dft_hamiltonian_mean_abs_unit", "Hartree")
        if abs_sum is not None and np.isfinite(abs_sum):
            out["dft_hamiltonian_abs_sum"] = float(abs_sum)
        mae = _float_or_none(out.get("absolute_error_mae"))
        if mae is not None and np.isfinite(mae) and out.get("normalized_hamiltonian_mae") is None:
            out["normalized_hamiltonian_mae"] = float(mae / mean_abs)
    if _float_or_none(out.get("normalized_hamiltonian_mae")) is not None:
        out.setdefault("normalized_hamiltonian_mae_unit", "dimensionless")
    return out


def _dft_hamiltonian_abs_scale_from_artifacts(
    artifacts: Mapping[str, Any],
    *,
    valid_elements: int | None,
) -> tuple[float, float] | None:
    npz_path = _path_or_none(artifacts.get("dft_hamiltonian_comparison_npz"))
    if npz_path is not None and npz_path.exists():
        try:
            with np.load(npz_path, allow_pickle=False) as payload:
                dft_h = np.asarray(payload["dft_hamiltonian"], dtype=np.float64)
                valid_mask = np.asarray(payload["valid_mask"], dtype=bool)
                values = np.abs(dft_h[valid_mask])
                if values.size:
                    abs_sum = float(np.sum(values, dtype=np.float64))
                    return abs_sum, float(abs_sum / float(values.size))
        except Exception:
            pass

    reference_path = _path_or_none(artifacts.get("dft_hamiltonian_reference"))
    if reference_path is None or not reference_path.exists() or valid_elements is None or valid_elements <= 0:
        return None
    try:
        reference = np.asarray(np.load(reference_path, allow_pickle=False), dtype=np.float64)
    except Exception:
        return None
    values = np.abs(reference[np.isfinite(reference)])
    if values.size == 0:
        return None
    abs_sum = float(np.sum(values, dtype=np.float64))
    if not np.isfinite(abs_sum) or abs_sum <= 0.0:
        return None
    return abs_sum, float(abs_sum / float(valid_elements))


def _extract_dft_band_metrics(results: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
    postprocess = _mapping(results.get("postprocess"))
    metrics = _mapping(_mapping(postprocess.get("metrics")).get("dft_band"))
    if metrics.get("enabled") and _band_metrics_schema_is_current(metrics):
        return metrics

    compare_json = _path_or_none(artifacts.get("dft_band_comparison_json"))
    compare_payload = _load_json(compare_json) if compare_json is not None else {}
    if compare_payload.get("enabled") and _band_metrics_schema_is_current(compare_payload):
        return compare_payload
    refreshed = _refresh_dft_band_metrics_from_artifacts(artifacts)
    if refreshed.get("enabled"):
        return refreshed
    return {"enabled": False}


def _band_metrics_schema_is_current(metrics: Mapping[str, Any]) -> bool:
    return (
        metrics.get("enabled")
        and metrics.get("comparison_window_mode") not in (None, "")
        and metrics.get("comparison_alignment_mode") not in (None, "")
        and metrics.get("absolute_error_mae_all") is not None
    )


def _refresh_dft_band_metrics_from_artifacts(artifacts: Mapping[str, Any]) -> dict[str, Any]:
    predicted_band_dir = _path_or_none(artifacts.get("hamkit_band") or artifacts.get("task_band"))
    dft_band_dir = _path_or_none(artifacts.get("hamkit_dft_band"))
    if predicted_band_dir is None or dft_band_dir is None:
        return {"enabled": False}

    compare_json = _path_or_none(artifacts.get("dft_band_comparison_json"))
    if compare_json is not None:
        out_dir = compare_json.parent
    else:
        band_plot = _path_or_none(artifacts.get("band_comparison_plot"))
        overlay_plot = _path_or_none(artifacts.get("band_overlay_plot"))
        if band_plot is not None:
            out_dir = band_plot.parent
        elif overlay_plot is not None:
            out_dir = overlay_plot.parent
        else:
            return {"enabled": False}

    out_dir.mkdir(parents=True, exist_ok=True)
    effective_mass_json = _path_or_none(artifacts.get("effective_mass_comparison_json"))
    effective_mass_payload = _load_json(effective_mass_json) if effective_mass_json is not None else {}
    dft_classification = _mapping(effective_mass_payload.get("reference_classification"))
    predicted_classification = _mapping(effective_mass_payload.get("predicted_classification"))
    band_compare_path = _write_band_comparison_plot(
        predicted_band_dir=predicted_band_dir,
        dft_band_dir=dft_band_dir,
        out_path=out_dir / "band_comparison.png",
        predicted_classification=predicted_classification or None,
        dft_classification=dft_classification or None,
    )
    band_overlay_path = _write_band_overlay_plot(
        predicted_band_dir=predicted_band_dir,
        dft_band_dir=dft_band_dir,
        out_path=out_dir / "band_overlay.png",
        predicted_classification=predicted_classification or None,
        dft_classification=dft_classification or None,
    )
    band_comparison = _compare_with_dft_band_structure(
        predicted_band_dir=predicted_band_dir,
        dft_band_dir=dft_band_dir,
        out_dir=out_dir,
        predicted_classification=predicted_classification or None,
        dft_classification=dft_classification or None,
    )
    if isinstance(artifacts, dict):
        artifacts["band_comparison_plot"] = str(Path(band_compare_path).resolve())
        artifacts["band_overlay_plot"] = str(Path(band_overlay_path).resolve())
        artifacts["dft_band_comparison_json"] = str(Path(band_comparison["json_path"]).resolve())
    return _mapping(band_comparison.get("metrics"))


def _extract_dft_berry_metrics(results: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
    postprocess = _mapping(results.get("postprocess"))
    metrics = _mapping(_mapping(postprocess.get("metrics")).get("dft_berry"))
    if metrics.get("enabled"):
        return metrics

    compare_json = _path_or_none(artifacts.get("dft_berry_comparison_json"))
    compare_payload = _load_json(compare_json) if compare_json is not None else {}
    if compare_payload.get("enabled"):
        return compare_payload
    return {"enabled": False}


def _extract_effective_mass_metrics(results: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
    postprocess = _mapping(results.get("postprocess"))
    metrics = _mapping(_mapping(postprocess.get("metrics")).get("effective_mass"))
    if metrics.get("enabled"):
        return metrics

    compare_json = _path_or_none(artifacts.get("effective_mass_comparison_json"))
    compare_payload = _load_json(compare_json) if compare_json is not None else {}
    if compare_payload.get("enabled"):
        return compare_payload
    return {"enabled": False}


def _annotate_berry_metrics_from_effective_mass(
    berry_metrics: Mapping[str, Any],
    effective_mass_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    berry = dict(berry_metrics)
    if not berry.get("enabled"):
        return berry
    mass = _mapping(effective_mass_metrics)
    reference_type = str(mass.get("reference_electronic_type", "") or "").strip().lower()
    predicted_type = str(mass.get("predicted_electronic_type", "") or "").strip().lower()
    if reference_type and reference_type != "unknown":
        berry.setdefault("reference_electronic_type", reference_type)
        berry.setdefault("dft_electronic_type", reference_type)
        berry.setdefault("classification_basis", "hamkit_effective_mass_refined")
    if predicted_type and predicted_type != "unknown":
        berry.setdefault("predicted_electronic_type", predicted_type)
    if mass.get("type_mismatch") is not None and "type_mismatch" not in berry:
        berry["type_mismatch"] = bool(mass.get("type_mismatch"))
    for source_key, target_key in (
        ("dft_band_gap_source", "dft_band_gap_source"),
        ("predicted_band_gap_source", "predicted_band_gap_source"),
        ("dft_band_gap_eV", "dft_band_gap_eV"),
        ("predicted_band_gap_eV", "predicted_band_gap_eV"),
        ("dft_sampled_band_gap_eV", "dft_sampled_band_gap_eV"),
        ("predicted_sampled_band_gap_eV", "predicted_sampled_band_gap_eV"),
        ("dft_refined_band_gap_eV", "dft_refined_band_gap_eV"),
        ("predicted_refined_band_gap_eV", "predicted_refined_band_gap_eV"),
        ("reference_classification_source", "dft_classification_source"),
        ("predicted_classification_source", "predicted_classification_source"),
    ):
        if mass.get(source_key) is not None:
            berry.setdefault(target_key, mass.get(source_key))
    return berry


def _extract_comparison_metric(
    results: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    metric_name: str,
    artifact_key: str,
) -> dict[str, Any]:
    postprocess = _mapping(results.get("postprocess"))
    metrics = _mapping(_mapping(postprocess.get("metrics")).get(metric_name))
    if metrics.get("enabled") or metrics.get("status"):
        return metrics
    compare_json = _path_or_none(artifacts.get(artifact_key))
    compare_payload = _load_json(compare_json) if compare_json is not None else {}
    if compare_payload.get("enabled") or compare_payload.get("status"):
        return compare_payload
    return {"enabled": False}


def _extract_dft_dos_metrics(results: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
    metrics = dict(
        _extract_comparison_metric(
            results,
            artifacts,
            "dft_dos",
            "dft_dos_comparison_json",
        )
    )
    if _float_or_none(metrics.get("spectral_shape_similarity")) is None:
        similarity = _spectral_shape_similarity_from_npz(
            artifacts.get("dft_dos_comparison_npz"),
            predicted_key="predicted_tdos",
            dft_key="dft_tdos",
        )
        if similarity is not None:
            metrics["spectral_shape_similarity"] = similarity
            metrics.setdefault("spectral_shape_similarity_method", "cosine")
    return metrics


def _extract_dft_absorption_metrics(results: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
    metrics = dict(
        _extract_comparison_metric(
            results,
            artifacts,
            "dft_absorption",
            "dft_absorption_comparison_json",
        )
    )
    if _float_or_none(metrics.get("normalized_absorption_mae")) is None:
        normalized = _normalized_absorption_mae_from_npz(artifacts.get("dft_absorption_comparison_npz"))
        if normalized is not None:
            metrics["normalized_absorption_mae"] = normalized
    if _float_or_none(metrics.get("normalized_absorption_mae")) is not None:
        metrics.setdefault("normalized_absorption_mae_unit", "dimensionless")
    if _float_or_none(metrics.get("spectral_shape_similarity")) is None:
        similarity = _spectral_shape_similarity_from_npz(
            artifacts.get("dft_absorption_comparison_npz"),
            predicted_key="predicted_absorption_cm_inv",
            dft_key="dft_absorption_cm_inv",
        )
        if similarity is not None:
            metrics["spectral_shape_similarity"] = similarity
            metrics.setdefault("spectral_shape_similarity_method", "cosine")
    return metrics


def _normalized_absorption_mae_from_npz(path: Any) -> float | None:
    npz_path = _path_or_none(path)
    if npz_path is None or not npz_path.exists():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as payload:
            dft_abs = np.asarray(payload["dft_absorption_cm_inv"], dtype=np.float64)
            if "difference_cm_inv" in payload:
                diff = np.asarray(payload["difference_cm_inv"], dtype=np.float64)
            else:
                pred_abs = np.asarray(payload["predicted_absorption_cm_inv"], dtype=np.float64)
                diff = pred_abs - dft_abs
    except Exception:
        return None
    denominator = float(np.nanmean(np.abs(dft_abs)))
    numerator = float(np.nanmean(np.abs(diff)))
    if not np.isfinite(denominator) or denominator <= 1.0e-12 or not np.isfinite(numerator):
        return None
    return float(numerator / denominator)


def _spectral_shape_similarity_from_npz(path: Any, *, predicted_key: str, dft_key: str) -> float | None:
    npz_path = _path_or_none(path)
    if npz_path is None or not npz_path.exists():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as payload:
            if predicted_key not in payload or dft_key not in payload:
                return None
            predicted = np.asarray(payload[predicted_key], dtype=np.float64).reshape(-1)
            dft = np.asarray(payload[dft_key], dtype=np.float64).reshape(-1)
            if predicted.shape != dft.shape:
                return None
            mask = np.isfinite(predicted) & np.isfinite(dft)
            predicted = predicted[mask]
            dft = dft[mask]
            if predicted.size < 2:
                return None
            denom = float(np.linalg.norm(predicted) * np.linalg.norm(dft))
            if not np.isfinite(denom) or denom <= 1.0e-30:
                return None
            similarity = float(np.dot(predicted, dft) / denom)
            if not np.isfinite(similarity):
                return None
            return max(-1.0, min(1.0, similarity))
    except Exception:
        return None


def _extract_postprocess_metric(
    results: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    metric_name: str,
    artifact_key: str | None,
) -> dict[str, Any]:
    postprocess = _mapping(results.get("postprocess"))
    metrics = _mapping(_mapping(postprocess.get("metrics")).get(metric_name))
    if metrics.get("enabled"):
        return metrics
    if artifact_key and artifacts.get(artifact_key):
        return {
            "enabled": True,
            "fermi_energy_path": str(artifacts.get(artifact_key)),
        }
    return {"enabled": False}


def _extract_md_info(
    case_entry: Mapping[str, Any],
    results: Mapping[str, Any],
    artifacts: Mapping[str, Any],
) -> dict[str, Any]:
    md_result = _mapping(results.get("md"))
    if not md_result and case_entry.get("md_temperature") is None:
        return {}
    info: dict[str, Any] = {}
    if case_entry.get("md_temperature") is not None:
        info["temperature"] = case_entry.get("md_temperature")
    for key, source_key in (
        ("temperature_label", "md_temperature_label"),
        ("snapshot_index", "md_snapshot_index"),
        ("snapshot_label", "md_snapshot_label"),
    ):
        if case_entry.get(source_key) is not None:
            info[key] = case_entry.get(source_key)
    for key in (
        "temperature",
        "temperature_label",
        "temperature_index",
        "seed",
        "timestep_fs",
        "warmup_steps",
        "snapshot_interval_steps",
        "snapshot_count",
        "snapshot_index",
        "snapshot_label",
        "duration_sec",
    ):
        if md_result.get(key) is not None:
            info[key] = md_result.get(key)
    if md_result.get("potential_name") is not None:
        info["potential"] = md_result.get("potential_name")
    if md_result.get("structure_path") is not None:
        info["structure_path"] = md_result.get("structure_path")
    elif artifacts.get("md_structure") is not None:
        info["structure_path"] = artifacts.get("md_structure")
    return info


def _build_md_summary(
    submission: Mapping[str, Any],
    case_reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    md_meta = _mapping(submission.get("molecular_dynamics"))
    requested = bool(md_meta.get("requested"))
    applied = bool(md_meta.get("applied"))
    if not requested and not any(_mapping(case.get("molecular_dynamics")) for case in case_reports):
        return {}

    temperatures = [
        float(_mapping(case.get("molecular_dynamics")).get("temperature"))
        for case in case_reports
        if _mapping(case.get("molecular_dynamics")).get("temperature") is not None
    ]
    unique_temperatures = sorted(set(temperatures))
    summary: dict[str, Any] = {
        "requested": requested,
        "applied": applied,
    }
    for key in (
        "generated_cases",
        "temperature_count",
        "temperature_min",
        "temperature_max",
        "timestep_fs",
        "warmup_steps",
        "snapshot_interval_steps",
        "snapshot_count",
        "potential",
        "skipped_reason",
        "source_case_id",
        "source_path",
    ):
        if md_meta.get(key) is not None:
            summary[key] = md_meta.get(key)
    if temperatures:
        summary.setdefault("generated_cases", len(temperatures))
        summary.setdefault("temperature_count", len(unique_temperatures))
        summary.setdefault("temperature_min", min(unique_temperatures))
        summary.setdefault("temperature_max", max(unique_temperatures))
    return summary


def _inspect_graph_data(path_like: Any) -> dict[str, Any]:
    path = _path_or_none(path_like)
    if path is None or not path.exists():
        return {}
    try:
        graph = load_graph_data_any(path)
    except Exception:
        return {}

    out: dict[str, Any] = {}
    if "overlap" in graph and "z" in graph:
        z = np.asarray(graph["z"]).reshape(-1)
        out.update(
            _overlap_quality_metrics(
                np.asarray(graph["overlap"]),
                z=z,
                ham_type=str(graph.get("ham_type") or "openmx"),
            )
        )
    return out


def _discover_case_entries(out_dir: Path) -> list[dict[str, Any]]:
    if _has_case_status(out_dir):
        return [{"case_id": out_dir.name, "workdir": str(out_dir)}]

    cases_root = out_dir / "cases"
    if cases_root.is_dir():
        search_root = cases_root
    else:
        search_root = out_dir

    cases: list[dict[str, Any]] = []
    for child in sorted(search_root.iterdir()):
        if not child.is_dir():
            continue
        if not _has_case_status(child):
            continue
        source = ""
        success_payload = _load_json(_case_status_file(child, "SUCCESS.json"))
        source = str(_mapping(success_payload.get("artifacts")).get("structure", ""))
        cases.append({"case_id": child.name, "workdir": str(child), "source_path": source})
    return cases


def _bucket_case_reports(case_reports: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    out: dict[str, list[Mapping[str, Any]]] = {bucket: [] for bucket in _TEMPERATURE_BUCKET_ORDER}
    for case in case_reports:
        bucket = str(case.get("temperature_bucket", "finite_t"))
        if bucket not in out:
            out[bucket] = []
        out[bucket].append(case)
    return out


def _build_bucket_summary(case_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    summary = {
        "label": _TEMPERATURE_BUCKET_LABELS.get(
            str(case_reports[0].get("temperature_bucket", "")),
            "",
        )
        if case_reports
        else "",
        "total": len(case_reports),
        "success": sum(1 for item in case_reports if item.get("status") == "success"),
        "failed": sum(1 for item in case_reports if item.get("status") != "success"),
        "warning_count": sum(len(_normalize_messages(case.get("warnings"))) for case in case_reports),
    }
    return summary


def _infer_schema_version(submission: Mapping[str, Any], case_reports: Sequence[Mapping[str, Any]]) -> str:
    config = _mapping(submission.get("config"))
    schema_version = config.get("schema_version")
    if schema_version not in (None, ""):
        return str(schema_version)
    for case_report in case_reports:
        postprocess_report = _path_or_none(_mapping(case_report.get("artifacts")).get("hamkit_report"))
        payload = _load_json(postprocess_report) if postprocess_report is not None else {}
        if payload.get("schema_version") not in (None, ""):
            return str(payload["schema_version"])
    return get_hamnet_schema_version()


def _build_case_metric_statistics(case_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize case-level metric distributions for richer report writers."""
    return {
        "dft_hamiltonian": _metric_distribution(
            case_reports,
            metric_group="dft_hamiltonian",
            fields=(
                "absolute_error_mae",
                "absolute_error_rmse",
                "absolute_error_max",
                "dft_hamiltonian_mean_abs",
                "normalized_hamiltonian_mae",
                "relative_error_mean",
                "relative_error_p95",
                "relative_error_max",
                "raw_absolute_error_mae",
                "raw_absolute_error_rmse",
                "raw_relative_error_mean",
                "zero_point_shift_abs",
            ),
        ),
        "dft_band": _metric_distribution(
            case_reports,
            metric_group="dft_band",
            fields=(
                "absolute_error_mae",
                "absolute_error_rmse",
                "absolute_error_mae_all",
                "absolute_error_rmse_all",
                "absolute_error_max",
                "signed_error_mean",
                "band_gap_absolute_error",
            ),
        ),
        "dft_berry": _metric_distribution(
            case_reports,
            metric_group="dft_berry",
            fields=(
                "absolute_error_mae",
                "absolute_error_rmse",
                "absolute_error_max",
                "signed_error_mean",
                "correlation",
            ),
        ),
        "dft_berry_metal": _metric_distribution(
            _berry_case_reports_for_type_bucket(case_reports, "metal"),
            metric_group="dft_berry",
            fields=(
                "absolute_error_mae",
                "absolute_error_rmse",
                "absolute_error_max",
                "signed_error_mean",
                "correlation",
            ),
        ),
        "dft_berry_nonmetal": _metric_distribution(
            _berry_case_reports_for_type_bucket(case_reports, "nonmetal"),
            metric_group="dft_berry",
            fields=(
                "absolute_error_mae",
                "absolute_error_rmse",
                "absolute_error_max",
                "signed_error_mean",
                "correlation",
            ),
        ),
        "dft_dos": _metric_distribution(
            case_reports,
            metric_group="dft_dos",
            fields=(
                "dos_mae",
                "dos_rmse",
                "dos_max_abs_error",
                "normalized_dos_mae",
                "spectral_shape_similarity",
                "fermi_dos_absolute_error",
            ),
        ),
        "dft_absorption": _metric_distribution(
            case_reports,
            metric_group="dft_absorption",
            fields=(
                "absorption_mae_cm_inv",
                "absorption_rmse_cm_inv",
                "absorption_max_abs_error_cm_inv",
                "normalized_absorption_mae",
                "spectral_shape_similarity",
                "peak_energy_absolute_error_eV_xx",
                "peak_energy_absolute_error_eV_yy",
                "peak_energy_absolute_error_eV_zz",
            ),
        ),
        "dft_polarization": _metric_distribution(
            case_reports,
            metric_group="dft_polarization",
            fields=(
                "polarization_abs_error_C_m2_a",
                "polarization_abs_error_C_m2_b",
                "polarization_abs_error_C_m2_c",
                "polarization_vector_error_norm_C_m2",
            ),
        ),
        "effective_mass": _metric_distribution(
            case_reports,
            metric_group="effective_mass",
            fields=(
                "effective_mass_mae_me",
                "effective_mass_rmse_me",
                "effective_mass_absolute_error_me",
                "effective_mass_relative_error",
                "vbm_principal_mass_mae_me",
                "cbm_principal_mass_mae_me",
                "band_gap_absolute_error_eV",
                "sampled_band_gap_absolute_error_eV",
                "refined_band_gap_absolute_error_eV",
            ),
        ),
    }


def _build_submission_evaluation(case_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    band_nonfinite_cases = {
        str(case.get("case_id", ""))
        for case in case_reports
        if bool(_mapping(_mapping(case.get("evaluation")).get("band_usability")).get("nonfinite"))
    }
    berry_nonfinite_cases = {
        str(case.get("case_id", ""))
        for case in case_reports
        if bool(_mapping(_mapping(case.get("evaluation")).get("berry_usability")).get("nonfinite"))
    }
    nonfinite_union = band_nonfinite_cases | berry_nonfinite_cases
    padding_values = [
        value
        for value in (
            _float_or_none(_mapping(_mapping(case.get("evaluation")).get("numerical_stability")).get("overlap_padding_ratio"))
            for case in case_reports
        )
        if value is not None and np.isfinite(value)
    ]
    invalid_ratio_values = [
        value
        for value in (
            _float_or_none(
                _mapping(_mapping(case.get("evaluation")).get("numerical_stability")).get(
                    "onsite_overlap_diag_invalid_ratio"
                )
            )
            for case in case_reports
        )
        if value is not None and np.isfinite(value)
    ]
    absdev_median_values = [
        value
        for value in (
            _float_or_none(
                _mapping(_mapping(case.get("evaluation")).get("numerical_stability")).get(
                    "onsite_overlap_diag_absdev_median"
                )
            )
            for case in case_reports
        )
        if value is not None and np.isfinite(value)
    ]
    absdev_p95_values = [
        value
        for value in (
            _float_or_none(
                _mapping(_mapping(case.get("evaluation")).get("numerical_stability")).get(
                    "onsite_overlap_diag_absdev_p95"
                )
            )
            for case in case_reports
        )
        if value is not None and np.isfinite(value)
    ]
    invalid_overlap_cases = sum(1 for value in invalid_ratio_values if value > 0.0)

    return {
        "notes": {
            "model_fidelity": "Primary Hamiltonian errors are computed after subtracting the fitted zero-point shift C*S, matching the default HamGNN training target; raw OpenMX-gauge errors and the fitted shift are reported separately. Normalized Hamiltonian MAE is the zero-aligned Hamiltonian MAE divided by the mean absolute DFT Hamiltonian matrix element over valid non-padding orbital pairs.",
            "band_usability": "Band usability uses a DFT-referenced low-energy primary window: metals use |E-E_F|<=2 eV, while gapped systems use midgap alignment with a DFT frontier window [VBM-2 eV, CBM+2 eV]; all-band MAE is reported separately as a reference.",
            "berry_usability": "Only finite Berry-comparison cases are treated as usable; correlation is summarized separately on finite cases.",
            "dos_usability": "DOS compares HamKit TDOS after shifting each calculation to its own Fermi level; the comparison window is the DFT frontier interval [VBM-2 eV, CBM+2 eV] when refined band edges are available, with a Fermi +/-2 eV fallback. Energy is in eV; TDOS and pointwise DOS errors are in states/eV/cell; spectral-shape similarity is cosine similarity between the compared TDOS curves.",
            "absorption_usability": "Absorption spectra are derived from HamKit dielectric-function outputs for xx, yy and zz directions, in cm^-1 and are evaluated only up to the DFT refined band gap plus 3 eV; normalized absorption MAE is the pointwise absorption MAE divided by the mean absolute DFT absorption over the compared window; spectral-shape similarity is cosine similarity between the compared absorption spectra; absorption is calculated and compared only when both the DFT reference and the prediction are classified as non-metal.",
            "polarization_usability": "Polarization errors use the nearest branch under the DFT polarization quantum; metallic DFT references are marked invalid.",
            "effective_mass": "Effective-mass metrics use the DFT electronic type as the reference: gapped systems compare CBM/VBM band-edge masses, while metallic/gapless systems compare Boltzmann transport effective mass at the configured temperature and chemical potential.",
            "numerical_stability": "Overlap health separates legal basis padding from real onsite-diagonal invalid values and deviation from unit normalization.",
        },
        "model_fidelity": {
            "cases_compared": _enabled_case_count(case_reports, "dft_hamiltonian"),
            "hamiltonian_mae": _case_metric_summary(case_reports, "dft_hamiltonian", "absolute_error_mae"),
            "dft_hamiltonian_mean_abs": _case_metric_summary(
                case_reports,
                "dft_hamiltonian",
                "dft_hamiltonian_mean_abs",
            ),
            "normalized_hamiltonian_mae": _case_metric_summary(
                case_reports,
                "dft_hamiltonian",
                "normalized_hamiltonian_mae",
            ),
            "hamiltonian_relative_error": _case_metric_summary(case_reports, "dft_hamiltonian", "relative_error_mean"),
            "raw_hamiltonian_mae": _case_metric_summary(case_reports, "dft_hamiltonian", "raw_absolute_error_mae"),
            "raw_hamiltonian_relative_error": _case_metric_summary(
                case_reports,
                "dft_hamiltonian",
                "raw_relative_error_mean",
            ),
            "hamiltonian_zero_point_shift": _case_metric_summary(
                case_reports,
                "dft_hamiltonian",
                "zero_point_shift_abs",
            ),
        },
        "band_usability": {
            "cases_compared": _enabled_case_count(case_reports, "dft_band"),
            **_validity_summary(case_reports, "dft_band", "absolute_error_mae"),
            "band_mae": _case_metric_summary(case_reports, "dft_band", "absolute_error_mae"),
            "gapped_cases": _dft_gap_filtered_case_count(
                case_reports,
                min_gap_ev=GAPPED_BAND_GAP_THRESHOLD_EV,
            ),
            "gapped_band_mae": _case_metric_summary_for_dft_gap(
                case_reports,
                "dft_band",
                "absolute_error_mae",
                min_gap_ev=GAPPED_BAND_GAP_THRESHOLD_EV,
            ),
            "gapped_band_gap_threshold_eV": GAPPED_BAND_GAP_THRESHOLD_EV,
            "all_band_mae": _case_metric_summary(case_reports, "dft_band", "absolute_error_mae_all"),
            "band_gap_absolute_error": _case_metric_summary(case_reports, "dft_band", "band_gap_absolute_error"),
        },
        "berry_usability": {
            "cases_compared": _enabled_case_count(case_reports, "dft_berry"),
            "classification_basis": "hamkit_effective_mass_refined",
            "metal_cases": _berry_type_bucket_count(case_reports, "metal"),
            "nonmetal_cases": _berry_type_bucket_count(case_reports, "nonmetal"),
            "unknown_electronic_type_cases": _berry_type_bucket_count(case_reports, "unknown"),
            "type_mismatch_cases": _berry_type_mismatch_count(case_reports),
            **_validity_summary(case_reports, "dft_berry", "absolute_error_mae"),
            "berry_mae": _case_metric_summary(case_reports, "dft_berry", "absolute_error_mae"),
            "correlation": _case_metric_summary(case_reports, "dft_berry", "correlation"),
        },
        "berry_metal_usability": _berry_usability_for_type_bucket(case_reports, "metal"),
        "berry_nonmetal_usability": _berry_usability_for_type_bucket(case_reports, "nonmetal"),
        "dos_usability": {
            "cases_compared": _enabled_case_count(case_reports, "dft_dos"),
            "energy_unit": "eV",
            "dos_unit": "states/eV/cell",
            "normalized_dos_mae_unit": "1/eV",
            **_validity_summary(case_reports, "dft_dos", "dos_mae"),
            "dos_mae": _case_metric_summary(case_reports, "dft_dos", "dos_mae"),
            "normalized_dos_mae": _case_metric_summary(case_reports, "dft_dos", "normalized_dos_mae"),
            "spectral_shape_similarity": _case_metric_summary(
                case_reports,
                "dft_dos",
                "spectral_shape_similarity",
            ),
            "fermi_dos_absolute_error": _case_metric_summary(case_reports, "dft_dos", "fermi_dos_absolute_error"),
        },
        "absorption_usability": {
            "cases_compared": _enabled_case_count(case_reports, "dft_absorption"),
            "skipped_cases": _metric_status_count(
                case_reports,
                "dft_absorption",
                {
                    "metallic_skipped",
                    "electronic_type_mismatch_skipped",
                    "classification_unavailable_skipped",
                },
            ),
            "metal_skipped_cases": _metric_status_count(case_reports, "dft_absorption", "metallic_skipped"),
            "type_mismatch_skipped_cases": _metric_status_count(
                case_reports,
                "dft_absorption",
                "electronic_type_mismatch_skipped",
            ),
            "classification_unavailable_skipped_cases": _metric_status_count(
                case_reports,
                "dft_absorption",
                "classification_unavailable_skipped",
            ),
            **_validity_summary(case_reports, "dft_absorption", "absorption_mae_cm_inv"),
            "absorption_mae_cm_inv": _case_metric_summary(
                case_reports,
                "dft_absorption",
                "absorption_mae_cm_inv",
            ),
            "normalized_absorption_mae": _case_metric_summary(
                case_reports,
                "dft_absorption",
                "normalized_absorption_mae",
            ),
            "spectral_shape_similarity": _case_metric_summary(
                case_reports,
                "dft_absorption",
                "spectral_shape_similarity",
            ),
            "absorption_rmse_cm_inv": _case_metric_summary(
                case_reports,
                "dft_absorption",
                "absorption_rmse_cm_inv",
            ),
            "peak_energy_absolute_error_eV_xx": _case_metric_summary(
                case_reports,
                "dft_absorption",
                "peak_energy_absolute_error_eV_xx",
            ),
            "peak_energy_absolute_error_eV_yy": _case_metric_summary(
                case_reports,
                "dft_absorption",
                "peak_energy_absolute_error_eV_yy",
            ),
            "peak_energy_absolute_error_eV_zz": _case_metric_summary(
                case_reports,
                "dft_absorption",
                "peak_energy_absolute_error_eV_zz",
            ),
        },
        "polarization_usability": {
            "cases_compared": _enabled_case_count(case_reports, "dft_polarization"),
            **_validity_summary(case_reports, "dft_polarization", "polarization_vector_error_norm_C_m2"),
            "polarization_vector_error_norm_C_m2": _case_metric_summary(
                case_reports,
                "dft_polarization",
                "polarization_vector_error_norm_C_m2",
            ),
            "polarization_abs_error_C_m2_a": _case_metric_summary(
                case_reports,
                "dft_polarization",
                "polarization_abs_error_C_m2_a",
            ),
            "polarization_abs_error_C_m2_b": _case_metric_summary(
                case_reports,
                "dft_polarization",
                "polarization_abs_error_C_m2_b",
            ),
            "polarization_abs_error_C_m2_c": _case_metric_summary(
                case_reports,
                "dft_polarization",
                "polarization_abs_error_C_m2_c",
            ),
        },
        "effective_mass": {
            "cases_compared": _enabled_case_count(case_reports, "effective_mass"),
            "valid_cases": _effective_mass_valid_count(case_reports),
            "valid_case_rate": _effective_mass_valid_rate(case_reports),
            "invalid_case_breakdown": _effective_mass_invalid_case_breakdown(case_reports),
            "type_mismatch_cases": _effective_mass_type_mismatch_count(case_reports),
            "semiconductor_cases": _effective_mass_reference_type_count(case_reports, "semiconductor"),
            "metal_cases": _effective_mass_reference_type_count(case_reports, "metal"),
            "band_edge_mass_mae": _case_metric_summary(case_reports, "effective_mass", "effective_mass_mae_me"),
            "band_edge_gap_absolute_error": _case_metric_summary(
                case_reports,
                "effective_mass",
                "band_gap_absolute_error_eV",
            ),
            "band_edge_refined_gap_absolute_error": _case_metric_summary(
                case_reports,
                "effective_mass",
                "refined_band_gap_absolute_error_eV",
            ),
            "transport_mass_absolute_error": _case_metric_summary(
                case_reports,
                "effective_mass",
                "effective_mass_absolute_error_me",
            ),
            "transport_mass_relative_error": _case_metric_summary(
                case_reports,
                "effective_mass",
                "effective_mass_relative_error",
            ),
        },
        "numerical_stability": {
            "cases_evaluated": len(invalid_ratio_values),
            "overlap_padding_ratio": _numeric_summary(padding_values),
            "onsite_overlap_diag_invalid_ratio": _numeric_summary(invalid_ratio_values),
            "onsite_overlap_diag_invalid_cases": invalid_overlap_cases,
            "onsite_overlap_diag_invalid_case_rate": (
                float(invalid_overlap_cases) / float(len(invalid_ratio_values)) if invalid_ratio_values else None
            ),
            "onsite_overlap_diag_absdev_median": _numeric_summary(absdev_median_values),
            "onsite_overlap_diag_absdev_p95": _numeric_summary(absdev_p95_values),
            "nonfinite_band_cases": len(band_nonfinite_cases),
            "nonfinite_berry_cases": len(berry_nonfinite_cases),
            "nonfinite_band_or_berry_cases": len(nonfinite_union),
            "nonfinite_band_or_berry_case_rate": (
                float(len(nonfinite_union)) / float(len(case_reports)) if case_reports else None
            ),
        },
    }


def _build_case_evaluation(case_report: Mapping[str, Any]) -> dict[str, Any]:
    metrics = _mapping(case_report.get("metrics"))
    hamiltonian = _mapping(metrics.get("dft_hamiltonian"))
    band = _mapping(metrics.get("dft_band"))
    berry = _mapping(metrics.get("dft_berry"))
    dos = _mapping(metrics.get("dft_dos"))
    absorption = _mapping(metrics.get("dft_absorption"))
    polarization = _mapping(metrics.get("dft_polarization"))
    effective_mass = _mapping(metrics.get("effective_mass"))
    p0 = _mapping(metrics.get("p0"))
    band_mae = _float_or_none(band.get("absolute_error_mae"))
    all_band_mae = _float_or_none(band.get("absolute_error_mae_all"))
    berry_mae = _float_or_none(berry.get("absolute_error_mae"))
    return {
        "model_fidelity": {
            "enabled": bool(hamiltonian.get("enabled")),
            "hamiltonian_mae": _float_or_none(hamiltonian.get("absolute_error_mae")),
            "dft_hamiltonian_mean_abs": _float_or_none(hamiltonian.get("dft_hamiltonian_mean_abs")),
            "normalized_hamiltonian_mae": _float_or_none(hamiltonian.get("normalized_hamiltonian_mae")),
            "hamiltonian_relative_error": _float_or_none(hamiltonian.get("relative_error_mean")),
            "raw_hamiltonian_mae": _float_or_none(hamiltonian.get("raw_absolute_error_mae")),
            "raw_hamiltonian_relative_error": _float_or_none(hamiltonian.get("raw_relative_error_mean")),
            "hamiltonian_zero_point_shift": _float_or_none(hamiltonian.get("zero_point_shift_abs")),
            "valid": _is_finite_number(hamiltonian.get("absolute_error_mae")),
        },
        "band_usability": {
            "enabled": bool(band.get("enabled")),
            "valid": _is_finite_number(band.get("absolute_error_mae")),
            "nonfinite": bool(band.get("enabled")) and band_mae is not None and not np.isfinite(band_mae),
            "band_mae": band_mae,
            "all_band_mae": all_band_mae,
            "band_gap_absolute_error": _float_or_none(band.get("band_gap_absolute_error")),
        },
        "berry_usability": {
            "enabled": bool(berry.get("enabled")),
            "valid": _is_finite_number(berry.get("absolute_error_mae")),
            "nonfinite": bool(berry.get("enabled")) and berry_mae is not None and not np.isfinite(berry_mae),
            "reference_electronic_type": _berry_metric_reference_type(berry, effective_mass),
            "predicted_electronic_type": _berry_metric_predicted_type(berry, effective_mass),
            "type_bucket": _berry_metric_reference_type_bucket(berry, effective_mass),
            "type_mismatch": bool(berry.get("type_mismatch") or effective_mass.get("type_mismatch")),
            "classification_basis": str(
                berry.get("classification_basis")
                or ("hamkit_effective_mass_refined" if effective_mass.get("reference_electronic_type") else "")
            ),
            "berry_mae": berry_mae,
            "correlation": _float_or_none(berry.get("correlation")),
        },
        "dos_usability": {
            "enabled": bool(dos.get("enabled")),
            "valid": _is_finite_number(dos.get("dos_mae")),
            "status": str(dos.get("status", "")),
            "energy_unit": str(dos.get("energy_unit") or "eV"),
            "dos_unit": str(dos.get("dos_unit") or "states/eV/cell"),
            "normalized_dos_mae_unit": str(dos.get("normalized_dos_mae_unit") or "1/eV"),
            "dos_mae": _float_or_none(dos.get("dos_mae")),
            "normalized_dos_mae": _float_or_none(dos.get("normalized_dos_mae")),
            "spectral_shape_similarity": _float_or_none(dos.get("spectral_shape_similarity")),
            "fermi_dos_absolute_error": _float_or_none(dos.get("fermi_dos_absolute_error")),
        },
        "absorption_usability": {
            "enabled": bool(absorption.get("enabled")),
            "valid": _is_finite_number(absorption.get("absorption_mae_cm_inv")),
            "status": str(absorption.get("status", "")),
            "absorption_mae_cm_inv": _float_or_none(absorption.get("absorption_mae_cm_inv")),
            "normalized_absorption_mae": _float_or_none(absorption.get("normalized_absorption_mae")),
            "spectral_shape_similarity": _float_or_none(absorption.get("spectral_shape_similarity")),
            "absorption_rmse_cm_inv": _float_or_none(absorption.get("absorption_rmse_cm_inv")),
        },
        "polarization_usability": {
            "enabled": bool(polarization.get("enabled")),
            "valid": bool(polarization.get("valid")),
            "status": str(polarization.get("status", "")),
            "polarization_vector_error_norm_C_m2": _float_or_none(
                polarization.get("polarization_vector_error_norm_C_m2")
            ),
            "polarization_abs_error_C_m2_a": _float_or_none(polarization.get("polarization_abs_error_C_m2_a")),
            "polarization_abs_error_C_m2_b": _float_or_none(polarization.get("polarization_abs_error_C_m2_b")),
            "polarization_abs_error_C_m2_c": _float_or_none(polarization.get("polarization_abs_error_C_m2_c")),
        },
        "effective_mass": {
            "enabled": bool(effective_mass.get("enabled")),
            "valid": bool(effective_mass.get("valid")),
            "metric_kind": str(effective_mass.get("metric_kind", "")),
            "status": str(effective_mass.get("status", "")),
            "type_mismatch": bool(effective_mass.get("type_mismatch")),
            "reference_electronic_type": str(effective_mass.get("reference_electronic_type", "")),
            "predicted_electronic_type": str(effective_mass.get("predicted_electronic_type", "")),
            "dft_band_gap": _float_or_none(effective_mass.get("dft_band_gap_eV")),
            "predicted_band_gap": _float_or_none(effective_mass.get("predicted_band_gap_eV")),
            "dft_band_gap_source": str(effective_mass.get("dft_band_gap_source", "")),
            "predicted_band_gap_source": str(effective_mass.get("predicted_band_gap_source", "")),
            "band_edge_gap_absolute_error": _float_or_none(effective_mass.get("band_gap_absolute_error_eV")),
            "dft_refined_band_gap": _float_or_none(effective_mass.get("dft_refined_band_gap_eV")),
            "predicted_refined_band_gap": _float_or_none(effective_mass.get("predicted_refined_band_gap_eV")),
            "band_edge_mass_mae": _float_or_none(effective_mass.get("effective_mass_mae_me")),
            "transport_mass_absolute_error": _float_or_none(
                effective_mass.get("effective_mass_absolute_error_me")
            ),
            "transport_mass_relative_error": _float_or_none(effective_mass.get("effective_mass_relative_error")),
        },
        "numerical_stability": {
            "overlap_padding_ratio": _float_or_none(p0.get("overlap_padding_ratio")),
            "onsite_overlap_diag_invalid_ratio": _float_or_none(p0.get("onsite_overlap_diag_invalid_ratio")),
            "onsite_overlap_diag_absdev_median": _float_or_none(p0.get("onsite_overlap_diag_absdev_median")),
            "onsite_overlap_diag_absdev_p95": _float_or_none(p0.get("onsite_overlap_diag_absdev_p95")),
            "has_invalid_onsite_overlap": (
                _is_finite_number(p0.get("onsite_overlap_diag_invalid_ratio"))
                and float(p0.get("onsite_overlap_diag_invalid_ratio")) > 0.0
            ),
        },
    }


def _metric_distribution(
    case_reports: Sequence[Mapping[str, Any]],
    *,
    metric_group: str,
    fields: Sequence[str],
) -> dict[str, Any]:
    enabled_cases = [
        _mapping(_mapping(case.get("metrics")).get(metric_group))
        for case in case_reports
        if _mapping(_mapping(case.get("metrics")).get(metric_group)).get("enabled")
    ]
    out: dict[str, Any] = {
        "enabled": bool(enabled_cases),
        "cases_compared": len(enabled_cases),
        "fields": {},
    }
    for field in fields:
        values: list[float] = []
        for metrics in enabled_cases:
            value = metrics.get(field)
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(numeric):
                values.append(numeric)
        if not values:
            continue
        arr = np.asarray(values, dtype=np.float64)
        variance, std = _safe_variance_and_std(arr)
        out["fields"][field] = {
            "count": int(arr.size),
            "mean": float(np.mean(arr)),
            "variance": variance,
            "std": std,
            "min": float(np.min(arr)),
            "p05": float(np.percentile(arr, 5)),
            "median": float(np.median(arr)),
            "p90": float(np.percentile(arr, 90)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": float(np.max(arr)),
        }
    return out


def _enabled_case_count(case_reports: Sequence[Mapping[str, Any]], metric_group: str) -> int:
    return sum(
        1
        for case in case_reports
        if bool(_mapping(_mapping(case.get("metrics")).get(metric_group)).get("enabled"))
    )


def _metric_status_count(
    case_reports: Sequence[Mapping[str, Any]],
    metric_group: str,
    status: str | set[str],
) -> int:
    if isinstance(status, set):
        targets = {str(item).strip().lower() for item in status}
    else:
        targets = {str(status).strip().lower()}
    return sum(
        1
        for case in case_reports
        if str(_mapping(_mapping(case.get("metrics")).get(metric_group)).get("status", "")).strip().lower()
        in targets
    )


def _berry_usability_for_type_bucket(
    case_reports: Sequence[Mapping[str, Any]],
    type_bucket: str,
) -> dict[str, Any]:
    filtered = _berry_case_reports_for_type_bucket(case_reports, type_bucket)
    return {
        "cases_compared": _enabled_case_count(filtered, "dft_berry"),
        "classification_basis": "hamkit_effective_mass_refined",
        **_validity_summary(filtered, "dft_berry", "absolute_error_mae"),
        "berry_mae": _case_metric_summary(filtered, "dft_berry", "absolute_error_mae"),
        "correlation": _case_metric_summary(filtered, "dft_berry", "correlation"),
    }


def _berry_case_reports_for_type_bucket(
    case_reports: Sequence[Mapping[str, Any]],
    type_bucket: str,
) -> list[Mapping[str, Any]]:
    target = str(type_bucket).strip().lower()
    return [case for case in case_reports if _berry_case_reference_type_bucket(case) == target]


def _berry_type_bucket_count(case_reports: Sequence[Mapping[str, Any]], type_bucket: str) -> int:
    target = str(type_bucket).strip().lower()
    return sum(
        1
        for case in case_reports
        if _mapping(_mapping(case.get("metrics")).get("dft_berry")).get("enabled")
        and _berry_case_reference_type_bucket(case) == target
    )


def _berry_type_mismatch_count(case_reports: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        1
        for case in case_reports
        if _mapping(_mapping(case.get("metrics")).get("dft_berry")).get("enabled")
        and bool(_mapping(_mapping(case.get("metrics")).get("dft_berry")).get("type_mismatch"))
    )


def _berry_case_reference_type_bucket(case_report: Mapping[str, Any]) -> str:
    metrics = _mapping(case_report.get("metrics"))
    return _berry_metric_reference_type_bucket(
        _mapping(metrics.get("dft_berry")),
        _mapping(metrics.get("effective_mass")),
    )


def _berry_metric_reference_type_bucket(
    berry_metrics: Mapping[str, Any],
    effective_mass_metrics: Mapping[str, Any],
) -> str:
    electronic_type = _berry_metric_reference_type(berry_metrics, effective_mass_metrics)
    if electronic_type == "metal":
        return "metal"
    if electronic_type and electronic_type != "unknown":
        return "nonmetal"
    return "unknown"


def _berry_metric_reference_type(
    berry_metrics: Mapping[str, Any],
    effective_mass_metrics: Mapping[str, Any],
) -> str:
    berry = _mapping(berry_metrics)
    for key in ("reference_electronic_type", "dft_electronic_type", "electronic_type"):
        electronic_type = str(berry.get(key, "") or "").strip().lower()
        if electronic_type and electronic_type != "unknown":
            return electronic_type
    mass_type = str(_mapping(effective_mass_metrics).get("reference_electronic_type", "") or "").strip().lower()
    return mass_type if mass_type else "unknown"


def _berry_metric_predicted_type(
    berry_metrics: Mapping[str, Any],
    effective_mass_metrics: Mapping[str, Any],
) -> str:
    berry_type = str(_mapping(berry_metrics).get("predicted_electronic_type", "") or "").strip().lower()
    if berry_type and berry_type != "unknown":
        return berry_type
    mass_type = str(_mapping(effective_mass_metrics).get("predicted_electronic_type", "") or "").strip().lower()
    return mass_type if mass_type else "unknown"


def _effective_mass_valid_count(case_reports: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        1
        for case in case_reports
        if bool(_mapping(_mapping(case.get("metrics")).get("effective_mass")).get("valid"))
    )


def _effective_mass_valid_rate(case_reports: Sequence[Mapping[str, Any]]) -> float | None:
    enabled = _enabled_case_count(case_reports, "effective_mass")
    if enabled <= 0:
        return None
    return float(_effective_mass_valid_count(case_reports)) / float(enabled)


def _effective_mass_type_mismatch_count(case_reports: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        1
        for case in case_reports
        if bool(_mapping(_mapping(case.get("metrics")).get("effective_mass")).get("type_mismatch"))
    )


def _effective_mass_invalid_case_breakdown(case_reports: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, dict[str, Any]] = {}
    for case in case_reports:
        metrics = _mapping(_mapping(case.get("metrics")).get("effective_mass"))
        if not bool(metrics.get("enabled")) or bool(metrics.get("valid")):
            continue
        kind = _effective_mass_invalid_kind(metrics)
        bucket = str(case.get("temperature_bucket") or "").strip().lower()
        if bucket not in {"zero_k", "finite_t"}:
            bucket = _temperature_bucket_from_label(case.get("temperature_label"))
        row = counts.setdefault(kind, {"kind": kind, "total": 0, "zero_k": 0, "finite_t": 0})
        row["total"] += 1
        row[bucket] += 1
    return sorted(
        counts.values(),
        key=lambda item: (-int(item.get("total", 0) or 0), str(item.get("kind", ""))),
    )


def _effective_mass_invalid_kind(metrics: Mapping[str, Any]) -> str:
    status = str(metrics.get("status") or "").strip()
    if status:
        return status
    if bool(metrics.get("type_mismatch")):
        return "type_mismatch"
    metric_kind = str(metrics.get("metric_kind") or "").strip()
    if metric_kind:
        return f"invalid_{metric_kind}"
    return "invalid"


def _effective_mass_reference_type_count(case_reports: Sequence[Mapping[str, Any]], electronic_type: str) -> int:
    target = str(electronic_type).strip().lower()
    return sum(
        1
        for case in case_reports
        if str(
            _mapping(_mapping(case.get("metrics")).get("effective_mass")).get("reference_electronic_type", "")
        ).strip().lower()
        == target
    )


def _validity_summary(
    case_reports: Sequence[Mapping[str, Any]],
    metric_group: str,
    field: str,
) -> dict[str, Any]:
    enabled = 0
    valid = 0
    nonfinite = 0
    missing = 0
    for case in case_reports:
        payload = _mapping(_mapping(case.get("metrics")).get(metric_group))
        if not payload.get("enabled"):
            continue
        enabled += 1
        numeric = _float_or_none(payload.get(field))
        if numeric is None:
            missing += 1
        elif np.isfinite(numeric):
            valid += 1
        else:
            nonfinite += 1
    return {
        "valid_cases": valid,
        "valid_case_rate": (float(valid) / float(enabled)) if enabled else None,
        "nonfinite_cases": nonfinite,
        "missing_cases": missing,
    }


def _case_metric_summary(
    case_reports: Sequence[Mapping[str, Any]],
    metric_group: str,
    field: str,
) -> dict[str, Any]:
    values: list[float] = []
    for case in case_reports:
        payload = _mapping(_mapping(case.get("metrics")).get(metric_group))
        if not payload.get("enabled"):
            continue
        numeric = _float_or_none(payload.get(field))
        if numeric is None or not np.isfinite(numeric):
            continue
        values.append(numeric)
    return _numeric_summary(values)


def _dft_gap_filtered_case_count(
    case_reports: Sequence[Mapping[str, Any]],
    *,
    min_gap_ev: float,
) -> int:
    count = 0
    for case in case_reports:
        band_payload = _mapping(_mapping(case.get("metrics")).get("dft_band"))
        if not band_payload.get("enabled"):
            continue
        gap = _preferred_dft_gap_for_band_usability(case)
        if gap is not None and np.isfinite(gap) and gap > float(min_gap_ev):
            count += 1
    return count


def _case_metric_summary_for_dft_gap(
    case_reports: Sequence[Mapping[str, Any]],
    metric_group: str,
    field: str,
    *,
    min_gap_ev: float,
) -> dict[str, Any]:
    values: list[float] = []
    for case in case_reports:
        band_payload = _mapping(_mapping(case.get("metrics")).get("dft_band"))
        if not band_payload.get("enabled"):
            continue
        gap = _preferred_dft_gap_for_band_usability(case)
        if gap is None or not np.isfinite(gap) or gap <= float(min_gap_ev):
            continue
        payload = _mapping(_mapping(case.get("metrics")).get(metric_group))
        if not payload.get("enabled"):
            continue
        numeric = _float_or_none(payload.get(field))
        if numeric is None or not np.isfinite(numeric):
            continue
        values.append(numeric)
    return _numeric_summary(values)


def _preferred_dft_gap_for_band_usability(case: Mapping[str, Any]) -> float | None:
    """Return the best available DFT gap for band-usability bucket decisions."""
    metrics = _mapping(case.get("metrics"))
    effective_mass = _mapping(metrics.get("effective_mass"))
    berry = _mapping(metrics.get("dft_berry"))
    band = _mapping(metrics.get("dft_band"))

    for payload in (effective_mass, berry, band):
        gap = _float_or_none(payload.get("dft_refined_band_gap_eV"))
        if gap is not None:
            return gap
        gap = _float_or_none(payload.get("dft_refined_band_gap"))
        if gap is not None:
            return gap

    for payload in (effective_mass, berry, band):
        source = str(payload.get("dft_band_gap_source", "") or "").strip().lower()
        if source == "refined":
            gap = _float_or_none(payload.get("dft_band_gap_eV", payload.get("dft_band_gap")))
            if gap is not None:
                return gap

    for payload in (effective_mass, berry, band):
        gap = _float_or_none(payload.get("dft_band_gap_eV", payload.get("dft_band_gap")))
        if gap is not None:
            return gap

    return None


def _numeric_summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    variance, std = _safe_variance_and_std(arr)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "variance": variance,
        "std": std,
        "min": float(np.min(arr)),
        "p05": float(np.percentile(arr, 5)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_finite_number(value: Any) -> bool:
    numeric = _float_or_none(value)
    return bool(numeric is not None and np.isfinite(numeric))


def _safe_variance_and_std(arr: np.ndarray) -> tuple[float | None, float | None]:
    if arr.size == 0:
        return None, None
    max_abs = float(np.max(np.abs(arr)))
    if not np.isfinite(max_abs) or max_abs > 1.0e150:
        return None, None
    with np.errstate(over="ignore", invalid="ignore"):
        variance = float(np.var(arr))
        std = float(np.std(arr))
    if not np.isfinite(variance):
        variance = None
    if not np.isfinite(std):
        std = None
    return variance, std


def _model_metadata(model_path: Path | None) -> dict[str, Any]:
    if model_path is None:
        return {"path": "", "name": "unknown", "sha256": None}
    return {
        "path": str(model_path),
        "name": model_path.name,
        "sha256": _sha256(model_path) if model_path.exists() and model_path.is_file() else None,
    }


def _existing_report_paths(submission: Mapping[str, Any]) -> tuple[Path, Path] | None:
    report_json = _path_or_none(submission.get("report_json"))
    report_md = _path_or_none(submission.get("report_md"))
    if report_json is None or report_md is None:
        return None
    return report_json, report_md


def _submission_out_dir(submission: Mapping[str, Any]) -> Path | None:
    config = _mapping(submission.get("config"))
    return _path_or_none(config.get("out"))


def _normalize_messages(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [dict(value)]
    if isinstance(value, (list, tuple)):
        out: list[dict[str, Any]] = []
        for item in value:
            if isinstance(item, dict):
                out.append(dict(item))
            else:
                out.append({"message": str(item)})
        return out
    return [{"message": str(value)}]


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _path_or_none(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    return Path(str(value)).expanduser().resolve()


def _load_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _case_status_file(workdir: Path | None, filename: str) -> Path | None:
    if workdir is None:
        return None
    status_path = workdir / "status" / filename
    if status_path.exists():
        return status_path
    legacy_path = workdir / filename
    return legacy_path


def _has_case_status(workdir: Path) -> bool:
    return _case_status_file(workdir, "SUCCESS.json").exists() or _case_status_file(workdir, "FAILURE.json").exists()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
