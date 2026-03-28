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
    _aggregate_dft_hamiltonian_metrics,
    _aggregate_p0_metrics,
    _collect_report_warnings,
    _overlap_anomaly_ratio,
)
from ..runner.prepare import load_graph_data_any
from .writer import write_run_report

_TERMINAL_SUBMISSION_STATES = {"success", "failed", "partial_failed"}


def ensure_submission_report(
    submission: Mapping[str, Any],
    *,
    workflows: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[Path, Path] | None:
    """Return existing report paths or build fresh ones for terminal submissions."""
    state = str(submission.get("state", "")).strip().lower()
    if state not in _TERMINAL_SUBMISSION_STATES:
        return _existing_report_paths(submission)

    out_dir = _submission_out_dir(submission)
    if out_dir is None:
        return None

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
    summary = {
        "total": len(case_reports),
        "success": sum(1 for item in case_reports if item.get("status") == "success"),
        "failed": sum(1 for item in case_reports if item.get("status") != "success"),
    }
    if warnings:
        summary["warning_count"] = len(warnings)

    model_path = _path_or_none(config.get("model"))
    report: dict[str, Any] = {
        "run_id": str(submission.get("id") or submission.get("run_id") or "submission"),
        "schema_version": _infer_schema_version(submission, case_reports),
        "backend": "openmx",
        "summary": summary,
        "metrics": {
            "p0": _aggregate_p0_metrics(case_reports),
            "p1": {},
            "dft_hamiltonian": _aggregate_dft_hamiltonian_metrics(case_reports),
            "dft_berry": _aggregate_dft_berry_metrics(case_reports),
        },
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

    warnings = _normalize_messages(details.get("warnings"))
    overlap_meta = _inspect_graph_data(artifacts.get("graph_data"))

    workflow_state = str(workflow.get("state", "")).strip().lower()
    if workflow_state == "success" or success_payload.get("stage_code") == "SUCCESS":
        status = "success"
    elif workflow_state == "failed" or failure_payload.get("stage_code") == "FAILED":
        status = "failed"
    else:
        status = "failed"

    errors = _normalize_messages(details.get("errors"))
    if status != "success" and not errors and failure_payload:
        errors.append(
            {
                "stage": str(failure_payload.get("stage_name", "workflow")),
                "message": str(failure_payload.get("details", "workflow failed")),
            }
        )

    requested_tasks = _requested_hamkit_tasks(details, results, artifacts)
    predict_metrics = _prediction_metrics(
        prediction_path=artifacts.get("prediction_hamiltonian"),
        status=status,
    )
    p0_metrics = {
        "predict_failed": predict_metrics["predict_failed"],
        "band_failed": int("band" in requested_tasks and not artifacts.get("task_band") and not artifacts.get("hamkit_band")),
        "diag_failed": 0,
        "ham_nan": predict_metrics["ham_nan"],
        "ham_inf": predict_metrics["ham_inf"],
        "overlap_anomaly_ratio": float(overlap_meta.get("overlap_anomaly_ratio", 0.0)),
    }

    dft_metrics = _extract_dft_metrics(results, artifacts)
    dft_berry_metrics = _extract_dft_berry_metrics(results, artifacts)
    case_report: dict[str, Any] = {
        "case_id": case_id,
        "source": source,
        "structure_file": structure_file,
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "artifacts": artifacts,
        "metrics": {
            "p0": p0_metrics,
            "dft_hamiltonian": dft_metrics,
            "dft_berry": dft_berry_metrics,
        },
    }

    stage_jobs = _mapping(success_payload.get("stage_jobs"))
    stage_jobs.update(_mapping(details.get("stage_jobs")))
    if stage_jobs:
        case_report["stage_jobs"] = stage_jobs
    md_info = _extract_md_info(case_entry, results, artifacts)
    if md_info:
        case_report["molecular_dynamics"] = md_info
    return case_report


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
        inferred: list[str] = []
        for task_name in DEFAULT_HAMKIT_TASKS:
            if artifacts.get(f"task_{task_name}") or artifacts.get(f"hamkit_{task_name}"):
                inferred.append(task_name)
        tasks = inferred
    return set(tasks)


def _prediction_metrics(*, prediction_path: Any, status: str) -> dict[str, int]:
    path = _path_or_none(prediction_path)
    if path is None or not path.exists():
        return {"predict_failed": 0 if status == "success" else 1, "ham_nan": 0, "ham_inf": 0}

    data = np.load(path, allow_pickle=False)
    return {
        "predict_failed": 0,
        "ham_nan": int(np.isnan(data).sum()),
        "ham_inf": int(np.isinf(data).sum()),
    }


def _extract_dft_metrics(results: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
    postprocess = _mapping(results.get("postprocess"))
    metrics = _mapping(_mapping(postprocess.get("metrics")).get("dft_hamiltonian"))
    if metrics.get("enabled"):
        return metrics

    compare_json = _path_or_none(artifacts.get("dft_hamiltonian_comparison_json"))
    compare_payload = _load_json(compare_json) if compare_json is not None else {}
    if compare_payload.get("enabled"):
        return compare_payload
    return {"enabled": False}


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
        out["overlap_anomaly_ratio"] = float(
            _overlap_anomaly_ratio(np.asarray(graph["overlap"]), onsite_rows=int(z.shape[0]))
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
