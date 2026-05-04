from __future__ import annotations

"""HTTP API for submitting, monitoring, and controlling Hambench workflows."""

import argparse
import json
import logging
import os
import socket
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Iterable

from celery.result import AsyncResult
from flask import Flask, has_request_context, jsonify, request, url_for

from ..api.submit_bundle import extract_submit_request
from ..api.submit_schema import (
    infer_submission_kind,
    normalize_submit_config,
    select_submit_section,
)
from ..md import (
    DEFAULT_MD_SNAPSHOT_COUNT,
    DEFAULT_MD_SNAPSHOT_INTERVAL_STEPS,
    DEFAULT_MD_TIMESTEP_FS,
    DEFAULT_MD_WARMUP_STEPS,
    md_requested,
    md_task_specs,
    sanitize_case_id,
)
from ..runner.pipeline import _reset_output_dir
from ..runner.prepare import discover_cases, iter_openmx_dft_cases, materialize_supercell_cases
from .config import load_orchestrator_config_from_env, set_active_config_path
from .utils import find_free_port, write_server_info


logger = logging.getLogger(__name__)

SUBMISSION_HASH = "workflow_submissions"
SUBMISSION_EXPANSION_BATCH_SIZE = int(os.environ.get("HAMBENCH_SUBMISSION_EXPANSION_BATCH_SIZE", "100"))


def create_orchestrator_app() -> Flask:
    """Create the Flask application exposing the public Hambench API."""
    from . import tasks as task_mod
    _restore_submissions_from_disk(task_mod)

    app = Flask(__name__)

    @app.errorhandler(ValueError)
    def handle_value_error(error: ValueError) -> Any:
        return jsonify({"error": str(error)}), 400

    @app.get("/ready")
    def ready() -> Any:
        return jsonify({"status": "ok", "name": "hambench"})

    @app.post("/v1/submit")
    def submit_public() -> Any:
        cfg = load_orchestrator_config_from_env()
        payload = extract_submit_request(request, upload_root=Path(cfg.state_dir) / "uploads")
        _infer_submit_command(payload)
        section = _select_submit_section(payload)
        response = _submit_workflows(task_mod, section)
        return jsonify(response), 202

    @app.get("/v1/status/<item_id>")
    def get_public_status(item_id: str) -> Any:
        submission = _submission_status(task_mod, item_id)
        if submission is not None:
            return jsonify(submission)
        workflow = _public_workflow_status(task_mod, item_id, allow_missing=True)
        if workflow is not None:
            return jsonify(workflow)
        return jsonify({"error": f"id not found: {item_id}"}), 404

    @app.get("/v1/status")
    def list_public_status() -> Any:
        items = _active_submission_statuses(task_mod)
        return jsonify(
            {
                "kind": "submission_list",
                "count": len(items),
                "items": items,
            }
        )

    @app.post("/v1/control/stop/<item_id>")
    def stop_public(item_id: str) -> Any:
        response = _control_workflows(task_mod, item_id, action="stop")
        if response is None:
            return jsonify({"error": f"id not found: {item_id}"}), 404
        return jsonify(response)

    @app.post("/v1/control/resume/<item_id>")
    def resume_public(item_id: str) -> Any:
        response = _control_workflows(task_mod, item_id, action="resume")
        if response is None:
            return jsonify({"error": f"id not found: {item_id}"}), 404
        return jsonify(response)

    return app


def run_orchestrator_server() -> None:
    """Start the public HTTP server and publish its discovery file."""
    cfg = load_orchestrator_config_from_env()
    port = int(cfg.port) if int(cfg.port) > 0 else find_free_port()
    advertise_host = cfg.advertise_host
    if advertise_host in (None, "", "0.0.0.0", "127.0.0.1", "localhost"):
        advertise_host = os.environ.get("SLURMD_NODENAME") or os.environ.get("HOSTNAME") or socket.getfqdn()
    if cfg.server_info_path is not None:
        write_server_info(cfg.server_info_path, host=str(advertise_host), port=port, service="hambench")
    app = create_orchestrator_app()
    logger.info(
        "HamBench backend start | bind_host=%s | advertise_host=%s | port=%d | state_dir=%s",
        cfg.host,
        advertise_host,
        port,
        cfg.state_dir,
    )
    try:
        from waitress import serve

        serve(app, host=cfg.host, port=port, threads=max(4, int(cfg.http_workers)))
        return
    except Exception:
        logger.warning("waitress unavailable, fallback to Flask built-in server")
    app.run(host=cfg.host, port=port, threaded=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for launching the orchestrator HTTP service."""
    parser = argparse.ArgumentParser(description="Run HamBench unified backend service")
    parser.add_argument("--config", default=None, help="backend config yaml/json")
    args = parser.parse_args(argv)
    if args.config:
        set_active_config_path(Path(args.config))
    run_orchestrator_server()
    return 0


def _submit_workflows(task_mod: Any, section: dict[str, Any]) -> dict[str, Any]:
    """Create a submission and expand per-case workflow tasks asynchronously."""
    data = normalize_submit_config(section)
    structures = Path(str(data["structures"])).expanduser().resolve()
    if not structures.exists():
        raise ValueError(f"structures path not found: {structures}")
    submission_id = uuid.uuid4().hex[:12]
    md_meta = {
        "requested": md_requested(data),
        "applied": False,
        "generated_cases": 0,
    }
    submission = {
        "id": submission_id,
        "kind": "submission",
        "state": "expanding",
        "created_at": time.time(),
        "updated_at": time.time(),
        "workflow_ids": [],
        "cases": [],
        "summary": {
            "total": 0,
            "queued": 0,
            "running": 0,
            "success": 0,
            "failed": 0,
            "interrupted": 0,
        },
        "config": dict(data),
        "molecular_dynamics": md_meta,
        "expansion": {
            "status": "queued",
            "submitted": 0,
            "started_at": None,
            "updated_at": time.time(),
            "batch_size": SUBMISSION_EXPANSION_BATCH_SIZE,
        },
    }
    if str(data.get("mode", "predict")).strip().lower() == "train":
        submission["train"] = {
            "status": "expanding",
            "job_id": None,
            "updated_at": time.time(),
            "artifacts": {},
            "errors": [],
        }
    _persist_submission(task_mod, submission)
    thread = threading.Thread(
        target=_expand_submission_workflows,
        args=(task_mod, submission_id, dict(data)),
        name=f"hambench-expand-{submission_id}",
        daemon=True,
    )
    thread.start()
    return {
        "status": "accepted",
        "kind": "submission",
        "id": submission_id,
        "state": "expanding",
        "workflow_ids": [],
        "count": 0,
        "status_url": url_for("get_public_status", item_id=submission_id, _external=True),
    }


def _prepare_submission_out_root(data: dict[str, Any]) -> Path:
    """Create a clean submission-level output root before any workflows start."""
    out_root = Path(str(data["out"])).expanduser().resolve()
    protected_paths: list[Path] = [Path(str(data["structures"])).expanduser().resolve()]
    model_raw = data.get("model")
    if model_raw not in (None, ""):
        protected_paths.append(Path(str(model_raw)).expanduser().resolve())
    if out_root.exists():
        _reset_output_dir(out_root, protected_paths=protected_paths)
    out_root.mkdir(parents=True, exist_ok=True)
    return out_root


def _expand_submission_workflows(task_mod: Any, submission_id: str, data: dict[str, Any]) -> None:
    """Stream case discovery and workflow creation into an existing submission."""
    started_at = time.time()
    try:
        _update_submission_expansion(
            task_mod,
            submission_id,
            status="running",
            submitted=0,
            started_at=started_at,
        )
        out_root = _prepare_submission_out_root(data)
        cases_root = out_root / "cases"
        structures = Path(str(data["structures"])).expanduser().resolve()
        input_source = str(data.get("input_source") or "structure").strip().lower()

        md_meta: dict[str, Any]
        if input_source == "openmx_dft":
            md_meta = {
                "requested": md_requested(data),
                "applied": False,
                "generated_cases": 0,
            }
            cases_iter: Iterable[dict[str, Any]] = (
                {"case": case, "md_spec": None}
                for case in iter_openmx_dft_cases(structures)
            )
        else:
            discovered_cases = discover_cases(structures)
            effective_cases = materialize_supercell_cases(
                discovered_cases,
                supercell=data.get("supercell"),
                out_root=out_root,
            )
            md_meta = _build_md_submission_metadata(data, effective_cases)
            cases_iter = _expand_cases_for_md(effective_cases, data, md_meta=md_meta)
            _update_submission_expansion(task_mod, submission_id, status="running", molecular_dynamics=md_meta)

        pending_workflow_ids: list[str] = []
        pending_case_entries: list[dict[str, Any]] = []
        submitted = 0
        for case_info in cases_iter:
            if _submission_expansion_stop_requested(task_mod, submission_id):
                _update_submission_expansion(
                    task_mod,
                    submission_id,
                    status="interrupted",
                    submitted=submitted,
                    completed_at=time.time(),
                )
                return
            case = case_info["case"]
            md_spec = case_info.get("md_spec")
            workflow_id, case_entry = _submit_one_case_workflow(
                task_mod=task_mod,
                submission_id=submission_id,
                data=data,
                md_meta=md_meta,
                case=case,
                md_spec=md_spec,
                cases_root=cases_root,
                out_root=out_root,
            )
            submitted += 1
            pending_workflow_ids.append(workflow_id)
            pending_case_entries.append(case_entry)
            if len(pending_workflow_ids) >= max(1, SUBMISSION_EXPANSION_BATCH_SIZE):
                if input_source == "openmx_dft":
                    md_meta["generated_cases"] = submitted
                _append_submission_workflows(
                    task_mod,
                    submission_id,
                    workflow_ids=pending_workflow_ids,
                    case_entries=pending_case_entries,
                    submitted=submitted,
                    molecular_dynamics=md_meta,
                )
                pending_workflow_ids = []
                pending_case_entries = []

        if pending_workflow_ids:
            if input_source == "openmx_dft":
                md_meta["generated_cases"] = submitted
            _append_submission_workflows(
                task_mod,
                submission_id,
                workflow_ids=pending_workflow_ids,
                case_entries=pending_case_entries,
                submitted=submitted,
                molecular_dynamics=md_meta,
            )

        if submitted <= 0:
            raise ValueError(f"no valid cases found under: {structures}")
        if input_source == "openmx_dft":
            md_meta["generated_cases"] = submitted
        _finish_submission_expansion(
            task_mod,
            submission_id,
            submitted=submitted,
            molecular_dynamics=md_meta,
        )
        logger.info("submission expansion completed | submission_id=%s | cases=%d", submission_id, submitted)
    except Exception as exc:
        logger.exception("submission expansion failed | submission_id=%s", submission_id)
        _fail_submission_expansion(
            task_mod,
            submission_id,
            error=str(exc),
            traceback_text=traceback.format_exc(),
        )


def _submit_one_case_workflow(
    *,
    task_mod: Any,
    submission_id: str,
    data: dict[str, Any],
    md_meta: dict[str, Any],
    case: Any,
    md_spec: dict[str, Any] | None,
    cases_root: Path,
    out_root: Path,
) -> tuple[str, dict[str, Any]]:
    workflow_params = dict(data)
    workflow_params.pop("structures", None)
    workflow_params.pop("out", None)
    workflow_params["submission_id"] = submission_id
    workflow_params["case_id"] = case.case_id
    workflow_params["molecular_dynamics"] = bool(md_meta.get("applied", False))
    if md_spec is not None:
        md_spec = dict(md_spec)
        workflow_params["md_temperature"] = md_spec["temperature"]
        workflow_params["md_temperature_index"] = md_spec["temperature_index"]
        workflow_params["md_seed"] = md_spec["seed"]
        workflow_params["md_temperature_label"] = md_spec["temperature_label"]
        workflow_params["md_snapshot_index"] = md_spec["snapshot_index"]
        workflow_params["md_snapshot_label"] = md_spec["snapshot_label"]
        workflow_params["md_snapshot_count"] = md_spec["snapshot_count"]
        workflow_params["md_output_dir"] = str((out_root / "md" / md_spec["temperature_label"]).resolve())
    elif md_requested(data):
        workflow_params["molecular_dynamics_requested"] = True
        workflow_params["molecular_dynamics_skip_reason"] = str(md_meta.get("skipped_reason") or "")
    if case.structure_path is not None:
        workflow_params["structure_path"] = str(case.structure_path.resolve())
    if case.openmx_scf_dir is not None:
        workflow_params["openmx_scf_dir"] = str(case.openmx_scf_dir.resolve())
    if case.openmx_dat_file not in (None, ""):
        workflow_params["openmx_dat_file"] = str(case.openmx_dat_file)
    if case.openmx_system_name not in (None, ""):
        workflow_params["openmx_system_name"] = str(case.openmx_system_name)
    case_workdir = cases_root / case.case_id
    workflow_params["output_dir"] = str(case_workdir)
    primary_path = case.structure_path or case.source_path
    workflow_id = str(uuid.uuid4())
    if hasattr(task_mod, "create_workflow_snapshot"):
        task_mod.create_workflow_snapshot(
            task_id=workflow_id,
            structure_file_path=str(primary_path.resolve()),
            workflow_params=workflow_params,
        )
    else:
        async_result = task_mod.start_workflow.delay(
            structure_file_path=str(primary_path.resolve()),
            workflow_params=workflow_params,
        )
        workflow_id = str(async_result.id)
    case_entry = {
        "case_id": case.case_id,
        "source_path": str(case.source_path.resolve()),
        "workdir": str(case_workdir.resolve()),
        "workflow_id": workflow_id,
        **({"md_temperature": md_spec["temperature"]} if md_spec is not None else {}),
        **({"md_temperature_label": md_spec["temperature_label"]} if md_spec is not None else {}),
        **({"md_snapshot_index": md_spec["snapshot_index"]} if md_spec is not None else {}),
        **({"md_snapshot_label": md_spec["snapshot_label"]} if md_spec is not None else {}),
    }
    return workflow_id, case_entry


def _append_submission_workflows(
    task_mod: Any,
    submission_id: str,
    *,
    workflow_ids: list[str],
    case_entries: list[dict[str, Any]],
    submitted: int,
    molecular_dynamics: dict[str, Any],
) -> None:
    submission = _submission_payload(task_mod, submission_id)
    if submission is None:
        return
    submission.setdefault("workflow_ids", []).extend(workflow_ids)
    submission.setdefault("cases", []).extend(case_entries)
    submission["updated_at"] = time.time()
    submission["state"] = "expanding"
    submission["molecular_dynamics"] = dict(molecular_dynamics)
    summary = dict(submission.get("summary") or {})
    summary["total"] = len(submission.get("workflow_ids", []))
    summary["queued"] = max(int(summary.get("queued", 0) or 0), summary["total"])
    summary.setdefault("running", 0)
    summary.setdefault("success", 0)
    summary.setdefault("failed", 0)
    summary.setdefault("interrupted", 0)
    submission["summary"] = summary
    expansion = dict(submission.get("expansion") or {})
    expansion.update({"status": "running", "submitted": submitted, "updated_at": time.time()})
    submission["expansion"] = expansion
    _persist_submission(task_mod, submission)


def _update_submission_expansion(
    task_mod: Any,
    submission_id: str,
    *,
    status: str,
    submitted: int | None = None,
    started_at: float | None = None,
    completed_at: float | None = None,
    molecular_dynamics: dict[str, Any] | None = None,
) -> None:
    submission = _submission_payload(task_mod, submission_id)
    if submission is None:
        return
    expansion = dict(submission.get("expansion") or {})
    expansion["status"] = status
    if submitted is not None:
        expansion["submitted"] = int(submitted)
    if started_at is not None:
        expansion["started_at"] = float(started_at)
    if completed_at is not None:
        expansion["completed_at"] = float(completed_at)
    expansion["updated_at"] = time.time()
    submission["expansion"] = expansion
    submission["updated_at"] = time.time()
    if status in {"queued", "running"}:
        submission["state"] = "expanding"
    elif status == "interrupted":
        submission["state"] = "interrupted"
    if molecular_dynamics is not None:
        submission["molecular_dynamics"] = dict(molecular_dynamics)
    _persist_submission(task_mod, submission)


def _finish_submission_expansion(
    task_mod: Any,
    submission_id: str,
    *,
    submitted: int,
    molecular_dynamics: dict[str, Any],
) -> None:
    submission = _submission_payload(task_mod, submission_id)
    if submission is None:
        return
    submission["state"] = "submitted"
    submission["updated_at"] = time.time()
    submission["molecular_dynamics"] = dict(molecular_dynamics)
    expansion = dict(submission.get("expansion") or {})
    expansion.update({"status": "completed", "submitted": submitted, "updated_at": time.time(), "completed_at": time.time()})
    submission["expansion"] = expansion
    summary = dict(submission.get("summary") or {})
    summary["total"] = len(submission.get("workflow_ids", []))
    summary["queued"] = max(int(summary.get("queued", 0) or 0), summary["total"])
    summary.setdefault("running", 0)
    summary.setdefault("success", 0)
    summary.setdefault("failed", 0)
    summary.setdefault("interrupted", 0)
    submission["summary"] = summary
    if _submission_mode(submission) == "train":
        train = dict(submission.get("train") or {})
        if str(train.get("status", "")).strip().lower() == "expanding":
            train["status"] = "waiting_for_prepare"
            train["updated_at"] = time.time()
        submission["train"] = train
    _persist_submission(task_mod, submission)


def _fail_submission_expansion(
    task_mod: Any,
    submission_id: str,
    *,
    error: str,
    traceback_text: str,
) -> None:
    submission = _submission_payload(task_mod, submission_id)
    if submission is None:
        return
    submission["state"] = "failed"
    submission["updated_at"] = time.time()
    submission.setdefault("errors", []).append(
        {"stage": "0/4: expand", "message": error, "traceback": traceback_text}
    )
    expansion = dict(submission.get("expansion") or {})
    expansion.update(
        {
            "status": "failed",
            "error": error,
            "traceback": traceback_text,
            "updated_at": time.time(),
            "completed_at": time.time(),
        }
    )
    submission["expansion"] = expansion
    if _submission_mode(submission) == "train":
        train = dict(submission.get("train") or {})
        train["status"] = "failed"
        train["updated_at"] = time.time()
        train.setdefault("errors", []).append({"stage": "0/2: expand", "message": error})
        submission["train"] = train
    _persist_submission(task_mod, submission)


def _submission_expansion_stop_requested(task_mod: Any, submission_id: str) -> bool:
    submission = _submission_payload(task_mod, submission_id)
    if submission is None:
        return True
    expansion = submission.get("expansion")
    if not isinstance(expansion, dict):
        return False
    return bool(expansion.get("stop_requested"))


def _build_md_submission_metadata(data: dict[str, Any], cases: list[Any]) -> dict[str, Any]:
    requested = md_requested(data)
    meta: dict[str, Any] = {
        "requested": requested,
        "applied": False,
        "generated_cases": len(cases),
    }
    if not requested:
        return meta
    if len(cases) != 1:
        meta["skipped_reason"] = f"input contains {len(cases)} structures; MD only runs when exactly one structure is submitted"
        return meta
    if getattr(cases[0], "structure_path", None) is None:
        meta["skipped_reason"] = "MD requires a structure file input; graph/pt inputs cannot be expanded by MD"
        return meta
    specs = md_task_specs(data)
    temperatures = [float(spec["temperature"]) for spec in specs]
    temperature_labels = list(dict.fromkeys(str(spec["temperature_label"]) for spec in specs))
    meta.update(
        {
            "applied": True,
            "generated_cases": len(specs),
            "temperature_count": len(temperature_labels),
            "temperature_min": min(temperatures),
            "temperature_max": max(temperatures),
            "temperature_labels": temperature_labels,
            "timestep_fs": float(data.get("md_timestep_fs", DEFAULT_MD_TIMESTEP_FS)),
            "warmup_steps": int(data.get("md_warmup_steps", DEFAULT_MD_WARMUP_STEPS)),
            "snapshot_interval_steps": int(
                data.get("md_snapshot_interval_steps", DEFAULT_MD_SNAPSHOT_INTERVAL_STEPS)
            ),
            "snapshot_count": int(data.get("md_snapshot_count", DEFAULT_MD_SNAPSHOT_COUNT)),
            "source_case_id": str(cases[0].case_id),
            "source_path": str(cases[0].source_path),
            "potential": "mace_universal",
        }
    )
    return meta


def _expand_cases_for_md(cases: list[Any], data: dict[str, Any], *, md_meta: dict[str, Any]) -> list[dict[str, Any]]:
    if not md_meta.get("applied"):
        return [{"case": case, "md_spec": None} for case in cases]
    base_case = cases[0]
    expanded: list[dict[str, Any]] = []
    for spec in md_task_specs(data):
        case_id = sanitize_case_id(f"{base_case.case_id}_{spec['temperature_label']}_{spec['snapshot_label']}")
        expanded_case = type(base_case)(
            case_id=case_id,
            source_path=base_case.source_path,
            structure_path=base_case.structure_path,
            graph_data_path=base_case.graph_data_path,
        )
        expanded.append({"case": expanded_case, "md_spec": dict(spec)})
    return expanded
def _submission_status(task_mod: Any, submission_id: str) -> dict[str, Any] | None:
    """Return the public-facing status payload for one submission id."""
    raw = task_mod.redis_client.hget(SUBMISSION_HASH, submission_id)
    if not raw:
        payload = _load_submission_from_disk(task_mod, submission_id)
        if payload is None:
            return None
        raw = json.dumps(payload)
    submission = json.loads(raw)
    include_workflows = True
    if has_request_context():
        include_workflows = (
            str(request.args.get("include_workflows", "")).strip().lower()
            in {"1", "true", "yes", "full"}
        )
    workflows = []
    public_workflows = []
    stored_summary = dict(submission.get("summary") or {})
    counts = {
        "queued": int(stored_summary.get("queued", 0) or 0),
        "running": int(stored_summary.get("running", 0) or 0),
        "success": int(stored_summary.get("success", 0) or 0),
        "failed": int(stored_summary.get("failed", 0) or 0),
        "interrupted": int(stored_summary.get("interrupted", 0) or 0),
    }
    if include_workflows:
        counts = {"queued": 0, "running": 0, "success": 0, "failed": 0, "interrupted": 0}
        for workflow_id in submission.get("workflow_ids", []):
            status = _workflow_status(task_mod, workflow_id, allow_missing=True)
            if status is None:
                counts["queued"] += 1
                continue
            workflows.append(status)
            public_workflows.append(_public_workflow_status_payload(status))
            counts[_workflow_public_state(status)] += 1

    total = int(stored_summary.get("total", 0) or len(submission.get("workflow_ids", [])))
    mode = _submission_mode(submission)
    expansion = submission.get("expansion")
    expansion_status = (
        str(expansion.get("status", "")).strip().lower()
        if isinstance(expansion, dict)
        else ""
    )
    if expansion_status == "failed":
        public_state = "failed"
    elif expansion_status in {"queued", "running"}:
        public_state = "expanding"
    elif mode == "train":
        train = dict(submission.get("train") or {})
        train_status = str(train.get("status", "waiting_for_prepare")).strip().lower()
        if train_status == "failed" or counts["failed"] > 0:
            public_state = "failed"
        elif train_status == "completed":
            public_state = "success"
        elif train_status == "interrupted":
            public_state = "interrupted"
        elif counts["running"] > 0:
            public_state = "running"
        elif counts["queued"] > 0:
            public_state = "queued"
        elif counts["interrupted"] > 0 and counts["success"] == 0:
            public_state = "interrupted"
        elif counts["success"] == total and total > 0:
            public_state = "running"
        else:
            public_state = "queued"
    else:
        if counts["failed"] > 0:
            public_state = (
                "failed"
                if counts["success"] == 0 and counts["running"] == 0 and counts["queued"] == 0 and counts["interrupted"] == 0
                else "partial_failed"
            )
        elif counts["running"] > 0:
            public_state = "running"
        elif counts["queued"] > 0:
            public_state = "queued"
        elif counts["interrupted"] > 0 and counts["success"] == 0:
            public_state = "interrupted"
        elif counts["interrupted"] > 0:
            public_state = "partial_interrupted"
        elif counts["success"] == total and total > 0:
            public_state = "success"
        else:
            public_state = "queued"

    submission["state"] = public_state
    submission["summary"] = {"total": total, **counts}
    if include_workflows:
        submission["workflows"] = public_workflows
    if expansion_status in {"queued", "running"}:
        return submission
    stored_submission = dict(submission)
    stored_submission.pop("workflows", None)
    _persist_submission(task_mod, stored_submission)
    public_submission = dict(submission)
    public_submission.pop("terminal_workflow_states", None)
    return public_submission


def _workflow_status(task_mod: Any, task_id: str, *, allow_missing: bool) -> dict[str, Any] | None:
    task_result = AsyncResult(task_id, app=task_mod.celery_app)
    response: dict[str, Any] = {
        "id": task_id,
        "kind": "workflow",
        "celery_state": task_result.state,
        "info": task_result.info,
    }
    if task_result.state == "FAILURE":
        response["traceback"] = str(task_result.traceback)
    extra = task_mod.task_status(task_id)
    if extra is None:
        if allow_missing and task_result.state == "PENDING":
            return None
        response["state"] = "queued" if task_result.state == "PENDING" else str(task_result.state).lower()
        return response

    details = extra["details"]
    response["queue"] = extra["queue"]
    response["details"] = details
    response["queue_status"] = details.get("status", "unknown")
    response["state"] = _workflow_public_state(response)
    return response


def _public_workflow_status(task_mod: Any, task_id: str, *, allow_missing: bool) -> dict[str, Any] | None:
    """Return the sanitized public status view for one workflow id."""
    status = _workflow_status(task_mod, task_id, allow_missing=allow_missing)
    if status is None:
        return None
    return _public_workflow_status_payload(status)


def _public_workflow_status_payload(status: dict[str, Any]) -> dict[str, Any]:
    """Project the internal workflow snapshot onto the stable public schema."""
    public_status = dict(status)
    details = status.get("details")
    if isinstance(details, dict):
        public_status["details"] = _public_workflow_details(details)
    return public_status


def _public_workflow_details(details: dict[str, Any]) -> dict[str, Any]:
    public_details: dict[str, Any] = {}
    if details.get("status") not in (None, ""):
        public_details["status"] = details.get("status")
    if details.get("structure_file_path") not in (None, ""):
        public_details["structure_file_path"] = details.get("structure_file_path")
    if details.get("workdir") not in (None, ""):
        public_details["workdir"] = details.get("workdir")
    if isinstance(details.get("artifacts"), dict):
        public_details["artifacts"] = dict(details["artifacts"])
    if isinstance(details.get("results"), dict):
        public_details["results"] = dict(details["results"])
    if details.get("warnings") is not None:
        public_details["warnings"] = details.get("warnings")
    if details.get("errors") is not None:
        public_details["errors"] = details.get("errors")

    stage_name, message = _latest_public_progress(details)
    if stage_name:
        public_details["stage_name"] = stage_name
    if message:
        public_details["message"] = message
    return public_details


def _latest_public_progress(details: dict[str, Any]) -> tuple[str | None, str | None]:
    status_log = details.get("status_log")
    if isinstance(status_log, list):
        for entry in reversed(status_log):
            if not isinstance(entry, dict):
                continue
            stage_name = entry.get("stage_name")
            message = entry.get("message")
            if stage_name not in (None, "") or message not in (None, ""):
                return (
                    str(stage_name) if stage_name not in (None, "") else None,
                    str(message) if message not in (None, "") else None,
                )

    errors = details.get("errors")
    if isinstance(errors, list):
        for entry in reversed(errors):
            if not isinstance(entry, dict):
                continue
            stage_name = entry.get("stage")
            message = entry.get("message")
            if stage_name not in (None, "") or message not in (None, ""):
                return (
                    str(stage_name) if stage_name not in (None, "") else None,
                    str(message) if message not in (None, "") else None,
                )
    return (None, None)


def _workflow_public_state(status: dict[str, Any]) -> str:
    details = status.get("details") or {}
    queue = str(status.get("queue", ""))
    queue_status = str(details.get("status", status.get("queue_status", ""))).strip().lower()
    celery_state = str(status.get("celery_state", "")).strip().upper()
    if queue_status in {"interrupted"} or queue == task_queue_name("interrupted"):
        return "interrupted"
    if queue_status in {"failed"} or celery_state == "FAILURE":
        return "failed"
    if queue_status in {"completed", "postprocess_completed"} or queue == task_queue_name("completed"):
        return "success"
    if queue_status in {
        "md_completed",
        "submitted_to_md",
        "prepare_completed",
        "infer_completed",
        "submitted_to_prepare",
        "submitted_to_infer",
        "submitted_to_postprocess",
        "waiting_for_infer_service",
        "infer_service_submitted",
    }:
        return "running"
    if queue_status in {"queued_for_md", "queued_for_prepare", "queued_for_infer", "queued_for_postprocess"}:
        return "queued"
    if celery_state == "PROGRESS":
        return "running"
    return "queued"


def _control_workflows(task_mod: Any, item_id: str, *, action: str) -> dict[str, Any] | None:
    """Apply stop/resume to either one submission or one workflow id."""
    submission = _submission_payload(task_mod, item_id)
    train_control: dict[str, Any] = {}
    if submission is not None:
        workflow_ids = [str(item) for item in submission.get("workflow_ids", [])]
        submission_ids = {str(submission.get("id") or item_id)}
        kind = "submission"
        expansion = submission.get("expansion")
        if action == "stop" and isinstance(expansion, dict) and str(expansion.get("status", "")).strip().lower() in {"queued", "running"}:
            expansion["stop_requested"] = True
            expansion["updated_at"] = time.time()
            submission["expansion"] = expansion
            _persist_submission(task_mod, submission)
    else:
        workflow = _workflow_status(task_mod, item_id, allow_missing=True)
        if workflow is None:
            return None
        workflow_ids = [str(item_id)]
        found_submission = _find_submission_by_workflow_id(task_mod, str(item_id))
        submission_ids = {str(found_submission.get("id"))} if found_submission is not None else set()
        kind = "workflow"

    action_fn = task_mod.interrupt_workflow if action == "stop" else task_mod.resume_workflow
    results = [action_fn(workflow_id) for workflow_id in workflow_ids]
    if submission is not None and _submission_mode(submission) == "train":
        if action == "stop":
            train_result = task_mod.interrupt_submission_train(str(submission.get("id") or item_id))
        else:
            train_result = task_mod.resume_submission_train(str(submission.get("id") or item_id))
        if train_result is not None:
            train_control = train_result
    submission_updates: dict[str, Any] = {}
    for submission_id in sorted(submission_ids):
        refreshed = _submission_status(task_mod, submission_id)
        if refreshed is not None:
            submission_updates[submission_id] = {
                "state": refreshed.get("state"),
                "summary": refreshed.get("summary"),
            }
            if _submission_mode(refreshed) == "train":
                submission_updates[submission_id]["train"] = refreshed.get("train")
    return {
        "status": "ok",
        "action": action,
        "kind": kind,
        "id": item_id,
        "count": len(results),
        "results": results,
        "submissions": submission_updates,
        **({"train": train_control} if train_control else {}),
    }


def _active_submission_statuses(task_mod: Any) -> list[dict[str, Any]]:
    """Return the compact list used by ``GET /v1/status`` and CLI ``status``."""
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for snapshot in _iter_submission_snapshots(task_mod):
        submission_id = str(snapshot.get("id") or "").strip()
        if not submission_id or submission_id in seen_ids:
            continue
        seen_ids.add(submission_id)

        submission = _submission_status(task_mod, submission_id)
        if submission is None:
            continue

        summary = submission.get("summary")
        if not isinstance(summary, dict):
            summary = {}
        running = int(summary.get("running", 0) or 0)
        queued = int(summary.get("queued", 0) or 0)
        state = str(submission.get("state", "")).strip().lower()
        if running <= 0 and queued <= 0 and state not in {"expanding", "running", "queued", "interrupted", "partial_interrupted"}:
            continue

        config = submission.get("config")
        if not isinstance(config, dict):
            config = {}

        items.append(
            {
                "id": submission_id,
                "kind": "submission",
                "state": submission.get("state"),
                "created_at": submission.get("created_at"),
                "summary": summary,
                "mode": config.get("mode"),
                "out": config.get("out"),
                "model": config.get("model"),
                "nao_max": config.get("nao_max"),
            }
        )

    def _sort_key(item: dict[str, Any]) -> tuple[int, float]:
        summary = item.get("summary")
        if not isinstance(summary, dict):
            summary = {}
        running = int(summary.get("running", 0) or 0)
        created_at_raw = item.get("created_at")
        try:
            created_at = float(created_at_raw)
        except Exception:
            created_at = 0.0
        return (0 if running > 0 else 1, -created_at)

    items.sort(key=_sort_key)
    return items


def task_queue_name(name: str) -> str:
    return {
        "completed": "completed_tasks",
        "interrupted": "interrupted_tasks",
    }.get(name, name)


def _infer_submit_command(payload: dict[str, Any]) -> str:
    return infer_submission_kind(payload, command_container="request")


def _select_submit_section(payload: dict[str, Any]) -> dict[str, Any]:
    return select_submit_section(payload)


def _submission_state_dir(task_mod: Any) -> Path | None:
    config = getattr(task_mod, "CONFIG", None)
    state_dir = getattr(config, "state_dir", None)
    if state_dir in (None, ""):
        state_dir = getattr(task_mod, "state_dir", None)
    if state_dir in (None, ""):
        return None
    state_dir = Path(state_dir).resolve()
    path = state_dir / "submissions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _submission_payload(task_mod: Any, submission_id: str) -> dict[str, Any] | None:
    raw = task_mod.redis_client.hget(SUBMISSION_HASH, submission_id)
    if raw:
        return json.loads(raw)
    return _load_submission_from_disk(task_mod, submission_id)


def _submission_mode(submission: dict[str, Any]) -> str:
    config = submission.get("config")
    if not isinstance(config, dict):
        return "predict"
    return str(config.get("mode", "predict")).strip().lower() or "predict"


def _iter_submission_snapshots(task_mod: Any) -> list[dict[str, Any]]:
    state_dir = _submission_state_dir(task_mod)
    if state_dir is None:
        return []
    submissions: list[dict[str, Any]] = []
    for path in sorted(state_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            submissions.append(payload)
    return submissions


def _find_submission_by_workflow_id(task_mod: Any, workflow_id: str) -> dict[str, Any] | None:
    for payload in _iter_submission_snapshots(task_mod):
        workflow_ids = [str(item) for item in payload.get("workflow_ids", [])]
        if workflow_id in workflow_ids:
            return payload
    return None


def _submission_snapshot_path(task_mod: Any, submission_id: str) -> Path | None:
    state_dir = _submission_state_dir(task_mod)
    if state_dir is None:
        return None
    return state_dir / f"{submission_id}.json"


def _persist_submission(task_mod: Any, submission: dict[str, Any]) -> None:
    submission_id = str(submission.get("id") or "")
    if not submission_id:
        raise ValueError("submission missing id")
    task_mod.redis_client.hset(SUBMISSION_HASH, submission_id, json.dumps(submission))
    snapshot_path = _submission_snapshot_path(task_mod, submission_id)
    if snapshot_path is not None:
        snapshot_path.write_text(
            json.dumps(submission, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _load_submission_from_disk(task_mod: Any, submission_id: str) -> dict[str, Any] | None:
    path = _submission_snapshot_path(task_mod, submission_id)
    if path is None or not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    task_mod.redis_client.hset(SUBMISSION_HASH, submission_id, json.dumps(payload))
    return payload


def _restore_submissions_from_disk(task_mod: Any) -> int:
    state_dir = _submission_state_dir(task_mod)
    if state_dir is None:
        return 0
    restored = 0
    for path in sorted(state_dir.glob("*.json")):
        submission_id = path.stem
        if task_mod.redis_client.hexists(SUBMISSION_HASH, submission_id):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        task_mod.redis_client.hset(SUBMISSION_HASH, submission_id, json.dumps(payload))
        restored += 1
    if restored:
        logger.info("restored %d submission snapshot(s) into redis", restored)
    return restored


if __name__ == "__main__":
    raise SystemExit(main())
