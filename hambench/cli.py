from __future__ import annotations

"""Public command-line client for the Hambench unified workflow service.

The CLI is intentionally thin: it validates local config files, talks to the
HTTP orchestrator API, and renders status payloads in a more readable format.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import requests
import yaml

from .api.submit_bundle import prepare_submit_request
from .api.submit_schema import infer_submission_kind, normalize_submit_config
from .orchestrator.runtime import load_server_url, purge_runtime, start_runtime


PUBLIC_COMMANDS = ("start", "stop", "resume", "submit", "status", "purge")
DEFAULT_SUBMIT_TIMEOUT = float(os.environ.get("HAMBENCH_SUBMIT_TIMEOUT", "600.0"))


def main() -> int:
    """Parse CLI arguments and dispatch one public Hambench command."""
    _configure_logging("INFO")
    parser = argparse.ArgumentParser(
        prog="hambench",
        description="HamBench unified service client",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("start", help="Start the unified backend service")

    stop_parser = subparsers.add_parser("stop", help="Interrupt a submission/workflow by id")
    stop_parser.add_argument("--id", required=True, help="Submission id or workflow id")

    resume_parser = subparsers.add_parser("resume", help="Resume an interrupted submission/workflow by id")
    resume_parser.add_argument("--id", required=True, help="Submission id or workflow id")

    submit_parser = subparsers.add_parser("submit", help="Submit a unified workflow config to the backend")
    submit_parser.add_argument("--config", required=True, help="Config file path (yaml/json)")

    status_parser = subparsers.add_parser("status", help="Query submission or job status")
    status_group = status_parser.add_mutually_exclusive_group(required=False)
    status_group.add_argument("--sub_id", help="Submission id")
    status_group.add_argument("--job_id", help="Workflow id for one case")

    subparsers.add_parser("purge", help="Purge all queues, state, and temporary runtime files")

    args = parser.parse_args()

    if args.command == "start":
        result = start_runtime()
        print(f"status: {result['status']}")
        print(f"url: {result['url']}")
        if result.get("log_dir"):
            print(f"log_dir: {result['log_dir']}")
        return 0

    if args.command == "stop":
        return _control_submission(args.id, action="stop")

    if args.command == "resume":
        return _control_submission(args.id, action="resume")

    if args.command == "submit":
        return _submit_from_config(Path(args.config))

    if args.command == "status":
        return _query_status(submission_id=args.sub_id, job_id=args.job_id)

    if args.command == "purge":
        result = purge_runtime()
        print(f"status: {result['status']}")
        return 0

    parser.error(f"supported commands: {', '.join(PUBLIC_COMMANDS)}")


def _submit_from_config(config_path: Path) -> int:
    """Load a user config file, normalize it, and submit it to the backend."""
    config_path = config_path.expanduser().resolve()
    payload = _load_config_file(config_path)
    if "config" in payload:
        raise ValueError("config file must contain submit config keys at top level")
    _infer_submit_command(payload)
    base_dir = config_path.parent.resolve()

    submit_payload = {
        "config": _prepare_submit_payload(payload, base_dir=base_dir),
    }
    prepared = prepare_submit_request(submit_payload["config"])
    try:
        response = requests.post(
            f"{load_server_url()}/v1/submit",
            timeout=DEFAULT_SUBMIT_TIMEOUT,
            **prepared.request_kwargs,
        )
    finally:
        prepared.close()
    _raise_for_status(response)
    data = response.json()
    print(f"status: {data.get('status')}")
    if data.get("kind"):
        print(f"kind: {data.get('kind')}")
    print(f"id: {data.get('id')}")
    if data.get("count") is not None:
        print(f"count: {data.get('count')}")
    if data.get("status_url"):
        print(f"status_url: {data.get('status_url')}")
    return 0


def _query_status(*, submission_id: str | None, job_id: str | None) -> int:
    """Query either the active submission list or one specific status object."""
    item_id = submission_id or job_id
    if item_id is None:
        response = requests.get(f"{load_server_url()}/v1/status", timeout=60.0)
        _raise_for_status(response)
        print(_render_status_payload(response.json()))
        return 0
    response = requests.get(f"{load_server_url()}/v1/status/{item_id}", timeout=60.0)
    _raise_for_status(response)
    payload = response.json()
    expected_kind = "submission" if submission_id is not None else "workflow"
    _validate_status_kind(payload, expected_kind=expected_kind, item_id=item_id)
    print(_render_status_payload(payload))
    return 0


def _control_submission(item_id: str, *, action: str) -> int:
    """Send a stop or resume request for one submission/workflow id."""
    if action not in {"stop", "resume"}:
        raise ValueError(f"unsupported control action: {action}")
    response = requests.post(f"{load_server_url()}/v1/control/{action}/{item_id}", timeout=60.0)
    _raise_for_status(response)
    print(json.dumps(response.json(), ensure_ascii=False, indent=2))
    return 0


def _prepare_submit_payload(section: dict[str, Any], *, base_dir: Path) -> dict[str, Any]:
    """Normalize the local config into the exact payload accepted by the server."""
    return normalize_submit_config(section, base_dir=base_dir, include_internal_fields=False)


def _validate_status_kind(payload: dict[str, Any], *, expected_kind: str, item_id: str) -> None:
    actual_kind = str(payload.get("kind", "")).strip().lower()
    if actual_kind == expected_kind:
        return
    expected_flag = "--sub_id" if expected_kind == "submission" else "--job_id"
    if actual_kind == "submission":
        raise RuntimeError(f"{item_id} is a submission id; use --sub_id")
    if actual_kind == "workflow":
        raise RuntimeError(f"{item_id} is a job id; use --job_id")
    raise RuntimeError(
        f"status query via {expected_flag} returned unsupported payload kind: {payload.get('kind')!r}"
    )


def _render_status_payload(payload: dict[str, Any]) -> str:
    """Dispatch one status payload to the appropriate human-readable renderer."""
    kind = str(payload.get("kind", "")).strip().lower()
    if kind == "submission_list":
        return _render_submission_list(payload)
    if kind == "submission":
        return _render_submission_status(payload)
    if kind == "workflow":
        return _render_workflow_status(payload)
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _render_submission_list(payload: dict[str, Any]) -> str:
    """Render the active submission overview table shown by ``status``."""
    items = payload.get("items")
    if not isinstance(items, list):
        items = []
    if not items:
        return "No active submissions."

    rows: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        summary = _mapping(item.get("summary"))
        rows.append(
            {
                "SUB_ID": str(item.get("id", "")),
                "MODE": str(item.get("mode") or "predict"),
                "STATE": _format_state(item.get("state")),
                "TOTAL": str(summary.get("total", 0)),
                "RUN": str(summary.get("running", 0)),
                "QUEUE": str(summary.get("queued", 0)),
                "OK": str(summary.get("success", 0)),
                "FAIL": str(summary.get("failed", 0)),
                "INT": str(summary.get("interrupted", 0)),
                "TARGET": _submission_target(item),
                "OUT": str(item.get("out") or ""),
            }
        )

    return "\n".join(
        [
            f"Active submissions: {len(rows)}",
            "",
            _format_table(rows),
        ]
    )


def _render_submission_status(payload: dict[str, Any]) -> str:
    """Render one submission with summary information plus per-case rows."""
    summary = _mapping(payload.get("summary"))
    config = _mapping(payload.get("config"))
    mode = str(config.get("mode") or "predict").strip().lower() or "predict"
    lines = [
        f"Submission: {payload.get('id', '')}",
        f"Mode: {mode}",
        f"State: {_format_state(payload.get('state'))}",
        (
            "Progress: "
            f"total={summary.get('total', 0)} "
            f"success={summary.get('success', 0)} "
            f"failed={summary.get('failed', 0)} "
            f"running={summary.get('running', 0)} "
            f"queued={summary.get('queued', 0)} "
            f"interrupted={summary.get('interrupted', 0)}"
        ),
    ]

    out_path = config.get("out")
    report_path = payload.get("report_md") or payload.get("report_json")
    if out_path not in (None, ""):
        lines.append(f"Out: {out_path}")
    if mode == "predict":
        model_path = config.get("model")
        if model_path not in (None, ""):
            lines.append(f"Model: {model_path}")
    else:
        train_init = str(config.get("train_init") or "unknown")
        lines.append(f"Train Init: {train_init}")
        if train_init == "fine_tune":
            model_path = config.get("model")
            if model_path not in (None, ""):
                lines.append(f"Base Model: {model_path}")
        elif config.get("nao_max") not in (None, ""):
            lines.append(f"NAO_MAX: {config.get('nao_max')}")

        train = _mapping(payload.get("train"))
        train_state = train.get("status")
        if train_state not in (None, ""):
            lines.append(f"Train Stage: {train_state}")
        train_artifacts = _mapping(train.get("artifacts"))
        best_model = payload.get("best_model_path") or train_artifacts.get("best_model")
        last_model = payload.get("last_model_path") or train_artifacts.get("last_model")
        if best_model not in (None, ""):
            lines.append(f"Best Model: {best_model}")
        if last_model not in (None, "") and last_model != best_model:
            lines.append(f"Last Model: {last_model}")
    if report_path not in (None, ""):
        lines.append(f"Report: {report_path}")

    md_meta = _mapping(payload.get("molecular_dynamics"))
    md_summary = _format_md_summary(md_meta)
    if md_summary:
        lines.append(f"MD: {md_summary}")

    rows = _submission_case_rows(payload)
    if rows:
        lines.extend(("", "Cases:", _format_table(rows)))
    return "\n".join(lines)


def _submission_case_rows(payload: dict[str, Any]) -> list[dict[str, str]]:
    workflows = payload.get("workflows")
    if not isinstance(workflows, list):
        workflows = []
    workflow_map = {
        str(item.get("id")): item
        for item in workflows
        if isinstance(item, dict) and item.get("id") is not None
    }
    cases = payload.get("cases")
    if not isinstance(cases, list):
        return []

    include_temp = any(isinstance(item, dict) and item.get("md_temperature") is not None for item in cases)
    include_snapshot = any(
        isinstance(item, dict) and (item.get("md_snapshot_label") is not None or item.get("md_snapshot_index") is not None)
        for item in cases
    )
    rows: list[dict[str, str]] = []
    for case in cases:
        if not isinstance(case, dict):
            continue
        workflow_id = str(case.get("workflow_id", "")).strip()
        workflow = workflow_map.get(workflow_id, {})
        details = _mapping(workflow.get("details"))
        row = {
            "CASE_ID": str(case.get("case_id", "")),
            "JOB_ID": workflow_id,
            "STATE": _format_state(workflow.get("state")),
            "STAGE": str(details.get("stage_name") or details.get("status") or ""),
            "NOTE": _workflow_note(details),
        }
        if include_temp:
            base_row = dict(row)
            row = {
                "CASE_ID": base_row["CASE_ID"],
                "TEMP": _format_temperature(case.get("md_temperature")),
            }
            if include_snapshot:
                row["SNAPSHOT"] = str(case.get("md_snapshot_label") or case.get("md_snapshot_index") or "")
            row.update(
                {
                    "JOB_ID": base_row["JOB_ID"],
                    "STATE": base_row["STATE"],
                    "STAGE": base_row["STAGE"],
                    "NOTE": base_row["NOTE"],
                }
            )
        rows.append(row)
    return rows


def _render_workflow_status(payload: dict[str, Any]) -> str:
    """Render one workflow/job status in a compact operator-friendly format."""
    details = _mapping(payload.get("details"))
    lines = [
        f"Job: {payload.get('id', '')}",
        f"State: {_format_state(payload.get('state'))}",
    ]

    stage = details.get("stage_name") or details.get("status")
    message = details.get("message")
    structure_path = details.get("structure_file_path")
    workdir = details.get("workdir")

    if stage not in (None, ""):
        lines.append(f"Stage: {stage}")
    if message not in (None, ""):
        lines.append(f"Message: {message}")
    if structure_path not in (None, ""):
        lines.append(f"Structure: {structure_path}")
    if workdir not in (None, ""):
        lines.append(f"Workdir: {workdir}")

    artifacts = _select_workflow_artifacts(_mapping(details.get("artifacts")))
    if artifacts:
        lines.append("")
        lines.append("Artifacts:")
        for label, value in artifacts:
            lines.append(f"  {label}: {value}")

    warnings = _message_lines(details.get("warnings"))
    if warnings:
        lines.append("")
        lines.append("Warnings:")
        for warning in warnings:
            lines.append(f"  - {warning}")

    errors = _message_lines(details.get("errors"))
    if errors:
        lines.append("")
        lines.append("Errors:")
        for error in errors:
            lines.append(f"  - {error}")
    return "\n".join(lines)


def _select_workflow_artifacts(artifacts: dict[str, Any]) -> list[tuple[str, str]]:
    """Pick the small set of workflow artifacts worth showing in status output."""
    selected: list[tuple[str, str]] = []
    for key, label in (
        ("graph_data", "graph_data"),
        ("graph_data_npz", "graph_data"),
        ("prediction_hamiltonian", "prediction_hamiltonian"),
        ("hamiltonian_heatmap_plot", "hamiltonian_heatmap"),
        ("hamiltonian_scatter_plot", "hamiltonian_scatter"),
        ("berry_heatmap_plot", "berry_heatmap"),
        ("hamkit_band", "band"),
        ("task_band", "band"),
        ("hamkit_berry", "berry"),
        ("task_berry", "berry"),
        ("hamkit_report", "report"),
    ):
        value = artifacts.get(key)
        if value in (None, ""):
            continue
        if any(existing_label == label for existing_label, _ in selected):
            continue
        selected.append((label, str(value)))
    return selected


def _message_lines(value: Any) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    lines: list[str] = []
    for item in items:
        if isinstance(item, dict):
            code = str(item.get("code", "")).strip()
            stage = str(item.get("stage", "")).strip()
            message = str(item.get("message", "")).strip()
            if code and message:
                lines.append(f"{code}: {message}")
            elif stage and message:
                lines.append(f"{stage}: {message}")
            elif message:
                lines.append(message)
            else:
                lines.append(str(item))
        else:
            lines.append(str(item))
    return lines


def _workflow_note(details: dict[str, Any]) -> str:
    errors = _message_lines(details.get("errors"))
    if errors:
        return errors[-1]
    message = details.get("message")
    if message not in (None, ""):
        return str(message)
    status = details.get("status")
    return str(status) if status not in (None, "") else ""


def _format_md_summary(md_meta: dict[str, Any]) -> str:
    if not md_meta.get("requested"):
        return ""
    if md_meta.get("applied"):
        generated = md_meta.get("generated_cases")
        temperature_count = md_meta.get("temperature_count")
        snapshot_count = md_meta.get("snapshot_count")
        temp_min = md_meta.get("temperature_min")
        temp_max = md_meta.get("temperature_max")
        detail_parts = [f"{generated} cases"]
        if temperature_count not in (None, ""):
            detail_parts.append(_count_label(temperature_count, singular="temperature"))
        if snapshot_count not in (None, ""):
            detail_parts.append(f"{snapshot_count} snapshots/temperature")
        if temp_min is not None and temp_max is not None:
            return (
                f"applied, {', '.join(detail_parts)}, "
                f"{_format_temperature(temp_min)} -> {_format_temperature(temp_max)}"
            )
        return f"applied, {', '.join(detail_parts)}"
    skipped = md_meta.get("skipped_reason")
    if skipped not in (None, ""):
        return f"requested, skipped ({skipped})"
    return "requested"


def _format_temperature(value: Any) -> str:
    if value in (None, ""):
        return ""
    try:
        numeric = float(value)
    except Exception:
        return str(value)
    if numeric.is_integer():
        return f"{int(numeric)}K"
    return f"{numeric:g}K"


def _count_label(value: Any, *, singular: str) -> str:
    try:
        count = int(value)
    except Exception:
        return f"{value} {singular}s"
    suffix = "" if count == 1 else "s"
    return f"{count} {singular}{suffix}"


def _format_state(value: Any) -> str:
    text = str(value or "unknown").strip()
    return text.upper() if text else "UNKNOWN"


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _submission_target(item: dict[str, Any]) -> str:
    model = item.get("model")
    if model not in (None, ""):
        return Path(str(model)).name
    nao_max = item.get("nao_max")
    if nao_max not in (None, ""):
        return f"nao_max={nao_max}"
    return ""


def _format_table(rows: list[dict[str, str]]) -> str:
    """Render a list of uniform dictionaries as a padded plain-text table."""
    if not rows:
        return ""
    columns = list(rows[0].keys())
    widths = {
        column: max(len(column), *(len(str(row.get(column, ""))) for row in rows))
        for column in columns
    }
    header = "  ".join(column.ljust(widths[column]) for column in columns)
    body = [
        "  ".join(str(row.get(column, "")).ljust(widths[column]) for column in columns)
        for row in rows
    ]
    return "\n".join([header, *body])


def _raise_for_status(response: requests.Response) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        try:
            detail = response.json()
        except Exception:
            detail = response.text
        raise RuntimeError(f"backend request failed: {detail}") from exc


def _configure_logging(level: str | int) -> None:
    if isinstance(level, int):
        numeric = level
    else:
        name = str(level).strip().upper()
        numeric = logging._nameToLevel.get(name, logging.INFO)

    root = logging.getLogger()
    if root.handlers:
        root.setLevel(numeric)
        return

    logging.basicConfig(
        level=numeric,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def _load_config_file(path: Path) -> dict[str, Any]:
    path = path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload is None:
            return {}
        if not isinstance(payload, dict):
            raise ValueError("config json must be a mapping")
        return payload
    if suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if payload is None:
            return {}
        if not isinstance(payload, dict):
            raise ValueError("config yaml must be a mapping")
        return payload
    raise ValueError("config file must be .yaml/.yml/.json")


def _infer_submit_command(payload: dict[str, Any]) -> str:
    return infer_submission_kind(payload, command_container="config")
