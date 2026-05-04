from __future__ import annotations

"""Persistent stage-job manager backed by per-job state directories.

The orchestrator uses this module to launch Slurm jobs, poll them, and recover
status after restarts without keeping everything solely in memory.
"""

import json
import logging
import shlex
import subprocess
import sys
import threading
import uuid
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..cluster.partition import select_partition_for_resources
from ..cluster.slurm import SlurmError, is_success_state, is_terminal_state, query_slurm_states, submit_sbatch
from ..runner.prepare import dump_json

logger = logging.getLogger(__name__)


TERMINAL_STAGE_STATES = {"success", "failed", "interrupted"}
MISSING_RESULT_GRACE_SECONDS = 15.0
MISSING_RESULT_ERROR = "slurm job completed without writing result.json"
MISSING_SLURM_STATE_GRACE_SECONDS = 60.0
MISSING_SLURM_STATE_ERROR = "slurm job disappeared before writing result.json"


@dataclass
class StageJobRecord:
    """Serializable snapshot of one stage job known to Hambench."""

    job_id: str
    job_type: str
    state: str
    created_at: str
    updated_at: str
    job_dir: str
    spec_path: str
    request_path: str
    result_path: str
    started_at: str | None = None
    finished_at: str | None = None
    script_path: str | None = None
    stdout_path: str | None = None
    stderr_path: str | None = None
    slurm_job_id: str | None = None
    slurm_state: str | None = None
    error: str | None = None
    traceback: str | None = None
    summary: dict[str, Any] | None = None
    requested_resources: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StageJobRecord":
        filtered = {key: payload[key] for key in cls.__dataclass_fields__.keys() if key in payload}
        return cls(**filtered)


class StageJobManager:
    """Create, track, refresh, and cancel serialized stage jobs."""

    def __init__(
        self,
        *,
        state_dir: Path,
        base_dir: Path,
        default_slurm: dict[str, Any] | None = None,
    ) -> None:
        self.state_dir = state_dir.resolve()
        self.base_dir = base_dir.resolve()
        self.jobs_dir = self.state_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.default_slurm = dict(default_slurm or {})
        self._lock = threading.RLock()
        self._jobs: dict[str, StageJobRecord] = {}
        self._load_existing_jobs()

    def submit_job(
        self,
        *,
        job_type: str,
        payload: dict[str, Any],
        slurm_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create one stage-job directory, submit it to Slurm, and persist state."""
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        spec_path = job_dir / "spec.json"
        request_path = job_dir / "request.json"
        result_path = job_dir / "result.json"
        spec = {
            "job_type": job_type,
            "base_dir": str(self.base_dir),
            "job_dir": str(job_dir),
            "payload": payload,
        }
        dump_json(spec_path, spec)
        dump_json(request_path, payload)

        now = _now_iso()
        record = StageJobRecord(
            job_id=job_id,
            job_type=job_type,
            state="submitted",
            created_at=now,
            updated_at=now,
            job_dir=str(job_dir),
            spec_path=str(spec_path),
            request_path=str(request_path),
            result_path=str(result_path),
            requested_resources=self._build_requested_resources(slurm_options or {}),
        )

        with self._lock:
            self._jobs[job_id] = record
            self._write_record(record)

        self._submit_slurm_job(record, spec=spec, slurm_options=slurm_options or {})

        return self.get_job(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        """Return all known stage jobs in reverse chronological order."""
        with self._lock:
            self._load_missing_jobs_from_disk()
            job_ids = list(self._jobs.keys())
        return [self.get_job(job_id) for job_id in sorted(job_ids, reverse=True)]

    def get_job(self, job_id: str) -> dict[str, Any]:
        """Return one stage job after refreshing its latest on-disk state."""
        with self._lock:
            record = self._load_job_from_disk(job_id) or self._jobs.get(job_id)
        if record is None:
            raise KeyError(job_id)
        self._refresh_job(record)
        return record.to_dict()

    def get_result(self, job_id: str) -> dict[str, Any] | None:
        """Return the stage result payload if the job has produced one."""
        with self._lock:
            record = self._load_job_from_disk(job_id) or self._jobs.get(job_id)
        if record is None:
            raise KeyError(job_id)
        self._refresh_job(record)
        return _read_result_payload(Path(record.result_path))

    def refresh_jobs(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Refresh many jobs with one batched Slurm query where possible."""
        records: list[StageJobRecord] = []
        seen: set[str] = set()
        with self._lock:
            for raw_job_id in job_ids:
                job_id = str(raw_job_id or "").strip()
                if not job_id or job_id in seen:
                    continue
                seen.add(job_id)
                record = self._load_job_from_disk(job_id) or self._jobs.get(job_id)
                if record is not None:
                    records.append(record)

        slurm_to_record: dict[str, StageJobRecord] = {}
        for record in records:
            if self._refresh_job_from_result(record):
                continue
            if record.slurm_job_id is None or record.state in TERMINAL_STAGE_STATES:
                continue
            slurm_to_record[str(record.slurm_job_id)] = record

        if slurm_to_record:
            states = query_slurm_states(list(slurm_to_record.keys()))
            for slurm_job_id, raw_state in states.items():
                record = slurm_to_record.get(str(slurm_job_id))
                if record is None:
                    continue
                self._apply_slurm_state(record, raw_state)

        return {record.job_id: record.to_dict() for record in records}

    def get_artifacts(self, job_id: str) -> list[str]:
        result = self.get_result(job_id)
        if result is None:
            return []
        found: set[str] = set()
        _collect_artifact_paths(result, found)
        return sorted(found)

    def load_status(self) -> dict[str, Any]:
        jobs = self.list_jobs()
        counts: dict[str, int] = {}
        for item in jobs:
            counts[item["state"]] = counts.get(item["state"], 0) + 1
        active = sum(counts.get(state, 0) for state in ("running", "submitted"))
        return {
            "status": "ok",
            "active_jobs": active,
            "total_jobs": len(jobs),
            "state_counts": counts,
        }

    def cancel_active_jobs(self) -> list[str]:
        cancelled: list[str] = []
        with self._lock:
            self._load_missing_jobs_from_disk()
            records = list(self._jobs.values())
        for record in records:
            self._refresh_job(record)
            if record.state in TERMINAL_STAGE_STATES:
                continue
            cancelled_job_id = self._cancel_record(record)
            if cancelled_job_id is not None:
                cancelled.append(cancelled_job_id)
        return cancelled

    def cancel_job(
        self,
        job_id: str,
        *,
        status: str = "interrupted",
        reason: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            record = self._load_job_from_disk(job_id) or self._jobs.get(job_id)
        if record is None:
            raise KeyError(job_id)
        self._refresh_job(record)
        if record.state not in TERMINAL_STAGE_STATES:
            self._cancel_record(record, status=status, reason=reason)
        return self.get_job(job_id)

    def _submit_slurm_job(self, record: StageJobRecord, *, spec: dict[str, Any], slurm_options: dict[str, Any]) -> None:
        job_dir = Path(record.job_dir)
        script_path = job_dir / "job.sbatch.sh"
        stdout_path = job_dir / "slurm.out"
        stderr_path = job_dir / "slurm.err"
        self._write_slurm_script(
            script_path=script_path,
            spec_path=Path(record.spec_path),
            result_path=Path(record.result_path),
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            job_name=f"hbstage_{record.job_type}_{record.job_id[:8]}",
            slurm_options=slurm_options,
        )
        try:
            slurm_job_id = submit_sbatch(script_path)
        except (SlurmError, FileNotFoundError) as exc:
            with self._lock:
                record.state = "failed"
                record.error = str(exc)
                record.script_path = str(script_path)
                record.stdout_path = str(stdout_path)
                record.stderr_path = str(stderr_path)
                record.updated_at = _now_iso()
                record.finished_at = record.updated_at
                self._write_record(record)
            raise

        with self._lock:
            record.slurm_job_id = slurm_job_id
            record.script_path = str(script_path)
            record.stdout_path = str(stdout_path)
            record.stderr_path = str(stderr_path)
            record.updated_at = _now_iso()
            self._write_record(record)

    def _refresh_job(self, record: StageJobRecord) -> None:
        if self._refresh_job_from_result(record):
            return

        if record.slurm_job_id is None or record.state in TERMINAL_STAGE_STATES:
            return

        states = query_slurm_states([record.slurm_job_id])
        raw_state = states.get(record.slurm_job_id)
        if raw_state is None:
            self._apply_missing_slurm_state(record)
            return

        self._apply_slurm_state(record, raw_state)

    def _refresh_job_from_result(self, record: StageJobRecord) -> bool:
        payload = _read_result_payload(Path(record.result_path))
        if payload is None:
            return False
        with self._lock:
            if payload.get("status") == "success":
                record.state = "success"
                record.error = None
                record.traceback = None
                record.summary = _summarize_result(payload)
            elif payload.get("status") == "failed":
                record.state = "failed"
                record.error = payload.get("error")
                record.traceback = payload.get("traceback")
            if record.state in TERMINAL_STAGE_STATES and record.finished_at is None:
                record.finished_at = _now_iso()
            record.updated_at = _now_iso()
            self._write_record(record)
        return True

    def _apply_slurm_state(self, record: StageJobRecord, raw_state: str) -> None:
        with self._lock:
            record.slurm_state = raw_state
            if is_terminal_state(raw_state):
                if is_success_state(raw_state):
                    now_iso = _now_iso()
                    record.finished_at = record.finished_at or now_iso
                    if _seconds_since_iso(record.finished_at) < MISSING_RESULT_GRACE_SECONDS:
                        record.state = "running" if record.started_at else "submitted"
                        record.error = None
                    else:
                        record.state = "failed"
                        record.error = MISSING_RESULT_ERROR
                else:
                    record.finished_at = _now_iso()
                    record.state = "failed"
                    record.error = f"slurm job ended with state={raw_state}"
            elif "RUNNING" in raw_state:
                record.state = "running"
                record.started_at = record.started_at or _now_iso()
                record.finished_at = None
                record.error = None
            else:
                record.state = "submitted"
                record.finished_at = None
                record.error = None
            record.updated_at = _now_iso()
            self._write_record(record)

    def _apply_missing_slurm_state(self, record: StageJobRecord) -> None:
        with self._lock:
            age_seconds = _seconds_since_iso(record.updated_at or record.created_at)
            if age_seconds < MISSING_SLURM_STATE_GRACE_SECONDS:
                return
            now_iso = _now_iso()
            record.slurm_state = record.slurm_state or "UNKNOWN"
            record.finished_at = record.finished_at or now_iso
            record.state = "failed"
            record.error = MISSING_SLURM_STATE_ERROR
            record.updated_at = now_iso
            self._write_record(record)

    def _write_slurm_script(
        self,
        *,
        script_path: Path,
        spec_path: Path,
        result_path: Path,
        stdout_path: Path,
        stderr_path: Path,
        job_name: str,
        slurm_options: dict[str, Any],
    ) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        py_path = ":".join(
            [
                str(repo_root / "hambench"),
                str(repo_root / "hamnet"),
                str(repo_root / "hamkit"),
                "${PYTHONPATH:-}",
            ]
        )
        opts = self._resolve_slurm_options(slurm_options)
        spec_literal = json.dumps(str(spec_path))
        result_literal = json.dumps(str(result_path))
        runner_lines = [
            f"{shlex.quote(opts['python_exec'])} - <<'PY'",
            "from pathlib import Path",
            "from hambench.service.operations import run_stage_job_from_paths",
            "import sys",
            f"sys.exit(run_stage_job_from_paths(Path({spec_literal}), Path({result_literal})))",
            "PY",
        ]
        text = "\n".join(
            [
                "#!/bin/bash",
                f"#SBATCH --job-name={job_name}",
                f"#SBATCH --partition={opts['partition']}",
                f"#SBATCH --ntasks={opts['ntasks']}",
                f"#SBATCH --cpus-per-task={opts['cpus_per_task']}",
                *([f"#SBATCH --gres=gpu:{opts['gpus']}"] if int(opts["gpus"]) > 0 else []),
                f"#SBATCH --output={stdout_path}",
                f"#SBATCH --error={stderr_path}",
                "",
                "set -euo pipefail",
                *_module_lines(opts.get("module")),
                f"cd {shlex.quote(str(repo_root))}",
                f"export PYTHONPATH={shlex.quote(py_path)}",
                *runner_lines,
                "",
            ]
        )
        script_path.write_text(text, encoding="utf-8")
        script_path.chmod(0o755)

    def _resolve_slurm_options(self, slurm_options: dict[str, Any]) -> dict[str, Any]:
        merged = dict(self.default_slurm)
        merged.update({k: v for k, v in slurm_options.items() if v is not None})
        ntasks = int(merged.get("ntasks", 1))
        cpus_per_task = int(merged.get("cpus_per_task", merged.get("ncpus", 1)))
        gpus = int(merged.get("gpus", 0))
        partition = merged.get("partition")
        if partition in (None, "", "auto"):
            partition = select_partition_for_resources(
                ncpus=max(1, ntasks * cpus_per_task),
                gpus=gpus,
            )
        return {
            "partition": str(partition),
            "ntasks": ntasks,
            "cpus_per_task": cpus_per_task,
            "gpus": gpus,
            "python_exec": sys.executable,
            "module": merged.get("module"),
        }

    def _build_requested_resources(self, slurm_options: dict[str, Any]) -> dict[str, Any]:
        return {
            "slurm": self._resolve_slurm_options(slurm_options),
        }

    def _load_existing_jobs(self) -> None:
        for job_json in sorted(self.jobs_dir.glob("*/job.json")):
            payload = json.loads(job_json.read_text(encoding="utf-8"))
            record = StageJobRecord.from_dict(payload)
            self._jobs[record.job_id] = record

    def _load_missing_jobs_from_disk(self) -> None:
        for job_json in sorted(self.jobs_dir.glob("*/job.json")):
            job_id = job_json.parent.name
            if job_id in self._jobs:
                continue
            payload = json.loads(job_json.read_text(encoding="utf-8"))
            self._jobs[job_id] = StageJobRecord.from_dict(payload)

    def _load_job_from_disk(self, job_id: str) -> StageJobRecord | None:
        job_json = self.jobs_dir / job_id / "job.json"
        if not job_json.exists():
            return None
        payload = json.loads(job_json.read_text(encoding="utf-8"))
        record = StageJobRecord.from_dict(payload)
        self._jobs[job_id] = record
        return record

    def _write_record(self, record: StageJobRecord) -> None:
        job_json = Path(record.job_dir) / "job.json"
        dump_json(job_json, record.to_dict())

    def _cancel_record(
        self,
        record: StageJobRecord,
        *,
        status: str = "failed",
        reason: str | None = None,
    ) -> str | None:
        cancelled_job_id: str | None = None
        if record.slurm_job_id:
            try:
                subprocess.run(["scancel", str(record.slurm_job_id)], check=False, capture_output=True, text=True)
                cancelled_job_id = str(record.slurm_job_id)
            except Exception:
                cancelled_job_id = None
        with self._lock:
            record.state = str(status)
            if reason:
                record.error = str(reason)
            elif not record.error and status == "interrupted":
                record.error = "interrupted by hambench stop"
            elif not record.error:
                record.error = "cancelled by hambench stop"
            record.slurm_state = record.slurm_state or "CANCELLED"
            record.updated_at = _now_iso()
            record.finished_at = record.finished_at or record.updated_at
            self._write_record(record)
        return cancelled_job_id


def cancel_stage_jobs(*, state_dir: Path, base_dir: Path | None = None) -> list[str]:
    manager = StageJobManager(
        state_dir=Path(state_dir),
        base_dir=Path(base_dir) if base_dir is not None else Path.cwd(),
    )
    return manager.cancel_active_jobs()


def _collect_artifact_paths(value: Any, found: set[str]) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _collect_artifact_paths(item, found)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _collect_artifact_paths(item, found)
        return
    if not isinstance(value, str):
        return
    try:
        path = Path(value)
    except Exception:
        return
    if path.exists():
        found.add(str(path.resolve()))


def _summarize_result(payload: dict[str, Any]) -> dict[str, Any]:
    result = payload.get("result")
    if not isinstance(result, dict):
        return {}
    if isinstance(result.get("summary"), dict):
        return dict(result["summary"])
    summary: dict[str, Any] = {}
    for key in ("case_id", "workdir", "backend_used", "report_json", "artifact_path", "best_model_path"):
        if key in result:
            summary[key] = result[key]
    return summary


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _seconds_since_iso(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return 0.0
    return max((datetime.now() - dt).total_seconds(), 0.0)


def _read_result_payload(result_path: Path) -> dict[str, Any] | None:
    if not result_path.exists():
        return None
    try:
        return json.loads(result_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.debug("stage result not ready yet: %s", result_path)
        return None


def _module_lines(value: Any) -> list[str]:
    modules = _normalize_modules(value)
    if not modules:
        return []
    return [
        "module purge >/dev/null 2>&1 || true",
        *[f"module load {module}" for module in modules],
    ]


def _normalize_modules(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        items = re.split(r"[\n,]+", value)
        return [item.strip() for item in items if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]
