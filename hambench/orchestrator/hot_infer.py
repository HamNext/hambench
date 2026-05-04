from __future__ import annotations

"""Manage reusable hot inference services that keep HamNet models in GPU memory."""

import hashlib
import json
import logging
import re
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import requests

from ..cluster.partition import select_partition_for_resources
from ..cluster.slurm import SlurmError, is_terminal_state, query_slurm_states, submit_sbatch


logger = logging.getLogger(__name__)


@dataclass
class HotInferServiceRecord:
    """Persistent record describing one hot inference service instance."""

    service_id: str
    service_key: str
    model_path: str
    device: str
    partition: str
    gpus: int
    cpus_per_task: int
    mem_gb: int | None
    time_limit: str | None
    python_exec: str
    max_workers: int
    bind_host: str
    job_dir: str
    script_path: str
    stdout_path: str
    stderr_path: str
    server_info_path: str
    created_at: float
    updated_at: float
    batch_wait_ms: int = 100
    max_batch_cases: int = 0
    max_batch_atoms: int = 4096
    max_batch_edges: int = 131072
    module: str | None = None
    slurm_job_id: str | None = None
    slurm_state: str | None = None
    status: str = "submitted"
    service_url: str | None = None
    advertise_host: str | None = None
    model_kind: str | None = None
    nao_max: int | None = None
    error: str | None = None
    health_fail_count: int = 0
    last_healthy_at: float | None = None
    ready_at: float | None = None
    last_used_at: float | None = None
    active_predict_jobs: list[str] = field(default_factory=list)
    reclaimed_at: float | None = None
    reclaim_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_TASK_SERVICE_FIELD_NAMES = tuple(field.name for field in fields(HotInferServiceRecord) if field.name != "service_url")


def task_service_snapshot(service: dict[str, Any] | HotInferServiceRecord | None) -> dict[str, Any] | None:
    """Strip internal-only fields before storing a service snapshot on a task."""
    if service is None:
        return None
    payload = service.to_dict() if isinstance(service, HotInferServiceRecord) else dict(service)
    return {name: payload.get(name) for name in _TASK_SERVICE_FIELD_NAMES if name in payload}


class HotInferManager:
    """Create, reuse, refresh, and reap hot inference services."""

    def __init__(
        self,
        *,
        state_dir: Path,
        bind_host: str = "0.0.0.0",
        startup_timeout: float = 300.0,
        idle_ttl_sec: float = 1800.0,
        max_startup_age_sec: float | None = None,
        request_timeout: float = 60.0,
        status_timeout: float = 5.0,
        max_workers: int = 1,
        batch_wait_ms: int = 100,
        max_batch_cases: int = 0,
        max_batch_atoms: int = 4096,
        max_batch_edges: int = 131072,
        default_python_exec: str | None = None,
    ) -> None:
        self.state_dir = state_dir.resolve()
        self.services_dir = (self.state_dir / "services").resolve()
        self.services_dir.mkdir(parents=True, exist_ok=True)
        self.bind_host = str(bind_host)
        self.startup_timeout = float(startup_timeout)
        self.idle_ttl_sec = float(idle_ttl_sec)
        self.max_startup_age_sec = float(max_startup_age_sec if max_startup_age_sec is not None else startup_timeout)
        self.request_timeout = float(request_timeout)
        self.status_timeout = max(1.0, float(status_timeout))
        if int(max_workers) != 1:
            logger.warning(
                "hot infer manager forces single-worker services so one model stays pinned to one GPU; "
                "requested max_workers=%s will be ignored",
                max_workers,
            )
        self.max_workers = 1
        self.batch_wait_ms = max(0, int(batch_wait_ms))
        self.max_batch_cases = max(0, int(max_batch_cases))
        self.max_batch_atoms = max(0, int(max_batch_atoms))
        self.max_batch_edges = max(0, int(max_batch_edges))
        self.default_python_exec = str(default_python_exec or sys.executable)
        self.max_health_failures = 3

    def ensure_service(
        self,
        *,
        model_path: Path,
        device: str,
        partition: str,
        gpus: int,
        cpus_per_task: int,
        mem_gb: int | None,
        time_limit: str | None,
        python_exec: str | None = None,
        module: str | None = None,
        redis_client: Any | None = None,
        wait_ready: bool = True,
    ) -> dict[str, Any]:
        """Return a ready-or-provisioning hot infer service for one model/device pair."""
        model_path = model_path.expanduser().resolve()
        device = _require_cuda_device(device)
        service_key = _service_key(
            model_path=model_path,
            device=device,
        )
        lock_key = f"hot_infer_service_lock:{service_key}"
        lock_acquired = False
        try:
            record = self._find_by_service_key(service_key)
            if record is not None:
                refreshed = self._refresh_record(record)
                if self._record_is_failed(refreshed):
                    record = None
                else:
                    if refreshed.service_url and refreshed.status == "ready":
                        return refreshed.to_dict()
                    if not wait_ready:
                        return refreshed.to_dict()
                    if refreshed.slurm_job_id and refreshed.slurm_state and not is_terminal_state(refreshed.slurm_state):
                        warmed = self._wait_for_service_ready(refreshed)
                        return warmed.to_dict()

            if redis_client is not None:
                lock_acquired = bool(redis_client.set(lock_key, "1", nx=True, ex=600))
                if not lock_acquired:
                    deadline = time.time() + (2.0 if not wait_ready else max(5.0, min(self.startup_timeout, 120.0)))
                    while time.time() < deadline:
                        record = self._find_by_service_key(service_key)
                        if record is not None:
                            refreshed = self._refresh_record(record)
                            if self._record_is_failed(refreshed):
                                time.sleep(0.2 if not wait_ready else 1.0)
                                continue
                            if refreshed.service_url and refreshed.status == "ready":
                                return refreshed.to_dict()
                            if not wait_ready:
                                return refreshed.to_dict()
                        time.sleep(0.2 if not wait_ready else 1.0)
                    if not wait_ready:
                        return HotInferServiceRecord(
                            service_id=service_key[:12],
                            service_key=service_key,
                            model_path=str(model_path),
                            device=str(device),
                            partition=str(partition),
                            gpus=max(1, int(gpus)),
                            cpus_per_task=max(1, int(cpus_per_task)),
                            mem_gb=None,
                            time_limit=None,
                            python_exec=str(python_exec or self.default_python_exec),
                            module=str(module) if module not in (None, "") else None,
                            max_workers=self.max_workers,
                            bind_host=self.bind_host,
                            job_dir="",
                            script_path="",
                            stdout_path="",
                            stderr_path="",
                            server_info_path="",
                            created_at=time.time(),
                            updated_at=time.time(),
                            status="submitted",
                        ).to_dict()
                    raise RuntimeError(f"hot infer service provisioning already in progress: {service_key}")

            if str(partition).strip().lower() == "auto":
                partition = select_partition_for_resources(
                    ncpus=max(1, int(cpus_per_task)),
                    gpus=max(1, int(gpus)),
                    redis_client=redis_client,
                )
            created = self._submit_service(
                model_path=model_path,
                device=device,
                partition=partition,
                gpus=gpus,
                cpus_per_task=cpus_per_task,
                mem_gb=None,
                time_limit=None,
                python_exec=str(python_exec or self.default_python_exec),
                module=str(module) if module not in (None, "") else None,
                service_key=service_key,
            )
            if not wait_ready:
                return self._refresh_record(created).to_dict()
            ready = self._wait_for_service_ready(created)
            return ready.to_dict()
        finally:
            if redis_client is not None and lock_acquired:
                redis_client.delete(lock_key)

    def submit_predict(self, service: dict[str, Any] | HotInferServiceRecord, payload: dict[str, Any]) -> dict[str, Any]:
        record = self._coerce_record(service)
        refreshed = self._refresh_record(record)
        if not refreshed.service_url:
            raise RuntimeError("hot infer service url unavailable")
        response = requests.post(
            f"{refreshed.service_url}/v1/jobs/predict",
            json=payload,
            timeout=self.request_timeout,
        )
        response.raise_for_status()
        result = response.json()
        job_id = str(result.get("job_id") or result.get("job", {}).get("job_id") or "")
        if job_id:
            refreshed = self._mark_predict_started(refreshed, job_id)
        return {
            "service": refreshed.to_dict(),
            "job_id": job_id,
            "state": str(result.get("state", "queued")),
        }

    def query_predict(self, service: dict[str, Any] | HotInferServiceRecord, predict_job_id: str) -> dict[str, Any]:
        record = self._coerce_record(service)
        refreshed = self._refresh_record(record)
        if self._record_is_failed(refreshed):
            refreshed = self._mark_predict_finished(refreshed, predict_job_id)
            return {
                "state": "failed",
                "error": refreshed.error or "hot infer service unavailable",
                "service": refreshed.to_dict(),
            }
        if not refreshed.service_url:
            return {
                "state": "running",
                "error": refreshed.error or "hot infer service url unavailable",
                "service": refreshed.to_dict(),
            }
        try:
            job_response = requests.get(
                f"{refreshed.service_url}/v1/jobs/{predict_job_id}",
                timeout=min(self.status_timeout, self.request_timeout),
            )
            job_response.raise_for_status()
            job_payload = job_response.json()
            state = str(job_payload.get("state", "unknown")).strip().lower()
            result_payload = None
            if state in {"success", "failed", "interrupted", "retry"}:
                result_response = requests.get(
                    f"{refreshed.service_url}/v1/jobs/{predict_job_id}/result",
                    timeout=self.request_timeout,
                )
                result_response.raise_for_status()
                result_payload = result_response.json()
                refreshed = self._mark_predict_finished(refreshed, predict_job_id)
            return {
                "state": state,
                "job": job_payload,
                "result": result_payload,
                "service": refreshed.to_dict(),
            }
        except Exception as exc:
            refreshed = self._refresh_record(refreshed)
            if self._record_is_failed(refreshed):
                refreshed = self._mark_predict_finished(refreshed, predict_job_id)
                return {
                    "state": "failed",
                    "error": refreshed.error or str(exc),
                    "service": refreshed.to_dict(),
                }
            return {
                "state": "running",
                "error": str(exc),
                "service": refreshed.to_dict(),
            }

    def cancel_all(self) -> list[str]:
        cancelled: list[str] = []
        for record in self.list_services():
            cancelled_job_id = self._cancel_record(record, status="cancelled")
            if cancelled_job_id:
                cancelled.append(cancelled_job_id)
        return cancelled

    def cancel_predict(
        self,
        service: dict[str, Any] | HotInferServiceRecord,
        predict_job_id: str,
        *,
        reason: str = "interrupted by hambench stop",
    ) -> dict[str, Any]:
        record = self._coerce_record(service)
        refreshed = self._refresh_record(record)
        if self._record_is_failed(refreshed):
            return {
                "service": refreshed.to_dict(),
                "job_id": str(predict_job_id),
                "state": "failed",
                "interrupted": False,
                "message": refreshed.error or "hot infer service unavailable",
            }
        if not refreshed.service_url:
            return {
                "service": refreshed.to_dict(),
                "job_id": str(predict_job_id),
                "state": "running",
                "interrupted": False,
                "message": refreshed.error or "hot infer service url unavailable",
            }
        response = requests.post(
            f"{refreshed.service_url}/v1/jobs/{predict_job_id}/interrupt",
            json={"reason": str(reason)},
            timeout=self.request_timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("interrupted"):
            refreshed = self._mark_predict_finished(refreshed, str(predict_job_id))
        return {
            "service": refreshed.to_dict(),
            **payload,
        }

    def cancel_service(
        self,
        service: dict[str, Any] | HotInferServiceRecord,
        *,
        status: str = "interrupted",
        reason: str | None = None,
    ) -> dict[str, Any]:
        record = self._coerce_record(service)
        refreshed = self._refresh_record(record)
        self._cancel_record(refreshed, status=status, reason=reason)
        return self._refresh_record(refreshed).to_dict()

    def reclaim_idle_services(
        self,
        *,
        now: float | None = None,
        idle_ttl_sec: float | None = None,
        max_startup_age_sec: float | None = None,
        keep_warm_service_keys: set[str] | None = None,
    ) -> dict[str, Any]:
        """Stop services that are idle, stale, unhealthy, or no longer needed."""
        now_ts = float(now if now is not None else time.time())
        idle_ttl = float(self.idle_ttl_sec if idle_ttl_sec is None else idle_ttl_sec)
        max_startup_age = float(self.max_startup_age_sec if max_startup_age_sec is None else max_startup_age_sec)
        keep_warm_keys = {str(item) for item in (keep_warm_service_keys or set()) if str(item)}
        reclaimed: list[dict[str, str]] = []
        scanned = 0
        for record in self.list_services():
            scanned += 1
            refreshed = self._refresh_record(record)
            if refreshed.active_predict_jobs:
                continue
            reason: str | None = None
            status = str(refreshed.status or "").strip().lower()
            record_age = max(0.0, now_ts - float(refreshed.created_at))
            last_used_ref = float(
                self._first_time_value(
                    refreshed.last_used_at,
                    refreshed.ready_at,
                    refreshed.last_healthy_at,
                    refreshed.created_at,
                    now_ts,
                )
            )
            idle_age = max(0.0, now_ts - last_used_ref)
            slurm_active = bool(refreshed.slurm_job_id) and not self._slurm_state_is_terminal(refreshed)

            if status in {"submitted", "warming", "unreachable"} and record_age >= max_startup_age and slurm_active:
                reason = f"startup age exceeded ({int(record_age)}s >= {int(max_startup_age)}s)"
            elif status == "failed" and slurm_active:
                reason = "failed service still holds slurm allocation"
            elif status == "ready" and idle_age >= idle_ttl and slurm_active:
                if refreshed.service_key in keep_warm_keys:
                    continue
                reason = f"idle ttl exceeded ({int(idle_age)}s >= {int(idle_ttl)}s)"

            if reason is None:
                continue
            cancelled_job_id = self._cancel_record(refreshed, status="reclaimed", reason=reason)
            reclaimed.append(
                {
                    "service_id": refreshed.service_id,
                    "job_id": cancelled_job_id or "",
                    "reason": reason,
                }
            )
        return {"scanned": scanned, "reclaimed": reclaimed}

    def list_services(self) -> list[HotInferServiceRecord]:
        records: list[HotInferServiceRecord] = []
        for path in sorted(self.services_dir.glob("*/service.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                records.append(HotInferServiceRecord(**payload))
            except Exception:
                continue
        return records

    def _find_by_service_key(self, service_key: str) -> HotInferServiceRecord | None:
        matches = [record for record in self.list_services() if record.service_key == service_key]
        if not matches:
            return None
        return max(matches, key=lambda record: (self._record_priority(record), float(record.updated_at), float(record.created_at)))

    def _submit_service(
        self,
        *,
        model_path: Path,
        device: str,
        partition: str,
        gpus: int,
        cpus_per_task: int,
        mem_gb: int | None,
        time_limit: str | None,
        python_exec: str,
        module: str | None,
        service_key: str,
    ) -> HotInferServiceRecord:
        service_id = hashlib.sha1(f"{service_key}|{time.time()}".encode("utf-8")).hexdigest()[:12]
        job_dir = (self.services_dir / service_id).resolve()
        job_dir.mkdir(parents=True, exist_ok=False)
        server_info_path = job_dir / "server_info.json"
        stdout_path = job_dir / "slurm.out"
        stderr_path = job_dir / "slurm.err"
        script_path = job_dir / "job.sbatch.sh"
        record = HotInferServiceRecord(
            service_id=service_id,
            service_key=service_key,
            model_path=str(model_path),
            device=str(device),
            partition=str(partition),
            gpus=max(1, int(gpus)),
            cpus_per_task=max(1, int(cpus_per_task)),
            mem_gb=None,
            time_limit=None,
            python_exec=str(python_exec),
            module=str(module) if module not in (None, "") else None,
            max_workers=self.max_workers,
            bind_host=self.bind_host,
            batch_wait_ms=self.batch_wait_ms,
            max_batch_cases=self.max_batch_cases,
            max_batch_atoms=self.max_batch_atoms,
            max_batch_edges=self.max_batch_edges,
            job_dir=str(job_dir),
            script_path=str(script_path),
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            server_info_path=str(server_info_path),
            created_at=time.time(),
            updated_at=time.time(),
        )
        self._write_script(record)
        try:
            record.slurm_job_id = submit_sbatch(script_path)
        except (SlurmError, FileNotFoundError) as exc:
            record.status = "failed"
            record.error = str(exc)
            record.updated_at = time.time()
            self._write_record(record)
            raise
        record.status = "submitted"
        record.updated_at = time.time()
        self._write_record(record)
        return record

    def _write_script(self, record: HotInferServiceRecord) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        py_path = ":".join(
            [
                str(repo_root / "hambench"),
                str(repo_root / "hamnet"),
                str(repo_root / "hamkit"),
                "${PYTHONPATH:-}",
            ]
        )
        command = " ".join(
            [
                shlex.quote(record.python_exec),
                "-m",
                "hambench.service.infer_server",
                "--state-dir",
                shlex.quote(str(Path(record.job_dir) / "state")),
                "--server-info",
                shlex.quote(record.server_info_path),
                "--bind-host",
                shlex.quote(record.bind_host),
                "--advertise-host",
                '"${SLURMD_NODENAME:-${HOSTNAME:-$(hostname -f)}}"',
                "--port",
                "0",
                "--device",
                shlex.quote(record.device),
                "--max-workers",
                str(record.max_workers),
                "--batch-wait-ms",
                str(record.batch_wait_ms),
                "--max-batch-cases",
                str(record.max_batch_cases),
                "--max-batch-atoms",
                str(record.max_batch_atoms),
                "--max-batch-edges",
                str(record.max_batch_edges),
                "--preload-model",
                shlex.quote(record.model_path),
            ]
        )
        lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name=hb_infer_{record.service_id[:8]}",
            f"#SBATCH --partition={record.partition}",
            "#SBATCH --nodes=1",
            "#SBATCH --ntasks=1",
            f"#SBATCH --cpus-per-task={record.cpus_per_task}",
            f"#SBATCH --gres=gpu:{record.gpus}",
            f"#SBATCH --output={record.stdout_path}",
            f"#SBATCH --error={record.stderr_path}",
            "",
            "set -euo pipefail",
            *_module_lines(record.module),
            f"cd {shlex.quote(str(repo_root))}",
            f"export PYTHONPATH={shlex.quote(py_path)}",
            command,
            "",
        ]
        script_path = Path(record.script_path)
        script_path.write_text("\n".join(lines), encoding="utf-8")
        script_path.chmod(0o755)

    def _wait_for_service_ready(self, record: HotInferServiceRecord) -> HotInferServiceRecord:
        deadline = time.time() + self.startup_timeout
        last_error: str | None = None
        while time.time() < deadline:
            refreshed = self._refresh_record(record)
            if refreshed.service_url and refreshed.status == "ready":
                return refreshed
            last_error = refreshed.error or "waiting for hot infer service ready"
            if refreshed.slurm_job_id:
                states = query_slurm_states([refreshed.slurm_job_id])
                state = states.get(refreshed.slurm_job_id)
                if state:
                    refreshed.slurm_state = state
                    if is_terminal_state(state):
                        refreshed.status = "failed"
                        refreshed.error = f"hot infer slurm job ended before warmup: state={state}"
                        refreshed.updated_at = time.time()
                        self._write_record(refreshed)
                        raise RuntimeError(refreshed.error)
            time.sleep(2.0)
        refreshed = self._refresh_record(record)
        refreshed.status = "failed"
        refreshed.error = last_error or "timeout waiting for hot infer service warmup"
        refreshed.updated_at = time.time()
        self._write_record(refreshed)
        raise TimeoutError(refreshed.error)

    def _refresh_record(self, record: HotInferServiceRecord) -> HotInferServiceRecord:
        current = self._load_record(Path(record.job_dir) / "service.json") or record
        if current.slurm_job_id:
            states = query_slurm_states([current.slurm_job_id])
            state = states.get(current.slurm_job_id)
            if state:
                current.slurm_state = state
                current.updated_at = time.time()
        server_info_path = Path(current.server_info_path)
        if server_info_path.exists():
            try:
                payload = json.loads(server_info_path.read_text(encoding="utf-8"))
                host = str(payload.get("host"))
                port = int(payload.get("port"))
                current.advertise_host = host
                current.service_url = f"http://{host}:{port}"
                ready_response = requests.get(f"{current.service_url}/ready", timeout=min(10.0, self.request_timeout))
                if ready_response.ok:
                    health_payload = (
                        ready_response.json()
                        if "application/json" in str(ready_response.headers.get("Content-Type", ""))
                        else {}
                    )
                    now = time.time()
                    current.error = None
                    current.health_fail_count = 0
                    current.last_healthy_at = now
                    if bool(health_payload.get("ready", False)):
                        current.ready_at = self._first_time_value(current.ready_at, current.created_at, now)
                        current.last_used_at = self._first_time_value(current.last_used_at, current.ready_at, current.created_at, now)
                        current.status = "ready"
                    else:
                        current.status = "warming"
                else:
                    current.status = "submitted"
            except Exception as exc:
                current.error = str(exc)
                current.health_fail_count = int(current.health_fail_count or 0) + 1
                if current.slurm_state and is_terminal_state(current.slurm_state):
                    current.status = "failed"
                elif current.last_healthy_at is None:
                    current.status = "warming"
                    if (time.time() - float(current.created_at)) >= self.startup_timeout:
                        current.status = "failed"
                        current.error = f"hot infer service never became healthy within startup_timeout: {exc}"
                elif int(current.health_fail_count) >= int(self.max_health_failures):
                    current.status = "failed"
                    current.error = (
                        f"hot infer service became unreachable after "
                        f"{int(current.health_fail_count)} consecutive health check failures: {exc}"
                    )
                else:
                    current.status = "unreachable"
        elif current.slurm_state and is_terminal_state(current.slurm_state):
            current.status = "failed"
            current.error = current.error or f"hot infer slurm job ended: state={current.slurm_state}"
        self._write_record(current)
        return current

    def _record_priority(self, record: HotInferServiceRecord) -> int:
        status = str(record.status or "").strip().lower()
        if status == "ready":
            return 4
        if status in {"warming", "submitted", "unreachable"}:
            return 3
        if status in {"failed", "cancelled", "reclaimed"}:
            return 1
        return 2

    def _record_is_failed(self, record: HotInferServiceRecord) -> bool:
        return str(record.status or "").strip().lower() in {"failed", "cancelled", "reclaimed", "interrupted"}

    def _mark_predict_started(self, record: HotInferServiceRecord, predict_job_id: str) -> HotInferServiceRecord:
        active_jobs = [str(item) for item in record.active_predict_jobs if str(item)]
        if predict_job_id not in active_jobs:
            active_jobs.append(predict_job_id)
        record.active_predict_jobs = active_jobs
        record.last_used_at = time.time()
        record.updated_at = time.time()
        self._write_record(record)
        return record

    def _mark_predict_finished(self, record: HotInferServiceRecord, predict_job_id: str) -> HotInferServiceRecord:
        active_jobs = [str(item) for item in record.active_predict_jobs if str(item) and str(item) != str(predict_job_id)]
        record.active_predict_jobs = active_jobs
        record.last_used_at = time.time()
        record.updated_at = time.time()
        self._write_record(record)
        return record

    def _cancel_record(
        self,
        record: HotInferServiceRecord,
        *,
        status: str,
        reason: str | None = None,
    ) -> str | None:
        cancelled_job_id: str | None = None
        if record.slurm_job_id:
            try:
                subprocess.run(["scancel", str(record.slurm_job_id)], check=False, capture_output=True, text=True)
                cancelled_job_id = str(record.slurm_job_id)
            except Exception:
                cancelled_job_id = None
        record.status = str(status)
        record.updated_at = time.time()
        record.active_predict_jobs = []
        if status == "reclaimed":
            record.reclaimed_at = time.time()
            record.reclaim_reason = reason
        if reason:
            record.error = reason
        self._write_record(record)
        return cancelled_job_id

    def _slurm_state_is_terminal(self, record: HotInferServiceRecord) -> bool:
        if record.slurm_state and is_terminal_state(record.slurm_state):
            return True
        job_id = str(record.slurm_job_id or "")
        if not job_id:
            return True
        state = query_slurm_states([job_id]).get(job_id)
        if state:
            record.slurm_state = state
            self._write_record(record)
            return is_terminal_state(state)
        return False

    def _first_time_value(self, *values: float | None) -> float:
        for value in values:
            if value is not None:
                return float(value)
        return time.time()

    def _coerce_record(self, service: dict[str, Any] | HotInferServiceRecord) -> HotInferServiceRecord:
        if isinstance(service, HotInferServiceRecord):
            return service
        return HotInferServiceRecord(**service)

    def _load_record(self, path: Path) -> HotInferServiceRecord | None:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return HotInferServiceRecord(**payload)

    def _write_record(self, record: HotInferServiceRecord) -> None:
        path = Path(record.job_dir) / "service.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def cancel_hot_infer_services(state_dir: Path) -> list[str]:
    """Best-effort cleanup helper used when the whole runtime is being purged."""
    manager = HotInferManager(state_dir=state_dir)
    return manager.cancel_all()


def _service_key(
    *,
    model_path: Path,
    device: str,
) -> str:
    payload = {
        "model_path": str(model_path),
        "device": str(device),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _require_cuda_device(device: Any) -> str:
    value = str(device).strip()
    if not value.lower().startswith("cuda"):
        raise ValueError(f"hot infer services are GPU-only, got device={value!r}")
    return value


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


def _optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    return max(1, int(value))


def _optional_str(value: Any) -> str | None:
    if value in (None, ""):
        return None
    return str(value)
