from __future__ import annotations

"""Runtime bootstrap helpers for starting and stopping the Hambench backend.

The CLI talks to this module when it needs a local backend bundle: a Redis
server, Celery worker/beat process, and HTTP orchestrator launched as one Slurm
job with runtime state persisted under ``.hambench_runtime``.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import yaml

from .. import DEFAULT_HAMKIT_TASKS, DEFAULT_OPENMX_MODULE
from ..cluster.partition import CPU_PARTITION, detect_partition_groups
from ..cluster.slurm import is_terminal_state, list_current_user_jobs, query_slurm_states, submit_sbatch
from ..service.jobs import cancel_stage_jobs
from .hot_infer import cancel_hot_infer_services


DEFAULT_BACKEND_HOST = os.environ.get("HAMBENCH_BACKEND_HOST", "0.0.0.0")
DEFAULT_BACKEND_PORT = int(os.environ.get("HAMBENCH_BACKEND_PORT", "0"))
DEFAULT_REDIS_HOST = os.environ.get("HAMBENCH_REDIS_HOST", "127.0.0.1")
DEFAULT_REDIS_PORT = int(os.environ.get("HAMBENCH_REDIS_PORT", "6381"))
DEFAULT_REDIS_DB = int(os.environ.get("HAMBENCH_REDIS_DB", "0"))
DEFAULT_CELERY_CONCURRENCY = int(os.environ.get("HAMBENCH_CELERY_CONCURRENCY", "1"))
DEFAULT_HTTP_WORKERS = int(os.environ.get("HAMBENCH_HTTP_WORKERS", "4"))
DEFAULT_BUNDLE_CPUS = int(os.environ.get("HAMBENCH_BACKEND_CPUS", max(1, DEFAULT_CELERY_CONCURRENCY)))
DEFAULT_BUNDLE_PYTHON = sys.executable
HAMBENCH_JOB_NAME_PREFIXES = ("hbstage_", "hb_infer_")
HAMBENCH_JOB_NAMES = {"hambench_backend"}


@dataclass(frozen=True)
class RuntimeLayout:
    """Resolved filesystem layout and connection settings for the backend bundle."""

    project_root: Path
    package_root: Path
    runtime_dir: Path
    state_dir: Path
    backend_dir: Path
    log_dir: Path
    redis_dir: Path
    config_path: Path
    backend_state_path: Path
    server_info_path: Path
    host: str
    port: int
    redis_host: str
    redis_port: int
    redis_db: int
    celery_concurrency: int
    http_workers: int
    bundle_partition: str
    bundle_cpus: int
    bundle_python_exec: str

    @property
    def fallback_url(self) -> str:
        """Return the URL to try when no server-info file is available yet."""
        return f"http://127.0.0.1:{self.port if self.port > 0 else 8010}"


def build_runtime_layout() -> RuntimeLayout:
    """Resolve runtime directories and transport settings from the environment."""
    package_root = Path(__file__).resolve().parents[2]
    project_root = package_root.parent
    runtime_dir = Path(os.environ.get("HAMBENCH_RUNTIME_DIR", project_root / ".hambench_runtime")).expanduser().resolve()
    state_dir = runtime_dir / "state"
    backend_dir = runtime_dir / "backend"
    log_dir = runtime_dir / "log"
    redis_dir = runtime_dir / "redis"
    return RuntimeLayout(
        project_root=project_root,
        package_root=package_root,
        runtime_dir=runtime_dir,
        state_dir=state_dir,
        backend_dir=backend_dir,
        log_dir=log_dir,
        redis_dir=redis_dir,
        config_path=runtime_dir / "config.yaml",
        backend_state_path=backend_dir / "backend_state.json",
        server_info_path=backend_dir / "server_info.json",
        host=DEFAULT_BACKEND_HOST,
        port=DEFAULT_BACKEND_PORT,
        redis_host=DEFAULT_REDIS_HOST,
        redis_port=DEFAULT_REDIS_PORT,
        redis_db=DEFAULT_REDIS_DB,
        celery_concurrency=max(1, DEFAULT_CELERY_CONCURRENCY),
        http_workers=max(1, DEFAULT_HTTP_WORKERS),
        bundle_partition=_detect_bundle_partition(),
        bundle_cpus=max(1, DEFAULT_BUNDLE_CPUS),
        bundle_python_exec=DEFAULT_BUNDLE_PYTHON,
    )


def load_server_url() -> str:
    """Load the orchestrator URL from runtime state or fall back to localhost."""
    layout = build_runtime_layout()
    if layout.server_info_path.exists():
        try:
            payload = json.loads(layout.server_info_path.read_text(encoding="utf-8"))
            host = str(payload.get("host"))
            port = int(payload.get("port"))
            if host and port > 0:
                return f"http://{host}:{port}"
        except Exception:
            pass
    return layout.fallback_url


def start_runtime() -> dict[str, Any]:
    """Start a fresh backend runtime bundle and wait for the API endpoint."""
    layout = build_runtime_layout()
    purge_runtime()
    _prepare_runtime_dirs(layout)
    _write_runtime_config(layout)
    bundle = _submit_bundle_job(layout)
    payload = {
        "mode": "slurm_bundle",
        "bundle": bundle,
        "started_at": time.time(),
    }
    _write_runtime_state(layout, payload)
    try:
        url = _wait_for_service_url(layout, bundle_job_id=bundle["job_id"], timeout_s=180.0)
    except Exception:
        _cancel_slurm_job(bundle.get("job_id"))
        raise
    return {
        "status": "started",
        "url": url,
        "state_file": str(layout.backend_state_path),
        "log_dir": str(layout.log_dir),
    }


def stop_runtime() -> dict[str, Any]:
    """Stop the currently tracked backend runtime bundle."""
    return _cancel_runtime_jobs(build_runtime_layout())


def purge_runtime() -> dict[str, Any]:
    """Stop the runtime bundle and remove all runtime state directories."""
    layout = build_runtime_layout()
    result = _cancel_runtime_jobs(layout)
    shutil.rmtree(layout.runtime_dir, ignore_errors=True)
    return {
        "status": "purged",
        "runtime_dir": str(layout.runtime_dir),
        "cancelled_jobs": list(result.get("cancelled_jobs") or []),
    }


def _cancel_runtime_jobs(layout: RuntimeLayout) -> dict[str, Any]:
    payload = _load_runtime_state(layout)
    cancelled: list[str] = []
    if payload is not None:
        bundle = payload.get("bundle") if isinstance(payload.get("bundle"), dict) else {}
        job_id = str(bundle.get("job_id") or "")
        if job_id:
            _cancel_slurm_job(job_id)
            cancelled.append(job_id)
    cancelled.extend(
        cancel_stage_jobs(
            state_dir=layout.state_dir / "stage_state",
            base_dir=layout.project_root,
        )
    )
    hot_cancelled = cancel_hot_infer_services(layout.state_dir / "hot_infer")
    cancelled.extend(hot_cancelled)
    layout.backend_state_path.unlink(missing_ok=True)
    layout.server_info_path.unlink(missing_ok=True)
    (layout.backend_dir / "bundle_state.json").unlink(missing_ok=True)
    return {
        "status": "stopped",
        "state_file": str(layout.backend_state_path),
        "cancelled_jobs": cancelled,
    }


def _prepare_runtime_dirs(layout: RuntimeLayout) -> None:
    layout.runtime_dir.mkdir(parents=True, exist_ok=True)
    layout.state_dir.mkdir(parents=True, exist_ok=True)
    layout.backend_dir.mkdir(parents=True, exist_ok=True)
    layout.log_dir.mkdir(parents=True, exist_ok=True)
    layout.redis_dir.mkdir(parents=True, exist_ok=True)


def _write_runtime_config(layout: RuntimeLayout) -> None:
    payload = {
        "orchestrator": {
            "host": layout.host,
            "port": layout.port,
            "state_dir": str(layout.state_dir),
            "stage_state_dir": str(layout.state_dir / "stage_state"),
            "server_info_path": str(layout.server_info_path),
            "http_workers": layout.http_workers,
            "redis_host": layout.redis_host,
            "redis_port": layout.redis_port,
            "redis_db": layout.redis_db,
            "default_parameters": {
                "ham_type": "openmx",
                "hamkit_tasks": list(DEFAULT_HAMKIT_TASKS),
                "ncpus": 4,
                "openmx_module": DEFAULT_OPENMX_MODULE,
                "clean_output": True,
                "prepare_slurm_cpus_per_task": 1,
                "postprocess_slurm_cpus_per_task": 1,
            },
            "slurm_monitor": {},
            "hot_infer": {
                "state_dir": str(layout.state_dir / "hot_infer"),
                "bind_host": "0.0.0.0",
                "startup_timeout": float(os.environ.get("HAMBENCH_HOT_INFER_STARTUP_TIMEOUT", "300")),
                "request_timeout": float(os.environ.get("HAMBENCH_HOT_INFER_REQUEST_TIMEOUT", "60")),
                "status_timeout": float(os.environ.get("HAMBENCH_HOT_INFER_STATUS_TIMEOUT", "5")),
                "idle_ttl_sec": float(os.environ.get("HAMBENCH_HOT_INFER_IDLE_TTL_SEC", "1800")),
                "max_startup_age_sec": float(
                    os.environ.get(
                        "HAMBENCH_HOT_INFER_MAX_STARTUP_AGE_SEC",
                        os.environ.get("HAMBENCH_HOT_INFER_STARTUP_TIMEOUT", "300"),
                    )
                ),
                "max_workers": int(os.environ.get("HAMBENCH_HOT_INFER_MAX_WORKERS", "1")),
            },
            "default_slurm_ntasks": 1,
            "default_slurm_cpus_per_task": 1,
            "default_slurm_gpus": 0,
        }
    }
    layout.config_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _submit_bundle_job(layout: RuntimeLayout) -> dict[str, Any]:
    script_path = layout.backend_dir / "backend_bundle.sbatch.sh"
    stdout_path = layout.log_dir / "backend_bundle.%j.out"
    stderr_path = layout.log_dir / "backend_bundle.%j.err"
    script_lines = [
        "#!/bin/bash",
        "#SBATCH --job-name=hambench_backend",
        f"#SBATCH --partition={layout.bundle_partition}",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={layout.bundle_cpus}",
        f"#SBATCH --output={stdout_path}",
        f"#SBATCH --error={stderr_path}",
        "",
        "set -euo pipefail",
        f"cd {layout.package_root}",
        f"export PYTHONPATH={layout.package_root}:${{PYTHONPATH:-}}",
        f"export HAMBENCH_ORCH_REDIS_HOST={layout.redis_host}",
        f"export HAMBENCH_ORCH_REDIS_PORT={layout.redis_port}",
        f"export HAMBENCH_ORCH_REDIS_DB={layout.redis_db}",
        f"export HAMBENCH_CELERY_CONCURRENCY={layout.celery_concurrency}",
        "export HAMBENCH_ORCH_ADVERTISE_HOST=${SLURMD_NODENAME:-${HOSTNAME:-$(hostname -f)}}",
        f"{layout.bundle_python_exec} -m hambench.orchestrator.runtime_bundle --config {layout.config_path}",
        "",
    ]
    script_path.write_text("\n".join(script_lines), encoding="utf-8")
    script_path.chmod(0o755)
    job_id = submit_sbatch(script_path)
    return {
        "job_id": job_id,
        "script_path": str(script_path),
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
    }


def _wait_for_service_url(layout: RuntimeLayout, *, bundle_job_id: str, timeout_s: float) -> str:
    deadline = time.time() + timeout_s
    last_error: str | None = None
    while time.time() < deadline:
        if layout.server_info_path.exists():
            try:
                payload = json.loads(layout.server_info_path.read_text(encoding="utf-8"))
                host = str(payload.get("host"))
                port = int(payload.get("port"))
                url = f"http://{host}:{port}"
                response = requests.get(f"{url}/ready", timeout=3.0)
                if response.ok:
                    return url
                last_error = f"ready endpoint returned status={response.status_code}"
            except Exception as exc:
                last_error = str(exc)
        states = query_slurm_states([bundle_job_id])
        state = states.get(bundle_job_id)
        if state and is_terminal_state(state):
            raise RuntimeError(f"HamBench backend bundle exited before service became ready: state={state}")
        time.sleep(2.0)
    raise TimeoutError(last_error or "timed out waiting for HamBench backend bundle")


def _write_runtime_state(layout: RuntimeLayout, payload: dict[str, Any]) -> None:
    layout.backend_state_path.parent.mkdir(parents=True, exist_ok=True)
    layout.backend_state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_runtime_state(layout: RuntimeLayout) -> dict[str, Any] | None:
    if not layout.backend_state_path.exists():
        return None
    try:
        payload = json.loads(layout.backend_state_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _runtime_is_alive(payload: dict[str, Any]) -> bool:
    bundle = payload.get("bundle")
    if not isinstance(bundle, dict):
        return False
    job_id = str(bundle.get("job_id") or "")
    if not job_id:
        return False
    state = query_slurm_states([job_id]).get(job_id)
    if state is None:
        return False
    return not is_terminal_state(state)


def _cancel_slurm_job(job_id: str | None) -> None:
    if not job_id:
        return
    subprocess.run(["scancel", str(job_id)], check=False, capture_output=True, text=True)


def _cancel_project_stage_jobs(layout: RuntimeLayout, *, existing_job_ids: list[str]) -> list[str]:
    seen = {str(job_id) for job_id in existing_job_ids if job_id}
    cancelled: list[str] = []
    for job in list_current_user_jobs():
        if job.job_id in seen:
            continue
        if not _is_project_stage_job(job_name=job.name, workdir=job.workdir, project_root=layout.project_root):
            continue
        _cancel_slurm_job(job.job_id)
        cancelled.append(job.job_id)
        seen.add(job.job_id)
    return cancelled


def _is_project_stage_job(*, job_name: str, workdir: str | None, project_root: Path) -> bool:
    name = str(job_name or "").strip()
    if name in HAMBENCH_JOB_NAMES:
        return True
    if not any(name.startswith(prefix) for prefix in HAMBENCH_JOB_NAME_PREFIXES):
        return False
    if not workdir:
        return True
    try:
        resolved_workdir = Path(workdir).expanduser().resolve()
    except Exception:
        return True
    return resolved_workdir == project_root or project_root in resolved_workdir.parents


def _cleanup_stale_runtime_state(layout: RuntimeLayout) -> None:
    layout.backend_state_path.unlink(missing_ok=True)
    layout.server_info_path.unlink(missing_ok=True)
    (layout.backend_dir / "bundle_state.json").unlink(missing_ok=True)


def _detect_bundle_partition() -> str:
    try:
        groups = detect_partition_groups()
        cpu_partitions = groups.get(CPU_PARTITION) or []
        if cpu_partitions:
            return str(cpu_partitions[0])
    except Exception:
        pass
    return "chu"
