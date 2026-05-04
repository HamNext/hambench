from __future__ import annotations

"""Load and normalize the orchestrator runtime configuration.

The HTTP server, Celery workers and stage dispatch logic all consume the same
config object built here. Centralizing defaults keeps local startup and Slurm
runtime bundle behavior aligned.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .. import DEFAULT_HAMKIT_TASKS, DEFAULT_OPENMX_MODULE


CONFIG_ENV_NAME = "HAMBENCH_ORCH_CONFIG"


def _default_workflow_parameters() -> dict[str, Any]:
    return {
        "ham_type": "openmx",
        "hamkit_tasks": list(DEFAULT_HAMKIT_TASKS),
        "molecular_dynamics": False,
        "md_timestep_fs": 2.0,
        "md_warmup_steps": 100,
        "md_snapshot_interval_steps": 20,
        "md_snapshot_count": 10,
        "md_seed_base": 12345,
        "ncpus": 4,
        "openmx_module": DEFAULT_OPENMX_MODULE,
        "clean_output": True,
        "md_slurm_cpus_per_task": 4,
        "prepare_slurm_cpus_per_task": 1,
        "train_slurm_cpus_per_task": 4,
        "postprocess_slurm_cpus_per_task": 1,
    }


def _default_periodic_tasks() -> dict[str, float]:
    return {
        "update_partition_interval": 10.0,
        "dispatch_md_interval": 2.0,
        "dispatch_prepare_interval": 2.0,
        "poll_stage_interval": 2.0,
        "process_submission_interval": 10.0,
        "dispatch_infer_interval": 2.0,
        "dispatch_postprocess_interval": 2.0,
        "cleanup_interval": 60.0,
        "recover_interval": 60.0,
        "hot_infer_cleanup_interval": 60.0,
        "cleanup_completed_interval": 0.0,
    }


def _default_slurm_monitor() -> dict[str, Any]:
    return {}


def _default_workflow_options() -> dict[str, Any]:
    return {
        "stuck_task_threshold": 3600,
        "max_infer_retries": 3,
        "cleanup_suffixes": [".scfout", ".npz", ".npy", ".xyz", ".UCell", ".std", ".input", ".err"],
    }


def _default_hot_infer() -> dict[str, Any]:
    return {
        "state_dir": "hot_infer",
        "bind_host": "0.0.0.0",
        "startup_timeout": 300.0,
        "max_startup_age_sec": 300.0,
        "request_timeout": 60.0,
        "status_timeout": 5.0,
        "idle_ttl_sec": 1800.0,
        "max_workers": 1,
        "batch_wait_ms": 100,
        "max_batch_cases": 0,
        "max_batch_atoms": 4096,
        "max_batch_edges": 131072,
    }


@dataclass
class OrchestratorConfig:
    """Fully normalized orchestrator configuration tree."""

    host: str = "0.0.0.0"
    port: int = 8010
    advertise_host: str | None = None
    base_dir: Path = Path.cwd()
    state_dir: Path = Path("orchestrator_state")
    stage_state_dir: Path = Path("orchestrator_state/stage_state")
    http_workers: int = 4
    redis_host: str = "127.0.0.1"
    redis_port: int = 6379
    redis_db: int = 0
    celery_broker_url: str | None = None
    celery_backend_url: str | None = None
    server_info_path: Path | None = None
    default_parameters: dict[str, Any] = field(default_factory=_default_workflow_parameters)
    periodic_tasks: dict[str, float] = field(default_factory=_default_periodic_tasks)
    slurm_monitor: dict[str, Any] = field(default_factory=_default_slurm_monitor)
    workflow: dict[str, Any] = field(default_factory=_default_workflow_options)
    hot_infer: dict[str, Any] = field(default_factory=_default_hot_infer)
    default_slurm: dict[str, Any] = field(
        default_factory=lambda: {
            "ntasks": 1,
            "cpus_per_task": 1,
            "gpus": 0,
        }
    )

    def broker_url(self) -> str:
        """Return the effective Celery broker URL."""
        return self.celery_broker_url or f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    def backend_url(self) -> str:
        """Return the effective Celery result backend URL."""
        return self.celery_backend_url or f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


def set_active_config_path(path: str | Path | None) -> None:
    """Remember the config path in the environment for child processes."""
    if path in (None, ""):
        os.environ.pop(CONFIG_ENV_NAME, None)
        return
    os.environ[CONFIG_ENV_NAME] = str(Path(path).expanduser().resolve())


def get_active_config_path() -> Path | None:
    """Return the active config path from the environment, if present."""
    raw = os.environ.get(CONFIG_ENV_NAME)
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def load_orchestrator_config_from_env() -> OrchestratorConfig:
    """Load the active orchestrator config referenced by the environment."""
    path = get_active_config_path()
    if path is None:
        cfg = build_orchestrator_config({}, base_dir=Path.cwd())
        set_active_config_path(None)
        return cfg
    payload = _load_config_payload(path)
    section = payload.get("orchestrator") if isinstance(payload.get("orchestrator"), dict) else payload
    return build_orchestrator_config(section if isinstance(section, dict) else {}, base_dir=path.parent.resolve())


def build_orchestrator_config(section: dict[str, Any], *, base_dir: Path) -> OrchestratorConfig:
    """Normalize raw config payloads into an ``OrchestratorConfig`` instance."""
    data = _normalize_keys(section)
    state_dir = _resolve_path(data.get("state_dir", "orchestrator_state"), base_dir=base_dir)
    stage_state_dir = _resolve_path(
        data.get("stage_state_dir", state_dir / "stage_state"),
        base_dir=base_dir,
    )
    server_info_path = _resolve_path(
        data.get("server_info_path", state_dir / "server_info" / "orchestrator_server_info.json"),
        base_dir=base_dir,
    )

    default_parameters = _default_workflow_parameters()
    default_parameters.update(_normalize_keys(dict(data.get("default_parameters") or {})))

    periodic_tasks = _default_periodic_tasks()
    periodic_tasks.update(_normalize_keys(dict(data.get("periodic_tasks") or {})))

    slurm_monitor = _default_slurm_monitor()
    slurm_monitor.update(_normalize_keys(dict(data.get("slurm_monitor") or {})))

    workflow = _default_workflow_options()
    workflow.update(_normalize_keys(dict(data.get("workflow") or {})))

    hot_infer = _default_hot_infer()
    hot_infer.update(_normalize_keys(dict(data.get("hot_infer") or {})))
    hot_infer_state_dir = _resolve_path(hot_infer.get("state_dir", state_dir / "hot_infer"), base_dir=base_dir)
    hot_infer["state_dir"] = hot_infer_state_dir
    hot_infer["bind_host"] = str(hot_infer.get("bind_host", "0.0.0.0"))
    hot_infer["startup_timeout"] = float(hot_infer.get("startup_timeout", 300.0))
    hot_infer["max_startup_age_sec"] = float(hot_infer.get("max_startup_age_sec", hot_infer["startup_timeout"]))
    hot_infer["request_timeout"] = float(hot_infer.get("request_timeout", 60.0))
    hot_infer["status_timeout"] = float(hot_infer.get("status_timeout", 5.0))
    hot_infer["idle_ttl_sec"] = float(hot_infer.get("idle_ttl_sec", 1800.0))
    hot_infer["max_workers"] = int(hot_infer.get("max_workers", 1))
    hot_infer["batch_wait_ms"] = max(0, int(hot_infer.get("batch_wait_ms", 100)))
    hot_infer["max_batch_cases"] = max(0, int(hot_infer.get("max_batch_cases", 0)))
    hot_infer["max_batch_atoms"] = max(0, int(hot_infer.get("max_batch_atoms", 4096)))
    hot_infer["max_batch_edges"] = max(0, int(hot_infer.get("max_batch_edges", 131072)))

    default_slurm = {
        "ntasks": int(data.get("default_slurm_ntasks", data.get("slurm_ntasks", 1))),
        "cpus_per_task": int(data.get("default_slurm_cpus_per_task", data.get("slurm_cpus_per_task", 1))),
        "gpus": int(data.get("default_slurm_gpus", data.get("slurm_gpus", 0))),
    }

    redis_host = str(os.environ.get("HAMBENCH_ORCH_REDIS_HOST", data.get("redis_host", "127.0.0.1")))
    redis_port = int(os.environ.get("HAMBENCH_ORCH_REDIS_PORT", data.get("redis_port", 6379)))
    redis_db = int(os.environ.get("HAMBENCH_ORCH_REDIS_DB", data.get("redis_db", 0)))

    celery_broker_url = os.environ.get("HAMBENCH_ORCH_CELERY_BROKER_URL", data.get("celery_broker_url"))
    celery_backend_url = os.environ.get("HAMBENCH_ORCH_CELERY_BACKEND_URL", data.get("celery_backend_url"))

    return OrchestratorConfig(
        host=str(data.get("host", "0.0.0.0")),
        port=int(data.get("port", 8010)),
        advertise_host=(
            str(os.environ.get("HAMBENCH_ORCH_ADVERTISE_HOST", data.get("advertise_host")))
            if os.environ.get("HAMBENCH_ORCH_ADVERTISE_HOST", data.get("advertise_host")) not in (None, "")
            else None
        ),
        base_dir=base_dir.resolve(),
        state_dir=state_dir,
        stage_state_dir=stage_state_dir,
        http_workers=int(data.get("http_workers", 4)),
        redis_host=redis_host,
        redis_port=redis_port,
        redis_db=redis_db,
        celery_broker_url=str(celery_broker_url) if celery_broker_url else None,
        celery_backend_url=str(celery_backend_url) if celery_backend_url else None,
        server_info_path=server_info_path,
        default_parameters=default_parameters,
        periodic_tasks={k: float(v) for k, v in periodic_tasks.items()},
        slurm_monitor=slurm_monitor,
        workflow=workflow,
        hot_infer=hot_infer,
        default_slurm=default_slurm,
    )


def _load_config_payload(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"orchestrator config not found: {path}")
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        payload = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(text)
    else:
        raise ValueError(f"unsupported orchestrator config format: {path}")
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError("orchestrator config must be a mapping")
    return payload


def _normalize_keys(payload: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in payload.items():
        norm = key.strip().replace("-", "_") if isinstance(key, str) else str(key)
        out[norm] = value
    return out


def _resolve_path(value: Any, *, base_dir: Path) -> Path:
    path = value if isinstance(value, Path) else Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()
