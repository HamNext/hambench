from __future__ import annotations

"""Celery tasks that implement Hambench's unified orchestrated workflow.

The overall lifecycle is:
1. ``start_workflow`` creates one case workdir and stores a queue snapshot.
2. Periodic dispatchers move tasks through md -> prepare -> infer -> postprocess.
3. Pollers read stage-job state and either advance, fail, interrupt, or recover.
4. Submission-level helpers aggregate multiple workflow tasks for train/predict.
"""

import heapq
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import redis
from celery import Celery

from .. import DEFAULT_HAMKIT_TASKS
from ..cluster.partition import (
    InsufficientSlurmResourcesError,
    select_partition_for_resources,
    update_slurm_partition_status_cache,
)
from ..integrations.hamnet import get_hamnet_schema_version
from ..md import (
    MD_FAILURE_FILENAME,
    MD_REPORT_FILENAME,
    build_md_case_result,
    load_md_report,
    md_requested,
    normalize_md_keys,
)
from .config import OrchestratorConfig, load_orchestrator_config_from_env
from .hot_infer import HotInferManager, _service_key, task_service_snapshot
from .resources import (
    INFER_CPUS_PER_TASK,
    infer_device,
    stage_requested_gpus,
    stage_slurm_options,
)
from ..runner.pipeline import _reset_output_dir
from ..runner.prepare import dump_json
from ..service.jobs import StageJobManager


logger = logging.getLogger(__name__)

CONFIG: OrchestratorConfig = load_orchestrator_config_from_env()
SUBMISSION_HASH = "workflow_submissions"

# Redis queue names track the coarse-grained workflow phase for each case.
QUEUE_PENDING = "pending_tasks"
QUEUE_MD_WAITING = "md_waiting_tasks"
QUEUE_PREPARE_WAITING = "openmx_waiting_tasks"
QUEUE_INFER_WAITING = "hamgnn_waiting_tasks"
QUEUE_POST_WAITING = "postprocess_waiting_tasks"
QUEUE_INTERRUPTED = "interrupted_tasks"
QUEUE_COMPLETED = "completed_tasks"

RUNNING_MD_JOBS = "running_md_jobs"
RUNNING_PREPARE_JOBS = "running_preprocess_jobs"
RUNNING_INFER_JOBS = "running_hamgnn_jobs"
RUNNING_POSTPROCESS_JOBS = "running_postprocess_jobs"

LOCK_PREFIX_MD = "md_processing_lock:"
LOCK_PREFIX_PREPARE = "prepare_processing_lock:"
LOCK_PREFIX_INFER = "infer_processing_lock:"
LOCK_PREFIX_POST = "postprocess_processing_lock:"
MD_GROUP_LOCK_PREFIX = "md_group_lock:"

TERMINAL_JOB_STATES = {"success", "failed", "interrupted"}


def _status_dir(workdir: Path) -> Path:
    """Return the directory that stores success/failure/interruption markers."""
    return workdir / "status"


def _status_file(workdir: Path, filename: str) -> Path:
    return _status_dir(workdir) / filename


def _case_stage_dir(workdir: str | Path, *parts: str) -> Path:
    return Path(str(workdir)).resolve().joinpath(*parts)


def _connect_redis(config: OrchestratorConfig) -> redis.StrictRedis[Any]:
    """Connect to Redis with a bounded retry window during worker startup."""
    client = redis.StrictRedis(
        host=config.redis_host,
        port=int(config.redis_port),
        db=int(config.redis_db),
        decode_responses=True,
    )
    wait_timeout = float(config.workflow.get("redis_connect_timeout", 30.0))
    start_ts = time.time()
    while True:
        try:
            client.ping()
            client.setnx(RUNNING_INFER_JOBS, "0")
            return client
        except Exception as exc:
            if (time.time() - start_ts) >= wait_timeout:
                raise RuntimeError(f"failed to connect redis {config.redis_host}:{config.redis_port}/{config.redis_db}") from exc
            time.sleep(1.0)


# These singletons are process-wide coordination points shared by all Celery
# tasks in this worker process.
redis_client = _connect_redis(CONFIG)
celery_app = Celery("hambench.orchestrator", broker=CONFIG.broker_url(), backend=CONFIG.backend_url())
stage_job_manager = StageJobManager(
    state_dir=CONFIG.stage_state_dir,
    base_dir=CONFIG.base_dir,
    default_slurm=dict(CONFIG.default_slurm),
)
hot_infer_manager = HotInferManager(
    state_dir=Path(CONFIG.hot_infer.get("state_dir", CONFIG.state_dir / "hot_infer")),
    bind_host=str(CONFIG.hot_infer.get("bind_host", "0.0.0.0")),
    startup_timeout=float(CONFIG.hot_infer.get("startup_timeout", 300.0)),
    idle_ttl_sec=float(CONFIG.hot_infer.get("idle_ttl_sec", 1800.0)),
    max_startup_age_sec=float(CONFIG.hot_infer.get("max_startup_age_sec", CONFIG.hot_infer.get("startup_timeout", 300.0))),
    request_timeout=float(CONFIG.hot_infer.get("request_timeout", 60.0)),
    max_workers=int(CONFIG.hot_infer.get("max_workers", 1)),
    default_python_exec=sys.executable,
)
ALL_TASK_QUEUES = (
    QUEUE_PENDING,
    QUEUE_MD_WAITING,
    QUEUE_PREPARE_WAITING,
    QUEUE_INFER_WAITING,
    QUEUE_POST_WAITING,
    QUEUE_INTERRUPTED,
    QUEUE_COMPLETED,
)
WORKFLOW_SNAPSHOT_DIR = (Path(CONFIG.state_dir) / "workflow_state").resolve()
WORKFLOW_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)


@celery_app.on_after_configure.connect
def setup_periodic_tasks(sender: Celery, **kwargs: Any) -> None:  # pragma: no cover - exercised by runtime
    """Register the periodic maintenance and dispatch tasks for the worker."""
    periodic = CONFIG.periodic_tasks
    sender.add_periodic_task(float(periodic.get("update_partition_interval", 10.0)), update_slurm_partition_status_task.s())
    sender.add_periodic_task(float(periodic.get("dispatch_md_interval", 2.0)), dispatch_md_tasks.s())
    sender.add_periodic_task(float(periodic.get("dispatch_prepare_interval", 2.0)), dispatch_prepare_tasks.s())
    sender.add_periodic_task(float(periodic.get("poll_stage_interval", 2.0)), poll_stage_jobs_and_advance.s())
    sender.add_periodic_task(float(periodic.get("dispatch_infer_interval", 2.0)), dispatch_infer_tasks.s())
    sender.add_periodic_task(float(periodic.get("dispatch_postprocess_interval", 2.0)), dispatch_postprocess_tasks.s())
    sender.add_periodic_task(float(periodic.get("cleanup_interval", 60.0)), cleanup_stale_locks_and_counters.s())
    sender.add_periodic_task(float(periodic.get("recover_interval", 60.0)), recover_stuck_tasks.s())
    sender.add_periodic_task(
        float(periodic.get("hot_infer_cleanup_interval", periodic.get("cleanup_interval", 60.0))),
        cleanup_hot_infer_services_task.s(),
    )
    cleanup_interval = float(periodic.get("cleanup_completed_interval", 0.0))
    if cleanup_interval > 0:
        sender.add_periodic_task(cleanup_interval, cleanup_completed_task_files.s())


@celery_app.task
def update_slurm_partition_status_task() -> str:
    """Refresh cached Slurm partition inventory used by later dispatch decisions."""
    try:
        data = update_slurm_partition_status_cache(redis_client)
        return f"updated {len(data)} slurm partitions"
    except Exception as exc:
        logger.warning("slurm partition status update failed: %s", exc)
        return f"slurm partition update failed: {exc}"


@celery_app.task(bind=True, autoretry_for=(redis.RedisError,), retry_kwargs={"max_retries": 1}, default_retry_delay=5)
def start_workflow(self: Any, structure_file_path: str, workflow_params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create one workflow snapshot and enqueue it at the first required stage."""
    structure_path = Path(str(structure_file_path)).expanduser().resolve()
    if not structure_path.exists():
        raise FileNotFoundError(f"structure file not found: {structure_path}")

    params = normalize_md_keys(_merge_workflow_params(workflow_params or {}))
    task_id = self.request.id
    workdir = _resolve_workdir(task_id=task_id, structure_path=structure_path, workflow_params=params)
    _prepare_workflow_workdir(workdir=workdir, structure_path=structure_path, workflow_params=params)

    initial_queue = QUEUE_MD_WAITING if _needs_md(params) else QUEUE_PREPARE_WAITING
    initial_status = "queued_for_md" if initial_queue == QUEUE_MD_WAITING else "queued_for_prepare"
    initial_message = (
        "workflow queued and waiting for md dispatcher"
        if initial_queue == QUEUE_MD_WAITING
        else "workflow queued and waiting for prepare dispatcher"
    )
    task_data = {
        "task_id": task_id,
        "structure_file_path": str(structure_path),
        "workflow_params": params,
        "workdir": str(workdir),
        "status": initial_status,
        "created_at": time.time(),
        "updated_at": time.time(),
        "status_log": [
            {
                "timestamp": time.time(),
                "status": initial_status,
                "message": initial_message,
            }
        ],
        "artifacts": {},
        "results": {},
        "errors": [],
    }
    _store_task(initial_queue, task_id, task_data)
    self.update_state(
        state="PROGRESS",
        meta={
            "stage_code": "QUEUED",
            "stage_name": "0/4: queued",
            "details": initial_message,
            "workdir": str(workdir),
        },
    )
    return {"task_id": task_id, "status": "queued", "workdir": str(workdir)}


def _prepare_workflow_workdir(*, workdir: Path, structure_path: Path, workflow_params: dict[str, Any]) -> None:
    """Create a clean per-case workdir while protecting input artifacts."""
    protected = [structure_path]
    model_raw = workflow_params.get("model")
    if model_raw:
        protected.append(Path(str(model_raw)).expanduser().resolve())
    if workdir.exists():
        _reset_output_dir(workdir, protected_paths=protected)
    workdir.mkdir(parents=True, exist_ok=True)


@celery_app.task
def dispatch_md_tasks() -> str:
    """Try to launch queued MD stage jobs that now have available resources."""
    return _dispatch_stage(
        source_queue=QUEUE_MD_WAITING,
        target_queue=QUEUE_MD_WAITING,
        stage="md",
        lock_prefix=LOCK_PREFIX_MD,
        running_set_key=RUNNING_MD_JOBS,
        submit_fn=_submit_md_job,
        move_after_submit=False,
    )


@celery_app.task
def dispatch_prepare_tasks() -> str:
    """Try to launch queued prepare stage jobs that now have available resources."""
    return _dispatch_stage(
        source_queue=QUEUE_PREPARE_WAITING,
        target_queue=QUEUE_PREPARE_WAITING,
        stage="prepare",
        lock_prefix=LOCK_PREFIX_PREPARE,
        running_set_key=RUNNING_PREPARE_JOBS,
        submit_fn=_submit_prepare_job,
        move_after_submit=False,
    )


@celery_app.task
def dispatch_infer_tasks() -> str:
    """Try to launch queued infer stage jobs or attach them to hot services."""
    return _dispatch_stage(
        source_queue=QUEUE_INFER_WAITING,
        target_queue=QUEUE_INFER_WAITING,
        stage="infer",
        lock_prefix=LOCK_PREFIX_INFER,
        running_set_key=RUNNING_INFER_JOBS,
        submit_fn=_submit_infer_job,
        move_after_submit=False,
    )


@celery_app.task
def dispatch_postprocess_tasks() -> str:
    """Try to launch queued postprocess stage jobs that now have resources."""
    return _dispatch_stage(
        source_queue=QUEUE_POST_WAITING,
        target_queue=QUEUE_POST_WAITING,
        stage="postprocess",
        lock_prefix=LOCK_PREFIX_POST,
        running_set_key=RUNNING_POSTPROCESS_JOBS,
        submit_fn=_submit_postprocess_job,
        move_after_submit=False,
    )


@celery_app.task
def prewarm_hot_infer_service_task(task_id: str, workflow_params: dict[str, Any]) -> str:
    """Start warming a hot infer service ahead of the actual infer stage."""
    try:
        service = _ensure_hot_infer_service(workflow_params, wait_ready=False)
        _attach_hot_infer_service_to_task(task_id, service=service)
        return str(service.get("service_id") or service.get("status") or "submitted")
    except Exception as exc:
        _attach_hot_infer_service_to_task(task_id, error=str(exc))
        return f"failed:{exc}"


@celery_app.task
def poll_stage_jobs_and_advance() -> str:
    """Refresh running stage jobs and move workflows to their next states."""
    md_done = _process_md_waiting_tasks()
    prepared = _process_prepare_waiting_tasks()
    inferred = _process_infer_waiting_tasks()
    posted = _process_postprocess_waiting_tasks()
    trained = _process_train_submissions()
    return f"md={md_done} prepare={prepared} infer={inferred} postprocess={posted} train={trained}"


@celery_app.task
def cleanup_hot_infer_services_task() -> str:
    """Reap stale or unhealthy hot inference services."""
    result = hot_infer_manager.reclaim_idle_services(
        idle_ttl_sec=float(CONFIG.hot_infer.get("idle_ttl_sec", 1800.0)),
        max_startup_age_sec=float(CONFIG.hot_infer.get("max_startup_age_sec", CONFIG.hot_infer.get("startup_timeout", 300.0))),
        keep_warm_service_keys=_queued_hot_infer_service_keys(),
    )
    reclaimed = list(result.get("reclaimed") or [])
    if reclaimed:
        logger.info("hot infer cleanup reclaimed %d service(s)", len(reclaimed))
    return f"scanned={int(result.get('scanned', 0))} reclaimed={len(reclaimed)}"


@celery_app.task
def cleanup_stale_locks_and_counters() -> str:
    """Clear stale locks/counters that can survive worker crashes."""
    active_task_ids = set(redis_client.hkeys(QUEUE_PENDING))
    active_task_ids.update(redis_client.hkeys(QUEUE_MD_WAITING))
    active_task_ids.update(redis_client.hkeys(QUEUE_PREPARE_WAITING))
    active_task_ids.update(redis_client.hkeys(QUEUE_INFER_WAITING))
    active_task_ids.update(redis_client.hkeys(QUEUE_POST_WAITING))

    cleaned_locks = 0
    for pattern in (f"{LOCK_PREFIX_MD}*", f"{LOCK_PREFIX_PREPARE}*", f"{LOCK_PREFIX_INFER}*", f"{LOCK_PREFIX_POST}*"):
        for key in redis_client.scan_iter(match=pattern):
            task_id = str(key).split(":")[-1]
            if task_id not in active_task_ids:
                redis_client.delete(key)
                cleaned_locks += 1

    counts = _rebuild_running_counters_from_queues()
    infer_count = counts["infer"]
    return f"cleaned_locks={cleaned_locks} infer_count={infer_count}"


@celery_app.task
def recover_stuck_tasks() -> str:
    """Rebuild queue state from snapshots and release stale processing locks."""
    restored = _recover_task_snapshots()
    threshold = float(CONFIG.workflow.get("stuck_task_threshold", 3600))
    recovered = 0
    queues = [
        (QUEUE_MD_WAITING, LOCK_PREFIX_MD),
        (QUEUE_PREPARE_WAITING, LOCK_PREFIX_PREPARE),
        (QUEUE_INFER_WAITING, LOCK_PREFIX_INFER),
        (QUEUE_POST_WAITING, LOCK_PREFIX_POST),
    ]
    for queue_name, lock_prefix in queues:
        for task_id, data in _load_queue_payloads(queue_name).items():
            lock_key = f"{lock_prefix}{task_id}"
            if not redis_client.exists(lock_key):
                continue
            last_update = max((entry.get("timestamp", 0.0) for entry in data.get("status_log", [])), default=data.get("created_at", 0.0))
            if (time.time() - float(last_update)) <= threshold:
                continue
            redis_client.delete(lock_key)
            data.setdefault("status_log", []).append(
                {
                    "timestamp": time.time(),
                    "status": "lock_recovered",
                    "message": f"released stale processing lock for queue={queue_name}",
                }
            )
            data["updated_at"] = time.time()
            _store_task(queue_name, task_id, data)
            recovered += 1
    return f"restored={restored} recovered={recovered}"


@celery_app.task
def cleanup_completed_task_files() -> str:
    """Optionally prune large temporary files from completed workflows."""
    suffixes = tuple(str(item) for item in CONFIG.workflow.get("cleanup_suffixes", []))
    removed = 0
    for task_id, data in _load_queue_payloads(QUEUE_COMPLETED).items():
        workdir_raw = data.get("workdir")
        if not workdir_raw:
            continue
        workdir = Path(str(workdir_raw))
        if not workdir.exists():
            continue
        for path in workdir.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix in suffixes:
                path.unlink(missing_ok=True)
                removed += 1
        data.setdefault("status_log", []).append(
            {
                "timestamp": time.time(),
                "status": "cleanup_completed",
                "message": f"removed temporary files with suffixes={suffixes}",
            }
        )
        _store_task(QUEUE_COMPLETED, task_id, data)
    return f"removed={removed}"
def task_status(task_id: str) -> dict[str, Any] | None:
    for queue_name in (
        QUEUE_PENDING,
        QUEUE_MD_WAITING,
        QUEUE_PREPARE_WAITING,
        QUEUE_INFER_WAITING,
        QUEUE_POST_WAITING,
        QUEUE_INTERRUPTED,
        QUEUE_COMPLETED,
    ):
        raw = redis_client.hget(queue_name, task_id)
        if raw:
            data = json.loads(raw)
            return {"queue": queue_name, "details": data}
    if _recover_task_snapshots() > 0:
        for queue_name in (
            QUEUE_PENDING,
            QUEUE_MD_WAITING,
            QUEUE_PREPARE_WAITING,
            QUEUE_INFER_WAITING,
            QUEUE_POST_WAITING,
            QUEUE_INTERRUPTED,
            QUEUE_COMPLETED,
        ):
            raw = redis_client.hget(queue_name, task_id)
            if raw:
                data = json.loads(raw)
                return {"queue": queue_name, "details": data}
    return None


def _interrupt_target(queue_name: str, data: dict[str, Any]) -> tuple[str, str, str, str]:
    if queue_name == QUEUE_MD_WAITING:
        return ("md", QUEUE_MD_WAITING, "queued_for_md", "1/4: md")
    if queue_name == QUEUE_PREPARE_WAITING:
        return ("prepare", QUEUE_PREPARE_WAITING, "queued_for_prepare", "1/4: prepare")
    if queue_name == QUEUE_INFER_WAITING:
        return ("infer", QUEUE_INFER_WAITING, "queued_for_infer", "2/4: infer")
    if queue_name == QUEUE_POST_WAITING:
        return ("postprocess", QUEUE_POST_WAITING, "queued_for_postprocess", "3/4: postprocess")
    resume_queue = QUEUE_MD_WAITING if _needs_md(dict(data.get("workflow_params") or {})) else QUEUE_PREPARE_WAITING
    resume_status = "queued_for_md" if resume_queue == QUEUE_MD_WAITING else "queued_for_prepare"
    stage_name = "1/4: md" if resume_queue == QUEUE_MD_WAITING else "1/4: prepare"
    stage = "md" if resume_queue == QUEUE_MD_WAITING else "prepare"
    return (stage, resume_queue, resume_status, stage_name)


def _delete_task_locks(task_id: str) -> None:
    for prefix in (LOCK_PREFIX_MD, LOCK_PREFIX_PREPARE, LOCK_PREFIX_INFER, LOCK_PREFIX_POST):
        redis_client.delete(f"{prefix}{task_id}")


def _hot_infer_service_key_from_data(data: dict[str, Any], *, queue_name: str | None = None) -> str | None:
    service = data.get("hot_infer_service")
    if isinstance(service, dict) and service.get("service_key"):
        return str(service["service_key"])
    workflow_params = data.get("workflow_params")
    if not isinstance(workflow_params, dict):
        return None
    if queue_name is not None and not _task_still_needs_hot_infer(queue_name, data):
        return None
    return _planned_hot_infer_service_key(workflow_params)


def _attached_hot_infer_service_key(data: dict[str, Any]) -> str | None:
    service = data.get("hot_infer_service")
    if isinstance(service, dict) and service.get("service_key"):
        return str(service["service_key"])
    workflow_params = data.get("workflow_params")
    if not isinstance(workflow_params, dict) or not _should_use_hot_infer(workflow_params):
        return None
    return _planned_hot_infer_service_key(workflow_params)


def _active_hot_infer_reference_tasks(service_key: str, *, exclude_task_id: str | None = None) -> list[tuple[str, str, dict[str, Any]]]:
    refs: list[tuple[str, str, dict[str, Any]]] = []
    if not service_key:
        return refs
    for queue_name in (QUEUE_PENDING, QUEUE_MD_WAITING, QUEUE_PREPARE_WAITING, QUEUE_INFER_WAITING):
        for task_id, data in _load_queue_payloads(queue_name).items():
            if exclude_task_id and task_id == exclude_task_id:
                continue
            if _queued_hot_infer_service_key(queue_name, data) != service_key:
                continue
            refs.append((queue_name, task_id, data))
    return refs


def _reset_peer_hot_infer_tasks(service_key: str, *, exclude_task_id: str, reason: str) -> list[str]:
    reset_task_ids: list[str] = []
    for queue_name, task_id, data in _active_hot_infer_reference_tasks(service_key, exclude_task_id=exclude_task_id):
        data["hot_infer_service"] = None
        if queue_name == QUEUE_INFER_WAITING:
            data.pop("infer_job_id", None)
            data.pop("infer_job_backend", None)
            if isinstance(data.get("stage_jobs"), dict):
                data["stage_jobs"].pop("infer", None)
            data.get("results", {}).pop("infer", None)
            data["status"] = "queued_for_infer"
        data["updated_at"] = time.time()
        data.setdefault("status_log", []).append(
            {
                "timestamp": time.time(),
                "status": "infer_service_reset",
                "message": reason,
            }
        )
        _store_task(queue_name, task_id, data)
        reset_task_ids.append(task_id)
    return reset_task_ids


def _prewarm_replacement_hot_infer_service(service_key: str, *, exclude_task_id: str) -> str | None:
    for _queue_name, task_id, data in _active_hot_infer_reference_tasks(service_key, exclude_task_id=exclude_task_id):
        workflow_params = data.get("workflow_params")
        if not isinstance(workflow_params, dict):
            continue
        try:
            prewarm_hot_infer_service_task.delay(task_id=task_id, workflow_params=workflow_params)
        except Exception:
            return None
        return task_id
    return None


def _release_hot_infer_if_unused(
    queue_name: str,
    task_id: str,
    data: dict[str, Any],
    *,
    status: str,
    reason: str,
) -> dict[str, Any] | None:
    del queue_name
    service_key = _attached_hot_infer_service_key(data)
    if not service_key:
        return None
    if _active_hot_infer_reference_tasks(service_key, exclude_task_id=task_id):
        return None
    service = data.get("hot_infer_service")
    if not isinstance(service, dict) or not (service.get("service_id") or service.get("slurm_job_id")):
        return None
    try:
        return hot_infer_manager.cancel_service(service, status=status, reason=reason)
    except Exception:
        return None


def _clear_stage_submission_fields(data: dict[str, Any], *, stage: str) -> None:
    data.pop(f"{stage}_job_id", None)
    data.get("results", {}).pop(stage, None)
    if stage == "infer":
        data.pop("infer_job_backend", None)


def _interrupt_stage_job(job_id: str, *, reason: str) -> dict[str, Any] | None:
    if not job_id:
        return None
    try:
        return stage_job_manager.cancel_job(job_id, status="interrupted", reason=reason)
    except KeyError:
        return None


def _interrupt_hot_infer_usage(task_id: str, queue_name: str, data: dict[str, Any], *, reason: str) -> dict[str, Any]:
    details: dict[str, Any] = {
        "interrupted_predict": False,
        "cancelled_service": False,
        "peer_tasks_reset": [],
        "replacement_prewarm_task_id": None,
        "deferred": False,
    }
    service = data.get("hot_infer_service")
    if not isinstance(service, dict):
        return details

    service_key = _hot_infer_service_key_from_data(data, queue_name=queue_name) or str(service.get("service_key") or "")
    infer_job_id = str(data.get("infer_job_id") or "")
    peer_refs = _active_hot_infer_reference_tasks(service_key, exclude_task_id=task_id) if service_key else []
    if infer_job_id:
        try:
            payload = hot_infer_manager.cancel_predict(service, infer_job_id, reason=reason)
        except Exception:
            payload = {"interrupted": False}
        if payload.get("interrupted"):
            details["interrupted_predict"] = True
            data["hot_infer_service"] = _task_hot_infer_service_snapshot(payload.get("service") or service)
            return details

        if peer_refs:
            details["deferred"] = True
            details["peer_tasks_active"] = [task_id for _queue_name, task_id, _data in peer_refs]
            data["hot_infer_service"] = _task_hot_infer_service_snapshot(payload.get("service") or service)
            return details

        cancelled = hot_infer_manager.cancel_service(service, status="interrupted", reason=reason)
        details["cancelled_service"] = True
        data["hot_infer_service"] = None
        if service_key:
            details["peer_tasks_reset"] = _reset_peer_hot_infer_tasks(
                service_key,
                exclude_task_id=task_id,
                reason="hot infer service restarted after peer workflow interrupt",
            )
            if _active_hot_infer_reference_tasks(service_key, exclude_task_id=task_id):
                details["replacement_prewarm_task_id"] = _prewarm_replacement_hot_infer_service(
                    service_key,
                    exclude_task_id=task_id,
                )
        return details

    if not _active_hot_infer_reference_tasks(service_key, exclude_task_id=task_id):
        hot_infer_manager.cancel_service(service, status="interrupted", reason=reason)
        details["cancelled_service"] = True
        data["hot_infer_service"] = None
    return details


def _set_interrupt_metadata(
    data: dict[str, Any],
    *,
    stage_name: str,
    reason: str,
    resume_queue: str,
    resume_status: str,
    pending_terminal_stage: bool = False,
    previous_status: str | None = None,
) -> None:
    interrupt = dict(data.get("interrupt") or {})
    interrupt.update(
        {
            "resume_queue": resume_queue,
            "resume_status": resume_status,
            "stage_name": stage_name,
            "reason": reason,
            "interrupted_at": time.time(),
        }
    )
    if pending_terminal_stage:
        interrupt["pending_terminal_stage"] = True
    else:
        interrupt.pop("pending_terminal_stage", None)
    if previous_status:
        interrupt["previous_status"] = previous_status
    else:
        interrupt.pop("previous_status", None)
    data["interrupt"] = interrupt


def _mark_task_interrupt_pending(
    task_id: str,
    *,
    queue_name: str,
    data: dict[str, Any],
    stage_name: str,
    reason: str,
    resume_queue: str,
    resume_status: str,
) -> None:
    previous_status = str(data.get("status") or "")
    data["status"] = "interrupted"
    data["updated_at"] = time.time()
    _set_interrupt_metadata(
        data,
        stage_name=stage_name,
        reason=reason,
        resume_queue=resume_queue,
        resume_status=resume_status,
        pending_terminal_stage=True,
        previous_status=previous_status,
    )
    data.setdefault("status_log", []).append(
        {
            "timestamp": time.time(),
            "status": "interrupted",
            "message": f"{reason}; waiting for current infer step to reach a terminal state without tearing down the shared hot model",
            "stage_name": stage_name,
        }
    )
    _write_interrupted_file(Path(data["workdir"]), stage_name=stage_name, details=reason)
    _store_task(queue_name, task_id, data)


def _mark_task_interrupted(
    task_id: str,
    *,
    from_queue: str,
    data: dict[str, Any],
    stage_name: str,
    reason: str,
    resume_queue: str,
    resume_status: str,
) -> None:
    data["status"] = "interrupted"
    data["updated_at"] = time.time()
    _set_interrupt_metadata(
        data,
        stage_name=stage_name,
        reason=reason,
        resume_queue=resume_queue,
        resume_status=resume_status,
    )
    data.setdefault("status_log", []).append(
        {
            "timestamp": time.time(),
            "status": "interrupted",
            "message": reason,
            "stage_name": stage_name,
        }
    )
    _write_interrupted_file(Path(data["workdir"]), stage_name=stage_name, details=reason)
    _move_task(task_id, from_queue, QUEUE_INTERRUPTED, data)


def interrupt_workflow(task_id: str, *, reason: str = "interrupted by hambench stop") -> dict[str, Any]:
    """Interrupt one workflow regardless of which queue or stage currently owns it."""
    current = task_status(task_id)
    if current is None:
        return {"task_id": task_id, "status": "missing"}

    queue_name = str(current.get("queue") or "")
    data = dict(current.get("details") or {})
    current_status = str(data.get("status", "")).strip().lower()
    if queue_name == QUEUE_INTERRUPTED or current_status == "interrupted":
        return {"task_id": task_id, "status": "already_interrupted", "queue": queue_name}
    if queue_name == QUEUE_COMPLETED and current_status in {"completed", "failed"}:
        return {"task_id": task_id, "status": "terminal", "queue": queue_name}

    _delete_task_locks(task_id)
    stage, resume_queue, resume_status, stage_name = _interrupt_target(queue_name, data)
    deferred_interrupt = False

    if stage == "md":
        job_id = str(data.get("md_job_id") or "")
        interrupted_job = _interrupt_stage_job(job_id, reason=reason)
        if interrupted_job is not None:
            _update_stage_job_snapshot(data, stage="md", job=interrupted_job)
        _unregister_running_job(RUNNING_MD_JOBS, job_id)
        _clear_stage_submission_fields(data, stage="md")
    elif stage == "prepare":
        job_id = str(data.get("prepare_job_id") or "")
        interrupted_job = _interrupt_stage_job(job_id, reason=reason)
        if interrupted_job is not None:
            _update_stage_job_snapshot(data, stage="prepare", job=interrupted_job)
        _unregister_running_job(RUNNING_PREPARE_JOBS, job_id)
        _clear_stage_submission_fields(data, stage="prepare")
    elif stage == "infer":
        backend = str(data.get("infer_job_backend", "stage_job")).strip().lower()
        job_id = str(data.get("infer_job_id") or "")
        if backend == "hot_infer":
            interrupt_meta = _interrupt_hot_infer_usage(task_id, queue_name, data, reason=reason)
            data.setdefault("interrupt", {})["hot_infer"] = interrupt_meta
            deferred_interrupt = bool(interrupt_meta.get("deferred"))
        else:
            interrupted_job = _interrupt_stage_job(job_id, reason=reason)
            if interrupted_job is not None:
                _update_stage_job_snapshot(data, stage="infer", job=interrupted_job)
        if not deferred_interrupt:
            _unregister_running_job(RUNNING_INFER_JOBS, job_id)
            _clear_stage_submission_fields(data, stage="infer")
    elif stage == "postprocess":
        job_id = str(data.get("postprocess_job_id") or "")
        interrupted_job = _interrupt_stage_job(job_id, reason=reason)
        if interrupted_job is not None:
            _update_stage_job_snapshot(data, stage="postprocess", job=interrupted_job)
        _unregister_running_job(RUNNING_POSTPROCESS_JOBS, job_id)
        _clear_stage_submission_fields(data, stage="postprocess")

    if deferred_interrupt:
        _mark_task_interrupt_pending(
            task_id,
            queue_name=queue_name,
            data=data,
            stage_name=stage_name,
            reason=reason,
            resume_queue=resume_queue,
            resume_status=resume_status,
        )
        return {
            "task_id": task_id,
            "status": "interrupted",
            "resume_queue": resume_queue,
            "queue": queue_name,
            "deferred": True,
        }

    _mark_task_interrupted(
        task_id,
        from_queue=queue_name,
        data=data,
        stage_name=stage_name,
        reason=reason,
        resume_queue=resume_queue,
        resume_status=resume_status,
    )
    _release_hot_infer_if_unused(
        queue_name,
        task_id,
        data,
        status="interrupted",
        reason=reason,
    )
    return {
        "task_id": task_id,
        "status": "interrupted",
        "resume_queue": resume_queue,
        "queue": QUEUE_INTERRUPTED,
    }


def resume_workflow(task_id: str) -> dict[str, Any]:
    """Resume a previously interrupted workflow from its recorded resume point."""
    current = task_status(task_id)
    if current is None:
        return {"task_id": task_id, "status": "missing"}

    queue_name = str(current.get("queue") or "")
    data = dict(current.get("details") or {})
    if queue_name != QUEUE_INTERRUPTED and str(data.get("status", "")).strip().lower() != "interrupted":
        return {"task_id": task_id, "status": "not_interrupted", "queue": queue_name}

    interrupt = dict(data.get("interrupt") or {})
    if queue_name != QUEUE_INTERRUPTED and bool(interrupt.get("pending_terminal_stage")):
        previous_status = str(interrupt.get("previous_status") or "submitted_to_infer")
        data["status"] = previous_status
        data["updated_at"] = time.time()
        data.pop("interrupt", None)
        data.setdefault("status_log", []).append(
            {
                "timestamp": time.time(),
                "status": "resumed",
                "message": "cancelled deferred interrupt request; current infer stage keeps running",
            }
        )
        interrupted_path = _status_file(Path(str(data["workdir"])), "INTERRUPTED.json")
        if interrupted_path.exists():
            interrupted_path.unlink()
        _store_task(queue_name, task_id, data)
        return {
            "task_id": task_id,
            "status": "resumed",
            "queue": queue_name,
        }

    resume_queue = str(interrupt.get("resume_queue") or "")
    resume_status = str(interrupt.get("resume_status") or "")
    stage_name = str(interrupt.get("stage_name") or "workflow")
    if not resume_queue or not resume_status:
        _stage, resume_queue, resume_status, stage_name = _interrupt_target(
            QUEUE_MD_WAITING if _needs_md(dict(data.get("workflow_params") or {})) else QUEUE_PREPARE_WAITING,
            data,
        )
        del _stage

    data["status"] = resume_status
    data["updated_at"] = time.time()
    data.pop("interrupt", None)
    data.setdefault("status_log", []).append(
        {
            "timestamp": time.time(),
            "status": "resumed",
            "message": f"workflow resumed into {stage_name}",
        }
    )
    interrupted_path = _status_file(Path(str(data["workdir"])), "INTERRUPTED.json")
    if interrupted_path.exists():
        interrupted_path.unlink()
    moved = _move_task(task_id, QUEUE_INTERRUPTED, resume_queue, data)
    return {
        "task_id": task_id,
        "status": "resumed" if moved else "resume_failed",
        "queue": resume_queue,
    }


def _dispatch_stage(
    *,
    source_queue: str,
    target_queue: str,
    stage: str,
    lock_prefix: str,
    running_set_key: str,
    submit_fn: Any,
    move_after_submit: bool,
) -> str:
    """Generic dispatcher used by md/prepare/infer/postprocess periodic tasks."""
    queue_items = _load_queue_payloads(source_queue)
    if not queue_items:
        return f"{stage}: idle"

    candidates: list[tuple[str, dict[str, Any], float]] = []
    for task_id, data in queue_items.items():
        if str(data.get("status", "")).strip().lower() == "interrupted":
            continue
        if data.get(f"{stage}_job_id"):
            continue
        candidates.append((task_id, data, float(data.get("created_at", 0.0))))
    selected = heapq.nsmallest(len(candidates), candidates, key=lambda item: item[2])

    processed = 0
    resource_blocked = 0
    for task_id, data, _created in selected:
        lock_key = f"{lock_prefix}{task_id}"
        if not redis_client.set(lock_key, "1", nx=True, ex=600):
            continue
        try:
            if not redis_client.hexists(source_queue, task_id):
                continue
            try:
                submitted = bool(submit_fn(task_id, data, source_queue, target_queue, running_set_key, move_after_submit))
                if submitted:
                    processed += 1
            except InsufficientSlurmResourcesError:
                resource_blocked += 1
            except Exception as exc:
                logger.error("dispatch %s failed for task=%s: %s", stage, task_id, exc)
                _mark_task_failed(
                    task_id,
                    queue_name=source_queue,
                    data=data,
                    stage_name=f"dispatch:{stage}",
                    error=f"{exc}\n{traceback.format_exc()}",
                )
        finally:
            redis_client.delete(lock_key)
    if processed <= 0 and resource_blocked > 0:
        return f"{stage}: resource_blocked={resource_blocked}"
    if resource_blocked > 0:
        return f"{stage}: submitted={processed} resource_blocked={resource_blocked}"
    return f"{stage}: submitted={processed}"


def _submit_md_job(
    task_id: str,
    data: dict[str, Any],
    source_queue: str,
    target_queue: str,
    running_set_key: str,
    move_after_submit: bool,
) -> bool:
    """Submit one MD stage job and update the workflow snapshot accordingly."""
    if _consume_shared_md_result(task_id, data=data, source_queue=source_queue):
        return True

    group_lock_key = _md_group_lock_key(data)
    if not redis_client.set(group_lock_key, task_id, nx=True, ex=86400):
        previous_status = str(data.get("status", "")).strip().lower()
        data["status"] = "waiting_for_shared_md"
        data["updated_at"] = time.time()
        if previous_status != "waiting_for_shared_md":
            data.setdefault("status_log", []).append(
                {
                    "timestamp": time.time(),
                    "status": "waiting_for_shared_md",
                    "message": "waiting for shared md trajectory at the same temperature",
                }
            )
        _store_task(source_queue, task_id, data)
        return False

    payload = _build_md_payload(data)
    slurm_options = _resolve_stage_execution(data["workflow_params"], stage="md", ncpus_hint=_md_ncpus(data["workflow_params"]))
    try:
        record = stage_job_manager.submit_job(
            job_type="md",
            payload=payload,
            slurm_options=slurm_options,
        )
    except Exception:
        redis_client.delete(group_lock_key)
        raise
    _update_stage_job_snapshot(data, stage="md", job=record, slurm_options=slurm_options)
    data["md_job_id"] = record["job_id"]
    data["md_group_lock_key"] = group_lock_key
    data["status"] = "submitted_to_md"
    data["updated_at"] = time.time()
    data.setdefault("status_log", []).append(
        {
            "timestamp": time.time(),
            "status": "submitted_to_md",
            "message": "md job submitted via slurm",
            "job_id": record["job_id"],
        }
    )
    _register_running_job(running_set_key, record["job_id"])
    _store_task(source_queue, task_id, data)
    return True


def _submit_prepare_job(
    task_id: str,
    data: dict[str, Any],
    source_queue: str,
    target_queue: str,
    running_set_key: str,
    move_after_submit: bool,
) -> bool:
    """Submit one prepare stage job and update the workflow snapshot accordingly."""
    payload = _build_prepare_payload(data)
    slurm_options = _resolve_stage_execution(data["workflow_params"], stage="prepare", ncpus_hint=_prepare_ncpus(payload))
    record = stage_job_manager.submit_job(
        job_type="prepare",
        payload=payload,
        slurm_options=slurm_options,
    )
    _update_stage_job_snapshot(data, stage="prepare", job=record, slurm_options=slurm_options)
    data["prepare_job_id"] = record["job_id"]
    data["status"] = "submitted_to_prepare"
    data["updated_at"] = time.time()
    data.setdefault("status_log", []).append(
        {
            "timestamp": time.time(),
            "status": "submitted_to_prepare",
            "message": "prepare job submitted via slurm",
            "job_id": record["job_id"],
        }
    )
    if _should_use_hot_infer(data["workflow_params"]):
        prewarm_hot_infer_service_task.delay(task_id=task_id, workflow_params=data["workflow_params"])
        data.setdefault("status_log", []).append(
            {
                "timestamp": time.time(),
                "status": "infer_service_prewarm_scheduled",
                "message": "gpu hot infer prewarm scheduled in background",
            }
        )
    _register_running_job(running_set_key, record["job_id"])
    if move_after_submit:
        if not _move_task(task_id, source_queue, target_queue, data):
            _unregister_running_job(running_set_key, record["job_id"])
            raise RuntimeError(f"failed to move task {task_id} into {target_queue}")
    else:
        _store_task(source_queue, task_id, data)
    return True


def _submit_infer_job(
    task_id: str,
    data: dict[str, Any],
    source_queue: str,
    target_queue: str,
    running_set_key: str,
    move_after_submit: bool,
) -> bool:
    """Submit one infer stage job or attach the task to a hot infer service."""
    payload = _build_infer_payload(data)
    slurm_options = _resolve_stage_execution(data["workflow_params"], stage="infer", ncpus_hint=_infer_ncpus(data["workflow_params"]))
    if _should_use_hot_infer(data["workflow_params"]):
        try:
            service = _ensure_hot_infer_service(
                data["workflow_params"],
                existing=data.get("hot_infer_service"),
                wait_ready=False,
            )
            data["hot_infer_service"] = _task_hot_infer_service_snapshot(service)
            if not _hot_infer_service_ready(service):
                _update_hot_infer_stage_snapshot(
                    data,
                    service=service,
                    job_id=str(data.get("infer_job_id") or ""),
                    state=str(service.get("status", "submitted")),
                    slurm_options=slurm_options,
                )
                previous_status = str(data.get("status", "")).strip().lower()
                data["status"] = "waiting_for_infer_service"
                data["updated_at"] = time.time()
                if previous_status != "waiting_for_infer_service":
                    data.setdefault("status_log", []).append(
                        {
                            "timestamp": time.time(),
                            "status": "waiting_for_infer_service",
                            "message": "prepare completed; waiting for gpu hot infer service ready",
                            "service_id": service.get("service_id"),
                        }
                    )
                _store_task(source_queue, task_id, data)
                return False
            submission = hot_infer_manager.submit_predict(service, payload)
            data["hot_infer_service"] = _task_hot_infer_service_snapshot(submission["service"])
            data["infer_job_id"] = submission["job_id"]
            data["infer_job_backend"] = "hot_infer"
            data["status"] = "submitted_to_infer"
            data["updated_at"] = time.time()
            data.setdefault("status_log", []).append(
                {
                    "timestamp": time.time(),
                    "status": "submitted_to_infer",
                    "message": "infer job submitted to hot gpu infer service",
                    "job_id": submission["job_id"],
                    "service_id": submission["service"].get("service_id"),
                }
            )
            _update_hot_infer_stage_snapshot(
                data,
                service=submission["service"],
                job_id=submission["job_id"],
                state=submission["state"],
                slurm_options=slurm_options,
            )
            _register_running_job(running_set_key, submission["job_id"])
            _store_task(source_queue, task_id, data)
            return True
        except Exception as exc:
            if isinstance(exc, InsufficientSlurmResourcesError):
                _store_task(source_queue, task_id, data)
                return False
            data.setdefault("warnings", []).append(
                {
                    "stage": "infer",
                    "code": "hot_infer_fallback",
                    "message": str(exc),
                }
            )
            data.setdefault("status_log", []).append(
                {
                    "timestamp": time.time(),
                    "status": "hot_infer_fallback",
                    "message": f"fall back to cold infer job: {exc}",
                }
            )
    record = stage_job_manager.submit_job(
        job_type="infer",
        payload=payload,
        slurm_options=slurm_options,
    )
    _update_stage_job_snapshot(data, stage="infer", job=record, slurm_options=slurm_options)
    data["infer_job_id"] = record["job_id"]
    data["infer_job_backend"] = "stage_job"
    data["status"] = "submitted_to_infer"
    data["updated_at"] = time.time()
    data.setdefault("status_log", []).append(
        {
            "timestamp": time.time(),
            "status": "submitted_to_infer",
            "message": "infer job submitted via slurm",
            "job_id": record["job_id"],
        }
    )
    _register_running_job(running_set_key, record["job_id"])
    _store_task(source_queue, task_id, data)
    return True


def _submit_postprocess_job(
    task_id: str,
    data: dict[str, Any],
    source_queue: str,
    target_queue: str,
    running_set_key: str,
    move_after_submit: bool,
) -> bool:
    """Submit one postprocess stage job and update the workflow snapshot."""
    payload = _build_postprocess_payload(data)
    slurm_options = _resolve_stage_execution(data["workflow_params"], stage="postprocess", ncpus_hint=_postprocess_ncpus(data["workflow_params"]))
    record = stage_job_manager.submit_job(
        job_type="postprocess",
        payload=payload,
        slurm_options=slurm_options,
    )
    _update_stage_job_snapshot(data, stage="postprocess", job=record, slurm_options=slurm_options)
    data["postprocess_job_id"] = record["job_id"]
    data["status"] = "submitted_to_postprocess"
    data["updated_at"] = time.time()
    data.setdefault("status_log", []).append(
        {
            "timestamp": time.time(),
            "status": "submitted_to_postprocess",
            "message": "postprocess job submitted via slurm",
            "job_id": record["job_id"],
        }
    )
    _register_running_job(running_set_key, record["job_id"])
    _store_task(source_queue, task_id, data)
    return True


def _process_prepare_waiting_tasks() -> int:
    """Poll submitted prepare jobs and advance successful workflows to infer."""
    processed = 0
    for task_id, data in _load_queue_payloads(QUEUE_PREPARE_WAITING).items():
        job_id = data.get("prepare_job_id")
        if not job_id:
            continue
        state = _stage_job_state(job_id)
        if state not in TERMINAL_JOB_STATES:
            continue
        _unregister_running_job(RUNNING_PREPARE_JOBS, job_id)
        if state == "interrupted":
            _refresh_stage_job_snapshot(data, stage="prepare", job_id=job_id)
            _clear_stage_submission_fields(data, stage="prepare")
            _mark_task_interrupted(
                task_id,
                from_queue=QUEUE_PREPARE_WAITING,
                data=data,
                stage_name="1/4: prepare",
                reason=_stage_job_error(job_id),
                resume_queue=QUEUE_PREPARE_WAITING,
                resume_status="queued_for_prepare",
            )
            _release_hot_infer_if_unused(
                QUEUE_PREPARE_WAITING,
                task_id,
                data,
                status="interrupted",
                reason="interrupted during prepare",
            )
            processed += 1
            continue
        if state == "failed":
            _refresh_stage_job_snapshot(data, stage="prepare", job_id=job_id)
            _mark_task_failed(task_id, queue_name=QUEUE_PREPARE_WAITING, data=data, stage_name="1/4: prepare", error=_stage_job_error(job_id))
            processed += 1
            continue
        result = stage_job_manager.get_result(job_id) or {}
        _refresh_stage_job_snapshot(data, stage="prepare", job_id=job_id)
        payload = dict(result.get("result") or {})
        data["results"]["prepare"] = payload
        data["artifacts"].update(dict(payload.get("artifacts") or {}))
        data["status"] = "prepare_completed"
        data["updated_at"] = time.time()
        data.setdefault("status_log", []).append(
            {
                "timestamp": time.time(),
                "status": "prepare_completed",
                "message": f"prepare stage completed: job_id={job_id}",
            }
        )
        if _workflow_mode(data) == "train":
            _mark_task_success(
                task_id,
                from_queue=QUEUE_PREPARE_WAITING,
                data=data,
                final_message="prepare completed; waiting for submission-level train",
            )
        elif not _move_task(task_id, QUEUE_PREPARE_WAITING, QUEUE_INFER_WAITING, data):
            _mark_task_failed(
                task_id,
                queue_name=QUEUE_PREPARE_WAITING,
                data=data,
                stage_name="1/4: prepare",
                error="failed to move task to infer queue after prepare success",
            )
        processed += 1
    return processed


def _process_md_waiting_tasks() -> int:
    """Poll submitted MD jobs and advance successful workflows to prepare."""
    processed = 0
    for task_id, data in _load_queue_payloads(QUEUE_MD_WAITING).items():
        job_id = data.get("md_job_id")
        if not job_id:
            if _consume_shared_md_result(task_id, data=data, source_queue=QUEUE_MD_WAITING):
                processed += 1
            continue
        state = _stage_job_state(job_id)
        if state not in TERMINAL_JOB_STATES:
            continue
        _unregister_running_job(RUNNING_MD_JOBS, job_id)
        _release_md_group_claim(data)
        if state == "interrupted":
            _refresh_stage_job_snapshot(data, stage="md", job_id=job_id)
            _clear_stage_submission_fields(data, stage="md")
            _mark_task_interrupted(
                task_id,
                from_queue=QUEUE_MD_WAITING,
                data=data,
                stage_name="1/4: md",
                reason=_stage_job_error(job_id),
                resume_queue=QUEUE_MD_WAITING,
                resume_status="queued_for_md",
            )
            _release_hot_infer_if_unused(
                QUEUE_MD_WAITING,
                task_id,
                data,
                status="interrupted",
                reason="interrupted during md",
            )
            processed += 1
            continue
        if state == "failed":
            _refresh_stage_job_snapshot(data, stage="md", job_id=job_id)
            _mark_task_failed(task_id, queue_name=QUEUE_MD_WAITING, data=data, stage_name="1/4: md", error=_stage_job_error(job_id))
            processed += 1
            continue
        result = stage_job_manager.get_result(job_id) or {}
        _refresh_stage_job_snapshot(data, stage="md", job_id=job_id)
        payload = dict(result.get("result") or {})
        data["results"]["md"] = payload
        data["artifacts"].update(dict(payload.get("artifacts") or {}))
        data["status"] = "md_completed"
        data["updated_at"] = time.time()
        data.setdefault("status_log", []).append(
            {
                "timestamp": time.time(),
                "status": "md_completed",
                "message": f"md stage completed: job_id={job_id}",
            }
        )
        if not _move_task(task_id, QUEUE_MD_WAITING, QUEUE_PREPARE_WAITING, data):
            _mark_task_failed(
                task_id,
                queue_name=QUEUE_MD_WAITING,
                data=data,
                stage_name="1/4: md",
                error="failed to move task to prepare queue after md success",
            )
        processed += 1
    return processed


def _process_infer_waiting_tasks() -> int:
    """Poll infer jobs or hot infer requests and advance them to postprocess."""
    processed = 0
    for task_id, data in _load_queue_payloads(QUEUE_INFER_WAITING).items():
        job_id = data.get("infer_job_id")
        if not job_id:
            continue
        infer_status = _get_infer_job_status(data)
        state = str(infer_status.get("state", "unknown")).strip().lower()
        if state not in TERMINAL_JOB_STATES:
            continue
        _unregister_running_job(RUNNING_INFER_JOBS, job_id)
        interrupt = dict(data.get("interrupt") or {})
        if bool(interrupt.get("pending_terminal_stage")):
            _refresh_infer_stage_snapshot(data, infer_status)
            _clear_stage_submission_fields(data, stage="infer")
            _mark_task_interrupted(
                task_id,
                from_queue=QUEUE_INFER_WAITING,
                data=data,
                stage_name="2/4: infer",
                reason=str(interrupt.get("reason") or "interrupted by hambench stop"),
                resume_queue=QUEUE_INFER_WAITING,
                resume_status="queued_for_infer",
            )
            _release_hot_infer_if_unused(
                QUEUE_INFER_WAITING,
                task_id,
                data,
                status="interrupted",
                reason="deferred infer interrupt completed",
            )
            processed += 1
            continue
        if state == "interrupted":
            _refresh_infer_stage_snapshot(data, infer_status)
            _clear_stage_submission_fields(data, stage="infer")
            _mark_task_interrupted(
                task_id,
                from_queue=QUEUE_INFER_WAITING,
                data=data,
                stage_name="2/4: infer",
                reason=_infer_job_error(data, infer_status),
                resume_queue=QUEUE_INFER_WAITING,
                resume_status="queued_for_infer",
            )
            _release_hot_infer_if_unused(
                QUEUE_INFER_WAITING,
                task_id,
                data,
                status="interrupted",
                reason="interrupted during infer",
            )
            processed += 1
            continue
        if state == "failed":
            _refresh_infer_stage_snapshot(data, infer_status)
            _mark_task_failed(
                task_id,
                queue_name=QUEUE_INFER_WAITING,
                data=data,
                stage_name="2/4: infer",
                error=_infer_job_error(data, infer_status),
            )
            processed += 1
            continue

        result = dict(infer_status.get("result") or {})
        _refresh_infer_stage_snapshot(data, infer_status)
        payload = dict(result.get("result") or {})
        data["results"]["infer"] = payload
        data["artifacts"].update(dict(payload.get("artifacts") or {}))
        if payload.get("prediction_hamiltonian_path"):
            data["artifacts"]["prediction_hamiltonian"] = payload["prediction_hamiltonian_path"]
        if payload.get("graph_data_path"):
            data["artifacts"]["graph_data"] = payload["graph_data_path"]
        data["status"] = "infer_completed"
        data["updated_at"] = time.time()
        data.setdefault("status_log", []).append(
            {
                "timestamp": time.time(),
                "status": "infer_completed",
                "message": f"infer stage completed: job_id={job_id}",
            }
        )

        workflow_params = data["workflow_params"]
        hamkit_tasks = _as_task_list(
            workflow_params.get("hamkit_tasks", CONFIG.default_parameters.get("hamkit_tasks", list(DEFAULT_HAMKIT_TASKS)))
        )
        if not hamkit_tasks:
            _mark_task_success(task_id, from_queue=QUEUE_INFER_WAITING, data=data, final_message="workflow finished without postprocess")
        elif not _move_task(task_id, QUEUE_INFER_WAITING, QUEUE_POST_WAITING, data):
            _mark_task_failed(
                task_id,
                queue_name=QUEUE_INFER_WAITING,
                data=data,
                stage_name="2/4: infer",
                error="failed to move task to postprocess queue after infer success",
            )
        _release_hot_infer_if_unused(
            QUEUE_INFER_WAITING,
            task_id,
            data,
            status="reclaimed",
            reason="workflow no longer needs hot infer after infer stage",
        )
        processed += 1
    return processed


def _process_postprocess_waiting_tasks() -> int:
    """Poll postprocess jobs and finalize completed workflow cases."""
    processed = 0
    for task_id, data in _load_queue_payloads(QUEUE_POST_WAITING).items():
        job_id = data.get("postprocess_job_id")
        if not job_id:
            continue
        state = _stage_job_state(job_id)
        if state not in TERMINAL_JOB_STATES:
            continue
        _unregister_running_job(RUNNING_POSTPROCESS_JOBS, job_id)
        if state == "interrupted":
            _refresh_stage_job_snapshot(data, stage="postprocess", job_id=job_id)
            _clear_stage_submission_fields(data, stage="postprocess")
            _mark_task_interrupted(
                task_id,
                from_queue=QUEUE_POST_WAITING,
                data=data,
                stage_name="3/4: postprocess",
                reason=_stage_job_error(job_id),
                resume_queue=QUEUE_POST_WAITING,
                resume_status="queued_for_postprocess",
            )
            _release_hot_infer_if_unused(
                QUEUE_POST_WAITING,
                task_id,
                data,
                status="reclaimed",
                reason="workflow interrupted after infer completion",
            )
            processed += 1
            continue
        if state == "failed":
            _refresh_stage_job_snapshot(data, stage="postprocess", job_id=job_id)
            _mark_task_failed(
                task_id,
                queue_name=QUEUE_POST_WAITING,
                data=data,
                stage_name="3/4: postprocess",
                error=_stage_job_error(job_id),
            )
            processed += 1
            continue
        result = stage_job_manager.get_result(job_id) or {}
        _refresh_stage_job_snapshot(data, stage="postprocess", job_id=job_id)
        payload = dict(result.get("result") or {})
        data["results"]["postprocess"] = payload
        data["artifacts"].update(dict(payload.get("artifacts") or {}))
        data["status"] = "postprocess_completed"
        data["updated_at"] = time.time()
        data.setdefault("status_log", []).append(
            {
                "timestamp": time.time(),
                "status": "postprocess_completed",
                "message": f"postprocess stage completed: job_id={job_id}",
            }
        )
        _mark_task_success(task_id, from_queue=QUEUE_POST_WAITING, data=data, final_message="workflow completed")
        processed += 1
    return processed


def _mark_task_success(task_id: str, *, from_queue: str, data: dict[str, Any], final_message: str) -> None:
    data["status"] = "completed"
    data["updated_at"] = time.time()
    data.setdefault("status_log", []).append(
        {
            "timestamp": time.time(),
            "status": "completed",
            "message": final_message,
        }
    )
    _write_success_file(Path(data["workdir"]), data)
    _move_task(task_id, from_queue, QUEUE_COMPLETED, data)
    _release_hot_infer_if_unused(
        from_queue,
        task_id,
        data,
        status="reclaimed",
        reason="workflow completed and no other tasks need the hot infer model",
    )
    _handle_train_submission_after_workflow_success(task_id=task_id, data=data)


def _mark_task_failed(task_id: str, *, queue_name: str, data: dict[str, Any], stage_name: str, error: str) -> None:
    data["status"] = "failed"
    data["updated_at"] = time.time()
    data.setdefault("errors", []).append({"stage": stage_name, "message": error})
    data.setdefault("status_log", []).append(
        {
            "timestamp": time.time(),
            "status": "failed",
            "message": error,
            "stage_name": stage_name,
        }
    )
    _write_failure_file(Path(data["workdir"]), stage_name=stage_name, details=error)
    _move_task(task_id, queue_name, QUEUE_COMPLETED, data)
    _release_hot_infer_if_unused(
        queue_name,
        task_id,
        data,
        status="reclaimed",
        reason="workflow failed and no other tasks need the hot infer model",
    )
    _fail_train_submission_from_workflow(task_id=task_id, data=data, stage_name=stage_name, error=error)


def _merge_workflow_params(payload: dict[str, Any]) -> dict[str, Any]:
    merged = _normalize_keys(CONFIG.default_parameters)
    merged.update(_normalize_keys(payload))
    merged["hamkit_tasks"] = _as_task_list(merged.get("hamkit_tasks", list(DEFAULT_HAMKIT_TASKS)))
    return normalize_md_keys(merged)


def _resolve_workdir(*, task_id: str, structure_path: Path, workflow_params: dict[str, Any]) -> Path:
    raw = workflow_params.get("output_path") or workflow_params.get("output_dir")
    if raw:
        return Path(str(raw)).expanduser().resolve()
    slug = structure_path.stem or "workflow"
    return (CONFIG.state_dir / "workflows" / f"{slug}_{task_id[:8]}").resolve()


def _build_md_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Build the serialized payload consumed by the MD stage job."""
    workflow_params = dict(data["workflow_params"])
    structure_path = workflow_params.get("structure_path") or data["structure_file_path"]
    if not structure_path:
        raise ValueError("md stage requires structure_path")
    payload = dict(workflow_params)
    payload["structure_path"] = structure_path
    shared_output_dir = workflow_params.get("md_output_dir")
    if shared_output_dir:
        payload["output_dir"] = str(Path(str(shared_output_dir)).expanduser().resolve())
    else:
        payload["output_dir"] = str(Path(data["workdir"]).resolve() / "md")
    payload.setdefault("case_id", workflow_params.get("case_id") or Path(str(data["structure_file_path"])).stem)
    return payload


def _effective_structure_path(data: dict[str, Any]) -> str:
    md_result = dict(data.get("results", {}).get("md") or {})
    md_artifacts = dict(md_result.get("artifacts") or {})
    return str(
        md_artifacts.get("md_structure")
        or md_result.get("structure_path")
        or data["workflow_params"].get("structure_path")
        or data["structure_file_path"]
    )


def _md_shared_output_dir(data: dict[str, Any]) -> Path:
    workflow_params = dict(data.get("workflow_params") or {})
    raw = workflow_params.get("md_output_dir")
    if raw not in (None, ""):
        return Path(str(raw)).expanduser().resolve()
    return _case_stage_dir(data["workdir"], "md")


def _md_group_lock_key(data: dict[str, Any]) -> str:
    return f"{MD_GROUP_LOCK_PREFIX}{_md_shared_output_dir(data)}"


def _md_shared_report_path(data: dict[str, Any]) -> Path:
    return _md_shared_output_dir(data) / MD_REPORT_FILENAME


def _md_shared_failure_path(data: dict[str, Any]) -> Path:
    return _md_shared_output_dir(data) / MD_FAILURE_FILENAME


def _release_md_group_claim(data: dict[str, Any]) -> None:
    key = str(data.pop("md_group_lock_key", "") or "").strip()
    if key:
        redis_client.delete(key)


def _consume_shared_md_result(task_id: str, *, data: dict[str, Any], source_queue: str) -> bool:
    report_path = _md_shared_report_path(data)
    if report_path.exists():
        workflow_params = dict(data.get("workflow_params") or {})
        snapshot_index = int(workflow_params.get("md_snapshot_index", 0) or 0)
        case_id = str(workflow_params.get("case_id") or Path(str(data["structure_file_path"])).stem)
        try:
            payload = build_md_case_result(
                load_md_report(report_path),
                snapshot_index=snapshot_index,
                case_id=case_id,
            )
        except Exception:
            return False
        data["results"]["md"] = payload
        data["artifacts"].update(dict(payload.get("artifacts") or {}))
        data["status"] = "md_completed"
        data["updated_at"] = time.time()
        data.setdefault("status_log", []).append(
            {
                "timestamp": time.time(),
                "status": "md_completed",
                "message": f"md stage completed from shared trajectory: {report_path}",
            }
        )
        if not _move_task(task_id, source_queue, QUEUE_PREPARE_WAITING, data):
            _mark_task_failed(
                task_id,
                queue_name=source_queue,
                data=data,
                stage_name="1/4: md",
                error="failed to move task to prepare queue after shared md success",
            )
        return True

    failure_path = _md_shared_failure_path(data)
    if failure_path.exists():
        try:
            failure_payload = json.loads(failure_path.read_text(encoding="utf-8"))
        except Exception:
            failure_payload = {}
        message = str(failure_payload.get("error") or f"shared md trajectory failed: {failure_path}")
        if failure_payload.get("traceback"):
            message = f"{message}\n{failure_payload['traceback']}"
        _mark_task_failed(
            task_id,
            queue_name=source_queue,
            data=data,
            stage_name="1/4: md",
            error=message,
        )
        return True
    return False


def _build_prepare_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Build the serialized payload consumed by the prepare stage job."""
    workflow_params = dict(data["workflow_params"])
    payload = dict(workflow_params)
    structure_path = _effective_structure_path(data)
    payload.pop("graph_data_path", None)
    payload.pop("prepared_graph_data_path", None)
    payload.pop("pt_input_path", None)
    if structure_path:
        payload["structure_path"] = structure_path
    payload["output_dir"] = str(_case_stage_dir(data["workdir"], "prepare"))
    payload.setdefault("case_id", workflow_params.get("case_id") or Path(str(data["structure_file_path"])).stem)
    payload["clean_output"] = True
    if payload.get("openmx_ncpus") is None and workflow_params.get("ncpus") is not None:
        payload["openmx_ncpus"] = workflow_params.get("ncpus")
    return payload


def _build_infer_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Build the serialized payload consumed by the infer stage job."""
    workflow_params = dict(data["workflow_params"])
    prepare_result = dict(data.get("results", {}).get("prepare") or {})
    prepare_artifacts = dict(prepare_result.get("artifacts") or {})
    graph_data_path = prepare_artifacts.get("graph_data_npz") or prepare_result.get("graph_data_path")
    if not graph_data_path:
        raise ValueError("prepare stage did not produce graph_data path")
    structure_path = _effective_structure_path(data)
    if not structure_path:
        raise ValueError("infer stage requires structure_path from the original structure or md output")
    model_path = workflow_params.get("model")
    if not model_path:
        raise ValueError("workflow config missing model for infer stage")
    case_id = workflow_params.get("case_id") or Path(str(data["structure_file_path"])).stem
    return {
        "structure_path": structure_path,
        "case_id": case_id,
        "output_dir": str(_case_stage_dir(data["workdir"], "infer")),
        "graph_data_path": graph_data_path,
        "model": model_path,
        "device": infer_device(workflow_params),
        "ham_type": workflow_params.get("ham_type", CONFIG.default_parameters.get("ham_type", "openmx")),
        "units": workflow_params.get("units", {"energy": "Hartree", "length": "Bohr"}),
        "schema_version": workflow_params.get("schema_version", get_hamnet_schema_version()),
        "clean_output": True,
    }


def _build_postprocess_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Build the serialized payload consumed by the postprocess stage job."""
    workflow_params = dict(data["workflow_params"])
    prepare_result = dict(data.get("results", {}).get("prepare") or {})
    prepare_artifacts = dict(prepare_result.get("artifacts") or {})
    infer_result = dict(data.get("results", {}).get("infer") or {})
    infer_artifacts = dict(infer_result.get("artifacts") or {})
    prediction_h = infer_artifacts.get("prediction_hamiltonian") or infer_result.get("prediction_hamiltonian_path")
    graph_data = (
        infer_artifacts.get("graph_data")
        or infer_result.get("graph_data_path")
    )
    raw_graph_data = prepare_artifacts.get("graph_data_npz") or prepare_result.get("graph_data_path")
    if not prediction_h or not graph_data:
        raise ValueError("infer stage did not produce prediction_hamiltonian_path/graph_data_path")
    hamkit_tasks = _as_task_list(
        workflow_params.get("hamkit_tasks", CONFIG.default_parameters.get("hamkit_tasks", list(DEFAULT_HAMKIT_TASKS)))
    )
    payload = {
        "prediction_hamiltonian_path": prediction_h,
        "graph_data_path": graph_data,
        "structure_path": _effective_structure_path(data),
        "output_dir": str(_case_stage_dir(data["workdir"], "postprocess", "nn")),
        "tasks": hamkit_tasks,
        "ham_type": workflow_params.get("ham_type", CONFIG.default_parameters.get("ham_type", "openmx")),
        "model_id": Path(str(workflow_params.get("model") or "hamnet")).name,
        "openmx_scf_max_iter": workflow_params.get(
            "openmx_scf_max_iter",
            CONFIG.default_parameters.get("openmx_scf_max_iter", 0),
        ),
        "clean_output": True,
    }
    if raw_graph_data:
        payload["raw_graph_data_path"] = raw_graph_data
    return payload


def _build_train_payload(submission: dict[str, Any]) -> dict[str, Any]:
    """Build the serialized payload for the submission-level train job."""
    config = dict(submission.get("config") or {})
    out_root = Path(str(config["out"])).expanduser().resolve()
    graph_data_paths: list[str] = []
    for case in submission.get("cases", []):
        if not isinstance(case, dict):
            continue
        workdir = case.get("workdir")
        if workdir in (None, ""):
            continue
        graph_path = _case_stage_dir(workdir, "prepare", "graph", "graph_data.npz")
        graph_data_paths.append(str(graph_path.resolve()))
    if not graph_data_paths:
        raise ValueError("train submission has no prepared graph_data paths")

    payload: dict[str, Any] = {
        "output_dir": str((out_root / "training").resolve()),
        "graph_data_paths": graph_data_paths,
        "clean_output": True,
    }
    if config.get("model") not in (None, ""):
        payload["model"] = config["model"]
    if config.get("nao_max") not in (None, ""):
        payload["nao_max"] = int(config["nao_max"])
    return payload


def _should_use_hot_infer(workflow_params: dict[str, Any]) -> bool:
    if str(workflow_params.get("mode", "predict")).strip().lower() != "predict":
        return False
    model_path = workflow_params.get("model")
    if model_path in (None, ""):
        return False
    return stage_requested_gpus(workflow_params, stage="infer") > 0


def _queued_hot_infer_service_keys() -> set[str]:
    keep_warm: set[str] = set()
    for queue_name in (QUEUE_PENDING, QUEUE_MD_WAITING, QUEUE_PREPARE_WAITING, QUEUE_INFER_WAITING):
        for data in _load_queue_payloads(queue_name).values():
            service_key = _queued_hot_infer_service_key(queue_name, data)
            if service_key is not None:
                keep_warm.add(service_key)
    return keep_warm


def _queued_hot_infer_service_key(queue_name: str, data: dict[str, Any]) -> str | None:
    workflow_params = data.get("workflow_params")
    if not isinstance(workflow_params, dict) or not _should_use_hot_infer(workflow_params):
        return None
    if not _task_still_needs_hot_infer(queue_name, data):
        return None
    service = data.get("hot_infer_service")
    if isinstance(service, dict) and service.get("service_key"):
        return str(service["service_key"])
    return _planned_hot_infer_service_key(workflow_params)


def _task_still_needs_hot_infer(queue_name: str, data: dict[str, Any]) -> bool:
    if queue_name in {QUEUE_PENDING, QUEUE_MD_WAITING, QUEUE_PREPARE_WAITING}:
        return True
    if queue_name != QUEUE_INFER_WAITING:
        return False
    job_id = data.get("infer_job_id")
    if not job_id:
        return True
    backend = str(data.get("infer_job_backend", "")).strip().lower()
    if backend and backend != "hot_infer":
        return False
    # Do not query the hot-infer service here: reference counting must stay
    # side-effect free or peer workflows can reclaim a shared service early.
    return True


def _planned_hot_infer_service_key(workflow_params: dict[str, Any]) -> str | None:
    model_raw = workflow_params.get("model")
    if model_raw in (None, ""):
        return None
    try:
        device = infer_device(workflow_params)
    except Exception:
        return None
    return _service_key(
        model_path=Path(str(model_raw)).expanduser().resolve(),
        device=device,
    )


def _needs_md(workflow_params: dict[str, Any]) -> bool:
    if not md_requested(workflow_params):
        return False
    structure_path = workflow_params.get("structure_path")
    return structure_path not in (None, "")


def _workflow_mode(data: dict[str, Any]) -> str:
    workflow_params = data.get("workflow_params")
    if not isinstance(workflow_params, dict):
        return "predict"
    return str(workflow_params.get("mode", "predict")).strip().lower() or "predict"


def _ensure_hot_infer_service(
    workflow_params: dict[str, Any],
    *,
    existing: dict[str, Any] | None = None,
    wait_ready: bool = True,
) -> dict[str, Any]:
    infer_slurm = _resolve_stage_execution(workflow_params, stage="infer", ncpus_hint=_infer_ncpus(workflow_params))
    existing_data = existing if isinstance(existing, dict) else {}
    slurm_options = infer_slurm
    return hot_infer_manager.ensure_service(
        model_path=Path(str(existing_data.get("model_path") or workflow_params.get("model"))).expanduser().resolve(),
        device=str(existing_data.get("device") or infer_device(workflow_params)),
        partition=str(existing_data.get("partition") or slurm_options.get("partition", "auto")),
        gpus=max(1, int(existing_data.get("gpus") or slurm_options.get("gpus", stage_requested_gpus(workflow_params, stage="infer")))),
        cpus_per_task=max(
            1,
            int(existing_data.get("cpus_per_task") or slurm_options.get("cpus_per_task", INFER_CPUS_PER_TASK)),
        ),
        mem_gb=None,
        time_limit=None,
        python_exec=str(existing_data.get("python_exec") or sys.executable),
        module=str(existing_data.get("module") or slurm_options.get("module") or "") or None,
        redis_client=redis_client,
        wait_ready=wait_ready,
    )


def _hot_infer_service_ready(service: dict[str, Any] | None) -> bool:
    if not isinstance(service, dict):
        return False
    return str(service.get("status", "")).strip().lower() == "ready"


def _task_hot_infer_service_snapshot(service: dict[str, Any] | None) -> dict[str, Any] | None:
    return task_service_snapshot(service)


def _update_hot_infer_stage_snapshot(
    data: dict[str, Any],
    *,
    service: dict[str, Any],
    job_id: str,
    state: str,
    slurm_options: dict[str, Any],
) -> None:
    data.setdefault("stage_jobs", {})["infer"] = {
        "job_id": str(job_id),
        "job_type": "infer",
        "state": str(state),
        "backend": "hot_infer",
        "service_id": service.get("service_id"),
        "slurm_job_id": service.get("slurm_job_id"),
        "requested_resources": {
            "slurm": dict(slurm_options),
        },
    }


def _get_infer_job_status(data: dict[str, Any]) -> dict[str, Any]:
    backend = str(data.get("infer_job_backend", "stage_job")).strip().lower()
    job_id = str(data.get("infer_job_id") or "")
    if backend == "hot_infer":
        service = data.get("hot_infer_service")
        if not isinstance(service, dict):
            return {"state": "failed", "error": "hot infer service metadata missing"}
        try:
            return hot_infer_manager.query_predict(service, job_id)
        except Exception as exc:
            return {"state": "failed", "error": str(exc), "service": service}
    result = stage_job_manager.get_result(job_id)
    return {
        "state": _stage_job_state(job_id),
        "result": result,
    }


def _refresh_infer_stage_snapshot(data: dict[str, Any], infer_status: dict[str, Any] | None = None) -> None:
    backend = str(data.get("infer_job_backend", "stage_job")).strip().lower()
    job_id = str(data.get("infer_job_id") or "")
    if backend != "hot_infer":
        if job_id:
            _refresh_stage_job_snapshot(data, stage="infer", job_id=job_id)
        return
    status = infer_status or _get_infer_job_status(data)
    service = status.get("service") or data.get("hot_infer_service") or {}
    if isinstance(service, dict):
        data["hot_infer_service"] = _task_hot_infer_service_snapshot(service)
    previous = dict(data.get("stage_jobs", {}).get("infer") or {})
    previous_slurm = dict(previous.get("requested_resources", {}).get("slurm", {}))
    service_slurm = dict(service.get("requested_resources", {}).get("slurm", {})) if isinstance(service, dict) else {}
    _update_hot_infer_stage_snapshot(
        data,
        service=service if isinstance(service, dict) else {},
        job_id=job_id,
        state=str(status.get("state", "unknown")),
        slurm_options=(service_slurm or previous_slurm),
    )


def _infer_job_error(data: dict[str, Any], infer_status: dict[str, Any]) -> str:
    backend = str(data.get("infer_job_backend", "stage_job")).strip().lower()
    if backend != "hot_infer":
        job_id = str(data.get("infer_job_id") or "")
        return _stage_job_error(job_id)
    if infer_status.get("error"):
        return str(infer_status["error"])
    result = infer_status.get("result") or {}
    if isinstance(result, dict) and result.get("error"):
        return str(result["error"])
    return "hot infer job failed"


def _infer_public_state(data: dict[str, Any]) -> str:
    job_id = data.get("infer_job_id")
    if not job_id:
        return "queued"
    backend = str(data.get("infer_job_backend", "stage_job")).strip().lower()
    if backend != "hot_infer":
        return _stage_job_state(str(job_id))
    status = _get_infer_job_status(data)
    state = str(status.get("state", "unknown")).strip().lower()
    if state in {"queued", "running", "submitted", "success", "failed"}:
        return state
    return "running"


def _attach_hot_infer_service_to_task(task_id: str, *, service: dict[str, Any] | None = None, error: str | None = None) -> None:
    for queue_name in (QUEUE_PENDING, QUEUE_MD_WAITING, QUEUE_PREPARE_WAITING, QUEUE_INFER_WAITING, QUEUE_POST_WAITING):
        raw = redis_client.hget(queue_name, task_id)
        if not raw:
            continue
        data = json.loads(raw)
        if service is not None:
            data["hot_infer_service"] = _task_hot_infer_service_snapshot(service)
            if _hot_infer_service_ready(service):
                data.setdefault("status_log", []).append(
                    {
                        "timestamp": time.time(),
                        "status": "infer_service_ready",
                        "message": "gpu hot infer service ready",
                        "service_id": service.get("service_id"),
                    }
                )
            else:
                data.setdefault("status_log", []).append(
                    {
                        "timestamp": time.time(),
                        "status": "infer_service_submitted",
                        "message": "gpu hot infer service submitted; waiting for startup/model preload",
                        "service_id": service.get("service_id"),
                    }
                )
        if error:
            data.setdefault("warnings", []).append(
                {
                    "stage": "infer",
                    "code": "hot_infer_prewarm_failed",
                    "message": str(error),
                }
            )
            data.setdefault("status_log", []).append(
                {
                    "timestamp": time.time(),
                    "status": "infer_service_prewarm_failed",
                    "message": str(error),
                }
            )
        data["updated_at"] = time.time()
        _store_task(queue_name, task_id, data)
        return


def _resolve_stage_execution(workflow_params: dict[str, Any], *, stage: str, ncpus_hint: int) -> dict[str, Any]:
    slurm_options = _stage_slurm_options(workflow_params, stage=stage, ncpus_hint=ncpus_hint)
    reserve_cpus = max(1, int(slurm_options.get("ntasks", 1)) * int(slurm_options.get("cpus_per_task", 1)))
    slurm_options["partition"] = select_partition_for_resources(
        ncpus=reserve_cpus,
        gpus=int(slurm_options.get("gpus", 0)),
        redis_client=redis_client,
        require_available=True,
    )
    return slurm_options


def _stage_slurm_options(workflow_params: dict[str, Any], *, stage: str, ncpus_hint: int) -> dict[str, Any]:
    return stage_slurm_options(
        workflow_params,
        stage=stage,
        ncpus_hint=ncpus_hint,
        default_slurm=CONFIG.default_slurm,
    )


def _prepare_ncpus(payload: dict[str, Any]) -> int:
    return int(payload.get("openmx_ncpus", payload.get("ncpus", 4)) or 4)


def _md_ncpus(workflow_params: dict[str, Any]) -> int:
    return int(workflow_params.get("md_ncpus", workflow_params.get("md_slurm_cpus_per_task", 4)) or 4)


def _infer_ncpus(workflow_params: dict[str, Any]) -> int:
    del workflow_params
    return 1


def _train_ncpus(workflow_params: dict[str, Any]) -> int:
    return int(workflow_params.get("train_ncpus", workflow_params.get("train_slurm_cpus_per_task", 4)) or 4)


def _postprocess_ncpus(workflow_params: dict[str, Any]) -> int:
    return int(workflow_params.get("postprocess_ncpus", workflow_params.get("ncpus", 4)) or 4)


def _submission_state_dir() -> Path:
    path = (Path(CONFIG.state_dir) / "submissions").resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _submission_snapshot_path(submission_id: str) -> Path:
    return _submission_state_dir() / f"{submission_id}.json"


def _load_submission_payload(submission_id: str) -> dict[str, Any] | None:
    raw = redis_client.hget(SUBMISSION_HASH, submission_id)
    if raw:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    snapshot_path = _submission_snapshot_path(submission_id)
    if not snapshot_path.exists():
        return None
    try:
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    redis_client.hset(SUBMISSION_HASH, submission_id, json.dumps(payload))
    return payload


def _persist_submission_payload(submission: dict[str, Any]) -> None:
    submission_id = str(submission.get("id") or "").strip()
    if not submission_id:
        raise ValueError("submission missing id")
    redis_client.hset(SUBMISSION_HASH, submission_id, json.dumps(submission))
    _submission_snapshot_path(submission_id).write_text(
        json.dumps(submission, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _iter_submission_payloads() -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for path in sorted(_submission_state_dir().glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            payloads.append(payload)
    return payloads


def _workflow_submission_id(data: dict[str, Any]) -> str | None:
    workflow_params = data.get("workflow_params")
    if not isinstance(workflow_params, dict):
        return None
    submission_id = workflow_params.get("submission_id")
    if submission_id in (None, ""):
        return None
    return str(submission_id)


def _workflow_is_train_submission(data: dict[str, Any]) -> bool:
    return _workflow_mode(data) == "train"


def _handle_train_submission_after_workflow_success(*, task_id: str, data: dict[str, Any]) -> None:
    del task_id
    if not _workflow_is_train_submission(data):
        return
    submission_id = _workflow_submission_id(data)
    if submission_id is None:
        return
    submission = _load_submission_payload(submission_id)
    if submission is None:
        return
    train = submission.setdefault("train", {})
    if str(train.get("status", "")).strip().lower() in {"failed", "completed", "interrupted"}:
        return
    train["updated_at"] = time.time()
    _persist_submission_payload(submission)


def _fail_train_submission_from_workflow(
    *,
    task_id: str,
    data: dict[str, Any],
    stage_name: str,
    error: str,
) -> None:
    if not _workflow_is_train_submission(data):
        return
    submission_id = _workflow_submission_id(data)
    if submission_id is None:
        return
    submission = _load_submission_payload(submission_id)
    if submission is None:
        return

    train = submission.setdefault("train", {})
    current_status = str(train.get("status", "")).strip().lower()
    if current_status == "completed":
        return
    train["status"] = "failed"
    train["updated_at"] = time.time()
    train.setdefault("errors", []).append(
        {
            "task_id": task_id,
            "stage": stage_name,
            "message": error,
        }
    )

    job_id = str(train.get("job_id") or "")
    if job_id and _stage_job_state(job_id) not in TERMINAL_JOB_STATES:
        interrupted = _interrupt_stage_job(job_id, reason="submission failed during training prepare phase")
        if interrupted is not None:
            train["stage_job"] = _compact_stage_job(interrupted)

    cancelled: list[str] = []
    for workflow_id in submission.get("workflow_ids", []):
        workflow_id_text = str(workflow_id)
        if workflow_id_text == task_id:
            continue
        current = task_status(workflow_id_text)
        if current is None:
            continue
        queue_name = str(current.get("queue") or "")
        details = dict(current.get("details") or {})
        status = str(details.get("status", "")).strip().lower()
        if queue_name == QUEUE_COMPLETED and status in {"completed", "failed"}:
            continue
        if queue_name == QUEUE_INTERRUPTED or status == "interrupted":
            continue
        interrupt_workflow(
            workflow_id_text,
            reason=f"submission {submission_id} failed because one preprocessing workflow failed",
        )
        cancelled.append(workflow_id_text)
    if cancelled:
        train["cancelled_workflow_ids"] = cancelled
    _persist_submission_payload(submission)


def _process_train_submissions() -> int:
    processed = 0
    for submission in _iter_submission_payloads():
        config = submission.get("config")
        if not isinstance(config, dict):
            continue
        if str(config.get("mode", "predict")).strip().lower() != "train":
            continue

        submission_id = str(submission.get("id") or "").strip()
        if not submission_id:
            continue
        train = submission.setdefault("train", {})
        train_status = str(train.get("status", "waiting_for_prepare")).strip().lower()
        if train_status in {"completed", "failed"}:
            continue

        workflow_ids = [str(item) for item in submission.get("workflow_ids", [])]
        workflow_statuses = [task_status(workflow_id) for workflow_id in workflow_ids]
        workflow_details = [dict(item.get("details") or {}) for item in workflow_statuses if item is not None]
        workflow_states = [str(details.get("status", "")).strip().lower() for details in workflow_details]

        if any(state == "failed" for state in workflow_states):
            if train_status != "failed":
                train["status"] = "failed"
                train["updated_at"] = time.time()
                train.setdefault("errors", []).append(
                    {"stage": "1/2: prepare", "message": "one or more preprocessing workflows failed"}
                )
                _persist_submission_payload(submission)
                processed += 1
            continue
        if any(state not in {"completed"} for state in workflow_states) or len(workflow_states) != len(workflow_ids):
            if train_status in {"", "waiting_for_prepare"}:
                train["status"] = "waiting_for_prepare"
                train["updated_at"] = time.time()
                _persist_submission_payload(submission)
            continue

        job_id = str(train.get("job_id") or "")
        if not job_id:
            if train_status == "interrupted":
                continue
            payload = _build_train_payload(submission)
            slurm_options = _resolve_stage_execution(config, stage="train", ncpus_hint=_train_ncpus(config))
            record = stage_job_manager.submit_job(
                job_type="train",
                payload=payload,
                slurm_options=slurm_options,
            )
            train["job_id"] = record["job_id"]
            train["status"] = "submitted_to_train"
            train["updated_at"] = time.time()
            train["stage_job"] = _compact_stage_job(record)
            _persist_submission_payload(submission)
            processed += 1
            continue

        state = _stage_job_state(job_id)
        refreshed_job = stage_job_manager.get_job(job_id)
        train["stage_job"] = _compact_stage_job(refreshed_job)
        train["updated_at"] = time.time()
        if state not in TERMINAL_JOB_STATES:
            train["status"] = "training" if state == "running" else "submitted_to_train"
            _persist_submission_payload(submission)
            continue

        if state == "interrupted":
            train["status"] = "interrupted"
            _persist_submission_payload(submission)
            processed += 1
            continue
        if state == "failed":
            train["status"] = "failed"
            train.setdefault("errors", []).append({"stage": "2/2: train", "message": _stage_job_error(job_id)})
            _persist_submission_payload(submission)
            processed += 1
            continue

        result = stage_job_manager.get_result(job_id) or {}
        payload = dict(result.get("result") or {})
        train["status"] = "completed"
        train["result"] = payload
        train["artifacts"] = dict(payload.get("artifacts") or {})
        if payload.get("best_model_path") not in (None, ""):
            submission["best_model_path"] = payload["best_model_path"]
        if payload.get("last_model_path") not in (None, ""):
            submission["last_model_path"] = payload["last_model_path"]
        _persist_submission_payload(submission)
        processed += 1
    return processed


def interrupt_submission_train(submission_id: str, *, reason: str = "interrupted by hambench stop") -> dict[str, Any] | None:
    submission = _load_submission_payload(submission_id)
    if submission is None:
        return None
    config = submission.get("config")
    if not isinstance(config, dict) or str(config.get("mode", "predict")).strip().lower() != "train":
        return None

    train = submission.setdefault("train", {})
    status = str(train.get("status", "waiting_for_prepare")).strip().lower()
    if status == "completed":
        return {"submission_id": submission_id, "status": "terminal"}
    if status == "failed":
        return {"submission_id": submission_id, "status": "failed"}

    job_id = str(train.get("job_id") or "")
    interrupted_job = _interrupt_stage_job(job_id, reason=reason) if job_id else None
    if interrupted_job is not None:
        train["stage_job"] = _compact_stage_job(interrupted_job)
    train["status"] = "interrupted"
    train["updated_at"] = time.time()
    train.setdefault("errors", []).append({"stage": "2/2: train", "message": reason})
    _persist_submission_payload(submission)
    return {"submission_id": submission_id, "status": "interrupted", "job_id": job_id or None}


def resume_submission_train(submission_id: str) -> dict[str, Any] | None:
    submission = _load_submission_payload(submission_id)
    if submission is None:
        return None
    config = submission.get("config")
    if not isinstance(config, dict) or str(config.get("mode", "predict")).strip().lower() != "train":
        return None

    train = submission.setdefault("train", {})
    status = str(train.get("status", "")).strip().lower()
    if status != "interrupted":
        return {"submission_id": submission_id, "status": "not_interrupted"}

    train["status"] = "waiting_for_prepare"
    train["updated_at"] = time.time()
    train.pop("job_id", None)
    train.pop("stage_job", None)
    _persist_submission_payload(submission)
    return {"submission_id": submission_id, "status": "resumed"}


def _update_stage_job_snapshot(
    data: dict[str, Any],
    *,
    stage: str,
    job: dict[str, Any],
    slurm_options: dict[str, Any] | None = None,
) -> None:
    stage_jobs = data.setdefault("stage_jobs", {})
    snapshot = _compact_stage_job(job)
    if slurm_options is not None:
        snapshot.setdefault(
            "requested_resources",
            {
                "slurm": dict(slurm_options),
            },
        )
    stage_jobs[stage] = snapshot


def _refresh_stage_job_snapshot(data: dict[str, Any], *, stage: str, job_id: str) -> None:
    try:
        job = stage_job_manager.get_job(job_id)
    except KeyError:
        return
    _update_stage_job_snapshot(data, stage=stage, job=job)


def _compact_stage_job(job: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "job_id",
        "job_type",
        "state",
        "requested_resources",
        "slurm_job_id",
        "slurm_state",
        "script_path",
        "stdout_path",
        "stderr_path",
        "created_at",
        "started_at",
        "finished_at",
        "summary",
        "error",
    ):
        value = job.get(key)
        if value is not None:
            out[key] = value
    return out


def _running_count(key: str) -> int:
    if key == RUNNING_INFER_JOBS:
        return int(redis_client.get(key) or 0)
    return int(redis_client.scard(key))


def _register_running_job(key: str, job_id: str) -> None:
    if key == RUNNING_INFER_JOBS:
        redis_client.incr(key)
        return
    redis_client.sadd(key, job_id)


def _unregister_running_job(key: str, job_id: str) -> None:
    if key == RUNNING_INFER_JOBS:
        current = int(redis_client.get(key) or 0)
        redis_client.set(key, str(max(0, current - 1)))
        return
    redis_client.srem(key, job_id)


def _stage_job_state(job_id: str) -> str:
    try:
        return str(stage_job_manager.get_job(job_id).get("state", "unknown")).strip().lower()
    except KeyError:
        return "unknown"


def _stage_job_error(job_id: str) -> str:
    try:
        record = stage_job_manager.get_job(job_id)
    except KeyError:
        return f"stage job not found: {job_id}"
    if record.get("error"):
        return str(record["error"])
    result = stage_job_manager.get_result(job_id) or {}
    if result.get("error"):
        return str(result["error"])
    return f"stage job failed: {job_id}"


def _load_queue_payloads(queue_name: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for task_id, raw in redis_client.hgetall(queue_name).items():
        try:
            out[str(task_id)] = json.loads(raw)
        except json.JSONDecodeError:
            continue
    return out


def _move_task(task_id: str, from_queue: str, to_queue: str, data: dict[str, Any]) -> bool:
    max_retries = 3
    payload = json.dumps(data)
    for _attempt in range(max_retries):
        try:
            with redis_client.pipeline() as pipe:
                pipe.watch(from_queue)
                if not redis_client.hexists(from_queue, task_id):
                    pipe.unwatch()
                    if from_queue == to_queue:
                        _store_task(to_queue, task_id, data)
                        return True
                    return False
                pipe.multi()
                if from_queue != to_queue:
                    pipe.hdel(from_queue, task_id)
                pipe.hset(to_queue, task_id, payload)
                results = pipe.execute()
                if results:
                    _persist_task_snapshot(to_queue, task_id, data)
                return bool(results)
        except redis.WatchError:
            time.sleep(0.05)
            continue
    return False


def _write_failure_file(workdir: Path, *, stage_name: str, details: str) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    status_dir = _status_dir(workdir)
    status_dir.mkdir(parents=True, exist_ok=True)
    success_path = _status_file(workdir, "SUCCESS.json")
    if success_path.exists():
        success_path.unlink()
    interrupted_path = _status_file(workdir, "INTERRUPTED.json")
    if interrupted_path.exists():
        interrupted_path.unlink()
    payload = {
        "stage_code": "FAILED",
        "stage_name": stage_name,
        "details": str(details),
        "workdir": str(workdir),
    }
    dump_json(_status_file(workdir, "FAILURE.json"), payload)


def _write_success_file(workdir: Path, data: dict[str, Any]) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    status_dir = _status_dir(workdir)
    status_dir.mkdir(parents=True, exist_ok=True)
    failure_path = _status_file(workdir, "FAILURE.json")
    if failure_path.exists():
        failure_path.unlink()
    interrupted_path = _status_file(workdir, "INTERRUPTED.json")
    if interrupted_path.exists():
        interrupted_path.unlink()
    payload = {
        "stage_code": "SUCCESS",
        "stage_name": "workflow completed",
        "workdir": str(workdir),
        "task_id": data.get("task_id"),
        "artifacts": data.get("artifacts", {}),
        "results": data.get("results", {}),
        "stage_jobs": data.get("stage_jobs", {}),
    }
    dump_json(_status_file(workdir, "SUCCESS.json"), payload)


def _write_interrupted_file(workdir: Path, *, stage_name: str, details: str) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    status_dir = _status_dir(workdir)
    status_dir.mkdir(parents=True, exist_ok=True)
    success_path = _status_file(workdir, "SUCCESS.json")
    if success_path.exists():
        success_path.unlink()
    failure_path = _status_file(workdir, "FAILURE.json")
    if failure_path.exists():
        failure_path.unlink()
    payload = {
        "stage_code": "INTERRUPTED",
        "stage_name": stage_name,
        "details": str(details),
        "workdir": str(workdir),
    }
    dump_json(_status_file(workdir, "INTERRUPTED.json"), payload)


def _task_snapshot_path(task_id: str) -> Path:
    return WORKFLOW_SNAPSHOT_DIR / f"{task_id}.json"


def _persist_task_snapshot(queue_name: str, task_id: str, data: dict[str, Any]) -> None:
    dump_json(
        _task_snapshot_path(task_id),
        {
            "task_id": task_id,
            "queue": queue_name,
            "details": data,
            "saved_at": time.time(),
        },
    )


def _store_task(queue_name: str, task_id: str, data: dict[str, Any]) -> None:
    redis_client.hset(queue_name, task_id, json.dumps(data))
    _persist_task_snapshot(queue_name, task_id, data)


def _active_stage_job_id(job_id: Any) -> str | None:
    text = str(job_id or "").strip()
    if not text:
        return None
    state = _stage_job_state(text)
    if state in TERMINAL_JOB_STATES:
        return None
    return text


def _rebuild_running_counters_from_queues() -> dict[str, int]:
    md_ids = {
        active_job_id
        for data in _load_queue_payloads(QUEUE_MD_WAITING).values()
        if (active_job_id := _active_stage_job_id(data.get("md_job_id")))
    }
    prepare_ids = {
        active_job_id
        for data in _load_queue_payloads(QUEUE_PREPARE_WAITING).values()
        if (active_job_id := _active_stage_job_id(data.get("prepare_job_id")))
    }
    postprocess_ids = {
        active_job_id
        for data in _load_queue_payloads(QUEUE_POST_WAITING).values()
        if (active_job_id := _active_stage_job_id(data.get("postprocess_job_id")))
    }
    redis_client.delete(RUNNING_MD_JOBS)
    if md_ids:
        redis_client.sadd(RUNNING_MD_JOBS, *sorted(md_ids))
    redis_client.delete(RUNNING_PREPARE_JOBS)
    if prepare_ids:
        redis_client.sadd(RUNNING_PREPARE_JOBS, *sorted(prepare_ids))
    redis_client.delete(RUNNING_POSTPROCESS_JOBS)
    if postprocess_ids:
        redis_client.sadd(RUNNING_POSTPROCESS_JOBS, *sorted(postprocess_ids))

    infer_count = 0
    for data in _load_queue_payloads(QUEUE_INFER_WAITING).values():
        if not data.get("infer_job_id"):
            continue
        backend = str(data.get("infer_job_backend", "")).strip().lower()
        if backend == "hot_infer" or (
            not backend and isinstance(data.get("hot_infer_service"), dict) and data["hot_infer_service"].get("service_id")
        ):
            infer_count += 1
            continue
        state = _infer_public_state(data)
        if state in {"queued", "running", "submitted"}:
            infer_count += 1
    redis_client.set(RUNNING_INFER_JOBS, str(infer_count))
    return {
        "md": len(md_ids),
        "prepare": len(prepare_ids),
        "infer": infer_count,
        "postprocess": len(postprocess_ids),
    }


def _task_exists_anywhere(task_id: str) -> bool:
    return any(bool(redis_client.hexists(queue_name, task_id)) for queue_name in ALL_TASK_QUEUES)


def _recover_task_snapshots() -> int:
    restored = 0
    for snapshot_path in sorted(WORKFLOW_SNAPSHOT_DIR.glob("*.json")):
        try:
            payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        task_id = str(payload.get("task_id") or snapshot_path.stem)
        queue_name = str(payload.get("queue") or "")
        details = payload.get("details")
        if not task_id or queue_name not in ALL_TASK_QUEUES or not isinstance(details, dict):
            continue
        if _task_exists_anywhere(task_id):
            continue
        redis_client.hset(queue_name, task_id, json.dumps(details))
        restored += 1
    counts = _rebuild_running_counters_from_queues()
    if restored:
        logger.info("recovered %d workflow snapshot(s) into redis", restored)
    if restored or any(counts.values()):
        logger.info(
            "rebuilt running counters | md=%d | prepare=%d | infer=%d | postprocess=%d",
            counts["md"],
            counts["prepare"],
            counts["infer"],
            counts["postprocess"],
        )
    return restored


_recover_task_snapshots()


def _normalize_keys(payload: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in payload.items():
        out[key.strip().replace("-", "_") if isinstance(key, str) else str(key)] = value
    return out


def _as_task_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]
