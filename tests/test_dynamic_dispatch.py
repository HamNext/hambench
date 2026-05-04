from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import yaml


class _FakePipeline:
    def __init__(self, client: "_FakeRedis") -> None:
        self.client = client
        self.ops: list[tuple[str, tuple[object, ...]]] = []

    def __enter__(self) -> "_FakePipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def watch(self, *_args) -> None:
        return None

    def unwatch(self) -> None:
        return None

    def hget(self, key: str, field: str) -> str | None:
        return self.client.hget(key, field)

    def multi(self) -> None:
        return None

    def hset(self, key: str, field: str, value: str) -> None:
        self.ops.append(("hset", (key, field, value)))

    def hdel(self, key: str, field: str) -> None:
        self.ops.append(("hdel", (key, field)))

    def delete(self, key: str) -> None:
        self.ops.append(("delete", (key,)))

    def execute(self) -> list[int]:
        out: list[int] = []
        for name, args in self.ops:
            if name == "delete":
                self.client.delete(*args)
            elif name == "hset":
                self.client.hset(*args)
            elif name == "hdel":
                self.client.hdel(*args)
            out.append(1)
        self.ops.clear()
        return out


class _FakeRedis:
    def __init__(self, *args, **kwargs) -> None:
        del args, kwargs
        self.hashes: dict[str, dict[str, str]] = {}
        self.sets: dict[str, set[str]] = {}
        self.values: dict[str, str] = {}

    def ping(self) -> bool:
        return True

    def setnx(self, key: str, value: str) -> int:
        if key in self.values:
            return 0
        self.values[key] = str(value)
        return 1

    def hget(self, name: str, key: str) -> str | None:
        return self.hashes.get(name, {}).get(str(key))

    def hset(self, name: str, key: str, value: str) -> None:
        self.hashes.setdefault(name, {})[str(key)] = str(value)

    def hdel(self, name: str, key: str) -> None:
        self.hashes.setdefault(name, {}).pop(str(key), None)

    def hgetall(self, name: str) -> dict[str, str]:
        return dict(self.hashes.get(name, {}))

    def hexists(self, name: str, key: str) -> bool:
        return str(key) in self.hashes.get(name, {})

    def delete(self, key: str) -> None:
        self.hashes.pop(key, None)
        self.sets.pop(key, None)
        self.values.pop(key, None)

    def sadd(self, key: str, *values: str) -> None:
        self.sets.setdefault(key, set()).update(str(item) for item in values)

    def srem(self, key: str, value: str) -> None:
        self.sets.setdefault(key, set()).discard(str(value))

    def scard(self, key: str) -> int:
        return len(self.sets.get(key, set()))

    def get(self, key: str) -> str | None:
        return self.values.get(key)

    def set(self, key: str, value: str, nx: bool = False, ex: int | None = None) -> bool:
        del ex
        if nx and key in self.values:
            return False
        self.values[key] = str(value)
        return True

    def incr(self, key: str) -> int:
        current = int(self.values.get(key, "0"))
        current += 1
        self.values[key] = str(current)
        return current

    def pipeline(self) -> _FakePipeline:
        return _FakePipeline(self)


def _import_tasks(tmp_path: Path, monkeypatch):
    config_path = tmp_path / "orchestrator.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "orchestrator": {
                    "state_dir": str(tmp_path / "state"),
                    "stage_state_dir": str(tmp_path / "state" / "stage_state"),
                    "redis_host": "fake",
                    "redis_port": 0,
                    "redis_db": 0,
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    import redis as redis_module

    monkeypatch.setenv("HAMBENCH_ORCH_CONFIG", str(config_path))
    monkeypatch.setattr(redis_module, "StrictRedis", _FakeRedis)
    sys.modules.pop("hambench.orchestrator.tasks", None)
    return importlib.import_module("hambench.orchestrator.tasks")


def test_dispatch_stage_is_resource_driven_without_fixed_cap(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)

    submitted: list[str] = []
    allowed = {"task-1", "task-2", "task-3"}

    def submit_fn(task_id, data, source_queue, target_queue, running_set_key, move_after_submit):
        del data, source_queue, target_queue, running_set_key, move_after_submit
        if task_id not in allowed:
            raise tasks.InsufficientSlurmResourcesError("no available cpu capacity")
        submitted.append(task_id)
        return True

    for idx in range(1, 6):
        fake_redis.hset(
            tasks.QUEUE_PREPARE_WAITING,
            f"task-{idx}",
            json.dumps(
                {
                    "task_id": f"task-{idx}",
                    "status": "queued_for_prepare",
                    "created_at": float(idx),
                }
            ),
        )

    result = tasks._dispatch_stage(
        source_queue=tasks.QUEUE_PREPARE_WAITING,
        target_queue=tasks.QUEUE_PREPARE_WAITING,
        stage="prepare",
        lock_prefix=tasks.LOCK_PREFIX_PREPARE,
        running_set_key=tasks.RUNNING_PREPARE_JOBS,
        submit_fn=submit_fn,
        move_after_submit=False,
    )

    assert submitted == ["task-1", "task-2", "task-3"]
    assert result == "prepare: submitted=3 resource_blocked=2"

    sys.modules.pop("hambench.orchestrator.tasks", None)


def test_submit_infer_job_reuses_ready_hot_service_without_new_gpu_reservation(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)

    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo")
    stored: list[tuple[str, dict[str, object]]] = []

    monkeypatch.setattr(
        tasks,
        "_build_infer_payload",
        lambda data: {
            "model": str(model_path),
            "output_dir": str(tmp_path / "infer"),
        },
    )
    monkeypatch.setattr(tasks, "_should_use_hot_infer", lambda workflow_params: True)
    monkeypatch.setattr(
        tasks,
        "_stage_slurm_options",
        lambda workflow_params, *, stage, ncpus_hint: {
            "partition": "auto",
            "ntasks": 1,
            "cpus_per_task": 1,
            "gpus": 1,
            "module": None,
        },
    )

    def fail_resolve(*args, **kwargs):
        raise tasks.InsufficientSlurmResourcesError("should not request a new gpu partition when a ready service exists")

    monkeypatch.setattr(tasks, "_resolve_stage_execution", fail_resolve)

    ready_service = {
        "service_id": "svc-ready",
        "partition": "8-4090",
        "gpus": 1,
        "cpus_per_task": 1,
        "status": "ready",
        "slurm_job_id": "12345",
    }
    monkeypatch.setattr(tasks, "_ensure_hot_infer_service", lambda *args, **kwargs: dict(ready_service))
    monkeypatch.setattr(
        tasks.hot_infer_manager,
        "submit_predict",
        lambda service, payload: {
            "service": dict(service),
            "job_id": "predict-123",
            "state": "queued",
        },
    )
    monkeypatch.setattr(tasks, "_register_running_job", lambda key, job_id: None)
    monkeypatch.setattr(tasks, "_store_task", lambda queue, task_id, data: stored.append((queue, dict(data))))

    data = {
        "task_id": "task-1",
        "status": "prepare_completed",
        "workflow_params": {
            "mode": "predict",
            "model": str(model_path),
        },
        "results": {},
        "artifacts": {},
        "status_log": [],
        "workdir": str(tmp_path / "case"),
        "hot_infer_service": dict(ready_service),
    }

    submitted = tasks._submit_infer_job(
        "task-1",
        data,
        tasks.QUEUE_INFER_WAITING,
        tasks.QUEUE_INFER_WAITING,
        tasks.RUNNING_INFER_JOBS,
        False,
    )

    assert submitted is True
    assert data["infer_job_id"] == "predict-123"
    assert data["infer_job_backend"] == "hot_infer"
    assert data["status"] == "submitted_to_infer"
    assert stored and stored[-1][0] == tasks.QUEUE_INFER_WAITING

    sys.modules.pop("hambench.orchestrator.tasks", None)


def test_process_infer_retryable_cuda_oom_requeues_without_failure(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)

    workdir = tmp_path / "case"
    workdir.mkdir()
    service = {
        "service_id": "svc-oom",
        "service_key": "key-oom",
        "status": "ready",
        "partition": "8-4090",
        "gpus": 1,
    }
    data = {
        "task_id": "task-oom",
        "status": "submitted_to_infer",
        "created_at": 1.0,
        "updated_at": 1.0,
        "workflow_params": {"mode": "predict"},
        "workdir": str(workdir),
        "results": {},
        "artifacts": {},
        "status_log": [],
        "stage_jobs": {"infer": {"state": "running"}},
        "infer_job_id": "hot-job-1",
        "infer_job_backend": "hot_infer",
        "hot_infer_service": dict(service),
    }
    fake_redis.hset(tasks.QUEUE_INFER_WAITING, "task-oom", json.dumps(data))
    fake_redis.set(tasks.RUNNING_INFER_JOBS, "1")

    monkeypatch.setattr(
        tasks,
        "_get_infer_job_status",
        lambda payload: {
            "state": "retry",
            "service": dict(service),
            "result": {
                "status": "retry",
                "retryable": True,
                "reason": "cuda_oom_singleton_requeued",
                "error": "CUDA out of memory",
                "num_edges": 1024,
            },
        },
    )

    processed = tasks._process_infer_waiting_tasks()

    assert processed == 1
    assert fake_redis.get(tasks.RUNNING_INFER_JOBS) == "0"
    assert not fake_redis.hexists(tasks.QUEUE_COMPLETED, "task-oom")
    queued = json.loads(fake_redis.hget(tasks.QUEUE_INFER_WAITING, "task-oom"))
    assert queued["status"] == "queued_for_infer"
    assert "infer_job_id" not in queued
    assert "infer_job_backend" not in queued
    assert "infer" not in queued["stage_jobs"]
    assert queued["infer_retry"]["count"] == 1
    assert queued["infer_retry"]["last_result"]["status"] == "retry"
    assert not (workdir / "status" / "FAILURE.json").exists()

    sys.modules.pop("hambench.orchestrator.tasks", None)


def test_process_infer_retryable_cuda_oom_fails_after_retry_limit(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks(tmp_path, monkeypatch)
    tasks.CONFIG.workflow["max_infer_retries"] = 0
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)

    workdir = tmp_path / "case"
    workdir.mkdir()
    service = {
        "service_id": "svc-oom",
        "service_key": "key-oom",
        "status": "ready",
        "partition": "8-4090",
        "gpus": 1,
    }
    data = {
        "task_id": "task-oom",
        "status": "submitted_to_infer",
        "created_at": 1.0,
        "updated_at": 1.0,
        "workflow_params": {"mode": "predict"},
        "workdir": str(workdir),
        "results": {},
        "artifacts": {},
        "status_log": [],
        "stage_jobs": {"infer": {"state": "running"}},
        "infer_job_id": "hot-job-1",
        "infer_job_backend": "hot_infer",
        "hot_infer_service": dict(service),
    }
    fake_redis.hset(tasks.QUEUE_INFER_WAITING, "task-oom", json.dumps(data))
    fake_redis.set(tasks.RUNNING_INFER_JOBS, "1")

    monkeypatch.setattr(
        tasks,
        "_get_infer_job_status",
        lambda payload: {
            "state": "retry",
            "service": dict(service),
            "result": {
                "status": "retry",
                "retryable": True,
                "reason": "cuda_oom_singleton_requeued",
                "error": "CUDA out of memory",
                "num_edges": 1024,
            },
        },
    )

    processed = tasks._process_infer_waiting_tasks()

    assert processed == 1
    assert fake_redis.get(tasks.RUNNING_INFER_JOBS) == "0"
    assert not fake_redis.hexists(tasks.QUEUE_INFER_WAITING, "task-oom")
    completed = json.loads(fake_redis.hget(tasks.QUEUE_COMPLETED, "task-oom"))
    assert completed["status"] == "failed"
    assert completed["infer_retry"]["count"] == 1
    assert "infer retry limit exceeded" in completed["errors"][-1]["message"]
    assert (workdir / "status" / "FAILURE.json").exists()

    sys.modules.pop("hambench.orchestrator.tasks", None)


def test_resolve_stage_execution_honors_pinned_partition(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks(tmp_path, monkeypatch)
    captured: dict[str, object] = {}

    def fake_select_partition_for_resources(**kwargs):
        captured.update(kwargs)
        return str(kwargs.get("default_partition") or "auto-selected")

    monkeypatch.setattr(tasks, "select_partition_for_resources", fake_select_partition_for_resources)

    options = tasks._resolve_stage_execution(
        {"infer_partition": "8-4090"},
        stage="infer",
        ncpus_hint=1,
    )

    assert options["partition"] == "8-4090"
    assert captured["default_partition"] == "8-4090"
    assert captured["require_available"] is True

    sys.modules.pop("hambench.orchestrator.tasks", None)
