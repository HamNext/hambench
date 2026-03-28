from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import yaml


class _FakeRedis:
    def __init__(self, *args, **kwargs) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.sets: dict[str, set[str]] = {}
        self.values: dict[str, str] = {}

    def ping(self) -> bool:
        return True

    def setnx(self, key: str, value: str) -> int:
        if key in self.values:
            return 0
        self.values[key] = value
        return 1

    def hgetall(self, name: str) -> dict[str, str]:
        return dict(self.hashes.get(name, {}))

    def hset(self, name: str, key: str, value: str) -> None:
        self.hashes.setdefault(name, {})[str(key)] = str(value)

    def hexists(self, name: str, key: str) -> bool:
        return str(key) in self.hashes.get(name, {})

    def hkeys(self, name: str) -> list[str]:
        return list(self.hashes.get(name, {}).keys())

    def delete(self, key: str) -> None:
        self.hashes.pop(key, None)
        self.sets.pop(key, None)
        self.values.pop(key, None)

    def sadd(self, key: str, *values: str) -> None:
        self.sets.setdefault(key, set()).update(str(item) for item in values)

    def scard(self, key: str) -> int:
        return len(self.sets.get(key, set()))

    def get(self, key: str) -> str | None:
        return self.values.get(key)

    def set(self, key: str, value: str) -> None:
        self.values[key] = str(value)


def test_snapshot_recovery_rebuilds_running_counters(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "state"
    workflow_state_dir = state_dir / "workflow_state"
    stage_jobs_dir = state_dir / "stage_state" / "jobs" / "infer1"
    workflow_state_dir.mkdir(parents=True, exist_ok=True)
    stage_jobs_dir.mkdir(parents=True, exist_ok=True)

    config_path = tmp_path / "orchestrator.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "orchestrator": {
                    "state_dir": str(state_dir),
                    "stage_state_dir": str(state_dir / "stage_state"),
                    "redis_host": "fake",
                    "redis_port": 0,
                    "redis_db": 0,
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    (workflow_state_dir / "prepare_task.json").write_text(
        json.dumps(
            {
                "task_id": "prepare_task",
                "queue": "openmx_waiting_tasks",
                "details": {
                    "task_id": "prepare_task",
                    "status": "submitted_to_prepare",
                    "prepare_job_id": "prep1",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (workflow_state_dir / "md_task.json").write_text(
        json.dumps(
            {
                "task_id": "md_task",
                "queue": "md_waiting_tasks",
                "details": {
                    "task_id": "md_task",
                    "status": "submitted_to_md",
                    "md_job_id": "md1",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (workflow_state_dir / "infer_task.json").write_text(
        json.dumps(
            {
                "task_id": "infer_task",
                "queue": "hamgnn_waiting_tasks",
                "details": {
                    "task_id": "infer_task",
                    "status": "submitted_to_infer",
                    "infer_job_id": "infer1",
                    "infer_job_backend": "stage_job",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (workflow_state_dir / "post_task.json").write_text(
        json.dumps(
            {
                "task_id": "post_task",
                "queue": "postprocess_waiting_tasks",
                "details": {
                    "task_id": "post_task",
                    "status": "submitted_to_postprocess",
                    "postprocess_job_id": "post1",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (stage_jobs_dir / "job.json").write_text(
        json.dumps(
            {
                "job_id": "infer1",
                "job_type": "infer",
                "state": "submitted",
                "created_at": "2026-03-11T00:00:00",
                "updated_at": "2026-03-11T00:00:00",
                "job_dir": str(stage_jobs_dir),
                "spec_path": str(stage_jobs_dir / "spec.json"),
                "request_path": str(stage_jobs_dir / "request.json"),
                "result_path": str(stage_jobs_dir / "result.json"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    import redis as redis_module

    monkeypatch.setenv("HAMBENCH_ORCH_CONFIG", str(config_path))
    monkeypatch.setattr(redis_module, "StrictRedis", _FakeRedis)
    sys.modules.pop("hambench.orchestrator.tasks", None)

    tasks = importlib.import_module("hambench.orchestrator.tasks")

    assert tasks._running_count(tasks.RUNNING_PREPARE_JOBS) == 1
    assert tasks._running_count(tasks.RUNNING_MD_JOBS) == 1
    assert tasks._running_count(tasks.RUNNING_INFER_JOBS) == 1
    assert tasks._running_count(tasks.RUNNING_POSTPROCESS_JOBS) == 1
    assert tasks.redis_client.hexists(tasks.QUEUE_MD_WAITING, "md_task")
    assert tasks.redis_client.hexists(tasks.QUEUE_PREPARE_WAITING, "prepare_task")
    assert tasks.redis_client.hexists(tasks.QUEUE_INFER_WAITING, "infer_task")
    assert tasks.redis_client.hexists(tasks.QUEUE_POST_WAITING, "post_task")

    sys.modules.pop("hambench.orchestrator.tasks", None)


def test_snapshot_recovery_does_not_query_hot_infer_service(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "state"
    workflow_state_dir = state_dir / "workflow_state"
    workflow_state_dir.mkdir(parents=True, exist_ok=True)

    config_path = tmp_path / "orchestrator.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "orchestrator": {
                    "state_dir": str(state_dir),
                    "stage_state_dir": str(state_dir / "stage_state"),
                    "redis_host": "fake",
                    "redis_port": 0,
                    "redis_db": 0,
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    (workflow_state_dir / "infer_hot.json").write_text(
        json.dumps(
            {
                "task_id": "infer_hot",
                "queue": "hamgnn_waiting_tasks",
                "details": {
                    "task_id": "infer_hot",
                    "status": "submitted_to_infer",
                    "infer_job_id": "hot-job-1",
                    "infer_job_backend": "hot_infer",
                    "hot_infer_service": {
                        "service_id": "svc-hot-1",
                        "service_key": "svc-key-1",
                    },
                    "workflow_params": {
                        "model": str(tmp_path / "shared.hamnet.pt"),
                        "device": "cuda",
                    },
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    import redis as redis_module
    import hambench.orchestrator.hot_infer as hot_infer_module

    monkeypatch.setenv("HAMBENCH_ORCH_CONFIG", str(config_path))
    monkeypatch.setattr(redis_module, "StrictRedis", _FakeRedis)
    monkeypatch.setattr(
        hot_infer_module.HotInferManager,
        "query_predict",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("recovery must not query hot infer status")),
    )
    sys.modules.pop("hambench.orchestrator.tasks", None)

    tasks = importlib.import_module("hambench.orchestrator.tasks")

    assert tasks._running_count(tasks.RUNNING_INFER_JOBS) == 1
    assert tasks.redis_client.hexists(tasks.QUEUE_INFER_WAITING, "infer_hot")

    sys.modules.pop("hambench.orchestrator.tasks", None)
