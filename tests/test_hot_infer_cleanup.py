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


def test_cleanup_hot_infer_services_keeps_model_with_followup_work(monkeypatch, tmp_path: Path) -> None:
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

    tasks = importlib.import_module("hambench.orchestrator.tasks")
    model_path = tmp_path / "demo_model.pt"
    model_path.write_bytes(b"demo")
    service_key = tasks._planned_hot_infer_service_key(
        {
            "model": str(model_path),
        }
    )
    assert service_key is not None

    prepare_task = {
        "task_id": "prepare-1",
        "workflow_params": {
            "model": str(model_path),
        },
        "status": "submitted_to_prepare",
    }
    postprocess_task = {
        "task_id": "post-1",
        "workflow_params": {
            "model": str(model_path),
        },
        "status": "submitted_to_postprocess",
        "infer_job_id": "infer-done",
        "infer_job_backend": "hot_infer",
    }
    cold_infer_task = {
        "task_id": "infer-cold-1",
        "workflow_params": {
            "model": str(model_path),
        },
        "status": "submitted_to_infer",
        "infer_job_id": "infer-cold",
        "infer_job_backend": "stage_job",
    }
    tasks.redis_client.hset(tasks.QUEUE_PREPARE_WAITING, "prepare-1", json.dumps(prepare_task))
    tasks.redis_client.hset(tasks.QUEUE_POST_WAITING, "post-1", json.dumps(postprocess_task))
    tasks.redis_client.hset(tasks.QUEUE_INFER_WAITING, "infer-cold-1", json.dumps(cold_infer_task))

    captured: dict[str, object] = {}

    def fake_reclaim_idle_services(**kwargs):
        captured.update(kwargs)
        return {"scanned": 1, "reclaimed": []}

    monkeypatch.setattr(tasks.hot_infer_manager, "reclaim_idle_services", fake_reclaim_idle_services)

    result = tasks.cleanup_hot_infer_services_task()

    assert result == "scanned=1 reclaimed=0"
    assert captured["keep_warm_service_keys"] == {service_key}

    sys.modules.pop("hambench.orchestrator.tasks", None)
