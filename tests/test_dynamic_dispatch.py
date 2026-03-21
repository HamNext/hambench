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
