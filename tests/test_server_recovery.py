from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from hambench.orchestrator import server


class _FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, dict[str, str]] = {}

    def hset(self, name: str, key: str, value: str) -> None:
        self.data.setdefault(name, {})[key] = value

    def hget(self, name: str, key: str) -> str | None:
        return self.data.get(name, {}).get(key)

    def hexists(self, name: str, key: str) -> bool:
        return key in self.data.get(name, {})


def test_submission_snapshots_restore_into_redis(tmp_path: Path) -> None:
    task_mod = SimpleNamespace(
        CONFIG=SimpleNamespace(state_dir=tmp_path),
        redis_client=_FakeRedis(),
    )
    submission = {
        "id": "sub123",
        "kind": "submission",
        "state": "submitted",
        "workflow_ids": ["wf1"],
        "summary": {"total": 1, "queued": 1, "running": 0, "success": 0, "failed": 0},
        "config": {"out": str(tmp_path / "out")},
    }

    server._persist_submission(task_mod, submission)
    task_mod.redis_client.data.clear()

    restored = server._load_submission_from_disk(task_mod, "sub123")

    assert restored is not None
    assert restored["id"] == "sub123"
    raw = task_mod.redis_client.hget(server.SUBMISSION_HASH, "sub123")
    assert raw is not None
    assert json.loads(raw)["id"] == "sub123"


def test_restore_submissions_skips_existing_redis_entries(tmp_path: Path) -> None:
    task_mod = SimpleNamespace(
        CONFIG=SimpleNamespace(state_dir=tmp_path),
        redis_client=_FakeRedis(),
    )
    path = server._submission_snapshot_path(task_mod, "sub123")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": "sub123", "state": "submitted"}), encoding="utf-8")
    task_mod.redis_client.hset(server.SUBMISSION_HASH, "sub123", json.dumps({"id": "sub123", "state": "running"}))

    restored = server._restore_submissions_from_disk(task_mod)

    assert restored == 0
    assert json.loads(task_mod.redis_client.hget(server.SUBMISSION_HASH, "sub123") or "{}")["state"] == "running"
