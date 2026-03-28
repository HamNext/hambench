from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path


class _FakePipeline:
    def __init__(self, client: "_FakeRedis") -> None:
        self.client = client
        self.ops: list[tuple[str, str, str | None, str | None]] = []

    def __enter__(self) -> "_FakePipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def watch(self, *_args) -> None:
        return None

    def unwatch(self) -> None:
        return None

    def multi(self) -> None:
        return None

    def hdel(self, name: str, key: str) -> None:
        self.ops.append(("hdel", name, key, None))

    def hset(self, name: str, key: str, value: str) -> None:
        self.ops.append(("hset", name, key, value))

    def execute(self) -> list[bool]:
        out: list[bool] = []
        for op, name, key, value in self.ops:
            if op == "hdel":
                self.client.hdel(name, key or "")
                out.append(True)
            elif op == "hset":
                self.client.hset(name, key or "", value or "")
                out.append(True)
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

    def hkeys(self, name: str) -> list[str]:
        return list(self.hashes.get(name, {}).keys())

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

    def exists(self, key: str) -> bool:
        return key in self.hashes or key in self.sets or key in self.values

    def scan_iter(self, match: str):
        prefix = match.rstrip("*")
        for key in sorted(list(self.values.keys()) + list(self.hashes.keys()) + list(self.sets.keys())):
            if key.startswith(prefix):
                yield key

    def pipeline(self) -> _FakePipeline:
        return _FakePipeline(self)


def _import_tasks_with_fake_redis(tmp_path: Path, monkeypatch):
    import redis as redis_module

    config_path = tmp_path / "orchestrator.yaml"
    config_path.write_text(
        json.dumps(
            {
                "orchestrator": {
                    "state_dir": str(tmp_path / "state"),
                    "stage_state_dir": str(tmp_path / "state" / "stage_state"),
                    "redis_host": "fake",
                    "redis_port": 0,
                    "redis_db": 0,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HAMBENCH_ORCH_CONFIG", str(config_path))
    monkeypatch.setattr(redis_module, "StrictRedis", _FakeRedis)
    sys.modules.pop("hambench.orchestrator.tasks", None)
    return importlib.import_module("hambench.orchestrator.tasks")


def test_interrupt_and_resume_prepare_workflow(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    snapshot_dir = tmp_path / "workflow_state"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", snapshot_dir)
    monkeypatch.setattr(
        tasks.stage_job_manager,
        "cancel_job",
        lambda job_id, status="interrupted", reason=None: {
            "job_id": job_id,
            "job_type": "prepare",
            "state": status,
            "error": reason,
        },
    )

    workdir = tmp_path / "case"
    workdir.mkdir(parents=True, exist_ok=True)
    data = {
        "task_id": "wf1",
        "workdir": str(workdir),
        "status": "submitted_to_prepare",
        "prepare_job_id": "prep1",
        "status_log": [],
        "results": {},
        "artifacts": {},
        "workflow_params": {},
    }
    tasks._store_task(tasks.QUEUE_PREPARE_WAITING, "wf1", data)

    interrupted = tasks.interrupt_workflow("wf1")

    assert interrupted["status"] == "interrupted"
    paused = tasks.task_status("wf1")
    assert paused is not None
    assert paused["queue"] == tasks.QUEUE_INTERRUPTED
    assert paused["details"]["status"] == "interrupted"
    assert "prepare_job_id" not in paused["details"]
    assert (workdir / "status" / "INTERRUPTED.json").exists()

    resumed = tasks.resume_workflow("wf1")

    assert resumed["status"] == "resumed"
    active = tasks.task_status("wf1")
    assert active is not None
    assert active["queue"] == tasks.QUEUE_PREPARE_WAITING
    assert active["details"]["status"] == "queued_for_prepare"
    assert (workdir / "status" / "INTERRUPTED.json").exists() is False


def test_interrupt_releases_last_hot_infer_service_only_when_unused(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    snapshot_dir = tmp_path / "workflow_state"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", snapshot_dir)
    monkeypatch.setattr(tasks.stage_job_manager, "cancel_job", lambda *args, **kwargs: None)

    cancelled: list[str] = []
    monkeypatch.setattr(
        tasks.hot_infer_manager,
        "cancel_service",
        lambda service, status="interrupted", reason=None: cancelled.append(str(service.get("service_id"))) or {},
    )

    shared_service = {
        "service_id": "svc123",
        "service_key": "shared-key",
        "slurm_job_id": "45678",
    }

    workdir = tmp_path / "case"
    workdir.mkdir(parents=True, exist_ok=True)
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_text("demo", encoding="utf-8")

    lone = {
        "task_id": "wf-hot-1",
        "workdir": str(workdir),
        "status": "queued_for_prepare",
        "status_log": [],
        "results": {},
        "artifacts": {},
        "hot_infer_service": dict(shared_service),
        "workflow_params": {"model": str(model_path), "device": "cuda"},
    }
    tasks._store_task(tasks.QUEUE_PREPARE_WAITING, "wf-hot-1", lone)
    tasks.interrupt_workflow("wf-hot-1")
    assert cancelled == ["svc123"]

    cancelled.clear()
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    first = dict(lone)
    second = dict(lone)
    first["task_id"] = "wf-hot-2"
    second["task_id"] = "wf-hot-3"
    first["workdir"] = str(tmp_path / "case2")
    second["workdir"] = str(tmp_path / "case3")
    Path(first["workdir"]).mkdir(parents=True, exist_ok=True)
    Path(second["workdir"]).mkdir(parents=True, exist_ok=True)
    tasks._store_task(tasks.QUEUE_PREPARE_WAITING, "wf-hot-2", first)
    tasks._store_task(tasks.QUEUE_PREPARE_WAITING, "wf-hot-3", second)
    tasks.interrupt_workflow("wf-hot-2")
    assert cancelled == []


def test_interrupt_postprocess_reclaims_hot_infer_when_unused(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    snapshot_dir = tmp_path / "workflow_state"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", snapshot_dir)
    monkeypatch.setattr(
        tasks.stage_job_manager,
        "cancel_job",
        lambda job_id, status="interrupted", reason=None: {
            "job_id": job_id,
            "job_type": "postprocess",
            "state": status,
            "error": reason,
        },
    )

    cancelled: list[str] = []
    monkeypatch.setattr(
        tasks.hot_infer_manager,
        "cancel_service",
        lambda service, status="interrupted", reason=None: cancelled.append(str(service.get("service_id"))) or {},
    )

    workdir = tmp_path / "case_post"
    workdir.mkdir(parents=True, exist_ok=True)
    model_path = tmp_path / "model_post.hamnet.pt"
    model_path.write_text("demo", encoding="utf-8")
    data = {
        "task_id": "wf-post-1",
        "workdir": str(workdir),
        "status": "submitted_to_postprocess",
        "postprocess_job_id": "post1",
        "status_log": [],
        "results": {},
        "artifacts": {},
        "hot_infer_service": {
            "service_id": "svc-post-1",
            "service_key": "shared-post-key",
            "slurm_job_id": "45679",
        },
        "workflow_params": {"model": str(model_path), "device": "cuda"},
    }
    tasks._store_task(tasks.QUEUE_POST_WAITING, "wf-post-1", data)

    interrupted = tasks.interrupt_workflow("wf-post-1")

    assert interrupted["status"] == "interrupted"
    assert cancelled == ["svc-post-1"]


def test_interrupt_running_shared_hot_infer_is_deferred_without_service_cancel(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    snapshot_dir = tmp_path / "workflow_state"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", snapshot_dir)

    cancelled: list[str] = []
    monkeypatch.setattr(tasks.hot_infer_manager, "cancel_predict", lambda *args, **kwargs: {"interrupted": False})
    monkeypatch.setattr(
        tasks.hot_infer_manager,
        "cancel_service",
        lambda service, status="interrupted", reason=None: cancelled.append(str(service.get("service_id"))) or {},
    )

    workdir1 = tmp_path / "infer_case_1"
    workdir2 = tmp_path / "infer_case_2"
    workdir1.mkdir(parents=True, exist_ok=True)
    workdir2.mkdir(parents=True, exist_ok=True)
    model_path = tmp_path / "shared_infer.hamnet.pt"
    model_path.write_text("demo", encoding="utf-8")
    shared_service = {
        "service_id": "svc-infer-1",
        "service_key": "shared-infer-key",
        "slurm_job_id": "56780",
    }

    first = {
        "task_id": "wf-infer-1",
        "workdir": str(workdir1),
        "status": "submitted_to_infer",
        "infer_job_id": "infer-job-1",
        "infer_job_backend": "hot_infer",
        "status_log": [],
        "results": {},
        "artifacts": {},
        "hot_infer_service": dict(shared_service),
        "workflow_params": {"model": str(model_path), "device": "cuda"},
    }
    second = {
        "task_id": "wf-infer-2",
        "workdir": str(workdir2),
        "status": "submitted_to_prepare",
        "status_log": [],
        "results": {},
        "artifacts": {},
        "hot_infer_service": dict(shared_service),
        "workflow_params": {"model": str(model_path), "device": "cuda"},
    }
    tasks._store_task(tasks.QUEUE_INFER_WAITING, "wf-infer-1", first)
    tasks._store_task(tasks.QUEUE_PREPARE_WAITING, "wf-infer-2", second)

    interrupted = tasks.interrupt_workflow("wf-infer-1")

    assert interrupted["status"] == "interrupted"
    assert interrupted["deferred"] is True
    assert interrupted["queue"] == tasks.QUEUE_INFER_WAITING
    assert cancelled == []
    current = tasks.task_status("wf-infer-1")
    assert current is not None
    assert current["queue"] == tasks.QUEUE_INFER_WAITING
    assert current["details"]["status"] == "interrupted"
    assert current["details"]["interrupt"]["pending_terminal_stage"] is True
    assert current["details"]["infer_job_id"] == "infer-job-1"


def test_release_hot_infer_does_not_query_peer_status_when_counting_references(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    snapshot_dir = tmp_path / "workflow_state"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", snapshot_dir)

    workdir_done = tmp_path / "post_case"
    workdir_peer = tmp_path / "infer_case"
    workdir_done.mkdir(parents=True, exist_ok=True)
    workdir_peer.mkdir(parents=True, exist_ok=True)
    model_path = tmp_path / "shared_model.hamnet.pt"
    model_path.write_text("demo", encoding="utf-8")
    shared_service = {
        "service_id": "svc-shared-1",
        "service_key": "shared-service-key",
        "slurm_job_id": "56781",
    }

    peer = {
        "task_id": "wf-infer-peer",
        "workdir": str(workdir_peer),
        "status": "submitted_to_infer",
        "infer_job_id": "infer-peer-1",
        "infer_job_backend": "hot_infer",
        "status_log": [],
        "results": {},
        "artifacts": {},
        "hot_infer_service": dict(shared_service),
        "workflow_params": {"model": str(model_path), "device": "cuda"},
    }
    tasks._store_task(tasks.QUEUE_INFER_WAITING, "wf-infer-peer", peer)

    cancelled: list[str] = []
    monkeypatch.setattr(
        tasks.hot_infer_manager,
        "cancel_service",
        lambda service, status="reclaimed", reason=None: cancelled.append(str(service.get("service_id"))) or {},
    )
    monkeypatch.setattr(
        tasks.hot_infer_manager,
        "query_predict",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("reference counting must not query peer status")),
    )

    done = {
        "task_id": "wf-post-done",
        "workdir": str(workdir_done),
        "status": "submitted_to_postprocess",
        "status_log": [],
        "results": {},
        "artifacts": {},
        "hot_infer_service": dict(shared_service),
        "workflow_params": {"model": str(model_path), "device": "cuda"},
    }

    released = tasks._release_hot_infer_if_unused(
        tasks.QUEUE_POST_WAITING,
        "wf-post-done",
        done,
        status="reclaimed",
        reason="workflow no longer needs hot infer after infer stage",
    )

    assert released is None
    assert cancelled == []


def test_resume_clears_deferred_hot_infer_interrupt_request(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    snapshot_dir = tmp_path / "workflow_state"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", snapshot_dir)

    workdir = tmp_path / "infer_case_resume"
    workdir.mkdir(parents=True, exist_ok=True)
    interrupted_file = workdir / "status" / "INTERRUPTED.json"
    interrupted_file.parent.mkdir(parents=True, exist_ok=True)
    interrupted_file.write_text("{}", encoding="utf-8")

    data = {
        "task_id": "wf-infer-resume",
        "workdir": str(workdir),
        "status": "interrupted",
        "infer_job_id": "infer-job-2",
        "infer_job_backend": "hot_infer",
        "status_log": [],
        "results": {},
        "artifacts": {},
        "workflow_params": {},
        "interrupt": {
            "pending_terminal_stage": True,
            "previous_status": "submitted_to_infer",
            "resume_queue": tasks.QUEUE_INFER_WAITING,
            "resume_status": "queued_for_infer",
            "stage_name": "2/4: infer",
            "reason": "interrupted by hambench stop",
        },
    }
    tasks._store_task(tasks.QUEUE_INFER_WAITING, "wf-infer-resume", data)

    resumed = tasks.resume_workflow("wf-infer-resume")

    assert resumed["status"] == "resumed"
    current = tasks.task_status("wf-infer-resume")
    assert current is not None
    assert current["queue"] == tasks.QUEUE_INFER_WAITING
    assert current["details"]["status"] == "submitted_to_infer"
    assert "interrupt" not in current["details"]
    assert interrupted_file.exists() is False
