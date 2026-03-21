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


def test_submit_prepare_job_persists_queue_state(tmp_path: Path, monkeypatch) -> None:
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

    class _FakeStageJobManager:
        @staticmethod
        def submit_job(*, job_type: str, payload: dict[str, object], slurm_options: dict[str, object]) -> dict[str, object]:
            return {
                "job_id": "prepare-job-1",
                "job_type": job_type,
                "state": "submitted",
                "requested_resources": {"slurm": dict(slurm_options)},
            }

    monkeypatch.setattr(tasks, "stage_job_manager", _FakeStageJobManager())
    monkeypatch.setattr(tasks, "_build_prepare_payload", lambda data: {"stub": True})
    monkeypatch.setattr(
        tasks,
        "_resolve_stage_execution",
        lambda workflow_params, *, stage, ncpus_hint: {
            "partition": "chu",
            "ntasks": 1,
            "cpus_per_task": 1,
            "gpus": 0,
        },
    )

    task_id = "task-prepare"
    payload = {
        "task_id": task_id,
        "workflow_params": {},
        "status_log": [],
        "created_at": 0.0,
    }
    tasks.redis_client.hset(tasks.QUEUE_PREPARE_WAITING, task_id, json.dumps(payload))

    submitted = tasks._submit_prepare_job(
        task_id,
        payload,
        tasks.QUEUE_PREPARE_WAITING,
        tasks.QUEUE_PREPARE_WAITING,
        tasks.RUNNING_PREPARE_JOBS,
        False,
    )

    stored = json.loads(tasks.redis_client.hgetall(tasks.QUEUE_PREPARE_WAITING)[task_id])
    assert submitted is True
    assert stored["prepare_job_id"] == "prepare-job-1"
    assert stored["status"] == "submitted_to_prepare"

    sys.modules.pop("hambench.orchestrator.tasks", None)


def test_build_infer_payload_uses_prepare_graph_and_infer_subdir(tmp_path: Path, monkeypatch) -> None:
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
    payload = tasks._build_infer_payload(
        {
            "workflow_params": {
                "model": "/tmp/model.hamnet.pt",
                "case_id": "si",
            },
            "structure_file_path": "/tmp/POSCAR",
            "workdir": "/tmp/workdir",
            "results": {
                "prepare": {
                    "artifacts": {
                        "graph_data_npz": "/tmp/workdir/prepare/graph/graph_data.npz",
                    }
                }
            },
        }
    )

    assert payload["structure_path"] == "/tmp/POSCAR"
    assert payload["graph_data_path"] == "/tmp/workdir/prepare/graph/graph_data.npz"
    assert payload["output_dir"] == "/tmp/workdir/infer"

    sys.modules.pop("hambench.orchestrator.tasks", None)


def test_prepare_workflow_workdir_always_clears_existing_directory(tmp_path: Path, monkeypatch) -> None:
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
    structure_path = tmp_path / "POSCAR"
    structure_path.write_text("Si\n", encoding="utf-8")
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_text("stub", encoding="utf-8")
    workdir = tmp_path / "out"
    workdir.mkdir(parents=True, exist_ok=True)
    stale_file = workdir / "stale.txt"
    stale_file.write_text("old", encoding="utf-8")

    tasks._prepare_workflow_workdir(
        workdir=workdir,
        structure_path=structure_path,
        workflow_params={
            "model": str(model_path),
            "clean_output": False,
        },
    )

    assert workdir.exists()
    assert not stale_file.exists()

    sys.modules.pop("hambench.orchestrator.tasks", None)
