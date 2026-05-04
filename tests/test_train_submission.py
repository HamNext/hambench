from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import yaml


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

    def hgetall(self, name: str) -> dict[str, str]:
        return dict(self.hashes.get(name, {}))

    def hset(self, name: str, key: str, value: str) -> None:
        self.hashes.setdefault(name, {})[str(key)] = str(value)

    def hdel(self, name: str, key: str) -> None:
        self.hashes.setdefault(name, {}).pop(str(key), None)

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
    monkeypatch.setenv("HAMBENCH_ORCH_CONFIG", str(config_path))
    monkeypatch.setattr(redis_module, "StrictRedis", _FakeRedis)
    sys.modules.pop("hambench.orchestrator.tasks", None)
    return importlib.import_module("hambench.orchestrator.tasks")


def _write_submission_snapshot(tasks, submission: dict[str, object]) -> None:
    state_dir = Path(tasks.CONFIG.state_dir) / "submissions"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / f"{submission['id']}.json").write_text(
        json.dumps(submission, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _store_completed_train_workflow(tasks, *, task_id: str, submission_id: str, workdir: Path) -> None:
    payload = {
        "task_id": task_id,
        "workdir": str(workdir),
        "status": "completed",
        "status_log": [],
        "results": {
            "prepare": {
                "artifacts": {
                    "graph_data_npz": str(workdir / "prepare" / "graph" / "graph_data.npz"),
                }
            }
        },
        "artifacts": {
            "graph_data_npz": str(workdir / "prepare" / "graph" / "graph_data.npz"),
        },
        "workflow_params": {
            "mode": "train",
            "submission_id": submission_id,
        },
    }
    tasks._store_task(tasks.QUEUE_COMPLETED, task_id, payload)


def _store_prepare_waiting_train_workflow(
    tasks,
    *,
    task_id: str,
    submission_id: str,
    workdir: Path,
    status: str = "submitted_to_prepare",
) -> None:
    payload = {
        "task_id": task_id,
        "workdir": str(workdir),
        "status": status,
        "status_log": [],
        "results": {},
        "artifacts": {},
        "workflow_params": {
            "mode": "train",
            "submission_id": submission_id,
        },
    }
    tasks._store_task(tasks.QUEUE_PREPARE_WAITING, task_id, payload)


def test_process_train_submissions_submits_train_job_after_prepare_success(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", tmp_path / "workflow_state")

    out_dir = tmp_path / "out"
    case_dirs = [out_dir / "cases" / "case_00", out_dir / "cases" / "case_01"]
    for case_dir in case_dirs:
        graph_dir = case_dir / "prepare" / "graph"
        graph_dir.mkdir(parents=True, exist_ok=True)
        (graph_dir / "graph_data.npz").write_text("stub", encoding="utf-8")

    submission = {
        "id": "sub-train",
        "kind": "submission",
        "workflow_ids": ["wf-0", "wf-1"],
        "cases": [
            {"case_id": "case_00", "workflow_id": "wf-0", "workdir": str(case_dirs[0])},
            {"case_id": "case_01", "workflow_id": "wf-1", "workdir": str(case_dirs[1])},
        ],
        "config": {
            "mode": "train",
            "structures": str(tmp_path / "structures"),
            "nao_max": 14,
            "train_init": "fresh",
            "openmx_scf_max_iter": 100,
            "out": str(out_dir),
        },
        "train": {
            "status": "waiting_for_prepare",
            "job_id": None,
            "artifacts": {},
            "errors": [],
        },
    }
    _write_submission_snapshot(tasks, submission)

    _store_completed_train_workflow(tasks, task_id="wf-0", submission_id="sub-train", workdir=case_dirs[0])
    _store_completed_train_workflow(tasks, task_id="wf-1", submission_id="sub-train", workdir=case_dirs[1])

    class _FakeStageJobManager:
        @staticmethod
        def submit_job(*, job_type: str, payload: dict[str, object], slurm_options: dict[str, object]) -> dict[str, object]:
            assert job_type == "train"
            assert len(payload["graph_data_paths"]) == 2
            return {
                "job_id": "train-job-1",
                "job_type": "train",
                "state": "submitted",
                "requested_resources": {"slurm": dict(slurm_options)},
            }

    monkeypatch.setattr(tasks, "stage_job_manager", _FakeStageJobManager())
    monkeypatch.setattr(
        tasks,
        "_resolve_stage_execution",
        lambda workflow_params, *, stage, ncpus_hint: {
            "partition": "chu",
            "ntasks": 1,
            "cpus_per_task": 4,
            "gpus": 1,
        },
    )

    processed = tasks._process_train_submissions()

    assert processed == 1
    payload = json.loads((Path(tasks.CONFIG.state_dir) / "submissions" / "sub-train.json").read_text(encoding="utf-8"))
    assert payload["train"]["job_id"] == "train-job-1"
    assert payload["train"]["status"] == "submitted_to_train"


def test_process_train_submissions_marks_completed_after_train_success(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", tmp_path / "workflow_state")

    out_dir = tmp_path / "out"
    case_dir = out_dir / "cases" / "case_00"
    graph_dir = case_dir / "prepare" / "graph"
    graph_dir.mkdir(parents=True, exist_ok=True)
    (graph_dir / "graph_data.npz").write_text("stub", encoding="utf-8")

    submission = {
        "id": "sub-train-done",
        "kind": "submission",
        "workflow_ids": ["wf-0"],
        "cases": [
            {"case_id": "case_00", "workflow_id": "wf-0", "workdir": str(case_dir)},
        ],
        "config": {
            "mode": "train",
            "structures": str(tmp_path / "structures"),
            "nao_max": 14,
            "train_init": "fresh",
            "openmx_scf_max_iter": 100,
            "out": str(out_dir),
        },
        "train": {
            "status": "submitted_to_train",
            "job_id": "train-job-1",
            "artifacts": {},
            "errors": [],
        },
    }
    _write_submission_snapshot(tasks, submission)
    _store_completed_train_workflow(tasks, task_id="wf-0", submission_id="sub-train-done", workdir=case_dir)

    class _FakeStageJobManager:
        @staticmethod
        def get_job(job_id: str) -> dict[str, object]:
            assert job_id == "train-job-1"
            return {
                "job_id": job_id,
                "job_type": "train",
                "state": "success",
                "summary": {"best_model_path": str(out_dir / "training" / "artifacts" / "best.hamnet.pt")},
            }

        @staticmethod
        def get_result(job_id: str) -> dict[str, object]:
            assert job_id == "train-job-1"
            return {
                "status": "success",
                "result": {
                    "best_model_path": str(out_dir / "training" / "artifacts" / "best.hamnet.pt"),
                    "last_model_path": str(out_dir / "training" / "artifacts" / "last.hamnet.pt"),
                    "artifacts": {
                        "best_model": str(out_dir / "training" / "artifacts" / "best.hamnet.pt"),
                        "last_model": str(out_dir / "training" / "artifacts" / "last.hamnet.pt"),
                    },
                },
            }

    monkeypatch.setattr(tasks, "stage_job_manager", _FakeStageJobManager())

    processed = tasks._process_train_submissions()

    assert processed == 1
    payload = json.loads((Path(tasks.CONFIG.state_dir) / "submissions" / "sub-train-done.json").read_text(encoding="utf-8"))
    assert payload["train"]["status"] == "completed"
    assert payload["best_model_path"].endswith("best.hamnet.pt")
    assert payload["last_model_path"].endswith("last.hamnet.pt")


def test_process_predict_submissions_marks_completed_and_writes_report(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", tmp_path / "workflow_state")

    out_dir = tmp_path / "out"
    case_dir = out_dir / "cases" / "case_00"
    (case_dir / "status").mkdir(parents=True, exist_ok=True)
    (case_dir / "POSCAR").write_text("Si\n1.0\n1 0 0\n0 1 0\n0 0 1\nSi\n1\nDirect\n0 0 0\n", encoding="utf-8")
    success_payload = {
        "stage_code": "SUCCESS",
        "artifacts": {
            "structure": str(case_dir / "POSCAR"),
        },
        "results": {
            "prepare": {
                "case_id": "case_00",
            },
            "postprocess": {
                "tasks": [],
            },
        },
    }
    (case_dir / "status" / "SUCCESS.json").write_text(
        json.dumps(success_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    submission = {
        "id": "sub-predict-done",
        "kind": "submission",
        "workflow_ids": ["wf-0"],
        "cases": [
            {
                "case_id": "case_00",
                "source_path": str(case_dir / "POSCAR"),
                "workdir": str(case_dir),
                "workflow_id": "wf-0",
            }
        ],
        "config": {
            "mode": "predict",
            "out": str(out_dir),
        },
    }
    _write_submission_snapshot(tasks, submission)

    tasks._store_task(
        tasks.QUEUE_COMPLETED,
        "wf-0",
        {
            "task_id": "wf-0",
            "workdir": str(case_dir),
            "status": "completed",
            "status_log": [],
            "results": success_payload["results"],
            "artifacts": success_payload["artifacts"],
            "workflow_params": {
                "mode": "predict",
                "submission_id": "sub-predict-done",
                "case_id": "case_00",
            },
        },
    )

    processed = tasks._process_predict_submissions()

    assert processed == 1
    payload = json.loads((Path(tasks.CONFIG.state_dir) / "submissions" / "sub-predict-done.json").read_text(encoding="utf-8"))
    assert payload["state"] == "success"
    assert payload["summary"] == {"total": 1, "queued": 0, "running": 0, "success": 1, "failed": 0, "interrupted": 0}
    assert Path(payload["report_json"]).exists()
    assert Path(payload["report_md"]).exists()
    assert (out_dir / "latex_report" / "report.tex").exists()


def test_process_predict_submissions_waits_for_all_cases_before_partial_failed_report(
    tmp_path: Path, monkeypatch
) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", tmp_path / "workflow_state")

    out_dir = tmp_path / "out"
    failed_case_dir = out_dir / "cases" / "case_failed"
    running_case_dir = out_dir / "cases" / "case_running"
    for case_dir in (failed_case_dir, running_case_dir):
        (case_dir / "status").mkdir(parents=True, exist_ok=True)
        (case_dir / "POSCAR").write_text("Si\n1.0\n1 0 0\n0 1 0\n0 0 1\nSi\n1\nDirect\n0 0 0\n", encoding="utf-8")

    submission = {
        "id": "sub-predict-partial",
        "kind": "submission",
        "workflow_ids": ["wf-failed", "wf-running"],
        "cases": [
            {
                "case_id": "case_failed",
                "source_path": str(failed_case_dir / "POSCAR"),
                "workdir": str(failed_case_dir),
                "workflow_id": "wf-failed",
            },
            {
                "case_id": "case_running",
                "source_path": str(running_case_dir / "POSCAR"),
                "workdir": str(running_case_dir),
                "workflow_id": "wf-running",
            },
        ],
        "config": {
            "mode": "predict",
            "out": str(out_dir),
        },
    }
    _write_submission_snapshot(tasks, submission)

    tasks._store_task(
        tasks.QUEUE_COMPLETED,
        "wf-failed",
        {
            "task_id": "wf-failed",
            "workdir": str(failed_case_dir),
            "status": "failed",
            "status_log": [],
            "errors": [{"stage": "2/4: infer", "message": "infer failed"}],
            "results": {},
            "artifacts": {"structure": str(failed_case_dir / "POSCAR")},
            "workflow_params": {
                "mode": "predict",
                "submission_id": "sub-predict-partial",
                "case_id": "case_failed",
            },
        },
    )
    tasks._store_task(
        tasks.QUEUE_POST_WAITING,
        "wf-running",
        {
            "task_id": "wf-running",
            "workdir": str(running_case_dir),
            "status": "submitted_to_postprocess",
            "status_log": [],
            "results": {},
            "artifacts": {"structure": str(running_case_dir / "POSCAR")},
            "workflow_params": {
                "mode": "predict",
                "submission_id": "sub-predict-partial",
                "case_id": "case_running",
            },
        },
    )

    processed = tasks._process_predict_submissions()

    assert processed == 1
    payload = json.loads((Path(tasks.CONFIG.state_dir) / "submissions" / "sub-predict-partial.json").read_text(encoding="utf-8"))
    assert payload["state"] == "partial_failed"
    assert payload["summary"] == {"total": 2, "queued": 0, "running": 1, "success": 0, "failed": 1, "interrupted": 0}
    assert "report_json" not in payload
    assert "report_md" not in payload
    assert payload.get("report_status") != "pending"

    success_payload = {
        "stage_code": "SUCCESS",
        "artifacts": {"structure": str(running_case_dir / "POSCAR")},
        "results": {
            "prepare": {"case_id": "case_running"},
            "postprocess": {"tasks": []},
        },
    }
    (running_case_dir / "status" / "SUCCESS.json").write_text(
        json.dumps(success_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    running_payload = json.loads(fake_redis.hget(tasks.QUEUE_POST_WAITING, "wf-running") or "{}")
    fake_redis.hdel(tasks.QUEUE_POST_WAITING, "wf-running")
    running_payload["status"] = "completed"
    running_payload["results"] = success_payload["results"]
    running_payload["artifacts"] = success_payload["artifacts"]
    tasks._store_task(tasks.QUEUE_COMPLETED, "wf-running", running_payload)

    processed = tasks._process_predict_submissions()

    assert processed == 1
    payload = json.loads((Path(tasks.CONFIG.state_dir) / "submissions" / "sub-predict-partial.json").read_text(encoding="utf-8"))
    assert payload["state"] == "partial_failed"
    assert payload["summary"] == {"total": 2, "queued": 0, "running": 0, "success": 1, "failed": 1, "interrupted": 0}
    assert payload["report_status"] == "completed"
    assert Path(payload["report_json"]).exists()
    assert Path(payload["report_md"]).exists()


def test_predict_workflow_success_updates_submission_summary_immediately(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", tmp_path / "workflow_state")

    out_dir = tmp_path / "out"
    case_dir = out_dir / "cases" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)

    submission = {
        "id": "sub-predict-final",
        "kind": "submission",
        "state": "running",
        "workflow_ids": ["wf-done", "wf-final"],
        "cases": [
            {"case_id": "case_00", "workdir": str(out_dir / "cases" / "case_00"), "workflow_id": "wf-done"},
            {"case_id": "case_01", "workdir": str(case_dir), "workflow_id": "wf-final"},
        ],
        "summary": {"total": 2, "queued": 0, "running": 1, "success": 1, "failed": 0, "interrupted": 0},
        "terminal_workflow_states": {"wf-done": "success"},
        "config": {
            "mode": "predict",
            "out": str(out_dir),
        },
    }
    _write_submission_snapshot(tasks, submission)

    workflow_payload = {
        "task_id": "wf-final",
        "workdir": str(case_dir),
        "status": "submitted_to_postprocess",
        "status_log": [],
        "results": {},
        "artifacts": {},
        "workflow_params": {
            "mode": "predict",
            "submission_id": "sub-predict-final",
            "case_id": "case_01",
        },
    }
    tasks._store_task(tasks.QUEUE_POST_WAITING, "wf-final", workflow_payload)

    tasks._mark_task_success(
        "wf-final",
        from_queue=tasks.QUEUE_POST_WAITING,
        data=workflow_payload,
        final_message="workflow completed",
    )

    payload = json.loads((Path(tasks.CONFIG.state_dir) / "submissions" / "sub-predict-final.json").read_text(encoding="utf-8"))
    assert payload["state"] == "success"
    assert payload["summary"] == {"total": 2, "queued": 0, "running": 0, "success": 2, "failed": 0, "interrupted": 0}
    assert payload["terminal_workflow_states"] == {"wf-done": "success", "wf-final": "success"}
    assert payload["report_status"] == "pending"
    assert "report_json" not in payload


def test_interrupt_and_resume_submission_train_stage(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", tmp_path / "workflow_state")

    submission = {
        "id": "sub-train-control",
        "kind": "submission",
        "workflow_ids": [],
        "cases": [],
        "config": {
            "mode": "train",
            "nao_max": 14,
            "train_init": "fresh",
            "openmx_scf_max_iter": 100,
            "out": str(tmp_path / "out"),
        },
        "train": {
            "status": "training",
            "job_id": "train-job-1",
            "artifacts": {},
            "errors": [],
        },
    }
    _write_submission_snapshot(tasks, submission)

    monkeypatch.setattr(
        tasks.stage_job_manager,
        "cancel_job",
        lambda job_id, status="interrupted", reason=None: {
            "job_id": job_id,
            "job_type": "train",
            "state": status,
            "error": reason,
        },
    )

    interrupted = tasks.interrupt_submission_train("sub-train-control")
    resumed = tasks.resume_submission_train("sub-train-control")

    assert interrupted == {
        "submission_id": "sub-train-control",
        "status": "interrupted",
        "job_id": "train-job-1",
    }
    assert resumed == {
        "submission_id": "sub-train-control",
        "status": "resumed",
    }
    payload = json.loads((Path(tasks.CONFIG.state_dir) / "submissions" / "sub-train-control.json").read_text(encoding="utf-8"))
    assert payload["train"]["status"] == "waiting_for_prepare"
    assert "job_id" not in payload["train"]


def test_prepare_failure_fails_whole_train_submission(tmp_path: Path, monkeypatch) -> None:
    tasks = _import_tasks_with_fake_redis(tmp_path, monkeypatch)
    fake_redis = _FakeRedis()
    monkeypatch.setattr(tasks, "redis_client", fake_redis)
    monkeypatch.setattr(tasks, "WORKFLOW_SNAPSHOT_DIR", tmp_path / "workflow_state")
    monkeypatch.setattr(tasks, "_release_hot_infer_if_unused", lambda *args, **kwargs: None)

    out_dir = tmp_path / "out"
    failed_case_dir = out_dir / "cases" / "case_failed"
    pending_case_dir = out_dir / "cases" / "case_pending"
    failed_case_dir.mkdir(parents=True, exist_ok=True)
    pending_case_dir.mkdir(parents=True, exist_ok=True)

    submission = {
        "id": "sub-train-fail",
        "kind": "submission",
        "workflow_ids": ["wf-failed", "wf-pending"],
        "cases": [
            {"case_id": "case_failed", "workflow_id": "wf-failed", "workdir": str(failed_case_dir)},
            {"case_id": "case_pending", "workflow_id": "wf-pending", "workdir": str(pending_case_dir)},
        ],
        "config": {
            "mode": "train",
            "structures": str(tmp_path / "structures"),
            "nao_max": 14,
            "train_init": "fresh",
            "openmx_scf_max_iter": 100,
            "out": str(out_dir),
        },
        "train": {
            "status": "waiting_for_prepare",
            "job_id": None,
            "artifacts": {},
            "errors": [],
        },
    }
    _write_submission_snapshot(tasks, submission)

    _store_prepare_waiting_train_workflow(
        tasks,
        task_id="wf-failed",
        submission_id="sub-train-fail",
        workdir=failed_case_dir,
    )
    _store_prepare_waiting_train_workflow(
        tasks,
        task_id="wf-pending",
        submission_id="sub-train-fail",
        workdir=pending_case_dir,
    )

    failed_payload = json.loads(fake_redis.hget(tasks.QUEUE_PREPARE_WAITING, "wf-failed") or "{}")
    tasks._mark_task_failed(
        "wf-failed",
        queue_name=tasks.QUEUE_PREPARE_WAITING,
        data=failed_payload,
        stage_name="1/4: prepare",
        error="prepare crashed",
    )

    submission_payload = json.loads((Path(tasks.CONFIG.state_dir) / "submissions" / "sub-train-fail.json").read_text(encoding="utf-8"))
    assert submission_payload["train"]["status"] == "failed"
    assert submission_payload["train"]["cancelled_workflow_ids"] == ["wf-pending"]
    assert fake_redis.hget(tasks.QUEUE_INTERRUPTED, "wf-pending") is not None

    interrupted_payload = json.loads(fake_redis.hget(tasks.QUEUE_INTERRUPTED, "wf-pending") or "{}")
    assert interrupted_payload["status"] == "interrupted"
