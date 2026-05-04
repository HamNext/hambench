from __future__ import annotations

import json
from pathlib import Path

import yaml

from hambench.cluster.slurm import QueuedSlurmJob
from hambench.orchestrator.runtime import purge_runtime, start_runtime, stop_runtime
from hambench.orchestrator.runtime_bundle import BackendBundle, BundleConfig


def test_runtime_start_submits_slurm_bundle(tmp_path: Path, monkeypatch) -> None:
    runtime_dir = tmp_path / ".hambench_runtime"
    monkeypatch.setenv("HAMBENCH_RUNTIME_DIR", str(runtime_dir))
    monkeypatch.setattr("hambench.orchestrator.runtime._detect_bundle_partition", lambda: "chu")
    monkeypatch.setattr("hambench.orchestrator.runtime.purge_runtime", lambda: {"status": "purged"})

    monkeypatch.setattr("hambench.orchestrator.runtime.submit_sbatch", lambda script_path: "45678")
    monkeypatch.setattr(
        "hambench.orchestrator.runtime._wait_for_service_url",
        lambda layout, bundle_job_id, timeout_s: "http://c1:18888",
    )

    result = start_runtime()

    assert result["status"] == "started"
    assert result["url"] == "http://c1:18888"
    script_path = runtime_dir / "backend" / "backend_bundle.sbatch.sh"
    assert script_path.exists()
    script = script_path.read_text(encoding="utf-8")
    assert "#SBATCH --partition=" in script
    assert "#SBATCH --mem=" not in script
    assert "#SBATCH --time=" not in script
    assert "python -m hambench.orchestrator.runtime_bundle" in script

    payload = json.loads((runtime_dir / "backend" / "backend_state.json").read_text(encoding="utf-8"))
    assert payload["mode"] == "slurm_bundle"
    assert payload["bundle"]["job_id"] == "45678"


def test_runtime_stop_cancels_bundle_and_hot_infer(tmp_path: Path, monkeypatch) -> None:
    runtime_dir = tmp_path / ".hambench_runtime"
    backend_dir = runtime_dir / "backend"
    backend_dir.mkdir(parents=True, exist_ok=True)
    state_path = backend_dir / "backend_state.json"
    state_path.write_text(
        json.dumps({"mode": "slurm_bundle", "bundle": {"job_id": "45678"}}, ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setenv("HAMBENCH_RUNTIME_DIR", str(runtime_dir))

    cancelled: list[list[str]] = []

    def fake_run(command: list[str], **kwargs):
        cancelled.append(list(command))
        class _Result:
            returncode = 0
        return _Result()

    monkeypatch.setattr("hambench.orchestrator.runtime.subprocess.run", fake_run)
    monkeypatch.setattr("hambench.orchestrator.runtime.cancel_stage_jobs", lambda **kwargs: ["45679", "45680"])
    monkeypatch.setattr("hambench.orchestrator.runtime.cancel_hot_infer_services", lambda _path: ["56789"])

    result = stop_runtime()

    assert result["status"] == "stopped"
    assert ["scancel", "45678"] in cancelled
    assert "45679" in result["cancelled_jobs"]
    assert "45680" in result["cancelled_jobs"]
    assert "56789" in result["cancelled_jobs"]


def test_runtime_start_preserves_existing_state_dir(tmp_path: Path, monkeypatch) -> None:
    runtime_dir = tmp_path / ".hambench_runtime"
    state_dir = runtime_dir / "state"
    backend_dir = runtime_dir / "backend"
    preserved = state_dir / "keep.txt"
    preserved.parent.mkdir(parents=True, exist_ok=True)
    backend_dir.mkdir(parents=True, exist_ok=True)
    preserved.write_text("persist", encoding="utf-8")
    (backend_dir / "backend_state.json").write_text(
        json.dumps({"mode": "slurm_bundle", "bundle": {"job_id": "stale"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HAMBENCH_RUNTIME_DIR", str(runtime_dir))
    monkeypatch.setattr("hambench.orchestrator.runtime._detect_bundle_partition", lambda: "chu")
    monkeypatch.setattr("hambench.orchestrator.runtime.cancel_stage_jobs", lambda **kwargs: [])
    monkeypatch.setattr("hambench.orchestrator.runtime.cancel_hot_infer_services", lambda _path: [])
    monkeypatch.setattr("hambench.orchestrator.runtime.list_current_user_jobs", lambda: [])
    monkeypatch.setattr("hambench.orchestrator.runtime.submit_sbatch", lambda script_path: "45678")
    monkeypatch.setattr(
        "hambench.orchestrator.runtime._wait_for_service_url",
        lambda layout, bundle_job_id, timeout_s: "http://c1:18888",
    )

    result = start_runtime()

    assert result["status"] == "started"
    assert preserved.exists() is False
    payload = json.loads((backend_dir / "backend_state.json").read_text(encoding="utf-8"))
    assert payload["bundle"]["job_id"] == "45678"


def test_backend_bundle_uses_persistent_redis(tmp_path: Path, monkeypatch) -> None:
    config = BundleConfig(
        runtime_config_path=tmp_path / "config.yaml",
        project_root=tmp_path,
        package_root=tmp_path,
        runtime_dir=tmp_path,
        log_dir=tmp_path / "log",
        redis_dir=tmp_path / "redis",
        state_path=tmp_path / "backend" / "bundle_state.json",
        beat_schedule_path=tmp_path / "log" / "celerybeat-schedule",
        redis_host="127.0.0.1",
        redis_port=6381,
        redis_db=0,
        celery_concurrency=1,
    )
    bundle = BackendBundle(config)
    spawned: list[list[str]] = []

    class _Proc:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def poll(self):
            return None

    def fake_spawn(self, command: list[str], *, log_path: Path):
        spawned.append(list(command))
        return _Proc(pid=len(spawned))

    monkeypatch.setattr(BackendBundle, "_spawn", fake_spawn)
    monkeypatch.setattr(BackendBundle, "_wait_for_redis", lambda self, timeout_s: None)
    monkeypatch.setattr(BackendBundle, "_write_state_payload", lambda self: None)

    bundle.start()

    redis_cmd = spawned[0]
    assert "--appendonly" in redis_cmd
    assert redis_cmd[redis_cmd.index("--appendonly") + 1] == "yes"
    assert "--appendfsync" in redis_cmd
    assert redis_cmd[redis_cmd.index("--appendfsync") + 1] == "everysec"

    celery_cmd = spawned[1]
    assert "-s" in celery_cmd
    assert celery_cmd[celery_cmd.index("-s") + 1] == str(config.beat_schedule_path)
    assert spawned[2][-1] == str(config.runtime_config_path)


def test_runtime_start_omits_legacy_concurrency_config(tmp_path: Path, monkeypatch) -> None:
    runtime_dir = tmp_path / ".hambench_runtime"
    monkeypatch.setenv("HAMBENCH_RUNTIME_DIR", str(runtime_dir))
    monkeypatch.setattr("hambench.orchestrator.runtime._detect_bundle_partition", lambda: "chu")
    monkeypatch.setattr("hambench.orchestrator.runtime.purge_runtime", lambda: {"status": "purged"})
    monkeypatch.setattr("hambench.orchestrator.runtime.submit_sbatch", lambda script_path: "45678")
    monkeypatch.setattr(
        "hambench.orchestrator.runtime._wait_for_service_url",
        lambda layout, bundle_job_id, timeout_s: "http://c1:18888",
    )

    start_runtime()

    payload = yaml.safe_load((runtime_dir / "config.yaml").read_text(encoding="utf-8"))
    assert "concurrency" not in payload["orchestrator"]


def test_runtime_purge_removes_runtime_dir(tmp_path: Path, monkeypatch) -> None:
    runtime_dir = tmp_path / ".hambench_runtime"
    (runtime_dir / "state" / "workflow_state").mkdir(parents=True, exist_ok=True)
    (runtime_dir / "state" / "workflow_state" / "task.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HAMBENCH_RUNTIME_DIR", str(runtime_dir))
    monkeypatch.setattr("hambench.orchestrator.runtime.cancel_stage_jobs", lambda **kwargs: [])
    monkeypatch.setattr("hambench.orchestrator.runtime.cancel_hot_infer_services", lambda _path: [])
    monkeypatch.setattr("hambench.orchestrator.runtime.list_current_user_jobs", lambda: [])

    result = purge_runtime()

    assert result["status"] == "purged"
    assert runtime_dir.exists() is False


def test_runtime_stop_does_not_cancel_untracked_same_repo_stage_jobs(tmp_path: Path, monkeypatch) -> None:
    runtime_dir = tmp_path / ".hambench_runtime"
    backend_dir = runtime_dir / "backend"
    backend_dir.mkdir(parents=True, exist_ok=True)
    state_path = backend_dir / "backend_state.json"
    state_path.write_text(
        json.dumps({"mode": "slurm_bundle", "bundle": {"job_id": "45678"}}, ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setenv("HAMBENCH_RUNTIME_DIR", str(runtime_dir))

    cancelled: list[list[str]] = []

    def fake_run(command: list[str], **kwargs):
        cancelled.append(list(command))

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr("hambench.orchestrator.runtime.subprocess.run", fake_run)
    monkeypatch.setattr("hambench.orchestrator.runtime.cancel_stage_jobs", lambda **kwargs: [])
    monkeypatch.setattr("hambench.orchestrator.runtime.cancel_hot_infer_services", lambda _path: [])
    monkeypatch.setattr(
        "hambench.orchestrator.runtime.list_current_user_jobs",
        lambda: [
            QueuedSlurmJob(
                job_id="67890",
                name="hbstage_md_deadbeef",
                state="RUNNING",
                workdir=str(Path(__file__).resolve().parents[2]),
            ),
            QueuedSlurmJob(
                job_id="67891",
                name="hb_infer_deadbeef",
                state="RUNNING",
                workdir=str(Path(__file__).resolve().parents[2]),
            ),
        ],
    )

    result = stop_runtime()

    assert result["status"] == "stopped"
    assert ["scancel", "45678"] in cancelled
    assert ["scancel", "67890"] not in cancelled
    assert ["scancel", "67891"] not in cancelled
    assert "67890" not in result["cancelled_jobs"]
    assert "67891" not in result["cancelled_jobs"]
