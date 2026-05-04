from __future__ import annotations

import json
from pathlib import Path

import hambench.service.jobs as jobs_mod

from hambench.service.jobs import StageJobManager, cancel_stage_jobs


def test_cancel_stage_jobs_cascades_active_slurm_jobs(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "stage_state"
    jobs_dir = state_dir / "jobs"
    active_dir = jobs_dir / "job-active"
    active_dir.mkdir(parents=True, exist_ok=True)
    finished_dir = jobs_dir / "job-finished"
    finished_dir.mkdir(parents=True, exist_ok=True)

    active_record = {
        "job_id": "job-active",
        "job_type": "md",
        "state": "running",
        "created_at": "2026-03-13T09:00:00",
        "updated_at": "2026-03-13T09:00:00",
        "job_dir": str(active_dir),
        "spec_path": str(active_dir / "spec.json"),
        "request_path": str(active_dir / "request.json"),
        "result_path": str(active_dir / "result.json"),
        "slurm_job_id": "12345",
        "slurm_state": "RUNNING",
    }
    finished_record = {
        "job_id": "job-finished",
        "job_type": "prepare",
        "state": "success",
        "created_at": "2026-03-13T09:00:00",
        "updated_at": "2026-03-13T09:00:00",
        "job_dir": str(finished_dir),
        "spec_path": str(finished_dir / "spec.json"),
        "request_path": str(finished_dir / "request.json"),
        "result_path": str(finished_dir / "result.json"),
        "slurm_job_id": "99999",
        "slurm_state": "COMPLETED",
    }
    (active_dir / "job.json").write_text(json.dumps(active_record, ensure_ascii=False, indent=2), encoding="utf-8")
    (finished_dir / "job.json").write_text(json.dumps(finished_record, ensure_ascii=False, indent=2), encoding="utf-8")

    cancelled: list[list[str]] = []

    def fake_run(command: list[str], **kwargs):
        cancelled.append(list(command))

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr(jobs_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(jobs_mod, "query_slurm_states", lambda job_ids: {str(job_id): "RUNNING" for job_id in job_ids})

    cancelled_jobs = cancel_stage_jobs(state_dir=state_dir, base_dir=tmp_path)

    assert cancelled_jobs == ["12345"]
    assert ["scancel", "12345"] in cancelled

    manager = StageJobManager(state_dir=state_dir, base_dir=tmp_path)
    active = manager.get_job("job-active")
    finished = manager.get_job("job-finished")
    assert active["state"] == "failed"
    assert active["error"] == "cancelled by hambench stop"
    assert finished["state"] == "success"


def test_stage_job_slurm_script_loads_module(tmp_path: Path) -> None:
    manager = StageJobManager(
        state_dir=tmp_path / "stage_state",
        base_dir=tmp_path,
        default_slurm={"partition": "chu"},
    )
    script_path = tmp_path / "job.sbatch.sh"
    spec_path = tmp_path / "spec.json"
    result_path = tmp_path / "result.json"
    stdout_path = tmp_path / "slurm.out"
    stderr_path = tmp_path / "slurm.err"

    manager._write_slurm_script(
        script_path=script_path,
        spec_path=spec_path,
        result_path=result_path,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        job_name="hbstage_demo",
        slurm_options={"module": "compiler/oneAPI/2024.2.1"},
    )

    text = script_path.read_text(encoding="utf-8")
    assert "module purge >/dev/null 2>&1 || true" in text
    assert "module load compiler/oneAPI/2024.2.1" in text
    assert "run-stage" not in text
    assert "from hambench.service.operations import run_stage_job_from_paths" in text
    assert "#SBATCH --mem=" not in text
    assert "#SBATCH --time=" not in text


def test_stage_job_missing_slurm_state_eventually_fails(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "stage_state"
    jobs_dir = state_dir / "jobs"
    missing_dir = jobs_dir / "job-missing"
    missing_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "job_id": "job-missing",
        "job_type": "postprocess",
        "state": "running",
        "created_at": "2026-03-13T09:00:00",
        "updated_at": "2026-03-13T09:00:00",
        "started_at": "2026-03-13T09:00:00",
        "job_dir": str(missing_dir),
        "spec_path": str(missing_dir / "spec.json"),
        "request_path": str(missing_dir / "request.json"),
        "result_path": str(missing_dir / "result.json"),
        "slurm_job_id": "12345",
        "slurm_state": "RUNNING",
    }
    (missing_dir / "job.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    monkeypatch.setattr(jobs_mod, "query_slurm_states", lambda job_ids: {})

    manager = StageJobManager(state_dir=state_dir, base_dir=tmp_path)
    payload = manager.get_job("job-missing")

    assert payload["state"] == "failed"
    assert payload["error"] == jobs_mod.MISSING_SLURM_STATE_ERROR
    assert payload["finished_at"] is not None


def test_stage_job_missing_slurm_state_respects_grace_period(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "stage_state"
    jobs_dir = state_dir / "jobs"
    missing_dir = jobs_dir / "job-recent"
    missing_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "job_id": "job-recent",
        "job_type": "infer",
        "state": "submitted",
        "created_at": "2099-03-13T09:00:00",
        "updated_at": "2099-03-13T09:00:00",
        "job_dir": str(missing_dir),
        "spec_path": str(missing_dir / "spec.json"),
        "request_path": str(missing_dir / "request.json"),
        "result_path": str(missing_dir / "result.json"),
        "slurm_job_id": "67890",
        "slurm_state": "PENDING",
    }
    (missing_dir / "job.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    monkeypatch.setattr(jobs_mod, "query_slurm_states", lambda job_ids: {})

    manager = StageJobManager(state_dir=state_dir, base_dir=tmp_path)
    payload = manager.get_job("job-recent")

    assert payload["state"] == "submitted"
    assert payload["error"] is None
