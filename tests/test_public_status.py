from __future__ import annotations

from hambench.orchestrator.hot_infer import task_service_snapshot
from hambench.orchestrator.server import _active_submission_statuses, _public_workflow_status_payload


def test_public_workflow_status_payload_redacts_internal_details() -> None:
    status = {
        "id": "wf-1",
        "kind": "workflow",
        "state": "running",
        "queue": "hamgnn_waiting_tasks",
        "queue_status": "submitted_to_infer",
        "details": {
            "status": "submitted_to_infer",
            "workflow_params": {"case_id": "case_00"},
            "hot_infer_service": {"service_id": "svc-1"},
            "stage_jobs": {"infer": {"job_id": "job-1"}},
            "status_log": [
                {
                    "timestamp": 1.0,
                    "stage_name": "2/4: infer",
                    "message": "infer job submitted to hot gpu infer service",
                }
            ],
            "artifacts": {"prediction_hamiltonian": "/tmp/pred.npy"},
            "results": {"infer": {"case_id": "case_00"}},
        },
    }

    public = _public_workflow_status_payload(status)

    assert public["details"]["status"] == "submitted_to_infer"
    assert public["details"]["stage_name"] == "2/4: infer"
    assert public["details"]["message"] == "infer job submitted to hot gpu infer service"
    assert public["details"]["artifacts"] == {"prediction_hamiltonian": "/tmp/pred.npy"}
    assert public["details"]["results"] == {"infer": {"case_id": "case_00"}}
    assert "workflow_params" not in public["details"]
    assert "hot_infer_service" not in public["details"]
    assert "stage_jobs" not in public["details"]
    assert "status_log" not in public["details"]


def test_task_service_snapshot_omits_service_url() -> None:
    snapshot = task_service_snapshot(
        {
            "service_id": "svc-1",
            "service_key": "key-1",
            "model_path": "/tmp/model.pt",
            "device": "cuda",
            "partition": "auto",
            "gpus": 1,
            "cpus_per_task": 1,
            "mem_gb": None,
            "time_limit": None,
            "python_exec": "/usr/bin/python",
            "max_workers": 1,
            "bind_host": "0.0.0.0",
            "job_dir": "/tmp/job",
            "script_path": "/tmp/job.sh",
            "stdout_path": "/tmp/slurm.out",
            "stderr_path": "/tmp/slurm.err",
            "server_info_path": "/tmp/server.json",
            "created_at": 1.0,
            "updated_at": 2.0,
            "status": "ready",
            "service_url": "http://127.0.0.1:9999",
        }
    )

    assert snapshot is not None
    assert snapshot["service_id"] == "svc-1"
    assert snapshot["status"] == "ready"
    assert "service_url" not in snapshot


def test_active_submission_statuses_only_returns_non_terminal_items(monkeypatch) -> None:
    task_mod = object()

    monkeypatch.setattr(
        "hambench.orchestrator.server._iter_submission_snapshots",
        lambda _task_mod: [
            {"id": "sub-run-old"},
            {"id": "sub-queue-new"},
            {"id": "sub-done"},
            {"id": "sub-partial"},
        ],
    )

    statuses = {
        "sub-run-old": {
            "id": "sub-run-old",
            "state": "running",
            "created_at": 10.0,
            "summary": {"total": 2, "queued": 0, "running": 1, "success": 1, "failed": 0, "interrupted": 0},
            "config": {"out": "/tmp/run-old", "model": "/tmp/model-a.hamnet.pt"},
        },
        "sub-queue-new": {
            "id": "sub-queue-new",
            "state": "queued",
            "created_at": 20.0,
            "summary": {"total": 3, "queued": 3, "running": 0, "success": 0, "failed": 0, "interrupted": 0},
            "config": {"out": "/tmp/queue-new", "model": "/tmp/model-b.hamnet.pt"},
        },
        "sub-done": {
            "id": "sub-done",
            "state": "success",
            "created_at": 30.0,
            "summary": {"total": 1, "queued": 0, "running": 0, "success": 1, "failed": 0, "interrupted": 0},
            "config": {"out": "/tmp/done", "model": "/tmp/model-c.hamnet.pt"},
        },
        "sub-partial": {
            "id": "sub-partial",
            "state": "partial_failed",
            "created_at": 40.0,
            "summary": {"total": 4, "queued": 1, "running": 1, "success": 1, "failed": 1, "interrupted": 0},
            "config": {"out": "/tmp/partial", "model": "/tmp/model-d.hamnet.pt"},
        },
    }

    monkeypatch.setattr(
        "hambench.orchestrator.server._submission_status",
        lambda _task_mod, submission_id: statuses[submission_id],
    )

    items = _active_submission_statuses(task_mod)

    assert [item["id"] for item in items] == ["sub-partial", "sub-run-old", "sub-queue-new"]
    assert items[0]["summary"]["failed"] == 1
    assert items[1]["out"] == "/tmp/run-old"
    assert items[2]["state"] == "queued"
