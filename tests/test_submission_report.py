from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hambench.integrations.hamnet import get_hamnet_schema_version
from hambench.orchestrator.server import SUBMISSION_HASH, _submission_status


class _DummyRedis:
    def __init__(self, payload: dict[str, dict[str, str]]) -> None:
        self.payload = payload

    def hget(self, name: str, key: str) -> str | None:
        return self.payload.get(name, {}).get(key)

    def hset(self, name: str, key: str, value: str) -> None:
        self.payload.setdefault(name, {})[key] = value


def test_submission_status_generates_aggregate_report(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "batch_out"
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo-model")

    case0_dir = out_dir / "cases" / "case_00"
    case1_dir = out_dir / "cases" / "case_01"
    for case_dir in (case0_dir, case1_dir):
        (case_dir / "postprocess" / "nn" / "Out" / "Band_Structure").mkdir(parents=True, exist_ok=True)
        (case_dir / "prepare" / "graph").mkdir(parents=True, exist_ok=True)
        (case_dir / "postprocess" / "nn" / "report.json").write_text("{}", encoding="utf-8")
        (case_dir / "POSCAR").write_text("Si\n", encoding="utf-8")
        (case_dir / "status").mkdir(parents=True, exist_ok=True)

    graph_data_path = case0_dir / "prepare" / "graph" / "graph_data.npz"
    np.savez(graph_data_path, z=np.array([14], dtype=np.int64))

    prediction = np.zeros((1, 14 * 14), dtype=np.float32)
    (case0_dir / "infer" / "prediction").mkdir(parents=True, exist_ok=True)
    np.save(case0_dir / "infer" / "prediction" / "prediction_hamiltonian.npy", prediction)

    graph_data = {
        "z": np.array([14], dtype=np.int64),
        "pos": np.zeros((1, 3), dtype=np.float32),
        "edge_index": np.zeros((2, 0), dtype=np.int64),
        "cell": np.eye(3, dtype=np.float32),
        "cell_shift": np.zeros((0, 3), dtype=np.int64),
        "nbr_shift": np.zeros((0, 3), dtype=np.float32),
        "inv_edge_idx": np.zeros((0,), dtype=np.int64),
        "nao_max": 14,
        "ham_type": "openmx",
        "units": {"energy": "Hartree", "length": "Bohr"},
        "schema_version": get_hamnet_schema_version(),
        "overlap": np.eye(14, dtype=np.float32).reshape(1, -1),
        "overlap_source": "openmx",
    }
    (case0_dir / "infer" / "graph").mkdir(parents=True, exist_ok=True)
    graph_data_path_pair = case0_dir / "infer" / "graph" / "graph_data.npz"
    np.savez(graph_data_path_pair, **graph_data)

    compare_dir = case0_dir / "postprocess" / "comparison" / "hamiltonian"
    compare_dir.mkdir(parents=True, exist_ok=True)
    compare_npz = compare_dir / "dft_hamiltonian_comparison.npz"
    np.savez(
        compare_npz,
        valid_mask=np.array([True, True], dtype=bool),
        relative_error=np.array([0.10, 0.20], dtype=np.float32),
    )
    compare_json = compare_dir / "dft_hamiltonian_comparison.json"
    dft_metrics = {
        "enabled": True,
        "relative_error_floor": 1.0e-8,
        "valid_elements": 2,
        "absolute_error_sum": 0.30,
        "absolute_error_squared_sum": 0.05,
        "relative_error_sum": 0.30,
        "absolute_error_mae": 0.15,
        "absolute_error_rmse": 0.158113883,
        "absolute_error_max": 0.20,
        "relative_error_mean": 0.15,
        "relative_error_median": 0.15,
        "relative_error_p95": 0.195,
        "relative_error_max": 0.20,
    }
    compare_json.write_text(json.dumps(dft_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    success_payload = {
        "stage_code": "SUCCESS",
        "artifacts": {
            "md_structure": str(case0_dir / "md" / "POSCAR"),
            "graph_data_npz": str(graph_data_path),
            "structure": str(case0_dir / "POSCAR"),
            "prediction_hamiltonian": str(case0_dir / "infer" / "prediction" / "prediction_hamiltonian.npy"),
            "graph_data": str(graph_data_path_pair),
            "task_band": str(case0_dir / "postprocess" / "nn" / "Out" / "Band_Structure"),
            "hamkit_report": str(case0_dir / "postprocess" / "nn" / "report.json"),
            "dft_hamiltonian_comparison_json": str(compare_json),
            "dft_hamiltonian_comparison_npz": str(compare_npz),
        },
        "results": {
            "md": {
                "temperature": 300.0,
                "temperature_label": "300K",
                "warmup_steps": 5000,
                "snapshot_interval_steps": 25,
                "snapshot_count": 2,
                "snapshot_index": 0,
                "snapshot_label": "s00",
                "timestep_fs": 2.0,
                "potential_name": "mace_universal",
                "structure_path": str(case0_dir / "md" / "POSCAR"),
            },
            "prepare": {
                "case_id": "case_00",
            },
            "postprocess": {
                "tasks": ["band"],
                "metrics": {
                    "dft_hamiltonian": dft_metrics,
                },
            },
        },
    }
    (case0_dir / "status" / "SUCCESS.json").write_text(
        json.dumps(success_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    failure_payload = {
        "stage_code": "FAILED",
        "stage_name": "2/4: infer",
        "details": "infer crashed",
        "workdir": str(case1_dir),
    }
    (case1_dir / "status" / "FAILURE.json").write_text(
        json.dumps(failure_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    submission = {
        "id": "sub123",
        "kind": "submission",
        "state": "submitted",
        "workflow_ids": ["wf-ok", "wf-fail"],
        "cases": [
            {
                "case_id": "case_00",
                "source_path": str(case0_dir / "POSCAR"),
                "workdir": str(case0_dir),
                "workflow_id": "wf-ok",
                "md_temperature": 300.0,
                "md_temperature_label": "300K",
                "md_snapshot_index": 0,
                "md_snapshot_label": "s00",
            },
            {
                "case_id": "case_01",
                "source_path": str(case1_dir / "POSCAR"),
                "workdir": str(case1_dir),
                "workflow_id": "wf-fail",
                "md_temperature": 300.0,
                "md_temperature_label": "300K",
                "md_snapshot_index": 1,
                "md_snapshot_label": "s01",
            },
        ],
        "config": {
            "out": str(out_dir),
            "model": str(model_path),
        },
        "molecular_dynamics": {
            "requested": True,
            "applied": True,
            "generated_cases": 2,
            "temperature_count": 1,
            "temperature_min": 300.0,
            "temperature_max": 300.0,
            "timestep_fs": 2.0,
            "warmup_steps": 5000,
            "snapshot_interval_steps": 25,
            "snapshot_count": 2,
            "potential": "mace_universal",
        },
    }
    redis_client = _DummyRedis({SUBMISSION_HASH: {"sub123": json.dumps(submission)}})
    task_mod = SimpleNamespace(redis_client=redis_client)

    workflows = {
        "wf-ok": {
            "id": "wf-ok",
            "state": "success",
            "queue": "completed_tasks",
            "details": {
                "status": "completed",
                "workflow_params": {"case_id": "case_00", "hamkit_tasks": ["band"]},
                "structure_file_path": str(case0_dir / "POSCAR"),
                "workdir": str(case0_dir),
                "warnings": [{"code": "hot_infer_fallback", "message": "fallback to cold infer"}],
                "artifacts": success_payload["artifacts"],
                "results": success_payload["results"],
            },
        },
        "wf-fail": {
            "id": "wf-fail",
            "state": "failed",
            "queue": "completed_tasks",
            "details": {
                "status": "failed",
                "workflow_params": {"case_id": "case_01", "hamkit_tasks": ["band"]},
                "structure_file_path": str(case1_dir / "POSCAR"),
                "workdir": str(case1_dir),
                "errors": [{"stage": "2/4: infer", "message": "infer crashed"}],
                "artifacts": {
                    "graph_data_npz": str(case1_dir / "prepare" / "graph" / "graph_data.npz"),
                },
            },
        },
    }

    def fake_workflow_status(_task_mod, workflow_id: str, *, allow_missing: bool):
        return workflows.get(workflow_id)

    monkeypatch.setattr("hambench.orchestrator.server._workflow_status", fake_workflow_status)

    response = _submission_status(task_mod, "sub123")

    assert response is not None
    assert response["state"] == "partial_failed"
    assert Path(response["report_json"]).exists()
    assert Path(response["report_md"]).exists()
    assert response["workflows"][0]["details"]["status"] == "completed"
    assert response["workflows"][0]["details"]["artifacts"] == success_payload["artifacts"]
    assert response["workflows"][0]["details"]["results"] == success_payload["results"]
    assert "workflow_params" not in response["workflows"][0]["details"]
    assert "status_log" not in response["workflows"][0]["details"]

    report = json.loads(Path(response["report_json"]).read_text(encoding="utf-8"))
    assert report["summary"]["total"] == 2
    assert report["summary"]["success"] == 1
    assert report["summary"]["failed"] == 1
    assert report["summary"]["warning_count"] == 1
    assert report["molecular_dynamics"]["applied"] is True
    assert report["molecular_dynamics"]["generated_cases"] == 2
    assert report["molecular_dynamics"]["temperature_count"] == 1
    assert report["metrics"]["dft_hamiltonian"]["enabled"] is True
    assert report["metrics"]["dft_hamiltonian"]["cases_compared"] == 1
    assert report["cases"][0]["status"] == "success"
    assert report["cases"][0]["molecular_dynamics"]["temperature"] == 300.0
    assert report["cases"][0]["molecular_dynamics"]["snapshot_label"] == "s00"
    assert report["cases"][1]["status"] == "failed"

    stored = json.loads(redis_client.hget(SUBMISSION_HASH, "sub123"))
    assert stored["report_json"] == response["report_json"]
    assert stored["report_md"] == response["report_md"]
    assert "workflows" not in stored


def test_submission_status_rewrites_existing_report(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "batch_out"
    case_dir = out_dir / "cases" / "case_00"
    (case_dir / "postprocess" / "nn" / "Out" / "Band_Structure").mkdir(parents=True, exist_ok=True)
    (case_dir / "postprocess" / "nn" / "report.json").write_text("{}", encoding="utf-8")
    (case_dir / "POSCAR").write_text("Si\n", encoding="utf-8")
    (case_dir / "status").mkdir(parents=True, exist_ok=True)

    success_payload = {
        "stage_code": "SUCCESS",
        "artifacts": {
            "structure": str(case_dir / "POSCAR"),
            "task_band": str(case_dir / "postprocess" / "nn" / "Out" / "Band_Structure"),
            "hamkit_report": str(case_dir / "postprocess" / "nn" / "report.json"),
        },
        "results": {
            "prepare": {
                "case_id": "case_00",
            },
            "postprocess": {
                "tasks": ["band"],
            },
        },
    }
    (case_dir / "status" / "SUCCESS.json").write_text(
        json.dumps(success_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (case_dir / "status" / "FAILURE.json").write_text(
        json.dumps(
            {
                "stage_code": "FAILED",
                "stage_name": "1/4: prepare",
                "details": "stale failure",
                "workdir": str(case_dir),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "report.json").write_text(json.dumps({"run_id": "stale", "summary": {"total": 999}}), encoding="utf-8")
    (out_dir / "report.md").write_text("stale\n", encoding="utf-8")

    submission = {
        "id": "sub456",
        "kind": "submission",
        "state": "submitted",
        "workflow_ids": ["wf-ok"],
        "cases": [
            {
                "case_id": "case_00",
                "source_path": str(case_dir / "POSCAR"),
                "workdir": str(case_dir),
                "workflow_id": "wf-ok",
            },
        ],
        "config": {
            "out": str(out_dir),
        },
        "report_json": str(out_dir / "report.json"),
        "report_md": str(out_dir / "report.md"),
    }
    redis_client = _DummyRedis({SUBMISSION_HASH: {"sub456": json.dumps(submission)}})
    task_mod = SimpleNamespace(redis_client=redis_client)

    workflows = {
        "wf-ok": {
            "id": "wf-ok",
            "state": "success",
            "queue": "completed_tasks",
            "details": {
                "status": "completed",
                "workflow_params": {"case_id": "case_00", "hamkit_tasks": ["band"]},
                "structure_file_path": str(case_dir / "POSCAR"),
                "workdir": str(case_dir),
                "artifacts": success_payload["artifacts"],
                "results": success_payload["results"],
            },
        },
    }

    def fake_workflow_status(_task_mod, workflow_id: str, *, allow_missing: bool):
        return workflows.get(workflow_id)

    monkeypatch.setattr("hambench.orchestrator.server._workflow_status", fake_workflow_status)

    response = _submission_status(task_mod, "sub456")

    assert response is not None
    report = json.loads(Path(response["report_json"]).read_text(encoding="utf-8"))
    assert report["run_id"] == "sub456"
    assert report["summary"]["total"] == 1
    assert report["cases"][0]["errors"] == []
