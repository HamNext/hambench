from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from flask import Flask

from hambench.orchestrator.server import _submit_workflows
from hambench.runner.prepare import CaseInput


class _FakeRedis:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}

    def hset(self, name: str, key: str, value: str) -> None:
        self.hashes.setdefault(name, {})[str(key)] = str(value)

    def hget(self, name: str, key: str) -> str | None:
        return self.hashes.get(name, {}).get(str(key))

    def hexists(self, name: str, key: str) -> bool:
        return str(key) in self.hashes.get(name, {})


class _FakeDelayResult:
    def __init__(self, task_id: str) -> None:
        self.id = task_id


class _FakeStartWorkflow:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def delay(self, *, structure_file_path: str, workflow_params: dict[str, object]) -> _FakeDelayResult:
        self.calls.append(
            {
                "structure_file_path": structure_file_path,
                "workflow_params": dict(workflow_params),
            }
        )
        return _FakeDelayResult(f"wf-{len(self.calls)}")


class _FakeThread:
    instances: list["_FakeThread"] = []

    def __init__(self, *, target, args, name: str, daemon: bool) -> None:
        self.target = target
        self.args = args
        self.name = name
        self.daemon = daemon
        self.started = False
        type(self).instances.append(self)

    def start(self) -> None:
        self.started = True

    def run_now(self) -> None:
        self.target(*self.args)


def test_submit_workflows_openmx_dft_expands_cases_asynchronously(tmp_path: Path, monkeypatch) -> None:
    _FakeThread.instances.clear()
    dataset_root = tmp_path / "testset"
    scf_dir = dataset_root / "material_a" / "snapshot_000"
    scf_dir.mkdir(parents=True, exist_ok=True)
    structure_path = scf_dir / "POSCAR"
    structure_path.write_text("Si\n", encoding="utf-8")

    discovered_case = CaseInput(
        case_id="material_a__snapshot_000",
        source_path=scf_dir,
        structure_path=structure_path,
        openmx_scf_dir=scf_dir,
        openmx_dat_file="openmx.dat",
        openmx_system_name="SystemName",
        input_source="openmx_dft",
    )
    monkeypatch.setattr(
        "hambench.orchestrator.server.iter_openmx_dft_cases",
        lambda structures: iter([discovered_case]),
    )
    monkeypatch.setattr("hambench.orchestrator.server.threading.Thread", _FakeThread)

    start_workflow = _FakeStartWorkflow()
    redis = _FakeRedis()
    task_mod = SimpleNamespace(
        start_workflow=start_workflow,
        redis_client=redis,
        state_dir=tmp_path / "state",
    )

    app = Flask(__name__)

    @app.get("/v1/status/<item_id>")
    def get_public_status(item_id: str):
        return {"id": item_id}

    with app.test_request_context():
        response = _submit_workflows(
            task_mod,
            {
                "mode": "predict",
                "structures": str(dataset_root),
                "model": str(tmp_path / "model.hamnet.pt"),
                "out": str(tmp_path / "results"),
                "input_source": "openmx_dft",
            },
        )

    assert response["status"] == "accepted"
    assert response["state"] == "expanding"
    assert response["count"] == 0
    assert len(start_workflow.calls) == 0
    assert len(_FakeThread.instances) == 1
    assert _FakeThread.instances[0].started is True

    submission_id = response["id"]
    initial = json.loads(redis.hget("workflow_submissions", submission_id) or "{}")
    assert initial["state"] == "expanding"
    assert initial["workflow_ids"] == []
    assert initial["expansion"]["status"] == "queued"

    _FakeThread.instances[0].run_now()

    assert len(start_workflow.calls) == 1
    call = start_workflow.calls[0]
    assert call["structure_file_path"] == str(structure_path.resolve())

    workflow_params = call["workflow_params"]
    assert workflow_params["input_source"] == "openmx_dft"
    assert workflow_params["molecular_dynamics"] is False
    assert workflow_params["structure_path"] == str(structure_path.resolve())
    assert workflow_params["openmx_scf_dir"] == str(scf_dir.resolve())
    assert workflow_params["openmx_dat_file"] == "openmx.dat"
    assert workflow_params["openmx_system_name"] == "SystemName"
    assert workflow_params["case_id"] == "material_a__snapshot_000"

    expanded = json.loads(redis.hget("workflow_submissions", submission_id) or "{}")
    assert expanded["state"] == "submitted"
    assert expanded["workflow_ids"] == ["wf-1"]
    assert expanded["cases"][0]["case_id"] == "material_a__snapshot_000"
    assert expanded["expansion"]["status"] == "completed"
    assert expanded["expansion"]["submitted"] == 1
