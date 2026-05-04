from __future__ import annotations

import json
from pathlib import Path

import pytest

from hambench.cli import _infer_submit_command
from hambench.cli import _prepare_submit_payload
from hambench.cli import _select_workflow_artifacts
from hambench.cli import main
from hambench.api.submit_schema import normalize_submit_config


class _FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.text)


def test_prepare_submit_payload_resolves_whitelist_fields(tmp_path: Path) -> None:
    payload = _prepare_submit_payload(
        {
            "mode": "predict",
            "structures": "POSCAR",
            "model": "model.hamnet.pt",
            "out": "out",
        },
        base_dir=tmp_path,
    )

    assert payload == {
        "mode": "predict",
        "structures": str((tmp_path / "POSCAR").resolve()),
        "model": str((tmp_path / "model.hamnet.pt").resolve()),
        "out": str((tmp_path / "out").resolve()),
        "input_source": "structure",
        "supercell": [1, 1, 1],
        "molecular_dynamics": False,
    }


def test_prepare_submit_payload_parses_optional_fields(tmp_path: Path) -> None:
    payload = _prepare_submit_payload(
        {
            "mode": "predict",
            "structures": "POSCAR",
            "model": "model.hamnet.pt",
            "out": "out",
            "supercell": [2, "3", 4],
            "openmx_scf_max_iter": "12",
            "openmx_ncpus": "8",
            "molecular_dynamics": "true",
        },
        base_dir=tmp_path,
    )

    assert payload["openmx_scf_max_iter"] == 12
    assert payload["openmx_ncpus"] == 8
    assert payload["input_source"] == "structure"
    assert payload["supercell"] == [2, 3, 4]
    assert payload["molecular_dynamics"] is True


@pytest.mark.parametrize(
    "supercell,message",
    [
        ("2 2 2", "supercell must be a YAML list of exactly 3 positive integers"),
        ([2, 2], "supercell must contain exactly 3 integers"),
        ([2, 0, 2], "supercell\\[1\\] must be >= 1"),
    ],
)
def test_prepare_submit_payload_rejects_invalid_supercell(
    tmp_path: Path,
    supercell: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _prepare_submit_payload(
            {
                "mode": "predict",
                "structures": "POSCAR",
                "model": "model.hamnet.pt",
                "out": "out",
                "supercell": supercell,
            },
            base_dir=tmp_path,
        )


@pytest.mark.parametrize("model_name", ["model.pt", "model.pkl", "model.pickle"])
def test_prepare_submit_payload_rejects_non_hamnet_model_artifacts(tmp_path: Path, model_name: str) -> None:
    with pytest.raises(ValueError, match=r"model must end with '.hamnet.pt'"):
        _prepare_submit_payload(
            {
                "mode": "predict",
                "structures": "POSCAR",
                "model": model_name,
                "out": "out",
            },
            base_dir=tmp_path,
        )


@pytest.mark.parametrize(
    "extra_key,extra_value",
    [
        ("scheduler", "local"),
        ("backend", "openmx"),
        ("model_path", "model.hamnet.pt"),
        ("out_dir", "out"),
        ("openmx_ifscf", True),
        ("log_level", "DEBUG"),
        ("Molecular_Dynamics", True),
    ],
)
def test_prepare_submit_payload_rejects_unknown_keys(
    tmp_path: Path,
    extra_key: str,
    extra_value: object,
) -> None:
    with pytest.raises(ValueError, match=f"unknown config key\\(s\\): {extra_key}"):
        _prepare_submit_payload(
            {
                "mode": "predict",
                "structures": "POSCAR",
                "model": "model.hamnet.pt",
                "out": "out",
                extra_key: extra_value,
            },
            base_dir=tmp_path,
        )


def test_prepare_submit_payload_accepts_hamkit_tasks_and_options(tmp_path: Path) -> None:
    payload = _prepare_submit_payload(
        {
            "mode": "predict",
            "structures": "POSCAR",
            "model": "model.hamnet.pt",
            "out": "out",
            "hamkit_tasks": ["dos", "optical"],
            "hamkit_task_options": {
                "pdos": {"de": 0.05},
                "optical_conductivity": {"occ_band": "auto"},
            },
        },
        base_dir=tmp_path,
    )

    assert payload["hamkit_tasks"] == ["pdos", "optical_conductivity"]
    assert payload["hamkit_task_options"]["pdos"]["de"] == 0.05
    assert payload["hamkit_task_options"]["optical_conductivity"]["occ_band"] == "auto"


def test_prepare_submit_payload_accepts_infer_partition(tmp_path: Path) -> None:
    payload = _prepare_submit_payload(
        {
            "mode": "predict",
            "structures": "POSCAR",
            "model": "model.hamnet.pt",
            "out": "out",
            "infer_partition": "8-4090",
        },
        base_dir=tmp_path,
    )

    assert payload["infer_partition"] == "8-4090"


def test_prepare_submit_payload_accepts_md_options(tmp_path: Path) -> None:
    payload = _prepare_submit_payload(
        {
            "mode": "predict",
            "structures": "POSCAR",
            "model": "model.hamnet.pt",
            "out": "out",
            "molecular_dynamics": True,
            "md_temperature_values": "300, 325.5",
            "md_timestep_fs": "1.5",
            "md_warmup_steps": "50",
            "md_snapshot_interval_steps": "10",
            "md_snapshot_count": "2",
            "md_seed_base": "7",
            "md_lammps_exec": "bin/lmp",
            "md_potential_model": "models/mace.pt",
            "md_activate_command": "source activate md",
            "md_pythonpath": "/tmp/md-python",
        },
        base_dir=tmp_path,
    )

    assert payload["molecular_dynamics"] is True
    assert payload["md_temperature_values"] == [300.0, 325.5]
    assert payload["md_timestep_fs"] == 1.5
    assert payload["md_warmup_steps"] == 50
    assert payload["md_snapshot_interval_steps"] == 10
    assert payload["md_snapshot_count"] == 2
    assert payload["md_seed_base"] == 7
    assert payload["md_lammps_exec"] == str((tmp_path / "bin" / "lmp").resolve())
    assert payload["md_potential_model"] == str((tmp_path / "models" / "mace.pt").resolve())
    assert payload["md_activate_command"] == "source activate md"
    assert payload["md_pythonpath"] == "/tmp/md-python"


def test_cli_submit_posts_resolved_run_config(tmp_path: Path, monkeypatch, capsys) -> None:
    poscar_path = tmp_path / "POSCAR"
    poscar_path.write_text("Si\n", encoding="utf-8")
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_text("stub", encoding="utf-8")
    out_dir = tmp_path / "out"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "mode: predict",
                "structures: POSCAR",
                "model: model.hamnet.pt",
                "out: out",
                "",
            ]
        ),
        encoding="utf-8",
    )

    captured: dict[str, object] = {}

    def fake_post(url: str, *, timeout: float, json: dict | None = None, data: dict | None = None, files: dict | None = None) -> _FakeResponse:
        captured["url"] = url
        captured["json"] = json
        captured["data"] = data
        captured["files"] = files
        captured["timeout"] = timeout
        return _FakeResponse({"status": "accepted", "kind": "submission", "id": "sub123", "count": 1})

    monkeypatch.setattr("hambench.cli.load_server_url", lambda: "http://127.0.0.1:8010")
    monkeypatch.setattr("hambench.cli.requests.post", fake_post)
    monkeypatch.setattr("sys.argv", ["hambench", "submit", "--config", str(cfg_path)])

    ret = main()

    assert ret == 0
    assert captured["url"] == "http://127.0.0.1:8010/v1/submit"
    assert captured["timeout"] == 600.0
    assert captured["json"] is None
    payload = json.loads(captured["data"]["metadata"])
    assert isinstance(payload, dict)
    assert payload["config"] == {
        "mode": "predict",
        "structures": str(poscar_path.resolve()),
        "model": str(model_path.resolve()),
        "out": str(out_dir.resolve()),
        "input_source": "structure",
        "supercell": [1, 1, 1],
        "molecular_dynamics": False,
    }
    files = captured["files"]
    assert isinstance(files, dict)
    assert "bundle" in files
    assert "id: sub123" in capsys.readouterr().out


def test_cli_submit_rejects_wrapped_config_file(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "config:",
                "  mode: predict",
                "  structures: POSCAR",
                "  model: model.hamnet.pt",
                "  out: out",
                "",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("sys.argv", ["hambench", "submit", "--config", str(cfg_path)])

    with pytest.raises(ValueError, match="config file must contain submit config keys at top level"):
        main()


def test_cli_status_renders_submission_summary(monkeypatch, capsys) -> None:
    def fake_get(url: str, *, timeout: float) -> _FakeResponse:
        assert url == "http://127.0.0.1:8010/v1/status/sub123"
        assert timeout == 60.0
        return _FakeResponse(
            {
                "id": "sub123",
                "kind": "submission",
                "state": "running",
                "summary": {
                    "total": 2,
                    "queued": 0,
                    "running": 1,
                    "success": 1,
                    "failed": 0,
                    "interrupted": 0,
                },
                "config": {
                    "mode": "predict",
                    "out": "/tmp/out",
                    "model": "/tmp/model.hamnet.pt",
                },
                "report_md": "/tmp/out/report.md",
                "molecular_dynamics": {
                    "requested": True,
                    "applied": True,
                    "generated_cases": 2,
                    "temperature_count": 1,
                    "snapshot_count": 2,
                    "temperature_min": 300.0,
                    "temperature_max": 300.0,
                },
                "cases": [
                    {
                        "case_id": "case_00",
                        "workflow_id": "wf-ok",
                        "workdir": "/tmp/out/cases/case_00",
                        "md_temperature": 300.0,
                        "md_snapshot_label": "s00",
                    },
                    {
                        "case_id": "case_01",
                        "workflow_id": "wf-run",
                        "workdir": "/tmp/out/cases/case_01",
                        "md_temperature": 300.0,
                        "md_snapshot_label": "s01",
                    },
                ],
                "workflows": [
                    {
                        "id": "wf-ok",
                        "kind": "workflow",
                        "state": "success",
                        "details": {
                            "stage_name": "4/4: completed",
                            "message": "workflow completed",
                        },
                    },
                    {
                        "id": "wf-run",
                        "kind": "workflow",
                        "state": "running",
                        "details": {
                            "stage_name": "2/4: infer",
                            "message": "infer job submitted",
                        },
                    },
                ],
            }
        )

    monkeypatch.setattr("hambench.cli.load_server_url", lambda: "http://127.0.0.1:8010")
    monkeypatch.setattr("hambench.cli.requests.get", fake_get)
    monkeypatch.setattr("sys.argv", ["hambench", "status", "--sub_id", "sub123"])

    ret = main()
    output = capsys.readouterr().out

    assert ret == 0
    assert "Submission: sub123" in output
    assert "Mode: predict" in output
    assert "State: RUNNING" in output
    assert "Progress: total=2 success=1 failed=0 running=1 queued=0 interrupted=0" in output
    assert "Report: /tmp/out/report.md" in output
    assert "MD: applied, 2 cases, 1 temperature, 2 snapshots/temperature, 300K -> 300K" in output
    assert "CASE_ID" in output
    assert "SNAPSHOT" in output
    assert "JOB_ID" in output
    assert "wf-run" in output
    assert "case_01" in output


def test_select_workflow_artifacts_includes_berry_entries() -> None:
    artifacts = _select_workflow_artifacts(
        {
            "berry_heatmap_plot": "/tmp/berry_heatmaps.png",
            "task_berry": "/tmp/Out/Berry_Curvature",
        }
    )

    assert ("berry_heatmap", "/tmp/berry_heatmaps.png") in artifacts
    assert ("berry", "/tmp/Out/Berry_Curvature") in artifacts


def test_cli_status_without_id_lists_active_submissions(monkeypatch, capsys) -> None:
    def fake_get(url: str, *, timeout: float) -> _FakeResponse:
        assert url == "http://127.0.0.1:8010/v1/status"
        assert timeout == 60.0
        return _FakeResponse(
            {
                "kind": "submission_list",
                "count": 2,
                "items": [
                    {
                        "id": "sub-running",
                        "kind": "submission",
                        "state": "running",
                        "mode": "predict",
                        "summary": {
                            "total": 4,
                            "queued": 1,
                            "running": 2,
                            "success": 1,
                            "failed": 0,
                            "interrupted": 0,
                        },
                        "out": "/tmp/out-running",
                    },
                    {
                        "id": "sub-queued",
                        "kind": "submission",
                        "state": "queued",
                        "mode": "predict",
                        "summary": {
                            "total": 1,
                            "queued": 1,
                            "running": 0,
                            "success": 0,
                            "failed": 0,
                            "interrupted": 0,
                        },
                        "out": "/tmp/out-queued",
                    },
                ],
            }
        )

    monkeypatch.setattr("hambench.cli.load_server_url", lambda: "http://127.0.0.1:8010")
    monkeypatch.setattr("hambench.cli.requests.get", fake_get)
    monkeypatch.setattr("sys.argv", ["hambench", "status"])

    ret = main()
    output = capsys.readouterr().out

    assert ret == 0
    assert "Active submissions: 2" in output
    assert "SUB_ID" in output
    assert "sub-running" in output
    assert "RUNNING" in output
    assert "/tmp/out-running" in output
    assert "sub-queued" in output
    assert "QUEUED" in output


def test_cli_status_renders_job_summary(monkeypatch, capsys) -> None:
    def fake_get(url: str, *, timeout: float) -> _FakeResponse:
        assert url == "http://127.0.0.1:8010/v1/status/wf123"
        assert timeout == 60.0
        return _FakeResponse(
            {
                "id": "wf123",
                "kind": "workflow",
                "state": "running",
                "details": {
                    "status": "submitted_to_infer",
                    "stage_name": "2/4: infer",
                    "message": "infer job submitted to hot gpu infer service",
                    "structure_file_path": "/tmp/POSCAR",
                    "workdir": "/tmp/out/cases/case_00",
                    "artifacts": {
                        "graph_data": "/tmp/out/cases/case_00/infer/graph/graph_data.npz",
                        "prediction_hamiltonian": "/tmp/out/cases/case_00/infer/prediction/prediction_hamiltonian.npy",
                    },
                    "warnings": [{"code": "hot_infer_fallback", "message": "fallback to cold infer"}],
                },
            }
        )

    monkeypatch.setattr("hambench.cli.load_server_url", lambda: "http://127.0.0.1:8010")
    monkeypatch.setattr("hambench.cli.requests.get", fake_get)
    monkeypatch.setattr("sys.argv", ["hambench", "status", "--job_id", "wf123"])

    ret = main()
    output = capsys.readouterr().out

    assert ret == 0
    assert "Job: wf123" in output
    assert "State: RUNNING" in output
    assert "Stage: 2/4: infer" in output
    assert "Message: infer job submitted to hot gpu infer service" in output
    assert "Structure: /tmp/POSCAR" in output
    assert "Workdir: /tmp/out/cases/case_00" in output
    assert "graph_data: /tmp/out/cases/case_00/infer/graph/graph_data.npz" in output
    assert "prediction_hamiltonian: /tmp/out/cases/case_00/infer/prediction/prediction_hamiltonian.npy" in output
    assert "hot_infer_fallback: fallback to cold infer" in output


@pytest.mark.parametrize(
    "argv,kind,message",
    [
        (["hambench", "status", "--sub_id", "wf123"], "workflow", "wf123 is a job id; use --job_id"),
        (["hambench", "status", "--job_id", "sub123"], "submission", "sub123 is a submission id; use --sub_id"),
    ],
)
def test_cli_status_rejects_kind_mismatch(
    monkeypatch,
    argv: list[str],
    kind: str,
    message: str,
) -> None:
    def fake_get(url: str, *, timeout: float) -> _FakeResponse:
        assert timeout == 60.0
        item_id = url.rsplit("/", 1)[-1]
        return _FakeResponse({"id": item_id, "kind": kind, "state": "running"})

    monkeypatch.setattr("hambench.cli.load_server_url", lambda: "http://127.0.0.1:8010")
    monkeypatch.setattr("hambench.cli.requests.get", fake_get)
    monkeypatch.setattr("sys.argv", argv)

    with pytest.raises(RuntimeError, match=message):
        main()


def test_cli_status_old_id_option_is_removed(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["hambench", "status", "--id", "sub123"])

    with pytest.raises(SystemExit):
        main()


def test_cli_start_stop_resume_and_purge(monkeypatch, capsys) -> None:
    monkeypatch.setattr("hambench.cli.start_runtime", lambda: {"status": "started", "url": "http://127.0.0.1:8010"})
    monkeypatch.setattr("hambench.cli.purge_runtime", lambda: {"status": "purged"})
    calls: list[str] = []

    def fake_post(url: str, *, timeout: float) -> _FakeResponse:
        calls.append(url)
        assert timeout == 60.0
        return _FakeResponse({"status": "ok", "url": url})

    monkeypatch.setattr("hambench.cli.load_server_url", lambda: "http://127.0.0.1:8010")
    monkeypatch.setattr("hambench.cli.requests.post", fake_post)

    monkeypatch.setattr("sys.argv", ["hambench", "start"])
    assert main() == 0
    assert "status: started" in capsys.readouterr().out

    monkeypatch.setattr("sys.argv", ["hambench", "stop", "--id", "sub123"])
    assert main() == 0
    assert calls[-1] == "http://127.0.0.1:8010/v1/control/stop/sub123"

    monkeypatch.setattr("sys.argv", ["hambench", "resume", "--id", "sub123"])
    assert main() == 0
    assert calls[-1] == "http://127.0.0.1:8010/v1/control/resume/sub123"

    monkeypatch.setattr("sys.argv", ["hambench", "purge"])
    assert main() == 0
    assert "status: purged" in capsys.readouterr().out


def test_old_public_run_command_is_removed(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["hambench", "run"])
    with pytest.raises(SystemExit):
        main()


def test_infer_submit_command_accepts_whitelist_workflow() -> None:
    assert _infer_submit_command(
        {
            "mode": "predict",
            "structures": "/tmp/POSCAR",
            "model": "/tmp/model.hamnet.pt",
            "out": "/tmp/out",
        }
    ) == "workflow"


def test_cli_submit_command_rejects_unknown_request_keys() -> None:
    with pytest.raises(ValueError, match="unknown submit request key\\(s\\): command"):
        _infer_submit_command(
            {
                "config": {
                    "mode": "predict",
                    "structures": "/tmp/POSCAR",
                    "model": "/tmp/model.hamnet.pt",
                    "out": "/tmp/out",
                },
                "command": "submit",
            }
        )


@pytest.mark.parametrize(
    "payload,unknown_key",
    [
        ({"mode": "predict", "command": "infer", "structures": "/tmp/POSCAR", "model": "/tmp/model.hamnet.pt", "out": "/tmp/out"}, "command"),
        ({"mode": "predict", "dataset": "/tmp/data", "structures": "/tmp/POSCAR", "model": "/tmp/model.hamnet.pt", "out": "/tmp/out"}, "dataset"),
        ({"mode": "predict", "postprocess": {"graph_data_path": "/tmp/graph_data.npz"}, "structures": "/tmp/POSCAR", "model": "/tmp/model.hamnet.pt", "out": "/tmp/out"}, "postprocess"),
        ({"mode": "predict", "prepared_graph_data_path": "/tmp/graph_data.npz", "structures": "/tmp/POSCAR", "model": "/tmp/model.hamnet.pt", "out": "/tmp/out"}, "prepared_graph_data_path"),
        ({"mode": "predict", "prepare": {"structure_path": "/tmp/POSCAR"}, "structures": "/tmp/POSCAR", "model": "/tmp/model.hamnet.pt", "out": "/tmp/out"}, "prepare"),
    ],
)
def test_cli_submit_command_rejects_non_whitelist_payloads(payload: dict[str, object], unknown_key: str) -> None:
    with pytest.raises(ValueError, match=f"unknown config key\\(s\\): {unknown_key}"):
        _infer_submit_command(payload)


def test_prepare_submit_payload_resolves_train_fresh_submit(tmp_path: Path) -> None:
    payload = _prepare_submit_payload(
        {
            "mode": "train",
            "structures": "POSCAR",
            "nao_max": "14",
            "out": "out",
            "openmx_scf_max_iter": 100,
        },
        base_dir=tmp_path,
    )

    assert payload["mode"] == "train"
    assert payload["nao_max"] == 14
    assert payload["input_source"] == "structure"
    assert payload["openmx_scf_max_iter"] == 100
    assert "train_init" not in payload
    assert "openmx_nao_max" not in payload


def test_server_side_normalize_submit_config_keeps_internal_train_fields(tmp_path: Path) -> None:
    payload = normalize_submit_config(
        {
            "mode": "train",
            "structures": "POSCAR",
            "nao_max": "14",
            "out": "out",
            "openmx_scf_max_iter": 100,
        },
        base_dir=tmp_path,
    )

    assert payload["train_init"] == "fresh"
    assert payload["openmx_nao_max"] == 14


def test_prepare_submit_payload_rejects_train_without_positive_scf(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="train mode requires openmx_scf_max_iter > 0"):
        _prepare_submit_payload(
            {
                "mode": "train",
                "structures": "POSCAR",
                "nao_max": 14,
                "out": "out",
                "openmx_scf_max_iter": 0,
            },
            base_dir=tmp_path,
        )


def test_prepare_submit_payload_accepts_openmx_dft_source_without_openmx_options(tmp_path: Path) -> None:
    payload = _prepare_submit_payload(
        {
            "mode": "predict",
            "structures": "testset",
            "model": "model.hamnet.pt",
            "out": "out",
            "input_source": "openmx_dft",
        },
        base_dir=tmp_path,
    )

    assert payload["input_source"] == "openmx_dft"
    assert "openmx_scf_max_iter" not in payload
    assert "openmx_ncpus" not in payload
    assert "prepare_ntasks" not in payload
    assert "supercell" not in payload
    assert "molecular_dynamics" not in payload


def test_prepare_submit_payload_accepts_openmx_dft_train_without_scf_iter(tmp_path: Path) -> None:
    payload = _prepare_submit_payload(
        {
            "mode": "train",
            "structures": "testset",
            "nao_max": "14",
            "out": "out",
            "input_source": "openmx_dft",
        },
        base_dir=tmp_path,
    )

    assert payload["mode"] == "train"
    assert payload["input_source"] == "openmx_dft"
    assert payload["nao_max"] == 14
    assert "openmx_scf_max_iter" not in payload


@pytest.mark.parametrize(
    "extra_key,extra_value",
    [
        ("supercell", [1, 1, 1]),
        ("openmx_scf_max_iter", 1),
        ("openmx_ncpus", 8),
        ("prepare_ntasks", 1),
        ("molecular_dynamics", False),
        ("md_snapshot_count", 1),
    ],
)
def test_prepare_submit_payload_rejects_openmx_dft_with_unsupported_options(
    tmp_path: Path,
    extra_key: str,
    extra_value: object,
) -> None:
    payload = {
        "mode": "predict",
        "structures": "testset",
        "model": "model.hamnet.pt",
        "out": "out",
        "input_source": "openmx_dft",
        extra_key: extra_value,
    }
    with pytest.raises(ValueError, match=f"input_source=openmx_dft does not accept config key\\(s\\): {extra_key}"):
        _prepare_submit_payload(payload, base_dir=tmp_path)
