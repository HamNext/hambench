from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from hambench.runner.adapters import run_hamkit_postprocess


def _write_minimal_hamkit_inputs(tmp_path: Path) -> tuple[Path, Path]:
    prediction_path = tmp_path / "prediction_hamiltonian.npy"
    graph_path = tmp_path / "graph_data.npz"
    np.save(prediction_path, np.zeros((4, 14 * 14), dtype=np.float32))
    np.savez(
        graph_path,
        z=np.asarray([14, 14], dtype=np.int64),
        pos=np.zeros((2, 3), dtype=np.float32),
        edge_index=np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        nbr_shift=np.zeros((2, 3), dtype=np.float32),
        inv_edge_idx=np.asarray([1, 0], dtype=np.int64),
        cell=np.eye(3, dtype=np.float32),
        cell_shift=np.zeros((2, 3), dtype=np.int64),
    )
    return prediction_path, graph_path


def test_run_hamkit_postprocess_uses_case_local_subprocess(tmp_path: Path, monkeypatch) -> None:
    prediction_path, graph_path = _write_minimal_hamkit_inputs(tmp_path)
    output_dir = tmp_path / "physics"
    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        request_path = Path(cmd[cmd.index("--request") + 1])
        result_path = Path(cmd[cmd.index("--result") + 1])
        captured["cmd"] = list(cmd)
        captured["cwd"] = kwargs.get("cwd")
        captured["env"] = dict(kwargs.get("env") or {})
        captured["request"] = json.loads(request_path.read_text(encoding="utf-8"))
        result_path.write_text(
            json.dumps(
                {
                    "status": "success",
                    "result": {
                        "outputs": {"band": str(Path(kwargs["cwd"]).resolve() / "Out" / "Band_Structure")},
                        "report_path": str(Path(kwargs["cwd"]).resolve() / "report.json"),
                        "backend_used": "pyatb",
                    },
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("hambench.runner.adapters.subprocess.run", fake_run)

    result = run_hamkit_postprocess(
        prediction_hamiltonian_path=prediction_path,
        graph_data_path=graph_path,
        structure_path=None,
        output_dir=output_dir,
        ham_type="openmx",
        tasks=["band"],
        model_id="demo",
    )

    assert captured["cwd"] == str(output_dir.resolve())
    assert captured["request"] == {
        "prediction_hamiltonian_path": str(prediction_path.resolve()),
        "graph_data_path": str(graph_path.resolve()),
        "structure_path": None,
        "output_dir": str(output_dir.resolve()),
        "ham_type": "openmx",
        "tasks": ["band"],
        "model_id": "demo",
    }
    assert "hambench.runner.hamkit_worker" in list(captured["cmd"])
    repo_root = Path(__file__).resolve().parents[2]
    assert str((repo_root / "hambench").resolve()) in str(dict(captured["env"])["PYTHONPATH"])
    assert result.outputs["band"] == str(output_dir.resolve() / "Out" / "Band_Structure")
    assert result.report_path == (output_dir.resolve() / "report.json")
    assert result.backend_used == "pyatb"


def test_run_hamkit_postprocess_raises_on_subprocess_error(tmp_path: Path, monkeypatch) -> None:
    prediction_path, graph_path = _write_minimal_hamkit_inputs(tmp_path)

    def fake_run(cmd, **kwargs):
        result_path = Path(cmd[cmd.index("--result") + 1])
        result_path.write_text(
            json.dumps(
                {
                    "status": "failed",
                    "error": "MPI missing",
                    "traceback": "traceback text",
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr("hambench.runner.adapters.subprocess.run", fake_run)

    with pytest.raises(RuntimeError, match="MPI missing"):
        run_hamkit_postprocess(
            prediction_hamiltonian_path=prediction_path,
            graph_data_path=graph_path,
            structure_path=None,
            output_dir=tmp_path / "physics",
            ham_type="openmx",
            tasks=["band"],
            model_id="demo",
        )
