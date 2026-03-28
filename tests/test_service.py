from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hambench.runner.adapters import HamkitRunResult
from hambench.service.operations import run_stage_job


def test_stage_postprocess_job_emits_dft_comparison_outputs(tmp_path: Path, monkeypatch) -> None:
    prediction = tmp_path / "prediction_hamiltonian.npy"
    dft_h = np.full((1, 14 * 14), 2.0, dtype=np.float32)
    pred_h = dft_h.copy()
    pred_h[:, 0] += 0.5
    np.save(prediction, pred_h)

    raw_graph = {
        "z": np.array([14], dtype=np.int64),
        "edge_index": np.zeros((2, 0), dtype=np.int64),
        "hamiltonian": dft_h,
    }
    raw_graph_path = tmp_path / "graph_data_raw.npz"
    np.savez(raw_graph_path, **raw_graph)

    graph_data_path = tmp_path / "graph_data.npz"
    np.savez(graph_data_path, dummy=np.array([1], dtype=np.int64))

    structure = tmp_path / "POSCAR"
    structure.write_text("Si\n1.0\n1 0 0\n0 1 0\n0 0 1\nSi\n1\nDirect\n0 0 0\n", encoding="utf-8")

    def fake_hamkit_postprocess(**kwargs):
        output_dir = Path(kwargs["output_dir"])
        band_dir = output_dir / "Out" / "Band_Structure"
        band_dir.mkdir(parents=True, exist_ok=True)
        x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        is_dft = str(kwargs.get("model_id")) == "openmx_dft"
        fermi = -2.8 if is_dft else -2.6
        bands = np.array(
            [
                [-3.0, -2.4, -1.9, -1.2],
                [-2.8, -2.2, -1.7, -1.0],
                [-2.9, -2.1, -1.8, -1.1],
            ],
            dtype=np.float64,
        )
        if is_dft:
            bands = bands - 0.15
        np.savetxt(band_dir / "band.dat", bands)
        np.savetxt(band_dir / "x_coor_array.dat", x)
        (band_dir / "high_symmetry_kpoint.dat").write_text(
            "# label x dx dy dz n\nG 0.0 0 0 0 1\nX 1.0 0.5 0 0 1\n",
            encoding="utf-8",
        )
        (band_dir / "band_info.dat").write_text(
            "\n".join(
                [
                    f"             Fermi Energy (eV):   {fermi:.4f}",
                    "",
                    "                 Band gap (eV):    0.7000",
                    "        Eigenvalue of VBM (eV):   -2.1000",
                    "        Eigenvalue of CBM (eV):   -1.4000",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        report_path = output_dir / "report.json"
        report_path.write_text("{}", encoding="utf-8")
        return HamkitRunResult(
            outputs={"band": str(band_dir)},
            report_path=report_path,
            backend_used="pyatb",
        )

    monkeypatch.setattr("hambench.service.operations.run_hamkit_postprocess", fake_hamkit_postprocess)

    result = run_stage_job(
        {
            "job_type": "postprocess",
            "base_dir": str(tmp_path),
            "job_dir": str(tmp_path / "job"),
            "payload": {
                "prediction_hamiltonian_path": str(prediction),
                "graph_data_path": str(graph_data_path),
                "raw_graph_data_path": str(raw_graph_path),
                "structure_path": str(structure),
                "output_dir": str(tmp_path / "physics"),
                "tasks": ["band"],
                "ham_type": "openmx",
                "model_id": "test_model.pkl",
                "openmx_scf_max_iter": 100,
            },
        }
    )

    assert result["status"] == "success"
    payload = result["result"]
    artifacts = payload["artifacts"]
    assert Path(artifacts["dft_hamiltonian_reference"]).exists()
    assert Path(artifacts["dft_hamiltonian_comparison_json"]).exists()
    assert Path(artifacts["dft_hamiltonian_comparison_npz"]).exists()
    assert Path(artifacts["hamiltonian_heatmap_plot"]).exists()
    assert Path(artifacts["hamiltonian_scatter_plot"]).exists()
    assert Path(artifacts["hamkit_dft_report"]).exists()
    assert Path(artifacts["hamkit_dft_band"]).exists()
    assert Path(artifacts["band_comparison_plot"]).exists()
    assert Path(artifacts["band_overlay_plot"]).exists()
    assert payload["metrics"]["dft_hamiltonian"]["enabled"] is True


def test_stage_postprocess_job_emits_dft_berry_outputs(tmp_path: Path, monkeypatch) -> None:
    prediction = tmp_path / "prediction_hamiltonian.npy"
    np.save(prediction, np.full((1, 14 * 14), 1.0, dtype=np.float32))

    raw_graph = {
        "z": np.array([14], dtype=np.int64),
        "edge_index": np.zeros((2, 0), dtype=np.int64),
        "hamiltonian": np.full((1, 14 * 14), 1.0, dtype=np.float32),
    }
    raw_graph_path = tmp_path / "graph_data_raw.npz"
    np.savez(raw_graph_path, **raw_graph)

    graph_data_path = tmp_path / "graph_data.npz"
    np.savez(graph_data_path, dummy=np.array([1], dtype=np.int64))

    structure = tmp_path / "POSCAR"
    structure.write_text("Si\n1.0\n1 0 0\n0 1 0\n0 0 1\nSi\n1\nDirect\n0 0 0\n", encoding="utf-8")

    def fake_hamkit_postprocess(**kwargs):
        output_dir = Path(kwargs["output_dir"])
        is_dft = str(kwargs.get("model_id")) == "openmx_dft"
        outputs: dict[str, str] = {}
        if "berry" in kwargs["tasks"]:
            berry_dir = output_dir / "Out" / "Berry_Curvature"
            berry_dir.mkdir(parents=True, exist_ok=True)
            kpt = np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.5, 0.0],
                    [0.5, 0.0, 0.0],
                    [0.5, 0.5, 0.0],
                ],
                dtype=np.float64,
            )
            omega = np.zeros((4, 3), dtype=np.float64)
            omega[:, 2] = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
            if not is_dft:
                omega[:, 2] = omega[:, 2] + 0.2
            np.savetxt(berry_dir / "kpt.dat", kpt, fmt="%.8f")
            np.savetxt(berry_dir / "berry_curvature.dat", omega, fmt="%.8f")
            outputs["berry"] = str(berry_dir)
        report_path = output_dir / "report.json"
        report_path.write_text("{}", encoding="utf-8")
        return HamkitRunResult(
            outputs=outputs,
            report_path=report_path,
            backend_used="pyatb",
        )

    monkeypatch.setattr("hambench.service.operations.run_hamkit_postprocess", fake_hamkit_postprocess)

    result = run_stage_job(
        {
            "job_type": "postprocess",
            "base_dir": str(tmp_path),
            "job_dir": str(tmp_path / "job"),
            "payload": {
                "prediction_hamiltonian_path": str(prediction),
                "graph_data_path": str(graph_data_path),
                "raw_graph_data_path": str(raw_graph_path),
                "structure_path": str(structure),
                "output_dir": str(tmp_path / "physics"),
                "tasks": ["berry"],
                "ham_type": "openmx",
                "model_id": "test_model.hamnet.pt",
                "openmx_scf_max_iter": 100,
            },
        }
    )

    assert result["status"] == "success"
    payload = result["result"]
    artifacts = payload["artifacts"]
    assert Path(artifacts["hamkit_dft_report"]).exists()
    assert Path(artifacts["hamkit_dft_berry"]).exists()
    assert Path(artifacts["dft_berry_comparison_json"]).exists()
    assert Path(artifacts["dft_berry_comparison_npz"]).exists()
    assert Path(artifacts["berry_heatmap_plot"]).exists()
    assert payload["metrics"]["dft_berry"]["enabled"] is True


@pytest.mark.parametrize(
    "job_type",
    [
        "prepare",
        "infer",
    ],
)
def test_stage_prepare_and_infer_require_structure_path(
    tmp_path: Path,
    job_type: str,
) -> None:
    model_path = tmp_path / "demo_model.hamnet.pt"
    model_path.write_text("stub", encoding="utf-8")

    payload = {
        "output_dir": str(tmp_path / "out"),
    }
    if job_type == "infer":
        payload["model"] = str(model_path)

    with pytest.raises(ValueError, match="requires structure_path"):
        run_stage_job(
            {
                "job_type": job_type,
                "base_dir": str(tmp_path),
                "job_dir": str(tmp_path / "job"),
                "payload": payload,
            }
        )


def test_stage_infer_clears_existing_output_dir_by_default(
    tmp_path: Path,
    monkeypatch,
    hamnet_demo_fixture: dict[str, Path],
    mock_openmx_prepare,
) -> None:
    mock_openmx_prepare(monkeypatch, "hambench.service.operations.prepare_case")
    output_dir = tmp_path / "infer_out"
    output_dir.mkdir(parents=True, exist_ok=True)
    stale_file = output_dir / "stale.txt"
    stale_file.write_text("old", encoding="utf-8")

    result = run_stage_job(
        {
            "job_type": "infer",
            "base_dir": str(tmp_path),
            "job_dir": str(tmp_path / "job"),
            "payload": {
                "model": str(hamnet_demo_fixture["model_path"]),
                "structure_path": str(hamnet_demo_fixture["structure_path"]),
                "output_dir": str(output_dir),
            },
        }
    )

    assert result["status"] == "success"
    assert not stale_file.exists()
