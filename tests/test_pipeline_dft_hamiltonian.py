from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hambench.report.writer import write_run_report
from hambench.runner.adapters import _rewrite_band_outputs_midgap
from hambench.runner.pipeline import (
    _compute_band_comparison_limits,
    _compare_with_dft_berry_curvature,
    _aggregate_dft_hamiltonian_metrics,
    _compare_with_dft_hamiltonian,
    _write_band_comparison_plot,
    _write_band_overlay_plot,
    _plot_band_lines,
)


def test_compare_with_dft_hamiltonian_masks_basis_and_writes_artifacts(tmp_path: Path) -> None:
    nao_max = 14
    block_dim = nao_max * nao_max
    dft_h = np.full((1, block_dim), 2.0, dtype=np.float32)
    pred_h = np.full((1, block_dim), 99.0, dtype=np.float32)

    valid_cols = np.array([0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dtype=np.int64)
    valid_flat = np.array([row * nao_max + col for row in valid_cols for col in valid_cols], dtype=np.int64)
    pred_h[0, valid_flat] = dft_h[0, valid_flat] + 0.5

    comparison = _compare_with_dft_hamiltonian(
        raw_graph={
            "z": np.array([14], dtype=np.int64),
            "edge_index": np.zeros((2, 0), dtype=np.int64),
            "hamiltonian": dft_h,
        },
        prediction_h=pred_h,
        ham_type="openmx",
        out_dir=tmp_path / "compare",
    )

    metrics = comparison["metrics"]
    assert metrics["enabled"] is True
    assert metrics["valid_elements"] == 169
    assert metrics["on_site_valid_elements"] == 169
    assert metrics["off_site_valid_elements"] == 0
    assert metrics["absolute_error_mae"] == 0.5
    assert metrics["relative_error_mean"] == 0.25
    assert Path(comparison["heatmap_path"]).exists()
    assert Path(comparison["scatter_path"]).exists()

    with np.load(comparison["npz_path"], allow_pickle=False) as npz:
        valid_mask = np.asarray(npz["valid_mask"], dtype=bool)
        abs_error = np.asarray(npz["absolute_error"], dtype=np.float32)
        rel_error = np.asarray(npz["relative_error"], dtype=np.float32)

    assert valid_mask.shape == (1, block_dim)
    assert int(np.count_nonzero(valid_mask)) == 169
    assert np.allclose(abs_error[valid_mask], 0.5)
    assert np.allclose(rel_error[valid_mask], 0.25)
    assert np.isnan(abs_error[~valid_mask]).all()
    assert np.isnan(rel_error[~valid_mask]).all()

    aggregated = _aggregate_dft_hamiltonian_metrics(
        [
            {
                "metrics": {"dft_hamiltonian": metrics},
                "artifacts": {"dft_hamiltonian_comparison_npz": str(comparison["npz_path"])},
            }
        ]
    )
    assert aggregated["enabled"] is True
    assert aggregated["cases_compared"] == 1
    assert aggregated["valid_elements"] == 169
    assert aggregated["absolute_error_mae"] == 0.5
    assert aggregated["relative_error_mean"] == 0.25
    assert aggregated["relative_error_median"] == 0.25
    assert aggregated["relative_error_p95"] == 0.25


def test_write_run_report_includes_dft_hamiltonian_section(tmp_path: Path) -> None:
    report = {
        "run_id": "demo",
        "backend": "openmx",
        "model": {"name": "demo.hamnet.pt"},
        "summary": {"total": 1, "success": 1, "failed": 0},
        "metrics": {
            "p0": {
                "nan_count": 0,
                "inf_count": 0,
                "predict_fail_count": 0,
                "band_fail_count": 0,
                "diag_fail_count": 0,
                "overlap_anomaly_ratio": 0.0,
            },
            "dft_hamiltonian": {
                "enabled": True,
                "cases_compared": 1,
                "valid_elements": 169,
                "absolute_error_mae": 0.5,
                "absolute_error_rmse": 0.5,
                "absolute_error_max": 0.5,
                "relative_error_mean": 0.25,
                "relative_error_median": 0.25,
                "relative_error_p95": 0.25,
                "relative_error_max": 0.25,
            },
            "dft_berry": {
                "enabled": True,
                "cases_compared": 1,
                "component": "Omega_z",
                "slice_axis": "kz",
                "slice_value": 0.0,
                "compared_points": 4,
                "absolute_error_mae": 0.1,
                "absolute_error_rmse": 0.1,
                "absolute_error_max": 0.1,
                "signed_error_mean": 0.1,
                "correlation_mean": 1.0,
            },
        },
        "cases": [
            {
                "case_id": "Si",
                "status": "success",
                "source": "POSCAR",
                "artifacts": {
                    "graph_data_npz": "graph.npz",
                    "prediction_hamiltonian": "pred.npy",
                    "dft_hamiltonian_comparison_json": "compare.json",
                    "dft_hamiltonian_comparison_npz": "compare.npz",
                    "hamiltonian_heatmap_plot": "hamiltonian_heatmaps.png",
                    "hamiltonian_scatter_plot": "hamiltonian_scatter.png",
                    "dft_berry_comparison_json": "berry_compare.json",
                    "dft_berry_comparison_npz": "berry_compare.npz",
                    "berry_heatmap_plot": "berry_heatmaps.png",
                    "hamkit_dft_berry": "Out/Berry_Curvature",
                    "band_comparison_plot": "band_comparison.png",
                    "band_overlay_plot": "band_overlay.png",
                },
                "metrics": {
                    "dft_hamiltonian": {
                        "enabled": True,
                        "valid_elements": 169,
                        "absolute_error_mae": 0.5,
                        "relative_error_mean": 0.25,
                        "relative_error_p95": 0.25,
                    },
                    "dft_berry": {
                        "enabled": True,
                        "component": "Omega_z",
                        "slice_value": 0.0,
                        "absolute_error_mae": 0.1,
                        "absolute_error_rmse": 0.1,
                        "correlation": 1.0,
                    },
                },
                "errors": [],
            }
        ],
    }

    _, md_path = write_run_report(tmp_path, report)
    markdown = md_path.read_text(encoding="utf-8")
    assert "## DFT Hamiltonian Comparison" in markdown
    assert "## DFT Berry Curvature Comparison" in markdown
    assert "- relative_error_p95: 0.25" in markdown
    assert "- dft_reference_compare: `compare.json`" in markdown
    assert "- dft_reference_compare_npz: `compare.npz`" in markdown
    assert "- hamiltonian_heatmap_plot: `hamiltonian_heatmaps.png`" in markdown
    assert "- hamiltonian_scatter_plot: `hamiltonian_scatter.png`" in markdown
    assert "- berry_heatmap_plot: `berry_heatmaps.png`" in markdown
    assert "- band_comparison_plot: `band_comparison.png`" in markdown
    assert "- band_overlay_plot: `band_overlay.png`" in markdown
    assert "- dft_berry_compare: `berry_compare.json`" in markdown
    assert "- dft_berry_compare_npz: `berry_compare.npz`" in markdown

    json_payload = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert json_payload["metrics"]["dft_hamiltonian"]["enabled"] is True
    assert json_payload["metrics"]["dft_berry"]["enabled"] is True


def test_compare_with_dft_berry_curvature_uses_kz_zero_slice(tmp_path: Path) -> None:
    def _write_berry_dir(base: Path, values: np.ndarray) -> Path:
        berry_dir = base / "Out" / "Berry_Curvature"
        berry_dir.mkdir(parents=True, exist_ok=True)
        kpt = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.5],
                [0.0, 0.5, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.0],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
                [0.5, 0.5, 0.5],
            ],
            dtype=np.float64,
        )
        omega = np.zeros((kpt.shape[0], 3), dtype=np.float64)
        omega[:, 2] = values
        np.savetxt(berry_dir / "kpt.dat", kpt, fmt="%.8f")
        np.savetxt(berry_dir / "berry_curvature.dat", omega, fmt="%.8f")
        return berry_dir

    dft_values = np.asarray([1.0, 20.0, 2.0, 21.0, 3.0, 22.0, 4.0, 23.0], dtype=np.float64)
    pred_values = np.asarray([1.25, 999.0, 2.25, 999.0, 3.25, 999.0, 4.25, 999.0], dtype=np.float64)

    comparison = _compare_with_dft_berry_curvature(
        predicted_berry_dir=_write_berry_dir(tmp_path / "pred", pred_values),
        dft_berry_dir=_write_berry_dir(tmp_path / "dft", dft_values),
        out_dir=tmp_path / "compare",
    )

    metrics = comparison["metrics"]
    assert metrics["enabled"] is True
    assert metrics["component"] == "Omega_z"
    assert metrics["slice_axis"] == "kz"
    assert metrics["slice_value"] == 0.0
    assert metrics["compared_points"] == 4
    assert metrics["absolute_error_mae"] == 0.25
    assert metrics["absolute_error_rmse"] == 0.25
    assert metrics["absolute_error_max"] == 0.25
    assert Path(comparison["heatmap_path"]).exists()

    with np.load(comparison["npz_path"], allow_pickle=False) as npz:
        dft_plane = np.asarray(npz["dft_omega_z"], dtype=np.float32)
        pred_plane = np.asarray(npz["predicted_omega_z"], dtype=np.float32)
        diff = np.asarray(npz["difference"], dtype=np.float32)

    assert dft_plane.shape == (2, 2)
    assert pred_plane.shape == (2, 2)
    assert np.allclose(diff, 0.25)


def test_write_band_comparison_plot(tmp_path: Path) -> None:
    def _write_band_dir(base: Path, *, fermi: float, gap: float) -> Path:
        band_dir = base / "Out" / "Band_Structure"
        band_dir.mkdir(parents=True, exist_ok=True)
        x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        bands = np.array(
            [
                [fermi - 0.4, fermi + 0.6],
                [fermi - 0.2, fermi + 0.8],
                [fermi - 0.3, fermi + 0.7],
            ],
            dtype=np.float64,
        )
        np.savetxt(band_dir / "band.dat", bands)
        np.savetxt(band_dir / "x_coor_array.dat", x)
        (band_dir / "high_symmetry_kpoint.dat").write_text(
            "\n".join(
                [
                    "G 0.0 0.0 0.0 0.0 40",
                    "X 1.0 0.5 0.0 0.5 1",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        (band_dir / "band_info.dat").write_text(
            "\n".join(
                [
                    f"{'Fermi Energy (eV):':>31}{fermi:10.4f}",
                    "",
                    f"{'Band gap (eV):':>31}{gap:10.4f}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return band_dir

    pred_dir = _write_band_dir(tmp_path / "pred", fermi=-1.4, gap=0.68)
    dft_dir = _write_band_dir(tmp_path / "dft", fermi=-2.8, gap=0.66)
    out_path = _write_band_comparison_plot(
        predicted_band_dir=pred_dir,
        dft_band_dir=dft_dir,
        out_path=tmp_path / "compare" / "band_comparison.png",
    )

    assert out_path.exists()
    assert out_path.suffix == ".png"

    overlay_path = _write_band_overlay_plot(
        predicted_band_dir=pred_dir,
        dft_band_dir=dft_dir,
        out_path=tmp_path / "compare" / "band_overlay.png",
    )

    assert overlay_path.exists()
    assert overlay_path.suffix == ".png"


def test_plot_band_lines_only_labels_once_and_preserves_linestyle() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    payload = {
        "x_coor": np.array([0.0, 0.5, 1.0], dtype=np.float64),
        "bands_shifted": np.array(
            [
                [-0.3, 0.7],
                [-0.2, 0.8],
                [-0.1, 0.9],
            ],
            dtype=np.float64,
        ),
        "segments": [np.array([0, 1, 2], dtype=np.int64)],
    }

    fig, ax = plt.subplots()
    _plot_band_lines(ax, payload, color="tab:blue", linestyle="-", linewidth=1.0, label="HamNext")
    _plot_band_lines(ax, payload, color="tab:orange", linestyle="--", linewidth=1.0, label="DFT")

    handles, labels = ax.get_legend_handles_labels()
    assert labels == ["HamNext", "DFT"]
    assert handles[0].get_linestyle() == "-"
    assert handles[1].get_linestyle() == "--"
    plt.close(fig)


def test_compute_band_comparison_limits_ignores_high_energy_outlier() -> None:
    pred = {
        "vbm_shift": -0.337,
        "cbm_shift": 0.338,
        "bands_shifted": np.array([[ -0.5, 0.5, 700.0 ]], dtype=np.float64),
        "occ_band_count": 1,
    }
    dft = {
        "vbm_shift": -0.331,
        "cbm_shift": 0.331,
        "bands_shifted": np.array([[-0.4, 0.4, 130.0]], dtype=np.float64),
        "occ_band_count": 1,
    }
    lower, upper = _compute_band_comparison_limits(pred, dft)
    assert lower < -4.0
    assert upper > 4.0
    assert upper < 10.0


def test_rewrite_band_outputs_midgap_updates_band_files(tmp_path: Path) -> None:
    band_dir = tmp_path / "Out" / "Band_Structure"
    band_dir.mkdir(parents=True, exist_ok=True)

    bands = np.asarray(
        [
            [-6.0, -2.0, -1.0, -0.20, 0.30, 0.90],
            [-5.9, -2.1, -1.1, -0.10, 0.40, 1.00],
            [-6.1, -2.2, -0.9, -0.05, 0.50, 1.10],
        ],
        dtype=np.float64,
    )
    np.savetxt(band_dir / "band.dat", bands)
    np.savetxt(
        band_dir / "kpt.dat",
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.5],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    (band_dir / "plot_band.py").write_text(
        "\n".join(
            [
                "from pathlib import Path",
                "fermi_energy = 0.00000000 # eV",
                "Path('band.pdf').write_text(f'{fermi_energy:.8f}', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    fermi_energy = _rewrite_band_outputs_midgap(
        band_dir,
        z=np.asarray([14, 14], dtype=np.int64),
        ham_type="openmx",
        nspin=1,
    )

    assert fermi_energy is not None
    assert abs(float(fermi_energy) - 0.125) < 1.0e-8

    band_info = (band_dir / "band_info.dat").read_text(encoding="utf-8")
    assert "Fermi Energy (eV):" in band_info
    assert "0.1250" in band_info
    assert "Band gap (eV):" in band_info
    assert "0.3500" in band_info

    plot_script = (band_dir / "plot_band.py").read_text(encoding="utf-8")
    assert "fermi_energy = 0.12500000 # eV" in plot_script
    assert (band_dir / "band.pdf").read_text(encoding="utf-8") == "0.12500000"
