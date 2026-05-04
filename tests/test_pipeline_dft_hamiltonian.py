from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hambench.report.writer import write_run_report
from hambench.runner.adapters import _rewrite_band_outputs_midgap
from hambench.runner.pipeline import (
    _compute_band_comparison_limits,
    _compare_with_dft_absorption,
    _compare_with_dft_berry_curvature,
    _compare_with_dft_band_structure,
    _compare_with_dft_dos,
    _aggregate_dft_hamiltonian_metrics,
    _compare_with_dft_hamiltonian,
    _compare_with_dft_polarization,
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


def test_compare_with_dft_hamiltonian_subtracts_zero_point_shift(tmp_path: Path) -> None:
    nao_max = 14
    block_dim = nao_max * nao_max
    dft_h = np.full((1, block_dim), 2.0, dtype=np.float32)
    overlap = np.zeros((1, block_dim), dtype=np.float32)
    pred_h = dft_h.copy()

    valid_cols = np.array([0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dtype=np.int64)
    valid_flat = np.array([row * nao_max + col for row in valid_cols for col in valid_cols], dtype=np.int64)
    overlap[0, valid_flat] = 1.0
    pred_h[0, valid_flat] = dft_h[0, valid_flat] + 0.25

    comparison = _compare_with_dft_hamiltonian(
        raw_graph={
            "z": np.array([14], dtype=np.int64),
            "edge_index": np.zeros((2, 0), dtype=np.int64),
            "hamiltonian": dft_h,
            "overlap": overlap,
        },
        prediction_h=pred_h,
        ham_type="openmx",
        out_dir=tmp_path / "compare_shift",
    )

    metrics = comparison["metrics"]
    assert metrics["alignment_applied"] is True
    assert metrics["zero_point_shift"] == 0.25
    assert metrics["absolute_error_mae"] == 0.0
    assert metrics["raw_absolute_error_mae"] == 0.25

    with np.load(comparison["npz_path"], allow_pickle=False) as npz:
        valid_mask = np.asarray(npz["valid_mask"], dtype=bool)
        aligned = np.asarray(npz["predicted_hamiltonian_aligned"], dtype=np.float32)
        raw_abs_error = np.asarray(npz["raw_absolute_error"], dtype=np.float32)

    assert np.allclose(aligned[valid_mask], dft_h[valid_mask])
    assert np.allclose(raw_abs_error[valid_mask], 0.25)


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
                "overlap_padding_ratio": 0.0,
                "onsite_overlap_diag_invalid_ratio": 0.0,
                "onsite_overlap_diag_absdev_median": 0.0,
                "onsite_overlap_diag_absdev_p95": 0.0,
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
            "dft_band": {
                "enabled": True,
                "cases_compared": 1,
                "compared_points": 6,
                "absolute_error_mae": 0.2,
                "absolute_error_rmse": 0.2,
                "absolute_error_max": 0.2,
                "signed_error_mean": 0.2,
                "band_gap_absolute_error_mean": 0.02,
                "band_gap_absolute_error_variance": 0.0,
            },
        },
        "statistics": {
            "dft_hamiltonian": {
                "enabled": True,
                "cases_compared": 1,
                "fields": {
                    "absolute_error_mae": {
                        "count": 1,
                        "mean": 0.5,
                        "variance": 0.0,
                        "std": 0.0,
                        "min": 0.5,
                        "max": 0.5,
                    }
                },
            },
            "dft_band": {
                "enabled": True,
                "cases_compared": 1,
                "fields": {
                    "absolute_error_mae": {
                        "count": 1,
                        "mean": 0.2,
                        "variance": 0.0,
                        "std": 0.0,
                        "min": 0.2,
                        "max": 0.2,
                    }
                },
            },
            "dft_berry": {"enabled": False, "cases_compared": 0, "fields": {}},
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
                    "dft_band_comparison_json": "band_compare.json",
                    "dft_dos_comparison_json": "dos_compare.json",
                    "dft_dos_comparison_plot": "dos_comparison.png",
                    "dft_absorption_comparison_json": "absorption_compare.json",
                    "dft_absorption_comparison_plot": "absorption_comparison.png",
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
                    "dft_band": {
                        "enabled": True,
                        "absolute_error_mae": 0.2,
                        "absolute_error_rmse": 0.2,
                        "band_gap_absolute_error": 0.02,
                    },
                    "dft_dos": {
                        "enabled": True,
                        "status": "compared",
                        "dos_mae": 0.3,
                        "dos_rmse": 0.4,
                        "fermi_dos_absolute_error": 0.05,
                    },
                    "dft_absorption": {
                        "enabled": True,
                        "status": "compared",
                        "absorption_mae_cm_inv": 10.0,
                        "absorption_rmse_cm_inv": 12.0,
                    },
                },
                "errors": [],
            }
        ],
    }

    _, md_path = write_run_report(tmp_path, report)
    markdown = md_path.read_text(encoding="utf-8")
    assert "- dft_zero_aligned_absolute_error_mae_ev:" in markdown
    assert "- dft_relative_error_p95: 0.25" in markdown
    assert "- dft_reference_compare: `compare.json`" in markdown
    assert "- dft_reference_compare_npz: `compare.npz`" in markdown
    assert "- hamiltonian_heatmap_plot: `hamiltonian_heatmaps.png`" in markdown
    assert "- hamiltonian_scatter_plot: `hamiltonian_scatter.png`" in markdown
    assert "- berry_heatmap_plot: `berry_heatmaps.png`" in markdown
    assert "- band_comparison_plot: `band_comparison.png`" in markdown
    assert "- band_overlay_plot: `band_overlay.png`" in markdown
    assert "- dft_berry_compare: `berry_compare.json`" in markdown
    assert "- dft_berry_compare_npz: `berry_compare.npz`" in markdown
    assert "- dft_band_compare: `band_compare.json`" in markdown
    assert "- dft_dos_compare: `dos_compare.json`" in markdown
    assert "- dft_dos_comparison_plot: `dos_comparison.png`" in markdown
    assert "- dft_absorption_compare: `absorption_compare.json`" in markdown
    assert "- dft_absorption_comparison_plot: `absorption_comparison.png`" in markdown
    assert "- overlap_padding_ratio_mean: 0.0" in markdown
    assert "- onsite_overlap_diag_invalid_ratio_mean: 0.0" in markdown
    assert "overlap_anomaly_ratio" not in markdown

    json_payload = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert json_payload["metrics"]["dft_hamiltonian"]["enabled"] is True
    assert json_payload["metrics"]["dft_berry"]["enabled"] is True
    assert (tmp_path / "latex_report" / "report.tex").exists()
    latex = (tmp_path / "latex_report" / "report.tex").read_text(encoding="utf-8")
    assert "HamBench Predict Report" in latex
    assert r"\section{Summary}" in latex
    assert ("Metric & Value" in latex) or ("Metric & 0 K & Finite T" in latex)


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

    band_comparison = _compare_with_dft_band_structure(
        predicted_band_dir=pred_dir,
        dft_band_dir=dft_dir,
        out_dir=tmp_path / "compare",
    )
    assert Path(band_comparison["json_path"]).exists()
    assert band_comparison["metrics"]["enabled"] is True
    assert band_comparison["metrics"]["compared_points"] == 6
    assert band_comparison["metrics"]["compared_points_all"] == 6
    assert band_comparison["metrics"]["comparison_window_mode"] == "dft_fermi_window"
    assert np.isclose(band_comparison["metrics"]["band_gap_absolute_error"], 0.02)


def test_compare_with_dft_band_structure_prioritizes_fermi_window(tmp_path: Path) -> None:
    def _write_band_dir(base: Path, *, deep_offset: float) -> Path:
        band_dir = base / "Out" / "Band_Structure"
        band_dir.mkdir(parents=True, exist_ok=True)
        x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        bands = np.array(
            [
                [-5.0 + deep_offset, -0.5, 0.5],
                [-5.1 + deep_offset, -0.4, 0.6],
                [-4.9 + deep_offset, -0.3, 0.7],
            ],
            dtype=np.float64,
        )
        np.savetxt(band_dir / "band.dat", bands)
        np.savetxt(band_dir / "x_coor_array.dat", x)
        (band_dir / "high_symmetry_kpoint.dat").write_text("G 0.0 0.0 0.0 0.0 1\n", encoding="utf-8")
        (band_dir / "band_info.dat").write_text(
            "\n".join(
                [
                    f"{'Fermi Energy (eV):':>31}{0.0:10.4f}",
                    "",
                    f"{'Band gap (eV):':>31}{0.0:10.4f}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return band_dir

    pred_dir = _write_band_dir(tmp_path / "pred", deep_offset=5.0)
    dft_dir = _write_band_dir(tmp_path / "dft", deep_offset=0.0)

    band_comparison = _compare_with_dft_band_structure(
        predicted_band_dir=pred_dir,
        dft_band_dir=dft_dir,
        out_dir=tmp_path / "compare",
    )

    metrics = band_comparison["metrics"]
    assert metrics["comparison_window_mode"] == "dft_fermi_window"
    assert metrics["compared_points"] == 6
    assert metrics["compared_points_all"] == 9
    assert np.isclose(metrics["absolute_error_mae"], 0.0)
    assert np.isclose(metrics["absolute_error_mae_all"], 5.0 / 3.0)


def test_compare_with_dft_band_structure_falls_back_to_frontier_window(tmp_path: Path) -> None:
    def _write_band_dir(base: Path, *, shift: float) -> Path:
        band_dir = base / "Out" / "Band_Structure"
        band_dir.mkdir(parents=True, exist_ok=True)
        x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        bands = np.array(
            [
                [-3.2 + shift, 3.4 + shift],
                [-3.1 + shift, 3.5 + shift],
                [-3.3 + shift, 3.6 + shift],
            ],
            dtype=np.float64,
        )
        np.savetxt(band_dir / "band.dat", bands)
        np.savetxt(band_dir / "x_coor_array.dat", x)
        (band_dir / "high_symmetry_kpoint.dat").write_text("G 0.0 0.0 0.0 0.0 1\n", encoding="utf-8")
        (band_dir / "band_info.dat").write_text(
            "\n".join(
                [
                    f"{'Fermi Energy (eV):':>31}{0.0:10.4f}",
                    "",
                    f"{'Band gap (eV):':>31}{6.6:10.4f}",
                    "",
                    f"{'VBM (eV):':>31}{-3.1 + shift:10.4f}",
                    "",
                    f"{'CBM (eV):':>31}{3.4 + shift:10.4f}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return band_dir

    pred_dir = _write_band_dir(tmp_path / "pred", shift=0.1)
    dft_dir = _write_band_dir(tmp_path / "dft", shift=0.0)

    band_comparison = _compare_with_dft_band_structure(
        predicted_band_dir=pred_dir,
        dft_band_dir=dft_dir,
        out_dir=tmp_path / "compare",
    )

    metrics = band_comparison["metrics"]
    assert metrics["dft_alignment_mode"] == "midgap"
    assert metrics["comparison_alignment_mode"] == "midgap"
    assert metrics["comparison_window_mode"] == "dft_frontier_window"
    assert metrics["compared_points"] == 6
    assert np.isclose(metrics["absolute_error_mae"], 0.0)
    assert np.isclose(metrics["absolute_error_mae_all"], 0.0)


def test_compare_with_dft_band_structure_uses_refined_gap_alignment(tmp_path: Path) -> None:
    def _write_band_dir(base: Path, *, offset: float, fermi: float, path_gap: float) -> Path:
        band_dir = base / "Out" / "Band_Structure"
        band_dir.mkdir(parents=True, exist_ok=True)
        x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        bands = np.array(
            [
                [-1.0 + offset, 1.0 + offset],
                [-0.9 + offset, 1.1 + offset],
                [-1.1 + offset, 1.2 + offset],
            ],
            dtype=np.float64,
        )
        np.savetxt(band_dir / "band.dat", bands)
        np.savetxt(band_dir / "x_coor_array.dat", x)
        (band_dir / "high_symmetry_kpoint.dat").write_text("G 0.0 0.0 0.0 0.0 1\n", encoding="utf-8")
        (band_dir / "band_info.dat").write_text(
            "\n".join(
                [
                    f"{'Fermi Energy (eV):':>31}{fermi:10.4f}",
                    "",
                    f"{'Band gap (eV):':>31}{path_gap:10.4f}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return band_dir

    pred_dir = _write_band_dir(tmp_path / "pred", offset=10.0, fermi=9.0, path_gap=0.0005)
    dft_dir = _write_band_dir(tmp_path / "dft", offset=0.0, fermi=0.0, path_gap=2.0)

    band_comparison = _compare_with_dft_band_structure(
        predicted_band_dir=pred_dir,
        dft_band_dir=dft_dir,
        out_dir=tmp_path / "compare",
        predicted_classification={
            "electronic_type": "semiconductor",
            "refined_band_gap_eV": 2.0,
            "vbm_refined_band_energy_eV": 9.0,
            "cbm_refined_band_energy_eV": 11.0,
        },
        dft_classification={
            "electronic_type": "semiconductor",
            "refined_band_gap_eV": 2.0,
            "vbm_refined_band_energy_eV": -1.0,
            "cbm_refined_band_energy_eV": 1.0,
        },
    )

    metrics = band_comparison["metrics"]
    assert metrics["predicted_alignment_mode"] == "midgap"
    assert metrics["predicted_alignment_source"] == "refined_classification"
    assert metrics["predicted_band_gap_source"] == "refined"
    assert metrics["predicted_path_band_gap"] == 0.0005
    assert metrics["predicted_refined_band_gap"] == 2.0
    assert metrics["comparison_window_mode"] == "dft_frontier_window"
    assert np.isclose(metrics["absolute_error_mae"], 0.0)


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
    assert np.isclose(lower, -3.0)
    assert np.isclose(upper, 3.0)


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


def test_compare_with_dft_dos_uses_relative_fermi_grid(tmp_path: Path) -> None:
    pred_dir = tmp_path / "pred" / "PDOS"
    dft_dir = tmp_path / "dft" / "PDOS"
    pred_dir.mkdir(parents=True)
    dft_dir.mkdir(parents=True)
    np.savetxt(pred_dir / "TDOS.dat", np.asarray([[-1.0, 1.0], [0.0, 2.0], [1.0, 3.0]], dtype=np.float64))
    np.savetxt(dft_dir / "TDOS.dat", np.asarray([[-0.5, 1.5], [0.5, 2.5], [1.5, 3.5]], dtype=np.float64))

    comparison = _compare_with_dft_dos(
        predicted_pdos_dir=pred_dir,
        dft_pdos_dir=dft_dir,
        out_dir=tmp_path / "compare_dos",
        predicted_fermi_energy=0.0,
        dft_fermi_energy=0.5,
    )

    metrics = comparison["metrics"]
    assert metrics["enabled"] is True
    assert metrics["valid"] is True
    assert metrics["energy_alignment"] == "relative_to_own_fermi"
    assert metrics["energy_unit"] == "eV"
    assert metrics["dos_unit"] == "states/eV/cell"
    assert metrics["normalized_dos_mae_unit"] == "1/eV"
    assert "integrated_dos_absolute_error" not in metrics
    assert metrics["points"] == 3
    assert np.isclose(metrics["dos_mae"], 0.5)
    assert metrics["spectral_shape_similarity"] is not None
    assert metrics["spectral_shape_similarity"] > 0.99
    assert Path(comparison["json_path"]).exists()
    assert Path(comparison["npz_path"]).exists()
    assert Path(comparison["plot_path"]).exists()
    with np.load(comparison["npz_path"]) as payload:
        assert str(payload["tdos_unit"]) == "states/eV/cell"


def test_compare_with_dft_dos_clips_to_dft_frontier_window(tmp_path: Path) -> None:
    pred_dir = tmp_path / "pred" / "PDOS"
    dft_dir = tmp_path / "dft" / "PDOS"
    pred_dir.mkdir(parents=True)
    dft_dir.mkdir(parents=True)
    energy = np.arange(-5.0, 6.0, 1.0, dtype=np.float64)
    np.savetxt(pred_dir / "TDOS.dat", np.column_stack([energy, np.abs(energy) + 1.0]))
    np.savetxt(dft_dir / "TDOS.dat", np.column_stack([energy, np.abs(energy) + 2.0]))

    comparison = _compare_with_dft_dos(
        predicted_pdos_dir=pred_dir,
        dft_pdos_dir=dft_dir,
        out_dir=tmp_path / "compare_dos",
        predicted_fermi_energy=0.0,
        dft_fermi_energy=0.0,
        dft_classification={
            "enabled": True,
            "electronic_type": "semiconductor",
            "fermi_energy_eV": 0.0,
            "vbm_refined_band_energy_eV": -1.0,
            "cbm_refined_band_energy_eV": 1.0,
        },
    )

    metrics = comparison["metrics"]
    assert metrics["dos_window_policy"] == "dft_frontier_plus_margin"
    assert metrics["dos_window_requested_lower_eV"] == -3.0
    assert metrics["dos_window_requested_upper_eV"] == 3.0
    assert metrics["energy_window_lower_eV"] == -3.0
    assert metrics["energy_window_upper_eV"] == 3.0
    assert metrics["points"] == 7
    assert metrics["spectral_shape_similarity"] is not None
    with np.load(comparison["npz_path"]) as payload:
        assert payload["energy_eV"][0] == -3.0
        assert payload["energy_eV"][-1] == 3.0


def test_compare_with_dft_absorption_derives_from_dielectric_outputs(tmp_path: Path) -> None:
    pred_dir = tmp_path / "pred" / "Optical_Conductivity"
    dft_dir = tmp_path / "dft" / "Optical_Conductivity"
    pred_dir.mkdir(parents=True)
    dft_dir.mkdir(parents=True)
    omega = np.asarray([0.0, 1.0, 2.0], dtype=np.float64)
    real = np.zeros((3, 10), dtype=np.float64)
    imag = np.zeros((3, 10), dtype=np.float64)
    real[:, 0] = omega
    imag[:, 0] = omega
    real[:, 1:] = 4.0
    imag[:, 1:] = 1.0
    dft_real = real.copy()
    dft_imag = imag.copy()
    dft_imag[:, 1:] = 1.2
    for directory, real_part, imag_part in ((pred_dir, real, imag), (dft_dir, dft_real, dft_imag)):
        np.savetxt(directory / "dielectric_function_real_part.dat", real_part)
        np.savetxt(directory / "dielectric_function_imag_part.dat", imag_part)

    comparison = _compare_with_dft_absorption(
        predicted_optical_dir=pred_dir,
        dft_optical_dir=dft_dir,
        out_dir=tmp_path / "compare_absorption",
        dft_classification={"enabled": True, "electronic_type": "semiconductor", "band_gap_eV": 1.0},
        predicted_classification={"enabled": True, "electronic_type": "semiconductor", "band_gap_eV": 0.9},
    )

    metrics = comparison["metrics"]
    assert metrics["enabled"] is True
    assert metrics["valid"] is True
    assert metrics["omega_points"] == 3
    assert metrics["absorption_mae_cm_inv"] > 0.0
    assert metrics["normalized_absorption_mae"] > 0.0
    assert metrics["normalized_absorption_mae_unit"] == "dimensionless"
    assert metrics["spectral_shape_similarity"] is not None
    assert Path(comparison["json_path"]).exists()
    assert Path(comparison["npz_path"]).exists()
    assert Path(comparison["plot_path"]).exists()


def test_compare_with_dft_absorption_clips_to_dft_gap_plus_margin(tmp_path: Path) -> None:
    pred_dir = tmp_path / "pred" / "Optical_Conductivity"
    dft_dir = tmp_path / "dft" / "Optical_Conductivity"
    pred_dir.mkdir(parents=True)
    dft_dir.mkdir(parents=True)
    omega = np.arange(0.0, 11.0, 1.0, dtype=np.float64)
    real = np.zeros((omega.size, 10), dtype=np.float64)
    imag = np.zeros((omega.size, 10), dtype=np.float64)
    real[:, 0] = omega
    imag[:, 0] = omega
    real[:, 1:] = 4.0
    imag[:, 1:] = 1.0
    dft_real = real.copy()
    dft_imag = imag.copy()
    dft_imag[:, 1:] = 1.2
    for directory, real_part, imag_part in ((pred_dir, real, imag), (dft_dir, dft_real, dft_imag)):
        np.savetxt(directory / "dielectric_function_real_part.dat", real_part)
        np.savetxt(directory / "dielectric_function_imag_part.dat", imag_part)

    comparison = _compare_with_dft_absorption(
        predicted_optical_dir=pred_dir,
        dft_optical_dir=dft_dir,
        out_dir=tmp_path / "compare_absorption",
        dft_classification={
            "enabled": True,
            "electronic_type": "semiconductor",
            "band_gap_eV": 1.0,
            "band_gap_source": "refined",
        },
        predicted_classification={"enabled": True, "electronic_type": "semiconductor", "band_gap_eV": 0.9},
    )

    metrics = comparison["metrics"]
    assert metrics["omega_window_upper_eV"] == 4.0
    assert metrics["omega_points"] == 5
    assert metrics["absorption_window_policy"] == "dft_gap_plus_margin"
    assert metrics["absorption_window_gap_eV"] == 1.0
    assert metrics["absorption_window_margin_eV"] == 3.0
    with np.load(comparison["npz_path"]) as payload:
        assert payload["omega_eV"][-1] == 4.0
        assert payload["omega_eV"].shape == (5,)


def test_compare_with_dft_absorption_skips_metallic_references(tmp_path: Path) -> None:
    comparison = _compare_with_dft_absorption(
        predicted_optical_dir=tmp_path / "missing_predicted_optical",
        dft_optical_dir=tmp_path / "missing_dft_optical",
        out_dir=tmp_path / "compare_absorption",
        dft_classification={
            "enabled": True,
            "electronic_type": "metal",
            "band_gap_eV": 0.0,
            "source": "dft_band_preflight",
        },
        predicted_classification={
            "enabled": True,
            "electronic_type": "metal",
            "band_gap_eV": 0.0,
            "source": "predicted_band_preflight",
        },
    )

    metrics = comparison["metrics"]
    assert metrics["enabled"] is False
    assert metrics["valid"] is False
    assert metrics["status"] == "metallic_skipped"
    assert metrics["dft_electronic_type"] == "metal"
    assert comparison["npz_path"] is None
    assert Path(comparison["json_path"]).exists()


def test_compare_with_dft_absorption_skips_electronic_type_mismatch(tmp_path: Path) -> None:
    comparison = _compare_with_dft_absorption(
        predicted_optical_dir=tmp_path / "missing_predicted_optical",
        dft_optical_dir=tmp_path / "missing_dft_optical",
        out_dir=tmp_path / "compare_absorption",
        dft_classification={
            "enabled": True,
            "electronic_type": "semiconductor",
            "band_gap_eV": 0.8,
            "source": "dft_band_preflight",
        },
        predicted_classification={
            "enabled": True,
            "electronic_type": "metal",
            "band_gap_eV": 0.0,
            "source": "predicted_band_preflight",
        },
    )

    metrics = comparison["metrics"]
    assert metrics["enabled"] is False
    assert metrics["status"] == "electronic_type_mismatch_skipped"
    assert metrics["electronic_type_mismatch"] is True
    assert metrics["dft_electronic_type"] == "semiconductor"
    assert metrics["predicted_electronic_type"] == "metal"
    assert comparison["npz_path"] is None


def test_compare_with_dft_polarization_wraps_by_modulus(tmp_path: Path) -> None:
    pred_dir = tmp_path / "pred" / "Polarization"
    dft_dir = tmp_path / "dft" / "Polarization"
    pred_dir.mkdir(parents=True)
    dft_dir.mkdir(parents=True)
    pred_text = "\n".join(
        [
            "The Ionic Phase      :        0.000000        0.000000        0.000000",
            "The Electronic Phase :        0.000000        0.000000        0.000000",
            "The calculated polarization direction is in a, P =        0.900000 (mod        1.000000) C/m^2.",
            "The calculated polarization direction is in b, P =        0.100000 (mod        1.000000) C/m^2.",
            "The calculated polarization direction is in c, P =        0.000000 (mod        1.000000) C/m^2.",
        ]
    )
    dft_text = "\n".join(
        [
            "The Ionic Phase      :        0.000000        0.000000        0.000000",
            "The Electronic Phase :        0.000000        0.000000        0.000000",
            "The calculated polarization direction is in a, P =        0.100000 (mod        1.000000) C/m^2.",
            "The calculated polarization direction is in b, P =        0.100000 (mod        1.000000) C/m^2.",
            "The calculated polarization direction is in c, P =        0.000000 (mod        1.000000) C/m^2.",
        ]
    )
    (pred_dir / "polarization.dat").write_text(pred_text + "\n", encoding="utf-8")
    (dft_dir / "polarization.dat").write_text(dft_text + "\n", encoding="utf-8")

    comparison = _compare_with_dft_polarization(
        predicted_polarization_dir=pred_dir,
        dft_polarization_dir=dft_dir,
        out_dir=tmp_path / "compare_polarization",
    )

    metrics = comparison["metrics"]
    assert metrics["enabled"] is True
    assert metrics["valid"] is True
    assert np.isclose(metrics["polarization_abs_error_C_m2_a"], 0.2)
    assert np.isclose(metrics["polarization_vector_error_norm_C_m2"], 0.2)
    assert Path(comparison["json_path"]).exists()
