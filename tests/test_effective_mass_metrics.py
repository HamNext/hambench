from __future__ import annotations

import json
from pathlib import Path

import pytest

from hambench.runner.pipeline import _compare_effective_mass_outputs


def _write_band_edge_mass(
    path: Path,
    *,
    vbm: list[float],
    cbm: list[float],
    gap: float = 1.2,
    refined_gap: float | None = None,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "band_edges",
        "band_gap_eV": gap,
        "fermi_energy_eV": 0.0,
        "vbm": {"principal_masses_me": vbm},
        "cbm": {"principal_masses_me": cbm},
    }
    if refined_gap is not None:
        payload["refined_band_gap_eV"] = refined_gap
    (path / "effective_mass.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_transport_mass(path: Path, *, mass: float) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "effective-mass.dat").write_text(
        "Temperature = 300.000000\n"
        "   Energy-fermi(eV) effective-mass(me )\n"
        f"      0.000000      {mass:.8e}\n",
        encoding="utf-8",
    )


def test_compare_band_edge_effective_mass(tmp_path: Path) -> None:
    predicted = tmp_path / "predicted"
    dft = tmp_path / "dft"
    _write_band_edge_mass(
        predicted,
        vbm=[0.20, 0.30, 0.40],
        cbm=[0.50, 0.60, 0.70],
        gap=1.2,
        refined_gap=1.1,
    )
    _write_band_edge_mass(dft, vbm=[0.10, 0.30, 0.50], cbm=[0.40, 0.60, 0.80], gap=1.0, refined_gap=0.9)

    result = _compare_effective_mass_outputs(
        predicted_classification={"enabled": True, "electronic_type": "semiconductor"},
        dft_classification={"enabled": True, "electronic_type": "semiconductor"},
        out_dir=tmp_path / "comparison",
        predicted_band_edge_dir=predicted,
        dft_band_edge_dir=dft,
    )

    metrics = result["metrics"]
    assert metrics["valid"] is True
    assert metrics["metric_kind"] == "band_edge"
    assert metrics["type_mismatch"] is False
    assert metrics["effective_mass_mae_me"] == pytest.approx(4.0 / 6.0 * 0.1)
    assert metrics["predicted_band_gap_eV"] == pytest.approx(1.1)
    assert metrics["dft_band_gap_eV"] == pytest.approx(0.9)
    assert metrics["predicted_sampled_band_gap_eV"] == pytest.approx(1.2)
    assert metrics["dft_sampled_band_gap_eV"] == pytest.approx(1.0)
    assert metrics["band_gap_absolute_error_eV"] == pytest.approx(0.2)
    assert metrics["sampled_band_gap_absolute_error_eV"] == pytest.approx(0.2)
    assert Path(result["json_path"]).exists()


def test_compare_transport_effective_mass(tmp_path: Path) -> None:
    predicted = tmp_path / "predicted_transport"
    dft = tmp_path / "dft_transport"
    _write_transport_mass(predicted, mass=1.25)
    _write_transport_mass(dft, mass=1.00)

    result = _compare_effective_mass_outputs(
        predicted_classification={"enabled": True, "electronic_type": "metal"},
        dft_classification={"enabled": True, "electronic_type": "metal"},
        out_dir=tmp_path / "comparison",
        predicted_transport_dir=predicted,
        dft_transport_dir=dft,
        target_temperature_k=300.0,
        target_mu_ev=0.0,
    )

    metrics = result["metrics"]
    assert metrics["valid"] is True
    assert metrics["metric_kind"] == "transport"
    assert metrics["effective_mass_absolute_error_me"] == pytest.approx(0.25)
    assert metrics["effective_mass_relative_error"] == pytest.approx(0.25)


def test_compare_effective_mass_type_mismatch(tmp_path: Path) -> None:
    result = _compare_effective_mass_outputs(
        predicted_classification={"enabled": True, "electronic_type": "metal"},
        dft_classification={"enabled": True, "electronic_type": "semiconductor"},
        out_dir=tmp_path / "comparison",
    )

    metrics = result["metrics"]
    assert metrics["valid"] is False
    assert metrics["status"] == "type_mismatch"
    assert metrics["metric_kind"] == "band_edge"
    assert metrics["type_mismatch"] is True
