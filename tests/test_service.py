from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import hambench.service.operations as ops
from hambench.runner.prepare import CaseInput, PreparedCase
from hambench.runner.adapters import HamkitRunResult
from hambench.service.operations import run_stage_job


def test_default_hamkit_metric_options_use_auto_fermi_guess() -> None:
    options = ops._default_hamkit_metric_options({})
    assert options["fermi_energy"]["grid"] == (8, 8, 8)
    assert options["fermi_energy"]["fermi_energy"] == "Auto"
    assert options["boltz_transport"]["window_policy"] == "shrink"


def test_postprocess_hamkit_options_do_not_apply_metric_boltz_defaults() -> None:
    options = ops._hamkit_postprocess_task_options({})
    assert options["fermi_energy"]["grid"] == (8, 8, 8)
    assert options["fermi_energy"]["fermi_energy"] == "Auto"
    assert "boltz_transport" not in options


def test_parse_tasks_uses_shared_alias_and_deduplication() -> None:
    assert ops._parse_tasks("dos,optical,transport,mass,chern,shg,band_structure,band") == [
        "pdos",
        "optical_conductivity",
        "boltz_transport",
        "effective_mass",
        "chern_number",
        "second_harmonic_generation",
        "band",
    ]


def test_postprocess_hamkit_options_preserve_explicit_boltz_window_policy() -> None:
    options = ops._hamkit_postprocess_task_options(
        {"hamkit_task_options": {"boltz_transport": {"window_policy": "shrink"}}}
    )
    assert options["boltz_transport"]["window_policy"] == "shrink"


def test_copy_hamkit_physics_output_dirs_persists_band_and_berry(tmp_path: Path) -> None:
    source_root = tmp_path / "runtime"
    band_dir = source_root / "Band"
    berry_dir = source_root / "Berry"
    chern_dir = source_root / "Chern_Num"
    band_dir.mkdir(parents=True)
    berry_dir.mkdir(parents=True)
    (chern_dir / "plots").mkdir(parents=True)
    (band_dir / "band.dat").write_text("band\n", encoding="utf-8")
    (berry_dir / "berry_curvature.dat").write_text("berry\n", encoding="utf-8")
    (chern_dir / "plots" / "chern.png").write_text("chern\n", encoding="utf-8")

    copied = ops._copy_hamkit_physics_output_dirs(
        {
            "band": str(band_dir),
            "berry": str(berry_dir),
            "chern": str(chern_dir),
            "fermi_energy": str(source_root / "Fermi_Energy"),
        },
        tmp_path / "persisted",
        role="predicted",
    )

    assert set(copied) == {"hamkit_band", "hamkit_berry", "hamkit_chern_number"}
    assert (tmp_path / "persisted" / "band" / "band.dat").read_text(encoding="utf-8") == "band\n"
    assert (tmp_path / "persisted" / "berry" / "berry_curvature.dat").read_text(encoding="utf-8") == "berry\n"
    assert (tmp_path / "persisted" / "chern_number" / "plots" / "chern.png").read_text(encoding="utf-8") == "chern\n"


def test_copy_hamkit_physics_output_dirs_prefixes_dft_artifacts(tmp_path: Path) -> None:
    source_root = tmp_path / "runtime"
    band_dir = source_root / "Band"
    band_dir.mkdir(parents=True)
    (band_dir / "band.dat").write_text("dft\n", encoding="utf-8")

    copied = ops._copy_hamkit_physics_output_dirs(
        {"band": str(band_dir)},
        tmp_path / "comparison",
        role="dft",
    )

    assert set(copied) == {"hamkit_dft_band"}
    assert (tmp_path / "comparison" / "band" / "dft" / "band.dat").read_text(encoding="utf-8") == "dft\n"


def test_hamkit_error_records_are_exposed_as_failed_tasks() -> None:
    errors = ops._hamkit_error_records(
        [
            {
                "task": "chern",
                "error": "Chern_Num failed",
                "traceback": "traceback text",
            }
        ]
    )

    assert errors == [
        {
            "task": "chern_number",
            "error": "Chern_Num failed",
            "traceback": "traceback text",
        }
    ]
    assert ops._hamkit_failed_tasks(errors) == [
        {
            "task": "chern_number",
            "status": "failed",
            "reason": "Chern_Num failed",
        }
    ]


def test_postprocess_absorption_window_sets_optical_omega_from_dft_gap() -> None:
    options = ops._task_options_with_absorption_window(
        {
            "optical": {
                "omega": (0.0, 10.0),
                "domega": 0.02,
            },
            "fermi_energy": {"fermi_energy": "Auto"},
        },
        dft_classification={
            "enabled": True,
            "electronic_type": "semiconductor",
            "band_gap_eV": 1.2,
            "band_gap_source": "refined",
        },
    )

    assert "optical" not in options
    assert options["optical_conductivity"]["omega"] == (0.0, 4.2)
    assert options["optical_conductivity"]["domega"] == 0.02
    assert options["fermi_energy"]["fermi_energy"] == "Auto"


def test_postprocess_absorption_window_respects_smaller_explicit_omega() -> None:
    options = ops._task_options_with_absorption_window(
        {"optical_conductivity": {"omega": (0.0, 2.5)}},
        dft_classification={"enabled": True, "electronic_type": "semiconductor", "band_gap_eV": 1.2},
    )

    assert options["optical_conductivity"]["omega"] == (0.0, 2.5)


def test_default_hamkit_metric_options_preserve_explicit_fermi_guess() -> None:
    options = ops._default_hamkit_metric_options(
        {
            "hamkit_task_options": {
                "fermi_energy": {
                    "grid": (4, 4, 4),
                    "fermi_energy": -1.25,
                }
            }
        }
    )
    assert options["fermi_energy"]["grid"] == (4, 4, 4)
    assert options["fermi_energy"]["fermi_energy"] == -1.25


def test_default_hamkit_metric_options_preserve_explicit_boltz_window_policy() -> None:
    options = ops._default_hamkit_metric_options(
        {"hamkit_task_options": {"boltz_transport": {"window_policy": "raise"}}}
    )
    assert options["boltz_transport"]["window_policy"] == "raise"


def test_stage_prepare_job_reuses_openmx_dft_outputs_and_reports_existing_scf_dir(
    tmp_path: Path,
    monkeypatch,
) -> None:
    scf_dir = tmp_path / "testset" / "material_a" / "snapshot_000"
    scf_dir.mkdir(parents=True, exist_ok=True)
    structure_path = scf_dir / "POSCAR"
    structure_path.write_text("Si\n", encoding="utf-8")
    (scf_dir / "openmx.dat").write_text("dat\n", encoding="utf-8")
    (scf_dir / "overlap.scfout").write_text("overlap\n", encoding="utf-8")
    (scf_dir / "SystemName.scfout").write_text("scf\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_prepare_case(case: CaseInput, workdir: Path, config) -> PreparedCase:
        captured["case"] = case
        captured["workdir"] = workdir
        captured["config"] = config
        graph_path = workdir / "graph" / "graph_data.npz"
        graph_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            graph_path,
            z=np.array([14], dtype=np.int64),
            edge_index=np.zeros((2, 0), dtype=np.int64),
            Son=np.zeros((1, 14 * 14), dtype=np.float32),
            Soff=np.zeros((0, 14 * 14), dtype=np.float32),
            Hon0=np.zeros((1, 14 * 14), dtype=np.float32),
            Hoff0=np.zeros((0, 14 * 14), dtype=np.float32),
        )
        return PreparedCase(
            case=CaseInput(
                case_id=case.case_id,
                source_path=case.source_path,
                structure_path=case.structure_path,
                graph_data_path=graph_path,
                openmx_scf_dir=case.openmx_scf_dir,
                openmx_dat_file=case.openmx_dat_file,
                openmx_system_name=case.openmx_system_name,
                input_source=case.input_source,
            ),
            inference_input={},
            raw_graph={
                "z": np.array([14], dtype=np.int64),
                "edge_index": np.zeros((2, 0), dtype=np.int64),
                "Son": np.zeros((1, 14 * 14), dtype=np.float32),
                "Soff": np.zeros((0, 14 * 14), dtype=np.float32),
                "Hon0": np.zeros((1, 14 * 14), dtype=np.float32),
                "Hoff0": np.zeros((0, 14 * 14), dtype=np.float32),
            },
            notes=["graph_data generated via openmx using existing openmx outputs"],
        )

    monkeypatch.setattr("hambench.service.operations.prepare_case", fake_prepare_case)

    result = run_stage_job(
        {
            "job_type": "prepare",
            "base_dir": str(tmp_path),
            "job_dir": str(tmp_path / "job"),
            "payload": {
                "case_id": "material_a__snapshot_000",
                "input_source": "openmx_dft",
                "structure_path": str(structure_path),
                "output_dir": str(tmp_path / "prepare"),
                "openmx_scf_dir": str(scf_dir),
                "openmx_dat_file": "openmx.dat",
                "openmx_system_name": "SystemName",
                "openmx_nao_max": 14,
            },
        }
    )

    assert result["status"] == "success"
    payload = result["result"]
    case = captured["case"]
    assert isinstance(case, CaseInput)
    assert case.input_source == "openmx_dft"
    assert case.openmx_scf_dir == scf_dir.resolve()
    assert case.openmx_dat_file == "openmx.dat"
    assert case.openmx_system_name == "SystemName"
    assert captured["config"].openmx_scf_max_iter == 1
    assert payload["reused_existing_openmx_outputs"] is True
    assert "graph_data generated via openmx using existing openmx outputs" in payload["notes"]
    assert payload["artifacts"]["graph_data_npz"] == str((tmp_path / "prepare" / "graph" / "graph_data.npz").resolve())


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
                "compare_with_dft": True,
            },
        }
    )

    assert result["status"] == "success"
    payload = result["result"]
    artifacts = payload["artifacts"]
    assert Path(artifacts["dft_hamiltonian_reference"]).exists()
    assert Path(artifacts["dft_hamiltonian_comparison_json"]).exists()
    assert Path(artifacts["hamiltonian_heatmap_plot"]).exists()
    assert Path(artifacts["hamiltonian_scatter_plot"]).exists()
    assert Path(artifacts["hamkit_report"]).exists()
    assert Path(artifacts["band_comparison_plot"]).exists()
    assert Path(artifacts["band_overlay_plot"]).exists()
    assert Path(artifacts["dft_band_comparison_json"]).exists()
    assert payload["completed_tasks"] == ["band"]
    assert payload["metrics"]["dft_hamiltonian"]["enabled"] is True
    assert payload["metrics"]["dft_band"]["enabled"] is True


def test_stage_postprocess_job_skips_optical_absorption_for_dft_metal(tmp_path: Path, monkeypatch) -> None:
    prediction = tmp_path / "prediction_hamiltonian.npy"
    dft_h = np.full((1, 14 * 14), 2.0, dtype=np.float32)
    np.save(prediction, dft_h.copy())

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

    calls: list[tuple[str, tuple[str, ...]]] = []
    metal_error = (
        "Band-edge effective mass requires a semiconductor; "
        "refined gap -1.000000e-01 eV <= gap_tolerance 1.000000e-03 eV"
    )

    def fake_metric_task_safe(**kwargs):
        assert tuple(kwargs["tasks"]) == ("effective_mass",)
        return {"outputs": {}, "error": metal_error, "diagnostics": None}

    def fake_hamkit_postprocess(**kwargs):
        tasks = tuple(str(item) for item in kwargs["tasks"])
        calls.append((str(kwargs.get("model_id")), tasks))
        assert "optical_conductivity" not in tasks

        output_dir = Path(kwargs["output_dir"])
        outputs: dict[str, str] = {}
        if "band" in tasks:
            band_dir = output_dir / "Out" / "Band_Structure"
            band_dir.mkdir(parents=True, exist_ok=True)
            np.savetxt(band_dir / "band.dat", np.asarray([[-0.1, 0.1], [-0.05, 0.05]], dtype=np.float64))
            np.savetxt(band_dir / "x_coor_array.dat", np.asarray([0.0, 1.0], dtype=np.float64))
            (band_dir / "high_symmetry_kpoint.dat").write_text(
                "# label x dx dy dz n\nG 0.0 0 0 0 1\nX 1.0 0.5 0 0 1\n",
                encoding="utf-8",
            )
            (band_dir / "band_info.dat").write_text(
                "\n".join(
                    [
                        "             Fermi Energy (eV):   0.0000",
                        "",
                        "                 Band gap (eV):    0.0000",
                        "        Eigenvalue of VBM (eV):   0.0000",
                        "        Eigenvalue of CBM (eV):   0.0000",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            outputs["band"] = str(band_dir)
        report_path = output_dir / "report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("{}", encoding="utf-8")
        return HamkitRunResult(outputs=outputs, report_path=report_path, backend_used="pyatb")

    monkeypatch.setattr("hambench.service.operations.run_hamkit_postprocess", fake_hamkit_postprocess)
    monkeypatch.setattr(ops, "_run_hamkit_metric_task_safe", fake_metric_task_safe)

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
                "tasks": ["band", "optical_conductivity"],
                "ham_type": "openmx",
                "model_id": "test_model.pkl",
                "compare_with_dft": True,
            },
        }
    )

    assert result["status"] == "success"
    payload = result["result"]
    assert ("openmx_dft", ("band",)) in calls
    assert ("test_model.pkl", ("band",)) in calls
    assert payload["completed_tasks"] == ["band"]
    assert payload["skipped_tasks"][0]["task"] == "optical_conductivity"
    absorption = payload["metrics"]["dft_absorption"]
    assert absorption["enabled"] is False
    assert absorption["status"] == "metallic_skipped"
    assert absorption["dft_classification"]["source"] == "dft_refined_electronic_classification"
    assert absorption["predicted_classification"]["source"] == "predicted_refined_electronic_classification"
    assert absorption["dft_classification"]["classification_basis"] == "hamkit_effective_mass_refined"
    assert "hamkit_optical_conductivity" not in payload["artifacts"]
    assert Path(payload["artifacts"]["dft_absorption_comparison_json"]).exists()


def test_stage_postprocess_job_passes_gap_limited_optical_window(tmp_path: Path, monkeypatch) -> None:
    prediction = tmp_path / "prediction_hamiltonian.npy"
    dft_h = np.full((1, 14 * 14), 2.0, dtype=np.float32)
    np.save(prediction, dft_h.copy())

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

    dft_mass = _write_effective_mass_json(tmp_path / "dft_effective_mass_payload", gap=1.25, refined_gap=1.25)
    pred_mass = _write_effective_mass_json(tmp_path / "pred_effective_mass_payload", gap=0.9, refined_gap=0.9)

    def fake_metric_task_safe(**kwargs):
        source = dft_mass if str(kwargs.get("model_id")) == "openmx_dft" else pred_mass
        return {"outputs": {"effective_mass": str(source)}, "error": None, "diagnostics": None}

    calls: list[dict[str, object]] = []

    def fake_hamkit_postprocess(**kwargs):
        tasks = tuple(str(item) for item in kwargs["tasks"])
        task_options = kwargs.get("task_options") or {}
        calls.append(
            {
                "model_id": str(kwargs.get("model_id")),
                "tasks": tasks,
                "task_options": json.loads(json.dumps(task_options)),
            }
        )

        output_dir = Path(kwargs["output_dir"])
        outputs: dict[str, str] = {}
        if "optical_conductivity" in tasks:
            omega_end = float(task_options["optical_conductivity"]["omega"][1])
            omega = np.linspace(0.0, omega_end, 5, dtype=np.float64)
            real = np.zeros((omega.size, 10), dtype=np.float64)
            imag = np.zeros((omega.size, 10), dtype=np.float64)
            real[:, 0] = omega
            imag[:, 0] = omega
            real[:, 1:] = 4.0
            imag[:, 1:] = 1.0 if str(kwargs.get("model_id")) != "openmx_dft" else 1.1
            optical_dir = output_dir / "Out" / "Optical_Conductivity"
            optical_dir.mkdir(parents=True, exist_ok=True)
            np.savetxt(optical_dir / "dielectric_function_real_part.dat", real)
            np.savetxt(optical_dir / "dielectric_function_imag_part.dat", imag)
            outputs["optical_conductivity"] = str(optical_dir)

        report_path = output_dir / "report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("{}", encoding="utf-8")
        return HamkitRunResult(outputs=outputs, report_path=report_path, backend_used="pyatb")

    monkeypatch.setattr("hambench.service.operations.run_hamkit_postprocess", fake_hamkit_postprocess)
    monkeypatch.setattr(ops, "_run_hamkit_metric_task_safe", fake_metric_task_safe)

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
                "tasks": ["optical_conductivity"],
                "ham_type": "openmx",
                "model_id": "test_model.pkl",
                "compare_with_dft": True,
            },
        }
    )

    assert result["status"] == "success"
    optical_calls = [call for call in calls if "optical_conductivity" in call["tasks"]]
    assert len(optical_calls) == 2
    for call in optical_calls:
        options = call["task_options"]
        assert options["optical_conductivity"]["omega"] == [0.0, 4.25]

    absorption = result["result"]["metrics"]["dft_absorption"]
    assert absorption["omega_window_upper_eV"] == pytest.approx(4.25)
    assert absorption["absorption_window_gap_eV"] == pytest.approx(1.25)
    assert absorption["absorption_window_policy"] == "dft_gap_plus_margin"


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
    dft_mass = _write_effective_mass_json(tmp_path / "dft_effective_mass_payload", gap=0.2, refined_gap=-0.02)
    pred_mass = _write_effective_mass_json(tmp_path / "pred_effective_mass_payload", gap=0.3, refined_gap=-0.03)

    def fake_metric_task_safe(**kwargs):
        source = dft_mass if str(kwargs.get("model_id")) == "openmx_dft" else pred_mass
        return {"outputs": {"effective_mass": str(source)}, "error": None, "diagnostics": None}

    monkeypatch.setattr(ops, "_run_hamkit_metric_task_safe", fake_metric_task_safe)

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
                "compare_with_dft": True,
            },
        }
    )

    assert result["status"] == "success"
    payload = result["result"]
    artifacts = payload["artifacts"]
    assert Path(artifacts["hamkit_report"]).exists()
    assert Path(artifacts["dft_berry_comparison_json"]).exists()
    assert Path(artifacts["berry_heatmap_plot"]).exists()
    assert payload["completed_tasks"] == ["berry"]
    assert payload["metrics"]["dft_berry"]["enabled"] is True
    assert payload["metrics"]["dft_berry"]["classification_basis"] == "hamkit_effective_mass_refined"
    assert payload["metrics"]["dft_berry"]["reference_electronic_type"] == "metal"
    assert payload["metrics"]["dft_berry"]["predicted_electronic_type"] == "metal"
    assert payload["metrics"]["dft_berry"]["dft_refined_band_gap_eV"] == pytest.approx(-0.02)
    comparison_json = json.loads(Path(artifacts["dft_berry_comparison_json"]).read_text(encoding="utf-8"))
    assert comparison_json["reference_electronic_type"] == "metal"


def _write_effective_mass_json(path: Path, *, gap: float, refined_gap: float | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "band_edges",
        "band_gap_eV": gap,
        "fermi_energy_eV": 0.0,
        "vbm": {"principal_masses_me": [0.1, 0.2, 0.3]},
        "cbm": {"principal_masses_me": [0.4, 0.5, 0.6]},
    }
    if refined_gap is not None:
        payload["refined_band_gap_eV"] = refined_gap
    (path / "effective_mass.json").write_text(json.dumps(payload), encoding="utf-8")
    (path / "effective_mass.dat").write_text("effective mass\n", encoding="utf-8")
    return path


def test_effective_mass_payload_with_small_refined_gap_classifies_as_metal(tmp_path: Path) -> None:
    output_dir = _write_effective_mass_json(tmp_path / "band_edge", gap=0.5, refined_gap=-0.02)
    classification = ops._classify_effective_mass_attempt(
        {"outputs": {"effective_mass": str(output_dir)}, "error": None},
        output_dir=output_dir,
        gap_tolerance_ev=1.0e-3,
        role="dft",
    )

    assert classification["electronic_type"] == "metal"
    assert classification["status"] == "classified_by_band_edge_rejection"
    assert classification["band_gap_source"] == "refined"
    assert classification["band_gap_eV"] == pytest.approx(-0.02)


def _write_transport_dir(path: Path, *, mass: float) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "effective-mass.dat").write_text(
        "Temperature = 300.000000\n"
        "   Energy-fermi(eV) effective-mass(me )\n"
        f"      0.000000      {mass:.8e}\n",
        encoding="utf-8",
    )
    return path


def _dummy_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    prediction = tmp_path / "prediction.npy"
    dft = tmp_path / "dft.npy"
    graph = tmp_path / "graph_data.npz"
    structure = tmp_path / "POSCAR"
    np.save(prediction, np.zeros((1, 4), dtype=np.float32))
    np.save(dft, np.zeros((1, 4), dtype=np.float32))
    np.savez(graph, z=np.array([14], dtype=np.int64))
    structure.write_text("Si\n", encoding="utf-8")
    return prediction, dft, graph, structure


def test_effective_mass_dense_grid_rescues_type_mismatch(tmp_path: Path, monkeypatch) -> None:
    prediction, dft_h, graph, structure = _dummy_inputs(tmp_path)
    sources = tmp_path / "sources"
    pred_default_semiconductor = _write_effective_mass_json(sources / "pred_default_semiconductor", gap=0.5, refined_gap=0.4)
    dft_transport = _write_transport_dir(sources / "dft_transport", mass=1.0)
    pred_transport = _write_transport_dir(sources / "pred_transport", mass=1.2)

    metal_error = (
        "Band-edge effective mass requires a semiconductor; "
        "sampled gap 1.000000e-04 eV <= gap_tolerance 1.000000e-03 eV"
    )

    def fake_metric_task_safe(**kwargs):
        name = Path(kwargs["output_dir"]).name
        tasks = tuple(kwargs["tasks"])
        if tasks == ("effective_mass",):
            if name == "dft_effective_mass":
                return {"outputs": {}, "error": metal_error}
            if name == "nn_effective_mass_classify":
                return {"outputs": {"effective_mass": str(pred_default_semiconductor)}, "error": None}
            if name == "dft_effective_mass_dense":
                return {"outputs": {}, "error": metal_error}
            if name == "nn_effective_mass_classify_dense":
                return {"outputs": {}, "error": metal_error}
        if tasks == ("boltz_transport",):
            if name == "dft_transport_mass":
                return {"outputs": {"boltz_transport": str(dft_transport)}, "error": None}
            if name == "nn_transport_mass":
                return {"outputs": {"boltz_transport": str(pred_transport)}, "error": None}
        raise AssertionError(f"unexpected call: output_dir={name}, tasks={tasks}")

    monkeypatch.setattr(ops, "_run_hamkit_metric_task_safe", fake_metric_task_safe)

    result = ops._run_effective_mass_comparison(
        prediction_hamiltonian_path=prediction,
        dft_hamiltonian_path=dft_h,
        graph_data_path=graph,
        structure_path=structure,
        runtime_root=tmp_path / "runtime",
        compare_root=tmp_path / "compare",
        ham_type="openmx",
        predicted_result=None,
        dft_result=None,
        section={},
    )

    metrics = result["metrics"]
    assert metrics["valid"] is True
    assert metrics["status"] == "ok"
    assert metrics["reference_electronic_type"] == "metal"
    assert metrics["predicted_electronic_type"] == "metal"
    assert metrics["dense_grid_recheck_performed"] is True
    assert metrics["dense_grid_recheck_reason"] == "type_mismatch"
    assert metrics["reference_classification_source"] == "dense"
    assert metrics["predicted_classification_source"] == "dense"
    assert metrics["rescued_by_dense_grid"] is True
    assert metrics["transport_effective_mass_dft_me"] == pytest.approx(1.0)
    assert metrics["transport_effective_mass_predicted_me"] == pytest.approx(1.2)


def test_effective_mass_records_hamkit_transport_diagnostics(tmp_path: Path, monkeypatch) -> None:
    prediction, dft_h, graph, structure = _dummy_inputs(tmp_path)
    sources = tmp_path / "sources"
    dft_transport = _write_transport_dir(sources / "dft_transport", mass=1.0)
    pred_transport = _write_transport_dir(sources / "pred_transport", mass=1.2)

    metal_error = (
        "Band-edge effective mass requires a semiconductor; "
        "sampled gap 1.000000e-04 eV <= gap_tolerance 1.000000e-03 eV"
    )
    diagnostics = {
        "boltz_transport": {
            "window_policy": "shrink",
            "window_original": [-0.5, 0.5],
            "window_used": [-0.5, -0.05],
            "has_problem": True,
        }
    }

    def fake_metric_task_safe(**kwargs):
        name = Path(kwargs["output_dir"]).name
        tasks = tuple(kwargs["tasks"])
        if tasks == ("effective_mass",):
            return {"outputs": {}, "error": metal_error, "diagnostics": None}
        if tasks == ("boltz_transport",):
            assert kwargs["task_options"]["boltz_transport"]["window_policy"] == "shrink"
            if name == "dft_transport_mass":
                return {"outputs": {"boltz_transport": str(dft_transport)}, "error": None, "diagnostics": diagnostics}
            if name == "nn_transport_mass":
                return {"outputs": {"boltz_transport": str(pred_transport)}, "error": None, "diagnostics": diagnostics}
        raise AssertionError(f"unexpected call: output_dir={name}, tasks={tasks}")

    monkeypatch.setattr(ops, "_run_hamkit_metric_task_safe", fake_metric_task_safe)

    result = ops._run_effective_mass_comparison(
        prediction_hamiltonian_path=prediction,
        dft_hamiltonian_path=dft_h,
        graph_data_path=graph,
        structure_path=structure,
        runtime_root=tmp_path / "runtime",
        compare_root=tmp_path / "compare",
        ham_type="openmx",
        predicted_result=None,
        dft_result=None,
        section={},
    )

    metrics = result["metrics"]
    assert metrics["reference_classification"]["transport_diagnostics"] == diagnostics["boltz_transport"]
    assert metrics["predicted_classification"]["transport_diagnostics"] == diagnostics["boltz_transport"]


def test_effective_mass_dense_grid_rescue_can_resolve_reference_unknown(tmp_path: Path, monkeypatch) -> None:
    prediction, dft_h, graph, structure = _dummy_inputs(tmp_path)
    sources = tmp_path / "sources"
    dft_transport = _write_transport_dir(sources / "dft_transport", mass=2.0)
    pred_transport = _write_transport_dir(sources / "pred_transport", mass=2.5)

    metal_error = (
        "Band-edge effective mass requires a semiconductor; "
        "sampled gap 2.000000e-04 eV <= gap_tolerance 1.000000e-03 eV"
    )

    def fake_metric_task_safe(**kwargs):
        name = Path(kwargs["output_dir"]).name
        tasks = tuple(kwargs["tasks"])
        if tasks == ("effective_mass",):
            if name == "dft_effective_mass":
                return {"outputs": {}, "error": "tools.cpp: The algorithm failed to compute eigenvalues."}
            if name == "nn_effective_mass_classify":
                return {"outputs": {}, "error": metal_error}
            if name == "dft_effective_mass_dense":
                return {"outputs": {}, "error": metal_error}
            if name == "nn_effective_mass_classify_dense":
                return {"outputs": {}, "error": metal_error}
        if tasks == ("boltz_transport",):
            if name == "dft_transport_mass":
                return {"outputs": {"boltz_transport": str(dft_transport)}, "error": None}
            if name == "nn_transport_mass":
                return {"outputs": {"boltz_transport": str(pred_transport)}, "error": None}
        raise AssertionError(f"unexpected call: output_dir={name}, tasks={tasks}")

    monkeypatch.setattr(ops, "_run_hamkit_metric_task_safe", fake_metric_task_safe)

    result = ops._run_effective_mass_comparison(
        prediction_hamiltonian_path=prediction,
        dft_hamiltonian_path=dft_h,
        graph_data_path=graph,
        structure_path=structure,
        runtime_root=tmp_path / "runtime",
        compare_root=tmp_path / "compare",
        ham_type="openmx",
        predicted_result=None,
        dft_result=None,
        section={},
    )

    metrics = result["metrics"]
    assert metrics["valid"] is True
    assert metrics["reference_electronic_type"] == "metal"
    assert metrics["predicted_electronic_type"] == "metal"
    assert metrics["dense_grid_recheck_performed"] is True
    assert metrics["dense_grid_recheck_reason"] == "reference_type_unknown"
    assert metrics["reference_classification_source"] == "dense"
    assert metrics["predicted_classification_source"] == "dense"
    assert metrics["rescued_by_dense_grid"] is True


def test_effective_mass_dense_grid_keeps_invalid_when_mismatch_persists(tmp_path: Path, monkeypatch) -> None:
    prediction, dft_h, graph, structure = _dummy_inputs(tmp_path)
    sources = tmp_path / "sources"
    pred_default_semiconductor = _write_effective_mass_json(sources / "pred_default_semiconductor", gap=0.6, refined_gap=0.5)
    pred_dense_semiconductor = _write_effective_mass_json(sources / "pred_dense_semiconductor", gap=0.7, refined_gap=0.55)
    dft_transport = _write_transport_dir(sources / "dft_transport", mass=1.4)

    metal_error = (
        "Band-edge effective mass requires a semiconductor; "
        "sampled gap 1.000000e-04 eV <= gap_tolerance 1.000000e-03 eV"
    )

    def fake_metric_task_safe(**kwargs):
        name = Path(kwargs["output_dir"]).name
        tasks = tuple(kwargs["tasks"])
        if tasks == ("effective_mass",):
            if name == "dft_effective_mass":
                return {"outputs": {}, "error": metal_error}
            if name == "nn_effective_mass_classify":
                return {"outputs": {"effective_mass": str(pred_default_semiconductor)}, "error": None}
            if name == "dft_effective_mass_dense":
                return {"outputs": {}, "error": metal_error}
            if name == "nn_effective_mass_classify_dense":
                return {"outputs": {"effective_mass": str(pred_dense_semiconductor)}, "error": None}
        if tasks == ("boltz_transport",) and name == "dft_transport_mass":
            return {"outputs": {"boltz_transport": str(dft_transport)}, "error": None}
        raise AssertionError(f"unexpected call: output_dir={name}, tasks={tasks}")

    monkeypatch.setattr(ops, "_run_hamkit_metric_task_safe", fake_metric_task_safe)

    result = ops._run_effective_mass_comparison(
        prediction_hamiltonian_path=prediction,
        dft_hamiltonian_path=dft_h,
        graph_data_path=graph,
        structure_path=structure,
        runtime_root=tmp_path / "runtime",
        compare_root=tmp_path / "compare",
        ham_type="openmx",
        predicted_result=None,
        dft_result=None,
        section={},
    )

    metrics = result["metrics"]
    assert metrics["valid"] is False
    assert metrics["status"] == "type_mismatch"
    assert metrics["reference_electronic_type"] == "metal"
    assert metrics["predicted_electronic_type"] == "semiconductor"
    assert metrics["dense_grid_recheck_performed"] is True
    assert metrics["dense_grid_recheck_reason"] == "type_mismatch"
    assert metrics["reference_classification_source"] == "dense"
    assert metrics["predicted_classification_source"] == "dense"
    assert metrics["rescued_by_dense_grid"] is False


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
