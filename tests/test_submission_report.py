from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hambench.integrations.hamnet import get_hamnet_schema_version
from hambench.orchestrator.server import SUBMISSION_HASH, _submission_status
from hambench.report.latex import _case_metric_label, _render_evaluation_sections
from hambench.report.submission import build_submission_report
from hambench.report.writer import write_run_report


class _DummyRedis:
    def __init__(self, payload: dict[str, dict[str, str]]) -> None:
        self.payload = payload

    def hget(self, name: str, key: str) -> str | None:
        return self.payload.get(name, {}).get(key)

    def hset(self, name: str, key: str, value: str) -> None:
        self.payload.setdefault(name, {})[key] = value


_VALID_SI_POSCAR = """Si
1.0
5.43 0.0 0.0
0.0 5.43 0.0
0.0 0.0 5.43
Si
1
Direct
0.0 0.0 0.0
"""


def test_latex_case_metric_labels_do_not_duplicate_group_names() -> None:
    assert _case_metric_label("Hamiltonian", "absolute_error_mae") == "Zero-aligned Hamiltonian MAE [eV]"
    assert _case_metric_label("Hamiltonian", "raw_absolute_error_mae") == "Raw Hamiltonian MAE [eV]"
    assert _case_metric_label("Berry", "absolute_error_rmse") == "Berry-curvature RMSE [Bohr²]"
    assert _case_metric_label("Band", "absolute_error_mae") == "Primary-window band MAE [eV]"
    assert _case_metric_label("Band", "absolute_error_mae_all") == "All-band MAE [eV]"
    assert _case_metric_label("Band", "band_gap_absolute_error") == "Band gap absolute error [eV]"
    assert _case_metric_label("DOS", "dos_mae") == "Total DOS MAE [states/eV/cell]"
    assert _case_metric_label("DOS", "normalized_dos_mae") == "Normalized DOS MAE [1/eV]"
    assert _case_metric_label("Effective mass", "effective_mass_mae_me") == "Band-edge effective-mass MAE [m_e]"
    assert (
        _case_metric_label("Effective mass", "effective_mass_absolute_error_me")
        == "Transport effective-mass absolute error [m_e]"
    )
    assert (
        _case_metric_label("Effective mass", "effective_mass_relative_error")
        == "Transport effective-mass relative error"
    )


def test_latex_capability_evaluation_starts_with_overview_table() -> None:
    report = {
        "evaluation_by_bucket": {
            "zero_k": {
                "model_fidelity": {
                    "hamiltonian_mae": {"median": 1.0},
                    "normalized_hamiltonian_mae": {"median": 0.045},
                    "hamiltonian_relative_error": {"median": 0.123},
                },
                "band_usability": {"band_mae": {"median": 0.2}},
                "berry_usability": {"berry_mae": {"median": 0.3}},
                "dos_usability": {"normalized_dos_mae": {"median": 0.4}},
                "absorption_usability": {
                    "absorption_mae_cm_inv": {"median": 5.0},
                    "normalized_absorption_mae": {"median": 0.05},
                },
                "polarization_usability": {"polarization_vector_error_norm_C_m2": {"median": 0.6}},
                "effective_mass": {"band_edge_mass_mae": {"median": 0.7}},
            },
            "finite_t": {
                "model_fidelity": {
                    "hamiltonian_mae": {"median": 2.0},
                    "normalized_hamiltonian_mae": {"median": 0.067},
                    "hamiltonian_relative_error": {"median": 0.234},
                },
                "band_usability": {"band_mae": {"median": 1.2}},
                "berry_usability": {"berry_mae": {"median": 1.3}},
                "dos_usability": {"normalized_dos_mae": {"median": 1.4}},
                "absorption_usability": {
                    "absorption_mae_cm_inv": {"median": 15.0},
                    "normalized_absorption_mae": {"median": 0.15},
                },
                "polarization_usability": {"polarization_vector_error_norm_C_m2": {"median": 1.6}},
                "effective_mass": {"band_edge_mass_mae": {"median": 1.7}},
            },
        }
    }

    latex = _render_evaluation_sections(report)

    assert latex.index(r"\subsection{Overview}") < latex.index(r"\subsection{Model Fidelity}")
    overview = latex[latex.index(r"\subsection{Overview}") : latex.index(r"\subsection{Model Fidelity}")]
    assert "Zero-aligned Hamiltonian MAE median [eV]" in latex
    assert "Primary low-energy band MAE median [eV]" in latex
    assert "Berry MAE median [Bohr²]" in latex
    assert "Normalized DOS MAE median [1/eV]" in latex
    assert r"Absorption MAE median [cm\textasciicircum{}-1]" in latex
    assert "Normalized Absorption MAE median" not in overview
    assert r"Polarization vector error norm median [C/m\textasciicircum{}2]" in latex
    assert r"Band-edge mass MAE median [m\_e]" in latex
    assert r"27.2114 (4.5\%)" in overview
    assert r"5 (5\%)" in overview


def test_build_submission_report_uses_reduced_formula_for_case_display(tmp_path: Path) -> None:
    out_dir = tmp_path / "batch_out"
    case_dir = out_dir / "cases" / "case_00"
    case_dir.mkdir(parents=True, exist_ok=True)
    poscar = case_dir / "POSCAR"
    poscar.write_text(_VALID_SI_POSCAR, encoding="utf-8")

    submission = {
        "id": "sub_formula",
        "state": "success",
        "cases": [
            {
                "case_id": "wbm-1-47401__POSCAR_200K_5",
                "source_path": str(poscar),
                "workdir": str(case_dir),
                "workflow_id": "wf-ok",
            }
        ],
        "config": {
            "out": str(out_dir),
        },
    }
    workflows = [
        {
            "id": "wf-ok",
            "state": "success",
            "details": {
                "status": "completed",
                "workflow_params": {"case_id": "wbm-1-47401__POSCAR_200K_5"},
                "structure_file_path": str(poscar),
                "workdir": str(case_dir),
                "artifacts": {"structure": str(poscar)},
                "results": {"prepare": {"case_id": "wbm-1-47401__POSCAR_200K_5"}},
            },
        }
    ]

    report = build_submission_report(submission, workflows=workflows)
    assert report["cases"][0]["formula"] == "Si"

    json_path, md_path = write_run_report(out_dir, report)
    assert json_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "### Si" in md_text
    assert "- case_id: `wbm-1-47401__POSCAR_200K_5`" in md_text
    tex_text = (out_dir / "latex_report" / "report.tex").read_text(encoding="utf-8")
    assert r"\subsection{Si}" in tex_text
    assert "Chemical formula & Si" in tex_text


def test_effective_mass_invalid_breakdown_is_bucketed(tmp_path: Path) -> None:
    out_dir = tmp_path / "batch_out"
    cases = [
        ("case_0k", "case_0k__POSCAR_0K_0", "type_mismatch"),
        ("case_100k", "case_100k__POSCAR_100K_1", "missing_transport_output"),
    ]
    case_entries = []
    for dirname, case_id, status in cases:
        case_dir = out_dir / "cases" / dirname
        case_dir.mkdir(parents=True, exist_ok=True)
        poscar = case_dir / "POSCAR"
        poscar.write_text(_VALID_SI_POSCAR, encoding="utf-8")
        (case_dir / "status").mkdir(parents=True, exist_ok=True)
        success_payload = {
            "stage_code": "SUCCESS",
            "artifacts": {
                "structure": str(poscar),
            },
            "results": {
                "prepare": {"case_id": case_id},
                "postprocess": {
                    "tasks": ["effective_mass"],
                    "metrics": {
                        "effective_mass": {
                            "enabled": True,
                            "valid": False,
                            "status": status,
                            "type_mismatch": status == "type_mismatch",
                            "reference_electronic_type": "metal",
                            "predicted_electronic_type": "semiconductor" if status == "type_mismatch" else "metal",
                            "metric_kind": "transport",
                        }
                    },
                },
            },
        }
        (case_dir / "status" / "SUCCESS.json").write_text(
            json.dumps(success_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        case_entries.append(
            {
                "case_id": case_id,
                "source_path": str(poscar),
                "workdir": str(case_dir),
                "workflow_id": dirname,
            }
        )

    report = build_submission_report(
        {
            "id": "sub_mass_invalid",
            "state": "success",
            "cases": case_entries,
            "config": {"out": str(out_dir)},
        }
    )

    rows = {
        row["kind"]: row
        for row in report["evaluation"]["effective_mass"]["invalid_case_breakdown"]
    }
    assert rows["type_mismatch"] == {"kind": "type_mismatch", "total": 1, "zero_k": 1, "finite_t": 0}
    assert rows["missing_transport_output"] == {
        "kind": "missing_transport_output",
        "total": 1,
        "zero_k": 0,
        "finite_t": 1,
    }

    json_path, md_path = write_run_report(out_dir, report)
    written = json.loads(json_path.read_text(encoding="utf-8"))
    zero_rows = {
        row["kind"]: row
        for row in written["evaluation_by_bucket"]["zero_k"]["effective_mass"]["invalid_case_breakdown"]
    }
    finite_rows = {
        row["kind"]: row
        for row in written["evaluation_by_bucket"]["finite_t"]["effective_mass"]["invalid_case_breakdown"]
    }
    assert zero_rows["type_mismatch"]["total"] == 1
    assert finite_rows["missing_transport_output"]["total"] == 1
    assert "| `type_mismatch` | 1 | 0 | 1 |" in md_path.read_text(encoding="utf-8")
    tex_text = (out_dir / "latex_report" / "report.tex").read_text(encoding="utf-8")
    assert "Invalid case breakdown" in tex_text
    assert r"\mbox{\texttt{type\_mismatch}} & 1 & 0" in tex_text
    assert r"\mbox{\texttt{missing\_transport\_output}} & 0 & 1" in tex_text


def test_absorption_report_excludes_metallic_skipped_cases_from_statistics(tmp_path: Path) -> None:
    out_dir = tmp_path / "batch_out"
    specs = [
        ("case_gapped", "case_gapped__POSCAR_0K_0", {"enabled": True, "absorption_mae_cm_inv": 2.5}),
        (
            "case_metal",
            "case_metal__POSCAR_0K_1",
            {
                "enabled": False,
                "valid": False,
                "status": "metallic_skipped",
                "dft_electronic_type": "metal",
            },
        ),
    ]
    case_entries = []
    for dirname, case_id, absorption_metrics in specs:
        case_dir = out_dir / "cases" / dirname
        case_dir.mkdir(parents=True, exist_ok=True)
        poscar = case_dir / "POSCAR"
        poscar.write_text(_VALID_SI_POSCAR, encoding="utf-8")
        (case_dir / "status").mkdir(parents=True, exist_ok=True)
        success_payload = {
            "stage_code": "SUCCESS",
            "artifacts": {"structure": str(poscar)},
            "results": {
                "prepare": {"case_id": case_id},
                "postprocess": {
                    "tasks": ["optical_conductivity"],
                    "metrics": {"dft_absorption": absorption_metrics},
                },
            },
        }
        (case_dir / "status" / "SUCCESS.json").write_text(
            json.dumps(success_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        case_entries.append(
            {
                "case_id": case_id,
                "source_path": str(poscar),
                "workdir": str(case_dir),
                "workflow_id": dirname,
            }
        )

    report = build_submission_report(
        {
            "id": "sub_absorption_skip",
            "state": "success",
            "cases": case_entries,
            "config": {"out": str(out_dir)},
        }
    )

    absorption = report["evaluation"]["absorption_usability"]
    assert absorption["cases_compared"] == 1
    assert absorption["skipped_cases"] == 1
    assert absorption["metal_skipped_cases"] == 1
    assert absorption["type_mismatch_skipped_cases"] == 0
    assert absorption["classification_unavailable_skipped_cases"] == 0
    assert absorption["absorption_mae_cm_inv"]["count"] == 1
    assert absorption["absorption_mae_cm_inv"]["median"] == 2.5
    assert report["cases"][1]["metrics"]["dft_absorption"]["status"] == "metallic_skipped"

    json_path, md_path = write_run_report(out_dir, report)
    written = json.loads(json_path.read_text(encoding="utf-8"))
    assert written["evaluation"]["absorption_usability"]["metal_skipped_cases"] == 1
    assert "metal_skipped_cases" in md_path.read_text(encoding="utf-8")


def test_dos_absorption_and_polarization_are_promoted_to_report_summaries(tmp_path: Path) -> None:
    out_dir = tmp_path / "batch_out"
    specs = [
        ("case_zero", "case_zero__POSCAR_0K_0", 1.0, 10.0, 0.1),
        ("case_finite", "case_finite__POSCAR_100K_1", 3.0, 30.0, 0.3),
    ]
    case_entries = []
    for dirname, case_id, dos_mae, absorption_mae, polarization_error in specs:
        case_dir = out_dir / "cases" / dirname
        case_dir.mkdir(parents=True, exist_ok=True)
        poscar = case_dir / "POSCAR"
        poscar.write_text(_VALID_SI_POSCAR, encoding="utf-8")
        (case_dir / "status").mkdir(parents=True, exist_ok=True)
        success_payload = {
            "stage_code": "SUCCESS",
            "artifacts": {"structure": str(poscar)},
            "results": {
                "prepare": {"case_id": case_id},
                "postprocess": {
                    "tasks": ["pdos", "optical_conductivity", "polarization"],
                    "metrics": {
                        "dft_dos": {
                            "enabled": True,
                            "valid": True,
                            "dos_mae": dos_mae,
                            "dos_rmse": dos_mae + 0.5,
                            "normalized_dos_mae": dos_mae / 10.0,
                            "spectral_shape_similarity": 0.9 - dos_mae / 100.0,
                            "fermi_dos_absolute_error": dos_mae / 2.0,
                        },
                        "dft_absorption": {
                            "enabled": True,
                            "valid": True,
                            "status": "compared",
                            "absorption_mae_cm_inv": absorption_mae,
                            "normalized_absorption_mae": absorption_mae / 100.0,
                            "spectral_shape_similarity": 0.8 + absorption_mae / 1000.0,
                            "absorption_rmse_cm_inv": absorption_mae + 1.0,
                            "absorption_max_abs_error_cm_inv": absorption_mae + 2.0,
                            "peak_energy_absolute_error_eV_xx": 0.1,
                            "peak_energy_absolute_error_eV_yy": 0.2,
                            "peak_energy_absolute_error_eV_zz": 0.3,
                        },
                        "dft_polarization": {
                            "enabled": True,
                            "valid": True,
                            "status": "compared",
                            "polarization_vector_error_norm_C_m2": polarization_error,
                            "polarization_abs_error_C_m2_a": polarization_error,
                            "polarization_abs_error_C_m2_b": polarization_error / 2.0,
                            "polarization_abs_error_C_m2_c": polarization_error / 4.0,
                        },
                    },
                },
            },
        }
        (case_dir / "status" / "SUCCESS.json").write_text(
            json.dumps(success_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        case_entries.append(
            {
                "case_id": case_id,
                "source_path": str(poscar),
                "workdir": str(case_dir),
                "workflow_id": dirname,
            }
        )

    report = build_submission_report(
        {
            "id": "sub_new_physics",
            "state": "success",
            "cases": case_entries,
            "config": {"out": str(out_dir)},
        }
    )

    assert report["metrics"]["dft_dos"]["cases_compared"] == 2
    assert report["metrics"]["dft_dos"]["fields"]["dos_mae"]["median"] == 2.0
    assert report["metrics"]["dft_dos"]["fields"]["spectral_shape_similarity"]["median"] == 0.88
    assert report["metrics"]["dft_absorption"]["fields"]["absorption_mae_cm_inv"]["median"] == 20.0
    assert report["metrics"]["dft_absorption"]["fields"]["normalized_absorption_mae"]["median"] == 0.2
    assert abs(report["metrics"]["dft_absorption"]["fields"]["spectral_shape_similarity"]["median"] - 0.82) < 1.0e-12
    assert report["evaluation"]["dos_usability"]["dos_unit"] == "states/eV/cell"
    assert report["evaluation"]["dos_usability"]["spectral_shape_similarity"]["median"] == 0.88
    assert abs(report["evaluation"]["absorption_usability"]["spectral_shape_similarity"]["median"] - 0.82) < 1.0e-12
    assert "integrated_dos_absolute_error" not in report["metrics"]["dft_dos"]["fields"]
    assert "integrated_dos_absolute_error" not in report["evaluation"]["dos_usability"]
    assert "integrated_dos_unit" not in report["evaluation"]["dos_usability"]
    polarization_median = report["metrics"]["dft_polarization"]["fields"][
        "polarization_vector_error_norm_C_m2"
    ]["median"]
    assert abs(polarization_median - 0.2) < 1.0e-12

    json_path, _md_path = write_run_report(out_dir, report)
    written = json.loads(json_path.read_text(encoding="utf-8"))
    assert written["metrics"]["dft_dos"]["cases_compared"] == 2
    assert written["metrics"]["dft_absorption"]["cases_compared"] == 2
    assert written["metrics"]["dft_polarization"]["cases_compared"] == 2
    tex_text = (out_dir / "latex_report" / "report.tex").read_text(encoding="utf-8")
    assert r"\subsection{DOS Usability}" in tex_text
    assert "Integrated DOS absolute error" not in tex_text
    assert r"\subsection{Absorption Usability}" in tex_text
    assert r"\subsection{Polarization Usability}" in tex_text
    assert "DOS MAE median [states/eV/cell]" in tex_text
    assert "DOS spectral-shape similarity median" in tex_text
    assert "Absorption MAE median" in tex_text
    assert "Absorption spectral-shape similarity median" in tex_text
    assert "Normalized Absorption MAE median" in tex_text
    assert "Polarization vector error norm median" in tex_text


def test_berry_report_splits_refined_metal_and_nonmetal_cases(tmp_path: Path) -> None:
    out_dir = tmp_path / "batch_out"
    specs = [
        (
            "case_metal",
            "case_metal__POSCAR_0K_0",
            {
                "enabled": True,
                "compared_points": 4,
                "absolute_error_sum": 4.0,
                "absolute_error_squared_sum": 4.0,
                "absolute_error_mae": 1.0,
                "absolute_error_rmse": 1.0,
                "absolute_error_max": 1.0,
                "signed_error_mean": 0.0,
                "correlation": 0.5,
            },
            {
                "enabled": True,
                "reference_electronic_type": "metal",
                "predicted_electronic_type": "metal",
                "dft_refined_band_gap_eV": -0.02,
                "predicted_refined_band_gap_eV": -0.03,
            },
        ),
        (
            "case_nonmetal",
            "case_nonmetal__POSCAR_0K_1",
            {
                "enabled": True,
                "compared_points": 2,
                "absolute_error_sum": 8.0,
                "absolute_error_squared_sum": 32.0,
                "absolute_error_mae": 4.0,
                "absolute_error_rmse": 4.0,
                "absolute_error_max": 4.0,
                "signed_error_mean": 0.0,
                "correlation": 0.8,
                "reference_electronic_type": "semiconductor",
                "predicted_electronic_type": "semiconductor",
                "classification_basis": "hamkit_effective_mass_refined",
            },
            {"enabled": False},
        ),
    ]
    case_entries = []
    for dirname, case_id, berry_metrics, mass_metrics in specs:
        case_dir = out_dir / "cases" / dirname
        case_dir.mkdir(parents=True, exist_ok=True)
        poscar = case_dir / "POSCAR"
        poscar.write_text(_VALID_SI_POSCAR, encoding="utf-8")
        (case_dir / "status").mkdir(parents=True, exist_ok=True)
        success_payload = {
            "stage_code": "SUCCESS",
            "artifacts": {"structure": str(poscar)},
            "results": {
                "prepare": {"case_id": case_id},
                "postprocess": {
                    "tasks": ["berry"],
                    "metrics": {
                        "dft_berry": berry_metrics,
                        "effective_mass": mass_metrics,
                    },
                },
            },
        }
        (case_dir / "status" / "SUCCESS.json").write_text(
            json.dumps(success_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        case_entries.append(
            {
                "case_id": case_id,
                "source_path": str(poscar),
                "workdir": str(case_dir),
                "workflow_id": dirname,
            }
        )

    report = build_submission_report(
        {
            "id": "sub_berry_split",
            "state": "success",
            "cases": case_entries,
            "config": {"out": str(out_dir)},
        }
    )

    berry = report["evaluation"]["berry_usability"]
    assert berry["classification_basis"] == "hamkit_effective_mass_refined"
    assert berry["metal_cases"] == 1
    assert berry["nonmetal_cases"] == 1
    assert berry["unknown_electronic_type_cases"] == 0
    assert report["evaluation"]["berry_metal_usability"]["berry_mae"]["median"] == 1.0
    assert report["evaluation"]["berry_nonmetal_usability"]["berry_mae"]["median"] == 4.0
    assert report["cases"][0]["metrics"]["dft_berry"]["reference_electronic_type"] == "metal"
    assert report["cases"][0]["evaluation"]["berry_usability"]["type_bucket"] == "metal"
    assert report["metrics"]["dft_berry"]["by_electronic_type"]["metal"]["cases_compared"] == 1
    assert report["metrics"]["dft_berry"]["by_electronic_type"]["nonmetal"]["absolute_error_mae"] == 4.0

    _, md_path = write_run_report(out_dir, report)
    written = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    zero_k_berry = written["evaluation_by_bucket"]["zero_k"]["berry_usability"]
    assert zero_k_berry["classification_basis"] == "hamkit_effective_mass_refined"
    assert zero_k_berry["metal_cases"] == 1
    assert zero_k_berry["nonmetal_cases"] == 1
    assert written["evaluation_by_bucket"]["zero_k"]["berry_metal_usability"]["berry_mae"]["median"] == 1.0
    assert written["evaluation_by_bucket"]["zero_k"]["berry_nonmetal_usability"]["berry_mae"]["median"] == 4.0
    markdown = md_path.read_text(encoding="utf-8")
    assert "### Berry By Electronic Type" in markdown
    assert markdown.count("- metal_cases_compared: 1") >= 2
    assert "- nonmetal_berry_mae_median: 4.0" in markdown


def test_band_mae_is_summarized_for_dft_gap_above_threshold(tmp_path: Path) -> None:
    out_dir = tmp_path / "batch_out"
    specs = [
        ("case_0k_gapped", "case_0k_gapped__POSCAR_0K_0", 0.20, 0.40),
        ("case_0k_smallgap", "case_0k_smallgap__POSCAR_0K_0", 0.05, 9.00),
        ("case_100k_gapped", "case_100k_gapped__POSCAR_100K_1", 0.30, 0.60),
    ]
    case_entries = []
    for dirname, case_id, dft_gap, band_mae in specs:
        case_dir = out_dir / "cases" / dirname
        case_dir.mkdir(parents=True, exist_ok=True)
        poscar = case_dir / "POSCAR"
        poscar.write_text(_VALID_SI_POSCAR, encoding="utf-8")
        (case_dir / "status").mkdir(parents=True, exist_ok=True)
        success_payload = {
            "stage_code": "SUCCESS",
            "artifacts": {"structure": str(poscar)},
            "results": {
                "prepare": {"case_id": case_id},
                "postprocess": {
                    "tasks": ["band"],
                    "metrics": {
                        "dft_band": {
                            "enabled": True,
                            "absolute_error_mae": band_mae,
                            "absolute_error_mae_all": band_mae + 1.0,
                            "band_gap_absolute_error": 0.01,
                            "dft_band_gap": dft_gap,
                            "comparison_window_mode": "dft_frontier_window",
                            "comparison_alignment_mode": "midgap",
                        }
                    },
                },
            },
        }
        (case_dir / "status" / "SUCCESS.json").write_text(
            json.dumps(success_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        case_entries.append(
            {
                "case_id": case_id,
                "source_path": str(poscar),
                "workdir": str(case_dir),
                "workflow_id": dirname,
            }
        )

    report = build_submission_report(
        {
            "id": "sub_gapped_band_mae",
            "state": "success",
            "cases": case_entries,
            "config": {"out": str(out_dir)},
        }
    )

    band = report["evaluation"]["band_usability"]
    assert band["gapped_cases"] == 2
    assert band["gapped_band_mae"]["count"] == 2
    assert band["gapped_band_mae"]["median"] == 0.5

    json_path, md_path = write_run_report(out_dir, report)
    written = json.loads(json_path.read_text(encoding="utf-8"))
    assert written["evaluation_by_bucket"]["zero_k"]["band_usability"]["gapped_cases"] == 1
    assert written["evaluation_by_bucket"]["zero_k"]["band_usability"]["gapped_band_mae"]["median"] == 0.4
    assert written["evaluation_by_bucket"]["finite_t"]["band_usability"]["gapped_cases"] == 1
    assert written["evaluation_by_bucket"]["finite_t"]["band_usability"]["gapped_band_mae"]["median"] == 0.6
    assert "dft_gap_gt_0p1ev_primary_low_energy_band_mae_median_ev" in md_path.read_text(encoding="utf-8")
    tex_text = (out_dir / "latex_report" / "report.tex").read_text(encoding="utf-8")
    assert "DFT gap > 0.1 eV band MAE median" in tex_text


def test_band_gap_threshold_summary_prefers_refined_gap(tmp_path: Path) -> None:
    out_dir = tmp_path / "batch_out"
    specs = [
        ("case_refined_gapped", "case_refined_gapped__POSCAR_0K_0", 0.0, 0.30, 0.40),
        ("case_refined_smallgap", "case_refined_smallgap__POSCAR_100K_1", 0.30, 0.05, 9.00),
    ]
    case_entries = []
    for dirname, case_id, path_gap, refined_gap, band_mae in specs:
        case_dir = out_dir / "cases" / dirname
        case_dir.mkdir(parents=True, exist_ok=True)
        poscar = case_dir / "POSCAR"
        poscar.write_text(_VALID_SI_POSCAR, encoding="utf-8")
        (case_dir / "status").mkdir(parents=True, exist_ok=True)
        success_payload = {
            "stage_code": "SUCCESS",
            "artifacts": {"structure": str(poscar)},
            "results": {
                "prepare": {"case_id": case_id},
                "postprocess": {
                    "tasks": ["band", "effective_mass"],
                    "metrics": {
                        "dft_band": {
                            "enabled": True,
                            "absolute_error_mae": band_mae,
                            "absolute_error_mae_all": band_mae + 1.0,
                            "band_gap_absolute_error": 0.01,
                            "dft_band_gap": path_gap,
                            "comparison_window_mode": "dft_frontier_window",
                            "comparison_alignment_mode": "midgap",
                        },
                        "effective_mass": {
                            "enabled": True,
                            "dft_refined_band_gap_eV": refined_gap,
                            "dft_band_gap_eV": refined_gap,
                            "dft_band_gap_source": "refined",
                        },
                    },
                },
            },
        }
        (case_dir / "status" / "SUCCESS.json").write_text(
            json.dumps(success_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        case_entries.append(
            {
                "case_id": case_id,
                "source_path": str(poscar),
                "workdir": str(case_dir),
                "workflow_id": dirname,
            }
        )

    report = build_submission_report(
        {
            "id": "sub_refined_gapped_band_mae",
            "state": "success",
            "cases": case_entries,
            "config": {"out": str(out_dir)},
        }
    )

    band = report["evaluation"]["band_usability"]
    assert band["gapped_cases"] == 1
    assert band["gapped_band_mae"]["count"] == 1
    assert band["gapped_band_mae"]["median"] == 0.4

    json_path, _md_path = write_run_report(out_dir, report)
    written = json.loads(json_path.read_text(encoding="utf-8"))
    assert written["evaluation_by_bucket"]["zero_k"]["band_usability"]["gapped_cases"] == 1
    assert written["evaluation_by_bucket"]["finite_t"]["band_usability"]["gapped_cases"] == 0


def test_submission_status_updates_summary_without_generating_report(tmp_path: Path, monkeypatch) -> None:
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
    assert response["summary"] == {"total": 2, "queued": 0, "running": 0, "success": 1, "failed": 1, "interrupted": 0}
    assert "report_json" not in response
    assert "report_md" not in response
    assert not (out_dir / "report.json").exists()
    assert not (out_dir / "report.md").exists()
    assert response["workflows"][0]["details"]["status"] == "completed"
    assert response["workflows"][0]["details"]["artifacts"] == success_payload["artifacts"]
    assert response["workflows"][0]["details"]["results"] == success_payload["results"]
    assert "workflow_params" not in response["workflows"][0]["details"]
    assert "status_log" not in response["workflows"][0]["details"]

    stored = json.loads(redis_client.hget(SUBMISSION_HASH, "sub123"))
    assert stored["state"] == "partial_failed"
    assert stored["summary"] == response["summary"]
    assert "report_json" not in stored
    assert "report_md" not in stored
    assert "workflows" not in stored


def test_submission_status_does_not_rewrite_existing_report(tmp_path: Path, monkeypatch) -> None:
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
    assert response["state"] == "success"
    assert report["run_id"] == "stale"
    assert report["summary"]["total"] == 999
