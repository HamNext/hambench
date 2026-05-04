from __future__ import annotations

"""Write the final per-submission report in JSON and Markdown formats."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from .latex import write_latex_report_bundle


HARTREE_TO_EV = 27.211386245988
TEMPERATURE_BUCKET_LABELS = {
    "zero_k": "0 K",
    "finite_t": "Finite T",
}
GAPPED_BAND_GAP_THRESHOLD_EV = 0.1


def write_run_report(out_dir: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    """Persist a structured report payload as both machine and human output."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report = _normalize_report_payload(report)
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    with md_path.open("w", encoding="utf-8") as f:
        f.write(_to_markdown(report))
    write_latex_report_bundle(out_dir, report)
    return json_path, md_path


def _to_markdown(report: dict[str, Any]) -> str:
    """Render the aggregated report dictionary into a readable Markdown summary."""
    summary = report.get("summary", {})
    report_metrics = report.get("metrics", {})
    p0_metrics = report_metrics.get("p0", {})
    evaluation = report.get("evaluation", {})
    summary_by_bucket = report.get("summary_by_bucket", {})
    evaluation_by_bucket = report.get("evaluation_by_bucket", {})
    model = report.get("model", {})
    md_summary = report.get("molecular_dynamics", {})
    report_warnings = report.get("warnings", [])

    lines = [
        "# HamBench Report",
        "",
        f"- run_id: `{report.get('run_id', 'unknown')}`",
        f"- backend: `{report.get('backend', 'unknown')}`",
        f"- model: `{model.get('name', 'unknown')}`",
        "",
        "## Summary",
        "",
        f"- total: {summary.get('total', 0)}",
        f"- success: {summary.get('success', 0)}",
        f"- failed: {summary.get('failed', 0)}",
        f"- warning_count: {summary.get('warning_count', 0)}",
        "",
        "## Summary By Temperature",
        "",
        f"- 0k_total: {summary_by_bucket.get('zero_k', {}).get('total', 0)}",
        f"- 0k_success: {summary_by_bucket.get('zero_k', {}).get('success', 0)}",
        f"- 0k_failed: {summary_by_bucket.get('zero_k', {}).get('failed', 0)}",
        f"- finite_t_total: {summary_by_bucket.get('finite_t', {}).get('total', 0)}",
        f"- finite_t_success: {summary_by_bucket.get('finite_t', {}).get('success', 0)}",
        f"- finite_t_failed: {summary_by_bucket.get('finite_t', {}).get('failed', 0)}",
        "",
        "## Workflow Health",
        "",
        f"- nan_count: {p0_metrics.get('nan_count', 0)}",
        f"- inf_count: {p0_metrics.get('inf_count', 0)}",
        f"- predict_fail_count: {p0_metrics.get('predict_fail_count', 0)}",
        f"- band_fail_count: {p0_metrics.get('band_fail_count', 0)}",
        f"- diag_fail_count: {p0_metrics.get('diag_fail_count', 0)}",
        f"- overlap_padding_ratio_mean: {p0_metrics.get('overlap_padding_ratio', 0.0)}",
        f"- onsite_overlap_diag_invalid_ratio_mean: {p0_metrics.get('onsite_overlap_diag_invalid_ratio', 0.0)}",
        f"- onsite_overlap_diag_absdev_median_mean: {p0_metrics.get('onsite_overlap_diag_absdev_median')}",
        f"- onsite_overlap_diag_absdev_p95_mean: {p0_metrics.get('onsite_overlap_diag_absdev_p95')}",
        "",
    ]

    if evaluation:
        lines.extend(_render_evaluation_markdown(evaluation))
    if evaluation_by_bucket:
        lines.extend(_render_bucketed_evaluation_markdown(evaluation_by_bucket))

    if md_summary:
        lines.extend(
            [
                "## Molecular Dynamics",
                "",
                f"- requested: {md_summary.get('requested', False)}",
                f"- applied: {md_summary.get('applied', False)}",
                f"- generated_cases: {md_summary.get('generated_cases', 0)}",
                f"- temperature_count: {md_summary.get('temperature_count', 0)}",
                f"- temperature_min: {md_summary.get('temperature_min', '')}",
                f"- temperature_max: {md_summary.get('temperature_max', '')}",
                f"- timestep_fs: {md_summary.get('timestep_fs', '')}",
                f"- warmup_steps: {md_summary.get('warmup_steps', '')}",
                f"- snapshot_interval_steps: {md_summary.get('snapshot_interval_steps', '')}",
                f"- snapshot_count: {md_summary.get('snapshot_count', '')}",
            ]
        )
        if md_summary.get("skipped_reason"):
            lines.append(f"- skipped_reason: {md_summary.get('skipped_reason')}")
        lines.append("")

    if report_warnings:
        lines.extend(["## Warnings", ""])
        for warning in report_warnings:
            case_id = warning.get("case_id")
            prefix = f"[{case_id}] " if case_id else ""
            code = warning.get("code")
            if code:
                lines.append(f"- {prefix}`{code}`: {warning.get('message', '')}")
            else:
                lines.append(f"- {prefix}{warning.get('message', '')}")
        lines.append("")

    lines.extend(["## Cases", ""])

    for case in report.get("cases", []):
        artifacts = case.get("artifacts", {})
        case_id = case.get("case_id", "case")
        formula = case.get("formula")
        display_name = formula if formula else case_id
        lines.extend(
            [
                f"### {display_name}",
                "",
                f"- case_id: `{case_id}`",
                f"- chemical_formula: `{formula or ''}`",
                f"- status: `{case.get('status', 'unknown')}`",
                f"- temperature_label: `{case.get('temperature_label', '')}`",
                f"- temperature_bucket: `{case.get('temperature_bucket', '')}`",
                f"- source: `{case.get('source', '')}`",
            ]
        )
        if artifacts.get("graph_data_npz"):
            lines.append(f"- graph_data: `{artifacts.get('graph_data_npz', '')}`")
        if artifacts.get("prediction_hamiltonian"):
            lines.append(f"- prediction: `{artifacts.get('prediction_hamiltonian', '')}`")
        case_md = case.get("molecular_dynamics", {})
        if case_md:
            lines.append(f"- md_temperature: {case_md.get('temperature', '')}")
            if case_md.get("snapshot_label"):
                lines.append(f"- md_snapshot: {case_md.get('snapshot_label', '')}")
            if case_md.get("structure_path"):
                lines.append(f"- md_structure: `{case_md.get('structure_path', '')}`")
        case_warnings = case.get("warnings", [])
        for warning in case_warnings:
            code = warning.get("code") if isinstance(warning, dict) else None
            message = warning.get("message", "") if isinstance(warning, dict) else str(warning)
            if code:
                lines.append(f"- warning `{code}`: {message}")
            else:
                lines.append(f"- warning: {message}")
        if case.get("artifacts", {}).get("hamiltonian_heatmap_plot"):
            lines.append(
                f"- hamiltonian_heatmap_plot: `{case.get('artifacts', {}).get('hamiltonian_heatmap_plot', '')}`"
            )
        if case.get("artifacts", {}).get("hamiltonian_scatter_plot"):
            lines.append(
                f"- hamiltonian_scatter_plot: `{case.get('artifacts', {}).get('hamiltonian_scatter_plot', '')}`"
            )
        if case.get("artifacts", {}).get("berry_heatmap_plot"):
            lines.append(f"- berry_heatmap_plot: `{case.get('artifacts', {}).get('berry_heatmap_plot', '')}`")
        if case.get("artifacts", {}).get("hamkit_dft_band"):
            lines.append(f"- dft_band: `{case.get('artifacts', {}).get('hamkit_dft_band', '')}`")
        if case.get("artifacts", {}).get("hamkit_dft_berry"):
            lines.append(f"- dft_berry: `{case.get('artifacts', {}).get('hamkit_dft_berry', '')}`")
        if case.get("artifacts", {}).get("hamkit_pdos"):
            lines.append(f"- pdos: `{case.get('artifacts', {}).get('hamkit_pdos', '')}`")
        if case.get("artifacts", {}).get("hamkit_dft_pdos"):
            lines.append(f"- dft_pdos: `{case.get('artifacts', {}).get('hamkit_dft_pdos', '')}`")
        if case.get("artifacts", {}).get("hamkit_optical_conductivity"):
            lines.append(
                f"- optical_conductivity: `{case.get('artifacts', {}).get('hamkit_optical_conductivity', '')}`"
            )
        if case.get("artifacts", {}).get("hamkit_dft_optical_conductivity"):
            lines.append(
                f"- dft_optical_conductivity: `{case.get('artifacts', {}).get('hamkit_dft_optical_conductivity', '')}`"
            )
        if case.get("artifacts", {}).get("hamkit_polarization"):
            lines.append(f"- polarization: `{case.get('artifacts', {}).get('hamkit_polarization', '')}`")
        if case.get("artifacts", {}).get("hamkit_dft_polarization"):
            lines.append(f"- dft_polarization: `{case.get('artifacts', {}).get('hamkit_dft_polarization', '')}`")
        if case.get("artifacts", {}).get("hamkit_fermi_energy"):
            lines.append(f"- fermi_energy: `{case.get('artifacts', {}).get('hamkit_fermi_energy', '')}`")
        if case.get("artifacts", {}).get("hamkit_dft_fermi_energy"):
            lines.append(f"- dft_fermi_energy: `{case.get('artifacts', {}).get('hamkit_dft_fermi_energy', '')}`")
        if case.get("artifacts", {}).get("band_comparison_plot"):
            lines.append(f"- band_comparison_plot: `{case.get('artifacts', {}).get('band_comparison_plot', '')}`")
        if case.get("artifacts", {}).get("band_overlay_plot"):
            lines.append(f"- band_overlay_plot: `{case.get('artifacts', {}).get('band_overlay_plot', '')}`")
        case_dft_band = case.get("metrics", {}).get("dft_band", {})
        if case_dft_band.get("enabled"):
            lines.append(f"- dft_band_compare: `{case.get('artifacts', {}).get('dft_band_comparison_json', '')}`")
            lines.extend(
                [
                    f"- dft_band_primary_absolute_error_mae: {case_dft_band.get('absolute_error_mae', 0.0)}",
                    f"- dft_band_primary_absolute_error_rmse: {case_dft_band.get('absolute_error_rmse', 0.0)}",
                    f"- dft_band_primary_window_mode: {case_dft_band.get('comparison_window_mode')}",
                    f"- dft_band_alignment_mode: {case_dft_band.get('comparison_alignment_mode')}",
                    f"- dft_band_all_absolute_error_mae: {case_dft_band.get('absolute_error_mae_all')}",
                    f"- dft_band_all_absolute_error_rmse: {case_dft_band.get('absolute_error_rmse_all')}",
                    f"- dft_band_gap_absolute_error: {case_dft_band.get('band_gap_absolute_error', '')}",
                ]
            )
        case_dft = case.get("metrics", {}).get("dft_hamiltonian", {})
        if case_dft.get("enabled"):
            lines.append(
                f"- dft_reference_compare: `{case.get('artifacts', {}).get('dft_hamiltonian_comparison_json', '')}`"
            )
            if case.get("artifacts", {}).get("dft_hamiltonian_comparison_npz"):
                lines.append(
                    f"- dft_reference_compare_npz: `{case.get('artifacts', {}).get('dft_hamiltonian_comparison_npz', '')}`"
                )
            lines.extend(
                [
                    f"- dft_valid_elements: {case_dft.get('valid_elements', 0)}",
                    f"- dft_relative_error_floor: {case_dft.get('relative_error_floor', 1.0e-8)}",
                    f"- dft_hamiltonian_alignment: {case_dft.get('alignment', 'raw')}",
                    f"- dft_zero_aligned_absolute_error_mae_ev: {_hartree_to_ev(case_dft.get('absolute_error_mae', 0.0))}",
                    f"- dft_raw_absolute_error_mae_ev: {_hartree_to_ev(case_dft.get('raw_absolute_error_mae'))}",
                    f"- dft_zero_point_shift_abs_ev: {_hartree_to_ev(case_dft.get('zero_point_shift_abs'))}",
                    f"- dft_relative_error_mean: {case_dft.get('relative_error_mean', 0.0)}",
                    f"- dft_relative_error_p95: {case_dft.get('relative_error_p95', 0.0)}",
                ]
            )
        case_dft_berry = case.get("metrics", {}).get("dft_berry", {})
        if case_dft_berry.get("enabled"):
            lines.append(f"- dft_berry_compare: `{case.get('artifacts', {}).get('dft_berry_comparison_json', '')}`")
            if case.get("artifacts", {}).get("dft_berry_comparison_npz"):
                lines.append(
                    f"- dft_berry_compare_npz: `{case.get('artifacts', {}).get('dft_berry_comparison_npz', '')}`"
                )
            lines.extend(
                [
                    f"- dft_berry_component: {case_dft_berry.get('component', 'Omega_z')}",
                    f"- dft_berry_reference_type: {case_dft_berry.get('reference_electronic_type', case_dft_berry.get('dft_electronic_type', 'unknown'))}",
                    f"- dft_berry_predicted_type: {case_dft_berry.get('predicted_electronic_type', 'unknown')}",
                    f"- dft_berry_classification_basis: {case_dft_berry.get('classification_basis', '')}",
                    f"- dft_berry_slice_value: {case_dft_berry.get('slice_value', 0.0)}",
                    f"- dft_berry_absolute_error_mae: {case_dft_berry.get('absolute_error_mae', 0.0)}",
                    f"- dft_berry_absolute_error_rmse: {case_dft_berry.get('absolute_error_rmse', 0.0)}",
                ]
            )
            if case_dft_berry.get("correlation") is not None:
                lines.append(f"- dft_berry_correlation: {case_dft_berry.get('correlation')}")
        case_dft_dos = case.get("metrics", {}).get("dft_dos", {})
        if case_dft_dos.get("enabled"):
            lines.append(f"- dft_dos_compare: `{case.get('artifacts', {}).get('dft_dos_comparison_json', '')}`")
            if case.get("artifacts", {}).get("dft_dos_comparison_plot"):
                lines.append(
                    f"- dft_dos_comparison_plot: `{case.get('artifacts', {}).get('dft_dos_comparison_plot', '')}`"
                )
            lines.extend(
                [
                    f"- dft_dos_status: {case_dft_dos.get('status', '')}",
                    f"- dft_dos_mae: {case_dft_dos.get('dos_mae')}",
                    f"- dft_dos_rmse: {case_dft_dos.get('dos_rmse')}",
                    f"- dft_dos_spectral_shape_similarity: {case_dft_dos.get('spectral_shape_similarity')}",
                    f"- dft_dos_fermi_dos_absolute_error: {case_dft_dos.get('fermi_dos_absolute_error')}",
                ]
            )
        case_dft_absorption = case.get("metrics", {}).get("dft_absorption", {})
        if case_dft_absorption.get("enabled"):
            lines.append(
                f"- dft_absorption_compare: `{case.get('artifacts', {}).get('dft_absorption_comparison_json', '')}`"
            )
            if case.get("artifacts", {}).get("dft_absorption_comparison_plot"):
                lines.append(
                    "- dft_absorption_comparison_plot: "
                    f"`{case.get('artifacts', {}).get('dft_absorption_comparison_plot', '')}`"
                )
            lines.extend(
                [
                    f"- dft_absorption_status: {case_dft_absorption.get('status', '')}",
                    f"- dft_absorption_mae_cm_inv: {case_dft_absorption.get('absorption_mae_cm_inv')}",
                    f"- dft_normalized_absorption_mae: {case_dft_absorption.get('normalized_absorption_mae')}",
                    f"- dft_absorption_spectral_shape_similarity: {case_dft_absorption.get('spectral_shape_similarity')}",
                    f"- dft_absorption_rmse_cm_inv: {case_dft_absorption.get('absorption_rmse_cm_inv')}",
                ]
            )
        case_dft_polarization = case.get("metrics", {}).get("dft_polarization", {})
        if case_dft_polarization.get("enabled"):
            lines.append(
                f"- dft_polarization_compare: `{case.get('artifacts', {}).get('dft_polarization_comparison_json', '')}`"
            )
            lines.extend(
                [
                    f"- dft_polarization_status: {case_dft_polarization.get('status', '')}",
                    f"- dft_polarization_valid: {case_dft_polarization.get('valid', False)}",
                    f"- dft_polarization_vector_error_norm_C_m2: {case_dft_polarization.get('polarization_vector_error_norm_C_m2')}",
                ]
            )
        case_fermi = case.get("metrics", {}).get("fermi_energy", {})
        if case_fermi.get("enabled") and case_fermi.get("fermi_energy") is not None:
            lines.append(f"- predicted_fermi_energy: {case_fermi.get('fermi_energy')}")
        case_dft_fermi = case.get("metrics", {}).get("dft_fermi_energy", {})
        if case_dft_fermi.get("enabled") and case_dft_fermi.get("fermi_energy") is not None:
            lines.append(f"- dft_fermi_energy_value: {case_dft_fermi.get('fermi_energy')}")
        case_fermi_error = case.get("metrics", {}).get("fermi_energy_error", {})
        if case_fermi_error.get("enabled") and case_fermi_error.get("absolute_error") is not None:
            lines.append(f"- fermi_energy_absolute_error: {case_fermi_error.get('absolute_error')}")
        case_effective_mass = case.get("metrics", {}).get("effective_mass", {})
        if case_effective_mass.get("enabled"):
            lines.append(
                f"- effective_mass_compare: `{case.get('artifacts', {}).get('effective_mass_comparison_json', '')}`"
            )
            lines.extend(
                [
                    f"- effective_mass_metric_kind: {case_effective_mass.get('metric_kind', '')}",
                    f"- effective_mass_status: {case_effective_mass.get('status', '')}",
                    f"- effective_mass_valid: {case_effective_mass.get('valid', False)}",
                    f"- effective_mass_reference_type: {case_effective_mass.get('reference_electronic_type', '')}",
                    f"- effective_mass_predicted_type: {case_effective_mass.get('predicted_electronic_type', '')}",
                    f"- effective_mass_type_mismatch: {case_effective_mass.get('type_mismatch', False)}",
                ]
            )
            if case_effective_mass.get("effective_mass_mae_me") is not None:
                lines.append(f"- band_edge_effective_mass_mae_me: {case_effective_mass.get('effective_mass_mae_me')}")
            if case_effective_mass.get("band_gap_absolute_error_eV") is not None:
                lines.append(
                    f"- band_edge_gap_absolute_error_eV: {case_effective_mass.get('band_gap_absolute_error_eV')}"
                )
            if case_effective_mass.get("dft_band_gap_source") is not None:
                lines.append(f"- dft_band_gap_source: {case_effective_mass.get('dft_band_gap_source')}")
            if case_effective_mass.get("predicted_band_gap_source") is not None:
                lines.append(f"- predicted_band_gap_source: {case_effective_mass.get('predicted_band_gap_source')}")
            if case_effective_mass.get("dft_refined_band_gap_eV") is not None:
                lines.append(f"- dft_refined_band_gap_eV: {case_effective_mass.get('dft_refined_band_gap_eV')}")
            if case_effective_mass.get("predicted_refined_band_gap_eV") is not None:
                lines.append(
                    f"- predicted_refined_band_gap_eV: {case_effective_mass.get('predicted_refined_band_gap_eV')}"
                )
            if case_effective_mass.get("effective_mass_absolute_error_me") is not None:
                lines.append(
                    f"- transport_effective_mass_absolute_error_me: {case_effective_mass.get('effective_mass_absolute_error_me')}"
                )
            if case_effective_mass.get("effective_mass_relative_error") is not None:
                lines.append(
                    f"- transport_effective_mass_relative_error: {case_effective_mass.get('effective_mass_relative_error')}"
                )
        errors = case.get("errors", [])
        if errors:
            lines.append(f"- errors: {len(errors)}")
        case_eval = case.get("evaluation", {})
        if case_eval:
            band_eval = case_eval.get("band_usability", {})
            berry_eval = case_eval.get("berry_usability", {})
            stability_eval = case_eval.get("numerical_stability", {})
            lines.append(f"- band_valid: {band_eval.get('valid', False)}")
            lines.append(f"- berry_valid: {berry_eval.get('valid', False)}")
            mass_eval = case_eval.get("effective_mass", {})
            if mass_eval.get("enabled"):
                lines.append(f"- effective_mass_valid_eval: {mass_eval.get('valid', False)}")
            lines.append(
                f"- has_invalid_onsite_overlap: {stability_eval.get('has_invalid_onsite_overlap', False)}"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _render_bucketed_evaluation_markdown(evaluation_by_bucket: dict[str, Any]) -> list[str]:
    lines = ["## Capability Evaluation By Temperature", ""]
    for bucket, title in (("zero_k", "0 K"), ("finite_t", "Finite T")):
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_render_evaluation_markdown(evaluation_by_bucket.get(bucket, {}), include_heading=False))
    return lines


def _render_evaluation_markdown(evaluation: dict[str, Any], *, include_heading: bool = True) -> list[str]:
    lines = ["## Capability Evaluation", ""] if include_heading else []
    model_fidelity = evaluation.get("model_fidelity", {})
    lines.extend(
        _render_markdown_metric_block(
            "### Model Fidelity",
            [
                ("cases_compared", model_fidelity.get("cases_compared")),
                ("hamiltonian_alignment", "zero-point aligned: H_pred - C*S"),
                ("hamiltonian_mae_count", _metric_count(model_fidelity.get("hamiltonian_mae"))),
                ("hamiltonian_mae_median_ev", _hartree_to_ev(_metric_value(model_fidelity.get("hamiltonian_mae"), "median"))),
                ("hamiltonian_mae_p95_ev", _hartree_to_ev(_metric_value(model_fidelity.get("hamiltonian_mae"), "p95"))),
                (
                    "dft_hamiltonian_mean_abs_median_ev",
                    _hartree_to_ev(_metric_value(model_fidelity.get("dft_hamiltonian_mean_abs"), "median")),
                ),
                (
                    "normalized_hamiltonian_mae_median",
                    _metric_value(model_fidelity.get("normalized_hamiltonian_mae"), "median"),
                ),
                (
                    "raw_hamiltonian_mae_median_ev",
                    _hartree_to_ev(_metric_value(model_fidelity.get("raw_hamiltonian_mae"), "median")),
                ),
                (
                    "zero_point_shift_abs_median_ev",
                    _hartree_to_ev(_metric_value(model_fidelity.get("hamiltonian_zero_point_shift"), "median")),
                ),
                (
                    "hamiltonian_relative_error_median",
                    _metric_value(model_fidelity.get("hamiltonian_relative_error"), "median"),
                ),
                (
                    "hamiltonian_relative_error_p95",
                    _metric_value(model_fidelity.get("hamiltonian_relative_error"), "p95"),
                ),
            ],
        )
    )
    band_usability = evaluation.get("band_usability", {})
    lines.extend(
        _render_markdown_metric_block(
            "### Band Usability",
            [
                ("cases_compared", band_usability.get("cases_compared")),
                ("valid_cases", band_usability.get("valid_cases")),
                ("valid_case_rate", band_usability.get("valid_case_rate")),
                ("nonfinite_cases", band_usability.get("nonfinite_cases")),
                (
                    "primary_low_energy_band_definition",
                    "metals use |E-E_F|<=2 eV; gapped systems use DFT midgap alignment and the DFT frontier window [VBM-2 eV, CBM+2 eV]",
                ),
                ("primary_low_energy_band_mae_median_ev", _metric_value(band_usability.get("band_mae"), "median")),
                ("primary_low_energy_band_mae_p95_ev", _metric_value(band_usability.get("band_mae"), "p95")),
                ("dft_gap_gt_0p1ev_cases", band_usability.get("gapped_cases")),
                (
                    "dft_gap_gt_0p1ev_primary_low_energy_band_mae_median_ev",
                    _metric_value(band_usability.get("gapped_band_mae"), "median"),
                ),
                (
                    "dft_gap_gt_0p1ev_primary_low_energy_band_mae_p95_ev",
                    _metric_value(band_usability.get("gapped_band_mae"), "p95"),
                ),
                ("all_band_mae_median_ev", _metric_value(band_usability.get("all_band_mae"), "median")),
                ("all_band_mae_p95_ev", _metric_value(band_usability.get("all_band_mae"), "p95")),
                (
                    "band_gap_absolute_error_median",
                    _metric_value(band_usability.get("band_gap_absolute_error"), "median"),
                ),
                (
                    "band_gap_absolute_error_p95",
                    _metric_value(band_usability.get("band_gap_absolute_error"), "p95"),
                ),
            ],
        )
    )
    berry_usability = evaluation.get("berry_usability", {})
    lines.extend(
        _render_markdown_metric_block(
            "### Berry Usability",
            [
                ("cases_compared", berry_usability.get("cases_compared")),
                ("classification_basis", berry_usability.get("classification_basis")),
                ("metal_cases", berry_usability.get("metal_cases")),
                ("nonmetal_cases", berry_usability.get("nonmetal_cases")),
                ("unknown_electronic_type_cases", berry_usability.get("unknown_electronic_type_cases")),
                ("type_mismatch_cases", berry_usability.get("type_mismatch_cases")),
                ("valid_cases", berry_usability.get("valid_cases")),
                ("valid_case_rate", berry_usability.get("valid_case_rate")),
                ("nonfinite_cases", berry_usability.get("nonfinite_cases")),
                ("berry_mae_median", _metric_value(berry_usability.get("berry_mae"), "median")),
                ("berry_mae_p95", _metric_value(berry_usability.get("berry_mae"), "p95")),
                ("correlation_median", _metric_value(berry_usability.get("correlation"), "median")),
                ("correlation_p05", _metric_value(berry_usability.get("correlation"), "p05")),
            ],
        )
    )
    berry_metal = evaluation.get("berry_metal_usability", {})
    berry_nonmetal = evaluation.get("berry_nonmetal_usability", {})
    lines.extend(
        _render_markdown_metric_block(
            "### Berry By Electronic Type",
            [
                ("metal_cases_compared", berry_metal.get("cases_compared")),
                ("metal_valid_cases", berry_metal.get("valid_cases")),
                ("metal_valid_case_rate", berry_metal.get("valid_case_rate")),
                ("metal_berry_mae_median", _metric_value(berry_metal.get("berry_mae"), "median")),
                ("metal_berry_mae_p95", _metric_value(berry_metal.get("berry_mae"), "p95")),
                ("metal_correlation_median", _metric_value(berry_metal.get("correlation"), "median")),
                ("nonmetal_cases_compared", berry_nonmetal.get("cases_compared")),
                ("nonmetal_valid_cases", berry_nonmetal.get("valid_cases")),
                ("nonmetal_valid_case_rate", berry_nonmetal.get("valid_case_rate")),
                ("nonmetal_berry_mae_median", _metric_value(berry_nonmetal.get("berry_mae"), "median")),
                ("nonmetal_berry_mae_p95", _metric_value(berry_nonmetal.get("berry_mae"), "p95")),
                ("nonmetal_correlation_median", _metric_value(berry_nonmetal.get("correlation"), "median")),
            ],
        )
    )
    dos_usability = evaluation.get("dos_usability", {})
    lines.extend(
        _render_markdown_metric_block(
            "### DOS Usability",
            [
                ("cases_compared", dos_usability.get("cases_compared")),
                ("energy_unit", dos_usability.get("energy_unit")),
                ("dos_unit", dos_usability.get("dos_unit")),
                ("normalized_dos_mae_unit", dos_usability.get("normalized_dos_mae_unit")),
                ("valid_cases", dos_usability.get("valid_cases")),
                ("valid_case_rate", dos_usability.get("valid_case_rate")),
                ("dos_mae_median_states_per_eV_cell", _metric_value(dos_usability.get("dos_mae"), "median")),
                ("dos_mae_p95_states_per_eV_cell", _metric_value(dos_usability.get("dos_mae"), "p95")),
                ("normalized_dos_mae_median_per_eV", _metric_value(dos_usability.get("normalized_dos_mae"), "median")),
                (
                    "spectral_shape_similarity_median",
                    _metric_value(dos_usability.get("spectral_shape_similarity"), "median"),
                ),
                (
                    "fermi_dos_absolute_error_median_states_per_eV_cell",
                    _metric_value(dos_usability.get("fermi_dos_absolute_error"), "median"),
                ),
            ],
        )
    )
    absorption_usability = evaluation.get("absorption_usability", {})
    lines.extend(
        _render_markdown_metric_block(
            "### Absorption Usability",
            [
                ("cases_compared", absorption_usability.get("cases_compared")),
                ("skipped_cases", absorption_usability.get("skipped_cases")),
                ("metal_skipped_cases", absorption_usability.get("metal_skipped_cases")),
                ("type_mismatch_skipped_cases", absorption_usability.get("type_mismatch_skipped_cases")),
                (
                    "classification_unavailable_skipped_cases",
                    absorption_usability.get("classification_unavailable_skipped_cases"),
                ),
                ("absorption_window_definition", "DFT refined band gap + 3 eV"),
                ("valid_cases", absorption_usability.get("valid_cases")),
                ("valid_case_rate", absorption_usability.get("valid_case_rate")),
                (
                    "absorption_mae_median_cm_inv",
                    _metric_value(absorption_usability.get("absorption_mae_cm_inv"), "median"),
                ),
                (
                    "normalized_absorption_mae_median",
                    _metric_value(absorption_usability.get("normalized_absorption_mae"), "median"),
                ),
                (
                    "spectral_shape_similarity_median",
                    _metric_value(absorption_usability.get("spectral_shape_similarity"), "median"),
                ),
                (
                    "absorption_rmse_median_cm_inv",
                    _metric_value(absorption_usability.get("absorption_rmse_cm_inv"), "median"),
                ),
                (
                    "peak_energy_error_xx_median_eV",
                    _metric_value(absorption_usability.get("peak_energy_absolute_error_eV_xx"), "median"),
                ),
                (
                    "peak_energy_error_yy_median_eV",
                    _metric_value(absorption_usability.get("peak_energy_absolute_error_eV_yy"), "median"),
                ),
                (
                    "peak_energy_error_zz_median_eV",
                    _metric_value(absorption_usability.get("peak_energy_absolute_error_eV_zz"), "median"),
                ),
            ],
        )
    )
    polarization_usability = evaluation.get("polarization_usability", {})
    lines.extend(
        _render_markdown_metric_block(
            "### Polarization Usability",
            [
                ("cases_compared", polarization_usability.get("cases_compared")),
                ("valid_cases", polarization_usability.get("valid_cases")),
                ("valid_case_rate", polarization_usability.get("valid_case_rate")),
                (
                    "polarization_vector_error_norm_median_C_m2",
                    _metric_value(polarization_usability.get("polarization_vector_error_norm_C_m2"), "median"),
                ),
                (
                    "polarization_abs_error_a_median_C_m2",
                    _metric_value(polarization_usability.get("polarization_abs_error_C_m2_a"), "median"),
                ),
                (
                    "polarization_abs_error_b_median_C_m2",
                    _metric_value(polarization_usability.get("polarization_abs_error_C_m2_b"), "median"),
                ),
                (
                    "polarization_abs_error_c_median_C_m2",
                    _metric_value(polarization_usability.get("polarization_abs_error_C_m2_c"), "median"),
                ),
            ],
        )
    )
    effective_mass = evaluation.get("effective_mass", {})
    lines.extend(
        _render_markdown_metric_block(
            "### Effective Mass",
            [
                ("cases_compared", effective_mass.get("cases_compared")),
                ("valid_cases", effective_mass.get("valid_cases")),
                ("valid_case_rate", effective_mass.get("valid_case_rate")),
                ("type_mismatch_cases", effective_mass.get("type_mismatch_cases")),
                ("dft_semiconductor_cases", effective_mass.get("semiconductor_cases")),
                ("dft_metal_cases", effective_mass.get("metal_cases")),
                ("band_edge_mass_mae_median_me", _metric_value(effective_mass.get("band_edge_mass_mae"), "median")),
                ("band_edge_mass_mae_p95_me", _metric_value(effective_mass.get("band_edge_mass_mae"), "p95")),
                (
                    "band_edge_gap_absolute_error_median_eV",
                    _metric_value(effective_mass.get("band_edge_gap_absolute_error"), "median"),
                ),
                (
                    "band_edge_refined_gap_absolute_error_median_eV",
                    _metric_value(effective_mass.get("band_edge_refined_gap_absolute_error"), "median"),
                ),
                (
                    "transport_mass_absolute_error_median_me",
                    _metric_value(effective_mass.get("transport_mass_absolute_error"), "median"),
                ),
                (
                    "transport_mass_relative_error_median",
                    _metric_value(effective_mass.get("transport_mass_relative_error"), "median"),
                ),
            ],
        )
    )
    lines.extend(_render_effective_mass_invalid_breakdown_markdown(effective_mass))
    stability = evaluation.get("numerical_stability", {})
    lines.extend(
        _render_markdown_metric_block(
            "### Numerical Stability",
            [
                ("cases_evaluated", stability.get("cases_evaluated")),
                ("overlap_padding_ratio_median", _metric_value(stability.get("overlap_padding_ratio"), "median")),
                (
                    "onsite_overlap_invalid_definition",
                    "fraction of non-padding onsite diagonal overlap entries not close to the ideal normalized value 1",
                ),
                (
                    "onsite_overlap_diag_invalid_ratio_median",
                    _metric_value(stability.get("onsite_overlap_diag_invalid_ratio"), "median"),
                ),
                (
                    "onsite_overlap_diag_invalid_ratio_p95",
                    _metric_value(stability.get("onsite_overlap_diag_invalid_ratio"), "p95"),
                ),
                ("onsite_overlap_diag_invalid_cases", stability.get("onsite_overlap_diag_invalid_cases")),
                (
                    "onsite_overlap_diag_invalid_case_rate",
                    stability.get("onsite_overlap_diag_invalid_case_rate"),
                ),
                (
                    "onsite_overlap_diag_minus_one_definition",
                    "absolute deviation |diag-1| of onsite overlap diagonal entries from the ideal normalized value 1, excluding padding orbitals",
                ),
                (
                    "onsite_overlap_diag_absdev_median",
                    _metric_value(stability.get("onsite_overlap_diag_absdev_median"), "median"),
                ),
                (
                    "onsite_overlap_diag_absdev_p95",
                    _metric_value(stability.get("onsite_overlap_diag_absdev_p95"), "median"),
                ),
                ("nonfinite_band_or_berry_cases", stability.get("nonfinite_band_or_berry_cases")),
                ("nonfinite_band_or_berry_case_rate", stability.get("nonfinite_band_or_berry_case_rate")),
            ],
        )
    )

    return lines


def _render_markdown_metric_block(title: str, items: list[tuple[str, Any]]) -> list[str]:
    lines = [title, ""]
    for key, value in items:
        if value is None:
            continue
        lines.append(f"- {key}: {value}")
    lines.append("")
    return lines


def _render_effective_mass_invalid_breakdown_markdown(effective_mass: dict[str, Any]) -> list[str]:
    rows = effective_mass.get("invalid_case_breakdown")
    if not isinstance(rows, list) or not rows:
        return ["#### Effective Mass Invalid Case Breakdown", "", "No invalid effective-mass cases.", ""]
    lines = [
        "#### Effective Mass Invalid Case Breakdown",
        "",
        "| invalid_kind | 0K | finite_T | total |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        if not isinstance(row, dict):
            continue
        kind = str(row.get("kind") or "invalid")
        zero = int(row.get("zero_k") or 0)
        finite = int(row.get("finite_t") or 0)
        total = int(row.get("total") or (zero + finite))
        lines.append(f"| `{kind}` | {zero} | {finite} | {total} |")
    lines.append("")
    return lines


def _metric_value(payload: Any, key: str) -> Any:
    if isinstance(payload, dict):
        return payload.get(key)
    return None


def _metric_count(payload: Any) -> Any:
    if isinstance(payload, dict):
        return payload.get("count")
    return None


def _hartree_to_ev(value: Any) -> Any:
    if value is None:
        return None
    try:
        return float(value) * HARTREE_TO_EV
    except (TypeError, ValueError):
        return value


def _normalize_report_payload(report: dict[str, Any]) -> dict[str, Any]:
    cases = report.get("cases", [])
    if not isinstance(cases, list):
        return report
    dict_cases = [case for case in cases if isinstance(case, dict)]
    for case in cases:
        if not isinstance(case, dict):
            continue
        _augment_case_hamiltonian_scale_metrics(case)
        temperature_label = case.get("temperature_label") or _infer_temperature_label(case)
        if temperature_label not in (None, ""):
            case["temperature_label"] = str(temperature_label)
        bucket = str(case.get("temperature_bucket") or _temperature_bucket_from_label(temperature_label))
        case["temperature_bucket"] = bucket
        case["temperature_bucket_label"] = TEMPERATURE_BUCKET_LABELS.get(bucket, "")
    report["evaluation"] = _build_bucket_evaluation(dict_cases)
    report["summary_by_bucket"] = _build_summary_by_bucket(cases)
    report["evaluation_by_bucket"] = _build_evaluation_by_bucket(cases)
    return report


def _augment_case_hamiltonian_scale_metrics(case: dict[str, Any]) -> None:
    metrics = case.get("metrics")
    if not isinstance(metrics, dict):
        return
    hamiltonian = metrics.get("dft_hamiltonian")
    if not isinstance(hamiltonian, dict) or not hamiltonian.get("enabled"):
        return

    valid_elements = _int_or_none(hamiltonian.get("valid_elements"))
    mean_abs = _float_or_none(hamiltonian.get("dft_hamiltonian_mean_abs"))
    abs_sum = _float_or_none(hamiltonian.get("dft_hamiltonian_abs_sum"))
    if mean_abs is None and abs_sum is not None and valid_elements is not None and valid_elements > 0:
        mean_abs = float(abs_sum / float(valid_elements))
    if mean_abs is None or not _is_finite(mean_abs) or mean_abs <= 0.0:
        scale = _dft_hamiltonian_abs_scale_from_artifacts(case.get("artifacts"), valid_elements=valid_elements)
        if scale is not None:
            abs_sum, mean_abs = scale

    if mean_abs is None or not _is_finite(mean_abs) or mean_abs <= 0.0:
        return
    hamiltonian["dft_hamiltonian_mean_abs"] = float(mean_abs)
    hamiltonian.setdefault("dft_hamiltonian_mean_abs_unit", "Hartree")
    if abs_sum is not None and _is_finite(abs_sum):
        hamiltonian["dft_hamiltonian_abs_sum"] = float(abs_sum)
    mae = _float_or_none(hamiltonian.get("absolute_error_mae"))
    if mae is not None and _is_finite(mae) and hamiltonian.get("normalized_hamiltonian_mae") is None:
        hamiltonian["normalized_hamiltonian_mae"] = float(mae / mean_abs)
    if _float_or_none(hamiltonian.get("normalized_hamiltonian_mae")) is not None:
        hamiltonian.setdefault("normalized_hamiltonian_mae_unit", "dimensionless")


def _dft_hamiltonian_abs_scale_from_artifacts(
    artifacts: Any,
    *,
    valid_elements: int | None,
) -> tuple[float, float] | None:
    if not isinstance(artifacts, dict) or valid_elements is None or valid_elements <= 0:
        return None
    reference_path = _path_or_none(artifacts.get("dft_hamiltonian_reference"))
    if reference_path is None or not reference_path.exists():
        return None
    try:
        reference = np.asarray(np.load(reference_path, allow_pickle=False), dtype=np.float64)
    except Exception:
        return None
    values = np.abs(reference[np.isfinite(reference)])
    if values.size == 0:
        return None
    abs_sum = float(np.sum(values, dtype=np.float64))
    if not _is_finite(abs_sum) or abs_sum <= 0.0:
        return None
    return abs_sum, float(abs_sum / float(valid_elements))


def _infer_temperature_label(case: dict[str, Any]) -> str | None:
    for raw in (
        case.get("temperature_label"),
        case.get("source"),
        case.get("structure_file"),
        case.get("case_id"),
    ):
        label = _extract_temperature_label_from_text(raw)
        if label is not None:
            return label
    md = case.get("molecular_dynamics", {})
    if isinstance(md, dict) and md.get("temperature_label") not in (None, ""):
        return str(md.get("temperature_label"))
    return None


def _extract_temperature_label_from_text(value: Any) -> str | None:
    if value in (None, ""):
        return None
    text = str(value)
    marker = "POSCAR_"
    idx = text.find(marker)
    if idx < 0:
        return None
    suffix = text[idx + len(marker) :]
    label = suffix.split("_", 1)[0].strip()
    if label.endswith("K") and label[:-1]:
        return label
    return None


def _temperature_bucket_from_label(label: Any) -> str:
    if label is None:
        return "finite_t"
    if str(label).strip().lower() == "0k":
        return "zero_k"
    return "finite_t"


def _build_summary_by_bucket(cases: list[Any]) -> dict[str, dict[str, Any]]:
    buckets = _group_cases_by_bucket(cases)
    return {
        bucket: {
            "label": TEMPERATURE_BUCKET_LABELS.get(bucket, ""),
            "total": len(bucket_cases),
            "success": sum(1 for case in bucket_cases if case.get("status") == "success"),
            "failed": sum(1 for case in bucket_cases if case.get("status") != "success"),
            "warning_count": sum(len(case.get("warnings", [])) for case in bucket_cases if isinstance(case, dict)),
        }
        for bucket, bucket_cases in buckets.items()
    }


def _build_evaluation_by_bucket(cases: list[Any]) -> dict[str, dict[str, Any]]:
    buckets = _group_cases_by_bucket(cases)
    return {
        bucket: _build_bucket_evaluation(bucket_cases)
        for bucket, bucket_cases in buckets.items()
    }


def _group_cases_by_bucket(cases: list[Any]) -> dict[str, list[dict[str, Any]]]:
    out = {"zero_k": [], "finite_t": []}
    for case in cases:
        if not isinstance(case, dict):
            continue
        bucket = str(case.get("temperature_bucket") or "finite_t")
        if bucket not in out:
            out[bucket] = []
        out[bucket].append(case)
    return out


def _build_bucket_evaluation(cases: list[dict[str, Any]]) -> dict[str, Any]:
    band_nonfinite_cases = {
        str(case.get("case_id", ""))
        for case in cases
        if bool(_nested_get(case, "evaluation", "band_usability", "nonfinite"))
    }
    berry_nonfinite_cases = {
        str(case.get("case_id", ""))
        for case in cases
        if bool(_nested_get(case, "evaluation", "berry_usability", "nonfinite"))
    }
    padding_values = _finite_values(
        _nested_get(case, "evaluation", "numerical_stability", "overlap_padding_ratio")
        for case in cases
    )
    invalid_ratio_values = _finite_values(
        _nested_get(case, "evaluation", "numerical_stability", "onsite_overlap_diag_invalid_ratio")
        for case in cases
    )
    absdev_median_values = _finite_values(
        _nested_get(case, "evaluation", "numerical_stability", "onsite_overlap_diag_absdev_median")
        for case in cases
    )
    absdev_p95_values = _finite_values(
        _nested_get(case, "evaluation", "numerical_stability", "onsite_overlap_diag_absdev_p95")
        for case in cases
    )
    invalid_overlap_cases = sum(1 for value in invalid_ratio_values if value > 0.0)
    nonfinite_union = band_nonfinite_cases | berry_nonfinite_cases
    return {
        "model_fidelity": {
            "cases_compared": _enabled_case_count(cases, "dft_hamiltonian"),
            "hamiltonian_mae": _case_metric_summary(cases, "dft_hamiltonian", "absolute_error_mae"),
            "dft_hamiltonian_mean_abs": _case_metric_summary(
                cases,
                "dft_hamiltonian",
                "dft_hamiltonian_mean_abs",
            ),
            "normalized_hamiltonian_mae": _case_metric_summary(
                cases,
                "dft_hamiltonian",
                "normalized_hamiltonian_mae",
            ),
            "hamiltonian_relative_error": _case_metric_summary(cases, "dft_hamiltonian", "relative_error_mean"),
            "raw_hamiltonian_mae": _case_metric_summary(cases, "dft_hamiltonian", "raw_absolute_error_mae"),
            "raw_hamiltonian_relative_error": _case_metric_summary(
                cases,
                "dft_hamiltonian",
                "raw_relative_error_mean",
            ),
            "hamiltonian_zero_point_shift": _case_metric_summary(cases, "dft_hamiltonian", "zero_point_shift_abs"),
        },
        "band_usability": {
            "cases_compared": _enabled_case_count(cases, "dft_band"),
            **_validity_summary(cases, "dft_band", "absolute_error_mae"),
            "band_mae": _case_metric_summary(cases, "dft_band", "absolute_error_mae"),
            "gapped_cases": _dft_gap_filtered_case_count(
                cases,
                min_gap_ev=GAPPED_BAND_GAP_THRESHOLD_EV,
            ),
            "gapped_band_mae": _case_metric_summary_for_dft_gap(
                cases,
                "dft_band",
                "absolute_error_mae",
                min_gap_ev=GAPPED_BAND_GAP_THRESHOLD_EV,
            ),
            "gapped_band_gap_threshold_eV": GAPPED_BAND_GAP_THRESHOLD_EV,
            "all_band_mae": _case_metric_summary(cases, "dft_band", "absolute_error_mae_all"),
            "band_gap_absolute_error": _case_metric_summary(cases, "dft_band", "band_gap_absolute_error"),
        },
        "berry_usability": {
            "cases_compared": _enabled_case_count(cases, "dft_berry"),
            "classification_basis": "hamkit_effective_mass_refined",
            "metal_cases": _berry_type_bucket_count(cases, "metal"),
            "nonmetal_cases": _berry_type_bucket_count(cases, "nonmetal"),
            "unknown_electronic_type_cases": _berry_type_bucket_count(cases, "unknown"),
            "type_mismatch_cases": _berry_type_mismatch_count(cases),
            **_validity_summary(cases, "dft_berry", "absolute_error_mae"),
            "berry_mae": _case_metric_summary(cases, "dft_berry", "absolute_error_mae"),
            "correlation": _case_metric_summary(cases, "dft_berry", "correlation"),
        },
        "berry_metal_usability": _berry_usability_for_type_bucket(cases, "metal"),
        "berry_nonmetal_usability": _berry_usability_for_type_bucket(cases, "nonmetal"),
        "dos_usability": {
            "cases_compared": _enabled_case_count(cases, "dft_dos"),
            "energy_unit": "eV",
            "dos_unit": "states/eV/cell",
            "normalized_dos_mae_unit": "1/eV",
            **_validity_summary(cases, "dft_dos", "dos_mae"),
            "dos_mae": _case_metric_summary(cases, "dft_dos", "dos_mae"),
            "normalized_dos_mae": _case_metric_summary(cases, "dft_dos", "normalized_dos_mae"),
            "spectral_shape_similarity": _case_metric_summary(cases, "dft_dos", "spectral_shape_similarity"),
            "fermi_dos_absolute_error": _case_metric_summary(cases, "dft_dos", "fermi_dos_absolute_error"),
        },
        "absorption_usability": {
            "cases_compared": _enabled_case_count(cases, "dft_absorption"),
            "skipped_cases": _metric_status_count(
                cases,
                "dft_absorption",
                {
                    "metallic_skipped",
                    "electronic_type_mismatch_skipped",
                    "classification_unavailable_skipped",
                },
            ),
            "metal_skipped_cases": _metric_status_count(cases, "dft_absorption", "metallic_skipped"),
            "type_mismatch_skipped_cases": _metric_status_count(
                cases,
                "dft_absorption",
                "electronic_type_mismatch_skipped",
            ),
            "classification_unavailable_skipped_cases": _metric_status_count(
                cases,
                "dft_absorption",
                "classification_unavailable_skipped",
            ),
            **_validity_summary(cases, "dft_absorption", "absorption_mae_cm_inv"),
            "absorption_mae_cm_inv": _case_metric_summary(cases, "dft_absorption", "absorption_mae_cm_inv"),
            "normalized_absorption_mae": _case_metric_summary(
                cases,
                "dft_absorption",
                "normalized_absorption_mae",
            ),
            "spectral_shape_similarity": _case_metric_summary(
                cases,
                "dft_absorption",
                "spectral_shape_similarity",
            ),
            "absorption_rmse_cm_inv": _case_metric_summary(cases, "dft_absorption", "absorption_rmse_cm_inv"),
            "peak_energy_absolute_error_eV_xx": _case_metric_summary(
                cases,
                "dft_absorption",
                "peak_energy_absolute_error_eV_xx",
            ),
            "peak_energy_absolute_error_eV_yy": _case_metric_summary(
                cases,
                "dft_absorption",
                "peak_energy_absolute_error_eV_yy",
            ),
            "peak_energy_absolute_error_eV_zz": _case_metric_summary(
                cases,
                "dft_absorption",
                "peak_energy_absolute_error_eV_zz",
            ),
        },
        "polarization_usability": {
            "cases_compared": _enabled_case_count(cases, "dft_polarization"),
            **_validity_summary(cases, "dft_polarization", "polarization_vector_error_norm_C_m2"),
            "polarization_vector_error_norm_C_m2": _case_metric_summary(
                cases,
                "dft_polarization",
                "polarization_vector_error_norm_C_m2",
            ),
            "polarization_abs_error_C_m2_a": _case_metric_summary(
                cases,
                "dft_polarization",
                "polarization_abs_error_C_m2_a",
            ),
            "polarization_abs_error_C_m2_b": _case_metric_summary(
                cases,
                "dft_polarization",
                "polarization_abs_error_C_m2_b",
            ),
            "polarization_abs_error_C_m2_c": _case_metric_summary(
                cases,
                "dft_polarization",
                "polarization_abs_error_C_m2_c",
            ),
        },
        "effective_mass": {
            "cases_compared": _enabled_case_count(cases, "effective_mass"),
            "valid_cases": _effective_mass_valid_count(cases),
            "valid_case_rate": _effective_mass_valid_rate(cases),
            "invalid_case_breakdown": _effective_mass_invalid_case_breakdown(cases),
            "type_mismatch_cases": _effective_mass_type_mismatch_count(cases),
            "semiconductor_cases": _effective_mass_reference_type_count(cases, "semiconductor"),
            "metal_cases": _effective_mass_reference_type_count(cases, "metal"),
            "band_edge_mass_mae": _case_metric_summary(cases, "effective_mass", "effective_mass_mae_me"),
            "band_edge_gap_absolute_error": _case_metric_summary(
                cases,
                "effective_mass",
                "band_gap_absolute_error_eV",
            ),
            "band_edge_refined_gap_absolute_error": _case_metric_summary(
                cases,
                "effective_mass",
                "refined_band_gap_absolute_error_eV",
            ),
            "transport_mass_absolute_error": _case_metric_summary(
                cases,
                "effective_mass",
                "effective_mass_absolute_error_me",
            ),
            "transport_mass_relative_error": _case_metric_summary(
                cases,
                "effective_mass",
                "effective_mass_relative_error",
            ),
        },
        "numerical_stability": {
            "cases_evaluated": len(invalid_ratio_values),
            "overlap_padding_ratio": _numeric_summary(padding_values),
            "onsite_overlap_diag_invalid_ratio": _numeric_summary(invalid_ratio_values),
            "onsite_overlap_diag_invalid_cases": invalid_overlap_cases,
            "onsite_overlap_diag_invalid_case_rate": (
                float(invalid_overlap_cases) / float(len(invalid_ratio_values)) if invalid_ratio_values else None
            ),
            "onsite_overlap_diag_absdev_median": _numeric_summary(absdev_median_values),
            "onsite_overlap_diag_absdev_p95": _numeric_summary(absdev_p95_values),
            "nonfinite_band_cases": len(band_nonfinite_cases),
            "nonfinite_berry_cases": len(berry_nonfinite_cases),
            "nonfinite_band_or_berry_cases": len(nonfinite_union),
            "nonfinite_band_or_berry_case_rate": (
                float(len(nonfinite_union)) / float(len(cases)) if cases else None
            ),
        },
    }


def _nested_get(mapping: dict[str, Any], *keys: str) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _enabled_case_count(cases: list[dict[str, Any]], metric_group: str) -> int:
    return sum(
        1
        for case in cases
        if bool(_nested_get(case, "metrics", metric_group, "enabled"))
    )


def _metric_status_count(cases: list[dict[str, Any]], metric_group: str, status: str | set[str]) -> int:
    if isinstance(status, set):
        targets = {str(item).strip().lower() for item in status}
    else:
        targets = {str(status).strip().lower()}
    return sum(
        1
        for case in cases
        if str(_nested_get(case, "metrics", metric_group, "status") or "").strip().lower() in targets
    )


def _berry_usability_for_type_bucket(cases: list[dict[str, Any]], type_bucket: str) -> dict[str, Any]:
    filtered = _berry_cases_for_type_bucket(cases, type_bucket)
    return {
        "cases_compared": _enabled_case_count(filtered, "dft_berry"),
        "classification_basis": "hamkit_effective_mass_refined",
        **_validity_summary(filtered, "dft_berry", "absolute_error_mae"),
        "berry_mae": _case_metric_summary(filtered, "dft_berry", "absolute_error_mae"),
        "correlation": _case_metric_summary(filtered, "dft_berry", "correlation"),
    }


def _berry_cases_for_type_bucket(cases: list[dict[str, Any]], type_bucket: str) -> list[dict[str, Any]]:
    target = str(type_bucket).strip().lower()
    return [case for case in cases if _berry_case_reference_type_bucket(case) == target]


def _berry_type_bucket_count(cases: list[dict[str, Any]], type_bucket: str) -> int:
    target = str(type_bucket).strip().lower()
    return sum(
        1
        for case in cases
        if bool(_nested_get(case, "metrics", "dft_berry", "enabled"))
        and _berry_case_reference_type_bucket(case) == target
    )


def _berry_type_mismatch_count(cases: list[dict[str, Any]]) -> int:
    return sum(
        1
        for case in cases
        if bool(_nested_get(case, "metrics", "dft_berry", "enabled"))
        and bool(_nested_get(case, "metrics", "dft_berry", "type_mismatch"))
    )


def _berry_case_reference_type_bucket(case: dict[str, Any]) -> str:
    berry = _nested_get(case, "metrics", "dft_berry")
    mass = _nested_get(case, "metrics", "effective_mass")
    electronic_type = _berry_reference_type(berry, mass)
    if electronic_type == "metal":
        return "metal"
    if electronic_type and electronic_type != "unknown":
        return "nonmetal"
    return "unknown"


def _berry_reference_type(berry: Any, mass: Any) -> str:
    if not isinstance(berry, dict):
        berry = {}
    for key in ("reference_electronic_type", "dft_electronic_type", "electronic_type"):
        electronic_type = str(berry.get(key, "") or "").strip().lower()
        if electronic_type and electronic_type != "unknown":
            return electronic_type
    if isinstance(mass, dict):
        mass_type = str(mass.get("reference_electronic_type", "") or "").strip().lower()
        if mass_type:
            return mass_type
    return "unknown"


def _effective_mass_valid_count(cases: list[dict[str, Any]]) -> int:
    return sum(
        1
        for case in cases
        if bool(_nested_get(case, "metrics", "effective_mass", "valid"))
    )


def _effective_mass_valid_rate(cases: list[dict[str, Any]]) -> float | None:
    enabled = _enabled_case_count(cases, "effective_mass")
    if enabled <= 0:
        return None
    return float(_effective_mass_valid_count(cases)) / float(enabled)


def _effective_mass_type_mismatch_count(cases: list[dict[str, Any]]) -> int:
    return sum(
        1
        for case in cases
        if bool(_nested_get(case, "metrics", "effective_mass", "type_mismatch"))
    )


def _effective_mass_invalid_case_breakdown(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, dict[str, Any]] = {}
    for case in cases:
        payload = _nested_get(case, "metrics", "effective_mass")
        if not isinstance(payload, dict) or not bool(payload.get("enabled")) or bool(payload.get("valid")):
            continue
        kind = _effective_mass_invalid_kind(payload)
        bucket = str(case.get("temperature_bucket") or "").strip().lower()
        if bucket not in {"zero_k", "finite_t"}:
            bucket = _temperature_bucket_from_label(case.get("temperature_label"))
        row = counts.setdefault(kind, {"kind": kind, "total": 0, "zero_k": 0, "finite_t": 0})
        row["total"] += 1
        row[bucket] += 1
    return sorted(
        counts.values(),
        key=lambda item: (-int(item.get("total", 0) or 0), str(item.get("kind", ""))),
    )


def _effective_mass_invalid_kind(payload: dict[str, Any]) -> str:
    status = str(payload.get("status") or "").strip()
    if status:
        return status
    if bool(payload.get("type_mismatch")):
        return "type_mismatch"
    metric_kind = str(payload.get("metric_kind") or "").strip()
    if metric_kind:
        return f"invalid_{metric_kind}"
    return "invalid"


def _effective_mass_reference_type_count(cases: list[dict[str, Any]], electronic_type: str) -> int:
    target = str(electronic_type).strip().lower()
    return sum(
        1
        for case in cases
        if str(_nested_get(case, "metrics", "effective_mass", "reference_electronic_type") or "").strip().lower()
        == target
    )


def _validity_summary(cases: list[dict[str, Any]], metric_group: str, field: str) -> dict[str, Any]:
    enabled = 0
    valid = 0
    nonfinite = 0
    missing = 0
    for case in cases:
        payload = _nested_get(case, "metrics", metric_group)
        if not isinstance(payload, dict) or not payload.get("enabled"):
            continue
        enabled += 1
        numeric = _float_or_none(payload.get(field))
        if numeric is None:
            missing += 1
        elif _is_finite(numeric):
            valid += 1
        else:
            nonfinite += 1
    return {
        "valid_cases": valid,
        "valid_case_rate": (float(valid) / float(enabled)) if enabled else None,
        "nonfinite_cases": nonfinite,
        "missing_cases": missing,
    }


def _case_metric_summary(cases: list[dict[str, Any]], metric_group: str, field: str) -> dict[str, Any]:
    values: list[float] = []
    for case in cases:
        payload = _nested_get(case, "metrics", metric_group)
        if not isinstance(payload, dict) or not payload.get("enabled"):
            continue
        numeric = _float_or_none(payload.get(field))
        if numeric is None or not _is_finite(numeric):
            continue
        values.append(numeric)
    return _numeric_summary(values)


def _dft_gap_filtered_case_count(cases: list[dict[str, Any]], *, min_gap_ev: float) -> int:
    count = 0
    for case in cases:
        payload = _nested_get(case, "metrics", "dft_band")
        if not isinstance(payload, dict) or not payload.get("enabled"):
            continue
        gap = _preferred_dft_gap_for_band_usability(case)
        if gap is not None and _is_finite(gap) and gap > float(min_gap_ev):
            count += 1
    return count


def _case_metric_summary_for_dft_gap(
    cases: list[dict[str, Any]],
    metric_group: str,
    field: str,
    *,
    min_gap_ev: float,
) -> dict[str, Any]:
    values: list[float] = []
    for case in cases:
        band_payload = _nested_get(case, "metrics", "dft_band")
        if not isinstance(band_payload, dict) or not band_payload.get("enabled"):
            continue
        gap = _preferred_dft_gap_for_band_usability(case)
        if gap is None or not _is_finite(gap) or gap <= float(min_gap_ev):
            continue
        payload = _nested_get(case, "metrics", metric_group)
        if not isinstance(payload, dict) or not payload.get("enabled"):
            continue
        numeric = _float_or_none(payload.get(field))
        if numeric is None or not _is_finite(numeric):
            continue
        values.append(numeric)
    return _numeric_summary(values)


def _preferred_dft_gap_for_band_usability(case: dict[str, Any]) -> float | None:
    metrics = case.get("metrics", {})
    if not isinstance(metrics, dict):
        return None
    payloads = [
        metrics.get("effective_mass"),
        metrics.get("dft_berry"),
        metrics.get("dft_band"),
    ]
    mappings = [payload for payload in payloads if isinstance(payload, dict)]

    for payload in mappings:
        gap = _float_or_none(payload.get("dft_refined_band_gap_eV"))
        if gap is not None:
            return gap
        gap = _float_or_none(payload.get("dft_refined_band_gap"))
        if gap is not None:
            return gap

    for payload in mappings:
        source = str(payload.get("dft_band_gap_source", "") or "").strip().lower()
        if source == "refined":
            gap = _float_or_none(payload.get("dft_band_gap_eV", payload.get("dft_band_gap")))
            if gap is not None:
                return gap

    for payload in mappings:
        gap = _float_or_none(payload.get("dft_band_gap_eV", payload.get("dft_band_gap")))
        if gap is not None:
            return gap
    return None


def _numeric_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    arr = sorted(float(value) for value in values)
    return {
        "count": len(arr),
        "min": arr[0],
        "p05": _percentile(arr, 5),
        "median": _percentile(arr, 50),
        "p95": _percentile(arr, 95),
        "p99": _percentile(arr, 99),
        "max": arr[-1],
        "mean": sum(arr) / len(arr),
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("values must be non-empty")
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * (pct / 100.0)
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _finite_values(values: Any) -> list[float]:
    out: list[float] = []
    for value in values:
        numeric = _float_or_none(value)
        if numeric is not None and _is_finite(numeric):
            out.append(numeric)
    return out


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def _path_or_none(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    try:
        return Path(str(value)).expanduser().resolve()
    except (TypeError, ValueError, OSError):
        return None
