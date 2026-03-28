from __future__ import annotations

"""Write the final per-submission report in JSON and Markdown formats."""

import json
from pathlib import Path
from typing import Any


def write_run_report(out_dir: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    """Persist a structured report payload as both machine and human output."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    with md_path.open("w", encoding="utf-8") as f:
        f.write(_to_markdown(report))
    return json_path, md_path


def _to_markdown(report: dict[str, Any]) -> str:
    """Render the aggregated report dictionary into a readable Markdown summary."""
    summary = report.get("summary", {})
    report_metrics = report.get("metrics", {})
    metrics = report_metrics.get("p0", {})
    dft_metrics = report_metrics.get("dft_hamiltonian", {})
    dft_berry_metrics = report_metrics.get("dft_berry", {})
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
        "## P0 Metrics",
        "",
        f"- nan_count: {metrics.get('nan_count', 0)}",
        f"- inf_count: {metrics.get('inf_count', 0)}",
        f"- predict_fail_count: {metrics.get('predict_fail_count', 0)}",
        f"- band_fail_count: {metrics.get('band_fail_count', 0)}",
        f"- diag_fail_count: {metrics.get('diag_fail_count', 0)}",
        f"- overlap_anomaly_ratio: {metrics.get('overlap_anomaly_ratio', 0.0)}",
        "",
    ]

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

    if dft_metrics.get("enabled"):
        lines.extend(
            [
                "## DFT Hamiltonian Comparison",
                "",
                f"- cases_compared: {dft_metrics.get('cases_compared', 0)}",
                f"- valid_elements: {dft_metrics.get('valid_elements', 0)}",
                f"- relative_error_floor: {dft_metrics.get('relative_error_floor', 1.0e-8)}",
                f"- absolute_error_mae: {dft_metrics.get('absolute_error_mae', 0.0)}",
                f"- absolute_error_rmse: {dft_metrics.get('absolute_error_rmse', 0.0)}",
                f"- absolute_error_max: {dft_metrics.get('absolute_error_max', 0.0)}",
                f"- relative_error_mean: {dft_metrics.get('relative_error_mean', 0.0)}",
            ]
        )
        if dft_metrics.get("relative_error_median") is not None:
            lines.append(f"- relative_error_median: {dft_metrics.get('relative_error_median')}")
        if dft_metrics.get("relative_error_p95") is not None:
            lines.append(f"- relative_error_p95: {dft_metrics.get('relative_error_p95')}")
        lines.extend(
            [
                f"- relative_error_max: {dft_metrics.get('relative_error_max', 0.0)}",
                "",
            ]
        )

    if dft_berry_metrics.get("enabled"):
        lines.extend(
            [
                "## DFT Berry Curvature Comparison",
                "",
                f"- cases_compared: {dft_berry_metrics.get('cases_compared', 0)}",
                f"- component: {dft_berry_metrics.get('component', 'Omega_z')}",
                f"- slice_axis: {dft_berry_metrics.get('slice_axis', 'kz')}",
                f"- slice_value: {dft_berry_metrics.get('slice_value', 0.0)}",
                f"- compared_points: {dft_berry_metrics.get('compared_points', 0)}",
                f"- absolute_error_mae: {dft_berry_metrics.get('absolute_error_mae', 0.0)}",
                f"- absolute_error_rmse: {dft_berry_metrics.get('absolute_error_rmse', 0.0)}",
                f"- absolute_error_max: {dft_berry_metrics.get('absolute_error_max', 0.0)}",
                f"- signed_error_mean: {dft_berry_metrics.get('signed_error_mean', 0.0)}",
            ]
        )
        if dft_berry_metrics.get("correlation_mean") is not None:
            lines.append(f"- correlation_mean: {dft_berry_metrics.get('correlation_mean')}")
        lines.append("")

    lines.extend(["## Cases", ""])

    for case in report.get("cases", []):
        lines.extend(
            [
                f"### {case.get('case_id', 'case')}",
                "",
                f"- status: `{case.get('status', 'unknown')}`",
                f"- source: `{case.get('source', '')}`",
                f"- graph_data: `{case.get('artifacts', {}).get('graph_data_npz', '')}`",
                f"- prediction: `{case.get('artifacts', {}).get('prediction_hamiltonian', '')}`",
            ]
        )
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
        if case.get("artifacts", {}).get("band_comparison_plot"):
            lines.append(f"- band_comparison_plot: `{case.get('artifacts', {}).get('band_comparison_plot', '')}`")
        if case.get("artifacts", {}).get("band_overlay_plot"):
            lines.append(f"- band_overlay_plot: `{case.get('artifacts', {}).get('band_overlay_plot', '')}`")
        case_dft = case.get("metrics", {}).get("dft_hamiltonian", {})
        if case_dft.get("enabled"):
            lines.extend(
                [
                    f"- dft_reference_compare: `{case.get('artifacts', {}).get('dft_hamiltonian_comparison_json', '')}`",
                    f"- dft_reference_compare_npz: `{case.get('artifacts', {}).get('dft_hamiltonian_comparison_npz', '')}`",
                    f"- dft_valid_elements: {case_dft.get('valid_elements', 0)}",
                    f"- dft_relative_error_floor: {case_dft.get('relative_error_floor', 1.0e-8)}",
                    f"- dft_absolute_error_mae: {case_dft.get('absolute_error_mae', 0.0)}",
                    f"- dft_relative_error_mean: {case_dft.get('relative_error_mean', 0.0)}",
                    f"- dft_relative_error_p95: {case_dft.get('relative_error_p95', 0.0)}",
                ]
            )
        case_dft_berry = case.get("metrics", {}).get("dft_berry", {})
        if case_dft_berry.get("enabled"):
            lines.extend(
                [
                    f"- dft_berry_compare: `{case.get('artifacts', {}).get('dft_berry_comparison_json', '')}`",
                    f"- dft_berry_compare_npz: `{case.get('artifacts', {}).get('dft_berry_comparison_npz', '')}`",
                    f"- dft_berry_component: {case_dft_berry.get('component', 'Omega_z')}",
                    f"- dft_berry_slice_value: {case_dft_berry.get('slice_value', 0.0)}",
                    f"- dft_berry_absolute_error_mae: {case_dft_berry.get('absolute_error_mae', 0.0)}",
                    f"- dft_berry_absolute_error_rmse: {case_dft_berry.get('absolute_error_rmse', 0.0)}",
                ]
            )
            if case_dft_berry.get("correlation") is not None:
                lines.append(f"- dft_berry_correlation: {case_dft_berry.get('correlation')}")
        errors = case.get("errors", [])
        if errors:
            lines.append(f"- errors: {len(errors)}")
        lines.append("")

    return "\n".join(lines)
