from __future__ import annotations

from typing import Any


def render_report_md(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# HamBench Report")
    lines.append("")
    lines.append(f"- run_id: `{report.get('run_id')}`")
    lines.append(f"- backend: `{report.get('backend')}`")
    model = report.get("model", {})
    lines.append(f"- model: `{model.get('name')}`")
    if model.get("sha256"):
        lines.append(f"- model_sha256: `{model.get('sha256')}`")
    lines.append("")
    s = report.get("summary", {})
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- total: {s.get('total')}")
    lines.append(f"- success: {s.get('success')}")
    lines.append(f"- failed: {s.get('failed')}")
    lines.append("")
    m0 = report.get("metrics", {}).get("p0", {})
    lines.append("## P0 Metrics")
    lines.append("")
    lines.append(f"- nan_count: {m0.get('nan_count')}")
    lines.append(f"- inf_count: {m0.get('inf_count')}")
    lines.append(f"- predict_fail_count: {m0.get('predict_fail_count')}")
    lines.append(f"- band_fail_count: {m0.get('band_fail_count')}")
    lines.append(f"- diag_fail_count: {m0.get('diag_fail_count')}")
    lines.append("")
    lines.append("## Cases")
    lines.append("")
    for c in report.get("cases", []):
        lines.append(f"### {c.get('case_id')}")
        lines.append("")
        lines.append(f"- status: `{c.get('status')}`")
        if c.get("structure_file"):
            lines.append(f"- structure: `{c.get('structure_file')}`")
        lines.append(f"- graph_data: `{c.get('graph_data_npz')}`")
        if c.get("artifacts", {}).get("hamiltonian_npy"):
            lines.append(f"- hamiltonian: `{c['artifacts']['hamiltonian_npy']}`")
        if c.get("artifacts", {}).get("band_png"):
            lines.append(f"- band_png: `{c['artifacts']['band_png']}`")
        if c.get("errors"):
            lines.append("- errors:")
            for err in c["errors"]:
                msg = err.get("message", "")
                step = err.get("step", "")
                lines.append(f"  - {step}: {msg}")
        lines.append("")
    return "\n".join(lines)

