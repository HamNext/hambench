from __future__ import annotations

"""Write a self-contained LaTeX report bundle from a HamBench report payload."""

import json
import math
import random
import re
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence


REPRESENTATIVE_CASE_COUNT = 5
WORST_CASE_COUNT = 2
TEMPERATURE_BUCKET_ORDER = ("zero_k", "finite_t")
TEMPERATURE_BUCKET_LABELS = {
    "zero_k": "0 K",
    "finite_t": "Finite T",
}
HARTREE_TO_EV = 27.211386245988
LOW_ENERGY_WINDOW_FOOTNOTE = (
    "Primary low-energy band MAE is computed only near the Fermi-level region: "
    "for metallic systems the window is |E-E_F| <= 2 eV; for gapped systems HamBench aligns by "
    "the DFT midgap and uses the DFT frontier window [VBM - 2 eV, CBM + 2 eV]. "
    "All-band MAE is reported separately."
)
HAMILTONIAN_OVERVIEW_RELATIVE_FOOTNOTE = (
    "The percentage in parentheses is the case-level normalized Hamiltonian MAE: "
    "zero-aligned Hamiltonian MAE divided by the mean absolute DFT Hamiltonian matrix element "
    "over valid non-padding orbital pairs, i.e. mean(|H_pred - C*S - H_DFT|) / mean(|H_DFT|). "
    "The table reports the median of this case-level ratio."
)
ABSORPTION_OVERVIEW_RELATIVE_FOOTNOTE = (
    "The percentage in parentheses is normalized absorption MAE: pointwise absorption MAE divided by "
    "the mean absolute DFT absorption over the compared 0 to DFT refined band gap + 3 eV window. "
    "The table reports the median of this case-level ratio over comparable non-metal cases."
)
OVERLAP_INVALID_FOOTNOTE = (
    "The onsite-overlap invalid ratio is the fraction of non-padding onsite diagonal overlap entries "
    "whose value is not close to the ideal normalized value 1 within the configured tolerance; padding orbitals are excluded."
)
OVERLAP_DIAG_DEVIATION_FOOTNOTE = (
    "|diag-1| is the absolute deviation of onsite overlap diagonal entries from the ideal normalized value 1; "
    "reported quantiles summarize these deviations after excluding padding orbitals."
)
EFFECTIVE_MASS_REFINED_FOOTNOTE = (
    "Refined band gap is the HamKit band gap after local band-edge refinement from the sampled k-grid extrema; "
    "it is preferred over the coarse sampled gap when available."
)
EFFECTIVE_MASS_TRANSPORT_FOOTNOTE = (
    "Transport mass is the scalar Boltzmann transport effective mass returned by HamKit for metallic or gapless systems "
    "at the configured target temperature and chemical potential; errors compare predicted and DFT transport masses in units of m_e."
)
EFFECTIVE_MASS_INVALID_FOOTNOTE = (
    "Invalid effective-mass kinds are case-level comparison statuses: type_mismatch means DFT and predicted electronic types "
    "choose different mass modes; missing_transport_output means transport mass should be used but at least one transport output "
    "is missing or invalid; reference_type_unknown means the DFT/reference electronic type could not be classified."
)


class _RawLatex(str):
    """String wrapper for labels that intentionally contain LaTeX markup."""


def write_latex_report_bundle(out_dir: Path, report: Mapping[str, Any]) -> Path:
    """Write ``latex_report/report.tex`` plus every asset referenced by it."""
    bundle_dir = out_dir / "latex_report"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    figures_dir = bundle_dir / "figures"
    data_dir = bundle_dir / "data"
    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    report_data_path = data_dir / "report_payload.json"
    report_data_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    used_materials: set[str] = set()
    worst_cases_by_bucket: dict[str, list[Mapping[str, Any]]] = {}
    representative_cases_by_bucket: dict[str, list[Mapping[str, Any]]] = {}
    for bucket in TEMPERATURE_BUCKET_ORDER:
        worst_cases = _select_worst_cases(report, bucket=bucket, excluded_materials=used_materials)
        worst_cases_by_bucket[bucket] = worst_cases
        used_materials.update(
            material_id
            for material_id in (_case_material_id(case) for case in worst_cases)
            if material_id
        )
    for bucket in TEMPERATURE_BUCKET_ORDER:
        selected_cases = _select_representative_cases(
            report,
            bucket=bucket,
            excluded_materials=used_materials,
        )
        representative_cases_by_bucket[bucket] = selected_cases
        used_materials.update(
            material_id
            for material_id in (_case_material_id(case) for case in selected_cases)
            if material_id
        )

    representative_case_sections: list[str] = []
    for bucket in TEMPERATURE_BUCKET_ORDER:
        representative_case_sections.append(
            _render_representative_intro(bucket, representative_cases_by_bucket.get(bucket, ()))
        )
        for index, case in enumerate(representative_cases_by_bucket.get(bucket, ()), start=1):
            representative_case_sections.append(
                _render_case_section(
                    case,
                    prefix=f"rep_{bucket}_{index:02d}",
                    figures_dir=figures_dir,
                    data_dir=data_dir,
                )
            )

    worst_case_sections: list[str] = []
    for bucket in TEMPERATURE_BUCKET_ORDER:
        worst_case_sections.append(_render_worst_cases_intro(bucket, worst_cases_by_bucket.get(bucket, ())))
        for index, case in enumerate(worst_cases_by_bucket.get(bucket, ()), start=1):
            worst_case_sections.append(
                _render_case_section(
                    case,
                    prefix=f"worst_{bucket}_{index:02d}",
                    figures_dir=figures_dir,
                    data_dir=data_dir,
                )
            )

    tex = "\n".join(
        [
            r"\documentclass[11pt]{article}",
            r"\usepackage[margin=1in]{geometry}",
            r"\usepackage{booktabs}",
            r"\usepackage{graphicx}",
            r"\usepackage{longtable}",
            r"\usepackage{hyperref}",
            r"\usepackage{float}",
            r"\usepackage{xcolor}",
            r"\usepackage{array}",
            r"\hypersetup{colorlinks=true, linkcolor=blue, urlcolor=blue}",
            r"\renewcommand{\thefootnote}{\fnsymbol{footnote}}",
            r"\setlength{\parindent}{0pt}",
            r"\setlength{\parskip}{6pt}",
            r"\hyphenpenalty=10000",
            r"\exhyphenpenalty=10000",
            r"\emergencystretch=2em",
            "",
            r"\begin{document}",
            _render_title(report),
            _render_metadata(report),
            _render_summary(report),
            _render_evaluation_sections(report),
            "\n".join(representative_case_sections),
            "\n".join(worst_case_sections),
            r"\end{document}",
            "",
        ]
    )
    tex_path = bundle_dir / "report.tex"
    tex_path.write_text(tex, encoding="utf-8")
    return bundle_dir


def _render_title(report: Mapping[str, Any]) -> str:
    run_id = _latex_escape(str(report.get("run_id", "unknown")))
    model = _mapping(report.get("model"))
    model_name = _latex_escape(str(model.get("name", "unknown")))
    return "\n".join(
        [
            r"\begin{center}",
            r"{\LARGE \textbf{HamBench Predict Report}}\\[6pt]",
            rf"Run ID: \texttt{{{run_id}}}\\",
            rf"Model: \texttt{{{model_name}}}",
            r"\end{center}",
            "",
        ]
    )


def _render_metadata(report: Mapping[str, Any]) -> str:
    model = _mapping(report.get("model"))
    submission = _mapping(report.get("submission"))
    rows = [
        ("Run ID", report.get("run_id", "")),
        ("Schema version", report.get("schema_version", "")),
        ("Backend", report.get("backend", "")),
        ("Submission ID", submission.get("id", "")),
        ("Submission state", submission.get("state", "")),
        ("Model path", model.get("path", "")),
        ("Output directory", report.get("out_dir", "")),
    ]
    return "\n".join(
        [
            r"\section{Basic Metadata}",
            _render_longtable(rows, widths=(0.28, 0.66)),
            "",
        ]
    )


def _render_summary(report: Mapping[str, Any]) -> str:
    summary_by_bucket = _mapping(report.get("summary_by_bucket"))
    evaluation_by_bucket = _mapping(report.get("evaluation_by_bucket"))
    zero_summary = _mapping(summary_by_bucket.get("zero_k"))
    finite_summary = _mapping(summary_by_bucket.get("finite_t"))
    zero_eval = _mapping(evaluation_by_bucket.get("zero_k"))
    finite_eval = _mapping(evaluation_by_bucket.get("finite_t"))
    zero_band = _mapping(zero_eval.get("band_usability"))
    finite_band = _mapping(finite_eval.get("band_usability"))
    zero_berry = _mapping(zero_eval.get("berry_usability"))
    finite_berry = _mapping(finite_eval.get("berry_usability"))
    zero_mass = _mapping(zero_eval.get("effective_mass"))
    finite_mass = _mapping(finite_eval.get("effective_mass"))
    zero_stability = _mapping(zero_eval.get("numerical_stability"))
    finite_stability = _mapping(finite_eval.get("numerical_stability"))
    rows = [
        ("Total cases", zero_summary.get("total", 0), finite_summary.get("total", 0)),
        ("Successful cases", zero_summary.get("success", 0), finite_summary.get("success", 0)),
        ("Failed cases", zero_summary.get("failed", 0), finite_summary.get("failed", 0)),
        ("Warning count", zero_summary.get("warning_count", 0), finite_summary.get("warning_count", 0)),
        ("Band valid case rate", zero_band.get("valid_case_rate"), finite_band.get("valid_case_rate")),
        ("Berry valid case rate", zero_berry.get("valid_case_rate"), finite_berry.get("valid_case_rate")),
        ("Effective-mass valid case rate", zero_mass.get("valid_case_rate"), finite_mass.get("valid_case_rate")),
        (
            "Invalid onsite-overlap case rate",
            zero_stability.get("onsite_overlap_diag_invalid_case_rate"),
            finite_stability.get("onsite_overlap_diag_invalid_case_rate"),
        ),
        (
            "Nonfinite band/Berry case rate",
            zero_stability.get("nonfinite_band_or_berry_case_rate"),
            finite_stability.get("nonfinite_band_or_berry_case_rate"),
        ),
    ]
    return "\n".join(
        [
            r"\section{Summary}",
            (
                "Metrics below are reported separately for the 0 K subset (1000 cases) "
                "and the finite-temperature subset (15000 cases)."
            ),
            "",
            _render_bucket_table(rows),
            "",
        ]
    )


def _render_evaluation_sections(report: Mapping[str, Any]) -> str:
    evaluation_by_bucket = _mapping(report.get("evaluation_by_bucket"))
    if not evaluation_by_bucket:
        return ""
    zero_eval = _mapping(evaluation_by_bucket.get("zero_k"))
    finite_eval = _mapping(evaluation_by_bucket.get("finite_t"))
    zero_model_fidelity = _mapping(zero_eval.get("model_fidelity"))
    finite_model_fidelity = _mapping(finite_eval.get("model_fidelity"))
    zero_band_usability = _mapping(zero_eval.get("band_usability"))
    finite_band_usability = _mapping(finite_eval.get("band_usability"))
    zero_berry_usability = _mapping(zero_eval.get("berry_usability"))
    finite_berry_usability = _mapping(finite_eval.get("berry_usability"))
    zero_berry_metal = _mapping(zero_eval.get("berry_metal_usability"))
    finite_berry_metal = _mapping(finite_eval.get("berry_metal_usability"))
    zero_berry_nonmetal = _mapping(zero_eval.get("berry_nonmetal_usability"))
    finite_berry_nonmetal = _mapping(finite_eval.get("berry_nonmetal_usability"))
    zero_dos_usability = _mapping(zero_eval.get("dos_usability"))
    finite_dos_usability = _mapping(finite_eval.get("dos_usability"))
    zero_absorption_usability = _mapping(zero_eval.get("absorption_usability"))
    finite_absorption_usability = _mapping(finite_eval.get("absorption_usability"))
    zero_polarization_usability = _mapping(zero_eval.get("polarization_usability"))
    finite_polarization_usability = _mapping(finite_eval.get("polarization_usability"))
    zero_effective_mass = _mapping(zero_eval.get("effective_mass"))
    finite_effective_mass = _mapping(finite_eval.get("effective_mass"))
    zero_stability = _mapping(zero_eval.get("numerical_stability"))
    finite_stability = _mapping(finite_eval.get("numerical_stability"))

    parts = [
        r"\section{Capability Evaluation}",
        (
            "This report separates model quality from downstream numerical usability. "
            "Robust quantiles are reported on case-level finite values instead of relying only on global means."
        ),
        (
            "Unit conventions used below: Hamiltonian absolute errors are reported in eV after zero-point alignment "
            r"($H_\mathrm{pred}-C S$) unless marked raw; "
            "band, band-gap, and Fermi-energy quantities are reported in eV; "
            "DOS energy is in eV and pointwise TDOS errors are in states/eV/cell; "
            "ratios, correlations, and overlap-diagonal deviations are dimensionless; "
            "Berry-curvature MAE uses Bohr²."
        ),
        "",
        _render_capability_overview_subsection(
            zero_model_fidelity=zero_model_fidelity,
            finite_model_fidelity=finite_model_fidelity,
            zero_band_usability=zero_band_usability,
            finite_band_usability=finite_band_usability,
            zero_berry_usability=zero_berry_usability,
            finite_berry_usability=finite_berry_usability,
            zero_dos_usability=zero_dos_usability,
            finite_dos_usability=finite_dos_usability,
            zero_absorption_usability=zero_absorption_usability,
            finite_absorption_usability=finite_absorption_usability,
            zero_polarization_usability=zero_polarization_usability,
            finite_polarization_usability=finite_polarization_usability,
            zero_effective_mass=zero_effective_mass,
            finite_effective_mass=finite_effective_mass,
        ),
        _render_metric_summary_subsection(
            "Model Fidelity",
            [
                ("Cases compared", zero_model_fidelity.get("cases_compared"), finite_model_fidelity.get("cases_compared")),
                (
                    "Zero-aligned Hamiltonian MAE median [eV]",
                    _hartree_to_ev(_summary_value(zero_model_fidelity.get("hamiltonian_mae"), "median")),
                    _hartree_to_ev(_summary_value(finite_model_fidelity.get("hamiltonian_mae"), "median")),
                ),
                (
                    "Zero-aligned Hamiltonian MAE p95 [eV]",
                    _hartree_to_ev(_summary_value(zero_model_fidelity.get("hamiltonian_mae"), "p95")),
                    _hartree_to_ev(_summary_value(finite_model_fidelity.get("hamiltonian_mae"), "p95")),
                ),
                (
                    "Zero-aligned Hamiltonian MAE p99 [eV]",
                    _hartree_to_ev(_summary_value(zero_model_fidelity.get("hamiltonian_mae"), "p99")),
                    _hartree_to_ev(_summary_value(finite_model_fidelity.get("hamiltonian_mae"), "p99")),
                ),
                (
                    "Raw Hamiltonian MAE median [eV]",
                    _hartree_to_ev(_summary_value(zero_model_fidelity.get("raw_hamiltonian_mae"), "median")),
                    _hartree_to_ev(_summary_value(finite_model_fidelity.get("raw_hamiltonian_mae"), "median")),
                ),
                (
                    "Zero-point shift |C| median [eV]",
                    _hartree_to_ev(_summary_value(zero_model_fidelity.get("hamiltonian_zero_point_shift"), "median")),
                    _hartree_to_ev(_summary_value(finite_model_fidelity.get("hamiltonian_zero_point_shift"), "median")),
                ),
                (
                    "Normalized Hamiltonian MAE median",
                    _summary_value(zero_model_fidelity.get("normalized_hamiltonian_mae"), "median"),
                    _summary_value(finite_model_fidelity.get("normalized_hamiltonian_mae"), "median"),
                ),
                (
                    "Mean |DFT Hamiltonian| median [eV]",
                    _hartree_to_ev(_summary_value(zero_model_fidelity.get("dft_hamiltonian_mean_abs"), "median")),
                    _hartree_to_ev(_summary_value(finite_model_fidelity.get("dft_hamiltonian_mean_abs"), "median")),
                ),
                (
                    "Pointwise Hamiltonian relative error median",
                    _summary_value(zero_model_fidelity.get("hamiltonian_relative_error"), "median"),
                    _summary_value(finite_model_fidelity.get("hamiltonian_relative_error"), "median"),
                ),
                (
                    "Pointwise Hamiltonian relative error p95",
                    _summary_value(zero_model_fidelity.get("hamiltonian_relative_error"), "p95"),
                    _summary_value(finite_model_fidelity.get("hamiltonian_relative_error"), "p95"),
                ),
                (
                    "Pointwise Hamiltonian relative error p99",
                    _summary_value(zero_model_fidelity.get("hamiltonian_relative_error"), "p99"),
                    _summary_value(finite_model_fidelity.get("hamiltonian_relative_error"), "p99"),
                ),
            ],
        ),
        _render_metric_summary_subsection(
            "Band Usability",
            [
                ("Cases compared", zero_band_usability.get("cases_compared"), finite_band_usability.get("cases_compared")),
                ("Valid cases", zero_band_usability.get("valid_cases"), finite_band_usability.get("valid_cases")),
                ("Valid case rate", zero_band_usability.get("valid_case_rate"), finite_band_usability.get("valid_case_rate")),
                ("Nonfinite cases", zero_band_usability.get("nonfinite_cases"), finite_band_usability.get("nonfinite_cases")),
                (
                    _note_label("Primary low-energy band MAE median [eV]", 3),
                    _summary_value(zero_band_usability.get("band_mae"), "median"),
                    _summary_value(finite_band_usability.get("band_mae"), "median"),
                ),
                (
                    "Primary low-energy band MAE p95 [eV]",
                    _summary_value(zero_band_usability.get("band_mae"), "p95"),
                    _summary_value(finite_band_usability.get("band_mae"), "p95"),
                ),
                (
                    "Primary low-energy band MAE p99 [eV]",
                    _summary_value(zero_band_usability.get("band_mae"), "p99"),
                    _summary_value(finite_band_usability.get("band_mae"), "p99"),
                ),
                (
                    "DFT gap > 0.1 eV cases",
                    zero_band_usability.get("gapped_cases"),
                    finite_band_usability.get("gapped_cases"),
                ),
                (
                    "DFT gap > 0.1 eV band MAE median [eV]",
                    _summary_value(zero_band_usability.get("gapped_band_mae"), "median"),
                    _summary_value(finite_band_usability.get("gapped_band_mae"), "median"),
                ),
                (
                    "DFT gap > 0.1 eV band MAE p95 [eV]",
                    _summary_value(zero_band_usability.get("gapped_band_mae"), "p95"),
                    _summary_value(finite_band_usability.get("gapped_band_mae"), "p95"),
                ),
                (
                    "All-band MAE median [eV]",
                    _summary_value(zero_band_usability.get("all_band_mae"), "median"),
                    _summary_value(finite_band_usability.get("all_band_mae"), "median"),
                ),
                (
                    "All-band MAE p95 [eV]",
                    _summary_value(zero_band_usability.get("all_band_mae"), "p95"),
                    _summary_value(finite_band_usability.get("all_band_mae"), "p95"),
                ),
                (
                    "All-band MAE p99 [eV]",
                    _summary_value(zero_band_usability.get("all_band_mae"), "p99"),
                    _summary_value(finite_band_usability.get("all_band_mae"), "p99"),
                ),
                (
                    "Band-gap absolute error median [eV]",
                    _summary_value(zero_band_usability.get("band_gap_absolute_error"), "median"),
                    _summary_value(finite_band_usability.get("band_gap_absolute_error"), "median"),
                ),
                (
                    "Band-gap absolute error p95 [eV]",
                    _summary_value(zero_band_usability.get("band_gap_absolute_error"), "p95"),
                    _summary_value(finite_band_usability.get("band_gap_absolute_error"), "p95"),
                ),
                (
                    "Band-gap absolute error p99 [eV]",
                    _summary_value(zero_band_usability.get("band_gap_absolute_error"), "p99"),
                    _summary_value(finite_band_usability.get("band_gap_absolute_error"), "p99"),
                ),
            ],
            notes=[(3, LOW_ENERGY_WINDOW_FOOTNOTE)],
        ),
        _render_metric_summary_subsection(
            "Berry Usability",
            [
                ("Cases compared", zero_berry_usability.get("cases_compared"), finite_berry_usability.get("cases_compared")),
                ("Metal cases", zero_berry_usability.get("metal_cases"), finite_berry_usability.get("metal_cases")),
                (
                    "Nonmetal cases",
                    zero_berry_usability.get("nonmetal_cases"),
                    finite_berry_usability.get("nonmetal_cases"),
                ),
                (
                    "Unknown electronic-type cases",
                    zero_berry_usability.get("unknown_electronic_type_cases"),
                    finite_berry_usability.get("unknown_electronic_type_cases"),
                ),
                ("Valid cases", zero_berry_usability.get("valid_cases"), finite_berry_usability.get("valid_cases")),
                ("Valid case rate", zero_berry_usability.get("valid_case_rate"), finite_berry_usability.get("valid_case_rate")),
                ("Nonfinite cases", zero_berry_usability.get("nonfinite_cases"), finite_berry_usability.get("nonfinite_cases")),
                (
                    "Berry MAE median [Bohr²]",
                    _summary_value(zero_berry_usability.get("berry_mae"), "median"),
                    _summary_value(finite_berry_usability.get("berry_mae"), "median"),
                ),
                (
                    "Berry MAE p95 [Bohr²]",
                    _summary_value(zero_berry_usability.get("berry_mae"), "p95"),
                    _summary_value(finite_berry_usability.get("berry_mae"), "p95"),
                ),
                (
                    "Berry MAE p99 [Bohr²]",
                    _summary_value(zero_berry_usability.get("berry_mae"), "p99"),
                    _summary_value(finite_berry_usability.get("berry_mae"), "p99"),
                ),
                (
                    "Correlation median",
                    _summary_value(zero_berry_usability.get("correlation"), "median"),
                    _summary_value(finite_berry_usability.get("correlation"), "median"),
                ),
                (
                    "Correlation p05",
                    _summary_value(zero_berry_usability.get("correlation"), "p05"),
                    _summary_value(finite_berry_usability.get("correlation"), "p05"),
                ),
                (
                    "Correlation p95",
                    _summary_value(zero_berry_usability.get("correlation"), "p95"),
                    _summary_value(finite_berry_usability.get("correlation"), "p95"),
                ),
                (
                    "Metal Berry MAE median [Bohr²]",
                    _summary_value(zero_berry_metal.get("berry_mae"), "median"),
                    _summary_value(finite_berry_metal.get("berry_mae"), "median"),
                ),
                (
                    "Nonmetal Berry MAE median [Bohr²]",
                    _summary_value(zero_berry_nonmetal.get("berry_mae"), "median"),
                    _summary_value(finite_berry_nonmetal.get("berry_mae"), "median"),
                ),
                (
                    "Metal correlation median",
                    _summary_value(zero_berry_metal.get("correlation"), "median"),
                    _summary_value(finite_berry_metal.get("correlation"), "median"),
                ),
                (
                    "Nonmetal correlation median",
                    _summary_value(zero_berry_nonmetal.get("correlation"), "median"),
                    _summary_value(finite_berry_nonmetal.get("correlation"), "median"),
                ),
            ],
        ),
        _render_metric_summary_subsection(
            "DOS Usability",
            [
                ("Cases compared", zero_dos_usability.get("cases_compared"), finite_dos_usability.get("cases_compared")),
                ("Valid cases", zero_dos_usability.get("valid_cases"), finite_dos_usability.get("valid_cases")),
                ("Valid case rate", zero_dos_usability.get("valid_case_rate"), finite_dos_usability.get("valid_case_rate")),
                (
                    "DOS MAE median [states/eV/cell]",
                    _summary_value(zero_dos_usability.get("dos_mae"), "median"),
                    _summary_value(finite_dos_usability.get("dos_mae"), "median"),
                ),
                (
                    "DOS MAE p95 [states/eV/cell]",
                    _summary_value(zero_dos_usability.get("dos_mae"), "p95"),
                    _summary_value(finite_dos_usability.get("dos_mae"), "p95"),
                ),
                (
                    "Normalized DOS MAE median [1/eV]",
                    _summary_value(zero_dos_usability.get("normalized_dos_mae"), "median"),
                    _summary_value(finite_dos_usability.get("normalized_dos_mae"), "median"),
                ),
                (
                    "DOS spectral-shape similarity median",
                    _summary_value(zero_dos_usability.get("spectral_shape_similarity"), "median"),
                    _summary_value(finite_dos_usability.get("spectral_shape_similarity"), "median"),
                ),
                (
                    "Fermi-level DOS absolute error median [states/eV/cell]",
                    _summary_value(zero_dos_usability.get("fermi_dos_absolute_error"), "median"),
                    _summary_value(finite_dos_usability.get("fermi_dos_absolute_error"), "median"),
                ),
            ],
        ),
        _render_metric_summary_subsection(
            "Absorption Usability",
            [
                (
                    "Cases compared",
                    zero_absorption_usability.get("cases_compared"),
                    finite_absorption_usability.get("cases_compared"),
                ),
                (
                    "Skipped cases",
                    zero_absorption_usability.get("skipped_cases"),
                    finite_absorption_usability.get("skipped_cases"),
                ),
                (
                    "Metal skipped cases",
                    zero_absorption_usability.get("metal_skipped_cases"),
                    finite_absorption_usability.get("metal_skipped_cases"),
                ),
                (
                    "Type-mismatch skipped cases",
                    zero_absorption_usability.get("type_mismatch_skipped_cases"),
                    finite_absorption_usability.get("type_mismatch_skipped_cases"),
                ),
                (
                    "Compared energy window",
                    "DFT refined gap + 3 eV",
                    "DFT refined gap + 3 eV",
                ),
                (
                    "Valid cases",
                    zero_absorption_usability.get("valid_cases"),
                    finite_absorption_usability.get("valid_cases"),
                ),
                (
                    "Valid case rate",
                    zero_absorption_usability.get("valid_case_rate"),
                    finite_absorption_usability.get("valid_case_rate"),
                ),
                (
                    "Absorption MAE median [cm^-1]",
                    _summary_value(zero_absorption_usability.get("absorption_mae_cm_inv"), "median"),
                    _summary_value(finite_absorption_usability.get("absorption_mae_cm_inv"), "median"),
                ),
                (
                    "Normalized Absorption MAE median",
                    _summary_value(zero_absorption_usability.get("normalized_absorption_mae"), "median"),
                    _summary_value(finite_absorption_usability.get("normalized_absorption_mae"), "median"),
                ),
                (
                    "Absorption spectral-shape similarity median",
                    _summary_value(zero_absorption_usability.get("spectral_shape_similarity"), "median"),
                    _summary_value(finite_absorption_usability.get("spectral_shape_similarity"), "median"),
                ),
                (
                    "Absorption RMSE median [cm^-1]",
                    _summary_value(zero_absorption_usability.get("absorption_rmse_cm_inv"), "median"),
                    _summary_value(finite_absorption_usability.get("absorption_rmse_cm_inv"), "median"),
                ),
                (
                    "Peak energy error xx median [eV]",
                    _summary_value(zero_absorption_usability.get("peak_energy_absolute_error_eV_xx"), "median"),
                    _summary_value(finite_absorption_usability.get("peak_energy_absolute_error_eV_xx"), "median"),
                ),
                (
                    "Peak energy error yy median [eV]",
                    _summary_value(zero_absorption_usability.get("peak_energy_absolute_error_eV_yy"), "median"),
                    _summary_value(finite_absorption_usability.get("peak_energy_absolute_error_eV_yy"), "median"),
                ),
                (
                    "Peak energy error zz median [eV]",
                    _summary_value(zero_absorption_usability.get("peak_energy_absolute_error_eV_zz"), "median"),
                    _summary_value(finite_absorption_usability.get("peak_energy_absolute_error_eV_zz"), "median"),
                ),
            ],
        ),
        _render_metric_summary_subsection(
            "Polarization Usability",
            [
                (
                    "Cases compared",
                    zero_polarization_usability.get("cases_compared"),
                    finite_polarization_usability.get("cases_compared"),
                ),
                (
                    "Valid cases",
                    zero_polarization_usability.get("valid_cases"),
                    finite_polarization_usability.get("valid_cases"),
                ),
                (
                    "Valid case rate",
                    zero_polarization_usability.get("valid_case_rate"),
                    finite_polarization_usability.get("valid_case_rate"),
                ),
                (
                    "Polarization vector error norm median [C/m^2]",
                    _summary_value(zero_polarization_usability.get("polarization_vector_error_norm_C_m2"), "median"),
                    _summary_value(finite_polarization_usability.get("polarization_vector_error_norm_C_m2"), "median"),
                ),
                (
                    "Polarization |a| error median [C/m^2]",
                    _summary_value(zero_polarization_usability.get("polarization_abs_error_C_m2_a"), "median"),
                    _summary_value(finite_polarization_usability.get("polarization_abs_error_C_m2_a"), "median"),
                ),
                (
                    "Polarization |b| error median [C/m^2]",
                    _summary_value(zero_polarization_usability.get("polarization_abs_error_C_m2_b"), "median"),
                    _summary_value(finite_polarization_usability.get("polarization_abs_error_C_m2_b"), "median"),
                ),
                (
                    "Polarization |c| error median [C/m^2]",
                    _summary_value(zero_polarization_usability.get("polarization_abs_error_C_m2_c"), "median"),
                    _summary_value(finite_polarization_usability.get("polarization_abs_error_C_m2_c"), "median"),
                ),
            ],
        ),
        _render_effective_mass_summary_subsection(zero_effective_mass, finite_effective_mass),
        _render_metric_summary_subsection(
            "Numerical Stability",
            [
                ("Cases evaluated", zero_stability.get("cases_evaluated"), finite_stability.get("cases_evaluated")),
                (
                    "Overlap padding ratio median",
                    _summary_value(zero_stability.get("overlap_padding_ratio"), "median"),
                    _summary_value(finite_stability.get("overlap_padding_ratio"), "median"),
                ),
                (
                    _note_label("Onsite overlap invalid ratio median", 7),
                    _summary_value(zero_stability.get("onsite_overlap_diag_invalid_ratio"), "median"),
                    _summary_value(finite_stability.get("onsite_overlap_diag_invalid_ratio"), "median"),
                ),
                (
                    "Onsite overlap invalid ratio p95",
                    _summary_value(zero_stability.get("onsite_overlap_diag_invalid_ratio"), "p95"),
                    _summary_value(finite_stability.get("onsite_overlap_diag_invalid_ratio"), "p95"),
                ),
                (
                    "Onsite overlap invalid cases",
                    zero_stability.get("onsite_overlap_diag_invalid_cases"),
                    finite_stability.get("onsite_overlap_diag_invalid_cases"),
                ),
                (
                    "Onsite overlap invalid case rate",
                    zero_stability.get("onsite_overlap_diag_invalid_case_rate"),
                    finite_stability.get("onsite_overlap_diag_invalid_case_rate"),
                ),
                (
                    _note_label("Onsite overlap |diag-1| median", 8),
                    _summary_value(zero_stability.get("onsite_overlap_diag_absdev_median"), "median"),
                    _summary_value(finite_stability.get("onsite_overlap_diag_absdev_median"), "median"),
                ),
                (
                    "Onsite overlap |diag-1| p95",
                    _summary_value(zero_stability.get("onsite_overlap_diag_absdev_p95"), "median"),
                    _summary_value(finite_stability.get("onsite_overlap_diag_absdev_p95"), "median"),
                ),
                ("Nonfinite band cases", zero_stability.get("nonfinite_band_cases"), finite_stability.get("nonfinite_band_cases")),
                ("Nonfinite Berry cases", zero_stability.get("nonfinite_berry_cases"), finite_stability.get("nonfinite_berry_cases")),
                (
                    "Nonfinite band or Berry cases",
                    zero_stability.get("nonfinite_band_or_berry_cases"),
                    finite_stability.get("nonfinite_band_or_berry_cases"),
                ),
                (
                    "Nonfinite band or Berry case rate",
                    zero_stability.get("nonfinite_band_or_berry_case_rate"),
                    finite_stability.get("nonfinite_band_or_berry_case_rate"),
                ),
            ],
            notes=[
                (7, OVERLAP_INVALID_FOOTNOTE),
                (8, OVERLAP_DIAG_DEVIATION_FOOTNOTE),
            ],
        ),
    ]
    return "\n".join(parts)


def _render_capability_overview_subsection(
    *,
    zero_model_fidelity: Mapping[str, Any],
    finite_model_fidelity: Mapping[str, Any],
    zero_band_usability: Mapping[str, Any],
    finite_band_usability: Mapping[str, Any],
    zero_berry_usability: Mapping[str, Any],
    finite_berry_usability: Mapping[str, Any],
    zero_dos_usability: Mapping[str, Any],
    finite_dos_usability: Mapping[str, Any],
    zero_absorption_usability: Mapping[str, Any],
    finite_absorption_usability: Mapping[str, Any],
    zero_polarization_usability: Mapping[str, Any],
    finite_polarization_usability: Mapping[str, Any],
    zero_effective_mass: Mapping[str, Any],
    finite_effective_mass: Mapping[str, Any],
) -> str:
    return "\n".join(
        [
            r"\subsection{Overview}",
            _render_bucket_table(
                [
                    (
                        _note_label("Zero-aligned Hamiltonian MAE median [eV]", 1),
                        _overview_value_with_relative_percent(
                            _hartree_to_ev(_summary_value(zero_model_fidelity.get("hamiltonian_mae"), "median")),
                            _summary_value(zero_model_fidelity.get("normalized_hamiltonian_mae"), "median"),
                        ),
                        _overview_value_with_relative_percent(
                            _hartree_to_ev(_summary_value(finite_model_fidelity.get("hamiltonian_mae"), "median")),
                            _summary_value(finite_model_fidelity.get("normalized_hamiltonian_mae"), "median"),
                        ),
                    ),
                    (
                        "Primary low-energy band MAE median [eV]",
                        _summary_value(zero_band_usability.get("band_mae"), "median"),
                        _summary_value(finite_band_usability.get("band_mae"), "median"),
                    ),
                    (
                        "Berry MAE median [Bohr²]",
                        _summary_value(zero_berry_usability.get("berry_mae"), "median"),
                        _summary_value(finite_berry_usability.get("berry_mae"), "median"),
                    ),
                    (
                        "Normalized DOS MAE median [1/eV]",
                        _summary_value(zero_dos_usability.get("normalized_dos_mae"), "median"),
                        _summary_value(finite_dos_usability.get("normalized_dos_mae"), "median"),
                    ),
                    (
                        _note_label("Absorption MAE median [cm^-1]", 2),
                        _overview_value_with_relative_percent(
                            _summary_value(zero_absorption_usability.get("absorption_mae_cm_inv"), "median"),
                            _summary_value(zero_absorption_usability.get("normalized_absorption_mae"), "median"),
                        ),
                        _overview_value_with_relative_percent(
                            _summary_value(finite_absorption_usability.get("absorption_mae_cm_inv"), "median"),
                            _summary_value(finite_absorption_usability.get("normalized_absorption_mae"), "median"),
                        ),
                    ),
                    (
                        "Polarization vector error norm median [C/m^2]",
                        _summary_value(
                            zero_polarization_usability.get("polarization_vector_error_norm_C_m2"),
                            "median",
                        ),
                        _summary_value(
                            finite_polarization_usability.get("polarization_vector_error_norm_C_m2"),
                            "median",
                        ),
                    ),
                    (
                        "Band-edge mass MAE median [m_e]",
                        _summary_value(zero_effective_mass.get("band_edge_mass_mae"), "median"),
                        _summary_value(finite_effective_mass.get("band_edge_mass_mae"), "median"),
                    ),
                ],
                keep_empty=True,
            ),
            _render_table_notes(
                [
                    (1, HAMILTONIAN_OVERVIEW_RELATIVE_FOOTNOTE),
                    (2, ABSORPTION_OVERVIEW_RELATIVE_FOOTNOTE),
                ]
            ),
            "",
        ]
    )


def _render_effective_mass_summary_subsection(
    zero_effective_mass: Mapping[str, Any],
    finite_effective_mass: Mapping[str, Any],
) -> str:
    invalid_rows = _effective_mass_invalid_breakdown_rows(zero_effective_mass, finite_effective_mass)
    invalid_block = (
        "\n".join(
            [
                r"\noindent\textbf{\mbox{Invalid case breakdown}}\footnotemark[6]\par",
                _render_effective_mass_invalid_breakdown_table(invalid_rows),
                _render_table_notes([(6, EFFECTIVE_MASS_INVALID_FOOTNOTE)]),
            ]
        )
        if invalid_rows
        else "\n".join(
            [
                r"\noindent\textbf{\mbox{Invalid case breakdown}}\footnotemark[6]\par",
                "No invalid effective-mass cases.",
                _render_table_notes([(6, EFFECTIVE_MASS_INVALID_FOOTNOTE)]),
            ]
        )
    )
    return "\n".join(
        [
            r"\subsection{Effective Mass}",
            _render_bucket_table(
                [
                    ("Cases compared", zero_effective_mass.get("cases_compared"), finite_effective_mass.get("cases_compared")),
                    ("Valid cases", zero_effective_mass.get("valid_cases"), finite_effective_mass.get("valid_cases")),
                    ("Valid case rate", zero_effective_mass.get("valid_case_rate"), finite_effective_mass.get("valid_case_rate")),
                    (
                        "Type-mismatch cases",
                        zero_effective_mass.get("type_mismatch_cases"),
                        finite_effective_mass.get("type_mismatch_cases"),
                    ),
                    (
                        "DFT semiconductor cases",
                        zero_effective_mass.get("semiconductor_cases"),
                        finite_effective_mass.get("semiconductor_cases"),
                    ),
                    ("DFT metal cases", zero_effective_mass.get("metal_cases"), finite_effective_mass.get("metal_cases")),
                    (
                        "Band-edge mass MAE median [m_e]",
                        _summary_value(zero_effective_mass.get("band_edge_mass_mae"), "median"),
                        _summary_value(finite_effective_mass.get("band_edge_mass_mae"), "median"),
                    ),
                    (
                        "Band-edge mass MAE p95 [m_e]",
                        _summary_value(zero_effective_mass.get("band_edge_mass_mae"), "p95"),
                        _summary_value(finite_effective_mass.get("band_edge_mass_mae"), "p95"),
                    ),
                    (
                        "Band-edge gap error median [eV]",
                        _summary_value(zero_effective_mass.get("band_edge_gap_absolute_error"), "median"),
                        _summary_value(finite_effective_mass.get("band_edge_gap_absolute_error"), "median"),
                    ),
                    (
                        _note_label("Refined band-edge gap error median [eV]", 4),
                        _summary_value(zero_effective_mass.get("band_edge_refined_gap_absolute_error"), "median"),
                        _summary_value(finite_effective_mass.get("band_edge_refined_gap_absolute_error"), "median"),
                    ),
                    (
                        _note_label("Transport mass abs. error median [m_e]", 5),
                        _summary_value(zero_effective_mass.get("transport_mass_absolute_error"), "median"),
                        _summary_value(finite_effective_mass.get("transport_mass_absolute_error"), "median"),
                    ),
                    (
                        "Transport mass rel. error median",
                        _summary_value(zero_effective_mass.get("transport_mass_relative_error"), "median"),
                        _summary_value(finite_effective_mass.get("transport_mass_relative_error"), "median"),
                    ),
                ]
            ),
            _render_table_notes(
                [
                    (4, EFFECTIVE_MASS_REFINED_FOOTNOTE),
                    (5, EFFECTIVE_MASS_TRANSPORT_FOOTNOTE),
                ]
            ),
            invalid_block,
            "",
        ]
    )


def _render_effective_mass_invalid_breakdown_table(rows: Sequence[tuple[str, Any, Any]]) -> str:
    filtered = [
        (kind, zero_value, finite_value)
        for kind, zero_value, finite_value in rows
        if zero_value not in (None, "") or finite_value not in (None, "")
    ]
    return "\n".join(
        [
            r"\begin{tabular}{@{}lrr@{}}",
            r"\toprule",
            r"\mbox{Invalid kind} & \mbox{0 K} & \mbox{Finite T} \\",
            r"\midrule",
            *[
                rf"\mbox{{\texttt{{{_latex_escape(str(kind))}}}}} & {_latex_escape(_format_value(zero_value))} & {_latex_escape(_format_value(finite_value))} \\"
                for kind, zero_value, finite_value in filtered
            ],
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )


def _effective_mass_invalid_breakdown_rows(
    zero_effective_mass: Mapping[str, Any],
    finite_effective_mass: Mapping[str, Any],
) -> list[tuple[str, Any, Any]]:
    zero_rows = _invalid_breakdown_by_kind(zero_effective_mass.get("invalid_case_breakdown"))
    finite_rows = _invalid_breakdown_by_kind(finite_effective_mass.get("invalid_case_breakdown"))
    kinds = sorted(
        set(zero_rows) | set(finite_rows),
        key=lambda kind: (-(zero_rows.get(kind, 0) + finite_rows.get(kind, 0)), kind),
    )
    return [(kind, zero_rows.get(kind, 0), finite_rows.get(kind, 0)) for kind in kinds]


def _invalid_breakdown_by_kind(rows: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return out
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        kind = str(row.get("kind") or "invalid")
        count = row.get("total")
        if count is None:
            count = (row.get("zero_k") or 0) + (row.get("finite_t") or 0)
        try:
            out[kind] = int(count)
        except (TypeError, ValueError):
            out[kind] = 0
    return out


def _render_metric_summary_subsection(
    title: str,
    rows: Sequence[tuple[str, Any, Any]],
    *,
    notes: Sequence[tuple[int, str]] | None = None,
) -> str:
    return "\n".join(
        [
            rf"\subsection{{{_latex_escape(title)}}}",
            _render_bucket_table(rows),
            _render_table_notes(notes or ()),
            "",
        ]
    )


def _render_table_notes(notes: Sequence[tuple[int, str]]) -> str:
    if not notes:
        return ""
    return "\n".join(
        rf"\footnotetext[{number}]{{{_latex_escape(note)}}}"
        for number, note in notes
    )


def _render_representative_intro(bucket: str, selected_cases: Sequence[Mapping[str, Any]]) -> str:
    if not selected_cases:
        return "\n".join(
            [
                rf"\section{{{_latex_escape(f'Representative Cases: {TEMPERATURE_BUCKET_LABELS.get(bucket, bucket)}')}}}",
                "No cases are available for detailed display.",
                "",
            ]
        )
    case_labels = ", ".join(_latex_escape(_representative_case_label(case)) for case in selected_cases)
    return "\n".join(
        [
            rf"\section{{{_latex_escape(f'Representative Cases: {TEMPERATURE_BUCKET_LABELS.get(bucket, bucket)}')}}}",
            (
                "Representative cases are sampled in two stages after excluding worst-case materials: "
                "HamBench first samples materials uniformly at random, then samples one MD snapshot uniformly at random within each selected material. "
                f"Selected cases: {case_labels}."
            ),
            "",
        ]
    )


def _render_worst_cases_intro(bucket: str, selected_cases: Sequence[Mapping[str, Any]]) -> str:
    if not selected_cases:
        return "\n".join(
            [
                rf"\section{{{_latex_escape(f'Worst Cases: {TEMPERATURE_BUCKET_LABELS.get(bucket, bucket)}')}}}",
                "No worst-case selection is available.",
                "",
            ]
        )
    case_labels = ", ".join(_latex_escape(_representative_case_label(case)) for case in selected_cases)
    return "\n".join(
        [
            rf"\section{{{_latex_escape(f'Worst Cases: {TEMPERATURE_BUCKET_LABELS.get(bucket, bucket)}')}}}",
            (
                "Worst cases are selected without repeating materials: HamBench ranks materials by their worst available band error "
                "(primary-window band MAE first, all-band MAE as fallback), then samples one MD snapshot from each of the two worst materials. "
                f"Selected cases: {case_labels}."
            ),
            "",
        ]
    )


def _render_case_section(
    case: Mapping[str, Any],
    *,
    prefix: str,
    figures_dir: Path,
    data_dir: Path,
) -> str:
    case_id = str(case.get("case_id", "case"))
    artifact_prefix = f"{prefix}_{_safe_filename(case_id)}"
    case_title = _case_display_name(case)
    case_json = data_dir / f"{artifact_prefix}_case.json"
    case_json.write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")

    case_eval = _mapping(case.get("evaluation"))
    band_eval = _mapping(case_eval.get("band_usability"))
    berry_eval = _mapping(case_eval.get("berry_usability"))
    rows = [
        ("Case ID", case_id),
        ("Chemical formula", case.get("formula", "")),
        ("Temperature", case.get("temperature_label", case.get("temperature_bucket_label", ""))),
        ("Status", case.get("status", "")),
        ("Source", case.get("source", "")),
        ("Structure file", case.get("structure_file", "")),
        ("Band valid", band_eval.get("valid")),
        ("Berry valid", berry_eval.get("valid")),
        ("Case data", _relative_tex_path(case_json, data_dir.parent)),
    ]
    metrics_tex = _render_case_metrics(case)
    artifact_tex = _render_case_artifacts(case, prefix=artifact_prefix, figures_dir=figures_dir, data_dir=data_dir)
    return "\n".join(
        [
            rf"\subsection{{{_latex_escape(case_title)}}}",
            _render_longtable(rows, widths=(0.24, 0.70)),
            metrics_tex,
            artifact_tex,
            "",
        ]
    )


def _case_display_name(case: Mapping[str, Any]) -> str:
    formula = str(case.get("formula") or "").strip()
    if formula:
        return formula
    return str(case.get("case_id", "") or "case")


def _representative_case_label(case: Mapping[str, Any]) -> str:
    formula = str(case.get("formula") or "").strip()
    case_id = str(case.get("case_id", "") or "case")
    if formula:
        return f"{formula} ({case_id})"
    return case_id


def _render_case_metrics(case: Mapping[str, Any]) -> str:
    metrics = _mapping(case.get("metrics"))
    rows: list[tuple[str, Any]] = []
    for group_label, key, fields in (
        (
            "Hamiltonian",
            "dft_hamiltonian",
            (
                "absolute_error_mae",
                "absolute_error_rmse",
                "dft_hamiltonian_mean_abs",
                "normalized_hamiltonian_mae",
                "relative_error_mean",
                "relative_error_p95",
                "raw_absolute_error_mae",
                "zero_point_shift_abs",
            ),
        ),
        (
            "Band",
            "dft_band",
            ("absolute_error_mae", "absolute_error_rmse", "absolute_error_mae_all", "absolute_error_rmse_all", "band_gap_absolute_error"),
        ),
        (
            "Berry",
            "dft_berry",
            ("absolute_error_mae", "absolute_error_rmse", "correlation"),
        ),
        (
            "DOS",
            "dft_dos",
            (
                "dos_mae",
                "dos_rmse",
                "normalized_dos_mae",
                "spectral_shape_similarity",
                "fermi_dos_absolute_error",
            ),
        ),
        (
            "Absorption",
            "dft_absorption",
            (
                "absorption_mae_cm_inv",
                "normalized_absorption_mae",
                "spectral_shape_similarity",
                "absorption_rmse_cm_inv",
                "peak_energy_absolute_error_eV_xx",
            ),
        ),
        (
            "Polarization",
            "dft_polarization",
            ("status", "valid", "polarization_vector_error_norm_C_m2"),
        ),
        (
            "Effective mass",
            "effective_mass",
            (
                "metric_kind",
                "status",
                "reference_electronic_type",
                "predicted_electronic_type",
                "dft_band_gap_eV",
                "predicted_band_gap_eV",
                "band_gap_absolute_error_eV",
                "dft_band_gap_source",
                "predicted_band_gap_source",
                "dft_refined_band_gap_eV",
                "predicted_refined_band_gap_eV",
                "effective_mass_mae_me",
                "effective_mass_absolute_error_me",
                "effective_mass_relative_error",
            ),
        ),
    ):
        payload = _mapping(metrics.get(key))
        if not payload.get("enabled"):
            continue
        for field in fields:
            if payload.get(field) is not None:
                rows.append((_case_metric_label(group_label, field), _case_metric_display_value(group_label, field, payload.get(field))))
    if not rows:
        return "No numeric case metrics are available."
    return "\n".join(
        [
            _render_two_col_table(rows),
            "",
        ]
    )


def _render_case_artifacts(
    case: Mapping[str, Any],
    *,
    prefix: str,
    figures_dir: Path,
    data_dir: Path,
) -> str:
    artifacts = _mapping(case.get("artifacts"))
    image_keys = (
        ("Hamiltonian heatmap", "hamiltonian_heatmap_plot"),
        ("Hamiltonian scatter", "hamiltonian_scatter_plot"),
        ("Band overlay", "band_overlay_plot"),
        ("Berry heatmap", "berry_heatmap_plot"),
        ("DOS comparison", "dft_dos_comparison_plot"),
        ("Absorption spectrum comparison", "dft_absorption_comparison_plot"),
    )
    data_keys = (
        ("Hamiltonian comparison JSON", "dft_hamiltonian_comparison_json"),
        ("Band comparison JSON", "dft_band_comparison_json"),
        ("Berry comparison JSON", "dft_berry_comparison_json"),
        ("DOS comparison JSON", "dft_dos_comparison_json"),
        ("Absorption comparison JSON", "dft_absorption_comparison_json"),
        ("Polarization comparison JSON", "dft_polarization_comparison_json"),
        ("Effective-mass comparison JSON", "effective_mass_comparison_json"),
    )
    parts: list[str] = []

    for label, key in image_keys:
        copied = _copy_artifact(artifacts.get(key), figures_dir, prefix=prefix, key=key)
        if copied is None:
            continue
        rel_path = _relative_tex_path(copied, data_dir.parent)
        parts.extend(
            [
                r"\begin{figure}[H]",
                r"\centering",
                rf"\includegraphics[width=0.92\linewidth]{{{_latex_path(rel_path)}}}",
                rf"\caption{{{_latex_escape(label)}}}",
                r"\end{figure}",
                "",
            ]
        )
    data_links: list[str] = []
    for label, key in data_keys:
        copied = _copy_artifact(artifacts.get(key), data_dir, prefix=prefix, key=key)
        if copied is None:
            continue
        rel_path = _relative_tex_path(copied, data_dir.parent)
        data_links.append(rf"\href{{{_latex_path(rel_path)}}}{{{_latex_escape(label)}}}")
    if data_links:
        parts.extend(
            [
                r"\noindent\textbf{Data artifacts:} " + "; ".join(data_links) + r".",
                "",
            ]
        )
    return "\n".join(parts) if parts else "No representative figures are available."


def _select_representative_cases(
    report: Mapping[str, Any],
    *,
    bucket: str,
    excluded_materials: set[str] | None = None,
) -> list[Mapping[str, Any]]:
    material_cases = _group_cases_by_material(report, bucket=bucket)
    if excluded_materials:
        material_cases = {
            material_id: cases
            for material_id, cases in material_cases.items()
            if material_id not in excluded_materials
        }
    if not material_cases:
        return []

    rng = random.SystemRandom()
    material_ids = list(material_cases.keys())
    sample_size = min(REPRESENTATIVE_CASE_COUNT, len(material_ids))
    selected_material_ids = rng.sample(material_ids, sample_size)
    out: list[dict[str, Any]] = []
    for material_id in selected_material_ids:
        case = rng.choice(material_cases[material_id])
        copied = dict(case)
        copied["_selection_reason"] = "Uniform random sample from all report cases"
        out.append(copied)
    return out


def _select_worst_cases(
    report: Mapping[str, Any],
    *,
    bucket: str,
    excluded_materials: set[str] | None = None,
) -> list[Mapping[str, Any]]:
    material_cases = _group_cases_by_material(report, bucket=bucket)
    if excluded_materials:
        material_cases = {
            material_id: cases
            for material_id, cases in material_cases.items()
            if material_id not in excluded_materials
        }
    if not material_cases:
        return []

    ranked_materials: list[tuple[float, str]] = []
    for material_id, cases in material_cases.items():
        material_score = _material_worst_band_score(cases)
        if material_score is None:
            continue
        ranked_materials.append((material_score, material_id))

    ranked_materials.sort(key=lambda item: item[0], reverse=True)
    rng = random.SystemRandom()
    out: list[dict[str, Any]] = []
    for score, material_id in ranked_materials[:WORST_CASE_COUNT]:
        case = rng.choice(material_cases[material_id])
        copied = dict(case)
        copied["_worst_case_score"] = score
        out.append(copied)
    return out


def _group_cases_by_material(report: Mapping[str, Any], *, bucket: str | None = None) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for case in report.get("cases", []):
        if not isinstance(case, Mapping):
            continue
        if bucket is not None and _case_bucket(case) != bucket:
            continue
        material_id = _case_material_id(case)
        if not material_id:
            continue
        grouped.setdefault(material_id, []).append(case)
    return grouped


def _case_bucket(case: Mapping[str, Any]) -> str:
    bucket = str(case.get("temperature_bucket", "") or "").strip()
    if bucket in TEMPERATURE_BUCKET_LABELS:
        return bucket
    label = str(case.get("temperature_label", "") or "").strip().lower()
    if label == "0k":
        return "zero_k"
    for raw in (case.get("source"), case.get("structure_file"), case.get("case_id")):
        text = str(raw or "")
        if "POSCAR_0K_" in text:
            return "zero_k"
    return "finite_t"


def _case_material_id(case: Mapping[str, Any]) -> str | None:
    source = case.get("source")
    if source not in (None, ""):
        path = Path(str(source)).expanduser()
        if path.name.startswith("POSCAR_") and path.parent.name:
            return path.parent.name
        if path.parent.name.startswith("POSCAR_") and path.parent.parent.name:
            return path.parent.parent.name

    structure_file = case.get("structure_file")
    if structure_file not in (None, ""):
        path = Path(str(structure_file)).expanduser()
        if path.name == "POSCAR" and path.parent.parent.name:
            return path.parent.parent.name
    case_id = str(case.get("case_id", "") or "").strip()
    if "__" in case_id:
        material_id, _rest = case_id.split("__", 1)
        if material_id:
            return material_id
    return None


def _material_worst_band_score(cases: Sequence[Mapping[str, Any]]) -> float | None:
    best_primary: float | None = None
    best_fallback: float | None = None
    for case in cases:
        primary = _case_metric(case, "dft_band", "absolute_error_mae")
        fallback = _case_metric(case, "dft_band", "absolute_error_mae_all")
        if primary is not None and math.isfinite(primary):
            best_primary = primary if best_primary is None else max(best_primary, primary)
        elif fallback is not None and math.isfinite(fallback):
            best_fallback = fallback if best_fallback is None else max(best_fallback, fallback)
    if best_primary is not None:
        return best_primary
    return best_fallback


def _argmax_case(cases: Sequence[Mapping[str, Any]], key) -> Mapping[str, Any] | None:
    if not cases:
        return None
    return max(cases, key=lambda case: key(case) if key(case) is not None else -math.inf)


def _argmin_case(cases: Sequence[Mapping[str, Any]], key) -> Mapping[str, Any] | None:
    if not cases:
        return None
    return min(cases, key=lambda case: key(case) if key(case) is not None else math.inf)


def _case_metric(case: Mapping[str, Any], group: str, field: str) -> float | None:
    payload = _mapping(_mapping(case.get("metrics")).get(group))
    value = payload.get(field)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _case_overlap(case: Mapping[str, Any]) -> float | None:
    return _case_metric(case, "p0", "onsite_overlap_diag_invalid_ratio")


def _copy_artifact(path_like: Any, target_dir: Path, *, prefix: str, key: str) -> Path | None:
    if path_like in (None, ""):
        return None
    source = Path(str(path_like)).expanduser()
    if not source.exists() or not source.is_file():
        return None
    suffix = source.suffix or ".dat"
    target = target_dir / f"{prefix}_{_safe_filename(key)}{suffix}"
    shutil.copy2(source, target)
    return target


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _summary_value(payload: Any, key: str) -> Any:
    if isinstance(payload, Mapping):
        return payload.get(key)
    return None


def _overview_value_with_relative_percent(value: Any, relative: Any) -> Any:
    if value in (None, ""):
        return value
    if not _is_finite(relative):
        return value
    return f"{_format_value(value)} ({_format_value(float(relative) * 100.0)}%)"


def _render_two_col_table(rows: Sequence[tuple[str, Any]]) -> str:
    filtered = [(label, value) for label, value in rows if value not in (None, "")]
    return "\n".join(
        [
            r"\begin{tabular}{@{}lr@{}}",
            r"\toprule",
            r"Metric & Value \\",
            r"\midrule",
            *[rf"{_latex_label(label)} & {_latex_escape(_format_value(value))} \\" for label, value in filtered],
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )


def _render_bucket_table(rows: Sequence[tuple[str, Any, Any]], *, keep_empty: bool = False) -> str:
    if keep_empty:
        filtered = list(rows)
    else:
        filtered = [
            (label, zero_value, finite_value)
            for label, zero_value, finite_value in rows
            if zero_value not in (None, "") or finite_value not in (None, "")
        ]
    return "\n".join(
        [
            r"\begin{tabular}{@{}p{0.54\linewidth}p{0.18\linewidth}p{0.18\linewidth}@{}}",
            r"\toprule",
            r"Metric & 0 K & Finite T \\",
            r"\midrule",
            *[
                rf"{_latex_label(label)} & {_latex_escape(_format_value(zero_value))} & {_latex_escape(_format_value(finite_value))} \\"
                for label, zero_value, finite_value in filtered
            ],
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )


def _render_longtable(rows: Sequence[tuple[str, Any]], *, widths: tuple[float, float]) -> str:
    filtered = [(label, value) for label, value in rows if value not in (None, "")]
    left_width, right_width = widths
    return "\n".join(
        [
            rf"\begin{{longtable}}{{@{{}}p{{{left_width}\linewidth}}p{{{right_width}\linewidth}}@{{}}}}",
            r"\toprule",
            r"Field & Value \\",
            r"\midrule",
            *[rf"{_latex_label(label)} & {_latex_escape(_format_value(value))} \\" for label, value in filtered],
            r"\bottomrule",
            r"\end{longtable}",
        ]
    )


def _case_metric_label(group_label: str, field: str) -> str:
    unit = _metric_field_unit(group_label, field)
    labels_by_group = {
        "Hamiltonian": {
            "absolute_error_mae": "Zero-aligned Hamiltonian MAE",
            "absolute_error_rmse": "Zero-aligned Hamiltonian RMSE",
            "dft_hamiltonian_mean_abs": "Mean |DFT Hamiltonian|",
            "normalized_hamiltonian_mae": "Normalized Hamiltonian MAE",
            "relative_error_mean": "Pointwise Hamiltonian relative error mean",
            "relative_error_p95": "Pointwise Hamiltonian relative error p95",
            "raw_absolute_error_mae": "Raw Hamiltonian MAE",
            "raw_absolute_error_rmse": "Raw Hamiltonian RMSE",
            "raw_relative_error_mean": "Raw pointwise Hamiltonian relative error mean",
            "zero_point_shift_abs": "Zero-point shift |C|",
        },
        "Band": {
            "absolute_error_mae": "Primary-window band MAE",
            "absolute_error_rmse": "Primary-window band RMSE",
            "absolute_error_mae_all": "All-band MAE",
            "absolute_error_rmse_all": "All-band RMSE",
            "band_gap_absolute_error": "Band gap absolute error",
        },
        "Berry": {
            "absolute_error_mae": "Berry-curvature MAE",
            "absolute_error_rmse": "Berry-curvature RMSE",
            "correlation": "Berry-curvature correlation",
        },
        "DOS": {
            "dos_mae": "Total DOS MAE",
            "dos_rmse": "Total DOS RMSE",
            "normalized_dos_mae": "Normalized DOS MAE",
            "spectral_shape_similarity": "DOS spectral-shape similarity",
            "fermi_dos_absolute_error": "Fermi-level DOS absolute error",
        },
        "Absorption": {
            "absorption_mae_cm_inv": "Absorption MAE",
            "normalized_absorption_mae": "Normalized Absorption MAE",
            "spectral_shape_similarity": "Absorption spectral-shape similarity",
            "absorption_rmse_cm_inv": "Absorption RMSE",
            "peak_energy_absolute_error_eV_xx": "Peak-energy error xx",
        },
        "Polarization": {
            "status": "Polarization status",
            "valid": "Polarization valid",
            "polarization_vector_error_norm_C_m2": "Polarization vector error norm",
        },
        "Effective mass": {
            "metric_kind": "Effective-mass metric kind",
            "status": "Effective-mass status",
            "valid": "Effective-mass valid",
            "reference_electronic_type": "DFT electronic type",
            "predicted_electronic_type": "Predicted electronic type",
            "type_mismatch": "Effective-mass type mismatch",
            "dft_band_gap_eV": "DFT band gap",
            "predicted_band_gap_eV": "Predicted band gap",
            "band_gap_absolute_error_eV": "Band-gap absolute error",
            "dft_band_gap_source": "DFT band-gap source",
            "predicted_band_gap_source": "Predicted band-gap source",
            "dft_refined_band_gap_eV": "DFT refined band gap",
            "predicted_refined_band_gap_eV": "Predicted refined band gap",
            "effective_mass_mae_me": "Band-edge effective-mass MAE",
            "effective_mass_absolute_error_me": "Transport effective-mass absolute error",
            "effective_mass_relative_error": "Transport effective-mass relative error",
        },
    }
    base = labels_by_group.get(group_label, {}).get(field)
    if base is None:
        base = f"{group_label} {field.replace('_', ' ')}"
    return f"{base} [{unit}]" if unit else base


def _metric_field_unit(group_label: str, field: str) -> str | None:
    energy_ev_fields = {
        "band_gap_absolute_error",
        "absolute_error_mae_all",
        "absolute_error_rmse_all",
    }
    dimensionless_fields = {
        "relative_error_mean",
        "relative_error_p95",
        "raw_relative_error_mean",
        "raw_relative_error_p95",
        "correlation",
    }
    native_berry_fields = {
        "absolute_error_mae",
        "absolute_error_rmse",
    }
    if group_label == "Hamiltonian":
        if (
            field.startswith("absolute_error_")
            or field.startswith("raw_absolute_error_")
            or field == "zero_point_shift_abs"
            or field == "dft_hamiltonian_mean_abs"
        ):
            return "eV"
        if field in dimensionless_fields or field == "normalized_hamiltonian_mae":
            return None
    if group_label == "Band":
        if field.startswith("absolute_error_") or field in energy_ev_fields:
            return "eV"
    if group_label == "Berry":
        if field in native_berry_fields:
            return "Bohr²"
        if field == "correlation":
            return None
    if group_label == "DOS":
        if field in {"dos_mae", "dos_rmse", "dos_max_abs_error", "fermi_dos_absolute_error"}:
            return "states/eV/cell"
        if field == "normalized_dos_mae":
            return "1/eV"
        if field == "spectral_shape_similarity":
            return None
        return None
    if group_label == "Absorption":
        if field == "spectral_shape_similarity":
            return None
        if field.endswith("_cm_inv"):
            return r"cm^{-1}"
        if field.endswith("_eV_xx"):
            return "eV"
    if group_label == "Polarization":
        if field.endswith("_C_m2"):
            return r"C/m^2"
        return None
    if group_label == "Effective mass":
        if field.endswith("_me"):
            return r"m_e"
        if field.endswith("_eV"):
            return "eV"
        if field.endswith("_error"):
            return None
    return None


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _hartree_to_ev(value: Any) -> Any:
    if value is None:
        return None
    try:
        return float(value) * HARTREE_TO_EV
    except (TypeError, ValueError):
        return value


def _case_metric_display_value(group_label: str, field: str, value: Any) -> Any:
    if group_label == "Hamiltonian" and (
        field.startswith("absolute_error_")
        or field.startswith("raw_absolute_error_")
        or field == "zero_point_shift_abs"
        or field == "dft_hamiltonian_mean_abs"
    ):
        return _hartree_to_ev(value)
    return value


def _note_label(label: str, number: int) -> _RawLatex:
    return _RawLatex(rf"{_latex_escape(label)}\footnotemark[{number}]")


def _latex_label(value: Any) -> str:
    if isinstance(value, _RawLatex):
        return str(value)
    return _latex_escape(str(value))


def _metric_label(value: str) -> str:
    return str(value).replace("_", " ")


def _latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def _safe_filename(value: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return out[:120] or "case"


def _relative_tex_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _latex_path(path: str) -> str:
    return path.replace("\\", "/")


def _is_finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
