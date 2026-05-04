from __future__ import annotations

"""Shared workflow-side helpers for comparison metrics and report aggregation.

This file contains the pure-Python utilities that sit between raw stage outputs
and the final user-visible comparisons, plots, and report summaries.
"""

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .. import DEFAULT_HAMKIT_TASKS, DEFAULT_OPENMX_MODULE
from ..integrations.hamnet import get_hamnet_schema_version
from ..md import (
    DEFAULT_MD_ACTIVATE_COMMAND,
    DEFAULT_MD_LAMMPS_EXEC,
    DEFAULT_MD_POTENTIAL_MODEL,
    DEFAULT_MD_PYTHONPATH,
    DEFAULT_MD_SNAPSHOT_COUNT,
    DEFAULT_MD_SNAPSHOT_INTERVAL_STEPS,
    DEFAULT_MD_SEED_BASE,
    DEFAULT_MD_TIMESTEP_FS,
    DEFAULT_MD_WARMUP_STEPS,
)
from .prepare import dump_json


ABSORPTION_WINDOW_MARGIN_EV = 3.0
ABSORPTION_WINDOW_POLICY = "dft_gap_plus_margin"
DOS_FRONTIER_WINDOW_MARGIN_EV = 2.0
DOS_FRONTIER_WINDOW_POLICY = "dft_frontier_plus_margin"
DOS_FERMI_WINDOW_FALLBACK_POLICY = "dft_fermi_plus_minus_margin"


@dataclass
class WorkflowConfig:
    """Compact workflow configuration shared across runner-side helpers."""

    structures: Path
    model_path: Path
    out_dir: Path
    device: str = "cpu"
    ham_type: str = "openmx"
    hamkit_tasks: list[str] = field(default_factory=lambda: list(DEFAULT_HAMKIT_TASKS))
    model_id: str | None = None
    units: dict[str, str] = field(default_factory=lambda: {"energy": "Hartree", "length": "Bohr"})
    schema_version: str = field(default_factory=get_hamnet_schema_version)
    openmx_scf_dir: Path | None = None
    openmx_dat_file: str | None = None
    openmx_read_openmx_path: Path | None = None
    openmx_data_path: Path | None = None
    openmx_nao_max: int | None = None
    openmx_soc_switch: bool = False
    openmx_scf_max_iter: int = 0
    openmx_ifscf: bool = False
    openmx_system_name: str | None = None
    openmx_module: str | None = DEFAULT_OPENMX_MODULE
    openmx_ncpus: int = 4
    molecular_dynamics: bool = False
    md_temperature_values: list[float | str] | None = None
    md_timestep_fs: float = DEFAULT_MD_TIMESTEP_FS
    md_warmup_steps: int = DEFAULT_MD_WARMUP_STEPS
    md_snapshot_interval_steps: int = DEFAULT_MD_SNAPSHOT_INTERVAL_STEPS
    md_snapshot_count: int = DEFAULT_MD_SNAPSHOT_COUNT
    md_seed_base: int = DEFAULT_MD_SEED_BASE
    md_lammps_exec: Path | None = DEFAULT_MD_LAMMPS_EXEC
    md_potential_model: Path | None = DEFAULT_MD_POTENTIAL_MODEL
    md_activate_command: str | None = DEFAULT_MD_ACTIVATE_COMMAND
    md_pythonpath: str | None = DEFAULT_MD_PYTHONPATH
    slurm_module: str | None = None
    md_module: str | None = None
    prepare_module: str | None = None
    infer_module: str | None = None
    postprocess_module: str | None = None
    slurm_gpus: int = 0
    slurm_cpus_per_task: int = 1
    slurm_max_concurrent: int = 10000


def _resolve_openmx_ncpus(explicit: int | None) -> int:
    """Normalize the configured OpenMX CPU count."""
    value = 4 if explicit is None else int(explicit)
    if value <= 0:
        raise ValueError(f"invalid openmx_ncpus: {explicit}")
    return value
def _reset_output_dir(out_dir: Path, *, protected_paths: list[Path | None]) -> None:
    """Delete an output directory while protecting known input paths."""
    out_dir = out_dir.resolve()
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise NotADirectoryError(f"output path exists and is not a directory: {out_dir}")

    protected_resolved = [path.resolve() for path in protected_paths if path is not None]
    for protected in protected_resolved:
        if protected == out_dir or _is_relative_to(protected, out_dir):
            raise ValueError(
                f"refusing to delete output directory {out_dir} because it contains protected input path {protected}"
            )

    forbidden = {
        Path("/").resolve(),
        Path.home().resolve(),
        Path.cwd().resolve(),
    }
    if out_dir in forbidden:
        raise ValueError(f"refusing to delete protected directory: {out_dir}")

    shutil.rmtree(out_dir)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _should_compare_dft_hamiltonian(config: WorkflowConfig, raw_graph: dict[str, Any]) -> bool:
    """Return whether DFT-vs-prediction Hamiltonian comparison is available."""
    if int(getattr(config, "openmx_scf_max_iter", 0) or 0) <= 0:
        return False
    return "hamiltonian" in raw_graph


def _compare_with_dft_hamiltonian(
    *,
    raw_graph: dict[str, Any],
    prediction_h: np.ndarray,
    ham_type: str,
    out_dir: Path,
    relative_floor: float = 1.0e-8,
) -> dict[str, Any]:
    """Compare a predicted Hamiltonian against the DFT reference from prepare.

    The comparison is basis-aware: invalid orbital-pair positions are masked out
    before metrics and plots are generated.
    """
    from hamkit.postprocess import basis

    dft_h = _as_float_array(raw_graph.get("hamiltonian"))
    pred_h = _as_float_array(prediction_h)
    if dft_h.ndim != 2 or pred_h.ndim != 2:
        raise ValueError("DFT/predicted Hamiltonians must both be 2D arrays")
    if dft_h.shape != pred_h.shape:
        raise ValueError(f"DFT/predicted Hamiltonian shape mismatch: {dft_h.shape} vs {pred_h.shape}")

    z = _as_int_array(raw_graph.get("z")).reshape(-1)
    edge_index = _as_int_array(raw_graph.get("edge_index")).reshape(2, -1)
    nao_max = _infer_nao_max(int(pred_h.shape[1]))
    basis_def = basis.get_basis_def(nao_max, ham_type=ham_type)
    valid_mask = _build_valid_basis_mask(z=z, edge_index=edge_index, nao_max=nao_max, basis_def=basis_def)
    if valid_mask.shape != dft_h.shape:
        raise ValueError(f"basis mask shape mismatch: {valid_mask.shape} vs {dft_h.shape}")

    overlap = _hamiltonian_overlap_array(raw_graph, shape=dft_h.shape)
    alignment = _fit_hamiltonian_zero_shift(
        dft_hamiltonian=dft_h,
        predicted_hamiltonian=pred_h,
        overlap=overlap,
        valid_mask=valid_mask,
    )
    if bool(alignment["applied"]) and overlap is not None:
        pred_compare_h = pred_h - np.float32(alignment["zero_point_shift"]) * overlap
    else:
        pred_compare_h = pred_h

    # Invalid orbital-pair positions stay as NaN so every downstream consumer can
    # distinguish "masked out by basis alignment" from "real zero error".
    abs_error = np.full(dft_h.shape, np.nan, dtype=np.float32)
    rel_error = np.full(dft_h.shape, np.nan, dtype=np.float32)
    raw_abs_error = np.full(dft_h.shape, np.nan, dtype=np.float32)
    raw_rel_error = np.full(dft_h.shape, np.nan, dtype=np.float32)
    diff = np.abs(pred_compare_h - dft_h).astype(np.float32, copy=False)
    raw_diff = np.abs(pred_h - dft_h).astype(np.float32, copy=False)
    denom = np.maximum(np.abs(dft_h), np.float32(relative_floor)).astype(np.float32, copy=False)
    abs_error[valid_mask] = diff[valid_mask]
    rel_error[valid_mask] = (diff / denom)[valid_mask]
    raw_abs_error[valid_mask] = raw_diff[valid_mask]
    raw_rel_error[valid_mask] = (raw_diff / denom)[valid_mask]

    valid_abs = abs_error[valid_mask]
    valid_rel = rel_error[valid_mask]
    raw_valid_abs = raw_abs_error[valid_mask]
    raw_valid_rel = raw_rel_error[valid_mask]
    if valid_abs.size == 0:
        raise ValueError("no valid matrix elements found after basis alignment")
    valid_dft_abs = np.abs(dft_h[valid_mask]).astype(np.float64, copy=False)
    dft_hamiltonian_abs_sum = float(np.sum(valid_dft_abs, dtype=np.float64))
    dft_hamiltonian_mean_abs = float(dft_hamiltonian_abs_sum / float(valid_abs.size))
    absolute_error_mae = float(np.mean(valid_abs))
    normalized_hamiltonian_mae = (
        float(absolute_error_mae / dft_hamiltonian_mean_abs)
        if np.isfinite(dft_hamiltonian_mean_abs) and dft_hamiltonian_mean_abs > 1.0e-12
        else None
    )

    atom_num = int(len(z))
    row_kind = np.arange(dft_h.shape[0]) < atom_num
    on_site_mask = valid_mask.copy()
    on_site_mask[~row_kind, :] = False
    off_site_mask = valid_mask.copy()
    off_site_mask[row_kind, :] = False

    metrics = {
        "enabled": True,
        "alignment": "zero_point_shift",
        "alignment_method": str(alignment["method"]),
        "alignment_applied": bool(alignment["applied"]),
        "zero_point_shift": float(alignment["zero_point_shift"]),
        "zero_point_shift_abs": float(abs(float(alignment["zero_point_shift"]))),
        "zero_point_shift_fit_elements": int(alignment["fit_elements"]),
        "zero_point_shift_reason": str(alignment["reason"]),
        "relative_error_floor": float(relative_floor),
        "nao_max": int(nao_max),
        "rows": int(dft_h.shape[0]),
        "valid_elements": int(valid_abs.size),
        "on_site_valid_elements": int(np.count_nonzero(on_site_mask)),
        "off_site_valid_elements": int(np.count_nonzero(off_site_mask)),
        "absolute_error_sum": float(np.sum(valid_abs, dtype=np.float64)),
        "absolute_error_squared_sum": float(np.sum(np.square(valid_abs.astype(np.float64), dtype=np.float64))),
        "relative_error_sum": float(np.sum(valid_rel, dtype=np.float64)),
        "absolute_error_mae": absolute_error_mae,
        "absolute_error_rmse": float(np.sqrt(np.mean(valid_abs**2))),
        "absolute_error_max": float(np.max(valid_abs)),
        "dft_hamiltonian_abs_sum": dft_hamiltonian_abs_sum,
        "dft_hamiltonian_mean_abs": dft_hamiltonian_mean_abs,
        "normalized_hamiltonian_mae": normalized_hamiltonian_mae,
        "normalized_hamiltonian_mae_unit": "dimensionless",
        "relative_error_mean": float(np.mean(valid_rel)),
        "relative_error_median": float(np.median(valid_rel)),
        "relative_error_p95": float(np.percentile(valid_rel, 95)),
        "relative_error_max": float(np.max(valid_rel)),
        "raw_absolute_error_sum": float(np.sum(raw_valid_abs, dtype=np.float64)),
        "raw_absolute_error_squared_sum": float(
            np.sum(np.square(raw_valid_abs.astype(np.float64), dtype=np.float64))
        ),
        "raw_relative_error_sum": float(np.sum(raw_valid_rel, dtype=np.float64)),
        "raw_absolute_error_mae": float(np.mean(raw_valid_abs)),
        "raw_absolute_error_rmse": float(np.sqrt(np.mean(raw_valid_abs**2))),
        "raw_absolute_error_max": float(np.max(raw_valid_abs)),
        "raw_relative_error_mean": float(np.mean(raw_valid_rel)),
        "raw_relative_error_median": float(np.median(raw_valid_rel)),
        "raw_relative_error_p95": float(np.percentile(raw_valid_rel, 95)),
        "raw_relative_error_max": float(np.max(raw_valid_rel)),
    }
    if np.any(on_site_mask):
        on_site_rel = rel_error[on_site_mask]
        on_site_abs = abs_error[on_site_mask]
        metrics["on_site_absolute_error_sum"] = float(np.sum(on_site_abs, dtype=np.float64))
        metrics["on_site_relative_error_sum"] = float(np.sum(on_site_rel, dtype=np.float64))
        metrics["on_site_absolute_error_mae"] = float(np.mean(on_site_abs))
        metrics["on_site_relative_error_mean"] = float(np.mean(on_site_rel))
    if np.any(off_site_mask):
        off_site_rel = rel_error[off_site_mask]
        off_site_abs = abs_error[off_site_mask]
        metrics["off_site_absolute_error_sum"] = float(np.sum(off_site_abs, dtype=np.float64))
        metrics["off_site_relative_error_sum"] = float(np.sum(off_site_rel, dtype=np.float64))
        metrics["off_site_absolute_error_mae"] = float(np.mean(off_site_abs))
        metrics["off_site_relative_error_mean"] = float(np.mean(off_site_rel))

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "dft_hamiltonian_comparison.npz"
    json_path = out_dir / "dft_hamiltonian_comparison.json"
    heatmap_path = out_dir / "hamiltonian_heatmaps.png"
    scatter_path = out_dir / "hamiltonian_scatter.png"
    np.savez(
        npz_path,
        dft_hamiltonian=dft_h.astype(np.float32),
        predicted_hamiltonian=pred_h.astype(np.float32),
        predicted_hamiltonian_aligned=pred_compare_h.astype(np.float32),
        overlap=overlap.astype(np.float32) if overlap is not None else np.empty((0,), dtype=np.float32),
        valid_mask=valid_mask.astype(np.uint8),
        absolute_error=abs_error.astype(np.float32),
        relative_error=rel_error.astype(np.float32),
        raw_absolute_error=raw_abs_error.astype(np.float32),
        raw_relative_error=raw_rel_error.astype(np.float32),
        z=z.astype(np.int64),
        edge_index=edge_index.astype(np.int64),
    )
    dump_json(json_path, metrics)
    result = {
        "metrics": metrics,
        "npz_path": npz_path,
        "json_path": json_path,
    }
    try:
        _write_hamiltonian_heatmap_plot(
            dft_hamiltonian=dft_h,
            predicted_hamiltonian=pred_compare_h,
            valid_mask=valid_mask,
            atom_num=atom_num,
            out_path=heatmap_path,
            predicted_label="HamNext Hamiltonian (zero-aligned)" if bool(alignment["applied"]) else "HamNext Hamiltonian",
        )
    except Exception as exc:
        result["heatmap_error"] = str(exc)
    else:
        result["heatmap_path"] = heatmap_path
    try:
        _write_hamiltonian_scatter_plot(
            dft_hamiltonian=dft_h,
            predicted_hamiltonian=pred_compare_h,
            valid_mask=valid_mask,
            out_path=scatter_path,
            predicted_label="HamNext zero-aligned Hamiltonian matrix element"
            if bool(alignment["applied"])
            else "HamNext Hamiltonian matrix element",
        )
    except Exception as exc:
        result["scatter_error"] = str(exc)
    else:
        result["scatter_path"] = scatter_path
    return result


def _write_hamiltonian_heatmap_plot(
    *,
    dft_hamiltonian: np.ndarray,
    predicted_hamiltonian: np.ndarray,
    valid_mask: np.ndarray,
    atom_num: int,
    out_path: Path,
    predicted_label: str = "HamNext Hamiltonian",
) -> Path:
    """Write a two-panel heatmap comparing DFT and predicted Hamiltonians."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("matplotlib is required to generate Hamiltonian heatmap plots") from exc

    dft = _masked_hamiltonian_heatmap_array(dft_hamiltonian, valid_mask)
    pred = _masked_hamiltonian_heatmap_array(predicted_hamiltonian, valid_mask)
    vlim = _hamiltonian_heatmap_limit(dft, pred)

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#f2f2f2")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, constrained_layout=True)
    images = []
    for ax, data, title in (
        (axes[0], dft, "DFT Hamiltonian"),
        (axes[1], pred, predicted_label),
    ):
        image = ax.imshow(
            data,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=-vlim,
            vmax=vlim,
        )
        images.append(image)
        ax.set_title(title)
        ax.set_xlabel("Flattened orbital-pair index")
        if 0 < atom_num < data.shape[0]:
            ax.axhline(atom_num - 0.5, color="black", linewidth=0.7, alpha=0.6)

    axes[0].set_ylabel("Block row (atoms then edges)")
    colorbar = fig.colorbar(images[-1], ax=axes, shrink=0.92, pad=0.02)
    colorbar.set_label("Hamiltonian value")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _write_hamiltonian_scatter_plot(
    *,
    dft_hamiltonian: np.ndarray,
    predicted_hamiltonian: np.ndarray,
    valid_mask: np.ndarray,
    out_path: Path,
    predicted_label: str = "HamNext Hamiltonian matrix element",
) -> Path:
    """Write a scatter plot of DFT matrix elements against predicted ones."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("matplotlib is required to generate Hamiltonian scatter plots") from exc

    mask = np.asarray(valid_mask, dtype=bool)
    dft = np.asarray(dft_hamiltonian, dtype=np.float64)
    pred = np.asarray(predicted_hamiltonian, dtype=np.float64)
    finite_mask = mask & np.isfinite(dft) & np.isfinite(pred)
    if not np.any(finite_mask):
        raise ValueError("Hamiltonian scatter plot requires at least one finite valid matrix element")

    x = dft[finite_mask]
    y = pred[finite_mask]
    diag_min = float(min(np.min(x), np.min(y)))
    diag_max = float(max(np.max(x), np.max(y)))
    if diag_min == diag_max:
        pad = max(1.0e-6, abs(diag_min) * 0.05 + 1.0e-6)
        diag_min -= pad
        diag_max += pad

    fig, ax = plt.subplots(figsize=(6.5, 6.0), constrained_layout=True)
    ax.scatter(
        x,
        y,
        s=8,
        alpha=0.35,
        linewidths=0.0,
        c="#1f77b4",
        rasterized=True,
    )
    ax.plot(
        [diag_min, diag_max],
        [diag_min, diag_max],
        linestyle="--",
        color="black",
        linewidth=1.0,
        alpha=0.8,
    )
    ax.set_xlim(diag_min, diag_max)
    ax.set_ylim(diag_min, diag_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("DFT Hamiltonian matrix element")
    ax.set_ylabel(predicted_label)
    ax.set_title(f"Hamiltonian Scatter ({x.size} valid elements)")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _hamiltonian_overlap_array(raw_graph: Mapping[str, Any], *, shape: tuple[int, ...]) -> np.ndarray | None:
    """Return the flattened overlap matrix matching the Hamiltonian layout."""
    if "overlap" not in raw_graph:
        return None
    overlap = _as_float_array(raw_graph.get("overlap"))
    if overlap.shape != shape:
        return None
    return overlap


def _fit_hamiltonian_zero_shift(
    *,
    dft_hamiltonian: np.ndarray,
    predicted_hamiltonian: np.ndarray,
    overlap: np.ndarray | None,
    valid_mask: np.ndarray,
    overlap_threshold: float = 1.0e-6,
) -> dict[str, Any]:
    """Fit the scalar C in H_pred - C*S using the training-compatible rule.

    HamGNN's default training path computes the shift from entries where
    overlap > 1e-6, then subtracts shift*overlap before the Hamiltonian MAE.
    The benchmark uses the same convention for its primary Hamiltonian metric.
    """
    method = "train_compatible_positive_overlap_mean"
    if overlap is None:
        return {
            "applied": False,
            "method": method,
            "zero_point_shift": 0.0,
            "fit_elements": 0,
            "reason": "missing_overlap",
        }
    if overlap.shape != dft_hamiltonian.shape:
        return {
            "applied": False,
            "method": method,
            "zero_point_shift": 0.0,
            "fit_elements": 0,
            "reason": "overlap_shape_mismatch",
        }

    fit_mask = (
        np.asarray(valid_mask, dtype=bool)
        & np.isfinite(overlap)
        & np.isfinite(dft_hamiltonian)
        & np.isfinite(predicted_hamiltonian)
        & (overlap > np.float32(overlap_threshold))
    )
    fit_elements = int(np.count_nonzero(fit_mask))
    if fit_elements <= 0:
        return {
            "applied": False,
            "method": method,
            "zero_point_shift": 0.0,
            "fit_elements": 0,
            "reason": "no_positive_overlap_entries",
        }

    denominator = float(np.sum(overlap[fit_mask], dtype=np.float64))
    if not np.isfinite(denominator) or abs(denominator) <= 1.0e-12:
        return {
            "applied": False,
            "method": method,
            "zero_point_shift": 0.0,
            "fit_elements": fit_elements,
            "reason": "zero_overlap_denominator",
        }
    numerator = float(np.sum((predicted_hamiltonian - dft_hamiltonian)[fit_mask], dtype=np.float64))
    shift = numerator / denominator
    if not np.isfinite(shift):
        return {
            "applied": False,
            "method": method,
            "zero_point_shift": 0.0,
            "fit_elements": fit_elements,
            "reason": "nonfinite_shift",
        }
    return {
        "applied": True,
        "method": method,
        "zero_point_shift": float(shift),
        "fit_elements": fit_elements,
        "reason": "ok",
    }


def _masked_hamiltonian_heatmap_array(values: np.ndarray, valid_mask: np.ndarray) -> np.ma.MaskedArray:
    data = np.asarray(values, dtype=np.float32)
    mask = ~np.asarray(valid_mask, dtype=bool) | ~np.isfinite(data)
    return np.ma.array(data, mask=mask)


def _hamiltonian_heatmap_limit(*arrays: np.ma.MaskedArray) -> float:
    valid_parts: list[np.ndarray] = []
    for arr in arrays:
        compressed = np.abs(np.ma.compressed(arr))
        if compressed.size:
            valid_parts.append(np.asarray(compressed, dtype=np.float64))

    if not valid_parts:
        return 1.0

    combined = np.concatenate(valid_parts, axis=0)
    finite = combined[np.isfinite(combined)]
    if finite.size == 0:
        return 1.0

    limit = float(np.percentile(finite, 99))
    if not np.isfinite(limit) or limit <= 0.0:
        limit = float(np.max(finite))
    if not np.isfinite(limit) or limit <= 0.0:
        return 1.0
    return limit


def _build_valid_basis_mask(
    *,
    z: np.ndarray,
    edge_index: np.ndarray,
    nao_max: int,
    basis_def: dict[int, np.ndarray],
) -> np.ndarray:
    z = np.asarray(z, dtype=np.int64).reshape(-1)
    edge_index = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    num_rows = int(len(z) + edge_index.shape[1])
    mask = np.zeros((num_rows, nao_max * nao_max), dtype=bool)

    def _block_mask(src_z: int, tar_z: int) -> np.ndarray:
        out = np.zeros((nao_max, nao_max), dtype=bool)
        out[np.ix_(basis_def[int(src_z)], basis_def[int(tar_z)])] = True
        return out.reshape(-1)

    for atom_idx, atomic_number in enumerate(z.tolist()):
        mask[atom_idx] = _block_mask(int(atomic_number), int(atomic_number))

    for edge_idx in range(edge_index.shape[1]):
        src = int(edge_index[0, edge_idx])
        tar = int(edge_index[1, edge_idx])
        mask[len(z) + edge_idx] = _block_mask(int(z[src]), int(z[tar]))

    return mask


def _band_task_requested(tasks: list[str]) -> bool:
    return any(str(task).strip().lower() == "band" for task in tasks)


def _berry_task_requested(tasks: list[str]) -> bool:
    return any(str(task).strip().lower() == "berry" for task in tasks)


def _should_generate_dft_band(config: WorkflowConfig, raw_graph: dict[str, Any]) -> bool:
    if not _band_task_requested(config.hamkit_tasks):
        return False
    return _should_compare_dft_hamiltonian(config, raw_graph)


def _save_reference_hamiltonian(raw_graph: dict[str, Any], out_path: Path) -> Path:
    dft_h = _as_float_array(raw_graph.get("hamiltonian"))
    if dft_h.ndim != 2:
        raise ValueError("raw_graph['hamiltonian'] must be a 2D array")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, dft_h.astype(np.float32))
    return out_path


def _write_band_comparison_plot(
    *,
    predicted_band_dir: Path,
    dft_band_dir: Path,
    out_path: Path,
    predicted_classification: Mapping[str, Any] | None = None,
    dft_classification: Mapping[str, Any] | None = None,
) -> Path:
    pred = _load_band_plot_payload(predicted_band_dir, classification=predicted_classification)
    dft = _load_band_plot_payload(dft_band_dir, classification=dft_classification)

    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("matplotlib is required to generate band comparison plots") from exc

    y_limits = _compute_band_comparison_limits(pred, dft)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    _plot_band_panel(axes[0], pred, title="HamNext")
    _plot_band_panel(axes[1], dft, title="DFT")
    for ax in axes:
        ax.set_ylim(*y_limits)
    axes[0].set_ylabel(_band_energy_axis_label(pred, dft))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _write_band_overlay_plot(
    *,
    predicted_band_dir: Path,
    dft_band_dir: Path,
    out_path: Path,
    predicted_classification: Mapping[str, Any] | None = None,
    dft_classification: Mapping[str, Any] | None = None,
) -> Path:
    """Write a single-axis overlay plot comparing HamNext and DFT band structures."""
    pred = _load_band_plot_payload(predicted_band_dir, classification=predicted_classification)
    dft = _load_band_plot_payload(dft_band_dir, classification=dft_classification)

    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("matplotlib is required to generate band comparison plots") from exc

    y_limits = _compute_band_comparison_limits(pred, dft)

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.6), constrained_layout=True)
    _plot_band_lines(ax, pred, color="tab:blue", linestyle="-", label="HamNext", linewidth=1.0, alpha=0.95)
    _plot_band_lines(ax, dft, color="tab:orange", linestyle="--", label="DFT", linewidth=1.0, alpha=0.9)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_ylim(*y_limits)
    ax.set_ylabel(_band_energy_axis_label(pred, dft))
    ax.set_xlabel("High Symmetry Points")
    _apply_band_axis_ticks(ax, pred, fallback=dft)

    pred_gap = pred.get("band_gap")
    dft_gap = dft.get("band_gap")
    if pred_gap is not None and dft_gap is not None:
        pred_source = str(pred.get("band_gap_source") or "path")
        dft_source = str(dft.get("band_gap_source") or "path")
        ax.set_title(
            "HamNext vs DFT\n"
            f"Gap(HamNext, {pred_source}) = {float(pred_gap):.4f} eV, "
            f"Gap(DFT, {dft_source}) = {float(dft_gap):.4f} eV"
        )
    else:
        ax.set_title("HamNext vs DFT")
    ax.legend(loc="best", frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _compare_with_dft_band_structure(
    *,
    predicted_band_dir: Path,
    dft_band_dir: Path,
    out_dir: Path,
    predicted_classification: Mapping[str, Any] | None = None,
    dft_classification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare HamNext and DFT band structures on their shared k-path grid."""
    pred = _load_band_plot_payload(predicted_band_dir, classification=predicted_classification)
    dft = _load_band_plot_payload(dft_band_dir, classification=dft_classification)
    pred_bands = np.asarray(pred["bands_shifted"], dtype=np.float64)
    dft_bands = np.asarray(dft["bands_shifted"], dtype=np.float64)
    pred_x = np.asarray(pred["x_coor"], dtype=np.float64).reshape(-1)
    dft_x = np.asarray(dft["x_coor"], dtype=np.float64).reshape(-1)

    rows = min(int(pred_bands.shape[0]), int(dft_bands.shape[0]))
    bands = min(int(pred_bands.shape[1]), int(dft_bands.shape[1]))
    if rows <= 0 or bands <= 0:
        raise ValueError("band comparison requires non-empty band arrays")

    shape_mismatch = pred_bands.shape != dft_bands.shape
    x_mismatch = pred_x.shape != dft_x.shape or not np.allclose(pred_x[:rows], dft_x[:rows], rtol=1.0e-8, atol=1.0e-8)
    pred_aligned = pred_bands[:rows, :bands]
    dft_aligned = dft_bands[:rows, :bands]
    finite_mask = np.isfinite(pred_aligned) & np.isfinite(dft_aligned)
    if not np.any(finite_mask):
        raise ValueError("band comparison requires finite shared eigenvalues")

    diff = pred_aligned - dft_aligned
    all_abs_error = np.abs(diff)[finite_mask]
    all_signed_error = diff[finite_mask]
    all_compared_points = int(all_abs_error.size)

    primary_mask, primary_window = _select_band_comparison_primary_mask(
        dft_aligned=dft_aligned,
        finite_mask=finite_mask,
        dft_payload=dft,
    )
    abs_error = np.abs(diff)[primary_mask]
    signed_error = diff[primary_mask]
    compared_points = int(abs_error.size)

    pred_gap = _finite_float_or_none(pred.get("band_gap"))
    dft_gap = _finite_float_or_none(dft.get("band_gap"))
    gap_error = None
    if pred_gap is not None and dft_gap is not None:
        gap_error = float(abs(pred_gap - dft_gap))

    metrics: dict[str, Any] = {
        "enabled": True,
        "compared_points": compared_points,
        "rows_compared": rows,
        "bands_compared": bands,
        "predicted_shape": [int(pred_bands.shape[0]), int(pred_bands.shape[1])],
        "dft_shape": [int(dft_bands.shape[0]), int(dft_bands.shape[1])],
        "shape_mismatch": bool(shape_mismatch),
        "kpath_mismatch": bool(x_mismatch),
        "predicted_alignment_mode": str(pred.get("alignment_mode", "fermi")),
        "dft_alignment_mode": str(dft.get("alignment_mode", "fermi")),
        "predicted_alignment_source": str(pred.get("alignment_source", "band_info")),
        "dft_alignment_source": str(dft.get("alignment_source", "band_info")),
        "alignment_energy_predicted_ev": float(pred.get("alignment_energy", pred.get("fermi_energy", 0.0))),
        "alignment_energy_dft_ev": float(dft.get("alignment_energy", dft.get("fermi_energy", 0.0))),
        "comparison_window_mode": str(primary_window["mode"]),
        "comparison_window_reference": str(primary_window["reference"]),
        "comparison_window_center": str(primary_window["center"]),
        "comparison_alignment_mode": str(primary_window.get("alignment_mode", _band_payload_alignment_mode(dft))),
        "comparison_window_lower_ev": float(primary_window["lower_ev"]),
        "comparison_window_upper_ev": float(primary_window["upper_ev"]),
        "compared_points_all": all_compared_points,
        "absolute_error_sum_all": float(np.sum(all_abs_error, dtype=np.float64)),
        "absolute_error_squared_sum_all": float(
            np.sum(np.square(all_abs_error, dtype=np.float64), dtype=np.float64)
        ),
        "absolute_error_mae_all": float(np.mean(all_abs_error)),
        "absolute_error_rmse_all": float(np.sqrt(np.mean(np.square(all_abs_error)))),
        "absolute_error_max_all": float(np.max(all_abs_error)),
        "signed_error_mean_all": float(np.mean(all_signed_error)),
        "absolute_error_sum": float(np.sum(abs_error, dtype=np.float64)),
        "absolute_error_squared_sum": float(np.sum(np.square(abs_error, dtype=np.float64), dtype=np.float64)),
        "absolute_error_mae": float(np.mean(abs_error)),
        "absolute_error_rmse": float(np.sqrt(np.mean(np.square(abs_error)))),
        "absolute_error_max": float(np.max(abs_error)),
        "signed_error_mean": float(np.mean(signed_error)),
        "predicted_band_gap": pred_gap,
        "dft_band_gap": dft_gap,
        "predicted_band_gap_source": str(pred.get("band_gap_source", "path")),
        "dft_band_gap_source": str(dft.get("band_gap_source", "path")),
        "predicted_path_band_gap": _finite_float_or_none(pred.get("path_band_gap")),
        "dft_path_band_gap": _finite_float_or_none(dft.get("path_band_gap")),
        "predicted_refined_band_gap": _finite_float_or_none(pred.get("refined_band_gap")),
        "dft_refined_band_gap": _finite_float_or_none(dft.get("refined_band_gap")),
        "predicted_sampled_band_gap": _finite_float_or_none(pred.get("sampled_band_gap")),
        "dft_sampled_band_gap": _finite_float_or_none(dft.get("sampled_band_gap")),
        "predicted_electronic_type": str(pred.get("electronic_type", "unknown")),
        "dft_electronic_type": str(dft.get("electronic_type", "unknown")),
        "band_gap_absolute_error": gap_error,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "dft_band_comparison.json"
    dump_json(json_path, metrics)
    return {"metrics": metrics, "json_path": json_path}


def _compare_with_dft_berry_curvature(
    *,
    predicted_berry_dir: Path,
    dft_berry_dir: Path,
    out_dir: Path,
    slice_kz: float = 0.0,
    decimals: int = 8,
    dft_classification: Mapping[str, Any] | None = None,
    predicted_classification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare Berry-curvature outputs on the shared ``kz = 0`` slice."""
    pred = _load_berry_mp_slice_payload(predicted_berry_dir, slice_kz=slice_kz, decimals=decimals)
    dft = _load_berry_mp_slice_payload(dft_berry_dir, slice_kz=slice_kz, decimals=decimals)

    if pred["grid_shape"] != dft["grid_shape"]:
        raise ValueError(f"Berry grid shape mismatch: {pred['grid_shape']} vs {dft['grid_shape']}")
    if not np.allclose(pred["kpt"], dft["kpt"], rtol=1.0e-8, atol=1.0e-8):
        raise ValueError("Berry k-point grids do not match between HamNext and DFT outputs")
    if not np.allclose(pred["kx"], dft["kx"], rtol=0.0, atol=1.0e-8):
        raise ValueError("Berry kx grid mismatch between HamNext and DFT outputs")
    if not np.allclose(pred["ky"], dft["ky"], rtol=0.0, atol=1.0e-8):
        raise ValueError("Berry ky grid mismatch between HamNext and DFT outputs")
    if not np.isclose(float(pred["slice_value"]), float(dft["slice_value"]), rtol=0.0, atol=1.0e-8):
        raise ValueError("Berry kz slice mismatch between HamNext and DFT outputs")

    pred_plane = np.asarray(pred["omega_z"], dtype=np.float32)
    dft_plane = np.asarray(dft["omega_z"], dtype=np.float32)
    diff = pred_plane - dft_plane
    abs_error = np.abs(diff).astype(np.float32, copy=False)

    flat_pred = pred_plane.reshape(-1).astype(np.float64, copy=False)
    flat_dft = dft_plane.reshape(-1).astype(np.float64, copy=False)
    flat_abs = abs_error.reshape(-1).astype(np.float64, copy=False)
    flat_diff = diff.reshape(-1).astype(np.float64, copy=False)

    correlation: float | None = None
    if flat_pred.size >= 2 and np.std(flat_pred) > 0.0 and np.std(flat_dft) > 0.0:
        corr_value = np.corrcoef(flat_pred, flat_dft)[0, 1]
        if np.isfinite(corr_value):
            correlation = float(corr_value)

    metrics = {
        "enabled": True,
        "component": "Omega_z",
        "slice_axis": "kz",
        "slice_value": float(pred["slice_value"]),
        "grid_shape": [int(x) for x in pred["grid_shape"]],
        "slice_shape": [int(pred_plane.shape[1]), int(pred_plane.shape[0])],
        "compared_points": int(flat_abs.size),
        "absolute_error_sum": float(np.sum(flat_abs, dtype=np.float64)),
        "absolute_error_squared_sum": float(np.sum(np.square(flat_abs), dtype=np.float64)),
        "absolute_error_mae": float(np.mean(flat_abs)),
        "absolute_error_rmse": float(np.sqrt(np.mean(np.square(flat_abs)))),
        "absolute_error_max": float(np.max(flat_abs)),
        "signed_error_mean": float(np.mean(flat_diff)),
        "predicted_abs_max": float(np.max(np.abs(flat_pred))),
        "dft_abs_max": float(np.max(np.abs(flat_dft))),
        "correlation": correlation,
    }
    metrics.update(
        _berry_refined_classification_metrics(
            dft_classification=dft_classification,
            predicted_classification=predicted_classification,
        )
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "berry_curvature_comparison.npz"
    json_path = out_dir / "berry_curvature_comparison.json"
    heatmap_path = out_dir / "berry_curvature_heatmaps.png"
    np.savez(
        npz_path,
        kpt=pred["kpt"].astype(np.float32),
        kx=pred["kx"].astype(np.float32),
        ky=pred["ky"].astype(np.float32),
        dft_omega_z=dft_plane.astype(np.float32),
        predicted_omega_z=pred_plane.astype(np.float32),
        difference=diff.astype(np.float32),
        slice_value=np.asarray([float(pred["slice_value"])], dtype=np.float32),
        grid_shape=np.asarray(pred["grid_shape"], dtype=np.int64),
    )
    dump_json(json_path, metrics)
    _write_berry_curvature_heatmap_plot(
        dft_omega_z=dft_plane,
        predicted_omega_z=pred_plane,
        kx=np.asarray(pred["kx"], dtype=np.float64),
        ky=np.asarray(pred["ky"], dtype=np.float64),
        slice_value=float(pred["slice_value"]),
        out_path=heatmap_path,
    )
    return {
        "metrics": metrics,
        "npz_path": npz_path,
        "json_path": json_path,
        "heatmap_path": heatmap_path,
    }


def _berry_refined_classification_metrics(
    *,
    dft_classification: Mapping[str, Any] | None,
    predicted_classification: Mapping[str, Any] | None,
) -> dict[str, Any]:
    dft = dict(dft_classification or {}) if isinstance(dft_classification, Mapping) else {}
    predicted = (
        dict(predicted_classification or {})
        if isinstance(predicted_classification, Mapping)
        else {}
    )
    if not dft and not predicted:
        return {}

    dft_type = _normal_electronic_type(dft.get("electronic_type"))
    predicted_type = _normal_electronic_type(predicted.get("electronic_type"))
    dft_known = dft_type not in {"", "unknown"}
    predicted_known = predicted_type not in {"", "unknown"}
    out: dict[str, Any] = {
        "classification_basis": "hamkit_effective_mass_refined",
        "dft_electronic_type": dft_type or "unknown",
        "reference_electronic_type": dft_type or "unknown",
        "predicted_electronic_type": predicted_type or "unknown",
        "type_mismatch": bool(dft_known and predicted_known and dft_type != predicted_type),
    }
    for prefix, payload in (("dft", dft), ("predicted", predicted)):
        out[f"{prefix}_classification_status"] = str(payload.get("status", "") or "")
        source = payload.get("classification_attempt_source")
        if source not in (None, ""):
            out[f"{prefix}_classification_source"] = str(source)
        out[f"{prefix}_band_gap_eV"] = _finite_float_or_none(payload.get("band_gap_eV"))
        out[f"{prefix}_sampled_band_gap_eV"] = _finite_float_or_none(payload.get("sampled_band_gap_eV"))
        out[f"{prefix}_refined_band_gap_eV"] = _finite_float_or_none(payload.get("refined_band_gap_eV"))
        gap_source = str(payload.get("band_gap_source", "") or "")
        if gap_source:
            out[f"{prefix}_band_gap_source"] = gap_source
    return out


def _normal_electronic_type(value: Any) -> str:
    return str(value or "").strip().lower()


def _compare_with_dft_dos(
    *,
    predicted_pdos_dir: Path,
    dft_pdos_dir: Path,
    out_dir: Path,
    predicted_fermi_energy: float | None = None,
    dft_fermi_energy: float | None = None,
    dft_classification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare total DOS on a frontier-window energy axis relative to each calculation's Fermi level."""
    pred_energy, pred_dos = _load_tdos_arrays(predicted_pdos_dir)
    dft_energy, dft_dos = _load_tdos_arrays(dft_pdos_dir)
    pred_fermi = 0.0 if predicted_fermi_energy is None else float(predicted_fermi_energy)
    dft_fermi = 0.0 if dft_fermi_energy is None else float(dft_fermi_energy)
    pred_energy_rel = pred_energy - pred_fermi
    dft_energy_rel = dft_energy - dft_fermi

    lower = max(float(np.min(pred_energy_rel)), float(np.min(dft_energy_rel)))
    upper = min(float(np.max(pred_energy_rel)), float(np.max(dft_energy_rel)))
    window_metadata = _dos_window_metadata_from_classification(
        dft_classification,
        dft_fermi_energy=dft_fermi,
    )
    if window_metadata is not None:
        lower = max(lower, float(window_metadata["lower_eV"]))
        upper = min(upper, float(window_metadata["upper_eV"]))
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("DOS comparison requires overlapping energy windows")

    grid_mask = (pred_energy_rel >= lower) & (pred_energy_rel <= upper)
    energy_grid = pred_energy_rel[grid_mask]
    pred_values = pred_dos[grid_mask]
    finite_mask = np.isfinite(energy_grid) & np.isfinite(pred_values)
    energy_grid = energy_grid[finite_mask]
    pred_values = pred_values[finite_mask]
    if energy_grid.size < 2:
        raise ValueError("DOS comparison requires at least two shared energy points")

    dft_interp = np.interp(energy_grid, dft_energy_rel, dft_dos)
    diff = pred_values - dft_interp
    abs_error = np.abs(diff)
    integrated_pred = _trapz_float(pred_values, energy_grid)
    integrated_dft = _trapz_float(dft_interp, energy_grid)
    normalized_mae = None
    if integrated_pred > 0.0 and integrated_dft > 0.0:
        normalized_mae = float(np.mean(np.abs(pred_values / integrated_pred - dft_interp / integrated_dft)))

    pred_fermi_dos = _interp_at_zero(energy_grid, pred_values)
    dft_fermi_dos = _interp_at_zero(energy_grid, dft_interp)
    fermi_dos_error = None
    if pred_fermi_dos is not None and dft_fermi_dos is not None:
        fermi_dos_error = float(abs(pred_fermi_dos - dft_fermi_dos))
    shape_similarity = _spectral_shape_cosine_similarity(pred_values, dft_interp)

    metrics: dict[str, Any] = {
        "enabled": True,
        "valid": True,
        "status": "compared",
        "points": int(energy_grid.size),
        "energy_alignment": "relative_to_own_fermi",
        "energy_unit": "eV",
        "dos_unit": "states/eV/cell",
        "normalized_dos_mae_unit": "1/eV",
        "energy_window_lower_eV": float(lower),
        "energy_window_upper_eV": float(upper),
        "predicted_fermi_energy_eV": None if predicted_fermi_energy is None else float(predicted_fermi_energy),
        "dft_fermi_energy_eV": None if dft_fermi_energy is None else float(dft_fermi_energy),
        "dos_absolute_error_sum": float(np.sum(abs_error, dtype=np.float64)),
        "dos_absolute_error_squared_sum": float(np.sum(np.square(abs_error), dtype=np.float64)),
        "dos_mae": float(np.mean(abs_error)),
        "dos_rmse": float(np.sqrt(np.mean(np.square(abs_error)))),
        "dos_max_abs_error": float(np.max(abs_error)),
        "dos_signed_error_mean": float(np.mean(diff)),
        "normalized_dos_mae": normalized_mae,
        "spectral_shape_similarity": shape_similarity,
        "spectral_shape_similarity_method": "cosine",
        "fermi_dos_predicted": pred_fermi_dos,
        "fermi_dos_dft": dft_fermi_dos,
        "fermi_dos_absolute_error": fermi_dos_error,
    }
    if window_metadata is not None:
        metrics.update(
            {
                "dos_window_policy": window_metadata["policy"],
                "dos_window_margin_eV": window_metadata["margin_eV"],
                "dos_window_requested_lower_eV": window_metadata["lower_eV"],
                "dos_window_requested_upper_eV": window_metadata["upper_eV"],
                "dos_window_reference": window_metadata["reference"],
                "dos_window_vbm_relative_eV": window_metadata.get("vbm_relative_eV"),
                "dos_window_cbm_relative_eV": window_metadata.get("cbm_relative_eV"),
            }
        )
    if dft_classification:
        metrics["dft_classification"] = dict(dft_classification)

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "dos_comparison.npz"
    json_path = out_dir / "dos_comparison.json"
    np.savez(
        npz_path,
        energy_eV=energy_grid.astype(np.float64),
        predicted_tdos=pred_values.astype(np.float64),
        dft_tdos=dft_interp.astype(np.float64),
        difference=diff.astype(np.float64),
        tdos_unit=np.asarray("states/eV/cell"),
    )
    dump_json(json_path, metrics)
    result = {"metrics": metrics, "npz_path": npz_path, "json_path": json_path}
    plot_path = out_dir / "dos_comparison.png"
    try:
        _write_dos_comparison_plot(
            energy_eV=energy_grid,
            predicted_tdos=pred_values,
            dft_tdos=dft_interp,
            out_path=plot_path,
            metrics=metrics,
        )
    except Exception as exc:
        result["plot_error"] = str(exc)
    else:
        result["plot_path"] = plot_path
    return result


def _compare_with_dft_absorption(
    *,
    predicted_optical_dir: Path,
    dft_optical_dir: Path,
    out_dir: Path,
    dft_classification: Mapping[str, Any] | None = None,
    predicted_classification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare absorption spectra derived from HamKit dielectric-function outputs."""
    skip_metrics = _absorption_skip_metrics_if_needed(
        dft_classification=dft_classification,
        predicted_classification=predicted_classification,
    )
    if skip_metrics is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "absorption_comparison.json"
        dump_json(json_path, skip_metrics)
        return {"metrics": skip_metrics, "npz_path": None, "json_path": json_path}

    pred = _load_absorption_payload(predicted_optical_dir)
    dft = _load_absorption_payload(dft_optical_dir)
    pred_omega = np.asarray(pred["omega_eV"], dtype=np.float64)
    dft_omega = np.asarray(dft["omega_eV"], dtype=np.float64)
    lower = max(float(np.min(pred_omega)), float(np.min(dft_omega)))
    upper = min(float(np.max(pred_omega)), float(np.max(dft_omega)))
    window_metadata = _absorption_window_metadata_from_classification(dft_classification)
    if window_metadata is not None:
        lower = max(lower, float(window_metadata["lower_eV"]))
        upper = min(upper, float(window_metadata["upper_eV"]))
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("absorption comparison requires overlapping omega windows")

    grid_mask = (pred_omega >= lower) & (pred_omega <= upper)
    omega_grid = pred_omega[grid_mask]
    if omega_grid.size < 2:
        raise ValueError("absorption comparison requires at least two shared omega points")

    directions = ("xx", "yy", "zz")
    pred_abs = np.asarray([pred["absorption_cm_inv"][key][grid_mask] for key in directions], dtype=np.float64)
    dft_abs = np.asarray(
        [np.interp(omega_grid, dft_omega, dft["absorption_cm_inv"][key]) for key in directions],
        dtype=np.float64,
    )
    diff = pred_abs - dft_abs
    abs_error = np.abs(diff)
    flat_abs = abs_error.reshape(-1)
    flat_diff = diff.reshape(-1)
    flat_dft_abs = np.abs(dft_abs).reshape(-1)
    flat_pred_abs = np.abs(pred_abs).reshape(-1)
    dft_abs_mean = float(np.mean(flat_dft_abs))
    pred_abs_mean = float(np.mean(flat_pred_abs))
    absorption_mae = float(np.mean(flat_abs))
    normalized_absorption_mae = (
        float(absorption_mae / dft_abs_mean)
        if np.isfinite(dft_abs_mean) and dft_abs_mean > 1.0e-12
        else None
    )
    shape_similarity = _spectral_shape_cosine_similarity(pred_abs, dft_abs)

    metrics: dict[str, Any] = {
        "enabled": True,
        "valid": True,
        "status": "compared",
        "omega_points": int(omega_grid.size),
        "directions": list(directions),
        "omega_window_lower_eV": float(lower),
        "omega_window_upper_eV": float(upper),
        "absorption_absolute_error_sum_cm_inv": float(np.sum(flat_abs, dtype=np.float64)),
        "absorption_absolute_error_squared_sum_cm_inv": float(np.sum(np.square(flat_abs), dtype=np.float64)),
        "absorption_mae_cm_inv": absorption_mae,
        "absorption_rmse_cm_inv": float(np.sqrt(np.mean(np.square(flat_abs)))),
        "absorption_max_abs_error_cm_inv": float(np.max(flat_abs)),
        "absorption_signed_error_mean_cm_inv": float(np.mean(flat_diff)),
        "dft_absorption_mean_abs_cm_inv": dft_abs_mean,
        "predicted_absorption_mean_abs_cm_inv": pred_abs_mean,
        "normalized_absorption_mae": normalized_absorption_mae,
        "normalized_absorption_mae_unit": "dimensionless",
        "spectral_shape_similarity": shape_similarity,
        "spectral_shape_similarity_method": "cosine",
    }
    if window_metadata is not None:
        metrics.update(
            {
                "absorption_window_policy": window_metadata["policy"],
                "absorption_window_gap_eV": window_metadata["gap_eV"],
                "absorption_window_gap_source": window_metadata["gap_source"],
                "absorption_window_margin_eV": window_metadata["margin_eV"],
                "absorption_window_requested_lower_eV": window_metadata["lower_eV"],
                "absorption_window_requested_upper_eV": window_metadata["upper_eV"],
            }
        )
    if dft_classification:
        metrics["dft_classification"] = dict(dft_classification)
        metrics["dft_electronic_type"] = _classification_electronic_type(dft_classification)
    if predicted_classification:
        metrics["predicted_classification"] = dict(predicted_classification)
        metrics["predicted_electronic_type"] = _classification_electronic_type(predicted_classification)
    for index, direction in enumerate(directions):
        direction_abs = abs_error[index]
        direction_diff = diff[index]
        metrics[f"absorption_mae_cm_inv_{direction}"] = float(np.mean(direction_abs))
        metrics[f"absorption_rmse_cm_inv_{direction}"] = float(np.sqrt(np.mean(np.square(direction_abs))))
        metrics[f"absorption_max_abs_error_cm_inv_{direction}"] = float(np.max(direction_abs))
        metrics[f"absorption_signed_error_mean_cm_inv_{direction}"] = float(np.mean(direction_diff))
        pred_peak_idx = int(np.argmax(pred_abs[index]))
        dft_peak_idx = int(np.argmax(dft_abs[index]))
        pred_peak_value = float(pred_abs[index, pred_peak_idx])
        dft_peak_value = float(dft_abs[index, dft_peak_idx])
        metrics[f"peak_energy_predicted_eV_{direction}"] = float(omega_grid[pred_peak_idx])
        metrics[f"peak_energy_dft_eV_{direction}"] = float(omega_grid[dft_peak_idx])
        metrics[f"peak_energy_absolute_error_eV_{direction}"] = float(
            abs(omega_grid[pred_peak_idx] - omega_grid[dft_peak_idx])
        )
        metrics[f"peak_absorption_predicted_cm_inv_{direction}"] = pred_peak_value
        metrics[f"peak_absorption_dft_cm_inv_{direction}"] = dft_peak_value
        metrics[f"peak_absorption_absolute_error_cm_inv_{direction}"] = float(abs(pred_peak_value - dft_peak_value))
        metrics[f"peak_absorption_relative_error_{direction}"] = (
            float(abs(pred_peak_value - dft_peak_value) / abs(dft_peak_value))
            if abs(dft_peak_value) > 1.0e-12
            else None
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "absorption_comparison.npz"
    json_path = out_dir / "absorption_comparison.json"
    np.savez(
        npz_path,
        omega_eV=omega_grid.astype(np.float64),
        directions=np.asarray(directions),
        predicted_absorption_cm_inv=pred_abs.astype(np.float64),
        dft_absorption_cm_inv=dft_abs.astype(np.float64),
        difference_cm_inv=diff.astype(np.float64),
    )
    dump_json(json_path, metrics)
    result = {"metrics": metrics, "npz_path": npz_path, "json_path": json_path}
    plot_path = out_dir / "absorption_comparison.png"
    try:
        _write_absorption_comparison_plot(
            omega_eV=omega_grid,
            directions=directions,
            predicted_absorption_cm_inv=pred_abs,
            dft_absorption_cm_inv=dft_abs,
            out_path=plot_path,
            metrics=metrics,
        )
    except Exception as exc:
        result["plot_error"] = str(exc)
    else:
        result["plot_path"] = plot_path
    return result


def _write_dos_comparison_plot(
    *,
    energy_eV: np.ndarray,
    predicted_tdos: np.ndarray,
    dft_tdos: np.ndarray,
    out_path: Path,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Write an overlay plot comparing predicted and DFT total DOS."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("matplotlib is required to generate DOS comparison plots") from exc

    energy = np.asarray(energy_eV, dtype=np.float64).reshape(-1)
    pred = np.asarray(predicted_tdos, dtype=np.float64).reshape(-1)
    dft = np.asarray(dft_tdos, dtype=np.float64).reshape(-1)
    if energy.shape != pred.shape or energy.shape != dft.shape:
        raise ValueError("DOS plot arrays must have matching 1D shapes")
    finite = np.isfinite(energy) & np.isfinite(pred) & np.isfinite(dft)
    if np.count_nonzero(finite) < 2:
        raise ValueError("DOS comparison plot requires at least two finite points")
    energy = energy[finite]
    pred = pred[finite]
    dft = dft[finite]

    metric_payload = dict(metrics or {})
    title = "DOS Comparison"
    mae = _finite_float_or_none(metric_payload.get("dos_mae"))
    rmse = _finite_float_or_none(metric_payload.get("dos_rmse"))
    if mae is not None and rmse is not None:
        title = f"{title} (MAE={mae:.4g}, RMSE={rmse:.4g})"

    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    ax.plot(energy, dft, color="black", linewidth=1.5, label="DFT")
    ax.plot(energy, pred, color="#1f77b4", linewidth=1.3, label="HamNext")
    ax.axvline(0.0, color="grey", linewidth=0.9, linestyle="--", alpha=0.75)
    ax.fill_between(energy, pred, dft, color="#1f77b4", alpha=0.14, linewidth=0.0)
    ax.set_xlabel("E - E_F (eV)")
    ax.set_ylabel("TDOS (states/eV/cell)")
    ax.set_title(title)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.45)
    ax.legend(loc="best", frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _write_absorption_comparison_plot(
    *,
    omega_eV: np.ndarray,
    directions: Sequence[str],
    predicted_absorption_cm_inv: np.ndarray,
    dft_absorption_cm_inv: np.ndarray,
    out_path: Path,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Write xx/yy/zz absorption-spectrum comparison panels."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("matplotlib is required to generate absorption comparison plots") from exc

    omega = np.asarray(omega_eV, dtype=np.float64).reshape(-1)
    pred = np.asarray(predicted_absorption_cm_inv, dtype=np.float64)
    dft = np.asarray(dft_absorption_cm_inv, dtype=np.float64)
    direction_labels = [str(item) for item in directions]
    if pred.shape != dft.shape or pred.ndim != 2:
        raise ValueError("absorption plot arrays must be matching 2D arrays")
    if pred.shape[0] != len(direction_labels) or pred.shape[1] != omega.size:
        raise ValueError("absorption plot directions/omega dimensions do not match")
    if omega.size < 2:
        raise ValueError("absorption comparison plot requires at least two omega points")

    metric_payload = dict(metrics or {})
    title = "Absorption Spectrum Comparison"
    mae = _finite_float_or_none(metric_payload.get("absorption_mae_cm_inv"))
    rmse = _finite_float_or_none(metric_payload.get("absorption_rmse_cm_inv"))
    if mae is not None and rmse is not None:
        title = f"{title} (MAE={mae:.4g} cm^-1, RMSE={rmse:.4g} cm^-1)"

    fig, axes = plt.subplots(
        len(direction_labels),
        1,
        figsize=(7.2, max(3.0, 2.45 * len(direction_labels))),
        sharex=True,
        constrained_layout=True,
    )
    axes_arr = np.atleast_1d(axes)
    for index, (ax, direction) in enumerate(zip(axes_arr, direction_labels)):
        finite = np.isfinite(omega) & np.isfinite(pred[index]) & np.isfinite(dft[index])
        if np.count_nonzero(finite) < 2:
            ax.set_title(f"{direction}: insufficient finite points")
            ax.set_axis_off()
            continue
        x = omega[finite]
        pred_y = pred[index, finite]
        dft_y = dft[index, finite]
        ax.plot(x, dft_y, color="black", linewidth=1.35, label="DFT")
        ax.plot(x, pred_y, color="#d62728", linewidth=1.2, label="HamNext")
        ax.fill_between(x, pred_y, dft_y, color="#d62728", alpha=0.12, linewidth=0.0)
        ax.set_ylabel(f"{direction}\ncm^-1")
        ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.45)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
        if index == 0:
            ax.set_title(title)
            ax.legend(loc="best", frameon=False)
    axes_arr[-1].set_xlabel("Photon energy omega (eV)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _absorption_skip_metrics_if_needed(
    *,
    dft_classification: Mapping[str, Any] | None = None,
    predicted_classification: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return skip metrics unless both DFT and prediction are classified as non-metal."""
    if _is_nonmetal_classification(dft_classification) and _is_nonmetal_classification(predicted_classification):
        return None
    return _absorption_skip_metrics(
        dft_classification=dft_classification,
        predicted_classification=predicted_classification,
    )


def _absorption_skip_metrics(
    *,
    dft_classification: Mapping[str, Any] | None = None,
    predicted_classification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Metric payload used when optical absorption is intentionally skipped."""
    dft_payload = dict(dft_classification or {})
    predicted_payload = dict(predicted_classification or {})
    dft_type = _classification_electronic_type(dft_classification)
    predicted_type = _classification_electronic_type(predicted_classification)
    dft_known = bool(dft_type and dft_type != "unknown")
    predicted_known = bool(predicted_type and predicted_type != "unknown")
    mismatch = bool(dft_known and predicted_known and dft_type != predicted_type)
    if mismatch:
        status = "electronic_type_mismatch_skipped"
    elif dft_type == "metal" or predicted_type == "metal":
        status = "metallic_skipped"
    else:
        status = "classification_unavailable_skipped"
    metrics: dict[str, Any] = {
        "enabled": False,
        "valid": False,
        "status": status,
        "skip_reason": "absorption_requires_both_dft_and_prediction_nonmetal",
        "dft_electronic_type": dft_type,
        "predicted_electronic_type": predicted_type,
        "electronic_type_mismatch": mismatch,
    }
    if dft_payload:
        metrics["dft_classification"] = dft_payload
        dft_gap = _finite_float_or_none(dft_payload.get("band_gap_eV"))
        if dft_gap is not None:
            metrics["dft_band_gap_eV"] = dft_gap
    if predicted_payload:
        metrics["predicted_classification"] = predicted_payload
        predicted_gap = _finite_float_or_none(predicted_payload.get("band_gap_eV"))
        if predicted_gap is not None:
            metrics["predicted_band_gap_eV"] = predicted_gap
    return metrics


def _absorption_window_metadata_from_classification(
    dft_classification: Mapping[str, Any] | None,
    *,
    margin_eV: float = ABSORPTION_WINDOW_MARGIN_EV,
) -> dict[str, Any] | None:
    """Return the benchmark optical window derived from the DFT refined gap."""
    if not isinstance(dft_classification, Mapping):
        return None

    gap = _finite_float_or_none(dft_classification.get("band_gap_eV"))
    gap_source = str(dft_classification.get("band_gap_source", "") or "").strip()
    if gap is None:
        for key, source in (
            ("refined_band_gap_eV", "refined"),
            ("sampled_band_gap_eV", "sampled"),
            ("dft_band_gap_eV", "dft_band"),
        ):
            gap = _finite_float_or_none(dft_classification.get(key))
            if gap is not None:
                gap_source = source
                break
    if gap is None or gap < 0.0:
        return None

    margin = _finite_float_or_none(margin_eV)
    if margin is None or margin < 0.0:
        return None
    upper = float(gap + margin)
    if not np.isfinite(upper) or upper <= 0.0:
        return None

    return {
        "policy": ABSORPTION_WINDOW_POLICY,
        "gap_eV": float(gap),
        "gap_source": gap_source or "band_gap_eV",
        "margin_eV": float(margin),
        "lower_eV": 0.0,
        "upper_eV": upper,
    }


def _dos_window_metadata_from_classification(
    dft_classification: Mapping[str, Any] | None,
    *,
    dft_fermi_energy: float | None,
    margin_eV: float = DOS_FRONTIER_WINDOW_MARGIN_EV,
) -> dict[str, Any] | None:
    """Return the DOS comparison window around the DFT frontier band edges."""
    margin = _finite_float_or_none(margin_eV)
    if margin is None or margin < 0.0:
        return None
    fermi = _finite_float_or_none(dft_fermi_energy)
    if isinstance(dft_classification, Mapping):
        classification_fermi = _finite_float_or_none(dft_classification.get("fermi_energy_eV"))
        if classification_fermi is not None:
            fermi = classification_fermi
        vbm = _classification_edge_energy(dft_classification, "vbm")
        cbm = _classification_edge_energy(dft_classification, "cbm")
        if fermi is not None and vbm is not None and cbm is not None:
            vbm_rel = float(vbm - fermi)
            cbm_rel = float(cbm - fermi)
            lower = min(vbm_rel, cbm_rel) - float(margin)
            upper = max(vbm_rel, cbm_rel) + float(margin)
            if np.isfinite(lower) and np.isfinite(upper) and upper > lower:
                return {
                    "policy": DOS_FRONTIER_WINDOW_POLICY,
                    "reference": "dft_refined_band_edges",
                    "margin_eV": float(margin),
                    "lower_eV": float(lower),
                    "upper_eV": float(upper),
                    "vbm_relative_eV": float(vbm_rel),
                    "cbm_relative_eV": float(cbm_rel),
                }

    if fermi is not None:
        return {
            "policy": DOS_FERMI_WINDOW_FALLBACK_POLICY,
            "reference": "dft_fermi_fallback",
            "margin_eV": float(margin),
            "lower_eV": -float(margin),
            "upper_eV": float(margin),
            "vbm_relative_eV": None,
            "cbm_relative_eV": None,
        }
    return None


def _spectral_shape_cosine_similarity(predicted: Any, reference: Any) -> float | None:
    pred = np.asarray(predicted, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    if pred.shape != ref.shape:
        return None
    mask = np.isfinite(pred) & np.isfinite(ref)
    pred = pred[mask]
    ref = ref[mask]
    if pred.size < 2:
        return None
    pred_norm = float(np.linalg.norm(pred))
    ref_norm = float(np.linalg.norm(ref))
    denom = pred_norm * ref_norm
    if not np.isfinite(denom) or denom <= 1.0e-30:
        return None
    value = float(np.dot(pred, ref) / denom)
    if not np.isfinite(value):
        return None
    return max(-1.0, min(1.0, value))


def _is_nonmetal_classification(classification: Mapping[str, Any] | None) -> bool:
    electronic_type = _classification_electronic_type(classification)
    return electronic_type in {"semiconductor", "insulator", "nonmetal", "non_metal", "gapped"}


def _classification_electronic_type(classification: Mapping[str, Any] | None) -> str:
    if not isinstance(classification, Mapping):
        return "unknown"
    text = str(classification.get("electronic_type", "")).strip().lower()
    return text or "unknown"


def _classification_edge_energy(classification: Mapping[str, Any], edge: str) -> float | None:
    edge_norm = str(edge).strip().lower()
    keys = (
        f"{edge_norm}_refined_band_energy_eV",
        f"{edge_norm}_band_energy_eV",
        f"{edge_norm}_energy_eV",
        f"{edge_norm}_eV",
    )
    for key in keys:
        value = _finite_float_or_none(classification.get(key))
        if value is not None:
            return value
    nested = classification.get(edge_norm)
    if isinstance(nested, Mapping):
        for key in ("refined_band_energy_eV", "band_energy_eV", "energy_eV"):
            value = _finite_float_or_none(nested.get(key))
            if value is not None:
                return value
    return None


def _band_classification_context(classification: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(classification, Mapping):
        return None
    electronic_type = _classification_electronic_type(classification)
    sampled_gap = _finite_float_or_none(
        classification.get("sampled_band_gap_eV", classification.get("band_gap_eV"))
    )
    refined_gap = _finite_float_or_none(classification.get("refined_band_gap_eV"))
    preferred_gap = refined_gap if refined_gap is not None else _finite_float_or_none(classification.get("band_gap_eV"))
    if preferred_gap is None:
        preferred_gap = sampled_gap
    gap_source = "refined" if refined_gap is not None else ("sampled" if sampled_gap is not None else "missing")
    return {
        "electronic_type": electronic_type,
        "band_gap": preferred_gap,
        "band_gap_source": gap_source,
        "sampled_band_gap": sampled_gap,
        "refined_band_gap": refined_gap,
        "fermi_energy": _finite_float_or_none(classification.get("fermi_energy_eV")),
        "vbm": _classification_edge_energy(classification, "vbm"),
        "cbm": _classification_edge_energy(classification, "cbm"),
        "classification_basis": str(classification.get("classification_basis", "") or ""),
        "classification_attempt_source": str(classification.get("classification_attempt_source", "") or ""),
    }


def _band_alignment_from_classification(
    context: Mapping[str, Any],
    *,
    fallback_fermi_energy: float,
) -> dict[str, Any] | None:
    electronic_type = str(context.get("electronic_type", "")).strip().lower()
    if electronic_type in {"semiconductor", "insulator", "nonmetal", "non_metal", "gapped"}:
        vbm = _finite_float_or_none(context.get("vbm"))
        cbm = _finite_float_or_none(context.get("cbm"))
        if vbm is None or cbm is None:
            return None
        midgap = 0.5 * (float(vbm) + float(cbm))
        return {
            "mode": "midgap",
            "energy": float(midgap),
            "center": "midgap",
            "source": "refined_classification",
            "vbm": float(vbm),
            "cbm": float(cbm),
        }
    if electronic_type == "metal":
        fermi = _finite_float_or_none(context.get("fermi_energy"))
        return {
            "mode": "fermi",
            "energy": float(fermi if fermi is not None else fallback_fermi_energy),
            "center": "fermi_energy",
            "source": "refined_classification",
        }
    return None


def _compare_with_dft_polarization(
    *,
    predicted_polarization_dir: Path,
    dft_polarization_dir: Path,
    out_dir: Path,
    dft_classification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare Berry-phase polarization with nearest-image wrapping by the DFT quantum."""
    pred = _load_polarization_payload(predicted_polarization_dir)
    dft = _load_polarization_payload(dft_polarization_dir)
    pred_vector = np.asarray(pred["polarization_C_m2"], dtype=np.float64)
    dft_vector = np.asarray(dft["polarization_C_m2"], dtype=np.float64)
    modulus = np.asarray(dft["modulus_C_m2"], dtype=np.float64)
    delta = pred_vector - dft_vector
    wrapped_delta = delta.copy()
    for index, mod_value in enumerate(modulus):
        if np.isfinite(mod_value) and abs(mod_value) > 1.0e-12:
            wrapped_delta[index] -= np.rint(wrapped_delta[index] / mod_value) * mod_value
    abs_error = np.abs(wrapped_delta)
    valid = bool(np.all(np.isfinite(abs_error)))
    status = "compared" if valid else "nonfinite"

    classification = dict(dft_classification or {})
    if str(classification.get("electronic_type", "")).strip().lower() == "metal":
        valid = False
        status = "metallic_not_applicable"

    metrics: dict[str, Any] = {
        "enabled": True,
        "valid": bool(valid),
        "status": status,
        "polarization_predicted_C_m2": [float(item) for item in pred_vector.tolist()],
        "polarization_dft_C_m2": [float(item) for item in dft_vector.tolist()],
        "polarization_modulus_C_m2": [float(item) for item in modulus.tolist()],
        "polarization_delta_raw_C_m2": [float(item) for item in delta.tolist()],
        "polarization_delta_wrapped_C_m2": [float(item) for item in wrapped_delta.tolist()],
        "polarization_abs_error_C_m2_a": float(abs_error[0]),
        "polarization_abs_error_C_m2_b": float(abs_error[1]),
        "polarization_abs_error_C_m2_c": float(abs_error[2]),
        "polarization_vector_error_norm_C_m2": float(np.linalg.norm(wrapped_delta)),
        "ionic_phase_predicted": pred.get("ionic_phase"),
        "ionic_phase_dft": dft.get("ionic_phase"),
        "electronic_phase_predicted": pred.get("electronic_phase"),
        "electronic_phase_dft": dft.get("electronic_phase"),
    }
    if classification:
        metrics["dft_classification"] = classification
    if not valid:
        for key in (
            "polarization_abs_error_C_m2_a",
            "polarization_abs_error_C_m2_b",
            "polarization_abs_error_C_m2_c",
            "polarization_vector_error_norm_C_m2",
        ):
            metrics[key] = None

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "polarization_comparison.json"
    dump_json(json_path, metrics)
    return {"metrics": metrics, "json_path": json_path}


def _classify_band_output_electronic_type(
    band_dir: Path,
    *,
    gap_tolerance_ev: float = 1.0e-3,
) -> dict[str, Any]:
    """Classify one HamKit band output as semiconductor/insulator or metal."""
    try:
        payload = _load_band_plot_payload(Path(band_dir))
    except Exception as exc:
        return {
            "enabled": False,
            "electronic_type": "unknown",
            "status": "failed",
            "error": str(exc),
            "gap_tolerance_eV": float(gap_tolerance_ev),
        }
    gap = _finite_float_or_none(payload.get("band_gap"))
    if gap is None:
        return {
            "enabled": False,
            "electronic_type": "unknown",
            "status": "missing_band_gap",
            "gap_tolerance_eV": float(gap_tolerance_ev),
        }
    electronic_type = "semiconductor" if float(gap) > float(gap_tolerance_ev) else "metal"
    return {
        "enabled": True,
        "electronic_type": electronic_type,
        "status": "classified",
        "band_gap_eV": float(gap),
        "gap_tolerance_eV": float(gap_tolerance_ev),
        "fermi_energy_eV": _finite_float_or_none(payload.get("fermi_energy")),
        "vbm_eV": _finite_float_or_none(payload.get("vbm")),
        "cbm_eV": _finite_float_or_none(payload.get("cbm")),
        "alignment_mode": str(payload.get("alignment_mode", "fermi")),
    }


def _compare_effective_mass_outputs(
    *,
    predicted_classification: Mapping[str, Any],
    dft_classification: Mapping[str, Any],
    out_dir: Path,
    predicted_band_edge_dir: Path | None = None,
    dft_band_edge_dir: Path | None = None,
    predicted_transport_dir: Path | None = None,
    dft_transport_dir: Path | None = None,
    target_temperature_k: float = 300.0,
    target_mu_ev: float = 0.0,
) -> dict[str, Any]:
    """Compare DFT and predicted effective-mass outputs using DFT type as target."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reference_type = str(dft_classification.get("electronic_type", "unknown"))
    predicted_type = str(predicted_classification.get("electronic_type", "unknown"))
    metrics: dict[str, Any] = {
        "enabled": True,
        "reference_electronic_type": reference_type,
        "predicted_electronic_type": predicted_type,
        "reference_classification": dict(dft_classification),
        "predicted_classification": dict(predicted_classification),
        "type_mismatch": bool(reference_type != "unknown" and predicted_type != "unknown" and reference_type != predicted_type),
        "target_temperature_K": float(target_temperature_k),
        "target_mu_minus_ef_eV": float(target_mu_ev),
    }

    if reference_type == "semiconductor":
        metrics["metric_kind"] = "band_edge"
        if predicted_type == "unknown":
            metrics.update({"valid": False, "status": "predicted_type_unknown"})
        elif predicted_type != "semiconductor":
            metrics.update({"valid": False, "status": "type_mismatch"})
        elif predicted_band_edge_dir is None or dft_band_edge_dir is None:
            metrics.update({"valid": False, "status": "missing_band_edge_output"})
        else:
            metrics.update(
                _compare_band_edge_effective_mass(
                    predicted_dir=predicted_band_edge_dir,
                    dft_dir=dft_band_edge_dir,
                )
            )
    elif reference_type == "metal":
        metrics["metric_kind"] = "transport"
        if predicted_type == "unknown":
            metrics.update({"valid": False, "status": "predicted_type_unknown"})
        elif predicted_type != "metal":
            metrics.update({"valid": False, "status": "type_mismatch"})
        elif predicted_transport_dir is None or dft_transport_dir is None:
            metrics.update({"valid": False, "status": "missing_transport_output"})
        else:
            metrics.update(
                _compare_transport_effective_mass(
                    predicted_dir=predicted_transport_dir,
                    dft_dir=dft_transport_dir,
                    target_temperature_k=target_temperature_k,
                    target_mu_ev=target_mu_ev,
                )
            )
    else:
        metrics.update({"metric_kind": "unknown", "valid": False, "status": "reference_type_unknown"})

    json_path = out_dir / "effective_mass_comparison.json"
    dump_json(json_path, metrics)
    return {"metrics": metrics, "json_path": json_path}


def _compare_band_edge_effective_mass(*, predicted_dir: Path, dft_dir: Path) -> dict[str, Any]:
    pred = _load_effective_mass_json(predicted_dir)
    dft = _load_effective_mass_json(dft_dir)
    edge_results: dict[str, Any] = {}
    all_abs_errors: list[float] = []
    for edge in ("vbm", "cbm"):
        pred_edge = _carrier_mass_vector(pred, edge=edge)
        dft_edge = _carrier_mass_vector(dft, edge=edge)
        if pred_edge is None or dft_edge is None:
            edge_results[edge] = {"valid": False, "status": "missing_or_invalid_edge"}
            continue
        abs_error = np.abs(pred_edge - dft_edge)
        edge_results[edge] = {
            "valid": True,
            "status": "ok",
            "principal_mass_mae_me": float(np.mean(abs_error)),
            "principal_mass_rmse_me": float(np.sqrt(np.mean(np.square(abs_error)))),
            "principal_mass_max_abs_error_me": float(np.max(abs_error)),
            "predicted_principal_masses_me": pred_edge.tolist(),
            "dft_principal_masses_me": dft_edge.tolist(),
        }
        all_abs_errors.extend(float(item) for item in abs_error.tolist())
    valid = bool(all_abs_errors and all(item.get("valid") for item in edge_results.values()))
    dft_gap = _effective_mass_preferred_gap(dft)
    pred_gap = _effective_mass_preferred_gap(pred)
    sampled_dft_gap = _finite_float_or_none(dft.get("band_gap_eV"))
    sampled_pred_gap = _finite_float_or_none(pred.get("band_gap_eV"))
    refined_dft_gap = _finite_float_or_none(dft.get("refined_band_gap_eV"))
    refined_pred_gap = _finite_float_or_none(pred.get("refined_band_gap_eV"))
    out: dict[str, Any] = {
        "valid": valid,
        "status": "ok" if valid else "invalid_band_edge_mass",
        "band_edge": edge_results,
        "dft_band_gap_eV": dft_gap,
        "predicted_band_gap_eV": pred_gap,
        "band_gap_absolute_error_eV": _absolute_error_or_none(pred_gap, dft_gap),
        "dft_band_gap_source": _effective_mass_gap_source(dft),
        "predicted_band_gap_source": _effective_mass_gap_source(pred),
        "dft_sampled_band_gap_eV": sampled_dft_gap,
        "predicted_sampled_band_gap_eV": sampled_pred_gap,
        "sampled_band_gap_absolute_error_eV": _absolute_error_or_none(sampled_pred_gap, sampled_dft_gap),
        "dft_refined_band_gap_eV": refined_dft_gap,
        "predicted_refined_band_gap_eV": refined_pred_gap,
        "refined_band_gap_absolute_error_eV": _absolute_error_or_none(refined_pred_gap, refined_dft_gap),
    }
    if all_abs_errors:
        arr = np.asarray(all_abs_errors, dtype=np.float64)
        out.update(
            {
                "effective_mass_mae_me": float(np.mean(arr)),
                "effective_mass_rmse_me": float(np.sqrt(np.mean(np.square(arr)))),
                "effective_mass_max_abs_error_me": float(np.max(arr)),
                "vbm_principal_mass_mae_me": edge_results.get("vbm", {}).get("principal_mass_mae_me"),
                "cbm_principal_mass_mae_me": edge_results.get("cbm", {}).get("principal_mass_mae_me"),
            }
        )
    return out


def _effective_mass_preferred_gap(payload: Mapping[str, Any]) -> float | None:
    """Use refined band-edge gap when HamKit provides it; fall back to sampled gap."""
    refined = _finite_float_or_none(payload.get("refined_band_gap_eV"))
    if refined is not None:
        return refined
    return _finite_float_or_none(payload.get("band_gap_eV"))


def _effective_mass_gap_source(payload: Mapping[str, Any]) -> str:
    if _finite_float_or_none(payload.get("refined_band_gap_eV")) is not None:
        return "refined"
    if _finite_float_or_none(payload.get("band_gap_eV")) is not None:
        return "sampled"
    return "missing"


def _absolute_error_or_none(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(abs(float(left) - float(right)))


def _compare_transport_effective_mass(
    *,
    predicted_dir: Path,
    dft_dir: Path,
    target_temperature_k: float,
    target_mu_ev: float,
) -> dict[str, Any]:
    pred = _load_transport_effective_mass_point(
        Path(predicted_dir) / "effective-mass.dat",
        target_temperature_k=target_temperature_k,
        target_mu_ev=target_mu_ev,
    )
    dft = _load_transport_effective_mass_point(
        Path(dft_dir) / "effective-mass.dat",
        target_temperature_k=target_temperature_k,
        target_mu_ev=target_mu_ev,
    )
    pred_mass = _finite_float_or_none(pred.get("effective_mass_me"))
    dft_mass = _finite_float_or_none(dft.get("effective_mass_me"))
    if pred_mass is None or dft_mass is None:
        return {
            "valid": False,
            "status": "invalid_transport_mass",
            "predicted_transport_point": pred,
            "dft_transport_point": dft,
        }
    abs_error = abs(float(pred_mass) - float(dft_mass))
    denom = max(abs(float(dft_mass)), 1.0e-12)
    return {
        "valid": True,
        "status": "ok",
        "transport_effective_mass_predicted_me": float(pred_mass),
        "transport_effective_mass_dft_me": float(dft_mass),
        "effective_mass_absolute_error_me": float(abs_error),
        "effective_mass_relative_error": float(abs_error / denom),
        "predicted_transport_point": pred,
        "dft_transport_point": dft,
    }


def _load_effective_mass_json(directory: Path) -> dict[str, Any]:
    path = Path(directory) / "effective_mass.json"
    if not path.exists():
        raise FileNotFoundError(f"effective mass JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"effective mass JSON is not an object: {path}")
    return payload


def _carrier_mass_vector(payload: Mapping[str, Any], *, edge: str) -> np.ndarray | None:
    edge_payload = payload.get(edge)
    if not isinstance(edge_payload, Mapping):
        return None
    masses = edge_payload.get("principal_masses_me")
    if not isinstance(masses, (list, tuple)):
        return None
    arr = np.asarray(masses, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    arr = np.abs(arr)
    if np.any(arr > 1.0e6):
        return None
    return arr


def _load_transport_effective_mass_point(
    path: Path,
    *,
    target_temperature_k: float,
    target_mu_ev: float,
) -> dict[str, Any]:
    if not path.exists():
        return {"valid": False, "status": "missing_file", "path": str(path)}
    current_temperature: float | None = None
    rows: list[dict[str, float]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if lower.startswith("temperature"):
            try:
                current_temperature = float(stripped.split("=", 1)[1].split()[0])
            except Exception:
                current_temperature = None
            continue
        parts = stripped.split()
        if len(parts) < 2 or current_temperature is None:
            continue
        try:
            mu = float(parts[0])
            mass = float(parts[1])
        except ValueError:
            continue
        if np.isfinite(mu) and np.isfinite(mass):
            rows.append(
                {
                    "temperature_K": float(current_temperature),
                    "mu_minus_ef_eV": float(mu),
                    "effective_mass_me": float(mass),
                }
            )
    if not rows:
        return {"valid": False, "status": "no_numeric_rows", "path": str(path)}
    target_t = float(target_temperature_k)
    target_mu = float(target_mu_ev)
    selected = min(
        rows,
        key=lambda item: (
            abs(float(item["temperature_K"]) - target_t),
            abs(float(item["mu_minus_ef_eV"]) - target_mu),
        ),
    )
    selected = dict(selected)
    selected.update(
        {
            "valid": True,
            "status": "ok",
            "path": str(path),
            "temperature_delta_K": abs(float(selected["temperature_K"]) - target_t),
            "mu_delta_eV": abs(float(selected["mu_minus_ef_eV"]) - target_mu),
        }
    )
    return selected


def _write_berry_curvature_heatmap_plot(
    *,
    dft_omega_z: np.ndarray,
    predicted_omega_z: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    slice_value: float,
    out_path: Path,
) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("matplotlib is required to generate Berry curvature heatmap plots") from exc

    dft = np.asarray(dft_omega_z, dtype=np.float32)
    pred = np.asarray(predicted_omega_z, dtype=np.float32)
    if dft.shape != pred.shape:
        raise ValueError(f"Berry heatmap shape mismatch: {dft.shape} vs {pred.shape}")
    if dft.ndim != 2:
        raise ValueError("Berry heatmap arrays must be 2D")

    vlim = _berry_heatmap_limit(dft, pred)
    extent = [float(np.min(kx)), float(np.max(kx)), float(np.min(ky)), float(np.max(ky))]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True, constrained_layout=True)
    images = []
    for ax, data, title in (
        (axes[0], dft, "DFT Berry Curvature"),
        (axes[1], pred, "HamNext Berry Curvature"),
    ):
        image = ax.imshow(
            data,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=extent,
            cmap="RdBu_r",
            vmin=-vlim,
            vmax=vlim,
        )
        images.append(image)
        ax.set_title(title)
        ax.set_xlabel(r"Fractional $k_x$")
    axes[0].set_ylabel(r"Fractional $k_y$")
    fig.suptitle(rf"$\Omega_z(k_x, k_y, k_z={slice_value:.6g})$")
    colorbar = fig.colorbar(images[-1], ax=axes, shrink=0.92, pad=0.02)
    colorbar.set_label(r"$\Omega_z$")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _berry_heatmap_limit(*arrays: np.ndarray) -> float:
    valid_parts: list[np.ndarray] = []
    for arr in arrays:
        data = np.asarray(arr, dtype=np.float64)
        finite = np.abs(data[np.isfinite(data)])
        if finite.size:
            valid_parts.append(finite)

    if not valid_parts:
        return 1.0

    combined = np.concatenate(valid_parts, axis=0)
    limit = float(np.percentile(combined, 99.5))
    if not np.isfinite(limit) or limit <= 0.0:
        limit = float(np.max(combined))
    if not np.isfinite(limit) or limit <= 0.0:
        return 1.0
    return limit


def _load_berry_mp_slice_payload(
    berry_dir: Path,
    *,
    slice_kz: float = 0.0,
    decimals: int = 8,
) -> dict[str, Any]:
    kpt, curvature = _load_berry_curvature_arrays(berry_dir)
    rounded_kpt = np.round(kpt.astype(np.float64, copy=False), decimals=decimals)

    unique_x = np.unique(rounded_kpt[:, 0])
    unique_y = np.unique(rounded_kpt[:, 1])
    unique_z = np.unique(rounded_kpt[:, 2])
    grid_shape = (int(unique_x.size), int(unique_y.size), int(unique_z.size))
    expected_points = int(unique_x.size * unique_y.size * unique_z.size)
    if expected_points != int(rounded_kpt.shape[0]):
        raise ValueError(
            f"Berry comparison only supports mp-grid outputs; {berry_dir} is not a complete regular grid"
        )

    if unique_x.size < 2 or unique_y.size < 2:
        raise ValueError(f"Berry comparison requires at least a 2D kx-ky grid in {berry_dir}")

    if unique_z.size == 1:
        selected_kz = float(unique_z[0])
    else:
        target = round(float(slice_kz), decimals)
        match = unique_z[np.isclose(unique_z, target, rtol=0.0, atol=10.0 ** (-decimals))]
        if match.size == 0:
            raise ValueError(f"Berry comparison requires kz={slice_kz} slice in {berry_dir}")
        selected_kz = float(match[0])

    slice_mask = np.isclose(rounded_kpt[:, 2], selected_kz, rtol=0.0, atol=10.0 ** (-decimals))
    slice_kpt = rounded_kpt[slice_mask]
    slice_omega = np.asarray(curvature[slice_mask, 2], dtype=np.float32)
    expected_slice_points = int(unique_x.size * unique_y.size)
    if slice_kpt.shape[0] != expected_slice_points:
        raise ValueError(
            f"Berry kz slice in {berry_dir} is incomplete: {slice_kpt.shape[0]} vs expected {expected_slice_points}"
        )

    plane = np.full((unique_y.size, unique_x.size), np.nan, dtype=np.float32)
    present = np.zeros((unique_y.size, unique_x.size), dtype=bool)
    x_index = {float(value): idx for idx, value in enumerate(unique_x.tolist())}
    y_index = {float(value): idx for idx, value in enumerate(unique_y.tolist())}
    for point, omega_z in zip(slice_kpt, slice_omega):
        x_value = float(point[0])
        y_value = float(point[1])
        xi = x_index.get(x_value)
        yi = y_index.get(y_value)
        if xi is None or yi is None:
            raise ValueError(f"Berry k-point indexing failed in {berry_dir}")
        if present[yi, xi]:
            raise ValueError(f"duplicate Berry k-point found in {berry_dir} at ({x_value}, {y_value}, {selected_kz})")
        plane[yi, xi] = float(omega_z)
        present[yi, xi] = True

    if not np.all(present):
        raise ValueError(f"Berry kz slice contains missing grid points in {berry_dir}")

    return {
        "kpt": slice_kpt,
        "kx": unique_x,
        "ky": unique_y,
        "omega_z": plane,
        "slice_value": selected_kz,
        "grid_shape": grid_shape,
    }


def _load_berry_curvature_arrays(berry_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    berry_dir = Path(berry_dir).resolve()
    kpt_path = berry_dir / "kpt.dat"
    curvature_path = berry_dir / "berry_curvature.dat"
    if not kpt_path.exists() or not curvature_path.exists():
        raise FileNotFoundError(f"missing Berry outputs in {berry_dir}")

    kpt = np.loadtxt(kpt_path)
    curvature = np.loadtxt(curvature_path)
    kpt = np.asarray(kpt, dtype=np.float64)
    curvature = np.asarray(curvature, dtype=np.float64)
    if kpt.ndim == 1:
        kpt = kpt.reshape(1, -1)
    if curvature.ndim == 1:
        curvature = curvature.reshape(1, -1)
    if kpt.shape[1] != 3:
        raise ValueError(f"Berry kpt.dat must have 3 columns in {berry_dir}")
    if curvature.shape[1] != 3:
        raise ValueError(f"Berry berry_curvature.dat must have 3 columns in {berry_dir}")
    if kpt.shape[0] != curvature.shape[0]:
        raise ValueError(f"Berry kpt/curvature row mismatch in {berry_dir}: {kpt.shape[0]} vs {curvature.shape[0]}")
    return kpt, curvature


def _load_tdos_arrays(pdos_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    pdos_dir = Path(pdos_dir).resolve()
    tdos_path = pdos_dir / "TDOS.dat"
    if not tdos_path.exists():
        raise FileNotFoundError(f"missing TDOS.dat in {pdos_dir}")
    data = np.loadtxt(tdos_path)
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 2:
        raise ValueError(f"TDOS.dat must have at least two columns in {pdos_dir}")
    energy = np.asarray(data[:, 0], dtype=np.float64)
    dos = np.asarray(data[:, 1], dtype=np.float64)
    mask = np.isfinite(energy) & np.isfinite(dos)
    energy = energy[mask]
    dos = dos[mask]
    if energy.size < 2:
        raise ValueError(f"TDOS.dat must contain at least two finite points in {pdos_dir}")
    order = np.argsort(energy)
    energy = energy[order]
    dos = dos[order]
    unique_energy, unique_idx = np.unique(energy, return_index=True)
    return unique_energy.astype(np.float64), dos[unique_idx].astype(np.float64)


def _load_absorption_payload(optical_dir: Path) -> dict[str, Any]:
    optical_dir = Path(optical_dir).resolve()
    real_path = optical_dir / "dielectric_function_real_part.dat"
    imag_path = optical_dir / "dielectric_function_imag_part.dat"
    if not real_path.exists() or not imag_path.exists():
        raise FileNotFoundError(f"missing dielectric-function outputs in {optical_dir}")
    real = np.loadtxt(real_path)
    imag = np.loadtxt(imag_path)
    real = np.asarray(real, dtype=np.float64)
    imag = np.asarray(imag, dtype=np.float64)
    if real.ndim == 1:
        real = real.reshape(1, -1)
    if imag.ndim == 1:
        imag = imag.reshape(1, -1)
    if real.shape != imag.shape or real.shape[1] < 10:
        raise ValueError(f"dielectric-function files must have matching 10-column arrays in {optical_dir}")
    omega = real[:, 0]
    if not np.allclose(omega, imag[:, 0], rtol=1.0e-8, atol=1.0e-8):
        raise ValueError(f"dielectric-function omega grids differ in {optical_dir}")
    order = np.argsort(omega)
    omega = omega[order]
    real = real[order]
    imag = imag[order]
    unique_omega, unique_idx = np.unique(omega, return_index=True)
    real = real[unique_idx]
    imag = imag[unique_idx]
    directions = {"xx": 1, "yy": 5, "zz": 9}
    absorption: dict[str, np.ndarray] = {}
    for key, column in directions.items():
        absorption[key] = _absorption_from_dielectric(
            unique_omega,
            np.asarray(real[:, column], dtype=np.float64),
            np.asarray(imag[:, column], dtype=np.float64),
        )
    return {
        "omega_eV": unique_omega.astype(np.float64),
        "dielectric_real": real.astype(np.float64),
        "dielectric_imag": imag.astype(np.float64),
        "absorption_cm_inv": absorption,
    }


def _absorption_from_dielectric(omega_eV: np.ndarray, eps_real: np.ndarray, eps_imag: np.ndarray) -> np.ndarray:
    c = 299792458.0
    hbar = 1.05457182e-34
    eV = 1.60217662e-19
    inner = np.sqrt(np.square(eps_real) + np.square(eps_imag)) - eps_real
    inner = np.maximum(inner, 0.0)
    return np.sqrt(2.0) * omega_eV * eV / hbar / c * np.sqrt(inner) / 100.0


def _load_polarization_payload(polarization_dir: Path) -> dict[str, Any]:
    polarization_dir = Path(polarization_dir).resolve()
    path = polarization_dir / "polarization.dat"
    if not path.exists():
        raise FileNotFoundError(f"missing polarization.dat in {polarization_dir}")
    ionic_phase: list[float] | None = None
    electronic_phase: list[float] | None = None
    polarization = np.full(3, np.nan, dtype=np.float64)
    modulus = np.full(3, np.nan, dtype=np.float64)
    direction_index = {"a": 0, "b": 1, "c": 2}
    number = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)"
    phase_re = re.compile(rf":\s+{number}\s+{number}\s+{number}")
    pol_re = re.compile(rf"direction is in ([abc]),\s*P\s*=\s*{number}\s*\(mod\s*{number}\)", re.IGNORECASE)
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "Ionic Phase" in line:
            match = phase_re.search(line)
            if match:
                ionic_phase = [float(match.group(index)) for index in range(1, 4)]
            continue
        if "Electronic Phase" in line:
            match = phase_re.search(line)
            if match:
                electronic_phase = [float(match.group(index)) for index in range(1, 4)]
            continue
        match = pol_re.search(line)
        if match:
            idx = direction_index[match.group(1).lower()]
            polarization[idx] = float(match.group(2))
            modulus[idx] = float(match.group(3))
    if not np.all(np.isfinite(polarization)) or not np.all(np.isfinite(modulus)):
        raise ValueError(f"failed to parse polarization vector from {path}")
    return {
        "ionic_phase": ionic_phase,
        "electronic_phase": electronic_phase,
        "polarization_C_m2": polarization,
        "modulus_C_m2": modulus,
    }


def _trapz_float(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.trapz(np.asarray(y, dtype=np.float64), np.asarray(x, dtype=np.float64)))


def _interp_at_zero(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or float(np.min(x)) > 0.0 or float(np.max(x)) < 0.0:
        return None
    return float(np.interp(0.0, x, y))


def _load_band_plot_payload(
    band_dir: Path,
    *,
    classification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    band_dir = Path(band_dir).resolve()
    band_path = band_dir / "band.dat"
    x_path = band_dir / "x_coor_array.dat"
    hsk_path = band_dir / "high_symmetry_kpoint.dat"
    info_path = band_dir / "band_info.dat"

    if not band_path.exists() or not x_path.exists():
        raise FileNotFoundError(f"missing band plot inputs in {band_dir}")

    bands = np.loadtxt(band_path)
    x_coor = np.loadtxt(x_path)
    bands = np.asarray(bands, dtype=np.float64)
    x_coor = np.asarray(x_coor, dtype=np.float64).reshape(-1)
    if bands.ndim == 1:
        bands = bands.reshape(-1, 1)
    if bands.shape[0] != x_coor.shape[0]:
        raise ValueError(f"band/x_coor row mismatch in {band_dir}: {bands.shape[0]} vs {x_coor.shape[0]}")

    duplicate_idx = np.where(np.isclose(np.diff(x_coor), 0.0, rtol=1.0e-8, atol=1.0e-12))[0] + 1
    segments = np.split(np.arange(x_coor.shape[0]), duplicate_idx)
    high_symmetry = _load_high_symmetry_ticks(hsk_path)
    band_info = _parse_band_info(info_path)
    fermi = float(band_info.get("fermi_energy", 0.0))
    vbm = _finite_float_or_none(band_info.get("vbm"))
    cbm = _finite_float_or_none(band_info.get("cbm"))
    path_band_gap = _finite_float_or_none(band_info.get("band_gap"))
    alignment = _resolve_band_alignment(
        fermi_energy=fermi,
        band_gap=path_band_gap,
        vbm=vbm,
        cbm=cbm,
    )
    alignment_source = "band_info"
    band_gap = path_band_gap
    band_gap_source = "path" if path_band_gap is not None else "missing"
    refined_band_gap = None
    sampled_band_gap = None
    electronic_type = "unknown"

    classification_context = _band_classification_context(classification)
    if classification_context:
        refined_band_gap = classification_context.get("refined_band_gap")
        sampled_band_gap = classification_context.get("sampled_band_gap")
        preferred_gap = classification_context.get("band_gap")
        preferred_gap_source = classification_context.get("band_gap_source")
        if preferred_gap is not None:
            band_gap = float(preferred_gap)
            band_gap_source = str(preferred_gap_source or "classification")
        electronic_type = str(classification_context.get("electronic_type") or "unknown")
        alignment_override = _band_alignment_from_classification(
            classification_context,
            fallback_fermi_energy=fermi,
        )
        if alignment_override is not None:
            alignment = alignment_override
            alignment_source = str(alignment_override.get("source", "classification"))
            vbm = _finite_float_or_none(alignment_override.get("vbm"))
            cbm = _finite_float_or_none(alignment_override.get("cbm"))

    bands_shifted = bands - float(alignment["energy"])
    band_min = np.min(bands_shifted, axis=0)
    band_max = np.max(bands_shifted, axis=0)
    occ_band_count = int(np.sum(band_max < 0.0))

    vbm_shift = None if vbm is None else float(vbm) - float(alignment["energy"])
    cbm_shift = None if cbm is None else float(cbm) - float(alignment["energy"])

    return {
        "band_dir": str(band_dir),
        "bands_raw": bands,
        "bands_shifted": bands_shifted,
        "x_coor": x_coor,
        "segments": segments,
        "labels": high_symmetry["labels"],
        "label_x": high_symmetry["x"],
        "fermi_energy": fermi,
        "band_gap": band_gap,
        "band_gap_source": band_gap_source,
        "path_band_gap": path_band_gap,
        "refined_band_gap": refined_band_gap,
        "sampled_band_gap": sampled_band_gap,
        "electronic_type": electronic_type,
        "alignment_mode": str(alignment["mode"]),
        "alignment_energy": float(alignment["energy"]),
        "alignment_center": str(alignment["center"]),
        "alignment_source": alignment_source,
        "vbm_shift": vbm_shift,
        "cbm_shift": cbm_shift,
        "vbm": vbm,
        "cbm": cbm,
        "occ_band_count": occ_band_count,
        "band_min": band_min,
        "band_max": band_max,
    }


def _resolve_band_alignment(
    *,
    fermi_energy: float,
    band_gap: float | None,
    vbm: float | None,
    cbm: float | None,
    metal_gap_tol_ev: float = 0.05,
) -> dict[str, Any]:
    gap = _finite_float_or_none(band_gap)
    if gap is not None and gap >= float(metal_gap_tol_ev) and vbm is not None and cbm is not None:
        midgap = 0.5 * (float(vbm) + float(cbm))
        return {
            "mode": "midgap",
            "energy": float(midgap),
            "center": "midgap",
        }
    return {
        "mode": "fermi",
        "energy": float(fermi_energy),
        "center": "fermi_energy",
    }


def _load_high_symmetry_ticks(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"labels": [], "x": np.asarray([], dtype=np.float64)}
    data = np.loadtxt(
        path,
        dtype={
            "names": ("label", "x_coor", "direct_x", "direct_y", "direct_z", "kline_num"),
            "formats": ("U16", "f8", "f8", "f8", "f8", "i8"),
        },
        comments="#",
    )
    data = np.atleast_1d(data)
    labels = [str(label) for label in np.asarray(data["label"]).reshape(-1).tolist()]
    x_val = np.asarray(data["x_coor"], dtype=np.float64).reshape(-1)
    return {"labels": labels, "x": x_val}


def _parse_band_info(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    if not path.exists():
        return out
    text = path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key_norm = key.strip().lower()
        try:
            number = float(value.strip().split()[0])
        except Exception:
            continue
        if "fermi energy" in key_norm:
            out["fermi_energy"] = number
        elif "band gap" in key_norm:
            out["band_gap"] = number
        elif "eigenvalue of vbm" in key_norm or key_norm == "vbm (ev)" or key_norm == "vbm":
            out["vbm"] = number
        elif "eigenvalue of cbm" in key_norm or key_norm == "cbm (ev)" or key_norm == "cbm":
            out["cbm"] = number
    return out


def _plot_band_lines(
    ax: Any,
    payload: dict[str, Any],
    *,
    color: str,
    linewidth: float,
    linestyle: str = "-",
    alpha: float = 1.0,
    label: str | None = None,
) -> None:
    """Render one band payload onto an existing axis."""
    x_coor = np.asarray(payload["x_coor"], dtype=np.float64)
    bands = np.asarray(payload["bands_shifted"], dtype=np.float64)
    for segment_index, segment in enumerate(payload["segments"]):
        seg = np.asarray(segment, dtype=np.int64)
        for band_index in range(int(bands.shape[1])):
            ax.plot(
                x_coor[seg],
                bands[seg, band_index],
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                alpha=alpha,
                label=label if (segment_index == 0 and band_index == 0) else None,
            )


def _apply_band_axis_ticks(ax: Any, primary: dict[str, Any], *, fallback: dict[str, Any] | None = None) -> None:
    """Apply high-symmetry labels if available, otherwise fall back to the raw x-range."""
    label_x = np.asarray(primary["label_x"], dtype=np.float64)
    labels = [str(label) for label in primary["labels"]]
    if label_x.size == 0 and fallback is not None:
        label_x = np.asarray(fallback["label_x"], dtype=np.float64)
        labels = [str(label) for label in fallback["labels"]]

    if label_x.size > 0:
        for x_val in label_x:
            ax.axvline(float(x_val), color="grey", alpha=0.5, linewidth=0.8, linestyle="--")
        ax.set_xticks(label_x)
        ax.set_xticklabels(labels)
        ax.set_xlim(float(label_x[0]), float(label_x[-1]))
        return

    x_primary = np.asarray(primary["x_coor"], dtype=np.float64)
    x_all = [x_primary]
    if fallback is not None:
        x_all.append(np.asarray(fallback["x_coor"], dtype=np.float64))
    x_min = min(float(np.min(values)) for values in x_all)
    x_max = max(float(np.max(values)) for values in x_all)
    ax.set_xlim(x_min, x_max)


def _plot_band_panel(ax: Any, payload: dict[str, Any], *, title: str) -> None:
    _plot_band_lines(ax, payload, color="tab:blue", linewidth=0.9)

    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    _apply_band_axis_ticks(ax, payload)

    band_gap = payload.get("band_gap")
    if band_gap is None:
        ax.set_title(title)
    else:
        align_mode = str(payload.get("alignment_mode", "fermi")).strip().lower()
        align_label = "midgap" if align_mode == "midgap" else "fermi"
        ax.set_title(f"{title}\nGap = {float(band_gap):.4f} eV, align = {align_label}")
    ax.set_xlabel("High Symmetry Points")


def _band_energy_axis_label(*payloads: Mapping[str, Any]) -> str:
    modes = {str(payload.get("alignment_mode", "")).strip().lower() for payload in payloads if payload}
    if modes == {"fermi"}:
        return r"E - E$_F$ (eV)"
    if modes == {"midgap"}:
        return r"E - E$_{mid}$ (eV)"
    return "Aligned Energy (eV)"


def _compute_band_comparison_limits(
    pred: dict[str, Any],
    dft: dict[str, Any],
    *,
    metal_half_window_ev: float = 3.0,
    metal_frontier_padding_ev: float = 0.5,
    metal_max_half_window_ev: float = 4.0,
    insulator_frontier_margin_ev: float = 2.0,
    min_window_ev: float = 6.0,
) -> tuple[float, float]:
    if _band_payload_alignment_mode(dft) == "midgap":
        vbm_shift = _finite_float_or_none(dft.get("vbm_shift"))
        cbm_shift = _finite_float_or_none(dft.get("cbm_shift"))
        if vbm_shift is not None and cbm_shift is not None:
            lower = min(vbm_shift, cbm_shift) - float(insulator_frontier_margin_ev)
            upper = max(vbm_shift, cbm_shift) + float(insulator_frontier_margin_ev)
            if (upper - lower) < float(min_window_ev):
                center = 0.5 * (upper + lower)
                half = 0.5 * float(min_window_ev)
                lower, upper = center - half, center + half
            return float(lower), float(upper)
        return -0.5 * float(min_window_ev), 0.5 * float(min_window_ev)

    frontier_values: list[float] = []
    for payload in (pred, dft):
        vbm_shift = payload.get("vbm_shift")
        cbm_shift = payload.get("cbm_shift")
        if vbm_shift is None or cbm_shift is None:
            continue
        frontier_values.extend([float(vbm_shift), float(cbm_shift)])

    if frontier_values:
        half_window = min(
            float(metal_max_half_window_ev),
            max(
                float(metal_half_window_ev),
                max(abs(value) for value in frontier_values) + float(metal_frontier_padding_ev),
            ),
        )
        return -float(half_window), float(half_window)

    return -float(metal_half_window_ev), float(metal_half_window_ev)


def _band_payload_alignment_mode(payload: Mapping[str, Any]) -> str:
    return str(payload.get("alignment_mode", "fermi")).strip().lower() or "fermi"


def _select_band_comparison_primary_mask(
    *,
    dft_aligned: np.ndarray,
    finite_mask: np.ndarray,
    dft_payload: Mapping[str, Any],
    fermi_half_window_ev: float = 2.0,
    frontier_margin_ev: float = 2.0,
    frontier_padding_ev: float = 0.5,
    fallback_band_margin: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Choose the primary band-comparison region around the DFT Fermi level."""
    if _band_payload_alignment_mode(dft_payload) == "fermi":
        fermi_mask = finite_mask & (np.abs(dft_aligned) <= float(fermi_half_window_ev))
        if np.any(fermi_mask):
            return (
                fermi_mask,
                {
                    "mode": "dft_fermi_window",
                    "reference": "dft",
                    "center": "fermi_energy",
                    "alignment_mode": "fermi",
                    "lower_ev": -float(fermi_half_window_ev),
                    "upper_ev": float(fermi_half_window_ev),
                },
            )

    vbm_shift = _finite_float_or_none(dft_payload.get("vbm_shift"))
    cbm_shift = _finite_float_or_none(dft_payload.get("cbm_shift"))
    if vbm_shift is not None and cbm_shift is not None:
        lower = min(vbm_shift, cbm_shift) - float(frontier_margin_ev)
        upper = max(vbm_shift, cbm_shift) + float(frontier_margin_ev)
        frontier_mask = finite_mask & (dft_aligned >= lower) & (dft_aligned <= upper)
        if np.any(frontier_mask):
            return (
                frontier_mask,
                {
                    "mode": "dft_frontier_window",
                    "reference": "dft",
                    "center": "frontier_window",
                    "alignment_mode": _band_payload_alignment_mode(dft_payload),
                    "lower_ev": float(lower),
                    "upper_ev": float(upper),
                },
            )

    occ = int(dft_payload.get("occ_band_count", 0))
    num_bands = int(dft_aligned.shape[1])
    if 0 < occ < num_bands:
        start = max(0, occ - int(fallback_band_margin))
        stop = min(num_bands, occ + int(fallback_band_margin))
        band_mask = np.zeros_like(finite_mask, dtype=bool)
        band_mask[:, start:stop] = True
        band_mask &= finite_mask
        if np.any(band_mask):
            return (
                band_mask,
                {
                    "mode": "band_index_fallback",
                    "reference": "dft",
                    "center": "occupied_band_boundary",
                    "alignment_mode": _band_payload_alignment_mode(dft_payload),
                    "lower_ev": float(np.min(dft_aligned[band_mask])),
                    "upper_ev": float(np.max(dft_aligned[band_mask])),
                },
            )

    return (
        finite_mask,
        {
            "mode": "all_fallback",
            "reference": "dft",
            "center": "all_finite_points",
            "alignment_mode": _band_payload_alignment_mode(dft_payload),
            "lower_ev": float(np.min(dft_aligned[finite_mask])),
            "upper_ev": float(np.max(dft_aligned[finite_mask])),
        },
    )


def _aggregate_p0_metrics(case_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate simple sanity metrics across all reported cases."""
    p0_items = [c.get("metrics", {}).get("p0", {}) for c in case_reports]
    total = len(p0_items) if p0_items else 1

    def _mean_metric(key: str) -> float:
        values: list[float] = []
        for item in p0_items:
            value = item.get(key)
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(numeric):
                values.append(numeric)
        if not values:
            return 0.0
        return float(sum(values) / len(values))

    return {
        "nan_count": int(sum(int(item.get("ham_nan", 0)) for item in p0_items)),
        "inf_count": int(sum(int(item.get("ham_inf", 0)) for item in p0_items)),
        "predict_fail_count": int(sum(int(item.get("predict_failed", 0)) for item in p0_items)),
        "band_fail_count": int(sum(int(item.get("band_failed", 0)) for item in p0_items)),
        "diag_fail_count": int(sum(int(item.get("diag_failed", 0)) for item in p0_items)),
        "cases_counted": int(total),
        "overlap_padding_ratio": _mean_metric("overlap_padding_ratio"),
        "onsite_overlap_diag_invalid_ratio": _mean_metric("onsite_overlap_diag_invalid_ratio"),
        "onsite_overlap_diag_absdev_median": _mean_metric("onsite_overlap_diag_absdev_median"),
        "onsite_overlap_diag_absdev_p95": _mean_metric("onsite_overlap_diag_absdev_p95"),
    }


def _collect_report_warnings(case_reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for case_report in case_reports:
        case_id = str(case_report.get("case_id", "case"))
        for warning in case_report.get("warnings", []):
            if isinstance(warning, dict):
                entry = dict(warning)
            else:
                entry = {"message": str(warning)}
            entry.setdefault("case_id", case_id)
            warnings.append(entry)
    return warnings


def _aggregate_dft_hamiltonian_metrics(case_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate case-level DFT Hamiltonian comparison metrics into one summary."""
    items = [
        (
            c.get("metrics", {}).get("dft_hamiltonian", {}),
            c.get("artifacts", {}).get("dft_hamiltonian_comparison_npz"),
        )
        for c in case_reports
        if c.get("metrics", {}).get("dft_hamiltonian", {}).get("enabled")
    ]
    if not items:
        return {"enabled": False, "cases_compared": 0, "valid_elements": 0}

    metrics_only = [item for item, _ in items]
    valid_counts = np.asarray([int(item.get("valid_elements", 0)) for item in metrics_only], dtype=np.int64)
    total_valid = int(np.sum(valid_counts))
    if total_valid <= 0:
        return {"enabled": True, "cases_compared": len(items), "valid_elements": 0}

    aggregate = {
        "enabled": True,
        "cases_compared": len(items),
        "valid_elements": total_valid,
        "relative_error_floor": float(metrics_only[0].get("relative_error_floor", 1.0e-8)),
        "absolute_error_mae": float(
            np.sum([float(item.get("absolute_error_sum", 0.0)) for item in metrics_only], dtype=np.float64) / total_valid
        ),
        "absolute_error_rmse": float(
            np.sqrt(
                np.sum([float(item.get("absolute_error_squared_sum", 0.0)) for item in metrics_only], dtype=np.float64)
                / total_valid
            )
        ),
        "relative_error_mean": float(
            np.sum([float(item.get("relative_error_sum", 0.0)) for item in metrics_only], dtype=np.float64) / total_valid
        ),
        "absolute_error_max": float(np.max([float(item.get("absolute_error_max", 0.0)) for item in metrics_only])),
        "relative_error_max": float(np.max([float(item.get("relative_error_max", 0.0)) for item in metrics_only])),
        "raw_absolute_error_mae": float(
            np.sum([float(item.get("raw_absolute_error_sum", 0.0)) for item in metrics_only], dtype=np.float64)
            / total_valid
        ),
        "raw_absolute_error_rmse": float(
            np.sqrt(
                np.sum(
                    [float(item.get("raw_absolute_error_squared_sum", 0.0)) for item in metrics_only],
                    dtype=np.float64,
                )
                / total_valid
            )
        ),
        "raw_relative_error_mean": float(
            np.sum([float(item.get("raw_relative_error_sum", 0.0)) for item in metrics_only], dtype=np.float64)
            / total_valid
        ),
        "zero_point_shift_abs_mean": float(
            np.mean([abs(float(item.get("zero_point_shift", 0.0))) for item in metrics_only])
        ),
        "zero_point_shift_abs_max": float(
            np.max([abs(float(item.get("zero_point_shift", 0.0))) for item in metrics_only])
        ),
    }
    dft_abs_sum = float(
        np.sum(
            [
                float(item.get("dft_hamiltonian_abs_sum", 0.0))
                if item.get("dft_hamiltonian_abs_sum") is not None
                else float(item.get("dft_hamiltonian_mean_abs", 0.0)) * int(item.get("valid_elements", 0) or 0)
                for item in metrics_only
            ],
            dtype=np.float64,
        )
    )
    if np.isfinite(dft_abs_sum) and dft_abs_sum > 0.0:
        aggregate["dft_hamiltonian_abs_sum"] = dft_abs_sum
        aggregate["dft_hamiltonian_mean_abs"] = float(dft_abs_sum / total_valid)
        aggregate["normalized_hamiltonian_mae"] = float(
            aggregate["absolute_error_mae"] / aggregate["dft_hamiltonian_mean_abs"]
        )
        aggregate["normalized_hamiltonian_mae_unit"] = "dimensionless"

    quantile_limit = 2_000_000
    if total_valid <= quantile_limit:
        rel_parts: list[np.ndarray] = []
        for _, npz_path_raw in items:
            if not npz_path_raw:
                rel_parts = []
                break
            npz_path = Path(npz_path_raw)
            if not npz_path.exists():
                rel_parts = []
                break
            with np.load(npz_path, allow_pickle=False) as npz:
                valid_mask = np.asarray(npz["valid_mask"], dtype=bool)
                rel_error = np.asarray(npz["relative_error"], dtype=np.float32)
                rel_parts.append(rel_error[valid_mask].astype(np.float64, copy=False))
        if rel_parts:
            rel_all = np.concatenate(rel_parts, axis=0)
            aggregate["relative_error_median"] = float(np.median(rel_all))
            aggregate["relative_error_p95"] = float(np.percentile(rel_all, 95))

    return aggregate


def _aggregate_dft_berry_metrics(case_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate case-level DFT Berry-curvature comparison metrics into one summary."""
    enabled_cases = [
        c
        for c in case_reports
        if c.get("metrics", {}).get("dft_berry", {}).get("enabled")
    ]
    metrics_only = [c.get("metrics", {}).get("dft_berry", {}) for c in enabled_cases]
    if not metrics_only:
        return {"enabled": False, "cases_compared": 0, "compared_points": 0}

    aggregate = _aggregate_dft_berry_metric_payloads(metrics_only)
    aggregate["by_electronic_type"] = {
        "metal": _aggregate_dft_berry_metric_payloads(
            [
                c.get("metrics", {}).get("dft_berry", {})
                for c in enabled_cases
                if _dft_berry_reference_type_bucket(c) == "metal"
            ]
        ),
        "nonmetal": _aggregate_dft_berry_metric_payloads(
            [
                c.get("metrics", {}).get("dft_berry", {})
                for c in enabled_cases
                if _dft_berry_reference_type_bucket(c) == "nonmetal"
            ]
        ),
    }
    aggregate["metal_cases"] = int(aggregate["by_electronic_type"]["metal"].get("cases_compared", 0))
    aggregate["nonmetal_cases"] = int(aggregate["by_electronic_type"]["nonmetal"].get("cases_compared", 0))
    aggregate["unknown_electronic_type_cases"] = sum(
        1 for case in enabled_cases if _dft_berry_reference_type_bucket(case) == "unknown"
    )
    aggregate["classification_basis"] = "hamkit_effective_mass_refined"
    return aggregate


def _aggregate_dft_berry_metric_payloads(metrics_only: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not metrics_only:
        return {"enabled": False, "cases_compared": 0, "compared_points": 0}

    point_counts = np.asarray([int(item.get("compared_points", 0)) for item in metrics_only], dtype=np.int64)
    total_points = int(np.sum(point_counts))
    if total_points <= 0:
        return {"enabled": True, "cases_compared": len(metrics_only), "compared_points": 0}

    correlations = [
        float(item["correlation"])
        for item in metrics_only
        if item.get("correlation") is not None and np.isfinite(float(item.get("correlation")))
    ]
    aggregate: dict[str, Any] = {
        "enabled": True,
        "cases_compared": len(metrics_only),
        "component": str(metrics_only[0].get("component", "Omega_z")),
        "slice_axis": str(metrics_only[0].get("slice_axis", "kz")),
        "slice_value": float(metrics_only[0].get("slice_value", 0.0)),
        "compared_points": total_points,
        "absolute_error_mae": float(
            np.sum([float(item.get("absolute_error_sum", 0.0)) for item in metrics_only], dtype=np.float64) / total_points
        ),
        "absolute_error_rmse": float(
            np.sqrt(
                np.sum([float(item.get("absolute_error_squared_sum", 0.0)) for item in metrics_only], dtype=np.float64)
                / total_points
            )
        ),
        "absolute_error_max": float(np.max([float(item.get("absolute_error_max", 0.0)) for item in metrics_only])),
        "signed_error_mean": float(
            np.sum(
                [
                    float(item.get("signed_error_mean", 0.0)) * int(item.get("compared_points", 0))
                    for item in metrics_only
                ],
                dtype=np.float64,
            )
            / total_points
        ),
    }
    if correlations:
        aggregate["correlation_mean"] = float(np.mean(np.asarray(correlations, dtype=np.float64)))
    return aggregate


def _dft_berry_reference_type_bucket(case_report: Mapping[str, Any]) -> str:
    metrics = case_report.get("metrics", {})
    berry = metrics.get("dft_berry", {}) if isinstance(metrics, Mapping) else {}
    mass = metrics.get("effective_mass", {}) if isinstance(metrics, Mapping) else {}
    electronic_type = ""
    if isinstance(berry, Mapping):
        for key in ("reference_electronic_type", "dft_electronic_type", "electronic_type"):
            value = _normal_electronic_type(berry.get(key))
            if value and value != "unknown":
                electronic_type = value
                break
    if not electronic_type and isinstance(mass, Mapping):
        electronic_type = _normal_electronic_type(mass.get("reference_electronic_type"))
    if electronic_type == "metal":
        return "metal"
    if electronic_type and electronic_type != "unknown":
        return "nonmetal"
    return "unknown"


def _aggregate_dft_band_metrics(case_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate case-level DFT band-structure comparison metrics into one summary."""
    metrics_only = [
        c.get("metrics", {}).get("dft_band", {})
        for c in case_reports
        if c.get("metrics", {}).get("dft_band", {}).get("enabled")
    ]
    if not metrics_only:
        return {"enabled": False, "cases_compared": 0, "compared_points": 0}

    point_counts = np.asarray([int(item.get("compared_points", 0)) for item in metrics_only], dtype=np.int64)
    total_points = int(np.sum(point_counts))
    point_counts_all = np.asarray(
        [int(item.get("compared_points_all", item.get("compared_points", 0))) for item in metrics_only],
        dtype=np.int64,
    )
    total_points_all = int(np.sum(point_counts_all))
    gap_errors = [
        float(item["band_gap_absolute_error"])
        for item in metrics_only
        if item.get("band_gap_absolute_error") is not None and np.isfinite(float(item.get("band_gap_absolute_error")))
    ]
    aggregate: dict[str, Any] = {
        "enabled": True,
        "cases_compared": len(metrics_only),
        "compared_points": total_points,
        "compared_points_all": total_points_all,
        "shape_mismatch_count": int(sum(1 for item in metrics_only if item.get("shape_mismatch"))),
        "kpath_mismatch_count": int(sum(1 for item in metrics_only if item.get("kpath_mismatch"))),
    }
    mode_counts: dict[str, int] = {}
    for item in metrics_only:
        mode = str(item.get("comparison_window_mode", "")).strip()
        if not mode:
            continue
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
    if mode_counts:
        aggregate["comparison_window_mode_counts"] = mode_counts
    if total_points > 0:
        aggregate.update(
            {
                "absolute_error_mae": float(
                    np.sum([float(item.get("absolute_error_sum", 0.0)) for item in metrics_only], dtype=np.float64)
                    / total_points
                ),
                "absolute_error_rmse": float(
                    np.sqrt(
                        np.sum(
                            [float(item.get("absolute_error_squared_sum", 0.0)) for item in metrics_only],
                            dtype=np.float64,
                        )
                        / total_points
                    )
                ),
                "absolute_error_max": float(
                    np.max([float(item.get("absolute_error_max", 0.0)) for item in metrics_only])
                ),
                "signed_error_mean": float(
                    np.sum(
                        [
                            float(item.get("signed_error_mean", 0.0)) * int(item.get("compared_points", 0))
                            for item in metrics_only
                        ],
                        dtype=np.float64,
                    )
                    / total_points
                ),
            }
        )
    if total_points_all > 0:
        aggregate.update(
            {
                "absolute_error_mae_all": float(
                    np.sum(
                        [float(item.get("absolute_error_sum_all", item.get("absolute_error_sum", 0.0))) for item in metrics_only],
                        dtype=np.float64,
                    )
                    / total_points_all
                ),
                "absolute_error_rmse_all": float(
                    np.sqrt(
                        np.sum(
                            [
                                float(
                                    item.get("absolute_error_squared_sum_all", item.get("absolute_error_squared_sum", 0.0))
                                )
                                for item in metrics_only
                            ],
                            dtype=np.float64,
                        )
                        / total_points_all
                    )
                ),
                "absolute_error_max_all": float(
                    np.max([float(item.get("absolute_error_max_all", item.get("absolute_error_max", 0.0))) for item in metrics_only])
                ),
                "signed_error_mean_all": float(
                    np.sum(
                        [
                            float(item.get("signed_error_mean_all", item.get("signed_error_mean", 0.0)))
                            * int(item.get("compared_points_all", item.get("compared_points", 0)))
                            for item in metrics_only
                        ],
                        dtype=np.float64,
                    )
                    / total_points_all
                ),
            }
        )
    if gap_errors:
        gap_values = np.asarray(gap_errors, dtype=np.float64)
        aggregate["band_gap_absolute_error_mean"] = float(np.mean(gap_values))
        aggregate["band_gap_absolute_error_variance"] = float(np.var(gap_values))
        aggregate["band_gap_absolute_error_max"] = float(np.max(gap_values))
    return aggregate


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _as_int_array(x: Any) -> np.ndarray:
    return np.asarray(_to_numpy(x), dtype=np.int64)


def _finite_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def _as_float_array(x: Any) -> np.ndarray:
    return np.asarray(_to_numpy(x), dtype=np.float32)


def _infer_nao_max(block_dim: int) -> int:
    root = int(round(block_dim ** 0.5))
    if root * root != block_dim:
        raise ValueError(f"cannot infer nao_max from block_dim={block_dim}")
    return root


def _overlap_quality_metrics(
    overlap: np.ndarray,
    *,
    z: np.ndarray | Sequence[int],
    ham_type: str = "openmx",
    invalid_eps: float = 1.0e-8,
) -> dict[str, float | int | None]:
    from hamkit.postprocess import basis

    arr = np.asarray(overlap)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return {
            "overlap_padding_ratio": 0.0,
            "onsite_overlap_diag_invalid_ratio": 0.0,
            "onsite_overlap_diag_absdev_median": None,
            "onsite_overlap_diag_absdev_p95": None,
            "onsite_overlap_diag_absdev_max": None,
            "onsite_overlap_diag_count": 0,
            "onsite_overlap_diag_invalid_count": 0,
            "overlap_padding_diag_count": 0,
        }
    block_dim = arr.shape[1]
    nao = _infer_nao_max(block_dim)
    mats = arr.reshape(arr.shape[0], nao, nao)
    z_arr = np.asarray(z, dtype=np.int64).reshape(-1)
    rows = max(0, min(int(z_arr.size), int(mats.shape[0])))
    if rows == 0:
        return {
            "overlap_padding_ratio": 0.0,
            "onsite_overlap_diag_invalid_ratio": 0.0,
            "onsite_overlap_diag_absdev_median": None,
            "onsite_overlap_diag_absdev_p95": None,
            "onsite_overlap_diag_absdev_max": None,
            "onsite_overlap_diag_count": 0,
            "onsite_overlap_diag_invalid_count": 0,
            "overlap_padding_diag_count": 0,
        }

    basis_def = basis.get_basis_def(nao, ham_type=ham_type)
    valid_diag_values: list[np.ndarray] = []
    valid_absdev_values: list[np.ndarray] = []
    invalid_count = 0
    real_diag_count = 0
    padding_diag_count = 0

    for idx in range(rows):
        atom_z = int(z_arr[idx])
        valid_orbitals = np.asarray(basis_def[atom_z], dtype=np.int64)
        diag = np.diagonal(mats[idx], axis1=0, axis2=1).astype(np.float64, copy=False)
        valid_diag = diag[valid_orbitals]
        real_diag_count += int(valid_diag.size)
        invalid = np.logical_or(~np.isfinite(valid_diag), valid_diag <= float(invalid_eps))
        invalid_count += int(np.count_nonzero(invalid))
        finite_valid_diag = valid_diag[np.isfinite(valid_diag)]
        if finite_valid_diag.size:
            valid_diag_values.append(finite_valid_diag)
            valid_absdev_values.append(np.abs(finite_valid_diag - 1.0))

        full_mask = np.zeros(nao, dtype=bool)
        full_mask[valid_orbitals] = True
        padding_diag_count += int(np.count_nonzero(~full_mask))

    absdev = (
        np.concatenate(valid_absdev_values, axis=0).astype(np.float64, copy=False)
        if valid_absdev_values
        else np.asarray([], dtype=np.float64)
    )
    padded_diag_total = int(rows * nao)
    return {
        "overlap_padding_ratio": (
            float(padding_diag_count / padded_diag_total) if padded_diag_total else 0.0
        ),
        "onsite_overlap_diag_invalid_ratio": (
            float(invalid_count / real_diag_count) if real_diag_count else 0.0
        ),
        "onsite_overlap_diag_absdev_median": float(np.median(absdev)) if absdev.size else None,
        "onsite_overlap_diag_absdev_p95": float(np.percentile(absdev, 95)) if absdev.size else None,
        "onsite_overlap_diag_absdev_max": float(np.max(absdev)) if absdev.size else None,
        "onsite_overlap_diag_count": int(real_diag_count),
        "onsite_overlap_diag_invalid_count": int(invalid_count),
        "overlap_padding_diag_count": int(padding_diag_count),
    }
