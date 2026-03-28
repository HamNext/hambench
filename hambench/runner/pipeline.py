from __future__ import annotations

"""Shared workflow-side helpers for comparison metrics and report aggregation.

This file contains the pure-Python utilities that sit between raw stage outputs
and the final user-visible comparisons, plots, and report summaries.
"""

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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

    # Invalid orbital-pair positions stay as NaN so every downstream consumer can
    # distinguish "masked out by basis alignment" from "real zero error".
    abs_error = np.full(dft_h.shape, np.nan, dtype=np.float32)
    rel_error = np.full(dft_h.shape, np.nan, dtype=np.float32)
    diff = np.abs(pred_h - dft_h).astype(np.float32, copy=False)
    denom = np.maximum(np.abs(dft_h), np.float32(relative_floor)).astype(np.float32, copy=False)
    abs_error[valid_mask] = diff[valid_mask]
    rel_error[valid_mask] = (diff / denom)[valid_mask]

    valid_abs = abs_error[valid_mask]
    valid_rel = rel_error[valid_mask]
    if valid_abs.size == 0:
        raise ValueError("no valid matrix elements found after basis alignment")

    atom_num = int(len(z))
    row_kind = np.arange(dft_h.shape[0]) < atom_num
    on_site_mask = valid_mask.copy()
    on_site_mask[~row_kind, :] = False
    off_site_mask = valid_mask.copy()
    off_site_mask[row_kind, :] = False

    metrics = {
        "enabled": True,
        "relative_error_floor": float(relative_floor),
        "nao_max": int(nao_max),
        "rows": int(dft_h.shape[0]),
        "valid_elements": int(valid_abs.size),
        "on_site_valid_elements": int(np.count_nonzero(on_site_mask)),
        "off_site_valid_elements": int(np.count_nonzero(off_site_mask)),
        "absolute_error_sum": float(np.sum(valid_abs, dtype=np.float64)),
        "absolute_error_squared_sum": float(np.sum(np.square(valid_abs.astype(np.float64), dtype=np.float64))),
        "relative_error_sum": float(np.sum(valid_rel, dtype=np.float64)),
        "absolute_error_mae": float(np.mean(valid_abs)),
        "absolute_error_rmse": float(np.sqrt(np.mean(valid_abs**2))),
        "absolute_error_max": float(np.max(valid_abs)),
        "relative_error_mean": float(np.mean(valid_rel)),
        "relative_error_median": float(np.median(valid_rel)),
        "relative_error_p95": float(np.percentile(valid_rel, 95)),
        "relative_error_max": float(np.max(valid_rel)),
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
        valid_mask=valid_mask.astype(np.uint8),
        absolute_error=abs_error.astype(np.float32),
        relative_error=rel_error.astype(np.float32),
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
            predicted_hamiltonian=pred_h,
            valid_mask=valid_mask,
            atom_num=atom_num,
            out_path=heatmap_path,
        )
    except Exception as exc:
        result["heatmap_error"] = str(exc)
    else:
        result["heatmap_path"] = heatmap_path
    try:
        _write_hamiltonian_scatter_plot(
            dft_hamiltonian=dft_h,
            predicted_hamiltonian=pred_h,
            valid_mask=valid_mask,
            out_path=scatter_path,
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
        (axes[1], pred, "HamNext Hamiltonian"),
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
    ax.set_ylabel("HamNext Hamiltonian matrix element")
    ax.set_title(f"Hamiltonian Scatter ({x.size} valid elements)")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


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


def _write_band_comparison_plot(*, predicted_band_dir: Path, dft_band_dir: Path, out_path: Path) -> Path:
    pred = _load_band_plot_payload(predicted_band_dir)
    dft = _load_band_plot_payload(dft_band_dir)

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
    axes[0].set_ylabel(r"E - E$_F$ (eV)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _write_band_overlay_plot(*, predicted_band_dir: Path, dft_band_dir: Path, out_path: Path) -> Path:
    """Write a single-axis overlay plot comparing HamNext and DFT band structures."""
    pred = _load_band_plot_payload(predicted_band_dir)
    dft = _load_band_plot_payload(dft_band_dir)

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
    ax.set_ylabel(r"E - E$_F$ (eV)")
    ax.set_xlabel("High Symmetry Points")
    _apply_band_axis_ticks(ax, pred, fallback=dft)

    pred_gap = pred.get("band_gap")
    dft_gap = dft.get("band_gap")
    if pred_gap is not None and dft_gap is not None:
        ax.set_title(f"HamNext vs DFT\nGap(HamNext) = {float(pred_gap):.4f} eV, Gap(DFT) = {float(dft_gap):.4f} eV")
    else:
        ax.set_title("HamNext vs DFT")
    ax.legend(loc="best", frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _compare_with_dft_berry_curvature(
    *,
    predicted_berry_dir: Path,
    dft_berry_dir: Path,
    out_dir: Path,
    slice_kz: float = 0.0,
    decimals: int = 8,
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


def _load_band_plot_payload(band_dir: Path) -> dict[str, Any]:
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
    bands_shifted = bands - fermi
    band_min = np.min(bands_shifted, axis=0)
    band_max = np.max(bands_shifted, axis=0)
    occ_band_count = int(np.sum(band_max < 0.0))
    vbm_shift = band_info.get("vbm")
    cbm_shift = band_info.get("cbm")
    if vbm_shift is not None:
        vbm_shift = float(vbm_shift) - fermi
    if cbm_shift is not None:
        cbm_shift = float(cbm_shift) - fermi

    return {
        "band_dir": str(band_dir),
        "bands_shifted": bands_shifted,
        "x_coor": x_coor,
        "segments": segments,
        "labels": high_symmetry["labels"],
        "label_x": high_symmetry["x"],
        "fermi_energy": fermi,
        "band_gap": band_info.get("band_gap"),
        "vbm_shift": vbm_shift,
        "cbm_shift": cbm_shift,
        "occ_band_count": occ_band_count,
        "band_min": band_min,
        "band_max": band_max,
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
        elif "eigenvalue of vbm" in key_norm:
            out["vbm"] = number
        elif "eigenvalue of cbm" in key_norm:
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
        ax.set_title(f"{title}\nGap = {float(band_gap):.4f} eV")
    ax.set_xlabel("High Symmetry Points")


def _compute_band_comparison_limits(
    pred: dict[str, Any],
    dft: dict[str, Any],
    *,
    frontier_margin_ev: float = 4.0,
    min_window_ev: float = 6.0,
    fallback_band_margin: int = 2,
) -> tuple[float, float]:
    frontier_values: list[float] = []
    for payload in (pred, dft):
        vbm_shift = payload.get("vbm_shift")
        cbm_shift = payload.get("cbm_shift")
        if vbm_shift is None or cbm_shift is None:
            continue
        frontier_values.extend([float(vbm_shift), float(cbm_shift)])

    if frontier_values:
        lower = min(frontier_values) - float(frontier_margin_ev)
        upper = max(frontier_values) + float(frontier_margin_ev)
        if (upper - lower) < float(min_window_ev):
            center = 0.5 * (upper + lower)
            half = 0.5 * float(min_window_ev)
            lower, upper = center - half, center + half
        return float(lower), float(upper)

    selected: list[np.ndarray] = []
    for payload in (pred, dft):
        bands_shifted = np.asarray(payload["bands_shifted"], dtype=np.float64)
        occ = int(payload.get("occ_band_count", 0))
        num_bands = int(bands_shifted.shape[1])
        if 0 < occ < num_bands:
            start = max(0, occ - int(fallback_band_margin))
            stop = min(num_bands, occ + int(fallback_band_margin))
            selected.append(bands_shifted[:, start:stop])
        else:
            selected.append(bands_shifted)

    finite = np.concatenate([arr[np.isfinite(arr)] for arr in selected if np.any(np.isfinite(arr))], axis=0)
    if finite.size == 0:
        raise ValueError("band comparison plot requires finite eigenvalues")

    lower = float(np.percentile(finite, 1))
    upper = float(np.percentile(finite, 99))
    padding = max(0.2, 0.08 * (upper - lower))
    return lower - padding, upper + padding


def _aggregate_p0_metrics(case_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate simple sanity metrics across all reported cases."""
    p0_items = [c.get("metrics", {}).get("p0", {}) for c in case_reports]
    total = len(p0_items) if p0_items else 1
    overlap_ratio = float(
        sum(float(item.get("overlap_anomaly_ratio", 0.0)) for item in p0_items) / total
    )
    return {
        "nan_count": int(sum(int(item.get("ham_nan", 0)) for item in p0_items)),
        "inf_count": int(sum(int(item.get("ham_inf", 0)) for item in p0_items)),
        "predict_fail_count": int(sum(int(item.get("predict_failed", 0)) for item in p0_items)),
        "band_fail_count": int(sum(int(item.get("band_failed", 0)) for item in p0_items)),
        "diag_fail_count": int(sum(int(item.get("diag_failed", 0)) for item in p0_items)),
        "overlap_anomaly_ratio": overlap_ratio,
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
    }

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
    metrics_only = [
        c.get("metrics", {}).get("dft_berry", {})
        for c in case_reports
        if c.get("metrics", {}).get("dft_berry", {}).get("enabled")
    ]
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


def _as_float_array(x: Any) -> np.ndarray:
    return np.asarray(_to_numpy(x), dtype=np.float32)


def _infer_nao_max(block_dim: int) -> int:
    root = int(round(block_dim ** 0.5))
    if root * root != block_dim:
        raise ValueError(f"cannot infer nao_max from block_dim={block_dim}")
    return root


def _overlap_anomaly_ratio(overlap: np.ndarray, *, onsite_rows: int | None = None) -> float:
    arr = np.asarray(overlap)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return 0.0
    block_dim = arr.shape[1]
    nao = _infer_nao_max(block_dim)
    mats = arr.reshape(arr.shape[0], nao, nao)
    rows = mats.shape[0] if onsite_rows is None else max(0, min(int(onsite_rows), mats.shape[0]))
    if rows == 0:
        return 0.0
    diag = np.diagonal(mats[:rows], axis1=1, axis2=2)
    bad = np.logical_or(~np.isfinite(diag), np.abs(diag) < 1e-12)
    return float(np.count_nonzero(bad) / bad.size) if bad.size else 0.0
