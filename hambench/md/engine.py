from __future__ import annotations

"""Runtime helpers for executing one MD expansion job with LAMMPS+MACE."""

import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .spec import (
    DEFAULT_MD_ACTIVATE_COMMAND,
    DEFAULT_MD_LAMMPS_EXEC,
    DEFAULT_MD_POTENTIAL_MODEL,
    DEFAULT_MD_POTENTIAL_NAME,
    DEFAULT_MD_PYTHONPATH,
    DEFAULT_MD_SNAPSHOT_COUNT,
    DEFAULT_MD_SNAPSHOT_INTERVAL_STEPS,
    DEFAULT_MD_TIMESTEP_FS,
    DEFAULT_MD_WARMUP_STEPS,
    format_snapshot_label,
    format_temperature_label,
)

MD_REPORT_FILENAME = "md_report.json"
MD_FAILURE_FILENAME = "md_failed.json"

@dataclass(frozen=True)
class MDConfig:
    """Normalized runtime parameters for one MD simulation job."""

    temperature: float
    temperature_index: int
    seed: int
    timestep_fs: float = DEFAULT_MD_TIMESTEP_FS
    warmup_steps: int = DEFAULT_MD_WARMUP_STEPS
    snapshot_interval_steps: int = DEFAULT_MD_SNAPSHOT_INTERVAL_STEPS
    snapshot_count: int = DEFAULT_MD_SNAPSHOT_COUNT
    lammps_exec: Path = DEFAULT_MD_LAMMPS_EXEC
    potential_model_path: Path = DEFAULT_MD_POTENTIAL_MODEL
    activate_command: str = DEFAULT_MD_ACTIVATE_COMMAND
    pythonpath: str | None = DEFAULT_MD_PYTHONPATH
    potential_name: str = DEFAULT_MD_POTENTIAL_NAME


def _pythonpath_entries(pythonpath: str | None) -> list[Path]:
    if pythonpath in (None, ""):
        return []
    out: list[Path] = []
    for raw in str(pythonpath).split(":"):
        text = raw.strip()
        if not text:
            continue
        out.append(Path(text).expanduser().resolve())
    return out


def _coerce_numeric(value: Any, *, field: str) -> float:
    if value is None:
        raise ValueError(f"missing numeric value for {field}")
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


@lru_cache(maxsize=8)
def _load_potential_metadata(model_path: str, pythonpath: str | None) -> dict[str, float]:
    """Inspect the MACE potential to derive cutoffs needed by the LAMMPS input."""
    import torch

    added_paths: list[str] = []
    for entry in reversed(_pythonpath_entries(pythonpath)):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)
            added_paths.append(text)

    try:
        model = torch.load(model_path, map_location="cpu", weights_only=False)
    finally:
        for text in reversed(added_paths):
            try:
                sys.path.remove(text)
            except ValueError:
                pass

    wrapper = getattr(model, "model", model)
    cutoff_distance = None
    for candidate in (
        getattr(wrapper, "r_max", None),
        getattr(model, "r_max", None),
    ):
        if candidate is None:
            continue
        cutoff_distance = _coerce_numeric(candidate, field="r_max")
        break
    if cutoff_distance is None:
        rcutfac = getattr(model, "rcutfac", None)
        if rcutfac is not None:
            cutoff_distance = 2.0 * _coerce_numeric(rcutfac, field="rcutfac")
    if cutoff_distance is None or cutoff_distance <= 0.0:
        raise ValueError(f"failed to determine MACE cutoff distance from {model_path}")

    num_interactions = 1
    for candidate in (
        getattr(wrapper, "num_interactions", None),
        getattr(model, "num_interactions", None),
    ):
        if candidate is None:
            continue
        num_interactions = max(1, int(round(_coerce_numeric(candidate, field="num_interactions"))))
        break

    neighbor_skin = 1.0
    return {
        "cutoff_distance": float(cutoff_distance),
        "num_interactions": float(num_interactions),
        "neighbor_skin": neighbor_skin,
        "communication_cutoff": float(cutoff_distance * num_interactions + neighbor_skin),
    }


def run_md_simulation(
    *,
    structure_path: Path,
    output_dir: Path,
    config: MDConfig,
) -> dict[str, Any]:
    """Run one temperature trajectory and return all sampled MD snapshots."""
    from ase import Atoms  # type: ignore[import-not-found]
    from ase.data import atomic_numbers  # type: ignore[import-not-found]
    from ase.io.lammpsdata import read_lammps_data, write_lammps_data  # type: ignore[import-not-found]
    from pymatgen.core import Structure  # type: ignore[import-not-found]
    from pymatgen.io.vasp import Poscar  # type: ignore[import-not-found]

    from ..runner.prepare import _load_pymatgen_structure_any

    structure_path = structure_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not structure_path.exists():
        raise FileNotFoundError(f"md structure not found: {structure_path}")
    if not config.lammps_exec.exists():
        raise FileNotFoundError(f"md lammps executable not found: {config.lammps_exec}")
    if not config.potential_model_path.exists():
        raise FileNotFoundError(f"md potential model not found: {config.potential_model_path}")
    if int(config.warmup_steps) < 0:
        raise ValueError(f"md warmup_steps must be >= 0, got: {config.warmup_steps}")
    if int(config.snapshot_interval_steps) <= 0:
        raise ValueError(
            f"md snapshot_interval_steps must be > 0, got: {config.snapshot_interval_steps}"
        )
    if int(config.snapshot_count) <= 0:
        raise ValueError(f"md snapshot_count must be > 0, got: {config.snapshot_count}")
    potential_metadata = _load_potential_metadata(
        str(config.potential_model_path.resolve()),
        config.pythonpath,
    )

    structure = _load_pymatgen_structure_any(structure_path)
    lattice = np.asarray(structure.lattice.matrix, dtype=np.float64)
    species = [str(site.specie.symbol) for site in structure]
    positions = np.asarray(structure.cart_coords, dtype=np.float64)
    unique_species = list(dict.fromkeys(species))

    atoms = Atoms(symbols=species, positions=positions, cell=lattice, pbc=True)

    data_path = output_dir / "structure.data"
    input_path = output_dir / "in.lammps"
    log_path = output_dir / "lammps.log"
    stdout_path = output_dir / "lammps.stdout"
    stderr_path = output_dir / "lammps.stderr"
    report_path = output_dir / MD_REPORT_FILENAME
    snapshots_root = output_dir / "snapshots"
    snapshot_entries: list[dict[str, Any]] = []
    snapshot_data_paths: list[Path] = []
    for snapshot_index in range(int(config.snapshot_count)):
        snapshot_label = format_snapshot_label(snapshot_index, snapshot_count=int(config.snapshot_count))
        snapshot_dir = snapshots_root / snapshot_label
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        final_data_path = snapshot_dir / "final.data"
        final_structure_path = snapshot_dir / "POSCAR"
        snapshot_data_paths.append(final_data_path)
        snapshot_entries.append(
            {
                "snapshot_index": int(snapshot_index),
                "snapshot_label": snapshot_label,
                "data_path": str(final_data_path.resolve()),
                "structure_path": str(final_structure_path.resolve()),
                "output_dir": str(snapshot_dir.resolve()),
            }
        )

    with data_path.open("w", encoding="utf-8") as fh:
        write_lammps_data(
            fh,
            atoms,
            specorder=unique_species,
            masses=True,
            units="metal",
            atom_style="atomic",
        )

    input_path.write_text(
        _render_lammps_input(
            data_path=data_path,
            snapshot_data_paths=snapshot_data_paths,
            potential_model_path=config.potential_model_path,
            temperature=config.temperature,
            seed=config.seed,
            timestep_fs=config.timestep_fs,
            warmup_steps=config.warmup_steps,
            snapshot_interval_steps=config.snapshot_interval_steps,
            species_order=unique_species,
            cutoff_distance=float(potential_metadata["cutoff_distance"]),
            neighbor_skin=float(potential_metadata["neighbor_skin"]),
            communication_cutoff=float(potential_metadata["communication_cutoff"]),
        ),
        encoding="utf-8",
    )

    patch_dir = _write_python_patch(output_dir, pythonpath=config.pythonpath)
    original_module_path = _resolve_original_mace_lammps_mliap(config.pythonpath)
    if original_module_path is None:
        raise ImportError("failed to locate original mace.calculators.lammps_mliap_mace module")
    env = _build_lammps_env(
        patch_dir=patch_dir,
        pythonpath=config.pythonpath,
        original_module_path=original_module_path,
    )

    command = _render_shell_command(
        lammps_exec=config.lammps_exec,
        input_path=input_path,
        log_path=log_path,
        activate_command=config.activate_command,
    )
    started_at = time.time()
    with stdout_path.open("w", encoding="utf-8") as stdout_fh, stderr_path.open("w", encoding="utf-8") as stderr_fh:
        process = subprocess.run(
            ["bash", "-lc", command],
            cwd=output_dir,
            env=env,
            stdout=stdout_fh,
            stderr=stderr_fh,
            check=False,
        )
    duration_sec = float(time.time() - started_at)
    if process.returncode != 0:
        raise RuntimeError(
            "lammps md failed "
            f"(returncode={process.returncode}, stdout={stdout_path}, stderr={stderr_path}, log={log_path})"
        )

    z_of_type = {index + 1: atomic_numbers[symbol] for index, symbol in enumerate(unique_species)}
    for snapshot in snapshot_entries:
        final_data_path = Path(str(snapshot["data_path"])).expanduser().resolve()
        final_structure_path = Path(str(snapshot["structure_path"])).expanduser().resolve()
        if not final_data_path.exists():
            raise RuntimeError(f"lammps md finished without snapshot data file: {final_data_path}")
        final_atoms = read_lammps_data(
            str(final_data_path),
            Z_of_type=z_of_type,
            sort_by_id=True,
            units="metal",
            atom_style="atomic",
        )
        final_structure = Structure(
            lattice=np.asarray(final_atoms.cell.array, dtype=np.float64),
            species=final_atoms.get_chemical_symbols(),
            coords=np.asarray(final_atoms.positions, dtype=np.float64),
            coords_are_cartesian=True,
        )
        Poscar(final_structure).write_file(str(final_structure_path))

    report = {
        "temperature": float(config.temperature),
        "temperature_index": int(config.temperature_index),
        "temperature_label": format_temperature_label(config.temperature),
        "seed": int(config.seed),
        "timestep_fs": float(config.timestep_fs),
        "warmup_steps": int(config.warmup_steps),
        "snapshot_interval_steps": int(config.snapshot_interval_steps),
        "snapshot_count": int(config.snapshot_count),
        "duration_sec": duration_sec,
        "potential_name": config.potential_name,
        "potential_model_path": str(config.potential_model_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "snapshots": snapshot_entries,
        "artifacts": {
            "md_input_structure": str(structure_path.resolve()),
            "md_lammps_data": str(data_path.resolve()),
            "md_lammps_input": str(input_path.resolve()),
            "md_lammps_log": str(log_path.resolve()),
            "md_stdout": str(stdout_path.resolve()),
            "md_stderr": str(stderr_path.resolve()),
            "md_snapshots_dir": str(snapshots_root.resolve()),
            "md_report": str(report_path.resolve()),
        },
    }
    _write_json_payload(report_path, report)
    return report


def load_md_report(report_path: Path) -> dict[str, Any]:
    """Load one shared MD report written by ``run_md_simulation``."""
    return dict(json.loads(report_path.read_text(encoding="utf-8")))


def build_md_case_result(
    report: Mapping[str, Any],
    *,
    snapshot_index: int,
    case_id: str,
) -> dict[str, Any]:
    """Project a shared MD report onto one workflow-specific snapshot result."""
    snapshots_raw = report.get("snapshots")
    if not isinstance(snapshots_raw, Sequence) or not snapshots_raw:
        raise ValueError("md report does not contain any snapshots")

    selected: Mapping[str, Any] | None = None
    for item in snapshots_raw:
        if not isinstance(item, Mapping):
            continue
        if int(item.get("snapshot_index", -1)) == int(snapshot_index):
            selected = item
            break
    if selected is None:
        raise ValueError(
            f"md report missing snapshot_index={snapshot_index}; available={len(snapshots_raw)}"
        )

    artifacts = dict(report.get("artifacts") or {})
    output_dir = report.get("output_dir")
    if output_dir not in (None, ""):
        artifacts.setdefault("md_report", str(Path(str(output_dir)).expanduser().resolve() / MD_REPORT_FILENAME))
    if selected.get("data_path") is not None:
        artifacts["md_snapshot_data"] = str(selected.get("data_path"))
    if selected.get("structure_path") is not None:
        artifacts["md_structure"] = str(selected.get("structure_path"))
    if selected.get("output_dir") is not None:
        artifacts["md_snapshot_dir"] = str(selected.get("output_dir"))

    result: dict[str, Any] = {
        "case_id": str(case_id),
        "structure_path": str(selected.get("structure_path") or ""),
        "snapshot_index": int(selected.get("snapshot_index", snapshot_index)),
        "snapshot_label": str(
            selected.get("snapshot_label")
            or format_snapshot_label(snapshot_index, snapshot_count=int(report.get("snapshot_count", 1) or 1))
        ),
        "artifacts": artifacts,
    }
    for key in (
        "temperature",
        "temperature_index",
        "temperature_label",
        "seed",
        "timestep_fs",
        "warmup_steps",
        "snapshot_interval_steps",
        "snapshot_count",
        "duration_sec",
        "potential_name",
        "potential_model_path",
        "output_dir",
    ):
        if report.get(key) is not None:
            result[key] = report.get(key)
    return result


def _write_json_payload(path: Path, payload: Mapping[str, Any]) -> None:
    temp_path = path.with_suffix(f"{path.suffix}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(path)


def _build_lammps_env(
    *,
    patch_dir: Path,
    pythonpath: str | None,
    original_module_path: Path,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env = dict(base_env or os.environ)
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["OMP_NUM_THREADS"] = str(env.get("SLURM_CPUS_PER_TASK") or env.get("OMP_NUM_THREADS") or "1")
    env.setdefault("OMP_PROC_BIND", "spread")
    env.setdefault("OMP_PLACES", "threads")
    env["MACE_ALLOW_CPU"] = "true"
    env["MACE_FORCE_CPU"] = "true"
    env["HAMBENCH_MD_ORIG_MACE_LAMMPS_MLIAP"] = str(original_module_path)
    existing = str(env.get("PYTHONPATH", "")).strip()
    pieces = [str(patch_dir)]
    if pythonpath:
        pieces.extend(str(item) for item in _pythonpath_entries(pythonpath))
    if existing:
        pieces.append(existing)
    env["PYTHONPATH"] = ":".join(pieces)
    return env


def _render_lammps_input(
    *,
    data_path: Path,
    snapshot_data_paths: Sequence[Path],
    potential_model_path: Path,
    temperature: float,
    seed: int,
    timestep_fs: float,
    warmup_steps: int,
    snapshot_interval_steps: int,
    species_order: Sequence[str],
    cutoff_distance: float,
    neighbor_skin: float,
    communication_cutoff: float,
) -> str:
    timestep_ps = float(timestep_fs) / 1000.0
    thermostat_damp_ps = max(0.1, timestep_ps * 100.0)
    total_steps = int(warmup_steps) + int(snapshot_interval_steps) * len(snapshot_data_paths)
    thermo_interval = max(1, min(100, total_steps))
    elements = " ".join(species_order)
    lines = [
        "units           metal",
        "atom_style      atomic",
        "boundary        p p p",
        "newton          on",
        "",
        f"read_data       {data_path.name}",
        "",
        f"neighbor        {float(neighbor_skin):.6f} bin",
        "neigh_modify    every 1 delay 0 check yes",
        f"comm_modify     cutoff {float(communication_cutoff):.6f}",
        "",
        f"pair_style      mliap unified {potential_model_path} 1",
        f"pair_coeff      * * {elements}",
        "",
        "thermo_style    custom step atoms temp pe etotal press",
        f"thermo          {thermo_interval}",
        "thermo_modify   flush yes",
        "",
        f"velocity        all create {float(temperature):.6f} {int(seed)} mom yes rot yes dist gaussian",
        f"fix             md all nvt temp {float(temperature):.6f} {float(temperature):.6f} {thermostat_damp_ps:.6f}",
        f"timestep        {timestep_ps:.6f}",
    ]
    if int(warmup_steps) > 0:
        lines.append(f"run             {int(warmup_steps)}")
    for snapshot_data_path in snapshot_data_paths:
        lines.append(f"run             {int(snapshot_interval_steps)}")
        lines.append(f"write_data      {snapshot_data_path.as_posix()}")
    lines.extend(
        [
            "",
            "unfix           md",
            f"print           \"MACE cutoff={float(cutoff_distance):.6f} comm_cutoff={float(communication_cutoff):.6f}\"",
            "",
        ]
    )
    return "\n".join(lines)


def _render_shell_command(
    *,
    lammps_exec: Path,
    input_path: Path,
    log_path: Path,
    activate_command: str | None,
) -> str:
    parts: list[str] = ["set -eo pipefail"]
    if activate_command:
        parts.append(str(activate_command))
    parts.append(
        " ".join(
            [
                shlex.quote(str(lammps_exec)),
                "-in",
                shlex.quote(input_path.name),
                "-log",
                shlex.quote(log_path.name),
            ]
        )
    )
    return " && ".join(parts)


def _resolve_original_mace_lammps_mliap(pythonpath: str | None) -> Path | None:
    for base in _pythonpath_entries(pythonpath):
        candidate = base / "mace" / "calculators" / "lammps_mliap_mace.py"
        if candidate.exists():
            return candidate
    return None


def _write_python_patch(output_dir: Path, *, pythonpath: str | None) -> Path:
    patch_dir = output_dir / "python_patch"
    (patch_dir / "mace" / "calculators").mkdir(parents=True, exist_ok=True)
    (patch_dir / "sitecustomize.py").write_text(
        "\n".join(
            [
                "def _patch_mace_lammps_exchange():",
                "    try:",
                "        import torch",
                "        from mace.tools import utils as mace_utils",
                "    except Exception:",
                "        return",
                "    if getattr(mace_utils, 'LAMMPS_MP', None) is None:",
                "        return",
                "    class _PatchedLAMMPSMP(torch.autograd.Function):",
                "        @staticmethod",
                "        def forward(ctx, feats, data):",
                "            ctx.vec_len = feats.shape[-1]",
                "            ctx.data = data",
                "            if hasattr(data, 'forward_exchange'):",
                "                out = torch.empty_like(feats)",
                "                data.forward_exchange(feats, out, ctx.vec_len)",
                "                return out",
                "            return feats",
                "        @staticmethod",
                "        def backward(ctx, grad):",
                "            data = getattr(ctx, 'data', None)",
                "            if data is not None and hasattr(data, 'reverse_exchange'):",
                "                gout = torch.empty_like(grad)",
                "                data.reverse_exchange(grad, gout, ctx.vec_len)",
                "                return gout, None",
                "            return grad, None",
                "    mace_utils.LAMMPS_MP = _PatchedLAMMPSMP",
                "    try:",
                "        import mace.modules.blocks as mace_blocks",
                "    except Exception:",
                "        return",
                "    mace_blocks.LAMMPS_MP = _PatchedLAMMPSMP",
                "",
                "_patch_mace_lammps_exchange()",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (patch_dir / "mace" / "__init__.py").write_text(
        "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n",
        encoding="utf-8",
    )
    (patch_dir / "mace" / "calculators" / "__init__.py").write_text(
        "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n",
        encoding="utf-8",
    )
    (patch_dir / "mace" / "calculators" / "lammps_mliap_mace.py").write_text(
        "\n".join(
            [
                "from __future__ import annotations",
                "",
                "import importlib.util",
                "import os",
                "import pathlib",
                "import sys",
                "",
                "import torch",
                "",
                "_ORIG = os.environ.get('HAMBENCH_MD_ORIG_MACE_LAMMPS_MLIAP', '').strip()",
                "if not _ORIG:",
                "    raise ImportError('HAMBENCH_MD_ORIG_MACE_LAMMPS_MLIAP is not set')",
                "_orig_path = pathlib.Path(_ORIG)",
                "if not _orig_path.exists():",
                "    raise ImportError(f'original lammps_mliap_mace not found: {_orig_path}')",
                "_spec = importlib.util.spec_from_file_location('_hambench_orig_mace_lammps_mliap', _orig_path)",
                "if _spec is None or _spec.loader is None:",
                "    raise ImportError(f'failed to load original lammps_mliap_mace: {_orig_path}')",
                "_mod = importlib.util.module_from_spec(_spec)",
                "sys.modules.setdefault('_hambench_orig_mace_lammps_mliap', _mod)",
                "_spec.loader.exec_module(_mod)",
                "for _name in dir(_mod):",
                "    if _name == 'LAMMPS_MLIAP_MACE':",
                "        continue",
                "    globals()[_name] = getattr(_mod, _name)",
                "",
                "def _env_bool(name: str, default: bool) -> bool:",
                "    raw = os.environ.get(name)",
                "    if raw is None:",
                "        return bool(default)",
                "    return str(raw).strip().lower() in {'1', 'true', 'yes', 'on', 't'}",
                "",
                "class LAMMPS_MLIAP_MACE(_mod.LAMMPS_MLIAP_MACE):",
                "    def _initialize_device(self, data):",
                "        using_kokkos = 'kokkos' in data.__class__.__module__.lower()",
                "        force_cpu = _env_bool('MACE_FORCE_CPU', getattr(getattr(self, 'config', None), 'force_cpu', False))",
                "        allow_cpu = _env_bool('MACE_ALLOW_CPU', getattr(getattr(self, 'config', None), 'allow_cpu', False))",
                "        if using_kokkos and not force_cpu:",
                "            device = torch.as_tensor(data.elems).device",
                "            if device.type == 'cpu' and not allow_cpu:",
                "                raise ValueError('GPU requested but tensor is on CPU. Set MACE_ALLOW_CPU=true to allow CPU computation.')",
                "        else:",
                "            device = torch.device('cpu')",
                "        self.device = device",
                "        self.model = self.model.to(device)",
                "        self.initialized = True",
                "",
                "    def _update_lammps_data(self, data, atom_energies, pair_forces, natoms):",
                "        if self.dtype == torch.float32:",
                "            pair_forces = pair_forces.double()",
                "        pair_forces = pair_forces.detach()",
                "        atom_energies_real = atom_energies[:natoms].detach()",
                "        try:",
                "            eatoms = torch.as_tensor(data.eatoms)",
                "        except Exception:",
                "            eatoms = None",
                "        if eatoms is not None:",
                "            eatoms.copy_(atom_energies_real)",
                "        data.energy = atom_energies_real.sum().item()",
                "        updater = getattr(data, 'update_pair_forces', None)",
                "        if updater is not None:",
                "            try:",
                "                updater(pair_forces)",
                "            except TypeError:",
                "                updater(pair_forces.detach().cpu().numpy())",
                "            return",
                "        if getattr(self.device, 'type', 'cpu') == 'cpu' and hasattr(data, 'update_pair_forces_cpu'):",
                "            data.update_pair_forces_cpu(pair_forces)",
                "            return",
                "        if hasattr(data, 'update_pair_forces_gpu'):",
                "            data.update_pair_forces_gpu(pair_forces)",
                "            return",
                "        raise AttributeError('LAMMPS data object does not expose pair-force updater')",
                "",
                "__all__ = getattr(_mod, '__all__', [name for name in globals() if not name.startswith('_')])",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return patch_dir
