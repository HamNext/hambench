from __future__ import annotations

import math
import os
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from ..report.render import render_report_md
from .discovery import Case
from .utils import CmdResult, ensure_dir, python_exe, run_cmd, sha256_file, try_import, write_json, write_text


@dataclass(frozen=True)
class BandConfig:
    nk: int = 120
    auto_mode: bool = True
    # Minimal fallback path (two nodes) for smoke tests / when seekpath is missing.
    k_path: Optional[list[list[float]]] = None
    label: Optional[list[str]] = None

    def __post_init__(self) -> None:
        if self.k_path is None:
            object.__setattr__(self, "k_path", [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        if self.label is None:
            object.__setattr__(self, "label", ["$G$", "$X$"])


@dataclass(frozen=True)
class RunConfig:
    structures: Path
    model_path: Path
    out_dir: Path
    backend: str = "openmx"
    device: str = "cpu"
    force_nonsoc_only: bool = True
    band: BandConfig = field(default_factory=BandConfig)


def _find_hamgnn_repo_root() -> Path:
    """Locate HamGNN repo root for the in-repo baseline runner.

    In the long-term HamBench should call `hamnet` + `hamkit` APIs directly and
    not rely on this. For now we keep this helper to make the current HamGNN
    baseline runnable when HamBench lives inside the HamGNN tree.
    """
    env = os.environ.get("HAMGNN_REPO_ROOT")
    if env:
        return Path(env).expanduser().resolve()

    for p in Path(__file__).resolve().parents:
        if (p / "Uni-HamGNN" / "Uni-HamiltonianPredictor.py").is_file() and (p / "utils_openmx").is_dir():
            return p

    # Last resort: assume current working directory is the repo root.
    return Path.cwd().resolve()


def _infer_nao_max(graph_data_npz: Path) -> int:
    obj = np.load(graph_data_npz, allow_pickle=True)["graph"].item()
    if not obj:
        raise ValueError(f"Empty graph_data: {graph_data_npz}")
    data = next(iter(obj.values()))
    # data.Hon: [natoms, nao_max^2]
    nao_max2 = int(getattr(data, "Hon").shape[1])
    nao_max = int(round(math.sqrt(nao_max2)))
    if nao_max * nao_max != nao_max2:
        raise ValueError(f"Cannot infer nao_max from Hon dim={nao_max2} in {graph_data_npz}")
    return nao_max


def _count_nonfinite(arr: np.ndarray) -> dict[str, int]:
    nan = int(np.isnan(arr).sum())
    inf = int(np.isinf(arr).sum())
    return {"nan": nan, "inf": inf}


def _now_run_id() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


def _write_yaml(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf-8")


def _seekpath_available() -> bool:
    # KPathSeek in pymatgen requires `seekpath` at runtime.
    return try_import("seekpath")


def _run_uni_hamgnn_predict(
    *,
    repo_root: Path,
    model_pkl: Path,
    graph_data_npz: Path,
    out_dir: Path,
    device: str,
    force_nonsoc_only: bool,
    logs_dir: Path,
) -> tuple[Optional[Path], CmdResult]:
    ensure_dir(out_dir)
    ensure_dir(logs_dir)
    cfg = {
        "model_pkl_path": str(model_pkl),
        # Note: Uni-HamGNN currently names it *_dir but consumes it as a path.
        "non_soc_data_dir": str(graph_data_npz),
        "soc_data_dir": "",
        "force_nonsoc_only": bool(force_nonsoc_only),
        "output_dir": str(out_dir),
        "device": device,
        "calculate_mae": False,
    }
    cfg_path = out_dir / "uni_pred.yaml"
    _write_yaml(cfg_path, cfg)

    script = repo_root / "Uni-HamGNN" / "Uni-HamiltonianPredictor.py"
    cmd = [python_exe(), str(script), "--config", str(cfg_path)]
    res = run_cmd(
        cmd,
        cwd=repo_root,
        stdout_path=logs_dir / "uni_pred.stdout.log",
        stderr_path=logs_dir / "uni_pred.stderr.log",
    )
    pred_path = out_dir / "hamiltonian.npy"
    if res.returncode != 0 or not pred_path.is_file():
        return None, res
    return pred_path, res


def _run_openmx_band_cal(
    *,
    repo_root: Path,
    graph_data_npz: Path,
    hamiltonian_npy: Path,
    nao_max: int,
    out_dir: Path,
    case_id: str,
    band_cfg: BandConfig,
    logs_dir: Path,
) -> tuple[dict[str, Optional[Path]], CmdResult]:
    ensure_dir(out_dir)
    ensure_dir(logs_dir)

    auto_mode = bool(band_cfg.auto_mode)
    if auto_mode and not _seekpath_available():
        # Avoid hard failure in pymatgen KPathSeek
        auto_mode = False

    cfg: dict[str, Any] = {
        "nao_max": int(nao_max),
        "graph_data_path": str(graph_data_npz),
        "hamiltonian_path": str(hamiltonian_npy),
        "nk": int(band_cfg.nk),
        "save_dir": str(out_dir),
        "strcture_name": case_id,
        "soc_switch": False,
        "spin_colinear": False,
        "auto_mode": auto_mode,
        "Ham_type": "openmx",
    }
    if not auto_mode:
        cfg["k_path"] = band_cfg.k_path
        cfg["label"] = band_cfg.label

    cfg_path = out_dir / "band_cal.yaml"
    _write_yaml(cfg_path, cfg)

    # Use `-m` so the module can be resolved from repo_root as CWD.
    cmd = [python_exe(), "-m", "utils_openmx.band_cal", "--config", str(cfg_path)]
    res = run_cmd(
        cmd,
        cwd=repo_root,
        stdout_path=logs_dir / "band_cal.stdout.log",
        stderr_path=logs_dir / "band_cal.stderr.log",
    )

    artifacts = {
        "band_png": (out_dir / "band_1.png") if (out_dir / "band_1.png").is_file() else None,
        "band_dat": (out_dir / "band_1.dat") if (out_dir / "band_1.dat").is_file() else None,
        "cif": (out_dir / f"{case_id}_1.cif") if (out_dir / f"{case_id}_1.cif").is_file() else None,
    }
    return artifacts, res


def run_bench(cfg: RunConfig, cases: list[Case]) -> dict[str, Any]:
    run_id = _now_run_id()
    repo_root = _find_hamgnn_repo_root()

    out_dir = cfg.out_dir.expanduser().resolve()
    ensure_dir(out_dir)

    meta_dir = out_dir / "meta"
    artifacts_dir = out_dir / "artifacts"
    ensure_dir(meta_dir)
    ensure_dir(artifacts_dir)

    model_info = {
        "path": str(cfg.model_path),
        "name": cfg.model_path.name,
        "sha256": sha256_file(cfg.model_path) if cfg.model_path.is_file() else None,
    }

    report: dict[str, Any] = {
        "run_id": run_id,
        "schema_version": "0.1.0",
        "backend": cfg.backend,
        "model": model_info,
        "summary": {"total": len(cases), "success": 0, "failed": 0},
        "metrics": {
            "p0": {
                "nan_count": 0,
                "inf_count": 0,
                "predict_fail_count": 0,
                "band_fail_count": 0,
                "diag_fail_count": 0,
            },
            "p1": {},
        },
        "cases": [],
    }

    write_json(
        meta_dir / "run_config.json",
        {
            "structures": str(cfg.structures),
            "model_path": str(cfg.model_path),
            "out_dir": str(cfg.out_dir),
            "backend": cfg.backend,
            "device": cfg.device,
            "force_nonsoc_only": cfg.force_nonsoc_only,
            "band": {
                "nk": cfg.band.nk,
                "auto_mode": cfg.band.auto_mode,
                "k_path": cfg.band.k_path,
                "label": cfg.band.label,
            },
            "repo_root": str(repo_root),
        },
    )

    for case in cases:
        case_art_dir = artifacts_dir / case.case_id
        logs_dir = case_art_dir / "logs"
        ham_out_dir = case_art_dir / "hamiltonian_output"
        phys_out_dir = case_art_dir / "physics"
        ensure_dir(logs_dir)
        ensure_dir(ham_out_dir)
        ensure_dir(phys_out_dir)

        case_rec: dict[str, Any] = {
            "case_id": case.case_id,
            "case_dir": str(case.case_dir),
            "structure_file": str(case.structure_file) if case.structure_file else None,
            "graph_data_npz": str(case.graph_data_npz),
            "status": "failed",
            "errors": [],
            "artifacts": {},
            "metrics": {"p0": {}},
            "timing_sec": {},
        }

        try:
            nao_max = _infer_nao_max(case.graph_data_npz)
            case_rec["nao_max"] = nao_max

            pred_path, pred_res = _run_uni_hamgnn_predict(
                repo_root=repo_root,
                model_pkl=cfg.model_path,
                graph_data_npz=case.graph_data_npz,
                out_dir=ham_out_dir,
                device=cfg.device,
                force_nonsoc_only=cfg.force_nonsoc_only,
                logs_dir=logs_dir,
            )
            case_rec["timing_sec"]["predict"] = pred_res.wall_time_sec
            case_rec["artifacts"]["predict_stdout"] = str(pred_res.stdout_path) if pred_res.stdout_path else None
            case_rec["artifacts"]["predict_stderr"] = str(pred_res.stderr_path) if pred_res.stderr_path else None
            if pred_path is None:
                case_rec["errors"].append(
                    {"step": "predict", "returncode": pred_res.returncode, "message": "Uni-HamGNN prediction failed"}
                )
                report["metrics"]["p0"]["predict_fail_count"] += 1
                report["summary"]["failed"] += 1
                report["cases"].append(case_rec)
                continue

            case_rec["artifacts"]["hamiltonian_npy"] = str(pred_path)

            h = np.load(pred_path)
            nonfinite = _count_nonfinite(h)
            case_rec["metrics"]["p0"]["ham_nan"] = nonfinite["nan"]
            case_rec["metrics"]["p0"]["ham_inf"] = nonfinite["inf"]
            report["metrics"]["p0"]["nan_count"] += nonfinite["nan"]
            report["metrics"]["p0"]["inf_count"] += nonfinite["inf"]

            band_dir = phys_out_dir / "band"
            band_art, band_res = _run_openmx_band_cal(
                repo_root=repo_root,
                graph_data_npz=case.graph_data_npz,
                hamiltonian_npy=pred_path,
                nao_max=nao_max,
                out_dir=band_dir,
                case_id=case.case_id,
                band_cfg=cfg.band,
                logs_dir=logs_dir,
            )
            case_rec["timing_sec"]["band"] = band_res.wall_time_sec
            case_rec["artifacts"]["band_stdout"] = str(band_res.stdout_path) if band_res.stdout_path else None
            case_rec["artifacts"]["band_stderr"] = str(band_res.stderr_path) if band_res.stderr_path else None
            case_rec["artifacts"].update({k: str(v) if v else None for k, v in band_art.items()})

            if band_res.returncode != 0:
                report["metrics"]["p0"]["band_fail_count"] += 1
                report["metrics"]["p0"]["diag_fail_count"] += 1
                case_rec["errors"].append({"step": "band", "returncode": band_res.returncode, "message": "band_cal failed"})
                report["summary"]["failed"] += 1
                report["cases"].append(case_rec)
                continue

            case_rec["status"] = "success"
            report["summary"]["success"] += 1
            report["cases"].append(case_rec)

        except Exception as e:
            case_rec["errors"].append({"step": "exception", "message": str(e), "traceback": traceback.format_exc()})
            report["summary"]["failed"] += 1
            report["cases"].append(case_rec)

    write_json(out_dir / "report.json", report)
    write_text(out_dir / "report.md", render_report_md(report))
    return report

