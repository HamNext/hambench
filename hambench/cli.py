from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from .runner.discovery import discover_cases
from .runner.pipeline import BandConfig, RunConfig, run_bench


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hambench", description="HamBench: one-click validation runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run the full pipeline and generate a report")
    run.add_argument("--structures", required=True, help="Case dir / cases root / graph_data.npz path")
    run.add_argument("--model", required=True, help="Model file path (checkpoint / packaged model)")
    run.add_argument("--backend", default="openmx", help="Backend name (v0 baseline: openmx)")
    run.add_argument("--out", required=True, help="Output directory for report + artifacts")
    run.add_argument("--device", default="cpu", help="Inference device: cpu or cuda[:id]")
    run.add_argument(
        "--soc",
        action="store_true",
        default=False,
        help="Run SOC inference (requires SOC graph data; baseline runner may not support it).",
    )

    run.add_argument("--band-nk", type=int, default=120, help="Number of k-points along the k-path")
    run.add_argument(
        "--band-auto",
        action="store_true",
        default=False,
        help="Auto-generate k-path (requires seekpath). If not available, fallback to a minimal path.",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "run":
        structures = Path(args.structures)
        model = Path(args.model)
        out_dir = Path(args.out)

        cases = discover_cases(structures)
        cfg = RunConfig(
            structures=structures,
            model_path=model,
            out_dir=out_dir,
            backend=args.backend,
            device=args.device,
            # Practical baseline usage is non-SOC-only prediction with a SOC-enabled universal predictor.
            force_nonsoc_only=not bool(args.soc),
            band=BandConfig(nk=int(args.band_nk), auto_mode=bool(args.band_auto)),
        )
        run_bench(cfg, cases)
        return 0

    raise RuntimeError(f"Unknown command: {args.cmd}")

