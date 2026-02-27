from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class Case:
    case_id: str
    case_dir: Path
    graph_data_npz: Path
    structure_file: Optional[Path] = None
    soc_graph_data_npz: Optional[Path] = None


def _find_graph_data_npz(case_dir: Path) -> Optional[Path]:
    cand1 = case_dir / "graph_data" / "graph_data.npz"
    if cand1.is_file():
        return cand1
    cand2 = case_dir / "graph_data.npz"
    if cand2.is_file():
        return cand2
    return None


def _find_structure_file(case_dir: Path) -> Optional[Path]:
    # Best-effort for metadata only. HamBench can run purely from graph_data.npz.
    for name in ("POSCAR", "POSCAR.vasp", "CONTCAR"):
        p = case_dir / name
        if p.is_file():
            return p

    for ext in (".cif", ".vasp", ".poscar", ".xyz"):
        files = sorted(case_dir.glob(f"*{ext}"))
        if files:
            return files[0]
    return None


def discover_cases(structures: Path) -> list[Case]:
    """Discover runnable cases.

    Supported inputs:
    - a directory that contains `graph_data/graph_data.npz` (single-case)
    - a directory whose immediate subdirectories are case dirs
    - a direct `graph_data.npz` file
    """
    structures = structures.expanduser().resolve()
    if structures.is_file():
        if structures.suffix == ".npz":
            return [
                Case(
                    case_id=structures.stem,
                    case_dir=structures.parent,
                    graph_data_npz=structures,
                    structure_file=_find_structure_file(structures.parent),
                )
            ]
        raise ValueError(f"Unsupported structure file type: {structures}")

    if not structures.is_dir():
        raise ValueError(f"--structures path not found: {structures}")

    gd = _find_graph_data_npz(structures)
    if gd is not None:
        return [
            Case(
                case_id=structures.name,
                case_dir=structures,
                graph_data_npz=gd,
                structure_file=_find_structure_file(structures),
            )
        ]

    cases: list[Case] = []
    for child in sorted([p for p in structures.iterdir() if p.is_dir()]):
        gd_child = _find_graph_data_npz(child)
        if gd_child is None:
            continue
        cases.append(
            Case(
                case_id=child.name,
                case_dir=child,
                graph_data_npz=gd_child,
                structure_file=_find_structure_file(child),
            )
        )

    if not cases:
        raise ValueError(
            f"No cases found under {structures}. Expected `graph_data/graph_data.npz` in the directory "
            f"or in its immediate subdirectories."
        )

    return cases


def iter_case_dirs(root: Path) -> Iterable[Path]:
    for p in sorted([x for x in root.iterdir() if x.is_dir()]):
        yield p

