from __future__ import annotations

from pathlib import Path

from hambench.runner.discovery import discover_cases


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")  # content not used by discovery


def test_single_case_dir(tmp_path: Path) -> None:
    case_dir = tmp_path / "case1"
    _touch(case_dir / "graph_data" / "graph_data.npz")

    cases = discover_cases(case_dir)
    assert len(cases) == 1
    assert cases[0].case_id == "case1"
    assert cases[0].graph_data_npz.name == "graph_data.npz"


def test_multi_case_root(tmp_path: Path) -> None:
    root = tmp_path / "cases"
    _touch(root / "a" / "graph_data" / "graph_data.npz")
    _touch(root / "b" / "graph_data" / "graph_data.npz")

    cases = discover_cases(root)
    assert [c.case_id for c in cases] == ["a", "b"]


def test_direct_npz(tmp_path: Path) -> None:
    npz = tmp_path / "graph_data.npz"
    _touch(npz)

    cases = discover_cases(npz)
    assert len(cases) == 1
    assert cases[0].graph_data_npz == npz

