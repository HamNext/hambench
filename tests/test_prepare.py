from __future__ import annotations

from pathlib import Path

import pytest

from hambench.runner.prepare import discover_cases


def test_discover_cases_with_structure_file(hamnet_demo_fixture: dict[str, Path]) -> None:
    structure_path = hamnet_demo_fixture["structure_path"]
    cases = discover_cases(structure_path)
    assert len(cases) == 1
    assert cases[0].structure_path == structure_path


def test_discover_cases_uses_parent_name_for_poscar(tmp_path: Path) -> None:
    case_dir = tmp_path / "material_a"
    case_dir.mkdir()
    structure_path = case_dir / "POSCAR"
    structure_path.write_text("POSCAR placeholder\n", encoding="utf-8")

    cases = discover_cases(structure_path)

    assert len(cases) == 1
    assert cases[0].case_id == "material_a"
    assert cases[0].structure_path == structure_path


def test_discover_cases_rejects_pt_file(hamnet_demo_fixture: dict[str, Path]) -> None:
    with pytest.raises(ValueError, match="unsupported input file"):
        discover_cases(hamnet_demo_fixture["input_pt"])
