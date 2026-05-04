from __future__ import annotations

from pathlib import Path

import pytest

from hambench.runner.prepare import (
    _load_pymatgen_structure_any,
    discover_cases,
    discover_openmx_dft_cases,
    materialize_supercell_cases,
)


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


def test_discover_cases_does_not_treat_root_directory_as_case(tmp_path: Path) -> None:
    structure_dir = tmp_path / "material_a"
    structure_dir.mkdir()
    (structure_dir / "POSCAR").write_text("POSCAR placeholder\n", encoding="utf-8")
    (structure_dir / "STRU").write_text("STRU placeholder\n", encoding="utf-8")

    cases = discover_cases(structure_dir)

    assert len(cases) == 2
    assert [case.case_id for case in cases] == ["material_a", "material_a_1"]
    assert [case.structure_path for case in cases] == [
        structure_dir / "POSCAR",
        structure_dir / "STRU",
    ]


def test_materialize_supercell_cases_writes_expanded_poscar(tmp_path: Path) -> None:
    structure_dir = tmp_path / "Si"
    structure_dir.mkdir()
    structure_path = structure_dir / "POSCAR"
    structure_path.write_text(
        "\n".join(
            [
                "Si",
                "1.0",
                "5.43 0.0 0.0",
                "0.0 5.43 0.0",
                "0.0 0.0 5.43",
                "Si",
                "2",
                "Direct",
                "0.0 0.0 0.0",
                "0.25 0.25 0.25",
                "",
            ]
        ),
        encoding="utf-8",
    )

    [case] = discover_cases(structure_path)
    [expanded] = materialize_supercell_cases([case], supercell=[2, 1, 1], out_root=tmp_path / "out")

    assert expanded.source_path == structure_path
    assert expanded.structure_path is not None
    assert expanded.structure_path != structure_path
    assert expanded.structure_path.name == "POSCAR"
    structure = _load_pymatgen_structure_any(expanded.structure_path)
    assert len(structure) == 4
    assert structure.lattice.a == pytest.approx(10.86)


def test_discover_openmx_dft_cases_finds_snapshot_directories(tmp_path: Path) -> None:
    case_dir = tmp_path / "material_a" / "POSCAR_200K_1"
    case_dir.mkdir(parents=True)
    (case_dir / "POSCAR").write_text("POSCAR placeholder\n", encoding="utf-8")
    (case_dir / "openmx.dat").write_text("dat\n", encoding="utf-8")
    (case_dir / "overlap.scfout").write_text("overlap\n", encoding="utf-8")
    (case_dir / "SystemName.scfout").write_text("scf\n", encoding="utf-8")

    cases = discover_openmx_dft_cases(tmp_path)

    assert len(cases) == 1
    case = cases[0]
    assert case.case_id == "material_a__POSCAR_200K_1"
    assert case.source_path == case_dir.resolve()
    assert case.structure_path == (case_dir / "POSCAR").resolve()
    assert case.openmx_scf_dir == case_dir.resolve()
    assert case.openmx_dat_file == "openmx.dat"
    assert case.openmx_system_name == "SystemName"
    assert case.input_source == "openmx_dft"


def test_discover_openmx_dft_cases_rejects_missing_required_outputs(tmp_path: Path) -> None:
    case_dir = tmp_path / "material_a" / "POSCAR_200K_1"
    case_dir.mkdir(parents=True)
    (case_dir / "POSCAR").write_text("POSCAR placeholder\n", encoding="utf-8")
    (case_dir / "openmx.dat").write_text("dat\n", encoding="utf-8")
    (case_dir / "overlap.scfout").write_text("overlap\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no valid openmx_dft cases found"):
        discover_openmx_dft_cases(tmp_path)
