from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from hambench.runner.prepare import (
    CaseInput,
    PrepareConfig,
    _generate_graph_data_openmx,
    _generate_openmx_input_from_structure,
    prepare_case,
)
from hambench.service.operations import _build_prepare_config


def _write_si_poscar(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "Si",
                "5.43",
                "1.0 0.0 0.0",
                "0.0 1.0 0.0",
                "0.0 0.0 1.0",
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


def test_build_prepare_config_reads_openmx_auxiliary_paths(tmp_path: Path) -> None:
    cfg = _build_prepare_config(
        {
            "model": "model.hamnet.pt",
            "openmx_nao_max": 26,
            "openmx_read_openmx_path": "bin/read_openmx",
            "openmx_data_path": "DFT_DATA19",
        },
        base_dir=tmp_path,
    )

    assert cfg.openmx_read_openmx_path == (tmp_path / "bin" / "read_openmx").resolve()
    assert cfg.openmx_data_path == (tmp_path / "DFT_DATA19").resolve()


def test_build_prepare_config_defaults_openmx_ncpus_to_local_four(tmp_path: Path, monkeypatch) -> None:
    cfg = _build_prepare_config(
        {
            "model": "model.hamnet.pt",
            "openmx_nao_max": 26,
        },
        base_dir=tmp_path,
    )

    assert cfg.openmx_ncpus == 4


def test_build_prepare_config_reads_explicit_openmx_ncpus(tmp_path: Path) -> None:
    cfg = _build_prepare_config(
        {
            "model": "model.hamnet.pt",
            "openmx_nao_max": 26,
            "openmx_ncpus": 12,
        },
        base_dir=tmp_path,
    )

    assert cfg.openmx_ncpus == 12

def test_generate_graph_data_openmx_passes_read_openmx_path(tmp_path: Path, monkeypatch) -> None:
    workdir = tmp_path / "workdir"
    scf_dir = workdir / "openmx"
    scf_dir.mkdir(parents=True, exist_ok=True)
    (scf_dir / "openmxDTA.dat").write_text("", encoding="utf-8")
    (scf_dir / "overlap.scfout").write_text("", encoding="utf-8")

    read_openmx_path = (tmp_path / "bin" / "read_openmx").resolve()
    read_openmx_path.parent.mkdir(parents=True, exist_ok=True)
    read_openmx_path.write_text("", encoding="utf-8")

    cfg = PrepareConfig(
        openmx_scf_dir=scf_dir,
        openmx_nao_max=26,
        openmx_module=None,
        openmx_read_openmx_path=read_openmx_path,
    )
    case = CaseInput(case_id="si", source_path=tmp_path)
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], cwd: str | None = None, capture_output: bool = True, text: bool = True):
        captured["cmd"] = list(cmd)
        captured["cwd"] = cwd
        runtime_dir = Path(str(cwd))
        assert runtime_dir != scf_dir
        assert (runtime_dir / "openmxDTA.dat").exists()
        assert (runtime_dir / "overlap.scfout").exists()
        graph_out = workdir / "graph" / "graph_data.npz"
        graph_out.parent.mkdir(parents=True, exist_ok=True)
        graph_out.write_bytes(b"npz")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("hambench.runner.prepare.subprocess.run", fake_run)

    graph_out = _generate_graph_data_openmx(case, workdir, cfg)

    assert graph_out == workdir / "graph" / "graph_data.npz"
    assert graph_out.exists()
    assert "--read_openmx_path" in captured["cmd"]
    idx = captured["cmd"].index("--read_openmx_path")
    assert captured["cmd"][idx + 1] == str(read_openmx_path)
    assert "--system_name" in captured["cmd"]
    system_idx = captured["cmd"].index("--system_name")
    assert captured["cmd"][system_idx + 1] == "SystemName"


def test_generate_graph_data_openmx_reuses_case_openmx_directory_metadata(tmp_path: Path, monkeypatch) -> None:
    source_scf_dir = tmp_path / "dataset" / "material_a" / "POSCAR_200K_1"
    source_scf_dir.mkdir(parents=True, exist_ok=True)
    (source_scf_dir / "openmx.dat").write_text("dat\n", encoding="utf-8")
    (source_scf_dir / "overlap.scfout").write_text("overlap\n", encoding="utf-8")
    (source_scf_dir / "SystemName.scfout").write_text("scf\n", encoding="utf-8")
    (source_scf_dir / "POSCAR").write_text("POSCAR\n", encoding="utf-8")

    cfg = PrepareConfig(
        openmx_nao_max=26,
        openmx_module=None,
        openmx_scf_max_iter=1,
    )
    case = CaseInput(
        case_id="material_a__POSCAR_200K_1",
        source_path=source_scf_dir,
        structure_path=source_scf_dir / "POSCAR",
        openmx_scf_dir=source_scf_dir,
        openmx_dat_file="openmx.dat",
        openmx_system_name="SystemName",
        input_source="openmx_dft",
    )
    workdir = tmp_path / "workdir"
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], cwd: str | None = None, capture_output: bool = True, text: bool = True):
        captured["cmd"] = list(cmd)
        captured["cwd"] = cwd
        runtime_dir = Path(str(cwd))
        assert runtime_dir != source_scf_dir
        assert (runtime_dir / "openmx.dat").read_text(encoding="utf-8") == "dat\n"
        assert (runtime_dir / "overlap.scfout").exists()
        assert (runtime_dir / "SystemName.scfout").exists()
        (runtime_dir / "temporal_12345.input").write_text("temporary\n", encoding="utf-8")
        graph_out = workdir / "graph" / "graph_data.npz"
        graph_out.parent.mkdir(parents=True, exist_ok=True)
        graph_out.write_bytes(b"npz")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("hambench.runner.prepare.subprocess.run", fake_run)

    graph_out = _generate_graph_data_openmx(case, workdir, cfg)

    assert graph_out == workdir / "graph" / "graph_data.npz"
    assert "--dat_file_name" in captured["cmd"]
    dat_idx = captured["cmd"].index("--dat_file_name")
    assert captured["cmd"][dat_idx + 1] == "openmx.dat"
    assert not (source_scf_dir / "temporal_12345.input").exists()
    assert not (workdir / "openmx" / "temporal_12345.input").exists()


def test_generate_openmx_input_passes_data_path(tmp_path: Path, monkeypatch) -> None:
    structure_path = tmp_path / "POSCAR"
    _write_si_poscar(structure_path)
    dat_path = tmp_path / "openmx" / "openmxDTA.dat"
    data_path = (tmp_path / "DFT_DATA19").resolve()
    data_path.mkdir(parents=True, exist_ok=True)

    cfg = PrepareConfig(openmx_data_path=data_path)
    captured: dict[str, list[str]] = {}

    def fake_run(cmd: list[str], capture_output: bool = True, text: bool = True):
        captured["cmd"] = list(cmd)
        dat_path.parent.mkdir(parents=True, exist_ok=True)
        dat_path.write_text("dat", encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("hambench.runner.prepare.subprocess.run", fake_run)

    _generate_openmx_input_from_structure(structure_path, dat_path, cfg)

    assert "--data_path" in captured["cmd"]
    idx = captured["cmd"].index("--data_path")
    assert captured["cmd"][idx + 1] == str(data_path)


def test_prepare_case_regenerates_graph_even_if_output_exists(tmp_path: Path, monkeypatch) -> None:
    workdir = tmp_path / "workdir"
    graph_path = workdir / "graph" / "graph_data.npz"
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    nao_max = 26
    block_dim = nao_max * nao_max
    onsite_overlap = np.eye(nao_max, dtype=np.float32).reshape(1, block_dim)
    offsite_overlap = np.zeros((1, block_dim), dtype=np.float32)
    overlap = np.concatenate([onsite_overlap, offsite_overlap], axis=0)
    np.savez(
        graph_path,
        z=np.array([1], dtype=np.int64),
        pos=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        edge_index=np.array([[0], [0]], dtype=np.int64),
        cell=np.eye(3, dtype=np.float32),
        cell_shift=np.array([[0, 0, 0]], dtype=np.int64),
        nbr_shift=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        inv_edge_idx=np.array([0], dtype=np.int64),
        overlap=overlap,
        Son=onsite_overlap,
        Soff=offsite_overlap,
        R=np.zeros((3, 2, block_dim), dtype=np.float32),
    )

    generated_graph = {
        "z": [14],
        "pos": [[0.0, 0.0, 0.0]],
        "edge_index": [[0], [0]],
        "cell": np.eye(3, dtype=np.float32),
        "cell_shift": [[0, 0, 0]],
        "nbr_shift": [[0.0, 0.0, 0.0]],
        "inv_edge_idx": [0],
        "overlap": overlap,
        "Son": onsite_overlap,
        "Soff": offsite_overlap,
        "R": np.zeros((3, 2, block_dim), dtype=np.float32),
    }
    calls = {"count": 0}

    def fake_generate(*args, **kwargs):
        calls["count"] += 1
        np.savez(graph_path, **{key: np.asarray(value) for key, value in generated_graph.items()})
        return graph_path

    monkeypatch.setattr("hambench.runner.prepare._try_generate_graph_data", fake_generate)

    structure_path = tmp_path / "POSCAR"
    _write_si_poscar(structure_path)
    prepared = prepare_case(
        CaseInput(case_id="si", source_path=structure_path, structure_path=structure_path),
        workdir=workdir,
        config=PrepareConfig(openmx_nao_max=26),
    )

    assert calls["count"] == 1
    assert prepared.case.graph_data_path == graph_path.resolve()
    assert "graph_data generated via openmx" in prepared.notes
    assert np.asarray(prepared.raw_graph["z"]).tolist() == [14]


def test_prepare_case_notes_reused_existing_openmx_outputs(tmp_path: Path, monkeypatch) -> None:
    scf_dir = tmp_path / "dataset" / "material_a" / "POSCAR_200K_1"
    scf_dir.mkdir(parents=True, exist_ok=True)
    (scf_dir / "POSCAR").write_text("POSCAR\n", encoding="utf-8")
    (scf_dir / "openmx.dat").write_text("dat\n", encoding="utf-8")
    (scf_dir / "overlap.scfout").write_text("overlap\n", encoding="utf-8")
    (scf_dir / "SystemName.scfout").write_text("scf\n", encoding="utf-8")

    workdir = tmp_path / "workdir"
    graph_path = workdir / "graph" / "graph_data.npz"
    nao_max = 26
    block_dim = nao_max * nao_max
    onsite_overlap = np.eye(nao_max, dtype=np.float32).reshape(1, block_dim)
    overlap = np.concatenate([onsite_overlap, np.zeros((1, block_dim), dtype=np.float32)], axis=0)

    def fake_generate(*args, **kwargs):
        graph_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            graph_path,
            z=np.array([14], dtype=np.int64),
            pos=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            edge_index=np.array([[0], [0]], dtype=np.int64),
            cell=np.eye(3, dtype=np.float32),
            cell_shift=np.array([[0, 0, 0]], dtype=np.int64),
            nbr_shift=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            inv_edge_idx=np.array([0], dtype=np.int64),
            overlap=overlap,
            Son=onsite_overlap,
            Soff=np.zeros((1, block_dim), dtype=np.float32),
            R=np.zeros((3, 2, block_dim), dtype=np.float32),
        )
        return graph_path

    monkeypatch.setattr("hambench.runner.prepare._try_generate_graph_data", fake_generate)

    prepared = prepare_case(
        CaseInput(
            case_id="material_a__POSCAR_200K_1",
            source_path=scf_dir,
            structure_path=scf_dir / "POSCAR",
            openmx_scf_dir=scf_dir,
            openmx_dat_file="openmx.dat",
            openmx_system_name="SystemName",
            input_source="openmx_dft",
        ),
        workdir=workdir,
        config=PrepareConfig(openmx_nao_max=26, openmx_scf_dir=scf_dir, openmx_scf_max_iter=1),
    )

    assert "graph_data generated via openmx using existing openmx outputs" in prepared.notes
