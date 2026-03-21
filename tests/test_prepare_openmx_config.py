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
    scf_dir = tmp_path / "openmx"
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
    workdir = tmp_path / "workdir"
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], cwd: str | None = None, capture_output: bool = True, text: bool = True):
        captured["cmd"] = list(cmd)
        captured["cwd"] = cwd
        graph_out = workdir / "graph" / "graph_data.npz"
        graph_out.parent.mkdir(parents=True, exist_ok=True)
        graph_out.write_bytes(b"npz")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("hambench.runner.prepare.subprocess.run", fake_run)

    graph_out = _generate_graph_data_openmx(case, workdir, cfg)

    assert graph_out == workdir / "graph" / "graph_data.npz"
    assert graph_out.exists()
    assert captured["cwd"] == str(scf_dir)
    assert "--read_openmx_path" in captured["cmd"]
    idx = captured["cmd"].index("--read_openmx_path")
    assert captured["cmd"][idx + 1] == str(read_openmx_path)
    assert "--system_name" in captured["cmd"]
    system_idx = captured["cmd"].index("--system_name")
    assert captured["cmd"][system_idx + 1] == "SystemName"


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
