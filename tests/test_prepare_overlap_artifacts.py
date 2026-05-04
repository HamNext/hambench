from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hambench.runner.adapters import save_prediction_artifacts
from hambench.runner.prepare import PrepareConfig, _canonicalize_graph_for_hamnet


def _graph_payload(
    *,
    overlap: np.ndarray | None = None,
    r_matrix: np.ndarray | None = None,
    son: np.ndarray | None = None,
    soff: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    nao_max = 2
    block_dim = nao_max * nao_max
    graph = {
        "z": np.array([14, 14], dtype=np.int64),
        "pos": np.zeros((2, 3), dtype=np.float32),
        "cell": np.eye(3, dtype=np.float32),
        "edge_index": np.array([[0], [1]], dtype=np.int64),
        "cell_shift": np.zeros((1, 3), dtype=np.int64),
        "nbr_shift": np.zeros((1, 3), dtype=np.float32),
        "inv_edge_idx": np.array([0], dtype=np.int64),
    }
    if overlap is None:
        onsite = np.repeat(np.eye(nao_max, dtype=np.float32).reshape(1, block_dim), 2, axis=0)
        offsite = np.zeros((1, block_dim), dtype=np.float32)
        overlap = np.concatenate([onsite, offsite], axis=0)
    if r_matrix is None:
        r_matrix = np.zeros((3, 3, block_dim), dtype=np.float32)
    graph["overlap"] = overlap
    graph["R"] = r_matrix
    if son is not None:
        graph["Son"] = son
    if soff is not None:
        graph["Soff"] = soff
    return graph


def test_prepare_canonicalizes_overlap_into_son_soff() -> None:
    overlap = np.arange(12, dtype=np.float32).reshape(3, 4)
    canonical = _canonicalize_graph_for_hamnet(
        _graph_payload(
            overlap=overlap,
            son=np.full((2, 4), -1.0, dtype=np.float32),
            soff=np.full((1, 4), -2.0, dtype=np.float32),
        ),
        config=PrepareConfig(openmx_nao_max=2),
    )

    assert np.allclose(canonical["overlap"], overlap)
    assert np.allclose(canonical["Son"], overlap[:2])
    assert np.allclose(canonical["Soff"], overlap[2:])
    assert canonical["R"].shape == (3, 3, 4)


def test_prepare_rejects_missing_overlap() -> None:
    graph = _graph_payload()
    graph.pop("overlap")

    with pytest.raises(ValueError, match="missing required overlap matrix 'overlap'"):
        _canonicalize_graph_for_hamnet(graph, config=PrepareConfig(openmx_nao_max=2))


def test_prepare_rejects_zero_active_onsite_overlap_diagonal() -> None:
    nao_max = 14
    block_dim = nao_max * nao_max
    graph = {
        "z": np.array([14], dtype=np.int64),
        "pos": np.zeros((1, 3), dtype=np.float32),
        "cell": np.eye(3, dtype=np.float32),
        "edge_index": np.zeros((2, 0), dtype=np.int64),
        "cell_shift": np.zeros((0, 3), dtype=np.int64),
        "nbr_shift": np.zeros((0, 3), dtype=np.float32),
        "inv_edge_idx": np.zeros((0,), dtype=np.int64),
        "overlap": np.zeros((1, block_dim), dtype=np.float32),
        "R": np.zeros((3, 1, block_dim), dtype=np.float32),
    }

    with pytest.raises(ValueError, match="invalid onsite overlap diagonal"):
        _canonicalize_graph_for_hamnet(graph, config=PrepareConfig(openmx_nao_max=nao_max))


def test_prepare_rejects_missing_r_matrix() -> None:
    graph = _graph_payload()
    graph.pop("R")

    with pytest.raises(ValueError, match="missing required real-space matrix 'R'"):
        _canonicalize_graph_for_hamnet(graph, config=PrepareConfig(openmx_nao_max=2))


def test_save_prediction_artifacts_keeps_prepare_overlap_in_pair_graph(tmp_path: Path) -> None:
    graph = _canonicalize_graph_for_hamnet(_graph_payload(), config=PrepareConfig(openmx_nao_max=2))
    predicted_son = np.full((2, 4), 9.0, dtype=np.float32)
    predicted_soff = np.full((1, 4), 7.0, dtype=np.float32)
    output = {
        "Hon": np.zeros((2, 4), dtype=np.float32),
        "Hoff": np.zeros((1, 4), dtype=np.float32),
        "Son": predicted_son,
        "Soff": predicted_soff,
    }

    artifacts = save_prediction_artifacts(output, tmp_path, graph_data=graph)

    assert artifacts.prediction_hamiltonian_path == (tmp_path / "prediction" / "prediction_hamiltonian.npy").resolve()
    assert artifacts.graph_data_path == (tmp_path / "graph" / "graph_data.npz").resolve()
    assert artifacts.hamiltonian_output_npz_path is None

    with np.load(artifacts.graph_data_path, allow_pickle=True) as npz:
        assert np.allclose(npz["Son"], graph["Son"])
        assert np.allclose(npz["Soff"], graph["Soff"])
        assert np.allclose(npz["overlap"], graph["overlap"])
        assert np.allclose(npz["R"], graph["R"])
