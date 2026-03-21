from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hambench.runner.adapters import run_hamkit_postprocess


def test_run_hamkit_postprocess_raises_on_preflight_error(tmp_path: Path, monkeypatch) -> None:
    prediction_path = tmp_path / "prediction_hamiltonian.npy"
    graph_path = tmp_path / "graph_data.npz"
    np.save(prediction_path, np.zeros((4, 14 * 14), dtype=np.float32))
    np.savez(
        graph_path,
        z=np.asarray([14, 14], dtype=np.int64),
        pos=np.zeros((2, 3), dtype=np.float32),
        edge_index=np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        nbr_shift=np.zeros((2, 3), dtype=np.float32),
        inv_edge_idx=np.asarray([1, 0], dtype=np.int64),
        cell=np.eye(3, dtype=np.float32),
        cell_shift=np.zeros((2, 3), dtype=np.int64),
    )

    monkeypatch.setattr("hambench.runner.adapters._hamkit_pyatb_preflight_error", lambda: "MPI missing")

    with pytest.raises(RuntimeError, match="hamkit pyatb preflight failed: MPI missing"):
        run_hamkit_postprocess(
            prediction_hamiltonian_path=prediction_path,
            graph_data_path=graph_path,
            structure_path=None,
            output_dir=tmp_path / "physics",
            ham_type="openmx",
            tasks=["band"],
            model_id="demo",
        )
