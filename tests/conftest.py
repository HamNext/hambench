from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


def pytest_sessionstart() -> None:
    hambench_root = Path(__file__).resolve().parents[1]
    repo_root = hambench_root.parent
    for path in (hambench_root, repo_root, repo_root / "hamnet", repo_root / "hamkit"):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


@pytest.fixture(scope="session")
def hamnet_demo_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    from e3nn import o3

    from hamnet.api import save_inference_artifact
    from hamnet.core import build_hamnet_core

    demo_dir = tmp_path_factory.mktemp("hamnet_demo")
    input_pt = demo_dir / "demo_input.pt"
    structure_path = demo_dir / "POSCAR"
    model_path = demo_dir / "demo_model.hamnet.pt"

    if not input_pt.exists():
        pos = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [2.56, 2.56, 2.56],
            ],
            dtype=np.float32,
        )
        demo_input = {
            "z": np.asarray([14, 14], dtype=np.int64),
            "pos": pos,
            "edge_index": np.asarray([[0, 1], [1, 0]], dtype=np.int64),
            "nbr_shift": np.asarray([pos[1] - pos[0], pos[0] - pos[1]], dtype=np.float32),
            "inv_edge_idx": np.asarray([1, 0], dtype=np.int64),
            "cell": np.eye(3, dtype=np.float32) * 10.24,
            "cell_shift": np.zeros((2, 3), dtype=np.int64),
        }
        torch.save(demo_input, input_pt)
    if not structure_path.exists():
        structure_path.write_text(
            "\n".join(
                [
                    "Si",
                    "10.24",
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

    if not model_path.exists():
        torch.manual_seed(0)
        standard_config = {
            "representation": {
                "num_types": 15,
                "irreps_node_features": "16x0e + 8x1o + 4x2e",
                "irreps_edge_sh": "0e + 1o + 2e",
                "num_radial": 8,
                "cutoff": 5.0,
                "num_layers": 2,
                "rbf_func": "bessel",
            },
            "output": {
                "irreps_in_node": o3.Irreps("16x0e + 8x1o + 4x2e"),
                "irreps_in_edge": o3.Irreps("16x0e + 8x1o + 4x2e"),
                "nao_max": 14,
                "ham_type": "openmx",
                "ham_only": True,
                "symmetrize": True,
            },
        }
        json_safe_config = {
            "representation": {
                "num_types": 15,
                "irreps_node_features": "16x0e + 8x1o + 4x2e",
                "irreps_edge_sh": "0e + 1o + 2e",
                "num_radial": 8,
                "cutoff": 5.0,
                "num_layers": 2,
                "rbf_func": "bessel",
            },
            "output": {
                "irreps_in_node": "16x0e + 8x1o + 4x2e",
                "irreps_in_edge": "16x0e + 8x1o + 4x2e",
                "nao_max": 14,
                "ham_type": "openmx",
                "ham_only": True,
                "symmetrize": True,
            },
        }
        model = build_hamnet_core(standard_config)
        save_inference_artifact(model, json_safe_config, model_path)

    return {
        "input_pt": input_pt,
        "structure_path": structure_path,
        "model_path": model_path,
    }


@pytest.fixture
def mock_openmx_prepare(hamnet_demo_fixture: dict[str, Path]):
    from hambench.runner.prepare import CaseInput, PreparedCase
    from hambench.integrations.hamnet import get_hamnet_schema_version

    demo_input = torch.load(hamnet_demo_fixture["input_pt"], map_location="cpu", weights_only=False)
    raw_graph = {key: np.asarray(value) for key, value in demo_input.items()}
    nao_max = 14
    block_dim = nao_max * nao_max
    num_nodes = int(raw_graph["z"].shape[0])
    num_edges = int(raw_graph["edge_index"].shape[1])
    son = np.repeat(np.eye(nao_max, dtype=np.float32).reshape(1, block_dim), num_nodes, axis=0)
    soff = np.zeros((num_edges, block_dim), dtype=np.float32)
    raw_graph["overlap"] = np.concatenate([son, soff], axis=0)
    raw_graph["Son"] = son
    raw_graph["Soff"] = soff
    raw_graph["R"] = np.zeros((3, num_nodes + num_edges, block_dim), dtype=np.float32)
    raw_graph["nao_max"] = 14
    raw_graph["ham_type"] = "openmx"
    raw_graph["units"] = {"energy": "Hartree", "length": "Bohr"}
    raw_graph["schema_version"] = get_hamnet_schema_version()

    def _apply(monkeypatch, *targets: str) -> None:
        def fake_prepare_case(case: CaseInput, workdir: Path, config) -> PreparedCase:
            graph_path = workdir / "graph" / "graph_data.npz"
            graph_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(graph_path, **raw_graph)
            prepared_case = CaseInput(
                case_id=case.case_id,
                source_path=case.source_path,
                structure_path=case.structure_path,
                graph_data_path=graph_path,
            )
            return PreparedCase(
                case=prepared_case,
                inference_input=dict(raw_graph),
                raw_graph=dict(raw_graph),
                notes=["graph_data generated via openmx"],
            )

        for target in targets:
            monkeypatch.setattr(target, fake_prepare_case)

    return _apply
