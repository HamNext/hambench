from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_graph_data_gen_module():
    repo_root = Path(__file__).resolve().parents[2]
    module_path = (
        repo_root
        / "hambench"
        / "hambench"
        / "vendor"
        / "flow"
        / "openmx-flow"
        / "utils_openmx"
        / "graph_data_gen.py"
    )
    spec = importlib.util.spec_from_file_location("graph_data_gen_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_hs_json_drops_invalid_mon_moff_blocks(tmp_path: Path) -> None:
    module = _load_graph_data_gen_module()
    hs_path = tmp_path / "HS.json"
    hs_path.write_text(
        "\n".join(
            [
                "{",
                '"edge_index": [[0],[0]],',
                '"pos": [[0.0, 0.0, 0.0]],',
                '"cell_shift": [[0,0,0]],',
                '"inv_edge_idx": [0],',
                '"nbr_shift": [[0.0, 0.0, 0.0]],',
                '"Hon": [[[1.0]]],',
                '"Hoff": [[[0.0]]],',
                '"Son": [[1.0]],',
                '"Soff": [[0.0]],',
                '"Mon": [[[      -nan, 0.0, 0.0]]],',
                '"Moff": [[[12345678901234567890, 0.0, 0.0],[       nan, 0.0, 0.0]]],',
                '"Pon": [[[0.0, 0.0, 0.0]]],',
                '"Poff": [[[0.0, 0.0, 0.0]]]',
                "}",
            ]
        ),
        encoding="utf-8",
    )

    payload = module._load_hs_json(hs_path)

    assert payload["Hon"] == [[[1.0]]]
    assert payload["Son"] == [[1.0]]
    assert "Mon" not in payload
    assert "Moff" not in payload
    assert payload["Pon"] == [[[0.0, 0.0, 0.0]]]
