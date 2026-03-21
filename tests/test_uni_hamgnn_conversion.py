from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from easydict import EasyDict

from hambench.runner.adapters import ensure_local_deps_on_path, inspect_model_nao_max, load_model_any
from hambench.vendor.uni_hamgnn_to_hamnet.converter import convert_uni_hamgnn_pickle_to_hamnet_artifact, main


def _build_legacy_config() -> EasyDict:
    return EasyDict(
        {
            "setup": {
                "GNN_Net": "HamGNNConv",
                "property": "hamiltonian",
            },
            "representation_nets": {
                "HamGNN_pre": {
                    "num_types": 15,
                    "irreps_node_features": "16x0e + 8x1o + 4x2e",
                    "irreps_edge_sh": "0e + 1o + 2e",
                    "edge_sh_normalization": "component",
                    "edge_sh_normalize": True,
                    "build_internal_graph": False,
                    "cutoff": 5.0,
                    "rbf_func": "bessel",
                    "num_radial": 8,
                    "num_layers": 2,
                    "radial_MLP": [64, 64, 64],
                    "use_kan": False,
                    "use_corr_prod": False,
                    "correlation": 3,
                    "num_hidden_features": 32,
                    "lite_mode": False,
                    "radius_type": "openmx",
                    "ham_type": "openmx",
                    "nao_max": 14,
                }
            },
            "output_nets": {
                "HamGNN_out": {
                    "nao_max": 14,
                    "ham_type": "openmx",
                    "ham_only": True,
                    "symmetrize": True,
                    "calculate_band_energy": False,
                    "num_k": 8,
                    "k_path": None,
                    "band_num_control": None,
                    "soc_switch": False,
                    "nonlinearity_type": "gate",
                    "add_H0": False,
                    "soc_basis": "so3",
                    "spin_constrained": False,
                    "collinear_spin": False,
                    "minMagneticMoment": 0.5,
                    "add_H_nonsoc": False,
                    "zero_point_shift": False,
                    "get_nonzero_mask_tensor": False,
                }
            },
        }
    )


class _LegacyContainer(torch.nn.Module):
    def __init__(self, representation: torch.nn.Module, output_module: torch.nn.Module) -> None:
        super().__init__()
        self.representation = representation
        self.output_module = output_module

    def state_dict(self, *args, **kwargs):  # type: ignore[override]
        state = super().state_dict(*args, **kwargs)
        state["representation.cg_calculator.cg_dummy"] = torch.ones(1)
        return state


def _build_fake_predictor() -> SimpleNamespace:
    ensure_local_deps_on_path()
    from HamGNN_v_2_1.models.hamgnn_conv import HamGNNConvE3
    from HamGNN_v_2_1.models.hamgnn_output import HamGNNPlusPlusOut

    cfg = _build_legacy_config()
    representation = HamGNNConvE3(cfg.representation_nets)
    output_module = HamGNNPlusPlusOut(
        irreps_in_node=representation.irreps_node_features,
        irreps_in_edge=representation.irreps_node_features,
        nao_max=cfg.output_nets.HamGNN_out.nao_max,
        ham_type=cfg.output_nets.HamGNN_out.ham_type,
        ham_only=cfg.output_nets.HamGNN_out.ham_only,
        symmetrize=cfg.output_nets.HamGNN_out.symmetrize,
        calculate_band_energy=cfg.output_nets.HamGNN_out.calculate_band_energy,
        num_k=cfg.output_nets.HamGNN_out.num_k,
        k_path=cfg.output_nets.HamGNN_out.k_path,
        band_num_control=cfg.output_nets.HamGNN_out.band_num_control,
        soc_switch=cfg.output_nets.HamGNN_out.soc_switch,
        nonlinearity_type=cfg.output_nets.HamGNN_out.nonlinearity_type,
        add_H0=cfg.output_nets.HamGNN_out.add_H0,
        soc_basis=cfg.output_nets.HamGNN_out.soc_basis,
        spin_constrained=cfg.output_nets.HamGNN_out.spin_constrained,
        collinear_spin=cfg.output_nets.HamGNN_out.collinear_spin,
        minMagneticMoment=cfg.output_nets.HamGNN_out.minMagneticMoment,
        add_H_nonsoc=cfg.output_nets.HamGNN_out.add_H_nonsoc,
        zero_point_shift=cfg.output_nets.HamGNN_out.zero_point_shift,
        get_nonzero_mask_tensor=cfg.output_nets.HamGNN_out.get_nonzero_mask_tensor,
        calculate_sparsity=False,
    )
    legacy_model = _LegacyContainer(representation, output_module)
    return SimpleNamespace(
        non_soc_model=legacy_model,
        config_nonsoc=cfg,
        soc_enabled=False,
    )


def test_convert_uni_hamgnn_pickle_to_hamnet_artifact(tmp_path: Path, monkeypatch) -> None:
    ensure_local_deps_on_path()
    from hamnet.api import inspect_artifact, load_model

    source_path = tmp_path / "legacy.pkl"
    source_path.write_bytes(b"legacy")
    predictor = _build_fake_predictor()

    monkeypatch.setattr(
        "hambench.vendor.uni_hamgnn_to_hamnet.converter._load_uni_hamgnn_predictor",
        lambda model_path, device: predictor,
    )

    artifact_path = convert_uni_hamgnn_pickle_to_hamnet_artifact(source_path, device="cpu")

    assert artifact_path.exists()
    assert artifact_path.name == "legacy.hamnet.pt"

    meta = inspect_artifact(artifact_path)
    assert meta["provenance"]["source_model_format"] == "uni-hamgnn-pkl"
    assert meta["model"]["model_config"]["output"]["nao_max"] == 14
    assert meta["capabilities"]["soc"] is False

    model = load_model(artifact_path, device="cpu")
    assert model.output_module.nao_max == 14
    assert model.representation.num_layers == 2


def test_convert_uni_hamgnn_pickle_reuses_fresh_artifact(
    tmp_path: Path,
    monkeypatch,
    hamnet_demo_fixture: dict[str, Path],
) -> None:
    source_path = tmp_path / "legacy.pkl"
    source_path.write_bytes(b"legacy")
    artifact_path = tmp_path / "legacy.hamnet.pt"
    artifact_path.write_bytes(hamnet_demo_fixture["model_path"].read_bytes())
    os.utime(artifact_path, (source_path.stat().st_mtime + 10, source_path.stat().st_mtime + 10))

    def fail_loader(*args, **kwargs):
        raise AssertionError("converter should not reload the pickle when cached artifact is fresh")

    monkeypatch.setattr(
        "hambench.vendor.uni_hamgnn_to_hamnet.converter._load_uni_hamgnn_predictor",
        fail_loader,
    )

    result = convert_uni_hamgnn_pickle_to_hamnet_artifact(source_path, device="cpu")
    assert result == artifact_path


def test_uni_hamgnn_converter_cli_emits_hamnet_artifact_path(tmp_path: Path, monkeypatch, capsys) -> None:
    source_path = tmp_path / "legacy.pkl"
    source_path.write_bytes(b"legacy")
    output_path = tmp_path / "cli-output.hamnet.pt"

    monkeypatch.setattr(
        "hambench.vendor.uni_hamgnn_to_hamnet.converter.convert_uni_hamgnn_pickle_to_hamnet_artifact",
        lambda model_path, output_path=None, device="cpu", force=False: Path(str(output_path)).resolve(),
    )

    assert main([str(source_path), "--output", str(output_path), "--device", "cpu"]) == 0
    assert capsys.readouterr().out.strip() == str(output_path.resolve())


@pytest.mark.parametrize("model_name", ["legacy.pt", "legacy.pkl", "legacy.pickle"])
def test_hamnet_runtime_rejects_legacy_model_extensions(tmp_path: Path, model_name: str) -> None:
    model_path = tmp_path / model_name
    model_path.write_bytes(b"legacy")

    with pytest.raises(ValueError, match=r"expected HamNet artifact '.hamnet.pt'"):
        load_model_any(model_path, device="cpu")

    with pytest.raises(ValueError, match=r"expected HamNet artifact '.hamnet.pt'"):
        inspect_model_nao_max(model_path)


@pytest.mark.parametrize("source_name", ["legacy.pt", "legacy.ckpt"])
def test_converter_rejects_non_pickle_sources(tmp_path: Path, source_name: str) -> None:
    source_path = tmp_path / source_name
    source_path.write_bytes(b"legacy")

    with pytest.raises(ValueError, match=r"expected '.pkl' or '.pickle'"):
        convert_uni_hamgnn_pickle_to_hamnet_artifact(source_path)


def test_converter_rejects_non_hamnet_output_extension(tmp_path: Path) -> None:
    source_path = tmp_path / "legacy.pkl"
    source_path.write_bytes(b"legacy")

    with pytest.raises(ValueError, match=r"output_path must end with '.hamnet.pt'"):
        convert_uni_hamgnn_pickle_to_hamnet_artifact(
            source_path,
            output_path=tmp_path / "legacy.pt",
        )
