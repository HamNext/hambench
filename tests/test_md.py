from __future__ import annotations

from pathlib import Path

import pytest

from hambench.md import (
    DEFAULT_MD_RUN_STEPS,
    _build_lammps_env,
    _render_lammps_input,
    _write_python_patch,
    md_requested,
    md_task_specs,
    normalize_md_keys,
)
from hambench.orchestrator.server import _build_md_submission_metadata, _expand_cases_for_md, _infer_submit_command
from hambench.runner.prepare import CaseInput


def test_md_alias_and_default_temperature_fanout() -> None:
    payload = normalize_md_keys({"Molecular_Dynamics": True})

    assert md_requested(payload) is True
    specs = md_task_specs(payload)
    assert DEFAULT_MD_RUN_STEPS == 500
    assert len(specs) == 100
    assert specs[0]["temperature"] == 250.0
    assert specs[-1]["temperature"] == 349.0


def test_md_submission_expands_single_structure_case() -> None:
    case = CaseInput(
        case_id="POSCAR",
        source_path=Path("/tmp/POSCAR"),
        structure_path=Path("/tmp/POSCAR"),
    )
    payload = normalize_md_keys(
        {
            "Molecular_Dynamics": True,
            "md_temperature_values": [250, 300, 349],
            "md_timestep_fs": 2.0,
            "md_run_steps": 5000,
        }
    )

    md_meta = _build_md_submission_metadata(payload, [case])
    expanded = _expand_cases_for_md([case], payload, md_meta=md_meta)

    assert md_meta["applied"] is True
    assert md_meta["generated_cases"] == 3
    assert len(expanded) == 3
    assert expanded[0]["case"].case_id == "POSCAR_250K"
    assert expanded[1]["md_spec"]["temperature"] == 300.0


def test_md_submission_metadata_uses_default_run_steps() -> None:
    case = CaseInput(
        case_id="POSCAR",
        source_path=Path("/tmp/POSCAR"),
        structure_path=Path("/tmp/POSCAR"),
    )
    payload = normalize_md_keys({"Molecular_Dynamics": True})

    md_meta = _build_md_submission_metadata(payload, [case])

    assert md_meta["applied"] is True
    assert md_meta["run_steps"] == 500


def test_md_submission_skips_multi_case_inputs() -> None:
    cases = [
        CaseInput(case_id="case_a", source_path=Path("/tmp/a/POSCAR"), structure_path=Path("/tmp/a/POSCAR")),
        CaseInput(case_id="case_b", source_path=Path("/tmp/b/POSCAR"), structure_path=Path("/tmp/b/POSCAR")),
    ]
    payload = normalize_md_keys({"Molecular_Dynamics": True})

    md_meta = _build_md_submission_metadata(payload, cases)
    expanded = _expand_cases_for_md(cases, payload, md_meta=md_meta)

    assert md_meta["applied"] is False
    assert "exactly one structure" in md_meta["skipped_reason"]
    assert len(expanded) == 2


def test_orchestrator_infers_workflow_from_whitelist_config() -> None:
    assert _infer_submit_command(
        {
            "config": {
                "mode": "predict",
                "structures": "/tmp/POSCAR",
                "model": "/tmp/model.hamnet.pt",
                "out": "/tmp/out",
            }
        }
    ) == "workflow"


def test_orchestrator_submit_rejects_training_payload() -> None:
    with pytest.raises(ValueError, match="unknown config key\\(s\\): dataset"):
        _infer_submit_command(
            {
                "config": {
                    "mode": "predict",
                    "structures": "/tmp/POSCAR",
                    "model": "/tmp/model.hamnet.pt",
                    "out": "/tmp/out",
                    "dataset": "/tmp/data",
                }
            }
        )


def test_orchestrator_submit_rejects_removed_postprocess_submission() -> None:
    with pytest.raises(ValueError, match="unknown config key\\(s\\): postprocess"):
        _infer_submit_command(
            {
                "config": {
                    "mode": "predict",
                    "structures": "/tmp/POSCAR",
                    "model": "/tmp/model.hamnet.pt",
                    "out": "/tmp/out",
                    "postprocess": {
                        "prediction_hamiltonian_path": "/tmp/pred.npy",
                        "graph_data_path": "/tmp/graph_data.npz",
                    }
                }
            }
        )


def test_orchestrator_submit_rejects_prepared_graph_shortcut() -> None:
    with pytest.raises(ValueError, match="unknown config key\\(s\\): prepared_graph_data_path"):
        _infer_submit_command(
            {
                "config": {
                    "mode": "predict",
                    "structures": "/tmp/POSCAR",
                    "model": "/tmp/model.hamnet.pt",
                    "out": "/tmp/out",
                    "prepared_graph_data_path": "/tmp/graph_data.npz",
                }
            }
        )


def test_orchestrator_submit_rejects_standalone_stage_submission() -> None:
    with pytest.raises(ValueError, match="unknown config key\\(s\\): command, structure_path"):
        _infer_submit_command(
            {
                "config": {
                    "mode": "predict",
                    "structures": "/tmp/POSCAR",
                    "model": "/tmp/model.hamnet.pt",
                    "out": "/tmp/out",
                    "command": "prepare",
                    "structure_path": "/tmp/POSCAR",
                }
            }
        )


def test_orchestrator_submit_rejects_standalone_stage_even_with_model_present() -> None:
    with pytest.raises(ValueError, match="unknown config key\\(s\\): prepare"):
        _infer_submit_command(
            {
                "config": {
                    "mode": "predict",
                    "structures": "/tmp/POSCAR",
                    "model": "/tmp/model.hamnet.pt",
                    "out": "/tmp/out",
                    "prepare": {"structure_path": "/tmp/POSCAR"},
                }
            }
        )


def test_render_lammps_input_sets_comm_cutoff() -> None:
    content = _render_lammps_input(
        data_path=Path("/tmp/structure.data"),
        final_data_path=Path("/tmp/final.data"),
        potential_model_path=Path("/tmp/mace.pt"),
        temperature=300.0,
        seed=12345,
        timestep_fs=2.0,
        run_steps=5000,
        species_order=["Si"],
        cutoff_distance=6.0,
        neighbor_skin=1.0,
        communication_cutoff=13.0,
    )

    assert "comm_modify     cutoff 13.000000" in content
    assert "pair_style      mliap unified /tmp/mace.pt 1" in content


def test_python_patch_overlays_lammps_mliap_module(tmp_path: Path) -> None:
    patch_dir = _write_python_patch(tmp_path, pythonpath="/tmp/site-packages")
    patch_file = patch_dir / "mace" / "calculators" / "lammps_mliap_mace.py"
    sitecustomize = patch_dir / "sitecustomize.py"
    content = patch_file.read_text(encoding="utf-8")
    site_content = sitecustomize.read_text(encoding="utf-8")

    assert patch_file.exists()
    assert sitecustomize.exists()
    assert "HAMBENCH_MD_ORIG_MACE_LAMMPS_MLIAP" in content
    assert "class LAMMPS_MLIAP_MACE" in content
    assert "update_pair_forces" in content
    assert "forward_exchange" in site_content


def test_build_lammps_env_disables_user_site_packages(tmp_path: Path) -> None:
    env = _build_lammps_env(
        patch_dir=tmp_path / "patch",
        pythonpath="/tmp/site-packages-a:/tmp/site-packages-b",
        original_module_path=tmp_path / "orig.py",
        base_env={"PYTHONPATH": "/tmp/original", "SLURM_CPUS_PER_TASK": "4"},
    )

    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["HAMBENCH_MD_ORIG_MACE_LAMMPS_MLIAP"] == str(tmp_path / "orig.py")
    assert env["PYTHONPATH"] == f"{tmp_path / 'patch'}:/tmp/site-packages-a:/tmp/site-packages-b:/tmp/original"
