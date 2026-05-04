from __future__ import annotations

from pathlib import Path

from hambench.orchestrator.config import build_orchestrator_config
from hambench.orchestrator.resources import stage_requested_gpus, stage_slurm_options


def test_stage_partitions_are_always_auto(tmp_path: Path) -> None:
    cfg = build_orchestrator_config({}, base_dir=tmp_path)
    workflow_params = dict(cfg.default_parameters)
    workflow_params.update(
        {
            "slurm_partition": "8-4090",
            "slurm_gpus": 1,
            "slurm_cpus_per_task": 99,
            "openmx_ncpus": 8,
            "ncpus": 6,
        }
    )

    prepare = stage_slurm_options(workflow_params, stage="prepare", ncpus_hint=8, default_slurm=cfg.default_slurm)
    md = stage_slurm_options(workflow_params, stage="md", ncpus_hint=4, default_slurm=cfg.default_slurm)
    postprocess = stage_slurm_options(workflow_params, stage="postprocess", ncpus_hint=6, default_slurm=cfg.default_slurm)
    infer = stage_slurm_options(workflow_params, stage="infer", ncpus_hint=1, default_slurm=cfg.default_slurm)

    assert md["partition"] == "auto"
    assert md["gpus"] == 0
    assert md["cpus_per_task"] == 4
    assert "mem_gb" not in md
    assert "time" not in md
    assert prepare["partition"] == "auto"
    assert prepare["gpus"] == 0
    assert "mem_gb" not in prepare
    assert "time" not in prepare
    assert postprocess["partition"] == "auto"
    assert postprocess["gpus"] == 0
    assert "mem_gb" not in postprocess
    assert "time" not in postprocess
    assert infer["partition"] == "auto"
    assert infer["gpus"] == 1
    assert infer["cpus_per_task"] == 1
    assert "mem_gb" not in infer
    assert "time" not in infer


def test_infer_gpu_stage_defaults_to_auto_partition_selection(tmp_path: Path) -> None:
    cfg = build_orchestrator_config({}, base_dir=tmp_path)
    workflow_params = dict(cfg.default_parameters)

    infer = stage_slurm_options(workflow_params, stage="infer", ncpus_hint=1, default_slurm=cfg.default_slurm)
    assert infer["partition"] == "auto"
    assert stage_requested_gpus(workflow_params, stage="infer") == 1
    assert infer["cpus_per_task"] == 1


def test_infer_stage_can_pin_partition(tmp_path: Path) -> None:
    cfg = build_orchestrator_config({}, base_dir=tmp_path)
    workflow_params = dict(cfg.default_parameters)
    workflow_params["infer_partition"] = "8-4090"

    infer = stage_slurm_options(workflow_params, stage="infer", ncpus_hint=1, default_slurm=cfg.default_slurm)
    prepare = stage_slurm_options(workflow_params, stage="prepare", ncpus_hint=8, default_slurm=cfg.default_slurm)

    assert infer["partition"] == "8-4090"
    assert infer["gpus"] == 1
    assert prepare["partition"] == "auto"


def test_openmx_dft_prepare_stage_is_single_task(tmp_path: Path) -> None:
    cfg = build_orchestrator_config({}, base_dir=tmp_path)
    workflow_params = dict(cfg.default_parameters)
    workflow_params.update(
        {
            "input_source": "openmx_dft",
            "openmx_ncpus": 8,
            "ncpus": 8,
            "prepare_ntasks": 8,
        }
    )

    prepare = stage_slurm_options(workflow_params, stage="prepare", ncpus_hint=8, default_slurm=cfg.default_slurm)

    assert prepare["ntasks"] == 1
    assert prepare["cpus_per_task"] == 1


def test_postprocess_stage_is_single_task(tmp_path: Path) -> None:
    cfg = build_orchestrator_config({}, base_dir=tmp_path)
    workflow_params = dict(cfg.default_parameters)
    workflow_params.update(
        {
            "ncpus": 8,
            "postprocess_ncpus": 8,
            "postprocess_ntasks": 1,
        }
    )

    postprocess = stage_slurm_options(
        workflow_params,
        stage="postprocess",
        ncpus_hint=8,
        default_slurm=cfg.default_slurm,
    )

    assert postprocess["ntasks"] == 1
    assert postprocess["cpus_per_task"] == 1


def test_stage_modules_propagate_to_stage_options(tmp_path: Path) -> None:
    cfg = build_orchestrator_config({}, base_dir=tmp_path)
    workflow_params = dict(cfg.default_parameters)
    workflow_params.update(
        {
            "slurm_module": "compiler/oneAPI/2024.2.1",
            "postprocess_module": "compiler/oneAPI/2024.2.1",
            "infer_module": "cuda-toolkit/12.9",
        }
    )

    postprocess = stage_slurm_options(workflow_params, stage="postprocess", ncpus_hint=4, default_slurm=cfg.default_slurm)
    infer = stage_slurm_options(workflow_params, stage="infer", ncpus_hint=1, default_slurm=cfg.default_slurm)
    prepare = stage_slurm_options(workflow_params, stage="prepare", ncpus_hint=8, default_slurm=cfg.default_slurm)

    assert postprocess["module"] == "compiler/oneAPI/2024.2.1"
    assert infer["module"] == "cuda-toolkit/12.9"
    assert prepare["module"] == "compiler/oneAPI/2024.2.1"
