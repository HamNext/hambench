from __future__ import annotations

"""Centralized stage-to-resource mapping for orchestrated execution.

These helpers convert workflow parameters into the compact Slurm requests used
by stage job dispatch. Keeping this policy in one place avoids drift between
prepare, infer, train and postprocess scheduling code.
"""

from typing import Any

INFER_GPU_COUNT = 1
INFER_CPUS_PER_TASK = 1
INFER_DEVICE = "cuda"


def stage_slurm_options(
    workflow_params: dict[str, Any],
    *,
    stage: str,
    ncpus_hint: int,
    default_slurm: dict[str, Any],
) -> dict[str, Any]:
    """Build the normalized Slurm option bundle for one pipeline stage."""
    return {
        "partition": stage_partition(workflow_params, stage=stage),
        "ntasks": int(stage_slurm_ntasks(workflow_params, stage=stage, ncpus_hint=ncpus_hint, default_slurm=default_slurm)),
        "cpus_per_task": int(
            stage_slurm_cpus_per_task(workflow_params, stage=stage, ncpus_hint=ncpus_hint, default_slurm=default_slurm)
        ),
        "gpus": int(stage_requested_gpus(workflow_params, stage=stage)),
        "module": stage_slurm_module(workflow_params, stage=stage, default_slurm=default_slurm),
    }


def stage_partition(workflow_params: dict[str, Any], *, stage: str) -> str:
    """Return the logical partition selector for a stage.

    By default Hambench lets the partition module choose a concrete Slurm
    partition from the cached inventory. A stage-specific partition key can pin
    one stage when a workflow needs a particular resource class.
    """
    value = first_set(
        workflow_params.get(f"{stage}_partition"),
        workflow_params.get(f"{stage}_slurm_partition"),
    )
    if value is None:
        return "auto"
    return str(value)


def stage_slurm_module(workflow_params: dict[str, Any], *, stage: str, default_slurm: dict[str, Any]) -> str | None:
    """Resolve the environment module command for a stage, if any."""
    value = first_set(
        workflow_params.get(f"{stage}_module"),
        workflow_params.get(f"{stage}_slurm_module"),
        workflow_params.get("slurm_module"),
        workflow_params.get("module"),
        default_slurm.get("module"),
    )
    if value is None:
        return None
    return str(value)


def stage_requested_gpus(workflow_params: dict[str, Any], *, stage: str) -> int:
    """Return the requested GPU count for a given stage."""
    if stage in {"infer", "train"}:
        return INFER_GPU_COUNT
    else:
        value = first_set(
            workflow_params.get(f"{stage}_slurm_gpus"),
            workflow_params.get(f"{stage}_gpus"),
            0,
        )
    return max(0, int(value))


def stage_slurm_ntasks(
    workflow_params: dict[str, Any],
    *,
    stage: str,
    ncpus_hint: int,
    default_slurm: dict[str, Any],
) -> int:
    """Resolve the Slurm ``--ntasks`` value for a stage."""
    if stage == "md":
        value = first_set(
            workflow_params.get("md_slurm_ntasks"),
            workflow_params.get("md_ntasks"),
            1,
        )
    elif stage == "prepare":
        if str(workflow_params.get("input_source") or "structure").strip().lower() == "openmx_dft":
            value = 1
        else:
            value = first_set(
                workflow_params.get("prepare_slurm_ntasks"),
                workflow_params.get("prepare_ntasks"),
                workflow_params.get("openmx_ncpus"),
                workflow_params.get("prepare_ncpus"),
                ncpus_hint,
                default_slurm.get("ntasks"),
                1,
            )
    elif stage == "train":
        value = first_set(
            workflow_params.get("train_slurm_ntasks"),
            workflow_params.get("train_ntasks"),
            1,
        )
    elif stage == "postprocess":
        value = first_set(
            workflow_params.get("postprocess_slurm_ntasks"),
            workflow_params.get("postprocess_ntasks"),
            default_slurm.get("ntasks"),
            1,
        )
    else:
        value = first_set(
            workflow_params.get(f"{stage}_slurm_ntasks"),
            workflow_params.get(f"{stage}_ntasks"),
            default_slurm.get("ntasks"),
            1,
        )
    return max(1, int(value))


def stage_slurm_cpus_per_task(
    workflow_params: dict[str, Any],
    *,
    stage: str,
    ncpus_hint: int,
    default_slurm: dict[str, Any],
) -> int:
    """Resolve the Slurm ``--cpus-per-task`` value for a stage."""
    if stage == "md":
        value = first_set(
            workflow_params.get("md_slurm_cpus_per_task"),
            workflow_params.get("md_cpus_per_task"),
            workflow_params.get("md_ncpus"),
            4,
        )
    elif stage == "prepare":
        value = first_set(
            workflow_params.get("prepare_slurm_cpus_per_task"),
            workflow_params.get("prepare_cpus_per_task"),
            1,
        )
    elif stage == "infer":
        del workflow_params, ncpus_hint
        return INFER_CPUS_PER_TASK
    elif stage == "train":
        value = first_set(
            workflow_params.get("train_slurm_cpus_per_task"),
            workflow_params.get("train_cpus_per_task"),
            4,
        )
    else:
        value = first_set(
            workflow_params.get("postprocess_slurm_cpus_per_task"),
            workflow_params.get("postprocess_cpus_per_task"),
            1,
        )
    return max(1, int(value))


def infer_device(workflow_params: dict[str, Any]) -> str:
    """Return the runtime device string chosen for inference."""
    del workflow_params
    return INFER_DEVICE


def first_set(*values: Any) -> Any:
    """Return the first non-empty candidate value."""
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None
