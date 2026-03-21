from __future__ import annotations

"""Small Slurm command wrappers used by Hambench orchestration code.

The orchestrator works with normalized job ids and states; this module hides the
command-line details of ``sbatch``, ``sacct`` and ``squeue``.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path


TERMINAL_STATE_TOKENS = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY")
FAIL_STATE_TOKENS = ("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY")
RUNNING_STATE_TOKENS = ("PENDING", "CONFIGURING", "RUNNING", "COMPLETING")


class SlurmError(RuntimeError):
    """Raised when Slurm command execution fails."""


@dataclass(frozen=True)
class QueuedSlurmJob:
    """Lightweight snapshot of one currently visible Slurm job."""

    job_id: str
    name: str
    state: str
    workdir: str | None = None


def submit_sbatch(script_path: Path) -> str:
    """Submit an ``sbatch`` script and return its numeric job id."""
    script_path = script_path.resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"sbatch script not found: {script_path}")

    try:
        proc = subprocess.run(
            ["sbatch", str(script_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise SlurmError("sbatch not found in PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise SlurmError(f"sbatch failed: {exc.stderr.strip() or exc.stdout.strip()}") from exc

    out = (proc.stdout or "").strip()
    if not out:
        raise SlurmError("sbatch returned empty output")
    job_id = out.split()[-1].strip()
    if not job_id.isdigit():
        raise SlurmError(f"unable to parse sbatch job id from output: {out}")
    return job_id


def query_slurm_states(job_ids: list[str]) -> dict[str, str]:
    """Query normalized states for a list of Slurm job ids."""
    if not job_ids:
        return {}
    ids = ",".join(sorted(set(job_ids)))
    states: dict[str, str] = {}

    try:
        proc = subprocess.run(
            ["sacct", "-j", ids, "-o", "JobID,State", "-n", "-P"],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.stdout:
            states.update(parse_sacct_output(proc.stdout))
    except FileNotFoundError:
        pass

    missing = [job_id for job_id in job_ids if job_id not in states]
    if missing:
        states.update(_query_squeue_states(missing))
    return states


def wait_for_slurm_jobs(job_ids: list[str]) -> dict[str, str]:
    """Block until all requested jobs have left the queue and then query states."""
    if not job_ids:
        return {}
    ids = ",".join(sorted(set(str(job_id) for job_id in job_ids if str(job_id).strip())))
    if not ids:
        return {}

    try:
        subprocess.run(
            ["squeue", "--wait", "-h", "-j", ids],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        pass

    states = query_slurm_states(job_ids)
    for job_id in job_ids:
        states.setdefault(str(job_id), "COMPLETED")
    return states


def list_current_user_jobs() -> list[QueuedSlurmJob]:
    """List currently visible jobs for the current Unix user."""
    try:
        proc = subprocess.run(
            ["squeue", "--me", "-h", "-o", "%A|%j|%T|%Z"],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return []

    jobs: list[QueuedSlurmJob] = []
    for raw_line in (proc.stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("|", 3)
        if len(parts) < 3:
            continue
        job_id = parts[0].strip()
        name = parts[1].strip()
        state = parts[2].strip()
        workdir = parts[3].strip() if len(parts) >= 4 and parts[3].strip() not in {"", "(null)", "N/A"} else None
        if not job_id.isdigit():
            continue
        jobs.append(
            QueuedSlurmJob(
                job_id=job_id,
                name=name,
                state=_normalize_state(state),
                workdir=workdir,
            )
        )
    return jobs


def parse_sacct_output(stdout: str) -> dict[str, str]:
    """Collapse raw ``sacct`` output into one best state per top-level job."""
    parsed: dict[str, str] = {}
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        parts = line.split("|")
        if len(parts) < 2:
            continue
        raw_job_id = parts[0].strip()
        raw_state = parts[1].strip()
        if not raw_job_id:
            continue
        root_job_id, dot, step_id = raw_job_id.partition(".")
        root_job_id = root_job_id.strip()
        if dot and step_id.strip().isdigit():
            continue
        if not root_job_id.isdigit():
            continue
        state = _normalize_state(raw_state)
        if not state:
            continue
        prev = parsed.get(root_job_id)
        if prev is None or _state_priority(state) >= _state_priority(prev):
            parsed[root_job_id] = state
    return parsed


def is_terminal_state(state: str | None) -> bool:
    """Return ``True`` when a Slurm state represents a finished job."""
    if not state:
        return False
    normalized = _normalize_state(state)
    return any(token in normalized for token in TERMINAL_STATE_TOKENS)


def is_success_state(state: str | None) -> bool:
    """Return ``True`` when a Slurm state represents successful completion."""
    if not state:
        return False
    normalized = _normalize_state(state)
    return "COMPLETED" in normalized and not any(token in normalized for token in FAIL_STATE_TOKENS)


def _query_squeue_states(job_ids: list[str]) -> dict[str, str]:
    if not job_ids:
        return {}
    ids = ",".join(sorted(set(job_ids)))
    try:
        proc = subprocess.run(
            ["squeue", "-h", "-j", ids, "-o", "%A|%T"],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return {}

    states: dict[str, str] = {}
    if not proc.stdout:
        return states
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        job_id, state = [part.strip() for part in line.split("|", 1)]
        if not job_id.isdigit():
            continue
        states[job_id] = _normalize_state(state)
    return states


def _normalize_state(state: str) -> str:
    text = (state or "").strip().upper()
    if not text:
        return ""
    # sacct may return values like "COMPLETED+" or "FAILED (exit code 1)"
    text = text.split("(", 1)[0].strip()
    return text.replace(" ", "_")


def _state_priority(state: str) -> int:
    if any(token in state for token in FAIL_STATE_TOKENS):
        return 4
    if "COMPLETED" in state:
        return 3
    if any(token in state for token in RUNNING_STATE_TOKENS):
        return 2
    if state:
        return 1
    return 0
