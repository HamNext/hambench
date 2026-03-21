from __future__ import annotations

from hambench.cluster.slurm import is_success_state, is_terminal_state, parse_sacct_output


def test_parse_sacct_output_prefers_terminal_state() -> None:
    text = """
12345|RUNNING
12345.0|COMPLETED
12345.batch|RUNNING
12345|COMPLETED
12346|PENDING
12346.batch|FAILED
"""
    states = parse_sacct_output(text)
    assert states["12345"] == "COMPLETED"
    assert states["12346"] == "FAILED"


def test_parse_sacct_output_ignores_numbered_steps() -> None:
    text = """
449190|RUNNING
449190.batch|RUNNING
449190.0|COMPLETED
449190.1|COMPLETED
"""
    states = parse_sacct_output(text)
    assert states["449190"] == "RUNNING"


def test_state_helpers() -> None:
    assert is_terminal_state("COMPLETED")
    assert is_terminal_state("FAILED")
    assert not is_terminal_state("RUNNING")

    assert is_success_state("COMPLETED")
    assert not is_success_state("FAILED")
    assert not is_success_state("TIMEOUT")
