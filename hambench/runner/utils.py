from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class CmdResult:
    cmd: list[str]
    returncode: int
    wall_time_sec: float
    stdout_path: Optional[Path]
    stderr_path: Optional[Path]


def run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    stdout_path: Optional[Path] = None,
    stderr_path: Optional[Path] = None,
    check: bool = False,
) -> CmdResult:
    """Run a subprocess and optionally tee stdout/stderr to files.

    HamBench prioritizes reproducibility (persist logs) and non-crashing batch runs
    (capture return codes) over rich streaming output.
    """
    cmd_list = [str(x) for x in cmd]
    if stdout_path:
        ensure_dir(stdout_path.parent)
    if stderr_path:
        ensure_dir(stderr_path.parent)

    t0 = time.time()
    with ExitStack() as stack:
        out_fh = stack.enter_context(stdout_path.open("w", encoding="utf-8")) if stdout_path else None
        err_fh = stack.enter_context(stderr_path.open("w", encoding="utf-8")) if stderr_path else None
        p = subprocess.run(
            cmd_list,
            cwd=str(cwd) if cwd else None,
            env={**os.environ, **env} if env else None,
            stdout=out_fh if out_fh is not None else subprocess.DEVNULL,
            stderr=err_fh if err_fh is not None else subprocess.DEVNULL,
            text=True,
        )
    dt = time.time() - t0

    if check and p.returncode != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd_list)

    return CmdResult(
        cmd=cmd_list,
        returncode=p.returncode,
        wall_time_sec=dt,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )


def python_exe() -> str:
    # Prefer the current interpreter (supports `conda run -n ENV python -m ...`).
    return sys.executable or "python"


def try_import(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False

