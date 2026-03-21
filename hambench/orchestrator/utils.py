from __future__ import annotations

"""Shared tiny filesystem and socket helpers for orchestrator-side services."""

import json
import socket
from pathlib import Path


def ensure_dir(path: Path) -> Path:
    """Create a directory tree if needed and return the same path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_free_port() -> int:
    """Ask the OS for a currently free localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def write_server_info(path: Path, *, host: str, port: int, service: str) -> None:
    """Persist a small JSON discovery file for a local service process."""
    ensure_dir(path.parent)
    path.write_text(
        json.dumps({"host": host, "port": int(port), "service": service}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
