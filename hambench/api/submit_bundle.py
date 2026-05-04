from __future__ import annotations

"""Helpers for packaging submit requests with optional uploaded structures.

CLI submission can either send pure JSON or a tarball bundle when structures are
local paths. The server-side extractor reverses that packaging into the same
normalized submit request format.
"""

import json
import shutil
import tarfile
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from flask import Request


UPLOAD_KEYS: tuple[str, ...] = ("structures",)


@dataclass
class PreparedSubmitRequest:
    """Client-side submit payload plus temporary resources to clean up later."""

    request_kwargs: dict[str, Any]
    _tempdir: tempfile.TemporaryDirectory[str] | None = None
    _open_files: list[Any] = field(default_factory=list)

    def close(self) -> None:
        """Close open file handles and remove temporary bundle directories."""
        for handle in self._open_files:
            try:
                handle.close()
            except Exception:
                continue
        self._open_files.clear()
        if self._tempdir is not None:
            self._tempdir.cleanup()
            self._tempdir = None


def prepare_submit_request(config: dict[str, Any]) -> PreparedSubmitRequest:
    """Build either a JSON request or a multipart upload bundle for submit."""
    uploads = _collect_uploads(config)
    payload = {"config": config}
    if not uploads:
        return PreparedSubmitRequest(request_kwargs={"json": payload})

    tempdir = tempfile.TemporaryDirectory(prefix="hambench_submit_")
    archive_path = Path(tempdir.name) / "inputs.tar.gz"
    manifest = _write_archive(archive_path, uploads)
    metadata = {
        "config": config,
        "uploads": manifest,
        "created_at": time.time(),
    }
    archive_file = archive_path.open("rb")
    return PreparedSubmitRequest(
        request_kwargs={
            "data": {"metadata": json.dumps(metadata, ensure_ascii=False)},
            "files": {"bundle": ("inputs.tar.gz", archive_file, "application/gzip")},
        },
        _tempdir=tempdir,
        _open_files=[archive_file],
    )


def extract_submit_request(request: Request, *, upload_root: Path) -> dict[str, Any]:
    """Decode a public submit HTTP request into Hambench's internal payload."""
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            raise ValueError("request json must be a mapping")
        return payload

    metadata_raw = request.form.get("metadata")
    if metadata_raw in (None, ""):
        raise ValueError("multipart submit request missing metadata")
    metadata = json.loads(metadata_raw)
    if not isinstance(metadata, dict):
        raise ValueError("multipart metadata must be a mapping")

    bundle = request.files.get("bundle")
    if bundle is None:
        raise ValueError("multipart submit request missing bundle file")

    upload_id = uuid.uuid4().hex[:12]
    upload_dir = (upload_root / upload_id).resolve()
    archive_path = upload_dir / "inputs.tar.gz"
    extract_dir = upload_dir / "payload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    bundle.save(str(archive_path))
    _safe_extract_tar(archive_path, extract_dir)

    config = metadata.get("config") or {}
    if not isinstance(config, dict):
        raise ValueError("multipart metadata config must be a mapping")

    for item in metadata.get("uploads") or []:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key") or "").strip()
        relative_path = str(item.get("relative_path") or "").strip()
        if not key or not relative_path:
            continue
        resolved = _resolve_relative_upload_path(extract_dir, relative_path)
        if not resolved.exists():
            raise ValueError(f"extracted upload path does not exist for key={key}: {relative_path}")
        config[key] = str(resolved)

    return {
        "config": config,
        "upload_dir": str(upload_dir),
    }


def _collect_uploads(config: dict[str, Any]) -> list[tuple[str, Path]]:
    """Collect local paths that must be bundled and uploaded with the request."""
    uploads: list[tuple[str, Path]] = []
    input_source = str(config.get("input_source") or "structure").strip().lower()
    if input_source == "openmx_dft":
        return uploads
    for key in UPLOAD_KEYS:
        value = config.get(key)
        if value in (None, ""):
            continue
        path = Path(str(value)).expanduser().resolve()
        if not path.exists():
            continue
        uploads.append((key, path))
    return uploads


def _write_archive(path: Path, uploads: list[tuple[str, Path]]) -> list[dict[str, str]]:
    """Create the tar.gz upload bundle and return its manifest entries."""
    manifest: list[dict[str, str]] = []
    with tarfile.open(path, "w:gz") as tar:
        for key, source in uploads:
            relative_root = Path("uploads") / key / source.name
            tar.add(str(source), arcname=str(relative_root))
            manifest.append(
                {
                    "key": key,
                    "relative_path": str(relative_root),
                    "source_name": source.name,
                    "source_type": "dir" if source.is_dir() else "file",
                }
            )
    return manifest


def _safe_extract_tar(archive_path: Path, target_dir: Path) -> None:
    """Safely extract a tar archive while preventing path traversal."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_root = target_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            target = _resolve_tar_member_path(target_root, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(f"unsupported tar member type: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise ValueError(f"failed to read tar member: {member.name}")
            with source, target.open("wb") as out:
                shutil.copyfileobj(source, out)


def _resolve_relative_upload_path(root: Path, relative_path: str) -> Path:
    posix_path = PurePosixPath(relative_path)
    if posix_path.is_absolute() or any(part in {"", ".", ".."} for part in posix_path.parts):
        raise ValueError(f"invalid extracted relative path: {relative_path}")
    resolved = root.resolve().joinpath(*posix_path.parts).resolve()
    _require_path_under_root(resolved, root.resolve(), label=relative_path)
    return resolved


def _resolve_tar_member_path(root: Path, member_name: str) -> Path:
    posix_path = PurePosixPath(member_name)
    if posix_path.is_absolute() or any(part in {"", ".", ".."} for part in posix_path.parts):
        raise ValueError(f"unsafe tar member path: {member_name}")
    resolved = root.joinpath(*posix_path.parts).resolve()
    _require_path_under_root(resolved, root, label=member_name)
    return resolved


def _require_path_under_root(path: Path, root: Path, *, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path escapes extraction root: {label}") from exc
