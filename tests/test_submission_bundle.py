from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest
from flask import Flask, jsonify, request

from hambench.api.submit_bundle import _safe_extract_tar, extract_submit_request, prepare_submit_request


def test_submit_bundle_uploads_and_rewrites_structures_path(tmp_path: Path) -> None:
    structures = tmp_path / "Si"
    structures.mkdir()
    poscar = structures / "POSCAR"
    poscar.write_text("Si\n", encoding="utf-8")

    prepared = prepare_submit_request(
        {
            "structures": str(structures),
            "model": str(tmp_path / "model.hamnet.pt"),
            "out": str(tmp_path / "out"),
        }
    )
    try:
        metadata = json.loads(prepared.request_kwargs["data"]["metadata"])
        bundle_file = prepared.request_kwargs["files"]["bundle"][1]
        bundle_file.seek(0)

        app = Flask(__name__)

        @app.post("/v1/submit")
        def submit():
            payload = extract_submit_request(request, upload_root=tmp_path / "uploads")
            return jsonify(payload)

        client = app.test_client()
        response = client.post(
            "/v1/submit",
            data={
                "metadata": prepared.request_kwargs["data"]["metadata"],
                "bundle": (bundle_file, "inputs.tar.gz"),
            },
        )
        assert response.status_code == 200
        payload = response.get_json()
        assert metadata["uploads"][0]["key"] == "structures"
        extracted_structures = Path(payload["config"]["structures"])
        assert extracted_structures.exists()
        assert extracted_structures.is_dir()
        assert (extracted_structures / "POSCAR").read_text(encoding="utf-8") == "Si\n"
    finally:
        prepared.close()


def test_openmx_dft_submit_request_uses_json_without_upload_bundle(tmp_path: Path) -> None:
    dataset_root = tmp_path / "testset"
    dataset_root.mkdir()

    prepared = prepare_submit_request(
        {
            "structures": str(dataset_root),
            "model": str(tmp_path / "model.hamnet.pt"),
            "out": str(tmp_path / "out"),
            "input_source": "openmx_dft",
        }
    )
    try:
        assert prepared.request_kwargs == {
            "json": {
                "config": {
                    "structures": str(dataset_root),
                    "model": str(tmp_path / "model.hamnet.pt"),
                    "out": str(tmp_path / "out"),
                    "input_source": "openmx_dft",
                }
            }
        }
    finally:
        prepared.close()


def test_safe_extract_tar_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "bad.tar.gz"
    source = tmp_path / "source.txt"
    source.write_text("bad\n", encoding="utf-8")
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(source, arcname="../escape.txt")

    with pytest.raises(ValueError, match="unsafe tar member path"):
        _safe_extract_tar(archive_path, tmp_path / "payload")


def test_safe_extract_tar_rejects_links(tmp_path: Path) -> None:
    archive_path = tmp_path / "bad-link.tar.gz"
    info = tarfile.TarInfo("uploads/structures/link")
    info.type = tarfile.SYMTYPE
    info.linkname = "/tmp/target"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.addfile(info)

    with pytest.raises(ValueError, match="unsupported tar member type"):
        _safe_extract_tar(archive_path, tmp_path / "payload")
