from __future__ import annotations

"""Single-model hot inference HTTP server used by the orchestrator.

This service keeps one HamNet model pinned to one GPU so repeated predict jobs
avoid model-load overhead. The orchestrator decides when to create and reuse it.
"""

import argparse
import json
import logging
import socket
import threading
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from flask import Flask, jsonify, request

from ..orchestrator.utils import find_free_port, write_server_info
from ..runner.prepare import dump_json
from ..runner.adapters import LoadedModel, load_model_any
from .operations import execute_infer_payload


logger = logging.getLogger(__name__)


def _now() -> float:
    import time

    return time.time()


@dataclass
class InferJobRecord:
    """Serializable record for one predict request handled by the hot server."""

    job_id: str
    state: str
    created_at: float
    updated_at: float
    payload_path: str
    result_path: str
    job_dir: str
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    traceback: str | None = None
    model_path: str | None = None
    output_dir: str | None = None
    summary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "payload_path": self.payload_path,
            "result_path": self.result_path,
            "job_dir": self.job_dir,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "traceback": self.traceback,
            "model_path": self.model_path,
            "output_dir": self.output_dir,
            "summary": self.summary,
        }


@dataclass
class InferServerConfig:
    """Runtime configuration for a hot inference server instance."""

    state_dir: Path
    server_info_path: Path
    bind_host: str = "0.0.0.0"
    advertise_host: str | None = None
    port: int = 0
    device: str = "cuda"
    max_workers: int = 1
    preload_model_path: Path | None = None


class HotInferServer:
    """In-process HTTP server that caches loaded HamNet models on one device."""

    def __init__(self, config: InferServerConfig) -> None:
        self.config = config
        self.config.device = _require_cuda_device(self.config.device, field="server device")
        if int(self.config.max_workers) != 1:
            logger.warning(
                "hot infer server forces single-worker execution to keep one model pinned to one GPU; "
                "requested max_workers=%s will be ignored",
                self.config.max_workers,
            )
            self.config.max_workers = 1
        self.pinned_device = self.config.device
        self.state_dir = config.state_dir.resolve()
        self.jobs_dir = (self.state_dir / "jobs").resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hambench-infer")
        self.lock = threading.RLock()
        self.model_lock = threading.RLock()
        self.jobs: dict[str, InferJobRecord] = {}
        self.futures: dict[str, Future[dict[str, Any]]] = {}
        self.models: dict[str, LoadedModel] = {}
        self.active_requests = 0
        self.preload_error: str | None = None
        self.app = Flask(__name__)
        self._register_routes()
        self._load_jobs()
        self._preload_model_if_needed()

    def _register_routes(self) -> None:
        @self.app.get("/ready")
        def ready() -> Any:
            preload_model_path = self.config.preload_model_path
            preload_key = (
                f"{preload_model_path.resolve()}::{self.pinned_device}" if preload_model_path is not None else None
            )
            preload_ready = preload_key in self.models if preload_key is not None else True
            return jsonify(
                {
                    "status": "ok",
                    "service": "hambench.hot_infer",
                    "ready": bool(preload_ready and self.preload_error is None),
                    "cached_models": len(self.models),
                    "preload_model_path": preload_key,
                    "preload_error": self.preload_error,
                    "jobs": len(self.jobs),
                }
            )

        @self.app.get("/load_status")
        def load_status() -> Any:
            with self.lock:
                counts: dict[str, int] = {}
                for record in self.jobs.values():
                    counts[record.state] = counts.get(record.state, 0) + 1
            return jsonify(
                {
                    "status": "ok",
                    "active_requests": self.active_requests,
                    "cached_models": len(self.models),
                    "cached_model_paths": sorted(self.models.keys()),
                    "state_counts": counts,
                    "max_workers": max(1, int(self.config.max_workers)),
                }
            )

        @self.app.post("/warmup")
        def warmup() -> Any:
            payload = _request_json()
            model_path = _required_path(payload.get("model"), field="model")
            device = self._resolve_request_device(payload)
            loaded = self._ensure_model_loaded(model_path, device=device)
            return jsonify(
                {
                    "status": "ready",
                    "model_path": str(model_path),
                    "model_kind": loaded.kind,
                    "nao_max": int(loaded.nao_max),
                    "device": device,
                }
            )

        @self.app.post("/predict")
        @self.app.post("/v1/jobs/predict")
        def submit_predict() -> Any:
            payload = _request_json()
            record = self.submit_predict_job(payload)
            return (
                jsonify(
                    {
                        "status": "accepted",
                        "job_id": record["job_id"],
                        "state": record["state"],
                        "job": record,
                    }
                ),
                202,
            )

        @self.app.get("/v1/jobs/<job_id>")
        def get_job(job_id: str) -> Any:
            try:
                return jsonify(self.get_job(job_id))
            except KeyError:
                return jsonify({"error": f"job not found: {job_id}"}), 404

        @self.app.get("/v1/jobs/<job_id>/result")
        def get_result(job_id: str) -> Any:
            try:
                result = self.get_result(job_id)
            except KeyError:
                return jsonify({"error": f"job not found: {job_id}"}), 404
            if result is None:
                return jsonify({"status": "pending"}), 202
            return jsonify(result)

        @self.app.post("/v1/jobs/<job_id>/interrupt")
        def interrupt_job(job_id: str) -> Any:
            try:
                payload = self.interrupt_job(job_id)
            except KeyError:
                return jsonify({"error": f"job not found: {job_id}"}), 404
            return jsonify(payload)

    def _load_jobs(self) -> None:
        for job_json in sorted(self.jobs_dir.glob("*/job.json")):
            payload = json.loads(job_json.read_text(encoding="utf-8"))
            record = InferJobRecord(**payload)
            self.jobs[record.job_id] = record

    def _job_json_path(self, job_dir: Path) -> Path:
        return job_dir / "job.json"

    def _write_job(self, record: InferJobRecord) -> None:
        dump_json(self._job_json_path(Path(record.job_dir)), record.to_dict())

    def _ensure_model_loaded(self, model_path: Path, *, device: str) -> LoadedModel:
        normalized_device = _require_cuda_device(device, field="model device")
        key = f"{model_path.resolve()}::{normalized_device}"
        with self.model_lock:
            loaded = self.models.get(key)
            if loaded is not None:
                return loaded
            logger.info("hot infer | loading model=%s | device=%s", model_path.resolve(), normalized_device)
            loaded = load_model_any(model_path.resolve(), device=normalized_device)
            self.models[key] = loaded
            return loaded

    def _preload_model_if_needed(self) -> None:
        if self.config.preload_model_path is None:
            return
        model_path = self.config.preload_model_path.expanduser().resolve()
        logger.info("hot infer | preload model=%s | device=%s", model_path, self.pinned_device)
        try:
            self._ensure_model_loaded(model_path, device=self.pinned_device)
            self.preload_error = None
        except Exception as exc:
            self.preload_error = str(exc)
            logger.error("hot infer | preload failed | model=%s | error=%s", model_path, exc)
            raise

    def submit_predict_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        section = dict(payload)
        model_path = _required_path(section.get("model"), field="model")
        pinned_device = self._resolve_request_device(section)
        section["device"] = pinned_device
        output_dir = Path(str(section.get("output_dir") or (self.state_dir / "artifacts"))).expanduser().resolve()

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        payload_path = job_dir / "payload.json"
        result_path = job_dir / "result.json"
        dump_json(payload_path, section)

        now = _now()
        record = InferJobRecord(
            job_id=job_id,
            state="queued",
            created_at=now,
            updated_at=now,
            payload_path=str(payload_path),
            result_path=str(result_path),
            job_dir=str(job_dir),
            model_path=str(model_path),
            output_dir=str(output_dir),
        )
        with self.lock:
            self.jobs[job_id] = record
            self._write_job(record)
            future = self.executor.submit(self._run_predict_job, job_id, section)
            self.futures[job_id] = future
        return self.get_job(job_id)

    def _run_predict_job(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            record = self.jobs[job_id]
            if record.state == "interrupted":
                return self._write_interrupted_result(record, reason=record.error or "interrupted before start")
            record.state = "running"
            record.started_at = _now()
            record.updated_at = record.started_at
            self.active_requests += 1
            self._write_job(record)

        try:
            model_path = _required_path(payload.get("model"), field="model")
            device = self._resolve_request_device(payload)
            loaded = self._ensure_model_loaded(model_path, device=device)
            result = execute_infer_payload(
                payload,
                base_dir=Path.cwd(),
                job_dir=Path(record.job_dir),
                loaded_model=loaded,
            )
            response = {"job_type": "infer", "status": "success", "result": result}
            dump_json(Path(record.result_path), response)
            with self.lock:
                record.state = "success"
                record.finished_at = _now()
                record.updated_at = record.finished_at
                record.summary = {
                    "case_id": result.get("case_id"),
                    "output_dir": result.get("output_dir"),
                    "prediction_hamiltonian_path": result.get("prediction_hamiltonian_path"),
                }
                self._write_job(record)
            return response
        except Exception as exc:
            failure = {
                "job_type": "infer",
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            dump_json(Path(record.result_path), failure)
            with self.lock:
                record.state = "failed"
                record.error = str(exc)
                record.traceback = failure["traceback"]
                record.finished_at = _now()
                record.updated_at = record.finished_at
                self._write_job(record)
            return failure
        finally:
            with self.lock:
                self.active_requests = max(0, self.active_requests - 1)

    def _refresh_job(self, record: InferJobRecord) -> None:
        result_path = Path(record.result_path)
        if result_path.exists():
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            with self.lock:
                if payload.get("status") == "success":
                    record.state = "success"
                elif payload.get("status") == "failed":
                    record.state = "failed"
                    record.error = payload.get("error")
                    record.traceback = payload.get("traceback")
                elif payload.get("status") == "interrupted":
                    record.state = "interrupted"
                    record.error = payload.get("error")
                if record.finished_at is None and record.state in {"success", "failed"}:
                    record.finished_at = _now()
                if record.finished_at is None and record.state == "interrupted":
                    record.finished_at = _now()
                record.updated_at = _now()
                self._write_job(record)
            return
        future = self.futures.get(record.job_id)
        if future is not None and future.done():
            try:
                future.result()
            except Exception:
                pass

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            record = self.jobs.get(job_id)
        if record is None:
            raise KeyError(job_id)
        self._refresh_job(record)
        return record.to_dict()

    def get_result(self, job_id: str) -> dict[str, Any] | None:
        record = self.jobs.get(job_id)
        if record is None:
            raise KeyError(job_id)
        self._refresh_job(record)
        result_path = Path(record.result_path)
        if not result_path.exists():
            return None
        return json.loads(result_path.read_text(encoding="utf-8"))

    def interrupt_job(self, job_id: str, *, reason: str = "interrupted by hambench stop") -> dict[str, Any]:
        with self.lock:
            record = self.jobs.get(job_id)
        if record is None:
            raise KeyError(job_id)
        self._refresh_job(record)
        if record.state in {"success", "failed", "interrupted"}:
            return {
                "job_id": record.job_id,
                "state": record.state,
                "interrupted": record.state == "interrupted",
                "cancellable": False,
            }
        future = self.futures.get(job_id)
        cancelled = bool(future is not None and future.cancel())
        if cancelled:
            with self.lock:
                record.state = "interrupted"
                record.error = str(reason)
                record.finished_at = _now()
                record.updated_at = record.finished_at
                self._write_job(record)
            self._write_interrupted_result(record, reason=str(reason))
            return {
                "job_id": record.job_id,
                "state": "interrupted",
                "interrupted": True,
                "cancellable": True,
            }
        return {
            "job_id": record.job_id,
            "state": record.state,
            "interrupted": False,
            "cancellable": False,
            "message": "predict job is already running and requires service interruption",
        }

    def _resolve_request_device(self, payload: dict[str, Any]) -> str:
        return self.pinned_device

    def _write_interrupted_result(self, record: InferJobRecord, *, reason: str) -> dict[str, Any]:
        payload = {
            "job_type": "infer",
            "status": "interrupted",
            "error": str(reason),
        }
        dump_json(Path(record.result_path), payload)
        with self.lock:
            record.state = "interrupted"
            record.error = str(reason)
            record.finished_at = record.finished_at or _now()
            record.updated_at = _now()
            self._write_job(record)
        return payload

    def run(self) -> None:
        advertised_host = self.config.advertise_host or socket.getfqdn()
        port = int(self.config.port) if int(self.config.port) > 0 else find_free_port()
        write_server_info(
            self.config.server_info_path,
            host=advertised_host,
            port=port,
            service="hambench.hot_infer",
        )
        logger.info(
            "hot infer service start | bind_host=%s | advertise_host=%s | port=%d | state_dir=%s",
            self.config.bind_host,
            advertised_host,
            port,
            self.state_dir,
        )
        try:
            from waitress import serve

            serve(self.app, host=self.config.bind_host, port=port, threads=max(2, int(self.config.max_workers)))
            return
        except Exception:
            logger.warning("waitress unavailable, fallback to Flask built-in server")
        self.app.run(host=self.config.bind_host, port=port, threaded=True)


def _request_json() -> dict[str, Any]:
    if not request.is_json:
        raise ValueError("request must be json")
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        raise ValueError("request json must be a mapping")
    return payload


def _required_path(value: Any, *, field: str) -> Path:
    if value in (None, ""):
        raise ValueError(f"missing {field}")
    path = Path(str(value)).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{field} not found: {path}")
    return path


def _require_cuda_device(value: Any, *, field: str) -> str:
    try:
        device = torch.device(str(value))
    except Exception as exc:
        raise ValueError(f"{field} must be a CUDA device, got {value!r}") from exc
    if device.type != "cuda":
        raise ValueError(f"{field} must be a CUDA device, got {value!r}")
    return str(device)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run HamBench hot infer service")
    parser.add_argument("--state-dir", required=True, help="shared state directory")
    parser.add_argument("--server-info", required=True, help="server info json path")
    parser.add_argument("--bind-host", default="0.0.0.0", help="bind host")
    parser.add_argument("--advertise-host", default=None, help="host written to server info")
    parser.add_argument("--port", type=int, default=0, help="listen port (0=auto)")
    parser.add_argument("--device", default="cuda", help="default inference device")
    parser.add_argument("--max-workers", type=int, default=1, help="predict worker count")
    parser.add_argument("--preload-model", default=None, help="model path loaded before service is advertised")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = build_parser().parse_args(argv)
    server = HotInferServer(
        InferServerConfig(
            state_dir=Path(args.state_dir).expanduser().resolve(),
            server_info_path=Path(args.server_info).expanduser().resolve(),
            bind_host=str(args.bind_host),
            advertise_host=args.advertise_host,
            port=int(args.port),
            device=str(args.device),
            max_workers=max(1, int(args.max_workers)),
            preload_model_path=(
                Path(args.preload_model).expanduser().resolve()
                if args.preload_model not in (None, "")
                else None
            ),
        )
    )
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
