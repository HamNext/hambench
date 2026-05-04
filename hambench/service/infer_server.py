from __future__ import annotations

"""Single-model hot inference HTTP server used by the orchestrator.

This service keeps one HamNet model pinned to one GPU so repeated predict jobs
avoid model-load overhead. The orchestrator decides when to create and reuse it.
"""

import argparse
import gc
import json
import logging
import socket
import threading
import time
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
from ..runner.adapters import (
    LoadedModel,
    load_model_any,
    merge_inference_inputs,
    run_model_inference,
    split_model_outputs,
)
from ..runner.prepare import load_graph_data_any
from .operations import finalize_infer_request_result, prepare_infer_request


logger = logging.getLogger(__name__)


def _now() -> float:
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
    num_atoms: int | None = None
    num_edges: int | None = None
    retry_count: int = 0
    last_retry_at: float | None = None
    last_retry_reason: str | None = None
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
            "num_atoms": self.num_atoms,
            "num_edges": self.num_edges,
            "retry_count": self.retry_count,
            "last_retry_at": self.last_retry_at,
            "last_retry_reason": self.last_retry_reason,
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
    batch_wait_ms: int = 100
    max_batch_cases: int = 0
    max_batch_atoms: int = 4096
    max_batch_edges: int = 131072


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
        self.profile_path = self.state_dir / "batch_profile.json"
        self._batch_profile = self._load_batch_profile()
        self.dynamic_max_batch_edges = self._initial_dynamic_max_batch_edges()
        self.preload_error: str | None = None
        self.app = Flask(__name__)
        self._register_routes()
        self._load_jobs()
        self._preload_model_if_needed()

    @property
    def batch_wait_seconds(self) -> float:
        return max(0.0, float(self.config.batch_wait_ms) / 1000.0)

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
                    "batch_wait_ms": int(self.config.batch_wait_ms),
                    "max_batch_cases": int(self.config.max_batch_cases),
                    "max_batch_atoms": int(self.config.max_batch_atoms),
                    "max_batch_edges": int(self.config.max_batch_edges),
                    "dynamic_max_batch_edges": int(self.dynamic_max_batch_edges),
                    "effective_max_batch_edges": int(self._effective_dynamic_max_batch_edges()),
                    "batch_profile": dict(self._batch_profile),
                    "gpu_memory": _cuda_memory_snapshot(self.pinned_device),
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

    def _load_job_payload(self, record: InferJobRecord) -> dict[str, Any]:
        payload = json.loads(Path(record.payload_path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"infer job payload must be a mapping: {record.payload_path}")
        return payload

    def _read_result_payload(self, record: InferJobRecord) -> dict[str, Any] | None:
        result_path = Path(record.result_path)
        if not result_path.exists():
            return None
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None

    def _job_sort_key(self, record: InferJobRecord) -> tuple[float, str]:
        return (float(record.created_at), str(record.job_id))

    def _record_matches_batch(self, record: InferJobRecord, *, model_path: Path, device: str) -> bool:
        if str(record.state or "").strip().lower() != "queued":
            return False
        try:
            record_model = _required_path(record.model_path, field="model_path") if record.model_path else None
        except Exception:
            return False
        if record_model is None or record_model.resolve() != model_path.resolve():
            return False
        return str(device) == self.pinned_device

    def _candidate_fits_batch(
        self,
        *,
        current_cases: int,
        current_atoms: int,
        current_edges: int,
        candidate: InferJobRecord,
        effective_max_edges: int | None = None,
    ) -> bool:
        if int(self.config.max_batch_cases) > 0 and current_cases >= int(self.config.max_batch_cases):
            return False

        next_atoms = current_atoms + max(0, int(candidate.num_atoms or 0))
        next_edges = current_edges + max(0, int(candidate.num_edges or 0))
        max_atoms = int(self.config.max_batch_atoms)
        max_edges = int(self.config.max_batch_edges)
        dynamic_max_edges = int(
            self._effective_dynamic_max_batch_edges() if effective_max_edges is None else effective_max_edges
        )
        if max_atoms > 0 and next_atoms > max_atoms:
            return False
        if max_edges > 0 and next_edges > max_edges:
            return False
        if dynamic_max_edges > 0 and next_edges > dynamic_max_edges:
            return False
        return True

    def _select_batch_records(self, current: InferJobRecord, *, model_path: Path, device: str) -> list[InferJobRecord]:
        queued = sorted(
            (
                record
                for record in self.jobs.values()
                if self._record_matches_batch(record, model_path=model_path, device=device)
            ),
            key=self._job_sort_key,
        )
        if not queued:
            return [current]

        selected: list[InferJobRecord] = []
        total_atoms = 0
        total_edges = 0
        effective_max_edges = int(self._effective_dynamic_max_batch_edges())
        for record in queued:
            if not selected:
                selected.append(record)
                total_atoms += max(0, int(record.num_atoms or 0))
                total_edges += max(0, int(record.num_edges or 0))
                continue
            if not self._candidate_fits_batch(
                current_cases=len(selected),
                current_atoms=total_atoms,
                current_edges=total_edges,
                candidate=record,
                effective_max_edges=effective_max_edges,
            ):
                continue
            selected.append(record)
            total_atoms += max(0, int(record.num_atoms or 0))
            total_edges += max(0, int(record.num_edges or 0))
        return selected or [current]

    def _mark_batch_running(self, records: list[InferJobRecord]) -> None:
        now = _now()
        for record in records:
            if str(record.state or "").strip().lower() in {"success", "failed", "interrupted"}:
                continue
            record.state = "running"
            record.started_at = record.started_at or now
            record.updated_at = now
            self._write_job(record)

    def _write_success_result(self, record: InferJobRecord, result: dict[str, Any]) -> dict[str, Any]:
        response = {"job_type": "infer", "status": "success", "result": result}
        dump_json(Path(record.result_path), response)
        with self.lock:
            record.state = "success"
            record.error = None
            record.traceback = None
            record.finished_at = _now()
            record.updated_at = record.finished_at
            record.summary = {
                "case_id": result.get("case_id"),
                "output_dir": result.get("output_dir"),
                "prediction_hamiltonian_path": result.get("prediction_hamiltonian_path"),
            }
            self._write_job(record)
        return response

    def _write_failure_result(self, record: InferJobRecord, exc: Exception) -> dict[str, Any]:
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

    def _write_retry_result(self, record: InferJobRecord, exc: Exception, *, reason: str) -> dict[str, Any]:
        retry_at = _now()
        payload = {
            "job_type": "infer",
            "status": "retry",
            "retryable": True,
            "reason": str(reason),
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "num_atoms": record.num_atoms,
            "num_edges": record.num_edges,
            "retry_count": int(record.retry_count) + 1,
        }
        dump_json(Path(record.result_path), payload)
        with self.lock:
            record.state = "retry"
            record.error = str(exc)
            record.traceback = payload["traceback"]
            record.retry_count = int(record.retry_count) + 1
            record.last_retry_at = retry_at
            record.last_retry_reason = str(reason)
            record.finished_at = retry_at
            record.updated_at = retry_at
            self._write_job(record)
        return payload

    def _prepare_batch_requests(
        self,
        records: list[InferJobRecord],
    ) -> tuple[list[tuple[InferJobRecord, dict[str, Any], Any]], dict[str, dict[str, Any]]]:
        prepared: list[tuple[InferJobRecord, dict[str, Any], Any]] = []
        terminal_payloads: dict[str, dict[str, Any]] = {}
        for record in records:
            existing = self._read_result_payload(record)
            if existing is not None:
                terminal_payloads[record.job_id] = existing
                continue
            payload = self._load_job_payload(record)
            try:
                request = prepare_infer_request(payload, base_dir=Path.cwd(), job_dir=Path(record.job_dir))
            except Exception as exc:
                terminal_payloads[record.job_id] = self._write_failure_result(record, exc)
                continue
            prepared.append((record, payload, request))
        return prepared, terminal_payloads

    def _execute_prepared_batch(
        self,
        prepared_items: list[tuple[InferJobRecord, dict[str, Any], Any]],
        *,
        loaded: LoadedModel,
    ) -> dict[str, dict[str, Any]]:
        if not prepared_items:
            return {}
        if len(prepared_items) == 1:
            record, _payload, prepared_request = prepared_items[0]
            try:
                pred_output = self._run_model_inference_measured(
                    loaded,
                    inference_input=prepared_request.inference_input,
                    batch_records=[record],
                )
            except Exception as exc:
                if _is_cuda_oom(exc):
                    self._record_cuda_oom([record], exc)
                    return {
                        record.job_id: self._write_retry_result(
                            record,
                            exc,
                            reason="cuda_oom_singleton_requeued",
                        )
                    }
                raise
            result = finalize_infer_request_result(prepared_request, pred_output=pred_output, loaded=loaded)
            return {record.job_id: self._write_success_result(record, result)}

        merged_input, segments = merge_inference_inputs(
            [prepared_request.inference_input for _record, _payload, prepared_request in prepared_items]
        )
        try:
            merged_output = self._run_model_inference_measured(
                loaded,
                inference_input=merged_input,
                batch_records=[record for record, _payload, _prepared_request in prepared_items],
            )
        except Exception as exc:
            if _is_cuda_oom(exc) and len(prepared_items) > 1:
                records = [record for record, _payload, _prepared_request in prepared_items]
                self._record_cuda_oom(records, exc)
                logger.warning(
                    "hot infer | cuda oom during batch forward | batch_size=%d | atoms=%d | edges=%d | "
                    "dynamic_max_edges=%d | retry with split batches",
                    len(prepared_items),
                    sum(max(0, int(record.num_atoms or 0)) for record in records),
                    sum(max(0, int(record.num_edges or 0)) for record in records),
                    int(self.dynamic_max_batch_edges),
                )
                _clear_cuda_after_oom()
                split_at = _split_batch_by_edge_cost(prepared_items)
                left = self._execute_prepared_batch(prepared_items[:split_at], loaded=loaded)
                right = self._execute_prepared_batch(prepared_items[split_at:], loaded=loaded)
                return {**left, **right}
            raise

        split_outputs = split_model_outputs(merged_output, segments)
        responses: dict[str, dict[str, Any]] = {}
        for (record, _payload, prepared_request), pred_output in zip(prepared_items, split_outputs):
            result = finalize_infer_request_result(prepared_request, pred_output=pred_output, loaded=loaded)
            responses[record.job_id] = self._write_success_result(record, result)
        return responses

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

    def _run_model_inference_measured(
        self,
        loaded: LoadedModel,
        *,
        inference_input: dict[str, Any],
        batch_records: list[InferJobRecord],
    ) -> dict[str, Any]:
        device = str(loaded.device)
        measurement = _start_cuda_measurement(device)
        try:
            output = run_model_inference(
                loaded,
                inference_input=inference_input,
                device=device,
            )
        except Exception:
            raise
        finally:
            pass
        peak_delta = _finish_cuda_measurement(device, measurement)
        self._record_batch_success(batch_records, peak_delta_bytes=peak_delta)
        return output

    def _load_batch_profile(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.profile_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return payload if isinstance(payload, dict) else {}

    def _write_batch_profile(self) -> None:
        try:
            dump_json(self.profile_path, dict(self._batch_profile))
        except Exception:
            logger.debug("hot infer | failed to write batch profile", exc_info=True)

    def _initial_dynamic_max_batch_edges(self) -> int:
        hard_limit = max(1, int(self.config.max_batch_edges or 131072))
        profile_limit = _as_positive_int(self._batch_profile.get("safe_max_batch_edges"))
        if profile_limit is not None:
            return max(1, min(hard_limit, profile_limit))

        total_bytes = _cuda_total_memory_bytes(self.pinned_device)
        if total_bytes is None:
            return hard_limit
        total_gib = total_bytes / float(1024**3)
        if total_gib <= 18.0:
            return max(1, min(hard_limit, 49152))
        if total_gib <= 26.0:
            return max(1, min(hard_limit, 98304))
        return hard_limit

    def _effective_dynamic_max_batch_edges(self) -> int:
        """Apply a transient free-memory cap without losing the learned safe limit."""
        limit = max(1, int(self.dynamic_max_batch_edges or self.config.max_batch_edges or 1))
        snapshot = _cuda_memory_snapshot(self.pinned_device)
        if not snapshot.get("available"):
            return limit
        free_bytes = _as_positive_int(snapshot.get("free_bytes"))
        total_bytes = _as_positive_int(snapshot.get("total_bytes"))
        if free_bytes is None or total_bytes is None:
            return limit
        allocated_bytes = _as_positive_int(snapshot.get("allocated_bytes")) or 0
        reserved_bytes = _as_positive_int(snapshot.get("reserved_bytes")) or 0
        reclaimable_cache_bytes = max(0, int(reserved_bytes) - int(allocated_bytes))
        effective_free_bytes = min(int(total_bytes), int(free_bytes) + int(reclaimable_cache_bytes))
        free_fraction = max(0.0, min(1.0, float(effective_free_bytes) / float(total_bytes)))
        target_free_fraction = 0.75
        if free_fraction >= target_free_fraction:
            return limit
        scaled = int(limit * max(0.10, free_fraction / target_free_fraction))
        return max(1, min(limit, scaled))

    def _record_batch_success(self, records: list[InferJobRecord], *, peak_delta_bytes: int | None) -> None:
        if not records:
            return
        edges = sum(max(0, int(record.num_edges or 0)) for record in records)
        atoms = sum(max(0, int(record.num_atoms or 0)) for record in records)
        hard_limit = max(1, int(self.config.max_batch_edges or self.dynamic_max_batch_edges or 1))
        current_limit = max(1, int(self.dynamic_max_batch_edges or hard_limit))
        next_limit = current_limit
        if edges > 0 and edges >= int(0.80 * current_limit) and current_limit < hard_limit:
            next_limit = min(hard_limit, max(current_limit + 1, int(current_limit * 1.15)))
        if peak_delta_bytes is not None:
            self._batch_profile.setdefault("success_samples", 0)
            self._batch_profile["success_samples"] = int(self._batch_profile.get("success_samples", 0)) + 1
            self._batch_profile["last_success_peak_delta_bytes"] = int(peak_delta_bytes)
        self.dynamic_max_batch_edges = int(next_limit)
        self._batch_profile.update(
            {
                "safe_max_batch_edges": int(self.dynamic_max_batch_edges),
                "last_success_edges": int(edges),
                "last_success_atoms": int(atoms),
                "last_success_cases": int(len(records)),
                "last_success_gpu_memory": _cuda_memory_snapshot(self.pinned_device),
                "updated_at": _now(),
            }
        )
        self._write_batch_profile()

    def _record_cuda_oom(self, records: list[InferJobRecord], exc: Exception) -> None:
        edges = sum(max(0, int(record.num_edges or 0)) for record in records)
        atoms = sum(max(0, int(record.num_atoms or 0)) for record in records)
        largest_single = max((max(0, int(record.num_edges or 0)) for record in records), default=1)
        hard_limit = max(1, int(self.config.max_batch_edges or self.dynamic_max_batch_edges or 1))
        if edges > 0 and len(records) > 1:
            proposed = max(largest_single, int(edges * 0.55))
        else:
            proposed = max(1, int(self.dynamic_max_batch_edges * 0.5))
        self.dynamic_max_batch_edges = max(1, min(hard_limit, proposed))
        self._batch_profile.setdefault("oom_samples", 0)
        self._batch_profile["oom_samples"] = int(self._batch_profile.get("oom_samples", 0)) + 1
        self._batch_profile.update(
            {
                "safe_max_batch_edges": int(self.dynamic_max_batch_edges),
                "last_oom_edges": int(edges),
                "last_oom_atoms": int(atoms),
                "last_oom_cases": int(len(records)),
                "last_oom_error": str(exc)[:1000],
                "last_oom_gpu_memory": _cuda_memory_snapshot(self.pinned_device),
                "updated_at": _now(),
            }
        )
        self._write_batch_profile()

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
        num_atoms, num_edges = _estimate_graph_size(section)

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
            num_atoms=num_atoms,
            num_edges=num_edges,
        )
        with self.lock:
            self.jobs[job_id] = record
            self._write_job(record)
            future = self.executor.submit(self._run_predict_job, job_id, section)
            self.futures[job_id] = future
        return self.get_job(job_id)

    def _run_predict_job(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        record = self.jobs[job_id]
        existing = self._read_result_payload(record)
        if existing is not None:
            self._refresh_job(record)
            return existing

        if record.state == "interrupted":
            return self._write_interrupted_result(record, reason=record.error or "interrupted before start")

        if self.batch_wait_seconds > 0:
            time.sleep(self.batch_wait_seconds)

        batch_size = 0
        selected_records: list[InferJobRecord] = []
        try:
            model_path = _required_path(payload.get("model"), field="model")
            device = self._resolve_request_device(payload)
            with self.lock:
                current = self.jobs[job_id]
                existing = self._read_result_payload(current)
                if existing is not None:
                    self._refresh_job(current)
                    return existing
                if current.state == "interrupted":
                    return self._write_interrupted_result(current, reason=current.error or "interrupted before start")
                selected_records = self._select_batch_records(current, model_path=model_path, device=device)
                self._mark_batch_running(selected_records)
                batch_size = len(selected_records)
                self.active_requests += batch_size

            loaded = self._ensure_model_loaded(model_path, device=device)
            prepared_items, terminal_payloads = self._prepare_batch_requests(selected_records)
            responses = dict(terminal_payloads)
            if prepared_items:
                responses.update(self._execute_prepared_batch(prepared_items, loaded=loaded))
            response = responses.get(job_id)
            if response is None:
                self._refresh_job(record)
                response = self._read_result_payload(record)
            if response is None:
                raise RuntimeError(f"hot infer batch completed without result payload for job {job_id}")
            return response
        except Exception as exc:
            for candidate in selected_records:
                if self._read_result_payload(candidate) is None:
                    self._write_failure_result(candidate, exc)
            existing_failure = self._read_result_payload(record)
            if existing_failure is not None:
                return existing_failure
            return self._write_failure_result(record, exc)
        finally:
            with self.lock:
                self.active_requests = max(0, self.active_requests - max(0, batch_size))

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
                elif payload.get("status") == "retry":
                    record.state = "retry"
                    record.error = payload.get("error")
                    record.traceback = payload.get("traceback")
                    record.last_retry_reason = payload.get("reason")
                elif payload.get("status") == "interrupted":
                    record.state = "interrupted"
                    record.error = payload.get("error")
                if record.finished_at is None and record.state in {"success", "failed"}:
                    record.finished_at = _now()
                if record.finished_at is None and record.state == "retry":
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


def _estimate_graph_size(payload: dict[str, Any]) -> tuple[int | None, int | None]:
    graph_data_path = payload.get("graph_data_path")
    if graph_data_path in (None, ""):
        return None, None
    try:
        graph = load_graph_data_any(Path(str(graph_data_path)).expanduser().resolve())
    except Exception:
        return None, None
    try:
        z = graph.get("z")
        num_atoms = int(getattr(z, "shape", [0])[0]) if z is not None else 0
    except Exception:
        num_atoms = None
    try:
        edge_index = graph.get("edge_index")
        if edge_index is None or len(getattr(edge_index, "shape", ())) != 2:
            num_edges = 0
        else:
            num_edges = int(edge_index.shape[1])
    except Exception:
        num_edges = None
    return num_atoms, num_edges


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    if "out of memory" in message or "cuda oom" in message:
        return True
    return isinstance(exc, torch.cuda.OutOfMemoryError)


def _split_batch_by_edge_cost(prepared_items: list[tuple[InferJobRecord, dict[str, Any], Any]]) -> int:
    if len(prepared_items) <= 1:
        return 1
    costs = [max(1, int(record.num_edges or 0) + 32 * int(record.num_atoms or 0)) for record, _payload, _request in prepared_items]
    half = sum(costs) / 2.0
    running = 0
    best_index = 1
    best_distance = float("inf")
    for index, cost in enumerate(costs[:-1], start=1):
        running += cost
        distance = abs(running - half)
        if distance < best_distance:
            best_distance = distance
            best_index = index
    return max(1, min(len(prepared_items) - 1, best_index))


def _clear_cuda_after_oom() -> None:
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _cuda_total_memory_bytes(device: str) -> int | None:
    try:
        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.get_device_properties(torch.device(device)).total_memory)
    except Exception:
        return None


def _cuda_memory_snapshot(device: str) -> dict[str, Any]:
    try:
        if not torch.cuda.is_available():
            return {"available": False}
        torch_device = torch.device(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
        props = torch.cuda.get_device_properties(torch_device)
        return {
            "available": True,
            "device": str(torch_device),
            "name": str(getattr(props, "name", "")),
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
            "allocated_bytes": int(torch.cuda.memory_allocated(torch_device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(torch_device)),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _start_cuda_measurement(device: str) -> dict[str, int] | None:
    try:
        if not torch.cuda.is_available():
            return None
        torch_device = torch.device(device)
        before = int(torch.cuda.memory_allocated(torch_device))
        torch.cuda.reset_peak_memory_stats(torch_device)
        return {"before_allocated": before}
    except Exception:
        return None


def _finish_cuda_measurement(device: str, measurement: dict[str, int] | None) -> int | None:
    if measurement is None:
        return None
    try:
        torch_device = torch.device(device)
        peak = int(torch.cuda.max_memory_allocated(torch_device))
        return max(0, peak - int(measurement.get("before_allocated", 0)))
    except Exception:
        return None


def _as_positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except Exception:
        return None
    return parsed if parsed > 0 else None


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
    parser.add_argument("--batch-wait-ms", type=int, default=100, help="queueing window before batch dispatch")
    parser.add_argument("--max-batch-cases", type=int, default=0, help="max cases per forward pass (0=unlimited)")
    parser.add_argument("--max-batch-atoms", type=int, default=4096, help="max total atoms per forward pass")
    parser.add_argument("--max-batch-edges", type=int, default=131072, help="max total edges per forward pass")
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
            batch_wait_ms=max(0, int(args.batch_wait_ms)),
            max_batch_cases=max(0, int(args.max_batch_cases)),
            max_batch_atoms=max(0, int(args.max_batch_atoms)),
            max_batch_edges=max(0, int(args.max_batch_edges)),
        )
    )
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
