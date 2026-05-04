from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hambench.orchestrator.hot_infer import HotInferManager, HotInferServiceRecord, _service_key
from hambench.service.infer_server import HotInferServer, InferJobRecord, InferServerConfig


def test_hot_infer_manager_wait_ready_false_does_not_block(monkeypatch, tmp_path: Path) -> None:
    manager = HotInferManager(state_dir=tmp_path / "state")
    called = {"waited": False}

    def fake_submit_service(**kwargs):
        job_dir = tmp_path / "state" / "services" / "svc123"
        job_dir.mkdir(parents=True, exist_ok=True)
        record = HotInferServiceRecord(
            service_id="svc123",
            service_key="key123",
            model_path=str(tmp_path / "model.hamnet.pt"),
            device="cuda",
            partition="8-4090",
            gpus=1,
            cpus_per_task=1,
            mem_gb=16,
            time_limit="01:00:00",
            python_exec="/usr/bin/python",
            module=None,
            max_workers=1,
            bind_host="0.0.0.0",
            job_dir=str(job_dir),
            script_path=str(job_dir / "job.sbatch.sh"),
            stdout_path=str(job_dir / "slurm.out"),
            stderr_path=str(job_dir / "slurm.err"),
            server_info_path=str(job_dir / "server_info.json"),
            created_at=0.0,
            updated_at=0.0,
            slurm_job_id="12345",
            status="submitted",
        )
        manager._write_record(record)
        return record

    def fake_wait(record):
        called["waited"] = True
        return record

    monkeypatch.setattr(manager, "_submit_service", fake_submit_service)
    monkeypatch.setattr(manager, "_wait_for_service_ready", fake_wait)
    monkeypatch.setattr(manager, "_refresh_record", lambda record: record)

    service = manager.ensure_service(
        model_path=tmp_path / "model.hamnet.pt",
        device="cuda",
        partition="8-4090",
        gpus=1,
        cpus_per_task=1,
        mem_gb=16,
        time_limit="01:00:00",
        wait_ready=False,
    )

    assert service["status"] == "submitted"
    assert called["waited"] is False


def test_infer_server_preloads_model(monkeypatch, tmp_path: Path) -> None:
    loaded = {"count": 0}
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo")

    def fake_load_model_any(path: Path, device: str):
        loaded["count"] += 1

        class _Loaded:
            kind = "hamnet"
            nao_max = 26
            model = object()

        return _Loaded()

    monkeypatch.setattr("hambench.service.infer_server.load_model_any", fake_load_model_any)

    server = HotInferServer(
        InferServerConfig(
            state_dir=tmp_path / "state",
            server_info_path=tmp_path / "server_info.json",
            device="cuda",
            preload_model_path=model_path,
        )
    )

    assert loaded["count"] == 1
    server._ensure_model_loaded(model_path, device="cuda")
    assert loaded["count"] == 1
    client = server.app.test_client()
    response = client.get("/ready")
    payload = response.get_json()
    assert response.status_code == 200
    assert payload["ready"] is True
    assert payload["cached_models"] == 1


def test_infer_server_ignores_per_request_device_override(monkeypatch, tmp_path: Path) -> None:
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo")

    def fake_load_model_any(path: Path, device: str):
        class _Loaded:
            kind = "hamnet"
            nao_max = 26
            model = object()
            device = "cuda"

        return _Loaded()

    monkeypatch.setattr("hambench.service.infer_server.load_model_any", fake_load_model_any)

    server = HotInferServer(
        InferServerConfig(
            state_dir=tmp_path / "state",
            server_info_path=tmp_path / "server_info.json",
            device="cuda",
            preload_model_path=model_path,
        )
    )

    job = server.submit_predict_job({"model": str(model_path), "device": "cpu"})
    payload_path = Path(job["payload_path"])
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert payload["device"] == "cuda"
    assert "infer_device" not in payload


def test_hot_infer_query_predict_marks_failed_after_repeated_health_failures(monkeypatch, tmp_path: Path) -> None:
    manager = HotInferManager(state_dir=tmp_path / "state", request_timeout=1.0)
    service_dir = tmp_path / "state" / "services" / "svcdead"
    service_dir.mkdir(parents=True, exist_ok=True)
    (service_dir / "server_info.json").write_text(json.dumps({"host": "dead", "port": 1234}), encoding="utf-8")
    record = HotInferServiceRecord(
        service_id="svcdead",
        service_key="deadkey",
        model_path=str(tmp_path / "model.hamnet.pt"),
        device="cuda",
        partition="8-4090",
        gpus=1,
        cpus_per_task=1,
        mem_gb=16,
        time_limit="01:00:00",
        python_exec="/usr/bin/python",
        module=None,
        max_workers=1,
        bind_host="0.0.0.0",
        job_dir=str(service_dir),
        script_path=str(service_dir / "job.sbatch.sh"),
        stdout_path=str(service_dir / "slurm.out"),
        stderr_path=str(service_dir / "slurm.err"),
        server_info_path=str(service_dir / "server_info.json"),
        created_at=0.0,
        updated_at=0.0,
        slurm_job_id="12345",
        status="ready",
        service_url="http://dead:1234",
        last_healthy_at=1.0,
        health_fail_count=2,
    )
    manager._write_record(record)

    def fake_query(_job_ids: list[str]) -> dict[str, str]:
        return {"12345": "RUNNING"}

    monkeypatch.setattr("hambench.orchestrator.hot_infer.query_slurm_states", fake_query)

    result = manager.query_predict(record.to_dict(), "job123")

    assert result["state"] == "failed"
    assert "unreachable" in str(result["error"]).lower()


def test_hot_infer_manager_recreates_failed_service_for_same_key(monkeypatch, tmp_path: Path) -> None:
    manager = HotInferManager(state_dir=tmp_path / "state")
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo")
    key = _service_key(
        model_path=model_path.resolve(),
        device="cuda",
    )
    service_dir = tmp_path / "state" / "services" / "svcold"
    service_dir.mkdir(parents=True, exist_ok=True)
    failed = HotInferServiceRecord(
        service_id="svcold",
        service_key=key,
        model_path=str(model_path),
        device="cuda",
        partition="8-4090",
        gpus=1,
        cpus_per_task=1,
        mem_gb=16,
        time_limit="01:00:00",
        python_exec="/usr/bin/python",
        module=None,
        max_workers=1,
        bind_host="0.0.0.0",
        job_dir=str(service_dir),
        script_path=str(service_dir / "job.sbatch.sh"),
        stdout_path=str(service_dir / "slurm.out"),
        stderr_path=str(service_dir / "slurm.err"),
        server_info_path=str(service_dir / "server_info.json"),
        created_at=0.0,
        updated_at=0.0,
        status="failed",
        error="dead",
    )
    manager._write_record(failed)

    created = {"count": 0}

    def fake_submit_service(**kwargs):
        created["count"] += 1
        new_dir = tmp_path / "state" / "services" / "svcnew"
        new_dir.mkdir(parents=True, exist_ok=True)
        record = HotInferServiceRecord(
            service_id="svcnew",
            service_key=key,
            model_path=str(kwargs["model_path"]),
            device="cuda",
            partition="8-4090",
            gpus=1,
            cpus_per_task=1,
            mem_gb=16,
            time_limit="01:00:00",
            python_exec="/usr/bin/python",
            module=None,
            max_workers=1,
            bind_host="0.0.0.0",
            job_dir=str(new_dir),
            script_path=str(new_dir / "job.sbatch.sh"),
            stdout_path=str(new_dir / "slurm.out"),
            stderr_path=str(new_dir / "slurm.err"),
            server_info_path=str(new_dir / "server_info.json"),
            created_at=1.0,
            updated_at=1.0,
            status="submitted",
        )
        manager._write_record(record)
        return record

    monkeypatch.setattr(manager, "_submit_service", fake_submit_service)
    monkeypatch.setattr(manager, "_refresh_record", lambda record: record)

    service = manager.ensure_service(
        model_path=model_path,
        device="cuda",
        partition="8-4090",
        gpus=1,
        cpus_per_task=1,
        mem_gb=16,
        time_limit="01:00:00",
        wait_ready=False,
    )

    assert created["count"] == 1
    assert service["service_id"] == "svcnew"


def test_hot_infer_script_loads_module(tmp_path: Path) -> None:
    manager = HotInferManager(state_dir=tmp_path / "state")
    job_dir = tmp_path / "state" / "services" / "svcmod"
    job_dir.mkdir(parents=True, exist_ok=True)
    record = HotInferServiceRecord(
        service_id="svcmod",
        service_key="modkey",
        model_path=str(tmp_path / "model.hamnet.pt"),
        device="cuda",
        partition="4v100",
        gpus=1,
        cpus_per_task=1,
        mem_gb=16,
        time_limit="01:00:00",
        python_exec="/usr/bin/python",
        module="compiler/oneAPI/2024.2.1",
        max_workers=1,
        bind_host="0.0.0.0",
        job_dir=str(job_dir),
        script_path=str(job_dir / "job.sbatch.sh"),
        stdout_path=str(job_dir / "slurm.out"),
        stderr_path=str(job_dir / "slurm.err"),
        server_info_path=str(job_dir / "server_info.json"),
        created_at=0.0,
        updated_at=0.0,
    )

    manager._write_script(record)
    text = (job_dir / "job.sbatch.sh").read_text(encoding="utf-8")
    assert "module purge >/dev/null 2>&1 || true" in text
    assert "module load compiler/oneAPI/2024.2.1" in text


def test_hot_infer_script_omits_mem_and_time_when_unset(tmp_path: Path) -> None:
    manager = HotInferManager(state_dir=tmp_path / "state")
    job_dir = tmp_path / "state" / "services" / "svcnolimit"
    job_dir.mkdir(parents=True, exist_ok=True)
    record = HotInferServiceRecord(
        service_id="svcnolimit",
        service_key="nolimitkey",
        model_path=str(tmp_path / "model.hamnet.pt"),
        device="cuda",
        partition="8-4090",
        gpus=1,
        cpus_per_task=1,
        mem_gb=None,
        time_limit=None,
        python_exec="/usr/bin/python",
        module=None,
        max_workers=1,
        bind_host="0.0.0.0",
        job_dir=str(job_dir),
        script_path=str(job_dir / "job.sbatch.sh"),
        stdout_path=str(job_dir / "slurm.out"),
        stderr_path=str(job_dir / "slurm.err"),
        server_info_path=str(job_dir / "server_info.json"),
        created_at=0.0,
        updated_at=0.0,
    )

    manager._write_script(record)
    text = (job_dir / "job.sbatch.sh").read_text(encoding="utf-8")
    assert "#SBATCH --mem=" not in text
    assert "#SBATCH --time=" not in text


def test_hot_infer_script_includes_batching_flags(tmp_path: Path) -> None:
    manager = HotInferManager(
        state_dir=tmp_path / "state",
        batch_wait_ms=250,
        max_batch_cases=8,
        max_batch_atoms=8192,
        max_batch_edges=262144,
    )
    job_dir = tmp_path / "state" / "services" / "svcbatch"
    job_dir.mkdir(parents=True, exist_ok=True)
    record = HotInferServiceRecord(
        service_id="svcbatch",
        service_key="batchkey",
        model_path=str(tmp_path / "model.hamnet.pt"),
        device="cuda",
        partition="8-4090",
        gpus=1,
        cpus_per_task=1,
        mem_gb=None,
        time_limit=None,
        python_exec="/usr/bin/python",
        max_workers=1,
        bind_host="0.0.0.0",
        job_dir=str(job_dir),
        script_path=str(job_dir / "job.sbatch.sh"),
        stdout_path=str(job_dir / "slurm.out"),
        stderr_path=str(job_dir / "slurm.err"),
        server_info_path=str(job_dir / "server_info.json"),
        created_at=0.0,
        updated_at=0.0,
        batch_wait_ms=250,
        max_batch_cases=8,
        max_batch_atoms=8192,
        max_batch_edges=262144,
    )

    manager._write_script(record)
    text = (job_dir / "job.sbatch.sh").read_text(encoding="utf-8")
    assert "--batch-wait-ms 250" in text
    assert "--max-batch-cases 8" in text
    assert "--max-batch-atoms 8192" in text
    assert "--max-batch-edges 262144" in text


def test_hot_infer_server_batches_two_jobs_into_one_forward(monkeypatch, tmp_path: Path) -> None:
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo")
    graph_path = tmp_path / "graph_data.npz"
    np.savez(graph_path, z=np.array([1, 1]), edge_index=np.array([[0], [1]], dtype=np.int64))

    calls: dict[str, list[object]] = {"merge": [], "infer": [], "finalize": []}

    def fake_load_model_any(path: Path, device: str):
        return SimpleNamespace(kind="hamnet", nao_max=26, model=object(), device=device)

    def fake_prepare(payload: dict[str, object], *, base_dir: Path, job_dir: Path):
        _ = base_dir
        case_id = Path(str(payload["output_dir"])).name
        return SimpleNamespace(
            case_id=case_id,
            output_dir=str(payload["output_dir"]),
            inference_input={"case_id": case_id},
        )

    def fake_merge(inference_inputs: list[dict[str, object]]):
        calls["merge"].append([item["case_id"] for item in inference_inputs])
        return {"batch_case_ids": [item["case_id"] for item in inference_inputs]}, ["seg0", "seg1"]

    def fake_run_model_inference(loaded, *, inference_input: dict[str, object], device: str):
        _ = (loaded, device)
        calls["infer"].append(inference_input)
        case_ids = list(inference_input["batch_case_ids"])
        return {"case_ids": np.asarray(case_ids, dtype=object)}

    def fake_split(output: dict[str, np.ndarray], segments: list[str]):
        _ = segments
        return [{"case_id": np.asarray([case_id], dtype=object)} for case_id in output["case_ids"].tolist()]

    def fake_finalize(prepared_request, *, pred_output: dict[str, np.ndarray], loaded):
        _ = loaded
        case_id = str(pred_output["case_id"][0])
        calls["finalize"].append(case_id)
        return {
            "case_id": case_id,
            "output_dir": prepared_request.output_dir,
            "prediction_hamiltonian_path": str(Path(prepared_request.output_dir) / "prediction.npy"),
        }

    monkeypatch.setattr("hambench.service.infer_server.load_model_any", fake_load_model_any)
    monkeypatch.setattr("hambench.service.infer_server.prepare_infer_request", fake_prepare)
    monkeypatch.setattr("hambench.service.infer_server.merge_inference_inputs", fake_merge)
    monkeypatch.setattr("hambench.service.infer_server.run_model_inference", fake_run_model_inference)
    monkeypatch.setattr("hambench.service.infer_server.split_model_outputs", fake_split)
    monkeypatch.setattr("hambench.service.infer_server.finalize_infer_request_result", fake_finalize)

    server = HotInferServer(
        InferServerConfig(
            state_dir=tmp_path / "state",
            server_info_path=tmp_path / "server_info.json",
            device="cuda",
            batch_wait_ms=200,
            preload_model_path=model_path,
        )
    )

    job1 = server.submit_predict_job(
        {"model": str(model_path), "graph_data_path": str(graph_path), "output_dir": str(tmp_path / "infer_case_1")}
    )
    job2 = server.submit_predict_job(
        {"model": str(model_path), "graph_data_path": str(graph_path), "output_dir": str(tmp_path / "infer_case_2")}
    )

    result1 = server.futures[job1["job_id"]].result(timeout=5)
    result2 = server.futures[job2["job_id"]].result(timeout=5)

    assert result1["status"] == "success"
    assert result2["status"] == "success"
    assert len(calls["merge"]) == 1
    assert calls["merge"][0] == ["infer_case_1", "infer_case_2"]
    assert len(calls["infer"]) == 1
    assert calls["finalize"] == ["infer_case_1", "infer_case_2"]


def test_hot_infer_server_splits_batch_after_cuda_oom(monkeypatch, tmp_path: Path) -> None:
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo")
    graph_path = tmp_path / "graph_data.npz"
    np.savez(graph_path, z=np.array([1, 1]), edge_index=np.array([[0], [1]], dtype=np.int64))

    calls: list[tuple[str, object]] = []

    def fake_load_model_any(path: Path, device: str):
        return SimpleNamespace(kind="hamnet", nao_max=26, model=object(), device=device)

    def fake_prepare(payload: dict[str, object], *, base_dir: Path, job_dir: Path):
        _ = (base_dir, job_dir)
        case_id = Path(str(payload["output_dir"])).name
        return SimpleNamespace(
            case_id=case_id,
            output_dir=str(payload["output_dir"]),
            inference_input={"case_id": case_id},
        )

    def fake_merge(inference_inputs: list[dict[str, object]]):
        case_ids = [str(item["case_id"]) for item in inference_inputs]
        return {"batch_case_ids": case_ids}, ["seg"] * len(case_ids)

    def fake_run_model_inference(loaded, *, inference_input: dict[str, object], device: str):
        _ = (loaded, device)
        batch_case_ids = inference_input.get("batch_case_ids")
        if batch_case_ids is not None:
            calls.append(("batch", list(batch_case_ids)))
            raise RuntimeError("CUDA out of memory while processing batch")
        case_id = str(inference_input["case_id"])
        calls.append(("single", case_id))
        return {"case_id": np.asarray([case_id], dtype=object)}

    def fake_finalize(prepared_request, *, pred_output: dict[str, np.ndarray], loaded):
        _ = loaded
        case_id = str(pred_output["case_id"][0])
        return {
            "case_id": case_id,
            "output_dir": prepared_request.output_dir,
            "prediction_hamiltonian_path": str(Path(prepared_request.output_dir) / "prediction.npy"),
        }

    monkeypatch.setattr("hambench.service.infer_server.load_model_any", fake_load_model_any)
    monkeypatch.setattr("hambench.service.infer_server.prepare_infer_request", fake_prepare)
    monkeypatch.setattr("hambench.service.infer_server.merge_inference_inputs", fake_merge)
    monkeypatch.setattr("hambench.service.infer_server.run_model_inference", fake_run_model_inference)
    monkeypatch.setattr("hambench.service.infer_server.finalize_infer_request_result", fake_finalize)
    monkeypatch.setattr("torch.cuda.empty_cache", lambda: None)

    server = HotInferServer(
        InferServerConfig(
            state_dir=tmp_path / "state",
            server_info_path=tmp_path / "server_info.json",
            device="cuda",
            batch_wait_ms=200,
            preload_model_path=model_path,
        )
    )

    job1 = server.submit_predict_job(
        {"model": str(model_path), "graph_data_path": str(graph_path), "output_dir": str(tmp_path / "infer_case_1")}
    )
    job2 = server.submit_predict_job(
        {"model": str(model_path), "graph_data_path": str(graph_path), "output_dir": str(tmp_path / "infer_case_2")}
    )

    result1 = server.futures[job1["job_id"]].result(timeout=5)
    result2 = server.futures[job2["job_id"]].result(timeout=5)

    assert result1["status"] == "success"
    assert result2["status"] == "success"
    assert calls[0] == ("batch", ["infer_case_1", "infer_case_2"])
    assert ("single", "infer_case_1") in calls
    assert ("single", "infer_case_2") in calls


def test_hot_infer_server_marks_singleton_cuda_oom_retry_not_failed(monkeypatch, tmp_path: Path) -> None:
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo")
    graph_path = tmp_path / "graph_data.npz"
    np.savez(graph_path, z=np.array([1, 1]), edge_index=np.array([[0], [1]], dtype=np.int64))

    def fake_load_model_any(path: Path, device: str):
        return SimpleNamespace(kind="hamnet", nao_max=26, model=object(), device=device)

    def fake_prepare(payload: dict[str, object], *, base_dir: Path, job_dir: Path):
        _ = (base_dir, job_dir)
        case_id = Path(str(payload["output_dir"])).name
        return SimpleNamespace(
            case_id=case_id,
            output_dir=str(payload["output_dir"]),
            inference_input={"case_id": case_id},
        )

    def fake_run_model_inference(loaded, *, inference_input: dict[str, object], device: str):
        _ = (loaded, inference_input, device)
        raise RuntimeError("CUDA out of memory while processing singleton")

    monkeypatch.setattr("hambench.service.infer_server.load_model_any", fake_load_model_any)
    monkeypatch.setattr("hambench.service.infer_server.prepare_infer_request", fake_prepare)
    monkeypatch.setattr("hambench.service.infer_server.run_model_inference", fake_run_model_inference)
    monkeypatch.setattr("torch.cuda.empty_cache", lambda: None)

    server = HotInferServer(
        InferServerConfig(
            state_dir=tmp_path / "state",
            server_info_path=tmp_path / "server_info.json",
            device="cuda",
            batch_wait_ms=0,
            preload_model_path=model_path,
        )
    )

    job = server.submit_predict_job(
        {"model": str(model_path), "graph_data_path": str(graph_path), "output_dir": str(tmp_path / "infer_case")}
    )
    result = server.futures[job["job_id"]].result(timeout=5)
    record = server.get_job(job["job_id"])

    assert result["status"] == "retry"
    assert result["retryable"] is True
    assert record["state"] == "retry"
    assert record["retry_count"] == 1
    assert not (Path(record["job_dir"]) / "FAILURE.json").exists()


def test_hot_infer_server_uses_current_free_memory_as_batch_cap(monkeypatch, tmp_path: Path) -> None:
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo")

    def fake_cuda_memory_snapshot(_device: str) -> dict[str, object]:
        return {
            "available": True,
            "free_bytes": 8 * 1024**3,
            "total_bytes": 16 * 1024**3,
        }

    monkeypatch.setattr("hambench.service.infer_server._cuda_memory_snapshot", fake_cuda_memory_snapshot)

    server = HotInferServer(
        InferServerConfig(
            state_dir=tmp_path / "state",
            server_info_path=tmp_path / "server_info.json",
            device="cuda",
            batch_wait_ms=0,
            max_batch_edges=100_000,
        )
    )
    server.dynamic_max_batch_edges = 100_000

    records: list[InferJobRecord] = []
    for index, (case_name, edges) in enumerate(
        (
            ("current", 40_000),
            ("too_large", 50_000),
            ("small_later", 20_000),
        ),
        start=1,
    ):
        job_dir = tmp_path / f"job_{case_name}"
        job_dir.mkdir()
        record = InferJobRecord(
            job_id=case_name,
            state="queued",
            created_at=float(index),
            updated_at=float(index),
            payload_path=str(job_dir / "payload.json"),
            result_path=str(job_dir / "result.json"),
            job_dir=str(job_dir),
            model_path=str(model_path),
            output_dir=str(tmp_path / case_name),
            num_atoms=10,
            num_edges=edges,
        )
        records.append(record)
        server.jobs[record.job_id] = record

    assert server._effective_dynamic_max_batch_edges() == 66_666

    selected = server._select_batch_records(records[0], model_path=model_path, device="cuda")

    assert [record.job_id for record in selected] == ["current", "small_later"]


def test_hot_infer_server_treats_own_cuda_cache_as_reusable(monkeypatch, tmp_path: Path) -> None:
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo")

    def fake_cuda_memory_snapshot(_device: str) -> dict[str, object]:
        return {
            "available": True,
            "free_bytes": 4 * 1024**3,
            "total_bytes": 16 * 1024**3,
            "allocated_bytes": 1 * 1024**3,
            "reserved_bytes": 10 * 1024**3,
        }

    monkeypatch.setattr("hambench.service.infer_server._cuda_memory_snapshot", fake_cuda_memory_snapshot)

    server = HotInferServer(
        InferServerConfig(
            state_dir=tmp_path / "state",
            server_info_path=tmp_path / "server_info.json",
            device="cuda",
            batch_wait_ms=0,
            max_batch_edges=100_000,
        )
    )
    server.dynamic_max_batch_edges = 100_000

    assert server._effective_dynamic_max_batch_edges() == 100_000


def test_hot_infer_reuses_ready_service_for_same_model_with_different_requested_resources(
    monkeypatch, tmp_path: Path
) -> None:
    manager = HotInferManager(state_dir=tmp_path / "state")
    model_path = tmp_path / "model.hamnet.pt"
    model_path.write_bytes(b"demo")
    key = _service_key(model_path=model_path.resolve(), device="cuda")
    service_dir = tmp_path / "state" / "services" / "svcreuse"
    service_dir.mkdir(parents=True, exist_ok=True)
    record = HotInferServiceRecord(
        service_id="svcreuse",
        service_key=key,
        model_path=str(model_path),
        device="cuda",
        partition="8-4090",
        gpus=1,
        cpus_per_task=1,
        mem_gb=16,
        time_limit="01:00:00",
        python_exec="/usr/bin/python",
        module=None,
        max_workers=1,
        bind_host="0.0.0.0",
        job_dir=str(service_dir),
        script_path=str(service_dir / "job.sbatch.sh"),
        stdout_path=str(service_dir / "slurm.out"),
        stderr_path=str(service_dir / "slurm.err"),
        server_info_path=str(service_dir / "server_info.json"),
        created_at=0.0,
        updated_at=0.0,
        slurm_job_id="12345",
        status="ready",
        service_url="http://reuse:1234",
    )
    manager._write_record(record)
    created = {"count": 0}

    monkeypatch.setattr(manager, "_refresh_record", lambda value: value)

    def fake_submit_service(**kwargs):
        created["count"] += 1
        raise AssertionError("should reuse existing ready service instead of creating a new one")

    monkeypatch.setattr(manager, "_submit_service", fake_submit_service)

    service = manager.ensure_service(
        model_path=model_path,
        device="cuda",
        partition="auto",
        gpus=4,
        cpus_per_task=8,
        mem_gb=64,
        time_limit="08:00:00",
        python_exec="/opt/custom/python",
        module="cuda/12.4",
        wait_ready=False,
    )

    assert created["count"] == 0
    assert service["service_id"] == "svcreuse"
    assert service["service_key"] == key


def test_hot_infer_reclaims_idle_ready_service_without_followup(monkeypatch, tmp_path: Path) -> None:
    manager = HotInferManager(state_dir=tmp_path / "state", idle_ttl_sec=10.0)
    service_dir = tmp_path / "state" / "services" / "svcidle"
    service_dir.mkdir(parents=True, exist_ok=True)
    record = HotInferServiceRecord(
        service_id="svcidle",
        service_key="idlekey",
        model_path=str(tmp_path / "model.hamnet.pt"),
        device="cuda",
        partition="8-4090",
        gpus=1,
        cpus_per_task=1,
        mem_gb=16,
        time_limit="01:00:00",
        python_exec="/usr/bin/python",
        module=None,
        max_workers=1,
        bind_host="0.0.0.0",
        job_dir=str(service_dir),
        script_path=str(service_dir / "job.sbatch.sh"),
        stdout_path=str(service_dir / "slurm.out"),
        stderr_path=str(service_dir / "slurm.err"),
        server_info_path=str(service_dir / "server_info.json"),
        created_at=0.0,
        updated_at=0.0,
        slurm_job_id="12345",
        slurm_state="RUNNING",
        status="ready",
        ready_at=0.0,
        last_used_at=0.0,
    )
    manager._write_record(record)
    cancelled: list[list[str]] = []

    monkeypatch.setattr("hambench.orchestrator.hot_infer.query_slurm_states", lambda job_ids: {"12345": "RUNNING"})

    def fake_run(command: list[str], **kwargs):
        cancelled.append(command)
        class _Result:
            returncode = 0
        return _Result()

    monkeypatch.setattr("hambench.orchestrator.hot_infer.subprocess.run", fake_run)

    result = manager.reclaim_idle_services(now=100.0, idle_ttl_sec=10.0, max_startup_age_sec=300.0)

    assert result["reclaimed"]
    assert cancelled == [["scancel", "12345"]]
    stored = json.loads((service_dir / "service.json").read_text(encoding="utf-8"))
    assert stored["status"] == "reclaimed"
    assert "idle ttl exceeded" in str(stored["reclaim_reason"])


def test_hot_infer_keeps_idle_ready_service_warm_when_followup_exists(monkeypatch, tmp_path: Path) -> None:
    manager = HotInferManager(state_dir=tmp_path / "state", idle_ttl_sec=10.0)
    service_dir = tmp_path / "state" / "services" / "svcidlekeep"
    service_dir.mkdir(parents=True, exist_ok=True)
    record = HotInferServiceRecord(
        service_id="svcidlekeep",
        service_key="idlekeep",
        model_path=str(tmp_path / "model.hamnet.pt"),
        device="cuda",
        partition="8-4090",
        gpus=1,
        cpus_per_task=1,
        mem_gb=16,
        time_limit="01:00:00",
        python_exec="/usr/bin/python",
        module=None,
        max_workers=1,
        bind_host="0.0.0.0",
        job_dir=str(service_dir),
        script_path=str(service_dir / "job.sbatch.sh"),
        stdout_path=str(service_dir / "slurm.out"),
        stderr_path=str(service_dir / "slurm.err"),
        server_info_path=str(service_dir / "server_info.json"),
        created_at=0.0,
        updated_at=0.0,
        slurm_job_id="67890",
        slurm_state="RUNNING",
        status="ready",
        ready_at=0.0,
        last_used_at=0.0,
    )
    manager._write_record(record)
    cancelled: list[list[str]] = []

    monkeypatch.setattr("hambench.orchestrator.hot_infer.query_slurm_states", lambda job_ids: {"67890": "RUNNING"})

    def fake_run(command: list[str], **kwargs):
        cancelled.append(command)
        class _Result:
            returncode = 0
        return _Result()

    monkeypatch.setattr("hambench.orchestrator.hot_infer.subprocess.run", fake_run)

    result = manager.reclaim_idle_services(
        now=100.0,
        idle_ttl_sec=10.0,
        max_startup_age_sec=300.0,
        keep_warm_service_keys={"idlekeep"},
    )

    assert result["reclaimed"] == []
    assert cancelled == []
    stored = json.loads((service_dir / "service.json").read_text(encoding="utf-8"))
    assert stored["status"] == "ready"
    assert stored.get("reclaim_reason") is None


def test_hot_infer_reclaims_stuck_warming_service(monkeypatch, tmp_path: Path) -> None:
    manager = HotInferManager(state_dir=tmp_path / "state", max_startup_age_sec=30.0)
    service_dir = tmp_path / "state" / "services" / "svcwarm"
    service_dir.mkdir(parents=True, exist_ok=True)
    record = HotInferServiceRecord(
        service_id="svcwarm",
        service_key="warmkey",
        model_path=str(tmp_path / "model.hamnet.pt"),
        device="cuda",
        partition="8-4090",
        gpus=1,
        cpus_per_task=1,
        mem_gb=16,
        time_limit="01:00:00",
        python_exec="/usr/bin/python",
        module=None,
        max_workers=1,
        bind_host="0.0.0.0",
        job_dir=str(service_dir),
        script_path=str(service_dir / "job.sbatch.sh"),
        stdout_path=str(service_dir / "slurm.out"),
        stderr_path=str(service_dir / "slurm.err"),
        server_info_path=str(service_dir / "server_info.json"),
        created_at=0.0,
        updated_at=0.0,
        slurm_job_id="12345",
        slurm_state="RUNNING",
        status="warming",
    )
    manager._write_record(record)
    cancelled: list[list[str]] = []

    monkeypatch.setattr("hambench.orchestrator.hot_infer.query_slurm_states", lambda job_ids: {"12345": "RUNNING"})

    def fake_run(command: list[str], **kwargs):
        cancelled.append(command)
        class _Result:
            returncode = 0
        return _Result()

    monkeypatch.setattr("hambench.orchestrator.hot_infer.subprocess.run", fake_run)

    result = manager.reclaim_idle_services(now=100.0, idle_ttl_sec=1800.0, max_startup_age_sec=30.0)

    assert result["reclaimed"]
    assert cancelled == [["scancel", "12345"]]
    stored = json.loads((service_dir / "service.json").read_text(encoding="utf-8"))
    assert stored["status"] == "reclaimed"
    assert "startup age exceeded" in str(stored["reclaim_reason"])
