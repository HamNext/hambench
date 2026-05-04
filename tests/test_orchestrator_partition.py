from __future__ import annotations

import json
from pathlib import Path

from hambench.orchestrator.config import build_orchestrator_config
from hambench.cluster.partition import (
    GPU_PARTITION,
    CPU_PARTITION,
    InsufficientSlurmResourcesError,
    reserve_best_partition,
    scan_slurm_partition_inventory,
    update_slurm_partition_status_cache,
)


class _FakePipeline:
    def __init__(self, client: "_FakeRedis") -> None:
        self.client = client
        self.ops: list[tuple[str, tuple[object, ...]]] = []

    def __enter__(self) -> "_FakePipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def watch(self, key: str) -> None:
        return None

    def unwatch(self) -> None:
        return None

    def hget(self, key: str, field: str) -> str | None:
        return self.client.hget(key, field)

    def multi(self) -> None:
        return None

    def hset(self, key: str, field: str, value: str) -> None:
        self.ops.append(("hset", (key, field, value)))

    def delete(self, key: str) -> None:
        self.ops.append(("delete", (key,)))

    def execute(self) -> list[int]:
        out: list[int] = []
        for name, args in self.ops:
            if name == "delete":
                self.client.delete(*args)
            elif name == "hset":
                self.client.hset(*args)
            out.append(1)
        self.ops.clear()
        return out


class _FakeRedis:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))

    def hget(self, key: str, field: str) -> str | None:
        return self.hashes.get(key, {}).get(field)

    def hset(self, key: str, field: str, value: str) -> int:
        self.hashes.setdefault(key, {})[field] = value
        return 1

    def delete(self, key: str) -> int:
        self.hashes.pop(key, None)
        return 1

    def pipeline(self) -> _FakePipeline:
        return _FakePipeline(self)


def test_build_orchestrator_config_resolves_paths(tmp_path: Path) -> None:
    cfg = build_orchestrator_config(
        {
            "state_dir": "orch_state",
            "stage_state_dir": "stage_state",
            "redis_port": 6380,
        },
        base_dir=tmp_path,
    )

    assert cfg.state_dir == (tmp_path / "orch_state").resolve()
    assert cfg.stage_state_dir == (tmp_path / "stage_state").resolve()
    assert cfg.redis_port == 6380
    assert "backend" not in cfg.default_parameters
    assert "prepare_partition" not in cfg.default_parameters
    assert "postprocess_partition" not in cfg.default_parameters


def test_default_hamkit_tasks_include_reported_physics(tmp_path: Path) -> None:
    cfg = build_orchestrator_config({}, base_dir=tmp_path)

    assert cfg.default_parameters["hamkit_tasks"] == [
        "band",
        "berry",
        "pdos",
        "optical_conductivity",
        "polarization",
        "effective_mass",
    ]


def test_reserve_best_partition_updates_idle_cpu_count() -> None:
    client = _FakeRedis()
    client.hset(
        "slurm_partition_status",
        "chu",
        json.dumps({"state": "aggregated", "idle_cpus": 16, "total_cpus": 32, "idle_gpus": 0, "total_gpus": 0}),
    )
    client.hset(
        "slurm_partition_status",
        "xu",
        json.dumps({"state": "aggregated", "idle_cpus": 8, "total_cpus": 64, "idle_gpus": 0, "total_gpus": 0}),
    )

    chosen = reserve_best_partition(client, ncpus=4, partition_type=CPU_PARTITION, default_partition="chu")
    assert chosen == "chu"
    updated = json.loads(client.hget("slurm_partition_status", "chu") or "{}")
    assert updated["idle_cpus"] == 12


def test_reserve_best_partition_updates_gpu_count() -> None:
    client = _FakeRedis()
    client.hset(
        "slurm_partition_status",
        "8-4090",
        json.dumps(
            {
                "state": "aggregated",
                "partition_type": GPU_PARTITION,
                "idle_cpus": 120,
                "total_cpus": 216,
                "idle_gpus": 6,
                "total_gpus": 16,
            }
        ),
    )

    chosen = reserve_best_partition(
        client,
        ncpus=1,
        gpus=1,
        partition_type=GPU_PARTITION,
        default_partition="8-4090",
        require_available=True,
    )
    assert chosen == "8-4090"
    updated = json.loads(client.hget("slurm_partition_status", "8-4090") or "{}")
    assert updated["idle_cpus"] == 119
    assert updated["idle_gpus"] == 5


def test_reserve_best_partition_prefers_requested_partition_when_available() -> None:
    client = _FakeRedis()
    client.hset(
        "slurm_partition_status",
        "auto-rich",
        json.dumps(
            {
                "state": "aggregated",
                "partition_type": GPU_PARTITION,
                "idle_cpus": 128,
                "total_cpus": 128,
                "idle_gpus": 8,
                "total_gpus": 8,
            }
        ),
    )
    client.hset(
        "slurm_partition_status",
        "8-4090",
        json.dumps(
            {
                "state": "aggregated",
                "partition_type": GPU_PARTITION,
                "idle_cpus": 16,
                "total_cpus": 16,
                "idle_gpus": 1,
                "total_gpus": 1,
            }
        ),
    )

    chosen = reserve_best_partition(
        client,
        ncpus=1,
        gpus=1,
        partition_type=GPU_PARTITION,
        default_partition="8-4090",
        require_available=True,
    )

    assert chosen == "8-4090"
    requested = json.loads(client.hget("slurm_partition_status", "8-4090") or "{}")
    other = json.loads(client.hget("slurm_partition_status", "auto-rich") or "{}")
    assert requested["idle_gpus"] == 0
    assert other["idle_gpus"] == 8


def test_scan_slurm_partition_inventory_classifies_cpu_and_gpu(monkeypatch) -> None:
    class _Result:
        def __init__(self, stdout: str) -> None:
            self.stdout = stdout

    def fake_run(command, *args, **kwargs):
        if command[:3] == ["scontrol", "show", "nodes"]:
            return _Result(
                "NodeName=c1 CPUAlloc=0 CPUEfctv=16 CPUTot=16 Gres=(null) State=IDLE Partitions=chu CfgTRES=cpu=16 AllocTRES=\n"
                "NodeName=o1 CPUAlloc=8 CPUEfctv=32 CPUTot=32 Gres=gpu:rtx4090:8 State=MIXED Partitions=8-4090 CfgTRES=cpu=32,gres/gpu=8 AllocTRES=cpu=8,gres/gpu=3\n"
            )
        if command[:3] == ["squeue", "-h", "-o"]:
            return _Result("")
        raise AssertionError(command)

    monkeypatch.setattr("hambench.cluster.partition.subprocess.run", fake_run)
    data = scan_slurm_partition_inventory()
    assert data["chu"]["partition_type"] == CPU_PARTITION
    assert data["8-4090"]["partition_type"] == GPU_PARTITION
    assert data["8-4090"]["gres"] == "gpu:rtx4090:8"
    assert data["8-4090"]["idle_cpus"] == 24
    assert data["8-4090"]["idle_gpus"] == 5
    assert data["8-4090"]["total_gpus"] == 8


def test_update_slurm_partition_status_cache(monkeypatch) -> None:
    client = _FakeRedis()

    class _Result:
        def __init__(self, stdout: str) -> None:
            self.stdout = stdout

    def fake_run(command, *args, **kwargs):
        if command[:3] == ["scontrol", "show", "nodes"]:
            return _Result(
                "NodeName=c1 CPUAlloc=0 CPUEfctv=16 CPUTot=16 Gres=(null) State=IDLE Partitions=chu CfgTRES=cpu=16 AllocTRES=\n"
                "NodeName=q1 CPUAlloc=16 CPUEfctv=28 CPUTot=28 Gres=gpu:v100:4 State=MIXED Partitions=4v100 CfgTRES=cpu=28,gres/gpu=4 AllocTRES=cpu=16,gres/gpu=1\n"
            )
        if command[:3] == ["squeue", "-h", "-o"]:
            return _Result("")
        raise AssertionError(command)

    monkeypatch.setattr("hambench.cluster.partition.subprocess.run", fake_run)
    data = update_slurm_partition_status_cache(client)
    assert data["chu"]["idle_cpus"] == 16
    assert data["4v100"]["idle_cpus"] == 12
    assert data["4v100"]["idle_gpus"] == 3
    cached = json.loads(client.hget("slurm_partition_status", "4v100") or "{}")
    assert cached["partition_type"] == GPU_PARTITION


def test_require_available_raises_when_gpu_capacity_missing(monkeypatch) -> None:
    client = _FakeRedis()
    client.hset(
        "slurm_partition_status",
        "8-4090",
        json.dumps(
            {
                "state": "aggregated",
                "partition_type": GPU_PARTITION,
                "idle_cpus": 100,
                "total_cpus": 216,
                "idle_gpus": 0,
                "total_gpus": 16,
            }
        ),
    )

    class _Result:
        def __init__(self, stdout: str) -> None:
            self.stdout = stdout

    def fake_run(command, *args, **kwargs):
        if command[:3] == ["scontrol", "show", "nodes"]:
            return _Result(
                "NodeName=c1 CPUAlloc=0 CPUEfctv=16 CPUTot=16 Gres=(null) State=IDLE Partitions=chu CfgTRES=cpu=16 AllocTRES=\n"
            )
        if command[:3] == ["squeue", "-h", "-o"]:
            return _Result("")
        raise AssertionError(command)

    monkeypatch.setattr("hambench.cluster.partition.subprocess.run", fake_run)

    try:
        reserve_best_partition(
            client,
            ncpus=1,
            gpus=1,
            partition_type=GPU_PARTITION,
            default_partition="8-4090",
            require_available=True,
        )
    except InsufficientSlurmResourcesError:
        return
    raise AssertionError("expected InsufficientSlurmResourcesError")


def test_reserve_best_partition_refreshes_stale_cache_for_gpu_requests(monkeypatch) -> None:
    client = _FakeRedis()
    client.hset(
        "slurm_partition_status",
        "chu",
        json.dumps(
            {
                "state": "aggregated",
                "partition_type": CPU_PARTITION,
                "idle_cpus": 64,
                "total_cpus": 192,
                "idle_gpus": 0,
                "total_gpus": 0,
            }
        ),
    )

    class _Result:
        def __init__(self, stdout: str) -> None:
            self.stdout = stdout

    def fake_run(command, *args, **kwargs):
        if command[:3] == ["scontrol", "show", "nodes"]:
            return _Result(
                "NodeName=c1 CPUAlloc=0 CPUEfctv=16 CPUTot=16 Gres=(null) State=IDLE Partitions=chu CfgTRES=cpu=16 AllocTRES=\n"
                "NodeName=o1 CPUAlloc=8 CPUEfctv=32 CPUTot=32 Gres=gpu:rtx4090:8 State=MIXED Partitions=8-4090 CfgTRES=cpu=32,gres/gpu=8 AllocTRES=cpu=8,gres/gpu=3\n"
            )
        if command[:3] == ["squeue", "-h", "-o"]:
            return _Result("")
        raise AssertionError(command)

    monkeypatch.setattr("hambench.cluster.partition.subprocess.run", fake_run)

    chosen = reserve_best_partition(
        client,
        ncpus=1,
        gpus=1,
        partition_type=GPU_PARTITION,
        default_partition="8-4090",
        require_available=True,
    )

    assert chosen == "8-4090"
    cached = json.loads(client.hget("slurm_partition_status", "8-4090") or "{}")
    assert cached["partition_type"] == GPU_PARTITION
    assert cached["idle_gpus"] == 4


def test_scan_slurm_partition_inventory_subtracts_pending_cpu_demand(monkeypatch) -> None:
    class _Result:
        def __init__(self, stdout: str) -> None:
            self.stdout = stdout

    def fake_run(command, *args, **kwargs):
        if command[:3] == ["scontrol", "show", "nodes"]:
            return _Result(
                "NodeName=c1 CPUAlloc=4 CPUEfctv=16 CPUTot=16 Gres=(null) State=MIXED Partitions=chu CfgTRES=cpu=16 AllocTRES=cpu=4\n"
                "NodeName=c2 CPUAlloc=0 CPUEfctv=16 CPUTot=16 Gres=(null) State=IDLE Partitions=chu CfgTRES=cpu=16 AllocTRES=\n"
            )
        if command[:3] == ["squeue", "-h", "-o"]:
            return _Result(
                "chu|hzshi|PENDING|6\n"
                "chu|hzshi|RUNNING|8\n"
                "chu|other|PENDING|100\n"
                "chu|hzshi|PENDING|3\n"
            )
        raise AssertionError(command)

    monkeypatch.setattr("hambench.cluster.partition._current_slurm_user", lambda: "hzshi")
    monkeypatch.setattr("hambench.cluster.partition.subprocess.run", fake_run)

    data = scan_slurm_partition_inventory()

    assert data["chu"]["total_cpus"] == 32
    assert data["chu"]["pending_cpus"] == 9
    assert data["chu"]["idle_cpus"] == 19
