from __future__ import annotations

"""Slurm partition discovery and lightweight capacity reservation helpers.

The orchestrator uses this module to map stage resource requests onto concrete
CPU/GPU partitions while trying to avoid oversubscribing obviously idle counts.
"""

import json
import logging
import re
import subprocess
import time
from getpass import getuser
from typing import Any, Iterable, Sequence

import redis


PARTITION_STATUS_KEY = "slurm_partition_status"
CPU_PARTITION = "cpu"
GPU_PARTITION = "gpu"

logger = logging.getLogger(__name__)


class InsufficientSlurmResourcesError(RuntimeError):
    """Raised when no currently available Slurm resources satisfy a request."""


def scan_slurm_partition_inventory() -> dict[str, dict[str, Any]]:
    """Collect a best-effort partition inventory from Slurm commands."""
    try:
        return _scan_partition_inventory_from_nodes()
    except Exception as exc:
        logger.warning("node-level slurm inventory scan failed, falling back to sinfo summary: %s", exc)
    return _scan_partition_inventory_from_sinfo()


def update_slurm_partition_status_cache(
    redis_client: redis.Redis[Any],
    *,
    partitions_key: str = PARTITION_STATUS_KEY,
) -> dict[str, dict[str, Any]]:
    """Refresh the Redis cache that dispatch code consults for partition choice."""
    aggregated = scan_slurm_partition_inventory()
    pipe = redis_client.pipeline()
    pipe.delete(partitions_key)
    timestamp = time.time()
    for name, data in aggregated.items():
        payload = dict(data)
        payload["idle_cpus"] = int(payload.get("idle_cpus", 0))
        payload["total_cpus"] = int(payload.get("total_cpus", 0))
        payload["idle_gpus"] = int(payload.get("idle_gpus", 0))
        payload["total_gpus"] = int(payload.get("total_gpus", 0))
        payload["updated_at"] = timestamp
        pipe.hset(partitions_key, name, json.dumps(payload))
    pipe.execute()
    return aggregated


def reserve_best_partition(
    redis_client: redis.Redis[Any],
    *,
    ncpus: int,
    gpus: int = 0,
    partition_type: str,
    default_partition: str | Sequence[str] | None = None,
    partitions_key: str = PARTITION_STATUS_KEY,
    require_available: bool = False,
) -> str:
    """Select a partition and pessimistically decrement cached idle resources."""
    requested_cpus = max(0, int(ncpus))
    requested_gpus = max(0, int(gpus))
    cached = _load_partition_records(redis_client, partitions_key=partitions_key)
    refreshed_once = False
    if not cached:
        try:
            update_slurm_partition_status_cache(redis_client, partitions_key=partitions_key)
            cached = _load_partition_records(redis_client, partitions_key=partitions_key)
            refreshed_once = True
        except Exception as exc:
            logger.warning("failed to refresh slurm partition cache: %s", exc)

    selected = _select_partition_name(
        cached,
        ncpus=requested_cpus,
        gpus=requested_gpus,
        partition_type=partition_type,
        preferred_partitions=default_partition,
        require_available=require_available,
    )
    if not selected and not refreshed_once:
        try:
            update_slurm_partition_status_cache(redis_client, partitions_key=partitions_key)
            cached = _load_partition_records(redis_client, partitions_key=partitions_key)
            selected = _select_partition_name(
                cached,
                ncpus=requested_cpus,
                gpus=requested_gpus,
                partition_type=partition_type,
                preferred_partitions=default_partition,
                require_available=require_available,
            )
        except Exception as exc:
            logger.warning("failed to refresh slurm partition cache: %s", exc)
    if not selected:
        if require_available and cached:
            raise InsufficientSlurmResourcesError(
                f"no available {partition_type} partition satisfies cpus={requested_cpus}, gpus={requested_gpus}"
            )
        fallback = _fallback_partition_name(default_partition, partition_type=partition_type)
        if fallback:
            logger.warning("no detected %s partition available, falling back to %s", partition_type, fallback)
            return fallback
        raise ValueError(f"no {partition_type} slurm partition detected")

    if requested_cpus <= 0 and requested_gpus <= 0:
        return selected

    available_states = {"idle", "mixed", "up", "alloc", "aggregated"}
    try:
        with redis_client.pipeline() as pipe:
            try:
                pipe.watch(partitions_key)
                latest_json = pipe.hget(partitions_key, selected)
                if not latest_json:
                    pipe.unwatch()
                    return selected
                latest = json.loads(latest_json)
                latest_state = str(latest.get("state", "")).lower()
                latest_idle_cpus = int(latest.get("idle_cpus", 0))
                latest_idle_gpus = int(latest.get("idle_gpus", 0))
                latest_type = str(latest.get("partition_type", CPU_PARTITION)).strip().lower()
                if latest_type != str(partition_type).strip().lower():
                    pipe.unwatch()
                    return selected
                if (
                    latest_state not in available_states
                    or latest_idle_cpus < requested_cpus
                    or latest_idle_gpus < requested_gpus
                ):
                    pipe.unwatch()
                    if require_available:
                        raise InsufficientSlurmResourcesError(
                            f"partition={selected} lacks live capacity for cpus={requested_cpus}, gpus={requested_gpus}"
                        )
                    return selected
                latest["idle_cpus"] = latest_idle_cpus - requested_cpus
                latest["idle_gpus"] = latest_idle_gpus - requested_gpus
                pipe.multi()
                pipe.hset(partitions_key, selected, json.dumps(latest))
                results = pipe.execute()
                if results:
                    logger.info(
                        "reserved cpus=%d gpus=%d on partition=%s (%s), remaining_idle_cpus=%d, remaining_idle_gpus=%d",
                        requested_cpus,
                        requested_gpus,
                        selected,
                        partition_type,
                        int(latest["idle_cpus"]),
                        int(latest["idle_gpus"]),
                    )
                return selected
            except redis.WatchError:
                if require_available:
                    raise InsufficientSlurmResourcesError(
                        f"partition reservation conflicted for {selected}; retry next dispatch cycle"
                    )
                logger.warning("partition reservation conflicted, using selected partition without cache decrement: %s", selected)
                return selected
            except InsufficientSlurmResourcesError:
                raise
    except Exception as exc:
        if isinstance(exc, InsufficientSlurmResourcesError):
            raise
        logger.error("failed to reserve slurm partition: %s", exc)
        return selected


def select_partition_for_resources(
    *,
    ncpus: int,
    gpus: int = 0,
    redis_client: redis.Redis[Any] | None = None,
    default_partition: str | Sequence[str] | None = None,
    partitions_key: str = PARTITION_STATUS_KEY,
    require_available: bool = False,
) -> str:
    """Return the best partition for a resource request with optional Redis cache."""
    partition_type = GPU_PARTITION if int(gpus) > 0 else CPU_PARTITION
    if redis_client is not None:
        return reserve_best_partition(
            redis_client,
            ncpus=ncpus,
            gpus=gpus,
            partition_type=partition_type,
            default_partition=default_partition,
            partitions_key=partitions_key,
            require_available=require_available,
        )

    inventory = scan_slurm_partition_inventory()
    selected = _select_partition_name(
        inventory,
        ncpus=max(0, int(ncpus)),
        gpus=max(0, int(gpus)),
        partition_type=partition_type,
        preferred_partitions=default_partition,
        require_available=require_available,
    )
    if selected:
        return selected
    if require_available and inventory:
        raise InsufficientSlurmResourcesError(
            f"no available {partition_type} partition satisfies cpus={max(0, int(ncpus))}, gpus={max(0, int(gpus))}"
        )
    fallback = _fallback_partition_name(default_partition, partition_type=partition_type)
    if fallback:
        return fallback
    raise ValueError(f"no {partition_type} slurm partition detected")


def detect_partition_groups() -> dict[str, list[str]]:
    inventory = scan_slurm_partition_inventory()
    return {
        CPU_PARTITION: _ordered_partitions(inventory, partition_type=CPU_PARTITION),
        GPU_PARTITION: _ordered_partitions(inventory, partition_type=GPU_PARTITION),
    }


def classify_partition_type(gres: str | None) -> str:
    return GPU_PARTITION if _normalize_gres(gres) else CPU_PARTITION


def _scan_partition_inventory_from_nodes() -> dict[str, dict[str, Any]]:
    result = subprocess.run(["scontrol", "show", "nodes", "-o"], capture_output=True, text=True, check=True)
    aggregated: dict[str, dict[str, Any]] = {}
    for raw_line in result.stdout.strip().splitlines():
        if not raw_line.strip():
            continue
        fields = _parse_node_kv_line(raw_line)
        partitions = [item.strip() for item in str(fields.get("Partitions", "")).split(",") if item.strip()]
        if not partitions:
            continue
        state = str(fields.get("State", "")).split("+", 1)[0].strip().lower()
        total_cpus = _safe_int(fields.get("CPUEfctv"), default=_safe_int(fields.get("CPUTot"), default=0))
        alloc_cpus = _safe_int(fields.get("CPUAlloc"), default=0)
        idle_cpus = max(0, total_cpus - alloc_cpus)
        gres = _normalize_gres(fields.get("Gres"))
        total_gpus = max(_parse_tres_gpu_count(fields.get("CfgTRES")), _parse_gres_total(gres))
        alloc_gpus = _parse_tres_gpu_count(fields.get("AllocTRES"))
        idle_gpus = max(0, total_gpus - alloc_gpus)
        partition_type = GPU_PARTITION if total_gpus > 0 or classify_partition_type(gres) == GPU_PARTITION else CPU_PARTITION
        for partition_name in partitions:
            current = aggregated.setdefault(
                partition_name,
                {
                    "partition": partition_name,
                    "partition_type": partition_type,
                    "gres": gres,
                    "idle_cpus": 0,
                    "total_cpus": 0,
                    "idle_gpus": 0,
                    "total_gpus": 0,
                    "states": set(),
                },
            )
            current["idle_cpus"] += idle_cpus
            current["total_cpus"] += total_cpus
            current["idle_gpus"] += idle_gpus
            current["total_gpus"] += total_gpus
            current["states"].add(state)
            if current.get("partition_type") != GPU_PARTITION and partition_type == GPU_PARTITION:
                current["partition_type"] = GPU_PARTITION
            if current.get("gres") in (None, "") and gres:
                current["gres"] = gres

    _apply_pending_partition_demands(aggregated)
    normalized: dict[str, dict[str, Any]] = {}
    for name, payload in aggregated.items():
        states = sorted(str(item) for item in payload.pop("states", set()) if str(item).strip())
        payload["states"] = states
        payload["state"] = "aggregated"
        normalized[name] = payload
    return normalized


def _scan_partition_inventory_from_sinfo() -> dict[str, dict[str, Any]]:
    result = subprocess.run(["sinfo", "-h", "-o", "%P|%G|%T|%C"], capture_output=True, text=True, check=True)
    aggregated: dict[str, dict[str, Any]] = {}
    for raw_line in result.stdout.strip().splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.strip().split("|")
        if len(parts) != 4:
            logger.warning("skip malformed sinfo line: %s", raw_line)
            continue
        partition_name_raw, gres_raw, state_raw, cpu_state = parts
        partition_name = _normalize_partition_name(partition_name_raw)
        if not partition_name:
            continue
        stats = cpu_state.split("/")
        if len(stats) != 4:
            logger.warning("skip malformed sinfo cpu state: %s", raw_line)
            continue
        try:
            idle_cpus = int(stats[1])
            total_cpus = int(stats[3])
        except ValueError:
            logger.warning("skip non-integer sinfo cpu state: %s", raw_line)
            continue
        gres = _normalize_gres(gres_raw)
        total_gpus = _parse_gres_total(gres_raw)
        state = str(state_raw).strip().lower()
        if total_gpus <= 0:
            idle_gpus = 0
        elif state in {"idle", "up"}:
            idle_gpus = total_gpus
        else:
            idle_gpus = 0
        partition_type = GPU_PARTITION if total_gpus > 0 else CPU_PARTITION
        current = aggregated.setdefault(
            partition_name,
            {
                "partition": partition_name,
                "partition_type": partition_type,
                "gres": gres,
                "idle_cpus": 0,
                "total_cpus": 0,
                "idle_gpus": 0,
                "total_gpus": 0,
                "states": set(),
            },
        )
        current["idle_cpus"] += idle_cpus
        current["total_cpus"] += total_cpus
        current["idle_gpus"] += idle_gpus
        current["total_gpus"] += total_gpus
        current["states"].add(state)
        if current.get("partition_type") != GPU_PARTITION and partition_type == GPU_PARTITION:
            current["partition_type"] = GPU_PARTITION
        if current.get("gres") in (None, "") and gres:
            current["gres"] = gres

    _apply_pending_partition_demands(aggregated)
    normalized: dict[str, dict[str, Any]] = {}
    for name, payload in aggregated.items():
        states = sorted(str(item) for item in payload.pop("states", set()) if str(item).strip())
        payload["states"] = states
        payload["state"] = "aggregated"
        normalized[name] = payload
    return normalized


def _apply_pending_partition_demands(aggregated: dict[str, dict[str, Any]]) -> None:
    pending_by_partition = _scan_pending_partition_cpu_demand()
    for partition_name, pending_cpus in pending_by_partition.items():
        current = aggregated.get(partition_name)
        if current is None:
            continue
        current["pending_cpus"] = int(pending_cpus)
        current["idle_cpus"] = max(0, int(current.get("idle_cpus", 0)) - int(pending_cpus))
    for payload in aggregated.values():
        payload.setdefault("pending_cpus", 0)


def _scan_pending_partition_cpu_demand() -> dict[str, int]:
    current_user = _current_slurm_user()
    if not current_user:
        return {}
    try:
        proc = subprocess.run(
            ["squeue", "-h", "-o", "%P|%u|%T|%C"],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception:
        return {}

    pending_by_partition: dict[str, int] = {}
    for raw_line in (proc.stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) != 4:
            continue
        partition_raw, user_raw, state_raw, cpus_raw = parts
        if str(user_raw).strip() != current_user:
            continue
        state = str(state_raw).strip().upper()
        if state != "PENDING":
            continue
        partition_name = _normalize_partition_name(str(partition_raw).split(",", 1)[0])
        if not partition_name:
            continue
        pending_by_partition[partition_name] = pending_by_partition.get(partition_name, 0) + max(0, _safe_int(cpus_raw))
    return pending_by_partition


def _current_slurm_user() -> str:
    return str(getuser() or "").strip()


def _normalize_partition_name(value: str | None) -> str:
    return str(value or "").replace("*", "").strip()


def _normalize_gres(value: str | None) -> str | None:
    text = str(value or "").strip()
    if text.lower() in {"", "(null)", "null", "n/a", "none"}:
        return None
    return text


def _load_partition_records(
    redis_client: redis.Redis[Any],
    *,
    partitions_key: str,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, data_json in redis_client.hgetall(partitions_key).items():
        try:
            payload = json.loads(data_json)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        payload.setdefault("partition", str(name))
        payload.setdefault("partition_type", CPU_PARTITION)
        payload.setdefault("idle_gpus", 0)
        payload.setdefault("total_gpus", 0)
        out[str(name)] = payload
    return out


def _ordered_partitions(records: dict[str, dict[str, Any]], *, partition_type: str) -> list[str]:
    candidates = [
        {
            "name": str(name),
            "idle_cpus": int(payload.get("idle_cpus", 0)),
            "total_cpus": int(payload.get("total_cpus", 0)),
            "idle_gpus": int(payload.get("idle_gpus", 0)),
            "total_gpus": int(payload.get("total_gpus", 0)),
        }
        for name, payload in records.items()
        if str(payload.get("partition_type", CPU_PARTITION)).strip().lower() == str(partition_type).strip().lower()
    ]
    candidates.sort(
        key=lambda item: (
            -int(item["idle_gpus"]),
            -int(item["idle_cpus"]),
            -int(item["total_gpus"]),
            -int(item["total_cpus"]),
            str(item["name"]),
        )
    )
    return [str(item["name"]) for item in candidates]


def _select_partition_name(
    records: dict[str, dict[str, Any]],
    *,
    ncpus: int,
    gpus: int,
    partition_type: str,
    preferred_partitions: str | Sequence[str] | None,
    require_available: bool,
) -> str | None:
    filtered = _partition_candidates(records, partition_type=partition_type)
    if not filtered:
        return None

    requested_cpus = max(0, int(ncpus))
    requested_gpus = max(0, int(gpus))
    preferred = list(_iter_preferred_partitions(preferred_partitions))
    if preferred:
        candidates_by_name = {str(item["name"]): item for item in filtered}
        preferred_matches = [
            candidates_by_name[name]
            for name in preferred
            if name in candidates_by_name
        ]
        for item in preferred_matches:
            if int(item["idle_cpus"]) >= requested_cpus and int(item["idle_gpus"]) >= requested_gpus:
                return str(item["name"])
        if require_available:
            return None
        if preferred_matches:
            return str(preferred_matches[0]["name"])

    satisfiable = [
        item
        for item in filtered
        if int(item["idle_cpus"]) >= requested_cpus and int(item["idle_gpus"]) >= requested_gpus
    ]
    if satisfiable:
        return str(satisfiable[0]["name"])
    if require_available:
        return None

    return str(filtered[0]["name"])


def _partition_candidates(records: dict[str, dict[str, Any]], *, partition_type: str) -> list[dict[str, Any]]:
    available_states = {"idle", "mixed", "up", "alloc", "aggregated"}
    candidates: list[dict[str, Any]] = []
    for name, payload in records.items():
        state = str(payload.get("state", "")).strip().lower()
        if state not in available_states:
            continue
        if str(payload.get("partition_type", CPU_PARTITION)).strip().lower() != str(partition_type).strip().lower():
            continue
        candidates.append(
            {
                "name": str(name),
                "idle_cpus": int(payload.get("idle_cpus", 0)),
                "total_cpus": int(payload.get("total_cpus", 0)),
                "idle_gpus": int(payload.get("idle_gpus", 0)),
                "total_gpus": int(payload.get("total_gpus", 0)),
            }
        )
    candidates.sort(
        key=lambda item: (
            -int(item["idle_gpus"]),
            -int(item["idle_cpus"]),
            -int(item["total_gpus"]),
            -int(item["total_cpus"]),
            str(item["name"]),
        )
    )
    return candidates


def _iter_preferred_partitions(preferred: str | Sequence[str] | None) -> Iterable[str]:
    if preferred in (None, ""):
        return ()
    if isinstance(preferred, str):
        return (preferred,)
    return tuple(str(item) for item in preferred if str(item).strip())


def _fallback_partition_name(preferred: str | Sequence[str] | None, *, partition_type: str) -> str | None:
    preferred_names = [name for name in _iter_preferred_partitions(preferred) if name]
    if preferred_names:
        return preferred_names[0]
    if str(partition_type).strip().lower() == CPU_PARTITION:
        return "chu"
    return None


def _parse_node_kv_line(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for match in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)=([^ ]+)", line):
        out[match.group(1)] = match.group(2)
    return out


def _parse_tres_gpu_count(value: Any) -> int:
    text = str(value or "").strip()
    if not text:
        return 0
    match = re.search(r"(?:^|,)gres/gpu(?::[^=,]+)?=(\d+)", text)
    if not match:
        return 0
    return max(0, int(match.group(1)))


def _parse_gres_total(value: Any) -> int:
    text = str(value or "").strip()
    if not text or text.lower() in {"(null)", "null", "n/a", "none"}:
        return 0
    match = re.search(r"gpu(?::[^:,(]+)?:(\d+)", text)
    if not match:
        return 0
    return max(0, int(match.group(1)))


def _safe_int(value: Any, *, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)
