from __future__ import annotations

"""Launch and supervise the backend processes inside one Slurm bundle job."""

import argparse
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import redis


logger = logging.getLogger(__name__)


def _resolve_executable(name: str) -> str | None:
    direct = shutil.which(name)
    if direct is not None:
        return direct
    if name == "redis-server":
        try:
            import redislite  # type: ignore

            candidate = Path(redislite.__file__).resolve().parent / "bin" / "redis-server"
            if candidate.exists():
                return str(candidate)
        except Exception:
            return None
    return None


@dataclass
class BundleConfig:
    """Resolved configuration for one backend bundle process tree."""

    runtime_config_path: Path
    project_root: Path
    package_root: Path
    runtime_dir: Path
    log_dir: Path
    redis_dir: Path
    state_path: Path
    beat_schedule_path: Path
    redis_host: str
    redis_port: int
    redis_db: int
    celery_concurrency: int


class BackendBundle:
    """Own the child processes that make up one Hambench backend bundle."""

    def __init__(self, config: BundleConfig) -> None:
        self.config = config
        self.children: list[subprocess.Popen[bytes] | subprocess.Popen[str]] = []
        self.redis_process: subprocess.Popen[str] | None = None
        self.celery_process: subprocess.Popen[str] | None = None
        self.server_process: subprocess.Popen[str] | None = None
        self._stopping = False

    def _child_env(self) -> dict[str, str]:
        """Build the environment inherited by Redis, Celery, and the HTTP server."""
        env = dict(os.environ)
        pythonpath_entries = [
            str(self.config.package_root),
            env.get("PYTHONPATH", ""),
        ]
        env["PYTHONPATH"] = ":".join([item for item in pythonpath_entries if item])
        env["HAMBENCH_ORCH_CONFIG"] = str(self.config.runtime_config_path)
        env["HAMBENCH_ORCH_REDIS_HOST"] = self.config.redis_host
        env["HAMBENCH_ORCH_REDIS_PORT"] = str(self.config.redis_port)
        env["HAMBENCH_ORCH_REDIS_DB"] = str(self.config.redis_db)
        return env

    def _spawn(self, command: list[str], *, log_path: Path) -> subprocess.Popen[str]:
        resolved = list(command)
        if command[0] != sys.executable:
            executable = _resolve_executable(command[0])
            if executable is None:
                raise FileNotFoundError(f"required executable not found: {command[0]}")
            resolved[0] = executable
        with log_path.open("w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                resolved,
                cwd=str(self.config.package_root),
                env=self._child_env(),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                text=True,
            )
        self.children.append(process)
        return process

    def _wait_for_redis(self, *, timeout_s: float) -> None:
        deadline = time.time() + timeout_s
        last_error: Exception | None = None
        while time.time() < deadline:
            try:
                client = redis.Redis(
                    host=self.config.redis_host,
                    port=self.config.redis_port,
                    db=self.config.redis_db,
                    decode_responses=True,
                )
                client.ping()
                return
            except Exception as exc:
                last_error = exc
                time.sleep(1.0)
        raise TimeoutError(f"redis did not become ready: {last_error}")

    def _write_state_payload(self) -> None:
        payload = {
            "redis_pid": None if self.redis_process is None else int(self.redis_process.pid),
            "celery_pid": None if self.celery_process is None else int(self.celery_process.pid),
            "server_pid": None if self.server_process is None else int(self.server_process.pid),
            "host": os.environ.get("SLURMD_NODENAME") or os.environ.get("HOSTNAME") or os.uname().nodename,
            "started_at": time.time(),
        }
        self.config.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def start(self) -> None:
        """Start Redis, then Celery, then the HTTP server, and record their PIDs."""
        self.config.log_dir.mkdir(parents=True, exist_ok=True)
        self.config.redis_dir.mkdir(parents=True, exist_ok=True)

        self.redis_process = self._spawn(
            [
                "redis-server",
                "--port",
                str(self.config.redis_port),
                "--bind",
                self.config.redis_host,
                "--dir",
                str(self.config.redis_dir),
                "--save",
                "",
                "--appendonly",
                "yes",
                "--appendfsync",
                "everysec",
            ],
            log_path=self.config.log_dir / "redis.log",
        )
        self._wait_for_redis(timeout_s=60.0)

        self.celery_process = self._spawn(
            [
                sys.executable,
                "-m",
                "celery",
                "-A",
                "hambench.orchestrator.tasks.celery_app",
                "worker",
                "-B",
                "-s",
                str(self.config.beat_schedule_path),
                "--concurrency",
                str(max(1, int(self.config.celery_concurrency))),
                "--loglevel=INFO",
            ],
            log_path=self.config.log_dir / "celery.log",
        )

        self.server_process = self._spawn(
            [
                sys.executable,
                "-m",
                "hambench.orchestrator",
                "--config",
                str(self.config.runtime_config_path),
            ],
            log_path=self.config.log_dir / "backend.log",
        )
        self._write_state_payload()

    def stop(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        for process in [self.server_process, self.celery_process, self.redis_process]:
            if process is None:
                continue
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except Exception:
                try:
                    process.terminate()
                except Exception:
                    pass
        deadline = time.time() + 10.0
        for process in [self.server_process, self.celery_process, self.redis_process]:
            if process is None:
                continue
            while time.time() < deadline:
                if process.poll() is not None:
                    break
                time.sleep(0.2)
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except Exception:
                    try:
                        process.kill()
                    except Exception:
                        pass

    def wait(self) -> int:
        processes = [proc for proc in [self.redis_process, self.celery_process, self.server_process] if proc is not None]
        while True:
            for process in processes:
                code = process.poll()
                if code is not None:
                    logger.warning("backend child exited | pid=%s | code=%s", process.pid, code)
                    self.stop()
                    return int(code)
            time.sleep(1.0)


def build_bundle_config(config_path: Path) -> BundleConfig:
    package_root = Path(__file__).resolve().parents[2]
    project_root = package_root.parent
    runtime_dir = config_path.parent.resolve()
    return BundleConfig(
        runtime_config_path=config_path.resolve(),
        project_root=project_root,
        package_root=package_root,
        runtime_dir=runtime_dir,
        log_dir=runtime_dir / "log",
        redis_dir=runtime_dir / "redis",
        state_path=runtime_dir / "backend" / "bundle_state.json",
        beat_schedule_path=(runtime_dir / "log" / "celerybeat-schedule").resolve(),
        redis_host=os.environ.get("HAMBENCH_ORCH_REDIS_HOST", "127.0.0.1"),
        redis_port=int(os.environ.get("HAMBENCH_ORCH_REDIS_PORT", "6381")),
        redis_db=int(os.environ.get("HAMBENCH_ORCH_REDIS_DB", "0")),
        celery_concurrency=int(os.environ.get("HAMBENCH_CELERY_CONCURRENCY", "1")),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run HamBench backend bundle on a compute node")
    parser.add_argument("--config", required=True, help="runtime config yaml/json path")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    config_path = Path(args.config).expanduser().resolve()
    bundle = BackendBundle(build_bundle_config(config_path))

    def _handle_signal(signum: int, _frame: object) -> None:
        logger.info("received signal=%s, stopping backend bundle", signum)
        bundle.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    bundle.start()
    try:
        return bundle.wait()
    finally:
        bundle.stop()


if __name__ == "__main__":
    raise SystemExit(main())
