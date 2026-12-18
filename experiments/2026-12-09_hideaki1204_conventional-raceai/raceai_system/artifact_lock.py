from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

import psutil

ARTIFACT_METADATA_VERSION = "raceai_artifact_lock_v1"


def sha256_file(path: str | Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def repository_root(path: str | Path) -> Path:
    candidate = Path(path).resolve()
    if candidate.is_file():
        candidate = candidate.parent
    for directory in (candidate, *candidate.parents):
        if (directory / ".git").exists():
            return directory
    return candidate


def git_commit(path: str | Path) -> str:
    root = repository_root(path)
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            encoding="utf-8",
            errors="strict",
            timeout=15,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unversioned"


def dataset_metadata_path(path: str | Path) -> Path:
    dataset = Path(path)
    return dataset.with_name(f"{dataset.name}.artifact.json")


def freeze_dataset_snapshot(
    dataset_path: str | Path,
    output_dir: str | Path,
    run_tag: str,
) -> tuple[Path, dict]:
    source = Path(dataset_path).resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    snapshot_dir = Path(output_dir).resolve() / "artifacts" / str(run_tag)
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    snapshot = snapshot_dir / source.name
    method = "hardlink"
    try:
        os.link(source, snapshot)
    except OSError:
        method = "copy"
        shutil.copy2(source, snapshot)
    if source.stat().st_size != snapshot.stat().st_size:
        raise RuntimeError("immutable dataset snapshot size mismatch")
    return snapshot, {
        "source_path": str(source),
        "snapshot_path": str(snapshot),
        "method": method,
        "bytes": int(snapshot.stat().st_size),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def freeze_artifact_file(
    source_path: str | Path,
    destination_path: str | Path,
) -> dict:
    source = Path(source_path).resolve()
    destination = Path(destination_path).resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    method = "hardlink"
    try:
        os.link(source, destination)
    except OSError:
        method = "copy"
        shutil.copy2(source, destination)
    if source.stat().st_size != destination.stat().st_size:
        raise RuntimeError("immutable artifact size mismatch")
    return {
        "source_path": str(source),
        "snapshot_path": str(destination),
        "method": method,
        "bytes": int(destination.stat().st_size),
    }


def write_immutable_json(path: str | Path, payload: dict | list) -> Path:
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    return destination


def _file_record(path: Path, sha256: str = "") -> dict:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "bytes": int(stat.st_size),
        "modified_at": datetime.fromtimestamp(stat.st_mtime)
        .astimezone()
        .isoformat(timespec="seconds"),
        "modified_time_ns": int(stat.st_mtime_ns),
        "sha256": sha256 or sha256_file(path),
    }


def _cached_dataset_record(path: Path) -> tuple[dict, dict]:
    metadata: dict = {}
    sidecar = dataset_metadata_path(path)
    if sidecar.exists():
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            metadata = {}
    cached = dict(metadata.get("dataset") or {})
    stat = path.stat()
    valid_cache = (
        str(cached.get("sha256") or "")
        and int(cached.get("bytes") or -1) == int(stat.st_size)
        and int(cached.get("modified_time_ns") or -1) == int(stat.st_mtime_ns)
    )
    return _file_record(path, str(cached["sha256"]) if valid_cache else ""), metadata


def build_artifact_metadata(
    root: str | Path,
    dataset_path: str | Path,
    seeds: Iterable[int],
    *,
    db_snapshot_collected_at: str = "",
) -> dict:
    root_path = repository_root(root)
    dataset = Path(dataset_path).resolve()
    dataset_record, sidecar = _cached_dataset_record(dataset)
    db_path = root_path / "data" / "race_database.db"
    db_source = dict(sidecar.get("db_snapshot") or {})
    collected_at = (
        str(db_snapshot_collected_at or "").strip()
        or str(db_source.get("collected_at") or "").strip()
        or str(dataset_record["modified_at"])
    )
    db_record = {
        "path": str(db_path.resolve()),
        "collected_at": collected_at,
        "timestamp_source": (
            "explicit"
            if db_snapshot_collected_at
            else (
                "dataset_sidecar"
                if db_source.get("collected_at")
                else "dataset_modified_at_fallback"
            )
        ),
    }
    if db_path.exists():
        stat = db_path.stat()
        db_record.update(
            {
                "bytes": int(stat.st_size),
                "modified_at": datetime.fromtimestamp(stat.st_mtime)
                .astimezone()
                .isoformat(timespec="seconds"),
            }
        )
    payload = {
        "version": ARTIFACT_METADATA_VERSION,
        "dataset": dataset_record,
        "code_commit": git_commit(root_path),
        "rng_seeds": sorted({int(seed) for seed in seeds}),
        "db_snapshot": db_record,
    }
    validate_artifact_metadata(payload)
    return payload


def validate_artifact_metadata(payload: dict) -> None:
    dataset = dict(payload.get("dataset") or {})
    db_snapshot = dict(payload.get("db_snapshot") or {})
    missing = []
    if not str(dataset.get("sha256") or ""):
        missing.append("dataset.sha256")
    if not str(payload.get("code_commit") or ""):
        missing.append("code_commit")
    if not isinstance(payload.get("rng_seeds"), list):
        missing.append("rng_seeds")
    if not str(db_snapshot.get("collected_at") or ""):
        missing.append("db_snapshot.collected_at")
    if missing:
        raise ValueError(f"artifact metadata is incomplete: {', '.join(missing)}")


def _pid_is_running(
    pid: int,
    *,
    process_created_at: float | None = None,
    lock_created_at: float | None = None,
) -> bool:
    if pid <= 0:
        return False
    try:
        process = psutil.Process(pid)
        actual_created_at = process.create_time()
        # PID reuse must not make a different process inherit an old job lock.
        if (
            process_created_at is not None
            and abs(actual_created_at - process_created_at) > 5.0
        ):
            return False
        if (
            process_created_at is None
            and lock_created_at is not None
            and actual_created_at > lock_created_at + 5.0
        ):
            return False
        return process.is_running()
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False
    except psutil.AccessDenied:
        # An inaccessible process is not proof that ownership is stale.
        return True


@contextmanager
def workspace_job_lock(
    root: str | Path,
    name: str,
    timeout_seconds: float = 1.0,
    stale_seconds: float = 12 * 60 * 60,
) -> Iterator[Path]:
    """Prevent memory-heavy RaceAI pipelines from running concurrently."""
    lock_path = Path(root) / "logs" / f"{name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    own_process_created_at = psutil.Process(os.getpid()).create_time()
    descriptor: int | None = None
    while descriptor is None:
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            payload = json.dumps(
                {
                    "pid": os.getpid(),
                    "created_at": time.time(),
                    "process_created_at": own_process_created_at,
                }
            )
            os.write(descriptor, payload.encode("ascii"))
        except FileExistsError:
            remove = False
            try:
                payload = json.loads(lock_path.read_text(encoding="ascii"))
                if not isinstance(payload, dict):
                    raise ValueError("invalid lock payload")
                owner_pid = int(payload.get("pid") or 0)
                created_at = float(payload.get("created_at") or 0.0)
                process_created_at = payload.get("process_created_at")
                if process_created_at is not None:
                    process_created_at = float(process_created_at)
                if not math.isfinite(created_at) or (
                    process_created_at is not None
                    and not math.isfinite(process_created_at)
                ):
                    raise ValueError("invalid lock timestamp")
                # A long-running training job remains the owner regardless of age.
                # Age is only a fallback for malformed lock payloads below.
                remove = not _pid_is_running(
                    owner_pid,
                    process_created_at=process_created_at,
                    lock_created_at=created_at,
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                try:
                    remove = time.time() - lock_path.stat().st_mtime > stale_seconds
                except FileNotFoundError:
                    continue
            if remove:
                try:
                    lock_path.unlink()
                except FileNotFoundError:
                    pass
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"workspace job already running: {lock_path}")
            time.sleep(0.2)
    try:
        yield lock_path
    finally:
        if descriptor is not None:
            os.close(descriptor)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


@contextmanager
def manifest_publish_lock(
    manifest_path: str | Path,
    timeout_seconds: float = 60.0,
    stale_seconds: float = 300.0,
) -> Iterator[None]:
    path = Path(manifest_path)
    lock_path = path.with_name(f"{path.name}.publish.lock")
    deadline = time.monotonic() + timeout_seconds
    descriptor: int | None = None
    while descriptor is None:
        try:
            descriptor = os.open(
                lock_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
            os.write(descriptor, str(os.getpid()).encode("ascii"))
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > stale_seconds:
                    lock_path.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"manifest publish lock timed out: {lock_path}")
            time.sleep(0.1)
    try:
        yield
    finally:
        if descriptor is not None:
            os.close(descriptor)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def publish_json_if_newer(path: str | Path, payload: dict) -> bool:
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    incoming_tag = str(payload.get("run_tag") or "")
    with manifest_publish_lock(manifest_path):
        if manifest_path.exists():
            try:
                current = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                current = {}
            current_tag = str(current.get("run_tag") or "")
            if current_tag and incoming_tag and current_tag > incoming_tag:
                return False
        temporary = manifest_path.with_name(f"{manifest_path.name}.tmp.{os.getpid()}")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, manifest_path)
    return True
