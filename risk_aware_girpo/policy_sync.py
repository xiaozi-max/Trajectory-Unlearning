"""Atomic, versioned LoRA adapter publication for split online rollouts."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path


_ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
_MANIFEST_NAME = "current.json"


@dataclass(frozen=True)
class PolicyVersion:
    """An immutable adapter directory acknowledged by a rollout worker."""

    version: int
    path: Path


def _version_path(root: Path, version: int) -> Path:
    if version < 0:
        raise ValueError("policy version must be non-negative")
    return root / "versions" / str(version)


def _validate_adapter(directory: Path) -> None:
    for name in _ADAPTER_FILES:
        candidate = directory / name
        if not candidate.is_file():
            raise FileNotFoundError(f"adapter publication requires {name}: {candidate}")
        if candidate.stat().st_size == 0:
            raise ValueError(f"adapter publication requires non-empty {name}: {candidate}")


def _write_manifest(root: Path, policy: PolicyVersion) -> None:
    manifest = root / _MANIFEST_NAME
    temporary = root / f".{_MANIFEST_NAME}.{uuid.uuid4().hex}.tmp"
    payload = {"version": policy.version, "path": str(policy.path.relative_to(root))}
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, manifest)


def publish_adapter(staging_dir: Path, root: Path, version: int) -> PolicyVersion:
    """Publish an adapter immutably, then atomically advance ``current.json``.

    An already published version is never replaced. This makes retries safe:
    callers may repeat a completed synchronization without changing the policy
    served by a rollout worker.
    """

    staging = Path(staging_dir)
    publish_root = Path(root)
    _validate_adapter(staging)
    destination = _version_path(publish_root, version)
    policy = PolicyVersion(version=version, path=destination)

    publish_root.mkdir(parents=True, exist_ok=True)
    current = read_published_version(publish_root)
    if current is not None and version < current.version:
        raise ValueError(f"policy version must advance monotonically: current={current.version}, requested={version}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.parent / f".{version}.{uuid.uuid4().hex}.tmp"
        try:
            temporary.mkdir()
            for name in _ADAPTER_FILES:
                shutil.copy2(staging / name, temporary / name)
            _validate_adapter(temporary)
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    _write_manifest(publish_root, policy)
    shutil.rmtree(staging)
    return policy


def read_published_version(root: Path) -> PolicyVersion | None:
    """Return the atomically committed current policy, if one exists."""

    publish_root = Path(root)
    manifest = publish_root / _MANIFEST_NAME
    if not manifest.is_file():
        return None
    with manifest.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    version = int(payload["version"])
    path = publish_root / payload["path"]
    if path != _version_path(publish_root, version):
        raise ValueError("adapter manifest path does not match its version")
    _validate_adapter(path)
    return PolicyVersion(version=version, path=path)
