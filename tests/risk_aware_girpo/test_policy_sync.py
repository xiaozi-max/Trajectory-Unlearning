import json

import pytest

from risk_aware_girpo.policy_sync import publish_adapter, read_published_version


def _write_adapter(directory, weights: str = "weights"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter_model.safetensors").write_text(weights, encoding="utf-8")
    (directory / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}), encoding="utf-8")


def test_publish_adapter_commits_a_readable_immutable_version(tmp_path):
    staging = tmp_path / "staging"
    root = tmp_path / "published"
    _write_adapter(staging)

    published = publish_adapter(staging, root, version=3)

    assert published.version == 3
    assert published.path == root / "versions" / "3"
    assert (published.path / "adapter_model.safetensors").read_text(encoding="utf-8") == "weights"
    assert read_published_version(root) == published


def test_failed_publish_keeps_the_last_committed_version(tmp_path):
    root = tmp_path / "published"
    first = tmp_path / "first"
    _write_adapter(first, weights="v1")
    publish_adapter(first, root, version=1)

    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "adapter_model.safetensors").write_text("v2", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        publish_adapter(incomplete, root, version=2)

    assert read_published_version(root).version == 1
    assert (root / "versions" / "1" / "adapter_model.safetensors").read_text(encoding="utf-8") == "v1"
    assert not (root / "versions" / "2").exists()


def test_republishing_a_version_does_not_replace_its_weights(tmp_path):
    root = tmp_path / "published"
    staging = tmp_path / "staging"
    _write_adapter(staging, weights="first")
    publish_adapter(staging, root, version=1)

    _write_adapter(staging, weights="replacement")
    published = publish_adapter(staging, root, version=1)

    assert published.version == 1
    assert (root / "versions" / "1" / "adapter_model.safetensors").read_text(encoding="utf-8") == "first"


def test_publish_rejects_non_monotonic_versions(tmp_path):
    root = tmp_path / "published"
    first = tmp_path / "first"
    _write_adapter(first, weights="v2")
    publish_adapter(first, root, version=2)
    _write_adapter(first, weights="v2")

    with pytest.raises(ValueError, match="must advance monotonically"):
        publish_adapter(first, root, version=1)


def test_successful_publish_removes_transient_staging_directory(tmp_path):
    staging = tmp_path / "staging"
    _write_adapter(staging)

    publish_adapter(staging, tmp_path / "published", version=0)

    assert not staging.exists()
