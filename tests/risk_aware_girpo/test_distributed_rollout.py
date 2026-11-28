from types import SimpleNamespace

import pytest

from risk_aware_girpo.distributed_rollout import (
    OpenAICompletionRolloutClient,
    PolicyVersionGuard,
    validate_split_rollout_config,
)


def test_policy_version_guard_accepts_the_requested_rollout_version():
    batch = SimpleNamespace(meta_info={"policy_version": 7})

    PolicyVersionGuard(expected_version=7).verify_rollout_batch(batch)


def test_policy_version_guard_rejects_a_stale_rollout_before_update():
    batch = SimpleNamespace(meta_info={"policy_version": 6})

    with pytest.raises(RuntimeError, match="expected policy version 7, got 6"):
        PolicyVersionGuard(expected_version=7).verify_rollout_batch(batch)


def test_policy_version_guard_rejects_a_rollout_without_provenance():
    batch = SimpleNamespace(meta_info={})

    with pytest.raises(RuntimeError, match="does not declare policy_version"):
        PolicyVersionGuard(expected_version=7).verify_rollout_batch(batch)


def test_split_rollout_requires_disjoint_single_gpu_roles():
    with pytest.raises(ValueError, match="must be disjoint"):
        validate_split_rollout_config(
            {"enable": True, "actor_gpu_ids": [0], "rollout_gpu_ids": [0]}, tensor_parallel_size=1
        )


def test_split_rollout_rejects_tensor_parallelism():
    with pytest.raises(ValueError, match="tensor_model_parallel_size=1"):
        validate_split_rollout_config(
            {"enable": True, "actor_gpu_ids": [0], "rollout_gpu_ids": [1]}, tensor_parallel_size=2
        )


def test_disabled_split_rollout_preserves_the_existing_launcher_mode():
    assert validate_split_rollout_config({"enable": False}, tensor_parallel_size=2) is None


def test_vllm_rollout_client_returns_token_aligned_dataproto(monkeypatch):
    torch = pytest.importorskip("torch")
    from tensordict import TensorDict
    from verl import DataProto

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b'{"choices":[{"token_ids":[11, 12, 2]}]}'

    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: FakeResponse())
    batch = TensorDict(
        {
            "input_ids": torch.tensor([[0, 5, 6]], dtype=torch.long),
            "attention_mask": torch.tensor([[0, 1, 1]], dtype=torch.long),
            "position_ids": torch.tensor([[0, 0, 1]], dtype=torch.long),
        },
        batch_size=1,
    )
    prompts = DataProto(
        batch=batch,
        meta_info={"pad_token_id": 0, "eos_token_id": 2, "sampling_params": {"max_tokens": 3}},
    )
    client = OpenAICompletionRolloutClient("http://localhost:8000", "base")

    output = client.generate_sequences(prompts)

    assert isinstance(output, DataProto)
    assert output.batch["responses"].tolist() == [[11, 12, 2]]
    assert output.batch["input_ids"].tolist() == [[0, 5, 6, 11, 12, 2]]
    assert output.batch["attention_mask"].tolist() == [[0, 1, 1, 1, 1, 1]]


def test_version_zero_rollout_uses_the_initial_lora_adapter(monkeypatch):
    torch = pytest.importorskip("torch")
    from tensordict import TensorDict
    from verl import DataProto

    requests = []

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b'{"choices":[{"token_ids":[2]}]}'

    def fake_urlopen(request, **kwargs):
        import json

        requests.append(json.loads(request.data))
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    prompts = DataProto(
        batch=TensorDict(
            {
                "input_ids": torch.tensor([[5]], dtype=torch.long),
                "attention_mask": torch.tensor([[1]], dtype=torch.long),
                "position_ids": torch.tensor([[0]], dtype=torch.long),
            },
            batch_size=1,
        ),
        meta_info={"pad_token_id": 0, "eos_token_id": 2},
    )
    client = OpenAICompletionRolloutClient("http://localhost:8000", "base")
    client.loaded_version = 0

    client.generate_sequences(prompts, policy_version=0)

    assert requests[0]["model"] == "policy-0"


def test_rollout_responses_are_padded_to_configured_max_tokens(monkeypatch):
    torch = pytest.importorskip("torch")
    from tensordict import TensorDict
    from verl import DataProto

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b'{"choices":[{"token_ids":[11, 2]}]}'

    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: FakeResponse())
    prompts = DataProto(
        batch=TensorDict(
            {
                "input_ids": torch.tensor([[5, 6]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
                "position_ids": torch.tensor([[0, 1]], dtype=torch.long),
            },
            batch_size=1,
        ),
        meta_info={"pad_token_id": 0, "eos_token_id": 2, "sampling_params": {"max_tokens": 5}},
    )
    client = OpenAICompletionRolloutClient("http://localhost:8000", "base")

    output = client.generate_sequences(prompts)

    assert output.batch["responses"].shape == (1, 5)
    assert output.batch["responses"].tolist() == [[11, 2, 0, 0, 0]]


def test_loading_new_policy_unloads_the_previous_vllm_adapter(monkeypatch, tmp_path):
    import json
    from pathlib import Path

    from risk_aware_girpo.policy_sync import PolicyVersion

    requests = []

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def fake_urlopen(request, **kwargs):
        requests.append((request.full_url, json.loads(request.data)))
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompletionRolloutClient("http://localhost:8000", "base")
    client.loaded_version = 0

    client.load_adapter(PolicyVersion(version=1, path=Path(tmp_path / "1")))

    assert requests == [
        ("http://localhost:8000/v1/load_lora_adapter", {"lora_name": "policy-1", "lora_path": str(tmp_path / "1")}),
        ("http://localhost:8000/v1/unload_lora_adapter", {"lora_name": "policy-0"}),
    ]


def test_trajectory_collection_preserves_policy_version_metadata():
    from omegaconf import OmegaConf

    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector

    collector = TrajectoryCollector.__new__(TrajectoryCollector)
    collector.config = OmegaConf.create({"env": {"rollout": {"n": 1}}})
    result = collector.gather_rollout_data(
        total_batch_list=[[{"traj_uid": "traj-1", "active_masks": True, "observation": "step"}]],
        episode_rewards=[1.0],
        episode_lengths=[1],
        success={},
        traj_uid=["traj-1"],
        tool_callings=[0],
        meta_info={"policy_version": 3},
    )

    assert result.meta_info["policy_version"] == 3
