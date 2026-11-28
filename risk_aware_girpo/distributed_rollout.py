"""Contracts shared by the split rollout and actor workers."""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Protocol

from risk_aware_girpo.policy_sync import PolicyVersion


class RolloutClient(Protocol):
    """Minimal interface required by the online trainer in split mode."""

    def load_adapter(self, version: PolicyVersion) -> None: ...

    def generate_sequences(self, prompts: Any, policy_version: int) -> Any: ...


class OpenAICompletionRolloutClient:
    """Token-preserving client for a vLLM OpenAI-compatible server."""

    def __init__(self, base_url: str, model: str, *, timeout_seconds: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.loaded_version: int | None = None

    def load_adapter(self, version: PolicyVersion) -> None:
        if self.loaded_version == version.version:
            return
        previous_version = self.loaded_version
        request = urllib.request.Request(
            f"{self.base_url}/v1/load_lora_adapter",
            data=json.dumps({"lora_name": f"policy-{version.version}", "lora_path": str(version.path)}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            if response.status >= 300:
                raise RuntimeError(f"vLLM failed to load adapter version {version.version}: HTTP {response.status}")
        if previous_version is not None:
            unload_request = urllib.request.Request(
                f"{self.base_url}/v1/unload_lora_adapter",
                data=json.dumps({"lora_name": f"policy-{previous_version}"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(unload_request, timeout=self.timeout_seconds) as response:
                if response.status >= 300:
                    raise RuntimeError(
                        f"vLLM failed to unload adapter version {previous_version}: HTTP {response.status}"
                    )
        self.loaded_version = version.version

    def generate_sequences(self, prompts: Any, policy_version: int | None = None) -> Any:
        import torch
        from tensordict import TensorDict
        from verl import DataProto
        from verl.utils.torch_functional import get_response_mask

        if policy_version is not None and self.loaded_version != policy_version:
            raise RuntimeError(f"vLLM adapter version {self.loaded_version} != requested {policy_version}")
        inputs = prompts.batch["input_ids"]
        masks = prompts.batch["attention_mask"]
        positions = prompts.batch["position_ids"]
        pad_id = int(prompts.meta_info["pad_token_id"])
        eos_id = int(prompts.meta_info["eos_token_id"])
        sampling = dict(prompts.meta_info.get("sampling_params", {}))
        sampling.setdefault("max_tokens", int(prompts.meta_info.get("max_response_length", 1024)))
        # Version zero is the actor's initial PEFT state and must be used too;
        # otherwise the first rollout would silently sample from the base model.
        lora_name = f"policy-{policy_version}" if policy_version is not None else None
        response_rows = []
        for row in inputs:
            row_ids = row[row != pad_id].tolist()
            payload = {
                "model": lora_name or self.model,
                "prompt": row_ids,
                "max_tokens": int(sampling.get("max_tokens", 1024)),
                "temperature": float(sampling.get("temperature", 1.0)),
                "top_p": float(sampling.get("top_p", 1.0)),
                "top_k": int(sampling.get("top_k", -1)),
                "return_token_ids": True,
            }
            request = urllib.request.Request(
                f"{self.base_url}/v1/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                result = json.load(response)
            token_ids = result["choices"][0].get("token_ids")
            if token_ids is None:
                raise RuntimeError("vLLM completion response omitted token_ids")
            response_rows.append(torch.tensor(token_ids, dtype=inputs.dtype, device=inputs.device))

        target_len = int(sampling["max_tokens"])
        if any(len(row) > target_len for row in response_rows):
            raise RuntimeError("vLLM returned more tokens than the configured max_tokens")
        response = torch.full((len(response_rows), target_len), pad_id, dtype=inputs.dtype, device=inputs.device)
        for i, row in enumerate(response_rows):
            response[i, : len(row)] = row
        response_mask = get_response_mask(response_id=response, eos_token=eos_id, dtype=masks.dtype)
        seq = torch.cat((inputs, response), dim=-1)
        delta = torch.arange(1, response.shape[1] + 1, device=positions.device).unsqueeze(0).expand(len(response_rows), -1)
        out_positions = torch.cat((positions, positions[:, -1:] + delta), dim=-1)
        out_masks = torch.cat((masks, response_mask), dim=-1)
        batch = TensorDict(
            {
                "prompts": inputs,
                "responses": response,
                "input_ids": seq,
                "rollout_log_probs": torch.zeros_like(response, dtype=torch.float32),
                "attention_mask": out_masks,
                "position_ids": out_positions,
            },
            batch_size=len(response_rows),
        )
        metadata = {"policy_version": self.loaded_version} if self.loaded_version is not None else {}
        return DataProto(batch=batch, meta_info=metadata)


class PolicyVersionGuard:
    """Prevent PPO from updating on trajectories from the wrong policy."""

    def __init__(self, expected_version: int):
        self.expected_version = expected_version

    def verify_rollout_batch(self, batch: Any) -> None:
        meta_info = getattr(batch, "meta_info", None)
        if not isinstance(meta_info, dict) or "policy_version" not in meta_info:
            raise RuntimeError("rollout batch does not declare policy_version")
        actual_version = meta_info["policy_version"]
        if actual_version != self.expected_version:
            raise RuntimeError(
                f"rollout batch expected policy version {self.expected_version}, got {actual_version}"
            )


def validate_split_rollout_config(config: Any, *, tensor_parallel_size: int) -> tuple[int, int] | None:
    """Validate the one-actor-GPU / one-rollout-GPU deployment contract."""

    enabled = bool(config.get("enable", False))
    if not enabled:
        return None
    actor_gpu_ids = [int(value) for value in config.get("actor_gpu_ids", [])]
    rollout_gpu_ids = [int(value) for value in config.get("rollout_gpu_ids", [])]
    if len(actor_gpu_ids) != 1 or len(rollout_gpu_ids) != 1:
        raise ValueError("split rollout requires exactly one actor GPU and one rollout GPU")
    if actor_gpu_ids[0] == rollout_gpu_ids[0]:
        raise ValueError("split rollout actor_gpu_ids and rollout_gpu_ids must be disjoint")
    if tensor_parallel_size != 1:
        raise ValueError("split rollout requires tensor_model_parallel_size=1")
    return actor_gpu_ids[0], rollout_gpu_ids[0]


def require_split_rollout_backend(config: Any, *, tensor_parallel_size: int) -> tuple[int, int] | None:
    """Validate the split deployment contract and return its physical GPU ids."""
    return validate_split_rollout_config(config, tensor_parallel_size=tensor_parallel_size)
