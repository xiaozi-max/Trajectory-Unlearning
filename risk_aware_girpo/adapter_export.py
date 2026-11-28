"""PEFT adapter extraction helpers for split rollout synchronization."""

from __future__ import annotations

from typing import Any


def extract_lora_adapter_state(full_state_dict: dict[str, Any]) -> dict[str, Any]:
    """Filter a complete FSDP state dict to PEFT-compatible CPU LoRA tensors."""

    adapter_state = {
        key.replace(".default.", "."): value
        for key, value in full_state_dict.items()
        if "lora_" in key.lower()
    }
    if not adapter_state:
        adapter_keys = [key for key in full_state_dict if "lora_" in key.lower()]
        raise RuntimeError(
            "FSDP state dict contains no LoRA tensors "
            f"(state_keys={len(full_state_dict)}, adapter_key_examples={adapter_keys[:5]})"
        )
    return {key: value.detach().to(device="cpu").contiguous() for key, value in adapter_state.items()}
