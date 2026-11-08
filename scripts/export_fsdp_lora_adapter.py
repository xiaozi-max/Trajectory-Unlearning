#!/usr/bin/env python3
"""Export a loadable PEFT LoRA adapter from a veRL FSDP actor checkpoint.

``verl/workers/fsdp_workers.py::save_checkpoint`` uses
``layered_summon_lora_params`` to write ``lora_adapter/adapter_model.safetensors``.
Under FSDP + param/optimizer offload that helper matches no submodules and
returns an empty dict, so the file is a 16-byte empty safetensors header. The
LoRA weights themselves are NOT lost: ``fsdp_checkpoint_manager`` stores the
whole model (including ``lora_A`` / ``lora_B``) as a ``SHARDED_STATE_DICT`` in
``model_world_size_<W>_rank_<R>.pt``, with DTensors sharded on dim 0.

This offline tool gathers those shards and writes a normal PEFT adapter that
``PeftModel.from_pretrained`` / ``vllm --lora-modules`` can consume.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
import torch.distributed.tensor  # noqa: F401 - register DTensor for weights_only unpickling
from safetensors.torch import save_file
from torch.distributed.tensor.placement_types import Replicate, Shard


def _world_size(actor_dir: Path) -> int:
    for path in actor_dir.glob("model_world_size_*_rank_0.pt"):
        match = re.match(r"model_world_size_(\d+)_rank_0\.pt", path.name)
        if match:
            return int(match.group(1))
    raise FileNotFoundError(f"no FSDP rank-0 shard in {actor_dir}")


def _gather(values: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate DTensor shards in rank order, honouring their placements."""
    first = values[0]
    placements = tuple(first.placements) if isinstance(first, torch.distributed.tensor.DTensor) else ()
    shard_dims = [p.dim for p in placements if isinstance(p, Shard)]
    if not shard_dims:
        if any(isinstance(p, Replicate) for p in placements) or len(values) > 1:
            # Replicated parameters are identical on every rank.
            return values[0].to_local().float().contiguous() if hasattr(values[0], "to_local") else values[0].float().contiguous()
        return first.float().contiguous()
    if len(shard_dims) != 1:
        raise NotImplementedError(f"multi-dimension sharding is not supported: {placements}")
    locals_ = [v.to_local() if hasattr(v, "to_local") else v for v in values]
    return torch.cat(locals_, dim=shard_dims[0]).float().contiguous()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor-dir", required=True, type=Path, help=".../global_step_N/actor")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--base-model-path", default=None, help="override adapter_config base_model_name_or_path")
    args = parser.parse_args()

    world_size = _world_size(args.actor_dir)
    shards = [
        torch.load(
            args.actor_dir / f"model_world_size_{world_size}_rank_{rank}.pt",
            map_location="cpu",
            weights_only=True,
        )
        for rank in range(world_size)
    ]

    lora_keys = [key for key in shards[0] if ".lora_A." in key or ".lora_B." in key]
    if not lora_keys:
        raise RuntimeError("no LoRA tensors found in the FSDP shards")

    tensors: dict[str, torch.Tensor] = {}
    for key in lora_keys:
        # veRL/FSDP keys carry the adapter name: "...lora_A.default.weight".
        # PEFT expects "...lora_A.weight".
        peft_key = re.sub(r"\.lora_([AB])\.default\.", r".lora_\1.", key)
        tensors[peft_key] = _gather([shard[key] for shard in shards])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output_dir / "adapter_model.safetensors"))

    config_path = args.actor_dir / "lora_adapter" / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if args.base_model_path:
        config["base_model_name_or_path"] = args.base_model_path
    (args.output_dir / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    nonzero = sum(int((tensor != 0).any().item()) for tensor in tensors.values())
    print(
        f"[export] shards={world_size} lora_tensors={len(tensors)} nonzero={nonzero} "
        f"max_abs={max(t.abs().max().item() for t in tensors.values()):.6g} -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
