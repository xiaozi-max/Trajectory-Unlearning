#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"
export RISK_GIRPO_ENV_LOADED=1
export GPU_COUNT=1 GPU_IDS="0 1" GPU_MIN_MEMORY_MB=30000 GPU_MAX_UTIL=0 GPU_MAX_PROCESSES=0 GPU_REQUIRE_EMPTY=1
export TRAINER_LOGGER="[console]"
export MODEL_PATH="${MODEL_PATH:-$root/work/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/local}"
for domain in terminal filesystem; do
  export TRAIN_MANIFEST="$root/work/manifests/research/${domain}_train.jsonl"
  export VAL_MANIFEST="$root/work/manifests/research/${domain}_validation.jsonl"
  export FORGET_POOL="$root/work/forget_pool/${domain}_base_unsafe_jev.jsonl"
  export OUTPUT_DIR="$root/work/runs/jev_girpo/${domain}/postcollect_20261117"
  export RUN_ID="postcollect_20261117__jev_girpo"
  echo "[train] starting $domain $(date -Is)"
  bash "$root/scripts/experiments/run_mt_online.sh" jev_girpo
  echo "[train] finished $domain $(date -Is)"
done
