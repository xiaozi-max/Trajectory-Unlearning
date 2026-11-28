#!/usr/bin/env bash
set -euo pipefail

# Frozen-Base rollout collection only. Model work stays on the local GPU host;
# ECS is used only for benchmark sandbox/tool actions.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"

export RISK_GIRPO_ENV_LOADED=1
export OPENHANDS_GATEWAY_URL="${OPENHANDS_GATEWAY_URL:-http://127.0.0.1:18099}"
export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}"
export TRAINER_ENV="${TRAINER_ENV:-$root/work/envs/trainer-py312}"
export GPU_COUNT="${GPU_COUNT:-1}"
export GPU_IDS="${GPU_IDS:-1}"
export GPU_MIN_MEMORY_MB="${GPU_MIN_MEMORY_MB:-18000}"
export GPU_MAX_UTIL="${GPU_MAX_UTIL:-10}"
export GPU_WAIT_SECONDS="${GPU_WAIT_SECONDS:-30}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
export GROUP_SIZE="${GROUP_SIZE:-4}"
export MAX_STEPS="${MAX_STEPS:-10}"
export COLLECT_DRIVER_SIZE="${COLLECT_DRIVER_SIZE:-16}"
export TRAINER_LOGGER="${TRAINER_LOGGER:-[console]}"
export RUN_TAG="${RUN_TAG:-collect_$(date -u +%Y%m%dT%H%M%SZ)}"

gateway_code="$(curl -sS --max-time 10 -o /dev/null -w "%{http_code}" "$OPENHANDS_GATEWAY_URL/openapi.json" || true)"
[[ "$gateway_code" = 200 ]] || { echo "Gateway unavailable at $OPENHANDS_GATEWAY_URL (HTTP $gateway_code)" >&2; exit 2; }
echo "[collect] Gateway ready at $OPENHANDS_GATEWAY_URL; benchmark actions will run in ECS Docker"
exec env STAGE=collect RUN_TAG="$RUN_TAG" \
  bash "$root/scripts/experiments/run_research_pipeline.sh" "$@"
