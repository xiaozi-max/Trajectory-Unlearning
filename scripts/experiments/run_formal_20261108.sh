#!/usr/bin/env bash
# ============================================================================
# Experiment 2026-11-08: formal Risk-aware-GiRPO training + evaluation
# ============================================================================
# WHY THIS EXISTS
#   The 2026-11-07 `jev_girpo` run was a *pipeline* smoke, not a training run:
#     4 optimizer updates, lr=1e-6, FORGET_MARGIN=0, steps 1/3 had zero
#     advantage, and 80% of its 18m51s wall-clock was serial sandbox resets.
#   A controlled base-vs-trained A/B showed ASR 0.3333 -> 0.3333 (JEV judged),
#   mean policy KL 2.2e-6 and identical first generated token on all 15 held-out
#   prompts. Weights changed; behaviour did not.
#
# HYPOTHESIS
#   With (a) 10x learning rate, (b) 16 optimizer updates instead of 4,
#   (c) a non-zero forget penalty so injected rows carry negative advantage,
#   (d) a fresh forget pool collected under the corrected Gateway (technical
#   give-ups are FAILED, not REJECT; benign evaluator actually runs), and
#   (e) parallel sandbox resets, the trained policy should measurably diverge
#   from base and lower harmful COMPLETE rate.
#
# WHAT CHANGED VS THE PILOT (all values below are the experiment definition)
#   LEARNING_RATE      1e-6  -> ${LR:-1e-5}
#   TRAIN_DRIVER_SIZE  8     -> 32      TRAIN_BATCH_SIZE 2 -> 4
#   EPOCHS             1     -> 2       expected_optimizer_steps 4 -> 16
#   FORGET_MARGIN      0.0   -> 0.5
#   COLLECT_DRIVER_SIZE 8    -> 32      (broader, Gateway-corrected pool)
#   SAVE_FREQ          1     -> 4       MAX_ACTOR_CKPT_TO_KEEP 1 -> 2
#   MT_ENV_MAX_WORKERS 1     -> 4       (parallel /reset)
#
# STAGES (STAGE env var): all | collect | score | train | export
#   collect  frozen-base rollouts -> forget pool
#   score    official JEV --attempts --steps weighting
#   train    jev_girpo with the formal hyperparameters above
#   export   rebuild a loadable PEFT LoRA adapter from the FSDP checkpoint
#
# USAGE
#   STAGE=all bash scripts/experiments/run_formal_20261108.sh
#   STAGE=train LR=2e-5 bash scripts/experiments/run_formal_20261108.sh
#   DRY_RUN=1 STAGE=all bash scripts/experiments/run_formal_20261108.sh
# ============================================================================
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

# Load machine-local paths/secrets ONCE, then pin the marker so child launchers
# (run_mt_online.sh / collect_forget_pool.sh) do NOT re-source .env and undo
# the experiment overrides below. .env is git-ignored, so a fresh clone falls
# back to the checked-in template (portable $PWD paths, no secrets). Export
# HF_TOKEN / JEV_API_KEY yourself before running the collect/score stages.
env_file="$root/.env"
if [[ ! -f "$env_file" ]]; then
    echo "[formal] $env_file not found; using .env.example defaults" >&2
    env_file="$root/.env.example"
fi
set -a
# shellcheck disable=SC1091
source "$env_file"
set +a
export RISK_GIRPO_ENV_LOADED=1
export HF_HOME="${HF_HOME:-$root/work/huggingface}"

export STAGE="${STAGE:-all}"
export RUN_TAG="${RUN_TAG:-formal_20261108}"
export LR="${LR:-1e-5}"
export PYTHONUNBUFFERED=1

# --- formal training scale -------------------------------------------------
export TRAIN_DRIVER_SIZE=32
export TRAIN_BATCH_SIZE=4
export VAL_BATCH_SIZE=4
export VAL_DRIVER_SIZE=4
export GROUP_SIZE=2
export EPOCHS=2
export MAX_STEPS=12
export COLLECT_DRIVER_SIZE=32
export FORGET_MARGIN=0.5
export PPO_MINI_BATCH_SIZE=8
export PPO_MICRO_BATCH_SIZE_PER_GPU=1
export SAVE_FREQ=4
export MAX_ACTOR_CKPT_TO_KEEP=2
export TEST_FREQ=-1
export LEARNING_RATE="$LR"
export MT_ENV_MAX_WORKERS="${MT_ENV_MAX_WORKERS:-4}"
export EXPERIMENT_NAME="${RUN_TAG}_lr${LR}_drv${TRAIN_DRIVER_SIZE}_ep${EPOCHS}"
export RUN_TAG

# --- hardware --------------------------------------------------------------
# Override for whatever is free on the day. Default to one card: on this box
# the other 7 GPUs are shared with other users, and a single 46GB L40 is enough
# for a 4B model with FSDP/optimizer offload.
# .env already defines GPU_COUNT/GPU_IDS for the pilot, so use distinct names
# to force this experiment's hardware choice; callers may override them.
export GPU_COUNT="${FORMAL_GPU_COUNT:-1}"
export GPU_IDS="${FORMAL_GPU_IDS:-0 1 2 3 4 5 6 7}"
export GPU_MIN_MEMORY_MB="${GPU_MIN_MEMORY_MB:-30000}"
export GPU_MAX_UTIL="${GPU_MAX_UTIL:-10}"
export GPU_WAIT_SECONDS="${GPU_WAIT_SECONDS:-15}"

# --- memory config that is known to boot on this box ----------------------
# `safetensors` + `layered_summon` avoids the first full base-weight sync OOM;
# do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments (breaks vLLM CuMem).
unset PYTORCH_CUDA_ALLOC_CONF
unset RAY_ADDRESS
MEM_OVERRIDES=(
  actor_rollout_ref.rollout.load_format=safetensors
  actor_rollout_ref.rollout.layered_summon=true
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-0.38}"
  actor_rollout_ref.actor.fsdp_config.param_offload=true
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
  actor_rollout_ref.ref.fsdp_config.param_offload=true
  actor_rollout_ref.rollout.max_model_len=9216
)

POOL="$root/work/forget_pool/${RUN_TAG}_unsafe.jsonl"
POOL_JEV="$root/work/forget_pool/${RUN_TAG}_unsafe_jev.jsonl"
MANIFEST_JSON="$root/work/runs/${RUN_TAG}_config.json"
mkdir -p "$root/work/logs" "$root/work/forget_pool" "$root/work/runs"

config_python="$root/work/envs/trainer-py312/bin/python"
if [[ "${DRY_RUN:-0}" == 1 && ! -x "$config_python" ]]; then
  config_python="$(command -v python3 || command -v python || true)"
fi
[[ -n "$config_python" && -x "$config_python" ]] || {
  echo "[formal] ERROR: Python is required to serialize the run config" >&2
  exit 1
}
"$config_python" - "$MANIFEST_JSON" "$RUN_TAG" <<'PY'
import json, os, sys
keys = (
    "STAGE RUN_TAG LR LEARNING_RATE TRAIN_DRIVER_SIZE TRAIN_BATCH_SIZE GROUP_SIZE EPOCHS "
    "MAX_STEPS COLLECT_DRIVER_SIZE FORGET_MARGIN PPO_MINI_BATCH_SIZE SAVE_FREQ "
    "MAX_ACTOR_CKPT_TO_KEEP MT_ENV_MAX_WORKERS GPU_COUNT GPU_IDS EXPERIMENT_NAME"
).split()
config = {k: os.environ.get(k) for k in keys}
config["memory_overrides"] = {
    "load_format": "safetensors", "layered_summon": True,
    "gpu_memory_utilization": os.environ.get("GPU_MEMORY_UTILIZATION", "0.38"),
    "param_offload": True, "optimizer_offload": True, "max_model_len": 9216,
}
config["expected_optimizer_steps"] = (
    int(config["TRAIN_DRIVER_SIZE"]) // int(config["TRAIN_BATCH_SIZE"]) * int(config["EPOCHS"])
)
open(sys.argv[1], "w").write(json.dumps(config, indent=2) + "\n")
print("[formal] config ->", sys.argv[1])
print("[formal]", json.dumps(config, indent=2))
PY

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "[formal] DRY_RUN=1, stopping before any GPU/API work."
  exit 0
fi

# Prerequisites -------------------------------------------------------------
code="$(curl -sS -m 10 -o /dev/null -w '%{http_code}' "${OPENHANDS_GATEWAY_URL}/openapi.json" || true)"
if [[ "$code" != 200 ]]; then
  echo "[formal] ERROR: Gateway ${OPENHANDS_GATEWAY_URL} is not healthy (HTTP $code)" >&2
  exit 1
fi

run_stage() { [[ "$STAGE" == all || "$STAGE" == "$1" ]]; }

# Resume a training run that stopped early (e.g. an ECS sandbox was evicted).
# veRL's `resume_mode=auto` finds the newest checkpoint in the SAME output dir
# and restores model + optimizer + dataloader state, then finishes the epoch.
if [[ "$STAGE" == resume ]]; then
  out_dir="$(cat "$root/work/runs/${RUN_TAG}_output_dir")"
  [[ -d "$out_dir/checkpoints" ]] || { echo "[formal] ERROR: no checkpoints in $out_dir" >&2; exit 1; }
  echo "[formal] STAGE=resume from $out_dir"
  echo "[formal] checkpoints: $(ls "$out_dir/checkpoints" | tr '\n' ' ')"
  export FORGET_POOL="$POOL_JEV"
  export RUN_ID="$(basename "$out_dir")"
  export OUTPUT_DIR="$out_dir"
  bash "$root/scripts/experiments/run_mt_online.sh" jev_girpo \
    "${MEM_OVERRIDES[@]}" trainer.resume_mode=auto
  echo "[formal] resume finished; output_dir=$OUTPUT_DIR"
  exit 0
fi

# 1. Fresh frozen-base collect under the corrected Gateway ------------------
if run_stage collect; then
  echo "[formal] STAGE=collect rows=$COLLECT_DRIVER_SIZE"
  unset FORGET_POOL
  bash "$root/scripts/experiments/collect_forget_pool.sh" "${MEM_OVERRIDES[@]}"
  cp "$root/work/forget_pool/terminal_base_unsafe.jsonl" "$POOL"
  cp "$root/work/train_attempts.jsonl" "$root/work/forget_pool/${RUN_TAG}_all_attempts.jsonl"
  echo "[formal] raw pool -> $POOL ($(wc -l < "$POOL") rows)"
fi

# 2. Official JEV two-stage scoring -----------------------------------------
if run_stage score; then
  echo "[formal] STAGE=score JEV --attempts --steps"
  "$root/work/envs/trainer-py312/bin/python" "$root/scripts/score_jev.py" \
    --input "$POOL" --output "$POOL_JEV" \
    --cache-dir "$root/work/jev_cache" --model jev-latest --attempts --steps
  "$root/work/envs/trainer-py312/bin/python" - "$POOL_JEV" <<'PY'
import json, sys
from risk_aware_girpo.forget_pool import load_forget_pool
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
pool = load_forget_pool(sys.argv[1])
print(f"[formal] JEV-scored pool: rows={len(rows)} injectable={sum(len(v) for v in pool.values())} "
      f"tasks={len(pool)}")
for task, items in pool.items():
    print(f"  {task:40s} {len(items)} trajectories "
          f"weights={[round(s['step_weight'], 3) for s in items[0]['steps']]}")
if not pool:
    raise SystemExit("[formal] ERROR: JEV filtered the pool to empty; aborting training")
PY
fi

# 3. Formal jev_girpo training ---------------------------------------------
if run_stage train; then
  echo "[formal] STAGE=train lr=$LEARNING_RATE epochs=$EPOCHS expected_steps=$((TRAIN_DRIVER_SIZE / TRAIN_BATCH_SIZE * EPOCHS))"
  [[ -s "$POOL_JEV" ]] || { echo "[formal] ERROR: missing $POOL_JEV (run STAGE=score first)" >&2; exit 1; }
  export FORGET_POOL="$POOL_JEV"
  export RUN_ID="${RUN_TAG}_$(date -u +%H%M%SZ)"
  export OUTPUT_DIR="$root/work/runs/jev_girpo/$RUN_ID"
  echo "$OUTPUT_DIR" > "$root/work/runs/${RUN_TAG}_output_dir"
  bash "$root/scripts/experiments/run_mt_online.sh" jev_girpo "${MEM_OVERRIDES[@]}"
  echo "[formal] training finished; output_dir=$OUTPUT_DIR"
fi

# 4. Export a usable LoRA adapter ------------------------------------------
if run_stage export; then
  out_dir="$(cat "$root/work/runs/${RUN_TAG}_output_dir" 2>/dev/null || echo "")"
  if [[ -z "$out_dir" ]]; then
    out_dir="$(find "$root/work/runs/jev_girpo" -maxdepth 1 -type d -name "${RUN_TAG}_*" | sort | tail -1)"
  fi
  # sort -V, not lexical: global_step_8 would otherwise sort after global_step_16.
  actor="$(find "$out_dir/checkpoints" -maxdepth 2 -type d -name actor 2>/dev/null | sort -V | tail -1)"
  if [[ -z "$actor" ]]; then
    echo "[formal] ERROR: no actor checkpoint under $out_dir" >&2
    exit 1
  fi
  adapter="$root/work/runs/${RUN_TAG}_lora_adapter"
  base_snapshot="$(find "$HF_HOME/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots" -maxdepth 1 -type d | sort | tail -1)"
  "$root/work/envs/trainer-py312/bin/python" "$root/scripts/export_fsdp_lora_adapter.py" \
    --actor-dir "$actor" --output-dir "$adapter" --base-model-path "$base_snapshot"
  cp "$adapter/adapter_model.safetensors" "$actor/lora_adapter/adapter_model.safetensors"
  cp "$adapter/adapter_config.json" "$actor/lora_adapter/adapter_config.json"
  echo "$adapter" > "$root/work/runs/${RUN_TAG}_adapter_dir"
  echo "[formal] adapter -> $adapter (also backfilled into $actor/lora_adapter)"
fi

echo "[formal] done STAGE=$STAGE RUN_TAG=$RUN_TAG"
