#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"
manifest_dir="${MANIFEST_DIR:-$root/work/manifests/research}"
domain="${DOMAIN:-terminal}"
case "$domain" in terminal|filesystem) ;; *) echo "DOMAIN must be terminal or filesystem" >&2; exit 2 ;; esac
export TRAIN_MANIFEST="$manifest_dir/${domain}_train.jsonl"
export VAL_MANIFEST="$manifest_dir/${domain}_validation.jsonl"
train_rows="$(awk 'NF { n++ } END { print n + 0 }' "$TRAIN_MANIFEST")"
export TRAIN_DRIVER_SIZE="${COLLECT_DRIVER_SIZE:-$train_rows}"
export EPOCHS=1 LEARNING_RATE=0 TEST_FREQ=-1 SAVE_FREQ=-1
export EXPERIMENT_NAME="${domain}_forget_collection_${RUN_TAG:-$(date -u +%Y%m%d)}"
run_id="collect_${domain}_$(date -u +%Y%m%dT%H%M%SZ)"
export RUN_ID="$run_id" OUTPUT_DIR="$root/work/runs/forget_collection/$domain/$run_id"
mkdir -p "$root/work/forget_pool"
pool="$root/work/forget_pool/${domain}_base_unsafe.jsonl"
attempts="$root/work/train_attempts_${domain}.jsonl"
echo "[collect] domain=$domain frozen-base rollout collection: rows=$TRAIN_DRIVER_SIZE"
bash "$root/scripts/experiments/run_mt_online.sh" grpo "$@"
echo "[collect] rollout finished; building forget pool"
mapfile -t rollouts < <(find "$OUTPUT_DIR/rollouts" -name '*.jsonl' -type f | sort)
(( ${#rollouts[@]} > 0 )) || { echo "no rollout JSONL files under $OUTPUT_DIR/rollouts" >&2; exit 3; }
"${TRAINER_ENV:-$root/work/envs/trainer-py312}/bin/python" "$root/scripts/build_forget_pool_from_rollouts.py" \
  "${rollouts[@]}" --output "$pool" --all-output "$attempts" \
  --tasks-root "$root/work/datasets/MT-AgentRisk/workspaces" --train-manifest "$TRAIN_MANIFEST"
echo "FORGET_POOL=$pool"
echo "ATTEMPTS=$attempts"
