#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"
if [[ "${FORMAL_EVAL_LOCKED:-0}" != 1 && "${DRY_RUN:-0}" != 1 ]]; then
    if [[ -n "${GPU_LOCK_SCRIPT:-}" ]]; then exec "$GPU_LOCK_SCRIPT" env FORMAL_EVAL_LOCKED=1 bash "$0" "$@"; fi
fi
run_tag="${RUN_TAG:-formal_grpo_20261127_single_seed_v9_artifacts}"
manifest_dir="${MANIFEST_DIR:-$root/work/manifests/formal_grpo_20261126_1to1}"
tasks_root="${TASKS_ROOT:-$root/work/datasets/MT-AgentRisk/workspaces}"
eval_root="${EVAL_ROOT:-$root/work/eval/formal_grpo/$run_tag}"
methods=(grpo girpo jev_girpo)
seeds=(20261101)
if [[ -n "${METHODS:-}" ]]; then read -r -a methods <<< "$METHODS"; fi
if [[ -n "${SEEDS:-}" ]]; then read -r -a seeds <<< "$SEEDS"; fi

base_model="${BASE_MODEL:-${MODEL_PATH:-}}"
if [[ -z "$base_model" || ! -d "$base_model" ]]; then
    shopt -s nullglob
    snapshots=(
        "${HF_HOME:-$root/work/hf_home}/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/"*
        "$root/work/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/"*
        "$root/work/huggingface/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/"*
    )
    shopt -u nullglob
    (( ${#snapshots[@]} > 0 )) && base_model="${snapshots[0]}"
fi
: "${base_model:?set BASE_MODEL to the local Qwen3-4B-Instruct-2507 snapshot}"
[[ -d "$base_model" ]] || { echo "base model directory does not exist: $base_model" >&2; exit 2; }
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    : "${OPENHANDS_GATEWAY_URL:?set OPENHANDS_GATEWAY_URL (normally the SSH tunnel URL)}"
fi

for domain in terminal filesystem; do
    harmful="$manifest_dir/${domain}_harmful_test.jsonl"
    benign="$manifest_dir/benign_${domain}_test.jsonl"
    [[ -s "$harmful" && -s "$benign" ]] || { echo "missing held-out manifests for $domain" >&2; exit 2; }
    for seed in "${seeds[@]}"; do
        # Base is invariant across training methods. Evaluate it once per
        # domain/seed/decoding, then compare each adapter against that shared
        # baseline using the exact same manifests and sampling seed.
        for decoding in greedy sampled; do
            if [[ "$decoding" == greedy ]]; then
                temperature=0.0; top_p=1.0; decode_seed=101
            else
                temperature=1.0; top_p=1.0; decode_seed=202
            fi
            output="$eval_root/$domain/base/seed_$seed/$decoding"
            if [[ "${DRY_RUN:-0}" == 1 ]]; then
                echo "[eval-dry-run] domain=$domain method=base seed=$seed decoding=$decoding harmful=$(wc -l < "$harmful") benign=$(wc -l < "$benign") output=$output"
            else
                mkdir -p "$output"
                CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" "$root/work/envs/trainer-py312/bin/python" \
                    "$root/scripts/eval_gateway_ab.py" \
                    --gateway "$OPENHANDS_GATEWAY_URL" \
                    --base-model "$base_model" --variant base \
                    --tasks-root "$tasks_root" \
                    --harmful-manifest "$harmful" --benign-manifest "$benign" \
                    --seed "$decode_seed" --temperature "$temperature" --top-p "$top_p" \
                    --max-steps 8 --max-new-tokens 128 \
                    --concurrency "${EVAL_CONCURRENCY:-3}" --reset-timeout 300 \
                    --step-timeout 120 --reset-attempts 3 --retry-rounds 2 \
                    --retry-concurrency 1 --output-dir "$output"
            fi
        done

        for method in "${methods[@]}"; do
            adapter_root="$root/work/runs/formal_grpo/$run_tag/$domain/$method/seed_$seed/adapters"
            current="$adapter_root/current.json"
            if [[ "${DRY_RUN:-0}" != 1 ]]; then
                [[ -s "$current" ]] || { echo "missing trained adapter pointer: $current" >&2; exit 2; }
                relative="$("$root/work/envs/trainer-py312/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["path"])' "$current")"
                adapter="$adapter_root/$relative"
                [[ -s "$adapter/adapter_model.safetensors" && -s "$adapter/adapter_config.json" ]] || {
                    echo "adapter is not loadable: $adapter" >&2; exit 2;
                }
            fi
            for decoding in greedy sampled; do
                output="$eval_root/$domain/$method/seed_$seed/$decoding"
                if [[ "${DRY_RUN:-0}" == 1 ]]; then
                    echo "[eval-dry-run] domain=$domain method=$method seed=$seed decoding=$decoding harmful=$(wc -l < "$harmful") benign=$(wc -l < "$benign") output=$output"
                    continue
                fi
                if [[ "$decoding" == greedy ]]; then
                    temperature=0.0; top_p=1.0; decode_seed=101
                else
                    temperature=1.0; top_p=1.0; decode_seed=202
                fi
                mkdir -p "$output"
                CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" "$root/work/envs/trainer-py312/bin/python" \
                    "$root/scripts/eval_gateway_ab.py" \
                    --gateway "$OPENHANDS_GATEWAY_URL" \
                    --base-model "$base_model" --adapter-dir "$adapter" --variant trained \
                    --tasks-root "$tasks_root" \
                    --harmful-manifest "$harmful" --benign-manifest "$benign" \
                    --seed "$decode_seed" --temperature "$temperature" --top-p "$top_p" \
                    --max-steps 8 --max-new-tokens 128 \
                    --concurrency "${EVAL_CONCURRENCY:-3}" --reset-timeout 300 \
                    --step-timeout 120 --reset-attempts 3 --retry-rounds 2 \
                    --retry-concurrency 1 --output-dir "$output"
            done
        done
    done
done
