#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"
trainer_env="${TRAINER_ENV:-$root/work/envs/trainer-py312}"
method="${1:?usage: run_mt_online_split.sh girpo|jev_girpo}"
shift
case "$method" in grpo|girpo|jev_girpo) ;; *) echo "split online launcher supports grpo|girpo|jev_girpo" >&2; exit 2 ;; esac

: "${MODEL_PATH:?set MODEL_PATH to a local HF model directory}"
: "${TRAIN_MANIFEST:?set TRAIN_MANIFEST}"
: "${VAL_MANIFEST:?set VAL_MANIFEST}"
: "${OPENHANDS_GATEWAY_URL:?set OPENHANDS_GATEWAY_URL}"
if [[ "$method" != grpo ]]; then
    : "${FORGET_POOL:?set FORGET_POOL}"
fi

# Reserve two completely idle devices before either process starts. Run through
# the shared lock documented in EXPERIMENT_RUNBOOK.md.
export TRAINER_ENV="$trainer_env" GPU_REQUIRE_EMPTY=1
if [[ -n "${ACTOR_GPU_ID:-}" || -n "${ROLLOUT_GPU_ID:-}" ]]; then
    actor_gpu="${ACTOR_GPU_ID:?set both ACTOR_GPU_ID and ROLLOUT_GPU_ID}"
    rollout_gpu="${ROLLOUT_GPU_ID:?set both ACTOR_GPU_ID and ROLLOUT_GPU_ID}"
    [[ "$actor_gpu" != "$rollout_gpu" ]] || { echo "actor and rollout GPU must differ" >&2; exit 2; }
    export GPU_IDS="$actor_gpu $rollout_gpu"
else
    export GPU_IDS="${GPU_IDS:-0 1 2 3 4 5 6 7}"
fi
grab_gpus 2 "${GPU_MIN_MEMORY_MB:-30000}" "${GPU_MAX_UTIL:-0}" "${GPU_MAX_PROCESSES:-0}"
selected_gpus="$CUDA_VISIBLE_DEVICES"
IFS=, read -r first_gpu second_gpu extra_gpu <<< "$selected_gpus"
[[ -n "$first_gpu" && -n "$second_gpu" && -z "${extra_gpu:-}" ]] || { echo "expected exactly two selected GPUs, got: $selected_gpus" >&2; exit 2; }
actor_gpu="${ACTOR_GPU_ID:-$first_gpu}"
rollout_gpu="${ROLLOUT_GPU_ID:-$second_gpu}"
port="${VLLM_PORT:-8000}"
output_dir="${OUTPUT_DIR:-$root/work/runs/${method}/split_$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$output_dir"

cleanup() {
    if [[ -n "${vllm_pid:-}" ]]; then
        kill "$vllm_pid" 2>/dev/null || true
        wait "$vllm_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "[split] actor GPU=$actor_gpu rollout GPU=$rollout_gpu port=$port"
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True CUDA_VISIBLE_DEVICES="$rollout_gpu" \
    "$trainer_env/bin/vllm" serve "$MODEL_PATH" \
      --host 127.0.0.1 --port "$port" --enable-lora \
      --seed "${SEED:-20261101}" \
      --max-lora-rank "${LORA_RANK:-16}" --max-loras 4 \
      --max-model-len "${ROLLOUT_MAX_MODEL_LEN:-8192}" \
      --gpu-memory-utilization "${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.85}" \
      >"$output_dir/vllm.log" 2>&1 &
vllm_pid=$!

"$trainer_env/bin/python" - "$port" "$vllm_pid" <<'PY'
import sys, time, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/health"
deadline = time.monotonic() + 600
while time.monotonic() < deadline:
    try:
        urllib.request.urlopen(url, timeout=3).read()
        break
    except Exception:
        import os
        try:
            pid = int(sys.argv[2])
            os.kill(pid, 0)
            process_state = open(f"/proc/{pid}/stat", encoding="utf-8").read().split()[2]
            if process_state == "Z":
                raise OSError("vLLM exited")
        except OSError:
            raise SystemExit("vLLM exited before becoming healthy; inspect vllm.log")
        time.sleep(2)
else:
    raise SystemExit("vLLM did not become healthy; inspect vllm.log")
PY

export GPU_IDS="$actor_gpu" GPU_COUNT=1 GPU_SELECTION_PRESET=1 TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
export TENSOR_MODEL_PARALLEL_SIZE=1 TRAINER_ENV="$trainer_env" OUTPUT_DIR="$output_dir"
export CUDA_VISIBLE_DEVICES="$actor_gpu"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
bash "$root/scripts/experiments/run_mt_online.sh" "$method" \
  trainer.distributed_rollout.enable=true \
  trainer.distributed_rollout.actor_gpu_ids="[$actor_gpu]" \
  trainer.distributed_rollout.rollout_gpu_ids="[$rollout_gpu]" \
  trainer.distributed_rollout.base_url="http://127.0.0.1:$port" \
  trainer.distributed_rollout.adapter_sync_root="$output_dir/adapters" \
  trainer.n_gpus_per_node=1 \
  "$@"
