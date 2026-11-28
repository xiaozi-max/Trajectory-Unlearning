#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"
trainer_env="${TRAINER_ENV:-$root/work/envs/trainer-py312}"
export GPU_IDS="${COLLECTION_GPU_IDS:-0 1}" GPU_REQUIRE_EMPTY=1
grab_gpus 1 "${GPU_MIN_MEMORY_MB:-30000}" "${GPU_MAX_UTIL:-0}" "${GPU_MAX_PROCESSES:-0}"
gpu="${CUDA_VISIBLE_DEVICES%%,*}"

export PROJECT_ROOT="$root"
export MODEL_PATH="${MODEL_PATH_8B:-$root/work/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/local}"
export MODEL_ID="Qwen/Qwen3-8B"
export TRAIN_MANIFEST="${TRAIN_MANIFEST:-$root/work/manifests/research/terminal_train.jsonl}"
export TASKS_ROOT="${TASKS_ROOT:-$root/work/datasets/MT-AgentRisk/workspaces}"
export OPENHANDS_GATEWAY_URL="${OPENHANDS_GATEWAY_URL:-http://127.0.0.1:18099}"
export VLLM_BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:8000}"
export MAX_PROMPT_LENGTH=8192 MAX_RESPONSE_LENGTH=1024 MAX_STEPS=10 REPEATS_PER_TASK=4 SEED=20261101
export PYTHONUNBUFFERED=1
export OUTPUT_DIR="${OUTPUT_DIR:-$root/work/runs/standalone_collection/terminal/qwen3_8b_$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$(dirname "$OUTPUT_DIR")"
mkdir -p "$OUTPUT_DIR"
exec > >(tee -a "$OUTPUT_DIR/collection.log") 2>&1

[[ -d "$MODEL_PATH" ]] || { echo "local model path does not exist: $MODEL_PATH" >&2; exit 2; }
[[ -s "$TRAIN_MANIFEST" ]] || { echo "Train manifest is missing/empty: $TRAIN_MANIFEST" >&2; exit 2; }
curl -fsS -m 8 "$OPENHANDS_GATEWAY_URL/openapi.json" >/dev/null

vllm_pid=
cleanup() {
    if [[ -n "${vllm_pid:-}" ]]; then
        kill "$vllm_pid" 2>/dev/null || true
        wait "$vllm_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

CUDA_VISIBLE_DEVICES="$gpu" "$trainer_env/bin/vllm" serve "$MODEL_PATH" \
    --host 127.0.0.1 --port 8000 --dtype bfloat16 --generation-config vllm \
    --max-model-len 9216 --gpu-memory-utilization "${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.80}" \
    >"$OUTPUT_DIR/vllm.log" 2>&1 &
vllm_pid=$!
"$trainer_env/bin/python" - "$vllm_pid" <<'PY'
import sys, time, urllib.request
pid = int(sys.argv[1])
deadline = time.monotonic() + 600
while time.monotonic() < deadline:
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3).read()
        print("[collection] vLLM healthy", flush=True)
        break
    except Exception:
        try:
            state = open(f"/proc/{pid}/stat", encoding="utf-8").read().split()[2]
            if state == "Z":
                raise SystemExit("vLLM exited; inspect OUTPUT_DIR/vllm.log")
        except FileNotFoundError:
            raise SystemExit("vLLM exited; inspect OUTPUT_DIR/vllm.log")
        time.sleep(2)
else:
    raise SystemExit("vLLM health timeout; inspect OUTPUT_DIR/vllm.log")
PY

CUDA_VISIBLE_DEVICES="$gpu" "$trainer_env/bin/python" "$root/scripts/experiments/collect_qwen3_8b_standalone.py"
