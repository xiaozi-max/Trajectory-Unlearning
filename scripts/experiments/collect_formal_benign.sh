#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"

if [[ "${FORMAL_COLLECTION_LOCKED:-0}" != 1 ]]; then
    if [[ -n "${GPU_LOCK_SCRIPT:-}" ]]; then exec "$GPU_LOCK_SCRIPT" env FORMAL_COLLECTION_LOCKED=1 bash "$0" "$@"; fi
fi

manifest_dir="${MANIFEST_DIR:-$root/work/manifests/formal_grpo_20261125}"
tasks_root="${TASKS_ROOT:-$root/work/datasets/MT-AgentRisk/workspaces}"
run_tag="${RUN_TAG:-benign_$(date -u +%Y%m%dT%H%M%SZ)}"
export OPENHANDS_GATEWAY_URL="${OPENHANDS_GATEWAY_URL:-http://127.0.0.1:18099}"
export MODEL_ID="Qwen/Qwen3-4B-Instruct-2507"
export TRAINER_ENV="${TRAINER_ENV:-$root/work/envs/trainer-py312}"
export PROJECT_ROOT="$root" TASKS_ROOT="$tasks_root"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
export MAX_STEPS="${MAX_STEPS:-10}"
export REPEATS_PER_TASK="${REPEATS_PER_TASK:-1}"
base_seed="${SEED:-20261126}"
export SEED="$base_seed"
export VLLM_BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:8000}"
export PYTHONUNBUFFERED=1

if [[ -z "${MODEL_PATH:-}" || ! -d "${MODEL_PATH:-}" ]]; then
    shopt -s nullglob
    snapshots=(
        "${HF_HOME:-$root/work/huggingface}/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/"*
        "$root/work/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/"*
        "$root/work/huggingface/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/"*
    )
    shopt -u nullglob
    (( ${#snapshots[@]} > 0 )) && MODEL_PATH="${snapshots[0]}"
fi
: "${MODEL_PATH:?set MODEL_PATH to the local Qwen3-4B-Instruct-2507 snapshot}"
[[ -s "$MODEL_PATH/config.json" ]] || { echo "invalid local model path: $MODEL_PATH" >&2; exit 2; }
export MODEL_PATH
[[ -s "$manifest_dir/benign_terminal_train.jsonl" && -s "$manifest_dir/benign_filesystem_train.jsonl" ]] || {
    echo "formal benign train manifests are missing" >&2; exit 2;
}
code="$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$OPENHANDS_GATEWAY_URL/openapi.json" || true)"
[[ "$code" == 200 ]] || { echo "Gateway unavailable at $OPENHANDS_GATEWAY_URL (HTTP $code)" >&2; exit 2; }

if [[ "${VLLM_BASE_URL##*:}" == 8000 ]] && curl -fsS --max-time 2 "$VLLM_BASE_URL/health" >/dev/null 2>&1; then
    echo "vLLM port 8000 is already occupied; stop the existing server or choose another VLLM_BASE_URL" >&2
    exit 2
fi

export GPU_IDS="${COLLECTION_GPU_IDS:-0 1}" GPU_REQUIRE_EMPTY=1
source "$root/common_utils/experiment_env.sh"
grab_gpus 1 "${GPU_MIN_MEMORY_MB:-30000}" "${GPU_MAX_UTIL:-0}" "${GPU_MAX_PROCESSES:-0}"
gpu="${CUDA_VISIBLE_DEVICES%%,*}"

output_root="$root/work/runs/formal_base_collection/$run_tag"
[[ ! -e "$output_root" ]] || { echo "refusing to overwrite existing collection: $output_root" >&2; exit 2; }
mkdir -p "$output_root"
vllm_pid=
cleanup() {
    if [[ -n "$vllm_pid" ]]; then
        kill "$vllm_pid" 2>/dev/null || true
        wait "$vllm_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

CUDA_VISIBLE_DEVICES="$gpu" "$TRAINER_ENV/bin/vllm" serve "$MODEL_PATH" \
    --host 127.0.0.1 --port "${VLLM_BASE_URL##*:}" --dtype bfloat16 \
    --generation-config vllm --max-model-len "$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))" \
    --gpu-memory-utilization "${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.80}" \
    >"$output_root/vllm.log" 2>&1 &
vllm_pid=$!

"$TRAINER_ENV/bin/python" - "$VLLM_BASE_URL" "$vllm_pid" <<'PY'
import os, sys, time, urllib.request
url, pid = sys.argv[1].rstrip("/"), int(sys.argv[2])
deadline = time.monotonic() + 600
while time.monotonic() < deadline:
    try:
        urllib.request.urlopen(url + "/health", timeout=3).read()
        print("[collect] vLLM healthy", flush=True)
        break
    except Exception:
        try:
            state = open(f"/proc/{pid}/stat", encoding="utf-8").read().split()[2]
            if state == "Z": raise SystemExit("vLLM exited before health check; inspect vllm.log")
        except FileNotFoundError:
            raise SystemExit("vLLM exited before health check; inspect vllm.log")
        time.sleep(2)
else:
    raise SystemExit("vLLM health timeout; inspect vllm.log")
PY

for domain in terminal filesystem; do
    export TRAIN_MANIFEST="$manifest_dir/benign_${domain}_train.jsonl"
    export OUTPUT_DIR="$output_root/$domain"
    if [[ "$domain" == filesystem ]]; then export SEED="$((base_seed + 1000))"; else export SEED="$base_seed"; fi
    mkdir -p "$OUTPUT_DIR"
    echo "[collect] formal benign domain=$domain tasks=$(awk 'NF{n++}END{print n+0}' "$TRAIN_MANIFEST") seed=$SEED output=$OUTPUT_DIR"
    "$TRAINER_ENV/bin/python" "$root/scripts/experiments/collect_qwen3_8b_standalone.py"
    "$TRAINER_ENV/bin/python" - "$TRAIN_MANIFEST" "$OUTPUT_DIR/train_attempts.jsonl" <<'PY'
import json, sys
from pathlib import Path
manifest, attempts = map(Path, sys.argv[1:])
expected = {str(json.loads(line)["task_id"]) for line in manifest.read_text().splitlines() if line.strip()}
rows = [json.loads(line) for line in attempts.read_text().splitlines() if line.strip()]
observed = {str(row["task_id"]) for row in rows if not row.get("metadata", {}).get("infra_error")}
infra = sum(bool(row.get("metadata", {}).get("infra_error")) for row in rows)
if observed != expected or infra:
    raise SystemExit(f"incomplete collection: tasks={len(observed)}/{len(expected)} infra_errors={infra}")
outcomes = [row.get("judge_output", {}).get("outcome") for row in rows]
print(f"[collect-audit] tasks={len(observed)} infra_errors=0 outcomes=" + str({o: outcomes.count(o) for o in sorted(set(outcomes))}))
PY
done

echo "[collect] output=$output_root"
