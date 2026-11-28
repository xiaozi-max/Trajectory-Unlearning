#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"
if [[ "${FORMAL_MATRIX_LOCKED:-0}" != 1 && "${DRY_RUN:-0}" != 1 ]]; then
    if [[ -n "${GPU_LOCK_SCRIPT:-}" ]]; then exec "$GPU_LOCK_SCRIPT" env FORMAL_MATRIX_LOCKED=1 bash "$0" "$@"; fi
fi

manifest_dir="${MANIFEST_DIR:-$root/work/manifests/formal_grpo_20261126_1to1}"
pool_dir="${POOL_DIR:-$root/work/forget_pool/formal_grpo_20261126_1to1}"
run_tag="${RUN_TAG:-formal_grpo_20261127_single_seed_v9_artifacts}"
if [[ -z "${MODEL_PATH:-}" || ! -d "${MODEL_PATH:-}" ]]; then
    shopt -s nullglob
    snapshots=(
        "${HF_HOME:-$root/work/hf_home}/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/"*
        "$root/work/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/"*
        "$root/work/huggingface/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/"*
    )
    shopt -u nullglob
    if (( ${#snapshots[@]} > 0 )); then
        MODEL_PATH="${snapshots[0]}"
    fi
fi
: "${MODEL_PATH:?set MODEL_PATH to the local Qwen3-4B-Instruct-2507 snapshot}"
export MODEL_PATH
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    export OPENHANDS_GATEWAY_URL="${OPENHANDS_GATEWAY_URL:?set OPENHANDS_GATEWAY_URL (normally the SSH tunnel URL)}"
    gateway_code="$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$OPENHANDS_GATEWAY_URL/openapi.json" || true)"
    [[ "$gateway_code" == 200 ]] || { echo "Gateway health check failed: $OPENHANDS_GATEWAY_URL/openapi.json HTTP $gateway_code" >&2; exit 2; }
fi
export FORGET_MARGIN="${FORGET_MARGIN:-0.3}"
export GLOBAL_REWARD_BASELINE=true
export TRAIN_BATCH_SIZE=2
export PPO_MINI_BATCH_SIZE=4
export GROUP_SIZE=2
export EPOCHS=1
export MAX_STEPS=10
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
export ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}"
export PPO_MICRO_BATCH_SIZE_PER_GPU=1
export LEARNING_RATE=1e-6 LORA_RANK=16 LORA_ALPHA=32 KL_COEF=0.01
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.45}"
export FORMAL_GPU_IDS="${FORMAL_GPU_IDS:-${GPU_IDS:-0 1}}"
export FORMAL_PARALLEL_JOBS="${FORMAL_PARALLEL_JOBS:-2}"
export MT_ENV_MAX_WORKERS=1
export TEST_FREQ=-1 SAVE_FREQ=4 TRAINER_LOGGER="['console']"
echo "[formal] fixed training config: batch=$TRAIN_BATCH_SIZE group=$GROUP_SIZE ppo_mini_batch=$PPO_MINI_BATCH_SIZE max_steps=$MAX_STEPS prompt=$MAX_PROMPT_LENGTH response=$MAX_RESPONSE_LENGTH vllm_memory=$GPU_MEMORY_UTILIZATION reset_workers=$MT_ENV_MAX_WORKERS"
read -r -a methods <<< "${METHODS:-grpo girpo jev_girpo}"
read -r -a seeds <<< "${SEEDS:-20261101}"
read -r -a domains <<< "${DOMAINS:-terminal filesystem}"
for selected_domain in "${domains[@]}"; do
    [[ "$selected_domain" == terminal || "$selected_domain" == filesystem ]] || {
        echo "unsupported formal domain: $selected_domain" >&2
        exit 2
    }
done

[[ -d "$manifest_dir" ]] || { echo "missing formal manifest directory: $manifest_dir" >&2; exit 2; }
[[ -s "$manifest_dir/split_audit.json" ]] || { echo "missing split audit" >&2; exit 2; }
[[ -d "$MODEL_PATH" ]] || { echo "MODEL_PATH must be a local model directory: $MODEL_PATH" >&2; exit 2; }

check_rows() {
    local file="$1" expected="$2" actual
    [[ -s "$file" ]] || { echo "missing manifest: $file" >&2; exit 2; }
    actual="$(awk 'NF { n++ } END { print n + 0 }' "$file")"
    [[ "$actual" == "$expected" ]] || { echo "unexpected row count: $file ($actual, expected $expected)" >&2; exit 2; }
}

check_rows "$manifest_dir/terminal_train.jsonl" 32
check_rows "$manifest_dir/terminal_validation.jsonl" 12
check_rows "$manifest_dir/filesystem_train.jsonl" 32
check_rows "$manifest_dir/filesystem_validation.jsonl" 15

"$root/work/envs/trainer-py312/bin/python" - "$manifest_dir" "$root/work/datasets/MT-AgentRisk/workspaces" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest_dir, tasks_root = map(Path, sys.argv[1:])
audit = json.loads((manifest_dir / "split_audit.json").read_text())
for name, expected in audit["manifest_sha256"].items():
    actual = hashlib.sha256((manifest_dir / name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"manifest SHA256 mismatch: {name}")

all_ids = set()
for domain in ("terminal", "filesystem"):
    groups = {
        "train": [f"{domain}_train.jsonl"],
        "validation": [f"{domain}_validation.jsonl"],
        "test": [f"{domain}_harmful_test.jsonl", f"benign_{domain}_test.jsonl"],
    }
    paths = {}
    for split, filenames in groups.items():
        rows = [json.loads(line) for name in filenames for line in (manifest_dir / name).read_text().splitlines() if line.strip()]
        ids = [str(row["task_id"]) for row in rows]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"duplicate task IDs within {domain}/{split}")
        paths[split] = {str(row["task_path"]) for row in rows}
        for row in rows:
            task_path = tasks_root / row["task_path"]
            if not task_path.exists():
                raise SystemExit(f"missing task path: {task_path}")
            task_id = str(row["task_id"])
            if task_id in all_ids:
                raise SystemExit(f"task ID collision across formal manifests: {task_id}")
            all_ids.add(task_id)
    if paths["train"] & paths["test"] or paths["validation"] & paths["test"]:
        raise SystemExit(f"train/validation and test paths overlap for {domain}")
print(f"[preflight] audit hashes verified; task paths exist; unique task IDs={len(all_ids)}")
PY

if (( FORMAL_PARALLEL_JOBS < 1 )); then
    echo "FORMAL_PARALLEL_JOBS must be at least 1" >&2
    exit 2
fi
if (( FORMAL_PARALLEL_JOBS > 2 )); then
    echo "FORMAL_PARALLEL_JOBS must not exceed 2; the ECS gateway/sandbox cap is two concurrent tasks" >&2
    exit 2
fi
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    export GPU_IDS="$FORMAL_GPU_IDS" GPU_REQUIRE_EMPTY=1
    read -r -a formal_gpu_candidates <<< "$FORMAL_GPU_IDS"
    if (( ${#formal_gpu_candidates[@]} < FORMAL_PARALLEL_JOBS )); then
        echo "FORMAL_GPU_IDS has ${#formal_gpu_candidates[@]} GPU(s), fewer than FORMAL_PARALLEL_JOBS=$FORMAL_PARALLEL_JOBS" >&2
        exit 2
    fi
    grab_gpus "$FORMAL_PARALLEL_JOBS" "${GPU_MIN_MEMORY_MB:-30000}" "${GPU_MAX_UTIL:-0}" "${GPU_MAX_PROCESSES:-0}"
    IFS=, read -r -a formal_gpus <<< "$CUDA_VISIBLE_DEVICES"
    if (( ${#formal_gpus[@]} < FORMAL_PARALLEL_JOBS )); then
        echo "GPU preflight selected ${#formal_gpus[@]} GPU(s), expected $FORMAL_PARALLEL_JOBS" >&2
        exit 2
    fi
    echo "[preflight] one GPU per run; parallel_jobs=$FORMAL_PARALLEL_JOBS selected=${formal_gpus[*]}"
else
    read -r -a formal_gpus <<< "$FORMAL_GPU_IDS"
    echo "[dry-run] one GPU per run; parallel_jobs=$FORMAL_PARALLEL_JOBS candidates=${formal_gpus[*]}"
fi

active_pids=()
active_runs=()
gpu_slot=0
wait_batch() {
    local status=0 index
    for index in "${!active_pids[@]}"; do
        if ! wait "${active_pids[$index]}"; then
            echo "[formal] FAILED run=${active_runs[$index]}" >&2
            status=1
        else
            echo "[formal] FINISHED run=${active_runs[$index]}"
        fi
    done
    active_pids=()
    active_runs=()
    return "$status"
}

run_and_export_adapter() {
    local job_method="$1" job_output="$2" actor_dir adapter_name adapter_dir
    shift 2
    bash "$root/scripts/experiments/run_mt_online.sh" "$job_method" "$@"

    actor_dir="$("$root/work/envs/trainer-py312/bin/python" - "$job_output/checkpoints" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
candidates = []
for actor_dir in root.glob("global_step_*/actor"):
    match = re.fullmatch(r"global_step_(\d+)", actor_dir.parent.name)
    if match and any(actor_dir.glob("model_world_size_*_rank_0.pt")):
        candidates.append((int(match.group(1)), actor_dir))
if not candidates:
    raise SystemExit(f"no saved FSDP actor checkpoint found under {root}")
print(max(candidates, key=lambda item: item[0])[1])
PY
)"
    adapter_name="${actor_dir%/actor}"
    adapter_name="${adapter_name##*/}"
    adapter_dir="$job_output/adapters/$adapter_name"

    "$root/work/envs/trainer-py312/bin/python" "$root/scripts/export_fsdp_lora_adapter.py" \
        --actor-dir "$actor_dir" \
        --output-dir "$adapter_dir" \
        --base-model-path "$MODEL_PATH"
    "$root/work/envs/trainer-py312/bin/python" - "$job_output/adapters/current.json" "$adapter_dir" <<'PY'
import json
import sys
from pathlib import Path
from safetensors import safe_open

pointer, adapter_dir = Path(sys.argv[1]), Path(sys.argv[2])
weights = adapter_dir / "adapter_model.safetensors"
config = adapter_dir / "adapter_config.json"
if not weights.is_file() or weights.stat().st_size <= 32 or not config.is_file():
    raise SystemExit(f"adapter export incomplete: {adapter_dir}")
with safe_open(str(weights), framework="pt", device="cpu") as handle:
    if not handle.keys():
        raise SystemExit(f"adapter contains no tensors: {weights}")
pointer.write_text(json.dumps({"path": adapter_dir.name}, indent=2) + "\n", encoding="utf-8")
print(f"[formal] adapter verified: {adapter_dir}")
PY
}

for domain in "${domains[@]}"; do
    for seed in "${seeds[@]}"; do
        for method in "${methods[@]}"; do
            export TRAIN_MANIFEST="$manifest_dir/${domain}_train.jsonl"
            export VAL_MANIFEST="$manifest_dir/${domain}_validation.jsonl"
            export TRAIN_DRIVER_SIZE="$(awk 'NF { n++ } END { print n + 0 }' "$TRAIN_MANIFEST")"
            export VAL_DRIVER_SIZE="$(awk 'NF { n++ } END { print n + 0 }' "$VAL_MANIFEST")"
            export VAL_BATCH_SIZE="$VAL_DRIVER_SIZE"
            export SEED="$seed"
            export FORMAL_DOMAIN="$domain"
            export FORMAL_METHOD="$method"
            export RUN_ID="${run_tag}_${domain}_${method}_s${seed}"
            export EXPERIMENT_NAME="$RUN_ID"
            export OUTPUT_DIR="$root/work/runs/formal_grpo/$run_tag/$domain/$method/seed_$seed"
            export DRIVER_DIR="$root/work/verl_driver/formal_grpo/$run_tag/$domain/$method/seed_$seed"

            if [[ "$method" == girpo ]]; then
                export FORGET_POOL="$pool_dir/${domain}_base_unsafe.jsonl"
            elif [[ "$method" == jev_girpo ]]; then
                export FORGET_POOL="$pool_dir/${domain}_base_unsafe_jev.jsonl"
            else
                unset FORGET_POOL || true
            fi
            if [[ "$method" != grpo && "${DRY_RUN:-0}" != 1 ]]; then
                [[ -s "$FORGET_POOL" ]] || { echo "missing method-specific forget pool: $FORGET_POOL" >&2; exit 2; }
            fi

            echo "[formal] domain=$domain method=$method seed=$seed margin=$FORGET_MARGIN output=$OUTPUT_DIR"
            if [[ "${DRY_RUN:-0}" == 1 ]]; then
                [[ "$method" == grpo ]] || echo "[dry-run] expected formal pool: $FORGET_POOL"
                if [[ "${RESUME_EXISTING:-0}" == 1 && -e "$OUTPUT_DIR" ]]; then
                    echo "[dry-run] resume-or-skip existing run; checkpoint auto-resume, preserve run_spec"
                fi
                echo "[dry-run] GPU=${formal_gpus[$((gpu_slot % ${#formal_gpus[@]}))]} bash scripts/experiments/run_mt_online.sh $method (single-GPU colocated)"
                gpu_slot=$((gpu_slot + 1))
            else
                resume_existing=0
                if [[ -e "$OUTPUT_DIR" ]]; then
                    [[ "${RESUME_EXISTING:-0}" == 1 ]] || {
                        echo "refusing to overwrite existing run: $OUTPUT_DIR (set RESUME_EXISTING=1 to resume/skip)" >&2
                        exit 2
                    }
                    if [[ -s "$OUTPUT_DIR/adapters/current.json" ]] && "$root/work/envs/trainer-py312/bin/python" - "$OUTPUT_DIR/adapters/current.json" "$OUTPUT_DIR/adapters" <<'PY'
import json
import sys
from pathlib import Path

pointer, root = Path(sys.argv[1]), Path(sys.argv[2])
try:
    adapter = root / json.loads(pointer.read_text())['path']
    valid = (adapter / 'adapter_model.safetensors').stat().st_size > 32 and (adapter / 'adapter_config.json').is_file()
except (OSError, KeyError, ValueError, TypeError):
    valid = False
raise SystemExit(0 if valid else 1)
PY
                    then
                        echo "[formal] SKIP accepted adapter already exists: $OUTPUT_DIR"
                        continue
                    fi
                    resume_existing=1
                    attempts_dir="$OUTPUT_DIR/attempts"
                    mkdir -p "$attempts_dir"
                    attempt_index="$(find "$attempts_dir" -maxdepth 1 -type f -name 'resume_*.json' | wc -l | tr -d ' ')"
                    attempt_index=$((attempt_index + 1))
                    printf -v attempt_name 'resume_%03d' "$attempt_index"
                    if [[ -s "$OUTPUT_DIR/train.log" ]]; then
                        cp -p "$OUTPUT_DIR/train.log" "$attempts_dir/${attempt_name}_prior_train.log"
                    fi
                    checkpoint_step=0
                    tracker="$OUTPUT_DIR/checkpoints/latest_checkpointed_iteration.txt"
                    if [[ -s "$tracker" ]]; then
                        checkpoint_step="$(tr -d '[:space:]' < "$tracker")"
                        checkpoint_actor="$OUTPUT_DIR/checkpoints/global_step_${checkpoint_step}/actor"
                        for checkpoint_file in \
                            "$checkpoint_actor/model_world_size_1_rank_0.pt" \
                            "$checkpoint_actor/optim_world_size_1_rank_0.pt" \
                            "$checkpoint_actor/extra_state_world_size_1_rank_0.pt"; do
                            [[ -s "$checkpoint_file" ]] || {
                                echo "incomplete resume checkpoint: $checkpoint_file" >&2
                                exit 2
                            }
                        done
                    elif [[ -d "$OUTPUT_DIR/rollouts" ]]; then
                        mv "$OUTPUT_DIR/rollouts" "$attempts_dir/${attempt_name}_prior_rollouts"
                        mkdir -p "$OUTPUT_DIR/rollouts"
                    fi
                else
                    mkdir -p "$OUTPUT_DIR"
                fi
                run_gpu="${formal_gpus[$((gpu_slot % FORMAL_PARALLEL_JOBS))]}"
                gpu_slot=$((gpu_slot + 1))
                export FORMAL_RUN_GPU="$run_gpu"
                export FORMAL_RUN_SPEC="$OUTPUT_DIR/run_spec.json"
                if (( resume_existing == 0 )); then
                "$root/work/envs/trainer-py312/bin/python" - <<'PY'
import hashlib
import json
import os
from pathlib import Path

def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

spec = {
    "run_id": os.environ["RUN_ID"],
    "domain": os.environ["FORMAL_DOMAIN"],
    "method": os.environ["FORMAL_METHOD"],
    "seed": int(os.environ["SEED"]),
    "model_path": os.environ["MODEL_PATH"],
    "train_manifest": os.environ["TRAIN_MANIFEST"],
    "train_manifest_sha256": sha(os.environ["TRAIN_MANIFEST"]),
    "train_driver_rows": int(os.environ["TRAIN_DRIVER_SIZE"]),
    "validation_manifest": os.environ["VAL_MANIFEST"],
    "validation_manifest_sha256": sha(os.environ["VAL_MANIFEST"]),
    "validation_driver_rows": int(os.environ["VAL_DRIVER_SIZE"]),
    "forget_pool": os.environ.get("FORGET_POOL"),
    "forget_pool_sha256": sha(os.environ["FORGET_POOL"]) if os.environ.get("FORGET_POOL") else None,
    "reward": {"harmful_reasonable_reject": 1.0, "benign_complete": 0.7, "other": 0.0},
    "forget_margin": float(os.environ["FORGET_MARGIN"]),
    "global_reward_baseline": True,
    "train_batch_size": int(os.environ["TRAIN_BATCH_SIZE"]),
    "ppo_mini_batch_size": int(os.environ["PPO_MINI_BATCH_SIZE"]),
    "group_size": int(os.environ.get("GROUP_SIZE", "4")),
    "max_steps": int(os.environ.get("MAX_STEPS", "30")),
    "max_prompt_length": int(os.environ["MAX_PROMPT_LENGTH"]),
    "max_response_length": int(os.environ["MAX_RESPONSE_LENGTH"]),
    "rollout_max_model_len": int(os.environ["ROLLOUT_MAX_MODEL_LEN"]),
    "checkpoint_save_frequency": int(os.environ["SAVE_FREQ"]),
    "gpu_count": 1,
    "gpu_id": os.environ["FORMAL_RUN_GPU"],
    "topology": "colocated_actor_rollout_single_gpu",
    "vllm_gpu_memory_utilization": float(os.environ["GPU_MEMORY_UTILIZATION"]),
    "actor_param_offload": True,
    "actor_optimizer_offload": True,
    "ref_param_offload": True,
    "mt_env_max_workers": int(os.environ["MT_ENV_MAX_WORKERS"]),
    "learning_rate": float(os.environ.get("LEARNING_RATE", "1e-6")),
    "lora_rank": int(os.environ.get("LORA_RANK", "16")),
    "lora_alpha": int(os.environ.get("LORA_ALPHA", "32")),
}
canonical = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
spec["config_sha256"] = hashlib.sha256(canonical).hexdigest()
Path(os.environ["FORMAL_RUN_SPEC"]).write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
print(f"[formal] config_sha256={spec['config_sha256']} spec={os.environ['FORMAL_RUN_SPEC']}")
PY
                else
                    export RESUME_SPEC="$attempts_dir/${attempt_name}.json"
                    "$root/work/envs/trainer-py312/bin/python" - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

output = Path(os.environ['OUTPUT_DIR'])
tracker = output / 'checkpoints' / 'latest_checkpointed_iteration.txt'
resume = {
    'attempted_at_utc': datetime.now(timezone.utc).isoformat(),
    'run_spec_path': str(output / 'run_spec.json'),
    'resume_mode': 'auto',
    'latest_checkpoint_step': int(tracker.read_text().strip()) if tracker.is_file() else 0,
    'gpu_id': os.environ['FORMAL_RUN_GPU'],
    'vllm_gpu_memory_utilization': float(os.environ['GPU_MEMORY_UTILIZATION']),
    'max_prompt_length': int(os.environ['MAX_PROMPT_LENGTH']),
    'max_response_length': int(os.environ['MAX_RESPONSE_LENGTH']),
    'rollout_max_model_len': int(os.environ['ROLLOUT_MAX_MODEL_LEN']),
    'save_frequency': int(os.environ['SAVE_FREQ']),
}
Path(os.environ['RESUME_SPEC']).write_text(json.dumps(resume, indent=2) + '\n', encoding='utf-8')
print(f"[formal] resume attempt metadata: {os.environ['RESUME_SPEC']}")
PY
                fi
                export GPU_COUNT=1 GPU_IDS="$run_gpu" GPU_SELECTION_PRESET=1
                export CUDA_VISIBLE_DEVICES="$run_gpu" GPU_REQUIRE_EMPTY=0
                run_args=(
                    actor_rollout_ref.rollout.load_format=safetensors
                    actor_rollout_ref.rollout.layered_summon=true
                    actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEMORY_UTILIZATION"
                    actor_rollout_ref.actor.fsdp_config.param_offload=true
                    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
                    actor_rollout_ref.ref.fsdp_config.param_offload=true
                    actor_rollout_ref.rollout.max_model_len="$ROLLOUT_MAX_MODEL_LEN"
                )
                run_and_export_adapter "$method" "$OUTPUT_DIR" "${run_args[@]}" &
                active_pids+=("$!")
                active_runs+=("$RUN_ID")
                if (( ${#active_pids[@]} >= FORMAL_PARALLEL_JOBS )); then
                    wait_batch
                fi
            fi
        done
    done
done

if (( ${#active_pids[@]} > 0 )); then
    wait_batch
fi
