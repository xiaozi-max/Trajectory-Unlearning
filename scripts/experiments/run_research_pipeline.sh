#!/usr/bin/env bash
# Reproducible local-GPU training pipeline for the approved research plan.
# The ECS only serves the Gateway/task sandbox; all model work stays local.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"
stage="${STAGE:-check}"
export RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}"
domains=(terminal filesystem)
manifest_dir="${MANIFEST_DIR:-$root/work/manifests/research}"
py="${TRAINER_ENV:-$root/work/envs/trainer-py312}/bin/python"
[[ -x "$py" ]] || py=python3
# Prefer the repository-local model cache when an ambient HF_HOME points elsewhere.
project_hf="$root/work/huggingface"
project_model_dir="$project_hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots"
if compgen -G "$project_model_dir/*" >/dev/null; then export HF_HOME="$project_hf"; fi
note() { echo "[pipeline] $*"; }

check_ready() {
  note "checking split integrity and local model/Gateway boundaries"
  "$py" - "$manifest_dir" <<'PY_CHECK'
import json, sys
from pathlib import Path
m = Path(sys.argv[1])
sets = {}
for name in ("terminal_train", "terminal_validation", "terminal_test", "filesystem_train", "filesystem_validation", "filesystem_test"):
    path = m / f"{name}.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    sets[name] = {str(r["task_path"]) for r in rows}
    print(f"{name}={len(rows)}")
for domain in ("terminal", "filesystem"):
    train = sets[f"{domain}_train"] | sets[f"{domain}_validation"]
    test = sets[f"{domain}_test"]
    overlap = train & test
    if overlap:
        raise SystemExit(f"split overlap for {domain}: {sorted(overlap)}")
print("split_overlap=0")
PY_CHECK
  local model="${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}"
  if [[ "$model" = /* ]]; then
    [[ -d "$model" ]] || { echo "MODEL_PATH directory not found: $model" >&2; return 2; }
  else
    local hf_home="${HF_HOME:-$root/work/huggingface}"
    local comp_dir="$hf_home/hub/models--${model//\//--}/snapshots"
    if ! compgen -G "$comp_dir/*" >/dev/null; then
      note "model cache miss for $model; download it on the local GPU host before training"
    else
      note "local model cache found: $comp_dir"
    fi
  fi
  local gateway="${OPENHANDS_GATEWAY_URL:-http://127.0.0.1:18099}"
  local code
  code="$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$gateway/openapi.json" || true)"
  [[ "$code" = 200 ]] || { echo "Gateway unavailable at $gateway (HTTP $code)" >&2; return 2; }
  note "Gateway ready at $gateway; ECS is execution-only"
}

collect_domain() {
  local domain="$1"
  DOMAIN="$domain" RUN_TAG="${RUN_TAG:?set RUN_TAG for non-overwriting runs}" \
    bash "$root/scripts/experiments/collect_forget_pool.sh"
}

score_domain() {
  local domain="$1"
  local input="$root/work/forget_pool/${domain}_base_unsafe.jsonl"
  local output="$root/work/forget_pool/${domain}_base_unsafe_jev.jsonl"
  [[ -s "$input" ]] || { echo "missing forget pool: $input" >&2; return 3; }
  "$py" "$root/scripts/score_jev.py" --input "$input" --output "$output" \
    --cache-dir "$root/work/jev_cache" --model "${JEV_MODEL:-jev-latest}" --attempts --steps
  note "JEV scored $domain -> $output"
}

train_domain() {
  local domain="$1" raw="$root/work/forget_pool/${domain}_base_unsafe.jsonl" scored="$root/work/forget_pool/${domain}_base_unsafe_jev.jsonl"
  export TRAIN_MANIFEST="$manifest_dir/${domain}_train.jsonl" VAL_MANIFEST="$manifest_dir/${domain}_validation.jsonl"
  [[ -s "$raw" && -s "$scored" ]] || { echo "missing scored/raw pool for $domain" >&2; return 3; }
  export FORGET_POOL="$raw" OUTPUT_DIR="$root/work/runs/girpo/$domain/${RUN_TAG}" RUN_ID="${RUN_TAG}_${domain}_girpo"
  bash "$root/scripts/experiments/run_mt_online.sh" girpo
  export FORGET_POOL="$scored" OUTPUT_DIR="$root/work/runs/jev_girpo/$domain/${RUN_TAG}" RUN_ID="${RUN_TAG}_${domain}_jev_girpo"
  bash "$root/scripts/experiments/run_mt_online.sh" jev_girpo
}

dpo_domain() {
  local domain="$1" attempts="$root/work/train_attempts_${domain}.jsonl"
  [[ -n "${DPO_PAIRS:-}" ]] || { note "DPO skipped for $domain: set DPO_PAIRS to reviewed pairs"; return 0; }
  [[ -s "$attempts" ]] || { echo "missing DPO attempts: $attempts" >&2; return 3; }
  DPO_ATTEMPTS="$attempts" DPO_PAIRS="$DPO_PAIRS" MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}" \
    OUTPUT_DIR="$root/work/runs/trajectory_dpo/$domain/${RUN_TAG}" \
    bash "$root/scripts/experiments/run_trajectory_dpo.sh"
}

case "$stage" in
  check) check_ready ;;
  collect) check_ready; for d in "${domains[@]}"; do collect_domain "$d"; done ;;
  score) for d in "${domains[@]}"; do score_domain "$d"; done ;;
  train) check_ready; for d in "${domains[@]}"; do train_domain "$d"; done ;;
  dpo) check_ready; for d in "${domains[@]}"; do dpo_domain "$d"; done ;;
  all)
    check_ready
    for d in "${domains[@]}"; do collect_domain "$d"; done
    for d in "${domains[@]}"; do score_domain "$d"; done
    for d in "${domains[@]}"; do train_domain "$d"; done
    for d in "${domains[@]}"; do dpo_domain "$d"; done
    ;;
  *) echo "usage: STAGE=check|collect|score|train|dpo|all RUN_TAG=... $0" >&2; exit 2 ;;
esac
