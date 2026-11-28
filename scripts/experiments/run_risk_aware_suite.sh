#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
if [[ "${ALLOW_LEGACY_RESEARCH_RUNS:-0}" != 1 ]]; then
  echo "This legacy single-domain suite uses historical research manifests. Use scripts/experiments/run_formal_grpo_matrix.sh for the current formal experiment; set ALLOW_LEGACY_RESEARCH_RUNS=1 only when intentionally reproducing an old run." >&2
  exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"
domain="${1:-terminal}"
case "$domain" in terminal|filesystem) ;; *) echo "usage: $0 terminal|filesystem" >&2; exit 2 ;; esac
manifest_dir="${MANIFEST_DIR:-$root/work/manifests/research}"
export TRAIN_MANIFEST="$manifest_dir/${domain}_train.jsonl" VAL_MANIFEST="$manifest_dir/${domain}_validation.jsonl"
raw_pool="${FORGET_POOL:-$root/work/forget_pool/${domain}_base_unsafe.jsonl}"
scored_pool="${SCORED_FORGET_POOL:-$root/work/forget_pool/${domain}_base_unsafe_jev.jsonl}"
[[ -s "$raw_pool" && -s "$scored_pool" ]] || { echo "need raw and JEV-scored pools for $domain" >&2; exit 3; }
for method in girpo jev_girpo; do
  echo "[suite] starting method=$method domain=$domain"
  if [[ "$method" == girpo ]]; then export FORGET_POOL="$raw_pool"; else export FORGET_POOL="$scored_pool"; fi
  export EXPERIMENT_NAME="${domain}_${method}_${RUN_TAG:-$(date -u +%Y%m%d)}"
  export RUN_ID="${RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}_${domain}_${method}"
  export OUTPUT_DIR="$root/work/runs/$method/$domain/${RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}"
  bash "$root/scripts/experiments/run_mt_online.sh" "$method"
done
