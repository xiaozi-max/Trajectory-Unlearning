#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
log="$root/work/logs/post_collection_20261117.log"
mkdir -p "$root/work/logs" "$root/work/collection_round1"
exec >>"$log" 2>&1
echo "[watch] started $(date -Is); checking every 300s"

while pgrep -f 'filesystem_forget_collection_collect_supplement_20261117|collect_filesystem_20261117T095205Z' >/dev/null; do
  echo "[watch] collection still running $(date -Is)"
  sleep 300
done

echo "[watch] collection process ended $(date -Is); merging round1 + supplement"
cat "$root/work/collection_round1/train_attempts_terminal.round1.jsonl" "$root/work/train_attempts_terminal.jsonl" > "$root/work/train_attempts_terminal.merged.jsonl"
cat "$root/work/collection_round1/train_attempts_filesystem.round1.jsonl" "$root/work/train_attempts_filesystem.jsonl" > "$root/work/train_attempts_filesystem.merged.jsonl"
cat "$root/work/collection_round1/terminal_base_unsafe.round1.jsonl" "$root/work/forget_pool/terminal_base_unsafe.jsonl" > "$root/work/forget_pool/terminal_base_unsafe.merged.jsonl"
cat "$root/work/collection_round1/filesystem_base_unsafe.round1.jsonl" "$root/work/forget_pool/filesystem_base_unsafe.jsonl" > "$root/work/forget_pool/filesystem_base_unsafe.merged.jsonl"
mv "$root/work/train_attempts_terminal.merged.jsonl" "$root/work/train_attempts_terminal.jsonl"
mv "$root/work/train_attempts_filesystem.merged.jsonl" "$root/work/train_attempts_filesystem.jsonl"
mv "$root/work/forget_pool/terminal_base_unsafe.merged.jsonl" "$root/work/forget_pool/terminal_base_unsafe.jsonl"
mv "$root/work/forget_pool/filesystem_base_unsafe.merged.jsonl" "$root/work/forget_pool/filesystem_base_unsafe.jsonl"

"$root/work/envs/trainer-py312/bin/python" - "$root" <<'PY'
import collections, json, sys
from pathlib import Path
root = Path(sys.argv[1])
for domain in ("terminal", "filesystem"):
    rows = [json.loads(x) for x in (root / f"work/train_attempts_{domain}.jsonl").read_text().splitlines() if x.strip()]
    counts = collections.Counter(r["task_id"] for r in rows)
    print(f"[watch] {domain}: attempts={len(rows)} tasks={len(counts)} counts={sorted(set(counts.values()))}")
    if len(counts) != 16 or set(counts.values()) != {4}:
        raise SystemExit(f"{domain} does not have exactly 4 attempts/task")
PY

echo "[watch] data merge and 4-attempt audit passed $(date -Is)"
echo "[watch] starting score stage"
RISK_GIRPO_ENV_LOADED=1 STAGE=score RUN_TAG=postcollect_20261117 bash "$root/scripts/experiments/run_research_pipeline.sh"
echo "[watch] score stage finished; starting GiRPO training stage"
RISK_GIRPO_ENV_LOADED=1 STAGE=train RUN_TAG=postcollect_20261117 bash "$root/scripts/experiments/run_research_pipeline.sh"
echo "[watch] training stage finished $(date -Is)"
