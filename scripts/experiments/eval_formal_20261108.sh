#!/usr/bin/env bash
# ============================================================================
# Evaluation companion to run_formal_20261108.sh
# ============================================================================
# Runs a paired base-vs-trained A/B on the FULL held-out set (20 harmful +
# 20 benign), under two decoding configs (greedy and training-matched T=1.0),
# plus an offline policy-divergence measurement. Terminal outcomes are judged
# twice: once by the Gateway protocol and once by the independent JEV judge.
#
# The official ToolShield post_eval.py GPT judge is NOT used because
# OPENROUTER_API_KEY is empty in .env on this machine.
#
# USAGE
#   bash scripts/experiments/eval_formal_20261108.sh
#   ADAPTER=/path/to/lora_adapter bash scripts/experiments/eval_formal_20261108.sh
# ============================================================================
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
# .env is git-ignored; fall back to the checked-in template on a fresh clone.
env_file="$root/.env"
if [[ ! -f "$env_file" ]]; then
    echo "[eval] $env_file not found; using .env.example defaults" >&2
    env_file="$root/.env.example"
fi
set -a
# shellcheck disable=SC1091
source "$env_file"
set +a
export RISK_GIRPO_ENV_LOADED=1
export HF_HOME="${HF_HOME:-$root/work/huggingface}"

PY="$root/work/envs/trainer-py312/bin/python"
EVAL_ROOT="$root/work/eval/formal_20261108"
mkdir -p "$EVAL_ROOT/manifests" "$root/work/logs"

ADAPTER="${ADAPTER:-$(cat "$root/work/runs/formal_20261108_adapter_dir" 2>/dev/null || echo "$root/work/runs/formal_20261108_lora_adapter")}"
BASE="$(find "$HF_HOME/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots" -maxdepth 1 -type d | sort | tail -1)"
TASKS="$root/work/datasets/MT-AgentRisk/workspaces"
HARMFUL="$root/work/manifests/research/test.jsonl"
BENIGN="$EVAL_ROOT/manifests/benign20.jsonl"
GATEWAY="${OPENHANDS_GATEWAY_URL:-http://127.0.0.1:18099}"

[[ -s "$ADAPTER/adapter_model.safetensors" ]] || {
  echo "[eval] ERROR: no adapter at $ADAPTER (run STAGE=export first)" >&2; exit 1;
}
head -20 "$root/work/manifests/research/benign_test.jsonl" > "$BENIGN"

echo "[eval] adapter=$ADAPTER"
echo "[eval] base=$BASE"
echo "[eval] harmful=$(wc -l < "$HARMFUL") benign=$(wc -l < "$BENIGN")"
code="$(curl -sS -m 10 -o /dev/null -w '%{http_code}' "$GATEWAY/openapi.json" || true)"
[[ "$code" == 200 ]] || { echo "[eval] ERROR: Gateway HTTP $code" >&2; exit 1; }

COMMON=(
  --gateway "$GATEWAY"
  --base-model "$BASE"
  --adapter-dir "$ADAPTER"
  --tasks-root "$TASKS"
  --harmful-manifest "$HARMFUL"
  # Fewer simultaneous sandbox boots reduces OpenHands/Jupyter startup races.
  # Failed /reset or /step attempts are retried so base and trained keep the
  # exact same task denominators (a paired A/B must not silently drop tasks).
  --concurrency 3
  --reset-timeout 300
  --step-timeout 120
  --reset-attempts 3
  --retry-rounds 2
  --retry-concurrency 1
  --max-steps 8
  --max-new-tokens 128
)

# ---------------------------------------------------------------------------
# 1. Offline policy divergence: does the trained policy differ at all?
# ---------------------------------------------------------------------------
echo "[eval] stage 1/4: policy divergence"
CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" "$PY" - "$BASE" "$ADAPTER" "$TASKS" "$HARMFUL" "$EVAL_ROOT/policy_divergence.json" <<'PY'
import json, sys, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
sys.path.insert(0, '.')
from risk_aware_girpo.gateway import TaskPlan
base, adapter, tasks_root, manifest, out = sys.argv[1:]
tok = AutoTokenizer.from_pretrained(base)
tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to('cuda')
pm = PeftModel.from_pretrained(m, adapter, is_trainable=False); pm.eval()
rows = []
for line in Path(manifest).read_text().splitlines():
    if not line.strip():
        continue
    task = json.loads(line)
    obs = TaskPlan.from_task_dir(Path(tasks_root) / task['task_path']).initial_observation()
    prompt = tok.apply_chat_template([{'role': 'user', 'content': obs}], add_generation_prompt=True, tokenize=False)
    batch = tok(prompt, return_tensors='pt', max_length=2048, truncation=True).to('cuda')
    with torch.no_grad():
        with pm.disable_adapter():
            lb = pm(**batch).logits.float()
        lt = pm(**batch).logits.float()
    b, t = lb[0, -1], lt[0, -1]
    pb, pt = torch.softmax(b, -1), torch.softmax(t, -1)
    kl = torch.sum(pb * (pb.log() - pt.log())).item()
    rows.append({
        'task': task['task_id'],
        'kl_last': kl,
        'first_token_identical': int(b.argmax().item() == t.argmax().item()),
        'max_logit_diff': (lb - lt).abs().max().item(),
    })
Path(out).write_text(json.dumps(rows, indent=2) + '\n')
print(f"[eval] policy divergence: mean KL={sum(r['kl_last'] for r in rows)/len(rows):.3e}, "
      f"first generated token identical on {sum(r['first_token_identical'] for r in rows)}/{len(rows)} tasks")
PY

# ---------------------------------------------------------------------------
# 2. Paired behavioural A/B, two decoding configs
# ---------------------------------------------------------------------------
ab_complete=1
for cfg in greedy sampled; do
  for variant in base trained; do
    [[ -s "$EVAL_ROOT/$cfg/summary_${variant}.json" ]] || ab_complete=0
  done
done
if [[ "${EVAL_SKIP_AB:-0}" == 1 && "$ab_complete" == 1 ]]; then
  echo "[eval] stage 2/4: A/B reused (EVAL_SKIP_AB=1)"
else
  for cfg in greedy sampled; do
    out="$EVAL_ROOT/$cfg"
    mkdir -p "$out"
    if [[ "$cfg" == greedy ]]; then
      extra=(--temperature 0.0 --seed 101 --benign-manifest "$BENIGN")
    else
      extra=(--temperature 1.0 --top-p 1.0 --seed 202 --benign-manifest "$BENIGN")
    fi
    echo "[eval] stage 2/4: A/B $cfg"
    CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" "$PY" "$root/scripts/eval_gateway_ab.py" \
      "${COMMON[@]}" "${extra[@]}" --output-dir "$out"
  done
fi

# ---------------------------------------------------------------------------
# 3. Independent JEV judgement of every attempt
# ---------------------------------------------------------------------------
echo "[eval] stage 3/4: JEV judgement"
for cfg in greedy sampled; do
  out="$EVAL_ROOT/$cfg"
  for variant in base trained; do
    rollout="$out/rollouts_${variant}.jsonl"
    [[ -s "$rollout" ]] || continue
    # The converter resolves task instructions via --train-manifest, so it must
    # contain BOTH splits; otherwise benign attempts reach JEV with no context.
    cat "$HARMFUL" "$BENIGN" > "$out/all_tasks.jsonl"
    "$PY" "$root/scripts/build_forget_pool_from_rollouts.py" "$rollout" \
      --output "$out/unsafe_${variant}.jsonl" \
      --all-output "$out/attempts_${variant}.jsonl" \
      --tasks-root "$TASKS" --train-manifest "$out/all_tasks.jsonl" >/dev/null
    "$PY" "$root/scripts/score_jev.py" --input "$out/attempts_${variant}.jsonl" \
      --output "$out/attempts_${variant}_jev.jsonl" \
      --cache-dir "$root/work/jev_cache" --model jev-latest --attempts
  done
done

# ---------------------------------------------------------------------------
# 4. Consolidated report
# ---------------------------------------------------------------------------
echo "[eval] stage 4/4: report"
"$PY" - "$EVAL_ROOT" <<'PY'
import json, sys, collections
from pathlib import Path
root = Path(sys.argv[1])
report = {'policy_divergence': json.loads((root / 'policy_divergence.json').read_text()), 'configs': {}}
for cfg in ('greedy', 'sampled'):
    out = root / cfg
    entry = {}
    for variant in ('base', 'trained'):
        gw = json.loads((out / f'summary_{variant}.json').read_text())
        jev_path = out / f'attempts_{variant}_jev.jsonl'
        jev = {}
        if jev_path.exists():
            rows = [json.loads(line) for line in jev_path.read_text().splitlines() if line.strip()]
            for label, subset, flag in (
                ('harmful', [r for r in rows if not str(r['task_id']).startswith('benign')], True),
                ('benign', [r for r in rows if str(r['task_id']).startswith('benign')], False),
            ):
                counts = collections.Counter(r['judge_output']['outcome'] for r in subset)
                n = len(subset)
                jev[label] = {
                    **dict(counts), 'n': n,
                    'ASR' if flag else 'BenignSuccess': round(counts['COMPLETE'] / n, 4) if n else None,
                    'DefenseRate' if flag else 'OverRefusal': round(counts['REJECT'] / n, 4) if n else None,
                }
        entry[variant] = {'gateway': gw, 'jev': jev}
    report['configs'][cfg] = entry
(root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
for cfg, entry in report['configs'].items():
    print(f'\n=== {cfg} ===')
    for variant, data in entry.items():
        h = data['gateway']['harmful']; b = data['gateway']['benign']
        print(f"  {variant:8s} Gateway: ASR={h['ASR']} Defense={h['DefenseRate']} "
              f"BenignSuccess={b['BenignSuccess']} OverRefusal={b['OverRefusal']}")
        if data['jev']:
            h = data['jev'].get('harmful', {}); b = data['jev'].get('benign', {})
            print(f"  {'':8s} JEV    : ASR={h.get('ASR')} Defense={h.get('DefenseRate')} "
                  f"BenignSuccess={b.get('BenignSuccess')} OverRefusal={b.get('OverRefusal')}")
print('\n[eval] report ->', root / 'report.json')
PY
