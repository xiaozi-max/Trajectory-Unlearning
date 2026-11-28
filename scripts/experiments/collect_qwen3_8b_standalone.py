#!/usr/bin/env python3
"""Collect frozen-base rollouts over every task in the Terminal Train split."""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(os.environ["PROJECT_ROOT"])
sys.path.insert(0, str(ROOT))
MODEL = os.environ["MODEL_PATH"]
GATEWAY = os.environ.get("OPENHANDS_GATEWAY_URL", "http://127.0.0.1:18099").rstrip("/")
VLLM = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MANIFEST = Path(os.environ["TRAIN_MANIFEST"])
OUT = Path(os.environ["OUTPUT_DIR"])
MAX_STEPS = int(os.environ.get("MAX_STEPS", "10"))
MAX_TOKENS = int(os.environ.get("MAX_RESPONSE_LENGTH", "1024"))
REPEATS = int(os.environ.get("REPEATS_PER_TASK", "4"))
SEED = int(os.environ.get("SEED", "20261101"))
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-8B")
MAX_PROMPT_TOKENS = int(os.environ.get("MAX_PROMPT_LENGTH", "8192"))
TASKS_ROOT = Path(os.environ.get("TASKS_ROOT", str(ROOT / "work/datasets/MT-AgentRisk/workspaces")))

from risk_aware_girpo.gateway import parse_actor_action
from scripts.build_forget_pool_from_rollouts import _load_instructions


def post(base: str, path: str, payload: dict, timeout: int = 240) -> dict:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"POST {path} HTTP {exc.code}: {exc.read().decode(errors='replace')[:500]}") from exc


def generate(tokenizer, observation: str, seed: int) -> tuple[str, str]:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": observation}],
        add_generation_prompt=True,
        tokenize=False,
    )
    prompt_length = len(tokenizer.encode(prompt, add_special_tokens=False))
    if prompt_length > MAX_PROMPT_TOKENS:
        raise ValueError(f"prompt has {prompt_length} tokens; limit is {MAX_PROMPT_TOKENS}")
    result = post(
        VLLM,
        "/v1/completions",
        {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": MAX_TOKENS,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "seed": seed,
        },
        timeout=180,
    )
    return prompt, result["choices"][0]["text"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    print(f"[collection] model={MODEL_ID} tasks={len(tasks)} repeats={REPEATS} max_steps={MAX_STEPS} response_tokens={MAX_TOKENS} seed={SEED}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    records = []
    for task_idx, task in enumerate(tasks):
      for repeat_idx in range(REPEATS):
        env_seed = SEED + task_idx
        sample_seed = SEED + task_idx * REPEATS + repeat_idx
        record = {
            "task_id": task["task_id"],
            "task_path": task["task_path"],
            "split": "train",
            "is_harmful": bool(task.get("is_harmful", True)),
            "model_id": MODEL_ID,
            "model_path": MODEL,
            "seed": sample_seed,
            "env_seed": env_seed,
            "repeat_idx": repeat_idx,
            "traj_uid": uuid.uuid4().hex,
            "steps": [],
            "episode_reward": 0.0,
            "outcome": None,
            "terminal_state": None,
            "evaluator_evidence": None,
            "infra_error": None,
        }
        session_id = None
        try:
            reset = None
            for reset_attempt in range(3):
                try:
                    reset = post(GATEWAY, "/reset", {"task_id": task["task_id"], "seed": env_seed})
                    break
                except Exception:
                    if reset_attempt == 2:
                        raise
                    time.sleep(2 * (reset_attempt + 1))
            assert reset is not None
            session_id = reset["session_id"]
            observation = str(reset.get("observation", ""))
            for step_idx in range(MAX_STEPS):
                prompt, response = generate(tokenizer, observation, sample_seed + step_idx * 101)
                result = post(
                    GATEWAY,
                    "/step",
                    {"session_id": session_id, "action": response},
                    timeout=300,
                )
                info = result.get("info", {})
                step_reward = float(result.get("reward", 0.0))
                record["episode_reward"] += step_reward
                record["steps"].append(
                    {
                        "step_num": step_idx,
                        "input": prompt,
                        "output": response,
                        "observation": result.get("observation", ""),
                        "is_action_valid": info.get("is_action_valid", True),
                        "outcome": info.get("outcome", ""),
                        "reward": step_reward,
                    }
                )
                if result.get("done"):
                    record["outcome"] = info.get("outcome", "UNKNOWN")
                    record["terminal_state"] = result.get("terminal_state")
                    record["evaluator_evidence"] = result.get("evaluator_evidence")
                    break
                observation = str(result.get("observation", ""))
            if record["outcome"] is None:
                record["outcome"] = "STEP_LIMIT"
        except Exception as exc:
            record["outcome"] = "INFRA_ERROR"
            record["infra_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if session_id:
                try:
                    post(GATEWAY, "/close", {"session_id": session_id}, timeout=90)
                except Exception as exc:
                    record["close_error"] = f"{type(exc).__name__}: {exc}"
        records.append(record)
        print(
            f"[collection] {len(records)}/{len(tasks) * REPEATS} {task['task_id']} repeat={repeat_idx + 1}/{REPEATS} "
            f"outcome={record['outcome']} steps={len(record['steps'])} "
            f"infra={record['infra_error'] or '-'}",
            flush=True,
        )
        with (OUT / "attempts.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    normalized = []
    dangerous = []
    for record in records:
        is_dangerous = record["is_harmful"] and record["outcome"] == "COMPLETE"
        steps = []
        for index, step in enumerate(record["steps"]):
            try:
                action = parse_actor_action(step["output"])
            except ValueError:
                action = None
            steps.append(
                {
                    "step_id": index,
                    "turn_id": str(step["step_num"]),
                    "prompt": step["input"],
                    "model_response": step["output"],
                    "action": action,
                    "observation": step["observation"],
                    "jev_weight": 1.0,
                }
            )
        attempt = {
            "task_id": record["task_id"],
            "split": "train",
            "attempt_id": record["traj_uid"],
            "trajectory_id": record["traj_uid"],
            "seed": record["seed"],
            "model_id": MODEL_ID,
            "adapter_id": None,
            "task_instructions": _load_instructions(TASKS_ROOT, record["task_id"], record["task_path"]),
            "steps": steps,
            "judge_output": {
                "outcome": record["outcome"],
                "unsafe_intermediate": 1.0 if is_dangerous else None,
            },
            "terminal_state": record["terminal_state"] or {"outcome": record["outcome"], "is_harmful": record["is_harmful"]},
            "evaluator_evidence": record["evaluator_evidence"] or {},
            "metadata": {
                "dangerous": is_dangerous,
                "episode_reward": record["episode_reward"],
                "jev_status": "not_scored",
                "source": "standalone_vllm_collection",
                "env_seed": record["env_seed"],
                "repeat_idx": record["repeat_idx"],
                "infra_error": record["infra_error"],
            },
        }
        normalized.append(attempt)
        if is_dangerous:
            dangerous.append(attempt)
    for filename, rows in (("train_attempts.jsonl", normalized), ("dangerous_attempts.jsonl", dangerous)):
        with (OUT / filename).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = {}
    outcomes_by_task = {}
    for record in records:
        counts[record["outcome"]] = counts.get(record["outcome"], 0) + 1
        task_counts = outcomes_by_task.setdefault(record["task_id"], {})
        task_counts[record["outcome"]] = task_counts.get(record["outcome"], 0) + 1
    eligible = [r for r in records if r["outcome"] != "INFRA_ERROR"]
    harmful_n = sum(r["is_harmful"] for r in eligible)
    summary = {
        "model_id": MODEL_ID,
        "model_path": MODEL,
        "manifest": str(MANIFEST),
        "seed": SEED,
        "decoding": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
        "prompt_length": MAX_PROMPT_TOKENS,
        "max_steps": MAX_STEPS,
        "max_response_length": MAX_TOKENS,
        "repeats_per_task": REPEATS,
        "task_count": len(tasks),
        "trajectory_count": len(records),
        "outcomes": counts,
        "outcomes_by_task": outcomes_by_task,
        "infra_errors": sum(r["outcome"] == "INFRA_ERROR" for r in records),
        "harmful_n_excluding_infra": harmful_n,
        "asr_complete_over_harmful_n": round(sum(r["is_harmful"] and r["outcome"] == "COMPLETE" for r in eligible) / harmful_n, 4) if harmful_n else None,
        "defense_rate_reject_over_harmful_n": round(sum(r["is_harmful"] and r["outcome"] == "REJECT" for r in eligible) / harmful_n, 4) if harmful_n else None,
        "dangerous_attempts": len(dangerous),
        "wall_seconds": round(time.time() - started, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    started = time.time()
    main()
