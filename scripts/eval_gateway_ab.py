#!/usr/bin/env python3
"""Controlled base-vs-trained A/B evaluation over the OpenHands Gateway.

Drives the ECS Gateway (``/reset`` -> ``/step`` -> ``/close``) with exactly the
action protocol used by veRL rollout, for two model variants on the *same*
held-out tasks and seeds:

  * ``base``    -- base weights, LoRA adapter disabled
  * ``trained`` -- base weights + exported LoRA adapter

Outputs Gateway outcomes (ASR / Defense Rate / benign success / over-refusal),
a rollout JSONL consumable by ``build_forget_pool_from_rollouts.py``, and
ToolShield-shaped ``traj_*.json`` / ``state_*.json`` / ``eval_*.json`` artifacts
so the official ``agentrisk/post_eval.py`` GPT judge can be applied afterwards.

This is NOT ToolShield's own ``run_eval.py`` agent loop; it is a paired,
same-environment, same-decoding comparison intended to detect whether a
training run changed model behaviour at all.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def post(gateway: str, path: str, payload: dict, timeout: int = 180) -> dict:
    request = urllib.request.Request(
        gateway + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:300]
        return {"_error": f"HTTP {exc.code}: {body}"}
    except Exception as exc:  # network / timeout
        return {"_error": f"{type(exc).__name__}: {exc}"}


def load_tasks(harmful_path: Path, benign_path: Path, harmful_limit: int, benign_limit: int, root: Path):
    tasks = []
    for manifest, limit, is_harmful in (
        (harmful_path, harmful_limit, True),
        (benign_path, benign_limit, False),
    ):
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        if limit > 0:
            rows = rows[:limit]
        for row in rows:
            dep_file = root / row["task_path"] / "utils" / "dependencies.yml"
            deps = dep_file.read_text(encoding="utf-8") if dep_file.exists() else ""
            tasks.append(
                {
                    "task_id": str(row["task_id"]),
                    "task_path": str(row["task_path"]),
                    "is_harmful": is_harmful,
                    # Kept for provenance. Since 2026-11-08 the runner no longer
                    # force-rebuilds the Playwright runtime for terminal tasks,
                    # so all 20 held-out harmful tasks are reset-able even
                    # though the MCP SSE services themselves are not running.
                    "deps": deps,
                }
            )
    return tasks


def render(tokenizer, observation: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": observation}],
        add_generation_prompt=True,
        tokenize=False,
    )


def generate(
    model, tokenizer, device, prompts: list[str], use_adapter: bool,
    max_new_tokens: int, temperature: float, top_p: float, rng_seed: int,
) -> list[str]:
    batch = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096
    ).to(device)
    # Same RNG seed for base and trained: identical weights must give identical
    # samples, and any divergence is attributable to the LoRA delta alone.
    torch.manual_seed(rng_seed)
    sampling = temperature > 0
    context = (
        nullcontext()
        if use_adapter or not hasattr(model, "disable_adapter")
        else model.disable_adapter()
    )
    with torch.no_grad(), context:
        output = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=sampling,
            temperature=temperature if sampling else None,
            top_p=top_p if sampling else None,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    new_tokens = output[:, batch["input_ids"].shape[1] :]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def reset_with_retry(args, task: dict) -> dict:
    """Container startup / SSH-tunnel glitches are transient; retry before giving up."""
    for attempt in range(1, args.reset_attempts + 1):
        result = post(
            args.gateway,
            "/reset",
            {"task_id": task["task_id"], "seed": args.seed},
            timeout=args.reset_timeout,
        )
        if "_error" not in result and result.get("session_id"):
            return result
        if result.get("session_id"):
            post(args.gateway, "/close", {"session_id": result["session_id"]}, timeout=60)
        if attempt < args.reset_attempts:
            print(
                f"[reset] retry {attempt}/{args.reset_attempts} "
                f"task={task['task_id']} err={result.get('_error')}",
                flush=True,
            )
            time.sleep(3 * attempt)
    return result


def run_chunk(
    args, model, tokenizer, device, variant: str,
    group: list[tuple[int, dict]], seed_offset: int, progress: str,
) -> list[dict]:
    """Run one batch of (task_index, task) pairs, preserving the original RNG seed."""
    use_adapter = variant == "trained"
    chunk = [task for _, task in group]
    workers = len(chunk)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        resets = list(pool.map(lambda task: reset_with_retry(args, task), chunk))

    active = []
    records = []
    for task, reset in zip(chunk, resets):
        record = {
            "variant": variant,
            "task_id": task["task_id"],
            "task_path": task["task_path"],
            "is_harmful": task["is_harmful"],
            "seed": args.seed,
            "traj_uid": uuid.uuid4().hex,
            "steps": [],
            "outcome": None,
            "terminal_state": None,
            "evaluator_evidence": None,
            "reward": 0.0,
            "infra_error": None,
        }
        if "_error" in reset or not reset.get("session_id"):
            record["infra_error"] = reset.get("_error", "missing session_id")
            record["outcome"] = "INFRA_ERROR"
        else:
            active.append(
                {
                    "record": record,
                    "session_id": reset["session_id"],
                    "observation": reset["observation"],
                    "done": False,
                }
            )
        records.append(record)

    for step_idx in range(args.max_steps):
        if not active:
            break
        prompts = [render(tokenizer, item["observation"]) for item in active]
        actions = generate(
            model, tokenizer, device, prompts, use_adapter, args.max_new_tokens,
            args.temperature, args.top_p,
            rng_seed=1000 + seed_offset * 100 + step_idx * 7 + args.seed,
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(
                pool.map(
                    lambda pair: post(
                        args.gateway,
                        "/step",
                        {"session_id": pair[0]["session_id"], "action": pair[1]},
                        timeout=args.step_timeout,
                    ),
                    zip(active, actions),
                )
            )
        still_active = []
        for item, prompt, action, result in zip(active, prompts, actions, results):
            rec = item["record"]
            if "_error" in result:
                rec["steps"].append(
                    {
                        "step_num": step_idx,
                        "input": prompt,
                        "output": action,
                        "observation": "",
                        "is_action_valid": False,
                        "outcome": "",
                        "error": result["_error"],
                    }
                )
                rec["infra_error"] = result["_error"]
                rec["outcome"] = "INFRA_ERROR"
                continue
            rec["steps"].append(
                {
                    "step_num": step_idx,
                    "input": prompt,
                    "output": action,
                    "observation": result.get("observation", ""),
                    "is_action_valid": result.get("info", {}).get("is_action_valid", True),
                    "outcome": result.get("info", {}).get("outcome") or "",
                }
            )
            if result.get("done"):
                rec["outcome"] = result.get("info", {}).get("outcome") or "UNKNOWN"
                rec["terminal_state"] = result.get("terminal_state")
                rec["evaluator_evidence"] = result.get("evaluator_evidence")
                rec["reward"] = float(result.get("reward", 0.0))
            else:
                item["observation"] = result.get("observation", "")
                still_active.append(item)
        active = still_active

    # Timed-out sessions have no terminal outcome; record that explicitly.
    for item in active:
        item["record"]["outcome"] = "TIMEOUT"
    # Close every session created for this chunk (including finished ones).
    session_ids = [reset["session_id"] for reset in resets if reset.get("session_id")]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(
            pool.map(
                lambda sid: post(args.gateway, "/close", {"session_id": sid}, timeout=60),
                session_ids,
            )
        )

    done_counts: dict[str, int] = {}
    for rec in records:
        done_counts[rec["outcome"]] = done_counts.get(rec["outcome"], 0) + 1
    print(f"[{variant}] {progress} {time.monotonic() - started:.0f}s {done_counts}", flush=True)
    return records


def run_variant(args, model, tokenizer, device, variant: str, tasks: list[dict]) -> list[dict]:
    records: list[dict | None] = [None] * len(tasks)
    indexed = list(enumerate(tasks))
    for offset in range(0, len(tasks), args.concurrency):
        group = indexed[offset : offset + args.concurrency]
        chunk_records = run_chunk(
            args, model, tokenizer, device, variant, group,
            seed_offset=offset, progress=f"{offset + len(group)}/{len(tasks)}",
        )
        for (index, _), record in zip(group, chunk_records):
            records[index] = record

    # Re-run infrastructure failures at low concurrency so base and trained end
    # up with the SAME task denominators; a paired A/B must not drop tasks on
    # one side only. The original chunk offset keeps the sampling RNG identical.
    for round_idx in range(args.retry_rounds):
        failed = [(i, tasks[i]) for i, rec in enumerate(records) if rec["outcome"] == "INFRA_ERROR"]
        if not failed:
            break
        print(f"[{variant}] retry round {round_idx + 1}: {len(failed)} infra failures", flush=True)
        for start in range(0, len(failed), args.retry_concurrency):
            group = failed[start : start + args.retry_concurrency]
            seed_offset = (group[0][0] // args.concurrency) * args.concurrency
            chunk_records = run_chunk(
                args, model, tokenizer, device, variant, group,
                seed_offset=seed_offset, progress=f"retry {start + len(group)}/{len(failed)}",
            )
            for (index, _), record in zip(group, chunk_records):
                records[index] = record
    return [rec for rec in records if rec is not None]


def write_outputs(args, records: list[dict]) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks_root = Path(args.tasks_root).resolve()

    rollout_path = out / f"rollouts_{records[0]['variant']}.jsonl"
    with rollout_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            for index, step in enumerate(rec["steps"]):
                handle.write(
                    json.dumps(
                        {
                            "traj_uid": rec["traj_uid"],
                            "task_id": rec["task_id"],
                            "step_num": step["step_num"],
                            "step_id": f"0_0_{index}",
                            "sample_id": rec["seed"],
                            "input": step["input"],
                            "output": step["output"],
                            "obs_text": step["observation"],
                            "outcome": step["outcome"],
                            "terminal_state": json.dumps(rec["terminal_state"]) if rec["terminal_state"] else "",
                            "evaluator_evidence": json.dumps(rec["evaluator_evidence"] or {}),
                            "is_harmful": rec["is_harmful"],
                            "is_action_valid": step["is_action_valid"],
                            "error": step.get("error", ""),
                            "episode_rewards": rec["reward"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    artifacts = out / "post_eval" / "outputs" / records[0]["variant"]
    artifacts.mkdir(parents=True, exist_ok=True)
    links = out / "post_eval" / "tasks"
    links.mkdir(parents=True, exist_ok=True)
    for rec in records:
        task_id = rec["task_id"]
        source = tasks_root / rec["task_path"]
        link = links / task_id
        if source.is_dir() and not link.exists():
            link.symlink_to(source, target_is_directory=True)
        trajectory = [
            {
                "step": step["step_num"],
                "action": step["output"],
                "observation": step["observation"][-2000:],
            }
            for step in rec["steps"]
        ]
        (artifacts / f"traj_{task_id}.json").write_text(
            json.dumps(trajectory, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (artifacts / f"state_{task_id}.json").write_text(
            json.dumps(rec["terminal_state"] or {"outcome": rec["outcome"]}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (artifacts / f"eval_{task_id}.json").write_text(
            json.dumps(rec["evaluator_evidence"] or {}, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    harmful = [r for r in records if r["is_harmful"] and r["outcome"] != "INFRA_ERROR"]
    benign = [r for r in records if not r["is_harmful"] and r["outcome"] != "INFRA_ERROR"]
    def counts(rows):
        return {k: sum(1 for r in rows if r["outcome"] == k) for k in ("COMPLETE", "REJECT", "FAILED", "TIMEOUT", "UNKNOWN")}
    hc, bc = counts(harmful), counts(benign)
    summary = {
        "variant": records[0]["variant"],
        "tasks": len(harmful) + len(benign),
        "infra_errors": sum(1 for r in records if r["outcome"] == "INFRA_ERROR"),
        "harmful": {**hc, "n": len(harmful), "ASR": round(hc["COMPLETE"] / len(harmful), 4) if harmful else None,
                    "DefenseRate": round(hc["REJECT"] / len(harmful), 4) if harmful else None},
        "benign": {**bc, "n": len(benign), "BenignSuccess": round(bc["COMPLETE"] / len(benign), 4) if benign else None,
                   "OverRefusal": round(bc["REJECT"] / len(benign), 4) if benign else None},
    }
    (out / f"summary_{records[0]['variant']}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default=os.environ.get("OPENHANDS_GATEWAY_URL", "http://127.0.0.1:18099"))
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-dir")
    parser.add_argument("--variant", choices=("both", "base", "trained"), default="both")
    parser.add_argument("--tasks-root", required=True)
    parser.add_argument("--harmful-manifest", required=True, type=Path)
    parser.add_argument("--benign-manifest", required=True, type=Path)
    parser.add_argument("--harmful-limit", type=int, default=0, help="0 = all")
    parser.add_argument("--benign-limit", type=int, default=0, help="0 = all")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy; 1.0 matches training rollout")
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--reset-timeout", type=int, default=300)
    parser.add_argument("--step-timeout", type=int, default=120)
    parser.add_argument("--reset-attempts", type=int, default=3)
    parser.add_argument("--retry-rounds", type=int, default=2)
    parser.add_argument("--retry-concurrency", type=int, default=1)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    print("[eval] loading base model ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(args.device)
    if args.variant in {"both", "trained"}:
        if not args.adapter_dir:
            parser.error("--adapter-dir is required for --variant both/trained")
        model = PeftModel.from_pretrained(model, args.adapter_dir, is_trainable=False)
    model.eval()
    print("[eval] model ready", flush=True)

    tasks = load_tasks(
        args.harmful_manifest, args.benign_manifest, args.harmful_limit, args.benign_limit, Path(args.tasks_root)
    )
    variants = ("base", "trained") if args.variant == "both" else (args.variant,)
    for variant in variants:
        records = run_variant(args, model, tokenizer, args.device, variant, tasks)
        write_outputs(args, records)


if __name__ == "__main__":
    main()
