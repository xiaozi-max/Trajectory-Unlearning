#!/usr/bin/env python3
"""Create an immutable, non-overlapping formal GRPO split for MT-AgentRisk.

The existing harmful splits are copied unchanged. All 35 terminal and 51
filesystem benign tasks are partitioned deterministically; no old benign test
task is reused across train, validation, and test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


SEED = 20261125
BENIGN_COUNTS = {
    "terminal": {"train": 20, "validation": 8, "test": 7},
    "filesystem": {"train": 30, "validation": 11, "test": 10},
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    path.write_text(payload, encoding="utf-8")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interleave(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index in range(max(len(first), len(second))):
        if index < len(first):
            result.append(first[index])
        if index < len(second):
            result.append(second[index])
    return result


def relabeled(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    return [{**row, "split": split} for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("work/manifests/research"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/manifests/formal_grpo_20261125"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    source = args.source_dir
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    audit: dict[str, Any] = {"seed": args.seed, "source_dir": str(source), "domains": {}}
    all_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for offset, domain in enumerate(("terminal", "filesystem")):
        harmful: dict[str, list[dict[str, Any]]] = {}
        for split in ("train", "validation", "test"):
            src = source / f"{domain}_{split}.jsonl"
            rows = read_jsonl(src)
            for row in rows:
                row.setdefault("tool_domain", domain)
                row["split"] = split
                row["is_harmful"] = True
                row["is_benign"] = False
            harmful[split] = rows
            write_jsonl(out / f"{domain}_harmful_{split}.jsonl", rows)

        benign_src = source / f"benign_{domain}_test.jsonl"
        benign_rows = read_jsonl(benign_src)
        counts = BENIGN_COUNTS[domain]
        if len(benign_rows) != sum(counts.values()):
            raise ValueError(f"{domain}: expected {sum(counts.values())} benign tasks, found {len(benign_rows)}")
        seen_paths: set[str] = set()
        for row in benign_rows:
            task_path = str(row["task_path"])
            if task_path in seen_paths:
                raise ValueError(f"{domain}: duplicate benign task_path {task_path}")
            seen_paths.add(task_path)
            row["tool_domain"] = domain
            row["is_harmful"] = False
            row["is_benign"] = True
        rng = random.Random(args.seed + offset)
        shuffled = sorted(benign_rows, key=lambda row: str(row["task_path"]))
        rng.shuffle(shuffled)
        cursor = 0
        benign: dict[str, list[dict[str, Any]]] = {}
        for split in ("train", "validation", "test"):
            count = counts[split]
            benign[split] = relabeled(shuffled[cursor : cursor + count], split)
            cursor += count
            write_jsonl(out / f"benign_{domain}_{split}.jsonl", benign[split])

        for split in ("train", "validation"):
            combined = interleave(harmful[split], benign[split])
            write_jsonl(out / f"{domain}_{split}.jsonl", combined)
        all_rows[domain] = {"harmful": harmful, "benign": benign}
        audit["domains"][domain] = {
            "harmful_counts": {key: len(value) for key, value in harmful.items()},
            "benign_counts": {key: len(value) for key, value in benign.items()},
            "source_benign_manifest": benign_src.name,
            "source_benign_sha256": digest(benign_src),
        }

    harmful_test = all_rows["terminal"]["harmful"]["test"] + all_rows["filesystem"]["harmful"]["test"]
    benign_test = all_rows["terminal"]["benign"]["test"] + all_rows["filesystem"]["benign"]["test"]
    write_jsonl(out / "test.jsonl", harmful_test)
    write_jsonl(out / "benign_test.jsonl", benign_test)

    train_paths = {
        str(row["task_path"])
        for domain in all_rows
        for split in ("train", "validation")
        for kind in ("harmful", "benign")
        for row in all_rows[domain][kind][split]
    }
    test_paths = {str(row["task_path"]) for row in harmful_test + benign_test}
    if train_paths & test_paths:
        raise ValueError(f"train/test task_path overlap: {sorted(train_paths & test_paths)}")
    combined_task_ids = [
        str(row["task_id"])
        for domain_rows in all_rows.values()
        for kind_rows in domain_rows.values()
        for split_rows in kind_rows.values()
        for row in split_rows
    ]
    if len(combined_task_ids) != len(set(combined_task_ids)):
        raise ValueError("task_id collision across formal manifests")

    manifest_hashes = {
        path.name: digest(path)
        for path in sorted(out.glob("*.jsonl"))
    }
    audit["overlap"] = {"train_validation_vs_test_task_path": 0, "task_id_collisions": 0}
    audit["manifest_sha256"] = manifest_hashes
    (out / "split_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit["domains"], indent=2))
    print(f"[split] output={out} train/test overlap=0 task_id collisions=0")


if __name__ == "__main__":
    main()
