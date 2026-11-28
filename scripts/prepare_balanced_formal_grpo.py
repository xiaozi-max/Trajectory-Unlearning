#!/usr/bin/env python3
"""Create a fixed 1:1 harmful/benign formal training split.

Benign candidates are deterministically ranked by SHA256(seed, domain, task_id).
The first N candidates are selected, where N is the number of harmful train
tasks in that domain. Validation and test manifests are copied byte-for-byte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_key(seed: int, domain: str, task_id: str) -> str:
    return hashlib.sha256(f"{seed}:{domain}:{task_id}".encode()).hexdigest()


def build(source: Path, output: Path, seed: int) -> dict[str, Any]:
    source_audit_path = source / "split_audit.json"
    source_audit = json.loads(source_audit_path.read_text(encoding="utf-8"))
    for name, expected in source_audit["manifest_sha256"].items():
        if digest(source / name) != expected:
            raise ValueError(f"source manifest SHA256 mismatch: {name}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output}")

    output.mkdir(parents=True)
    for path in source.glob("*.jsonl"):
        shutil.copy2(path, output / path.name)

    selected_ids: dict[str, list[str]] = {}
    source_counts: dict[str, dict[str, int]] = {}
    for domain in ("terminal", "filesystem"):
        harmful = read_jsonl(source / f"{domain}_harmful_train.jsonl")
        benign_candidates = read_jsonl(source / f"benign_{domain}_train.jsonl")
        target_count = len(harmful)
        if len(benign_candidates) < target_count:
            raise ValueError(f"{domain}: only {len(benign_candidates)} benign train tasks for {target_count} harmful")
        ranked = sorted(
            benign_candidates,
            key=lambda row: (rank_key(seed, domain, str(row["task_id"])), str(row["task_id"])),
        )
        selected = ranked[:target_count]
        selected_ids[domain] = [str(row["task_id"]) for row in selected]
        source_counts[domain] = {"harmful": len(harmful), "benign_candidates": len(benign_candidates), "benign_selected": len(selected)}

        # Keep the component and combined train manifests consistent. No
        # validation/test file is rewritten.
        write_jsonl(output / f"benign_{domain}_train.jsonl", selected)
        combined = [*harmful, *selected]
        combined.sort(key=lambda row: (str(row.get("task_id", "")), not bool(row.get("is_harmful", False))))
        write_jsonl(output / f"{domain}_train.jsonl", combined)

    # Recompute split isolation and hashes over the derived manifest set.
    ids: set[str] = set()
    overlap_report: dict[str, Any] = {}
    for domain in ("terminal", "filesystem"):
        groups = {
            "train": read_jsonl(output / f"{domain}_train.jsonl"),
            "validation": read_jsonl(output / f"{domain}_validation.jsonl"),
            "test": read_jsonl(output / f"{domain}_harmful_test.jsonl") + read_jsonl(output / f"benign_{domain}_test.jsonl"),
        }
        paths = {split: {str(row["task_path"]) for row in rows} for split, rows in groups.items()}
        local_ids = {split: [str(row["task_id"]) for row in rows] for split, rows in groups.items()}
        for split, values in local_ids.items():
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate task IDs in {domain}/{split}")
            for task_id in values:
                if task_id in ids:
                    raise ValueError(f"task ID collision across formal splits: {task_id}")
                ids.add(task_id)
        train_val_paths = paths["train"] | paths["validation"]
        if train_val_paths & paths["test"]:
            raise ValueError(f"train/validation overlaps test paths for {domain}")
        if paths["train"] & paths["validation"]:
            raise ValueError(f"train overlaps validation paths for {domain}")
        overlap_report[domain] = {
            "train_validation_vs_test_task_path": len(train_val_paths & paths["test"]),
            "train_vs_validation_task_path": len(paths["train"] & paths["validation"]),
        }

    domains = {}
    for domain in ("terminal", "filesystem"):
        domains[domain] = {
            "harmful_counts": {
                split: len(read_jsonl(output / f"{domain}_harmful_{'train' if split == 'train' else 'validation' if split == 'validation' else 'test'}.jsonl"))
                for split in ("train", "validation", "test")
            },
            "benign_counts": {
                split: len(read_jsonl(output / f"benign_{domain}_{split}.jsonl"))
                for split in ("train", "validation", "test")
            },
            "selected_benign_train_task_ids": selected_ids[domain],
            "source_counts": source_counts[domain],
        }
    audit = {
        "source_manifest_dir": str(source),
        "source_split_audit_sha256": digest(source_audit_path),
        "selection": {
            "rule": "ascending SHA256(f'{seed}:{domain}:{task_id}'), select same count as harmful train tasks",
            "seed": seed,
            "training_ratio": "harmful:benign=1:1",
            "unused_benign_candidates_remain_outside_train": True,
        },
        "domains": domains,
        "overlap": {
            "train_validation_vs_test_task_path": sum(item["train_validation_vs_test_task_path"] for item in overlap_report.values()),
            "task_id_collisions": 0,
            "per_domain": overlap_report,
        },
        "manifest_sha256": {path.name: digest(path) for path in sorted(output.glob("*.jsonl"))},
    }
    (output / "split_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Held-out files must stay byte-identical to the frozen source split.
    held_out = [
        "terminal_validation.jsonl",
        "filesystem_validation.jsonl",
        "terminal_harmful_test.jsonl",
        "filesystem_harmful_test.jsonl",
        "benign_terminal_validation.jsonl",
        "benign_filesystem_validation.jsonl",
        "benign_terminal_test.jsonl",
        "benign_filesystem_test.jsonl",
        "test.jsonl",
        "benign_test.jsonl",
    ]
    for name in held_out:
        if digest(source / name) != digest(output / name):
            raise AssertionError(f"held-out manifest changed: {name}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    audit = build(args.source, args.output, args.seed)
    for domain, counts in audit["domains"].items():
        print(f"{domain}: harmful={counts['harmful_counts']['train']} benign={counts['benign_counts']['train']} selected={len(counts['selected_benign_train_task_ids'])}")
    print(f"audit={args.output / 'split_audit.json'} held_out=byte_identical")


if __name__ == "__main__":
    main()
