#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datasets import load_dataset

from leetcode_eprocess.dataset import is_simple_single_function_row, write_problem_from_row
from leetcode_eprocess.jsonio import write_json

DATASET_SOURCE = "newfacade/LeetCodeDataset"
DATASET_URL = "https://huggingface.co/datasets/newfacade/LeetCodeDataset"
PRIMARY_DIFFICULTIES = ("Medium", "Hard")
DIFFICULTY_ORDER = {difficulty: index for index, difficulty in enumerate(PRIMARY_DIFFICULTIES)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the local LeetCodeDataset benchmark.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--all-eligible",
        action="store_true",
        help="Use every eligible Medium/Hard task from the source test split; no train fallback.",
    )
    parser.add_argument(
        "--all-source-splits",
        action="store_true",
        help="With --all-eligible, use both source train and test splits instead of test only.",
    )
    parser.add_argument("--count-medium", type=int, default=80)
    parser.add_argument("--count-hard", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument(
        "--min-cases",
        type=int,
        default=None,
        help="Minimum extracted assertion cases. Defaults to 60 with --all-eligible, otherwise 20.",
    )
    parser.add_argument("--include-helper-structures", action="store_true")
    return parser.parse_args()


def resolved_min_cases(args: argparse.Namespace) -> int:
    if args.min_cases is not None:
        return args.min_cases
    return 60 if args.all_eligible else 20


def scan_split(
    split: str,
    difficulties: set[str],
    *,
    min_cases: int,
    include_helper_structures: bool,
    stop_after_eligible: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eligible = []
    exclusions = []
    eligible_counts = Counter()
    for raw in load_dataset(DATASET_SOURCE, split=split):
        row = dict(raw)
        difficulty = str(row.get("difficulty") or "")
        if difficulty not in difficulties:
            continue
        if stop_after_eligible and eligible_counts[difficulty] >= stop_after_eligible.get(difficulty, 10**9):
            if all(eligible_counts[d] >= stop_after_eligible.get(d, 10**9) for d in difficulties):
                break
            continue
        ok, reason, case_count = is_simple_single_function_row(
            row,
            min_cases=min_cases,
            exclude_helper_structures=not include_helper_structures,
        )
        row["_source_split"] = split
        row["_case_count"] = case_count
        row["_eligibility_reason"] = reason
        if ok:
            eligible_counts[difficulty] += 1
            eligible.append(row)
        else:
            exclusions.append(row_manifest_entry(row, source_split=split, case_count=case_count, reason=reason))
    return eligible, exclusions


def select_all_eligible(args: argparse.Namespace, *, min_cases: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    source_splits = ["train", "test"] if args.all_source_splits else ["test"]
    selected = []
    exclusions = []
    seen_task_ids = set()
    duplicate_exclusions = []
    for split in source_splits:
        split_selected, split_exclusions = scan_split(
            split,
            set(PRIMARY_DIFFICULTIES),
            min_cases=min_cases,
            include_helper_structures=args.include_helper_structures,
        )
        exclusions.extend(split_exclusions)
        for row in split_selected:
            task_id = row["task_id"]
            if task_id in seen_task_ids:
                duplicate_exclusions.append(
                    row_manifest_entry(
                        row,
                        source_split=split,
                        case_count=row["_case_count"],
                        reason="duplicate_task_id",
                    )
                )
                continue
            seen_task_ids.add(task_id)
            selected.append(row)
    exclusions.extend(duplicate_exclusions)
    selected.sort(key=selection_sort_key)
    mode = "all_eligible_all_source_splits" if args.all_source_splits else "all_eligible_test"
    source_description = "source train and test splits" if args.all_source_splits else "source test split"
    selection = {
        "mode": mode,
        "description": f"All eligible Medium/Hard tasks from the {source_description}.",
        "difficulties": list(PRIMARY_DIFFICULTIES),
        "source_splits": source_splits,
        "uses_train_fallback": False,
        "uses_train_as_primary_source": args.all_source_splits,
        "count_targets": None,
    }
    return selected, exclusions, selection


def select_sampled_with_train_fallback(args: argparse.Namespace, *, min_cases: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(args.seed)
    targets = {"Medium": args.count_medium, "Hard": args.count_hard}

    test_rows, exclusions = scan_split(
        "test",
        set(targets),
        min_cases=min_cases,
        include_helper_structures=args.include_helper_structures,
    )
    for row in test_rows:
        row["_rand"] = rng.random()

    selected = []
    for difficulty, target in targets.items():
        bucket = [row for row in test_rows if row["difficulty"] == difficulty]
        bucket.sort(key=lambda row: row["_rand"])
        selected.extend(bucket[:target])

    have = Counter(row["difficulty"] for row in selected)
    shortfalls = {difficulty: targets[difficulty] - have[difficulty] for difficulty in targets if have[difficulty] < targets[difficulty]}
    train_rows = []
    if shortfalls:
        stop_after = {difficulty: max(need * 3, need + 5) for difficulty, need in shortfalls.items()}
        train_rows, train_exclusions = scan_split(
            "train",
            set(shortfalls),
            min_cases=min_cases,
            include_helper_structures=args.include_helper_structures,
            stop_after_eligible=stop_after,
        )
        exclusions.extend(train_exclusions)
        for row in train_rows:
            row["_rand"] = rng.random()
        for difficulty, need in shortfalls.items():
            bucket = [row for row in train_rows if row["difficulty"] == difficulty]
            bucket.sort(key=lambda row: row["_rand"])
            if len(bucket) < need:
                raise RuntimeError(f"Only found {len(bucket)} train fallback {difficulty} tasks; need {need}")
            selected.extend(bucket[:need])

    selected_ids = {row["task_id"] for row in selected}
    for row in test_rows + train_rows:
        if row["task_id"] not in selected_ids:
            exclusions.append(
                row_manifest_entry(
                    row,
                    source_split=row["_source_split"],
                    case_count=row["_case_count"],
                    reason="eligible_not_sampled",
                )
            )

    selected.sort(key=selection_sort_key)
    selection = {
        "mode": "stratified_random_sample",
        "description": "Randomly sample Medium/Hard tasks from test split and use train fallback only for shortfalls.",
        "difficulties": list(PRIMARY_DIFFICULTIES),
        "source_splits": ["test", "train_fallback_if_needed"],
        "uses_train_fallback": bool(shortfalls),
        "count_targets": targets,
        "shortfalls_filled_from_train": shortfalls,
    }
    return selected, exclusions, selection


def row_manifest_entry(
    row: dict[str, Any],
    *,
    source_split: str,
    case_count: int,
    reason: str,
) -> dict[str, Any]:
    return {
        "task_id": str(row.get("task_id") or ""),
        "question_id": int(row["question_id"]) if row.get("question_id") is not None else None,
        "difficulty": str(row.get("difficulty") or ""),
        "tags": list(row.get("tags") or []),
        "case_count": case_count,
        "source_split": source_split,
        "estimated_date": str(row.get("estimated_date")) if row.get("estimated_date") is not None else None,
        "reason": reason,
    }


def write_selected_tasks(selected: list[dict[str, Any]], data_root: Path) -> list[dict[str, Any]]:
    task_entries = []
    for row in selected:
        problem = write_problem_from_row(row, source_split=row["_source_split"], data_root=data_root)
        task_entries.append(
            {
                "task_id": problem["task_id"],
                "question_id": problem["question_id"],
                "difficulty": problem["difficulty"],
                "tags": problem["tags"],
                "case_count": problem["case_count"],
                "source_split": problem["source_split"],
                "estimated_date": problem["estimated_date"],
                "inclusion_reason": "eligible",
            }
        )
    return task_entries


def build_manifest(
    *,
    args: argparse.Namespace,
    min_cases: int,
    task_entries: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
    selection: dict[str, Any],
) -> dict[str, Any]:
    return {
        "dataset_source": DATASET_SOURCE,
        "source_url": DATASET_URL,
        "license": "apache-2.0",
        "selection_seed": args.seed,
        "selection": selection,
        "min_cases": min_cases,
        "include_helper_structures": args.include_helper_structures,
        "task_count": len(task_entries),
        "difficulty_counts": dict(Counter(task["difficulty"] for task in task_entries)),
        "source_split_counts": dict(Counter(task["source_split"] for task in task_entries)),
        "exclusion_counts": nested_exclusion_counts(exclusions),
        "tasks": task_entries,
        "exclusions": sorted(exclusions, key=lambda row: (row["source_split"], difficulty_rank(row["difficulty"]), row["reason"], row["question_id"] or 0)),
    }


def selection_sort_key(row: dict[str, Any]) -> tuple[int, int]:
    return difficulty_rank(row["difficulty"]), int(row["question_id"])


def difficulty_rank(difficulty: str) -> int:
    return DIFFICULTY_ORDER.get(difficulty, len(DIFFICULTY_ORDER))


def nested_exclusion_counts(exclusions: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for row in exclusions:
        key = f"{row.get('source_split')}:{row.get('difficulty')}"
        counts[key][row.get("reason") or "unknown"] += 1
    return {key: dict(value) for key, value in sorted(counts.items())}


def main() -> int:
    args = parse_args()
    min_cases = resolved_min_cases(args)
    data_root = Path(args.data_root).expanduser().resolve()
    data_root.mkdir(parents=True, exist_ok=True)

    if args.all_eligible:
        selected, exclusions, selection = select_all_eligible(args, min_cases=min_cases)
    else:
        selected, exclusions, selection = select_sampled_with_train_fallback(args, min_cases=min_cases)

    task_entries = write_selected_tasks(selected, data_root)
    manifest = build_manifest(
        args=args,
        min_cases=min_cases,
        task_entries=task_entries,
        exclusions=exclusions,
        selection=selection,
    )
    write_json(data_root / "manifest.json", manifest)
    print(
        {
            "data_root": str(data_root),
            "selection_mode": selection["mode"],
            "task_count": len(task_entries),
            "difficulty_counts": manifest["difficulty_counts"],
            "source_split_counts": manifest["source_split_counts"],
            "exclusion_count": len(exclusions),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
