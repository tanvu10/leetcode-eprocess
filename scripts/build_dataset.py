#!/usr/bin/env python3
from __future__ import annotations
import argparse, random, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from datasets import load_dataset
from leetcode_eprocess.dataset import is_simple_single_function_row, write_problem_from_row
from leetcode_eprocess.jsonio import write_json

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Build the local 80 medium / 80 hard LeetCodeDataset benchmark.')
    p.add_argument('--data-root', default='data')
    p.add_argument('--count-medium', type=int, default=80)
    p.add_argument('--count-hard', type=int, default=80)
    p.add_argument('--seed', type=int, default=20260712)
    p.add_argument('--min-cases', type=int, default=20)
    p.add_argument('--include-helper-structures', action='store_true')
    return p.parse_args()

def eligible_rows(split: str, difficulties: set[str], args, *, stop_after: dict[str, int] | None = None):
    counts = Counter()
    for raw in load_dataset('newfacade/LeetCodeDataset', split=split):
        row = dict(raw)
        difficulty = row.get('difficulty')
        if difficulty not in difficulties:
            continue
        if stop_after and counts[difficulty] >= stop_after.get(difficulty, 10**9):
            if all(counts[d] >= stop_after.get(d, 10**9) for d in difficulties):
                break
            continue
        ok, _, case_count = is_simple_single_function_row(row, min_cases=args.min_cases, exclude_helper_structures=not args.include_helper_structures)
        if not ok:
            continue
        row['_source_split'] = split
        row['_case_count'] = case_count
        counts[difficulty] += 1
        yield row

def main() -> int:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    targets = {'Medium': args.count_medium, 'Hard': args.count_hard}

    selected = []
    test_rows = list(eligible_rows('test', {'Medium', 'Hard'}, args))
    for row in test_rows:
        row['_rand'] = rng.random()
    for difficulty, target in targets.items():
        bucket = [r for r in test_rows if r['difficulty'] == difficulty]
        bucket.sort(key=lambda r: r['_rand'])
        selected.extend(bucket[:target])

    have = Counter(r['difficulty'] for r in selected)
    shortfalls = {d: targets[d] - have[d] for d in targets if have[d] < targets[d]}
    if shortfalls:
        train_rows = []
        # Read only enough eligible train rows to fill shortfalls with a small cushion.
        stop_after = {d: max(need * 3, need + 5) for d, need in shortfalls.items()}
        for row in eligible_rows('train', set(shortfalls), args, stop_after=stop_after):
            row['_rand'] = rng.random()
            train_rows.append(row)
        for difficulty, need in shortfalls.items():
            bucket = [r for r in train_rows if r['difficulty'] == difficulty]
            bucket.sort(key=lambda r: r['_rand'])
            if len(bucket) < need:
                raise RuntimeError(f'Only found {len(bucket)} train fallback {difficulty} tasks; need {need}')
            selected.extend(bucket[:need])

    selected.sort(key=lambda r: (r['difficulty'], int(r['question_id'])))
    task_entries = []
    for row in selected:
        problem = write_problem_from_row(row, source_split=row['_source_split'], data_root=data_root)
        task_entries.append({'task_id': problem['task_id'], 'question_id': problem['question_id'], 'difficulty': problem['difficulty'], 'tags': problem['tags'], 'case_count': problem['case_count'], 'source_split': problem['source_split'], 'estimated_date': problem['estimated_date']})
    manifest = {'dataset_source': 'newfacade/LeetCodeDataset', 'source_url': 'https://huggingface.co/datasets/newfacade/LeetCodeDataset', 'license': 'apache-2.0', 'selection_seed': args.seed, 'min_cases': args.min_cases, 'include_helper_structures': args.include_helper_structures, 'task_count': len(task_entries), 'difficulty_counts': dict(Counter(t['difficulty'] for t in task_entries)), 'source_split_counts': dict(Counter(t['source_split'] for t in task_entries)), 'tasks': task_entries}
    write_json(data_root / 'manifest.json', manifest)
    print({'data_root': str(data_root), 'task_count': len(task_entries), 'difficulty_counts': manifest['difficulty_counts'], 'source_split_counts': manifest['source_split_counts']})
    return 0
if __name__ == '__main__':
    raise SystemExit(main())

