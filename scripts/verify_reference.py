#!/usr/bin/env python3
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from leetcode_eprocess.config import load_config
from leetcode_eprocess.dataset import list_task_ids, load_cases, load_problem
from leetcode_eprocess.evaluator import CandidateEvaluator
from leetcode_eprocess.runner import PythonCaseRunner
from leetcode_eprocess.types import AttemptRecord

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Verify saved reference completions against local assertion cases.')
    p.add_argument('--config', default='configs/gpt5_nano.yaml')
    p.add_argument('--difficulty', choices=['Medium', 'Hard'])
    p.add_argument('--limit', type=int)
    p.add_argument('--sample-size', type=int, default=999999)
    return p.parse_args()

def main() -> int:
    args = parse_args(); cfg = load_config(args.config)
    task_ids = list_task_ids(cfg['paths']['data_root'], difficulty=args.difficulty)
    if args.limit: task_ids = task_ids[:args.limit]
    evaluator = CandidateEvaluator(PythonCaseRunner(cfg['paths']['temp_root'], timeout_sec=cfg['execution']['timeout_sec']))
    failures = []
    for task_id in task_ids:
        problem = load_problem(cfg['paths']['data_root'], task_id); cases = load_cases(cfg['paths']['data_root'], task_id)
        result = evaluator.evaluate_attempt(attempt=AttemptRecord('reference_001', task_id, 'reference', problem.reference_solution_path), problem=problem, cases=cases, sample_size=args.sample_size, seed=0)
        print(f'{task_id}: {result.success_cases}/{result.total_cases}')
        if result.failure_cases:
            failures.append((task_id, result.failure_cases, result.feedback_summary.text_summary if result.feedback_summary else ''))
    if failures:
        print('Failures:')
        for failure in failures[:20]: print(failure)
        return 1
    print(f'Verified {len(task_ids)} reference solution(s).')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())

