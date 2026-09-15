#!/usr/bin/env python3
from __future__ import annotations
import argparse, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from leetcode_eprocess.config import load_config
from leetcode_eprocess.dataset import list_task_ids, load_manifest
from leetcode_eprocess.procedure import run_tasks

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Run LeetCode LLM search -> best candidate -> certification with e-process logging.')
    p.add_argument('--config', default='configs/gpt5_nano.yaml')
    p.add_argument('--task-id', action='append', default=[])
    p.add_argument('--difficulty', choices=['Medium', 'Hard'])
    p.add_argument('--source-split', choices=['test', 'train'], help='Optionally run only tasks from the original dataset split.')
    p.add_argument('--sample-task-seed', type=int, help='Shuffle selected tasks with this seed before applying --limit.')
    p.add_argument('--limit', type=int)
    p.add_argument('--provider', choices=['openai', 'reference'])
    p.add_argument('--run-label')
    p.add_argument('--certification-rounds', type=int, default=3)
    p.add_argument('--skip-certification', action='store_true')
    p.add_argument('--overwrite-splits', action='store_true')
    p.add_argument('--resume', action='store_true', help='Reuse an existing run folder and skip tasks already present in procedure_summary.json.')
    p.add_argument('--stop-on-error', action='store_true', help='Stop the whole run when one task fails. Default records the error and continues.')
    return p.parse_args()

def main() -> int:
    args = parse_args(); cfg = load_config(args.config)
    task_ids = args.task_id or list_task_ids(cfg['paths']['data_root'], difficulty=args.difficulty)
    if args.source_split:
        manifest = load_manifest(cfg['paths']['data_root'])
        allowed = {task['task_id'] for task in manifest['tasks'] if task.get('source_split') == args.source_split}
        task_ids = [task_id for task_id in task_ids if task_id in allowed]
    if args.sample_task_seed is not None:
        random.Random(args.sample_task_seed).shuffle(task_ids)
    if args.limit: task_ids = task_ids[:args.limit]
    if not task_ids: raise SystemExit('No tasks selected. Use --task-id, --difficulty, or --limit.')
    summary = run_tasks(config=cfg, task_ids=task_ids, run_label=args.run_label, provider_type=args.provider, certification_rounds=args.certification_rounds, skip_certification=args.skip_certification, overwrite_splits=args.overwrite_splits, continue_on_error=not args.stop_on_error, resume=args.resume)
    print(f"Saved procedure summary to {summary['procedure_root']}/procedure_summary.json")
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
