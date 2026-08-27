#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser(description='Print a compact summary from a procedure_summary.json file.'); p.add_argument('summary'); args = p.parse_args()
    summary = json.loads(Path(args.summary).read_text(encoding='utf-8'))
    tasks = summary.get('tasks', [])
    print(f'tasks: {len(tasks)}')
    for task in tasks:
        cert = task.get('certification') or {}; search = task.get('search') or {}
        print({'task_id': task.get('task_id'), 'difficulty': task.get('difficulty'), 'search_best_z_fail': search.get('best_z_fail'), 'search_stop': search.get('stop_reason'), 'cert_best_z_fail': cert.get('best_z_fail'), 'cert_stop': cert.get('stop_reason')})
    return 0
if __name__ == '__main__':
    raise SystemExit(main())

