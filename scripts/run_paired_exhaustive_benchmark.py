#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leetcode_eprocess.config import load_config
from leetcode_eprocess.paired_benchmark import (
    resolve_protocol_paths,
    run_paired_exhaustive_benchmark,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exhaustively evaluate frozen one-shot and repaired candidates, then replay a paired "
            "prespecified certification sequence without making model API calls."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/paper1_gpt5_nano_paired_exhaustive.yaml",
    )
    parser.add_argument("--workers", type=int, help="Override execution.workers")
    parser.add_argument(
        "--task",
        action="append",
        dest="tasks",
        help="Limit to a task ID for a smoke run; repeat as needed",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    source_roots, output_root = resolve_protocol_paths(config)
    summary = run_paired_exhaustive_benchmark(
        config=config,
        source_roots=source_roots,
        output_root=output_root,
        workers=args.workers,
        task_ids=set(args.tasks) if args.tasks else None,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
