#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leetcode_eprocess.config import load_config
from leetcode_eprocess.legacy_import import import_legacy_paper1_runs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert legacy full fixed-sample grading paths into Paper 1 mixture outputs without API calls or program execution.",
    )
    parser.add_argument("--source-run", action="append", required=True, help="Legacy run directory; repeat to combine runs")
    parser.add_argument("--output-run", required=True, help="New derived run directory; must not already exist")
    parser.add_argument("--config", default="configs/paper1_gpt5_nano_pilot.yaml")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = import_legacy_paper1_runs(
        source_roots=args.source_run,
        output_root=args.output_run,
        config=load_config(args.config),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
