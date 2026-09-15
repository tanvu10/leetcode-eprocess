#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leetcode_eprocess.multiple_testing import read_result_rows, write_ebh_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply e-BH FDR filtering to Phase 7 task-arm-seed result rows.")
    parser.add_argument(
        "results",
        help="Run directory, task_arm_seed_results.jsonl, or task_arm_seed_results.csv.",
    )
    parser.add_argument("--alpha", type=float, default=0.10, help="FDR target for e-BH.")
    parser.add_argument("--arm", default="repair_eprocess", help="Arm to filter. Default: repair_eprocess.")
    parser.add_argument("--stem", default="eprocess_ebh", help="Output filename stem.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_path = resolve_results_path(args.results)
    rows = read_result_rows(results_path)
    _, summary = write_ebh_report(
        results_path.parent,
        rows,
        alpha=args.alpha,
        arm=args.arm,
        stem=args.stem,
    )
    print(f"Read: {results_path}")
    print(f"Wrote: {results_path.parent / f'{args.stem}_summary.json'}")
    print(
        "e-BH summary: "
        f"eligible={summary['eligible_e_values']}, "
        f"raw_nominal={summary['raw_nominal_certificates']}, "
        f"ebh_selected={summary['ebh_certificates']}"
    )
    return 0


def resolve_results_path(raw: str) -> Path:
    path = Path(raw).expanduser().resolve()
    if path.is_dir():
        jsonl_path = path / "task_arm_seed_results.jsonl"
        csv_path = path / "task_arm_seed_results.csv"
        if jsonl_path.exists():
            return jsonl_path
        if csv_path.exists():
            return csv_path
        raise SystemExit(f"No task_arm_seed_results.jsonl/csv found in {path}")
    return path


if __name__ == "__main__":
    raise SystemExit(main())
