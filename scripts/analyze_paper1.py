#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leetcode_eprocess.paper1_analysis import summarize_method_results, summarize_task_results


METHOD_SUMMARY_COLUMNS = [
    "difficulty",
    "method",
    "q1",
    "weight",
    "task_count",
    "completed_task_count",
    "decision_count",
    "certification_count",
    "certification_rate",
    "noncertification_rate",
    "crossing_count",
    "mean_crossing_time_certified",
    "median_crossing_time_certified",
    "mean_task_audit_fail_rate",
    "pooled_audit_failures",
    "pooled_audit_total",
    "pooled_audit_fail_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Paper 1 task- and method-level experiment outputs.")
    parser.add_argument("run", help="Run directory containing paper1_task_results.jsonl and paper1_method_results.jsonl")
    parser.add_argument("--output-dir", help="Output directory; defaults to RUN/analysis/paper1")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_root = Path(args.run).expanduser().resolve()
    if run_root.name == "procedure_summary.json":
        run_root = run_root.parent
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else run_root / "analysis" / "paper1"
    task_rows = read_jsonl(run_root / "paper1_task_results.jsonl")
    method_rows = read_jsonl(run_root / "paper1_method_results.jsonl")
    if not task_rows or not method_rows:
        raise SystemExit("Paper 1 result files are missing or empty; run the experiment result writer first.")

    task_summary = summarize_task_results(task_rows)
    method_summary = summarize_method_results(method_rows)
    combined = {
        "run_root": str(run_root),
        "task_summary": task_summary,
        "method_summary": method_summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "paper1_analysis_summary.json", combined)
    write_jsonl(output_dir / "paper1_method_summary.jsonl", method_summary)
    write_csv(output_dir / "paper1_method_summary.csv", method_summary, METHOD_SUMMARY_COLUMNS)
    print_summary(task_summary, method_summary)
    print(f"Saved Paper 1 analysis to {output_dir}")
    return 0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in columns} for row in rows)


def print_summary(task_summary: dict[str, Any], method_summary: list[dict[str, Any]]) -> None:
    overall = task_summary["overall"]
    print(
        "Mixture overall: "
        f"certification_rate={format_rate(overall['mixture_certification_rate'])}, "
        f"median_tau={overall['median_mixture_crossing_time_certified']}, "
        f"max_regret={overall['maximum_log_regret']}, "
        f"regret_violations={overall['regret_violation_count']}, "
        f"audit_fail_rate={format_rate(overall['pooled_audit_fail_rate'])}"
    )
    for row in method_summary:
        if row["difficulty"] != "all":
            continue
        label = row["method"] if row["q1"] is None else f"{row['method']}(q1={row['q1']})"
        print(
            f"  {label}: certification_rate={format_rate(row['certification_rate'])}, "
            f"median_tau={row['median_crossing_time_certified']}, "
            f"noncertification_rate={format_rate(row['noncertification_rate'])}"
        )


def format_rate(value: float | None) -> str:
    return "NA" if value is None else f"{value:.3f}"


if __name__ == "__main__":
    raise SystemExit(main())
