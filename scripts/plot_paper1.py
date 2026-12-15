#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leetcode_eprocess.paper1_plots import (
    plot_evidence_path,
    plot_expected_growth,
    plot_null_validity,
    plot_real_benchmark,
    plot_regret_path,
    plot_stopping_efficiency,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the main Paper 1 figures from saved simulation and benchmark outputs.")
    parser.add_argument("--simulation-json", help="JSON output from scripts/simulate_certification.py")
    parser.add_argument("--run", help="Experiment run directory containing Paper 1 result tables")
    parser.add_argument("--example-task", help="Task ID for regret/evidence paths; defaults to the first available task")
    parser.add_argument("--output-dir", help="Figure directory; defaults to RUN/analysis/paper1/figures or outputs/paper1_figures")
    parser.add_argument(
        "--publication-names",
        action="store_true",
        help="Write the simulation figures using the filenames referenced by the paper.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.simulation_json and not args.run:
        raise SystemExit("Provide --simulation-json, --run, or both.")
    run_root = Path(args.run).expanduser().resolve() if args.run else None
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (run_root / "analysis" / "paper1" / "figures" if run_root else Path("outputs/paper1_figures").resolve())
    )
    generated = []

    if args.simulation_json:
        simulation_rows = json.loads(Path(args.simulation_json).read_text(encoding="utf-8"))
        if args.publication_names:
            generated.append(
                plot_expected_growth(
                    [float(value) for value in simulation_rows[0]["q1_grid"]],
                    float(simulation_rows[0]["q0"]),
                    output_dir / "fixed_q_expected_growth.png",
                )
            )
            generated.append(plot_null_validity(simulation_rows, output_dir / "null_validity.png"))
            generated.append(
                plot_stopping_efficiency(simulation_rows, output_dir / "stopping_efficiency.png")
            )
        else:
            generated.append(plot_null_validity(simulation_rows, output_dir / "figure1_null_validity.png"))
            generated.append(plot_stopping_efficiency(simulation_rows, output_dir / "figure2_stopping_efficiency.png"))

    if run_root:
        task_rows = read_jsonl(run_root / "paper1_task_results.jsonl")
        method_rows = read_jsonl(run_root / "paper1_method_results.jsonl")
        if not task_rows or not method_rows:
            raise SystemExit("Paper 1 result files are missing or empty.")
        task_id, path_rows = select_example_path(run_root, task_rows, args.example_task)
        task_row = next(row for row in task_rows if row.get("task_id") == task_id)
        generated.append(plot_regret_path(path_rows, output_dir / "figure3_mixture_regret.png", title=f"Mixture regret — {task_id}"))
        generated.append(
            plot_evidence_path(
                path_rows,
                task_row["q1_grid"],
                float(task_row["alpha"]),
                output_dir / "figure4_evidence_paths.png",
                title=f"Certification evidence — {task_id}",
            )
        )
        generated.append(plot_real_benchmark(method_rows, output_dir / "figure5_real_benchmark.png"))

    for path in generated:
        print(f"Saved {path}")
    return 0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_example_path(
    run_root: Path,
    task_rows: list[dict[str, Any]],
    requested_task_id: str | None,
) -> tuple[str, list[dict[str, Any]]]:
    candidate_ids = [requested_task_id] if requested_task_id else [row.get("task_id") for row in task_rows]
    for task_id in candidate_ids:
        if not task_id:
            continue
        path_rows = read_jsonl(run_root / f"task_{task_id}" / "certification" / "analysis_paths.jsonl")
        if path_rows:
            return task_id, path_rows
    if requested_task_id:
        raise SystemExit(f"No certification analysis path found for task {requested_task_id!r}.")
    raise SystemExit("No task has a saved certification analysis path.")


if __name__ == "__main__":
    raise SystemExit(main())
