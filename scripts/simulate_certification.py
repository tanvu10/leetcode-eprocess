#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leetcode_eprocess.config import load_config
from leetcode_eprocess.simulation import DEFAULT_FAILURE_PROBABILITIES, simulate_certification_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate the planned binomial certification e-process without model API calls.",
    )
    parser.add_argument("--config", default="configs/gpt5_nano.yaml")
    parser.add_argument("--trials", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=3)
    parser.add_argument(
        "--p-grid",
        default=",".join(f"{value:g}" for value in DEFAULT_FAILURE_PROBABILITIES),
        help="Comma-separated failure probabilities, e.g. 0,.05,.1,.2,.3,.4,.6",
    )
    parser.add_argument("--json", help="Optional path to write JSON rows.")
    parser.add_argument("--csv", help="Optional path to write CSV rows.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    p_grid = [float(item) for item in args.p_grid.split(",") if item.strip()]
    if not p_grid:
        raise ValueError("--p-grid must contain at least one failure probability")
    seed = args.seed if args.seed is not None else int(cfg["sampling"]["split_seed"])
    batch_size = int(cfg["sampling"]["certification_case_sample_size"])
    q0 = float(cfg["evalues"]["q0"])
    q1_grid = [float(value) for value in cfg["evalues"]["q1_grid"]]
    mixture_weights = [float(value) for value in cfg["evalues"]["mixture_weights"]]
    alpha = float(cfg["evalues"]["alpha"])

    rows = simulate_certification_grid(
        failure_probabilities=p_grid,
        trials=args.trials,
        seed=seed,
        batch_size=batch_size,
        max_batches=args.max_batches,
        q0=q0,
        q1_grid=q1_grid,
        mixture_weights=mixture_weights,
        alpha=alpha,
    )

    print_table(
        rows,
        batch_size=batch_size,
        max_batches=args.max_batches,
        q0=q0,
        q1_grid=q1_grid,
        mixture_weights=mixture_weights,
        alpha=alpha,
    )

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nWrote JSON: {path}")
    if args.csv:
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote CSV: {path}")

    failed_alpha = [row for row in rows if not row["passes_alpha_check"]]
    if failed_alpha:
        print("\nCalibration check failed for p >= q0.")
        return 1
    print("\nCalibration check passed for simulated p >= q0.")
    return 0


def print_table(
    rows: list[dict],
    *,
    batch_size: int,
    max_batches: int,
    q0: float,
    q1_grid: list[float],
    mixture_weights: list[float],
    alpha: float,
) -> None:
    stop_columns = [f"prob_stop_after_{batch_size * index}_draws" for index in range(1, max_batches + 1)]
    print(
        f"Certification simulation: batch_size={batch_size}, max_batches={max_batches}, "
        f"q0={q0:g}, q1_grid={q1_grid}, weights={mixture_weights}, alpha={alpha:g}"
    )
    header = [
        "p_fail",
        "mix_cert_prob",
        "fixed_cert_probs",
        "mix_se",
        "mean_tau_mix",
        "mean_tau_best_grid",
        "mean_tau_cont_oracle",
        *stop_columns,
        "alpha_ok",
    ]
    print("\t".join(header))
    for row in rows:
        values = [
            f"{row['p_fail']:.2f}",
            f"{row['certification_probability_mix']:.4f}",
            "[" + ",".join(f"{value:.4f}" for value in row["certification_probability_by_q1"]) + "]",
            f"{row['certification_probability_mix_se']:.4f}",
            f"{row['mean_tau_mix']:.2f}",
            f"{row['mean_tau_best_grid']:.2f}",
            (
                f"{row['mean_tau_continuous_oracle']:.2f}"
                if row["mean_tau_continuous_oracle"] is not None
                else "NA"
            ),
            *[f"{row[column]:.4f}" for column in stop_columns],
            str(row["passes_alpha_check"]),
        ]
        print("\t".join(values))


if __name__ == "__main__":
    raise SystemExit(main())
