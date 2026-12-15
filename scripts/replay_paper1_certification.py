#!/usr/bin/env python3
"""Bootstrap Paper 1 certification paths for every prespecified method.

For each frozen candidate, this script repeatedly samples case positions
uniformly with replacement from that candidate's finite certification pool.
The sampled positions are mapped to the pool's observed pass/fail outcomes.
Thus the implementation is a literal conditional bootstrap of test cases; it
makes no model API calls and executes no candidate code.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = (
    REPO_ROOT / "outputs" / "runs" / "paper1_gpt56_luna_medium_paired_exhaustive_v1"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "docs" / "analysis" / "paper1_benchmark_empirical_report" / "replay"
)
MPL_CONFIG_DIR = REPO_ROOT / "outputs" / "tmp" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(REPO_ROOT / "outputs" / "tmp"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


VERSIONS = ("one_shot", "repaired")
VERSION_LABELS = {"one_shot": "One-shot", "repaired": "Repaired"}


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    color: str
    marker: str
    linestyle: Any
    stochastic: bool = True


METHODS = (
    Method("fixed_q_0.02", r"Fixed $q=.02$", "#56B4E9", "o", (0, (1, 1))),
    Method("fixed_q_0.05", r"Fixed $q=.05$", "#0072B2", "s", (0, (6, 2))),
    Method("fixed_q_0.10", r"Fixed $q=.10$", "#E69F00", "^", "-."),
    Method("fixed_q_0.20", r"Fixed $q=.20$", "#D55E00", "D", (0, (5, 1, 1, 1))),
    Method("mixture", "Mixture", "#000000", "P", "-"),
    Method("fixed_sample", "Fixed sample", "#009E73", "X", "--"),
    Method("no_filter", "No filter", "#999999", "", ":", stochastic=False),
    Method("oracle", "Finite-pool oracle", "#CC79A7", "", "--", stochastic=False),
)
STOCHASTIC_METHODS = tuple(method for method in METHODS if method.stochastic)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Conditional case-resampling bootstrap for fixed-q, mixture, fixed-sample, "
            "no-filter, and oracle methods."
        )
    )
    parser.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--condition-label",
        help="Human-readable condition label used in plot titles and metadata.",
    )
    parser.add_argument(
        "--output-prefix",
        help="Filename prefix for generated figures; inferred from the run directory by default.",
    )
    parser.add_argument("--replays", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20_261_019)
    parser.add_argument("--chunk-size", type=int, default=64)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.replays < 1:
        raise SystemExit("--replays must be at least 1")
    if args.chunk_size < 1:
        raise SystemExit("--chunk-size must be at least 1")

    run_root = Path(args.run_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    condition_label = args.condition_label or run_root.name
    output_prefix = args.output_prefix or run_root.name.removeprefix("paper1_").removesuffix(
        "_paired_exhaustive_v1"
    )
    config = load_json(run_root / "config_snapshot.json")
    candidate_rows = load_csv(run_root / "candidate_results.csv")

    q0 = float(config["evalues"]["q0"])
    alpha = float(config["evalues"]["alpha"])
    q_grid = np.asarray(config["evalues"]["q1_grid"], dtype=float)
    weights = np.asarray(config["evalues"]["mixture_weights"], dtype=float)
    max_draws = int(config["certification"]["max_draws"])
    validate_design(q0, alpha, q_grid, weights, max_draws)
    cutoff = fixed_sample_cutoff(max_draws, q0, alpha)

    summary_rows: list[dict[str, Any]] = []
    replication_rows: list[dict[str, Any]] = []
    candidate_probability_rows: list[dict[str, Any]] = []
    plotting_data: dict[str, dict[str, Any]] = {}

    for version_index, version in enumerate(VERSIONS):
        rows = [row for row in candidate_rows if row["candidate_version"] == version]
        if not rows:
            raise SystemExit(f"No candidate rows found for {version}")
        result = replay_version(
            rows,
            replays=args.replays,
            seed=args.seed + version_index,
            chunk_size=args.chunk_size,
            q0=q0,
            alpha=alpha,
            q_grid=q_grid,
            weights=weights,
            max_draws=max_draws,
            fixed_cutoff=cutoff,
        )
        plotting_data[version] = result
        summary_rows.extend(summarize_version(version, result, max_draws=max_draws))
        replication_rows.extend(replication_output_rows(version, result, max_draws=max_draws))
        candidate_probability_rows.extend(candidate_output_rows(version, rows, result))

    write_csv(output_dir / "replay_summary.csv", summary_rows)
    write_csv(output_dir / "replay_replication_metrics.csv", replication_rows)
    write_csv(output_dir / "replay_candidate_probabilities.csv", candidate_probability_rows)
    metadata = {
        "analysis": "conditional_case_resampling_bootstrap",
        "condition_label": condition_label,
        "output_prefix": output_prefix,
        "run_root": relative_display(run_root),
        "source_candidate_table": relative_display(run_root / "candidate_results.csv"),
        "replays_per_candidate": args.replays,
        "seed": args.seed,
        "q0": q0,
        "alpha": alpha,
        "q1_grid": q_grid.tolist(),
        "mixture_weights": weights.tolist(),
        "max_draws": max_draws,
        "fixed_sample_failure_cutoff": cutoff,
        "candidate_versions": {
            version: len(plotting_data[version]["p_fail"]) for version in VERSIONS
        },
        "methods": [method.key for method in METHODS],
        "notes": [
            "Candidates and exact certification-pool failure fractions are frozen.",
            "Each path is generated by sampling case positions uniformly with replacement from the candidate's fixed certification pool.",
            "The sampled positions are mapped to the pool's observed pass/fail outcomes using the exact pool counts.",
            "No model API calls or candidate-code executions are performed.",
            "No-filter and finite-pool oracle are deterministic reference rules.",
            "The bootstrap measures certification-path variability, not model-generation variability.",
        ],
    }
    (output_dir / "replay_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    generated = []
    generated.extend(
        plot_certification_curves(
            plotting_data,
            q0,
            alpha,
            output_dir,
            condition_label=condition_label,
            output_prefix=output_prefix,
        )
    )
    generated.extend(
        plot_method_frontier(
            summary_rows,
            output_dir,
            condition_label=condition_label,
            output_prefix=output_prefix,
        )
    )
    print_summary(summary_rows, args.replays, cutoff, condition_label=condition_label)
    for path in generated:
        print(f"Saved {relative_display(path)}")
    print(f"Saved {relative_display(output_dir / 'replay_summary.csv')}")
    print(f"Saved {relative_display(output_dir / 'replay_replication_metrics.csv')}")
    print(f"Saved {relative_display(output_dir / 'replay_candidate_probabilities.csv')}")
    print(f"Saved {relative_display(output_dir / 'replay_metadata.json')}")
    return 0


def replay_version(
    rows: list[dict[str, str]],
    *,
    replays: int,
    seed: int,
    chunk_size: int,
    q0: float,
    alpha: float,
    q_grid: np.ndarray,
    weights: np.ndarray,
    max_draws: int,
    fixed_cutoff: int,
) -> dict[str, Any]:
    candidate_count = len(rows)
    certification_totals = np.asarray(
        [int(row["certification_total"]) for row in rows], dtype=np.int64
    )
    certification_failures = np.asarray(
        [int(row["certification_failures"]) for row in rows], dtype=np.int64
    )
    if np.any(certification_totals <= 0):
        raise ValueError("every certification pool must contain at least one case")
    if np.any(certification_failures < 0) or np.any(
        certification_failures > certification_totals
    ):
        raise ValueError("certification failure counts must be between zero and pool size")
    p_fail = certification_failures / certification_totals
    reported_p_fail = np.asarray(
        [float(row["certification_fail_rate"]) for row in rows], dtype=float
    )
    if not np.allclose(p_fail, reported_p_fail, rtol=0.0, atol=1e-12):
        raise ValueError("reported certification failure rates disagree with exact pool counts")
    oracle_good = p_fail < q0
    audit_failures = np.asarray([int(row["audit_failures"]) for row in rows], dtype=float)
    audit_totals = np.asarray([int(row["audit_total"]) for row in rows], dtype=float)
    method_keys = [method.key for method in STOCHASTIC_METHODS]

    selected_by_replay = {key: np.zeros(replays, dtype=np.int64) for key in method_keys}
    good_by_replay = {key: np.zeros(replays, dtype=np.int64) for key in method_keys}
    null_by_replay = {key: np.zeros(replays, dtype=np.int64) for key in method_keys}
    draws_by_replay = {key: np.zeros(replays, dtype=np.int64) for key in method_keys}
    audit_fail_by_replay = {key: np.zeros(replays, dtype=float) for key in method_keys}
    audit_total_by_replay = {key: np.zeros(replays, dtype=float) for key in method_keys}
    candidate_selection_probability = {
        key: np.zeros(candidate_count, dtype=float) for key in method_keys
    }
    candidate_mean_draws = {key: np.zeros(candidate_count, dtype=float) for key in method_keys}

    rng = np.random.default_rng(seed)
    log_threshold = math.log(1.0 / alpha)
    log_weights = np.log(weights)
    log_failure = np.log(q_grid / q0)
    log_pass = np.log((1.0 - q_grid) / (1.0 - q0))

    for start in range(0, candidate_count, chunk_size):
        stop = min(start + chunk_size, candidate_count)
        failures = bootstrap_failure_paths(
            rng,
            certification_totals[start:stop],
            certification_failures[start:stop],
            replays=replays,
            max_draws=max_draws,
        )
        component_log = np.zeros((stop - start, replays, len(q_grid)), dtype=float)
        component_crossing = np.zeros(
            (stop - start, replays, len(q_grid)), dtype=np.uint8
        )
        mixture_crossing = np.zeros((stop - start, replays), dtype=np.uint8)

        for draw_index in range(1, max_draws + 1):
            failure = failures[:, :, draw_index - 1]
            component_log += np.where(
                failure[:, :, None], log_failure[None, None, :], log_pass[None, None, :]
            )
            newly_crossed = (component_crossing == 0) & (component_log >= log_threshold)
            component_crossing[newly_crossed] = draw_index
            shifted = component_log + log_weights[None, None, :]
            maximum = np.max(shifted, axis=2)
            mixture_log = maximum + np.log(
                np.exp(shifted - maximum[:, :, None]).sum(axis=2)
            )
            mixture_new = (mixture_crossing == 0) & (mixture_log >= log_threshold)
            mixture_crossing[mixture_new] = draw_index

        selection_by_method: dict[str, np.ndarray] = {}
        crossing_by_method: dict[str, np.ndarray] = {}
        for index, q_value in enumerate(q_grid):
            key = f"fixed_q_{q_value:.2f}"
            crossing = component_crossing[:, :, index]
            selection_by_method[key] = crossing > 0
            crossing_by_method[key] = crossing
        selection_by_method["mixture"] = mixture_crossing > 0
        crossing_by_method["mixture"] = mixture_crossing
        fixed_selected = failures.sum(axis=2) <= fixed_cutoff
        selection_by_method["fixed_sample"] = fixed_selected
        crossing_by_method["fixed_sample"] = np.full_like(mixture_crossing, max_draws)

        good_chunk = oracle_good[start:stop]
        null_chunk = ~good_chunk
        for key in method_keys:
            selected = selection_by_method[key]
            crossing = crossing_by_method[key]
            operational_draws = np.where(crossing > 0, crossing, max_draws).astype(
                np.int64, copy=False
            )
            selected_by_replay[key] += selected.sum(axis=0)
            good_by_replay[key] += selected[good_chunk].sum(axis=0)
            null_by_replay[key] += selected[null_chunk].sum(axis=0)
            draws_by_replay[key] += operational_draws.sum(axis=0)
            audit_fail_by_replay[key] += selected.T @ audit_failures[start:stop]
            audit_total_by_replay[key] += selected.T @ audit_totals[start:stop]
            candidate_selection_probability[key][start:stop] = selected.mean(axis=1)
            candidate_mean_draws[key][start:stop] = operational_draws.mean(axis=1)

    return {
        "p_fail": p_fail,
        "certification_totals": certification_totals,
        "certification_failures": certification_failures,
        "oracle_good": oracle_good,
        "audit_failures": audit_failures,
        "audit_totals": audit_totals,
        "selected_by_replay": selected_by_replay,
        "good_by_replay": good_by_replay,
        "null_by_replay": null_by_replay,
        "draws_by_replay": draws_by_replay,
        "audit_fail_by_replay": audit_fail_by_replay,
        "audit_total_by_replay": audit_total_by_replay,
        "candidate_selection_probability": candidate_selection_probability,
        "candidate_mean_draws": candidate_mean_draws,
        "replays": replays,
    }


def bootstrap_failure_paths(
    rng: np.random.Generator,
    pool_sizes: np.ndarray,
    failure_counts: np.ndarray,
    *,
    replays: int,
    max_draws: int,
) -> np.ndarray:
    """Draw case positions with replacement and return their binary outcomes.

    Conceptually, the first ``failure_counts[i]`` positions in pool ``i`` are
    labeled failures and the remaining positions are labeled passes.  Because
    positions are sampled uniformly, their ordering is irrelevant.
    """

    sampled_positions = rng.integers(
        low=0,
        high=pool_sizes[:, None, None],
        size=(len(pool_sizes), replays, max_draws),
    )
    return sampled_positions < failure_counts[:, None, None]


def summarize_version(
    version: str, result: dict[str, Any], *, max_draws: int
) -> list[dict[str, Any]]:
    candidate_count = len(result["p_fail"])
    good_count = int(result["oracle_good"].sum())
    null_count = candidate_count - good_count
    rows = []
    for method in STOCHASTIC_METHODS:
        selected = result["selected_by_replay"][method.key].astype(float)
        selected_good = result["good_by_replay"][method.key].astype(float)
        false_selected = result["null_by_replay"][method.key].astype(float)
        audit_denominator = result["audit_total_by_replay"][method.key]
        metrics = {
            "selection_rate": selected / candidate_count,
            "sensitivity": selected_good / good_count,
            "false_null_rate": false_selected / null_count,
            "false_discovery_proportion": np.divide(
                false_selected,
                selected,
                out=np.zeros_like(false_selected),
                where=selected > 0,
            ),
            "audit_fail_rate": np.divide(
                result["audit_fail_by_replay"][method.key],
                audit_denominator,
                out=np.zeros_like(audit_denominator),
                where=audit_denominator > 0,
            ),
            "average_draws": result["draws_by_replay"][method.key] / candidate_count,
        }
        metrics["draw_saving"] = 1.0 - metrics["average_draws"] / max_draws
        row: dict[str, Any] = {
            "candidate_version": version,
            "method": method.key,
            "method_label": method.label.replace("$", ""),
            "available_candidates": candidate_count,
            "oracle_good_candidates": good_count,
            "null_candidates": null_count,
            "replays": result["replays"],
        }
        for metric_name, values in metrics.items():
            row[f"{metric_name}_mean"] = float(np.mean(values))
            row[f"{metric_name}_p025"] = float(np.quantile(values, 0.025))
            row[f"{metric_name}_p975"] = float(np.quantile(values, 0.975))
        rows.append(row)

    deterministic = deterministic_reference_rows(version, result)
    rows.extend(deterministic)
    return rows


def deterministic_reference_rows(version: str, result: dict[str, Any]) -> list[dict[str, Any]]:
    candidate_count = len(result["p_fail"])
    good = result["oracle_good"]
    good_count = int(good.sum())
    null_count = candidate_count - good_count
    audit_failures = result["audit_failures"]
    audit_totals = result["audit_totals"]
    references = []
    for key, selector in (("no_filter", np.ones(candidate_count, dtype=bool)), ("oracle", good)):
        selected = int(selector.sum())
        selected_good = int((selector & good).sum())
        selected_null = int((selector & ~good).sum())
        audit_rate = float(audit_failures[selector].sum() / audit_totals[selector].sum())
        values = {
            "selection_rate": selected / candidate_count,
            "sensitivity": selected_good / good_count,
            "false_null_rate": selected_null / null_count,
            "false_discovery_proportion": selected_null / selected,
            "audit_fail_rate": audit_rate,
        }
        method = next(method for method in METHODS if method.key == key)
        row: dict[str, Any] = {
            "candidate_version": version,
            "method": key,
            "method_label": method.label,
            "available_candidates": candidate_count,
            "oracle_good_candidates": good_count,
            "null_candidates": null_count,
            "replays": result["replays"],
        }
        for metric_name, value in values.items():
            row[f"{metric_name}_mean"] = value
            row[f"{metric_name}_p025"] = value
            row[f"{metric_name}_p975"] = value
        for metric_name in ("average_draws", "draw_saving"):
            row[f"{metric_name}_mean"] = ""
            row[f"{metric_name}_p025"] = ""
            row[f"{metric_name}_p975"] = ""
        references.append(row)
    return references


def replication_output_rows(
    version: str, result: dict[str, Any], *, max_draws: int
) -> list[dict[str, Any]]:
    candidate_count = len(result["p_fail"])
    good_count = int(result["oracle_good"].sum())
    null_count = candidate_count - good_count
    output = []
    for method in STOCHASTIC_METHODS:
        selected = result["selected_by_replay"][method.key].astype(float)
        selected_good = result["good_by_replay"][method.key].astype(float)
        false_selected = result["null_by_replay"][method.key].astype(float)
        audit_denominator = result["audit_total_by_replay"][method.key]
        average_draws = result["draws_by_replay"][method.key] / candidate_count
        for replay_index in range(result["replays"]):
            output.append(
                {
                    "candidate_version": version,
                    "method": method.key,
                    "replay": replay_index + 1,
                    "selected_candidates": int(selected[replay_index]),
                    "selection_rate": selected[replay_index] / candidate_count,
                    "sensitivity": selected_good[replay_index] / good_count,
                    "false_selections": int(false_selected[replay_index]),
                    "false_null_rate": false_selected[replay_index] / null_count,
                    "false_discovery_proportion": (
                        false_selected[replay_index] / selected[replay_index]
                        if selected[replay_index]
                        else 0.0
                    ),
                    "audit_fail_rate": (
                        result["audit_fail_by_replay"][method.key][replay_index]
                        / audit_denominator[replay_index]
                        if audit_denominator[replay_index]
                        else 0.0
                    ),
                    "average_draws": average_draws[replay_index],
                    "draw_saving": 1.0 - average_draws[replay_index] / max_draws,
                }
            )
    return output


def candidate_output_rows(
    version: str, rows: list[dict[str, str]], result: dict[str, Any]
) -> list[dict[str, Any]]:
    output = []
    for index, source in enumerate(rows):
        for method in STOCHASTIC_METHODS:
            output.append(
                {
                    "task_id": source["task_id"],
                    "difficulty": source["difficulty"],
                    "candidate_version": version,
                    "certification_fail_rate": result["p_fail"][index],
                    "oracle_good": bool(result["oracle_good"][index]),
                    "method": method.key,
                    "certification_probability": result["candidate_selection_probability"][
                        method.key
                    ][index],
                    "mean_operational_draws": result["candidate_mean_draws"][method.key][
                        index
                    ],
                }
            )
    return output


def plot_certification_curves(
    data: dict[str, dict[str, Any]],
    q0: float,
    alpha: float,
    output_dir: Path,
    *,
    condition_label: str,
    output_prefix: str,
) -> list[Path]:
    configure_style()
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.65), sharex=True, sharey=True)
    edges = np.asarray([-1e-12, 1e-12, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 1.000001])
    for axis, version in zip(axes, VERSIONS):
        result = data[version]
        p_fail = result["p_fail"]
        for method in METHODS:
            if method.key == "no_filter":
                axis.plot([0, 1], [1, 1], color=method.color, linestyle=method.linestyle,
                          linewidth=1.4, label=method.label)
                continue
            if method.key == "oracle":
                axis.step([0, q0, 1], [1, 0, 0], where="post", color=method.color,
                          linestyle=method.linestyle, linewidth=1.5, label=method.label)
                continue
            probabilities = result["candidate_selection_probability"][method.key]
            x_values = []
            y_values = []
            for bin_index in range(len(edges) - 1):
                if bin_index == 0:
                    mask = p_fail == 0
                else:
                    mask = (p_fail > edges[bin_index]) & (p_fail <= edges[bin_index + 1])
                if mask.any():
                    x_values.append(float(p_fail[mask].mean()))
                    y_values.append(float(probabilities[mask].mean()))
            axis.plot(
                x_values,
                y_values,
                color=method.color,
                marker=method.marker,
                linestyle=method.linestyle,
                linewidth=2.2 if method.key == "mixture" else 1.35,
                markersize=5.5 if method.key == "mixture" else 4.2,
                label=method.label,
            )
        axis.axvline(q0, color="#CC3311", linestyle=":", linewidth=1.7)
        axis.axhline(alpha, color="#CC3311", linestyle=":", linewidth=1.1, alpha=0.75)
        axis.set_title(VERSION_LABELS[version], fontweight="bold", fontsize=14)
        axis.set_xlabel("Exact certification-pool failure rate")
        axis.set_xlim(-0.015, 0.82)
        axis.set_ylim(-0.02, 1.03)
        axis.xaxis.set_major_formatter(PercentFormatter(1.0))
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(alpha=0.18)
    axes[0].set_ylabel("Mean certification probability over replayed paths")
    axes[1].annotate(r"$q_0=.30$", (q0, 0.13), xytext=(q0 + 0.035, 0.20),
                     color="#AA2200", fontsize=8,
                     arrowprops={"arrowstyle": "-", "color": "#AA2200", "lw": 0.8})
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.075),
                  ncol=4, frameon=False, fontsize=8.2)
    figure.suptitle(
        f"{condition_label}: power below the boundary and control above it",
        fontweight="bold",
        y=1.02,
    )
    figure.tight_layout(rect=(0, 0.13, 1, 0.96))
    return save_figure_pair(figure, output_dir / f"{output_prefix}_all_method_replay_curves")


def plot_method_frontier(
    summary_rows: list[dict[str, Any]],
    output_dir: Path,
    *,
    condition_label: str,
    output_prefix: str,
) -> list[Path]:
    configure_style()
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 6.0), sharex=True, sharey=True)
    for axis, version in zip(axes, VERSIONS):
        rows = {
            row["method"]: row
            for row in summary_rows
            if row["candidate_version"] == version
        }
        for method in STOCHASTIC_METHODS:
            row = rows[method.key]
            x = float(row["average_draws_mean"])
            y = float(row["sensitivity_mean"])
            xerr = np.asarray(
                [[x - float(row["average_draws_p025"])],
                 [float(row["average_draws_p975"]) - x]]
            )
            yerr = np.asarray(
                [[y - float(row["sensitivity_p025"])],
                 [float(row["sensitivity_p975"]) - y]]
            )
            axis.errorbar(
                x,
                y,
                xerr=xerr,
                yerr=yerr,
                color=method.color,
                marker=method.marker,
                markersize=7.5,
                capsize=2,
                linewidth=1.2,
                linestyle="none",
                label=method.label,
            )
        axis.set_title(VERSION_LABELS[version], fontweight="bold", fontsize=16)
        axis.set_xlabel("Mean operational certification draws", fontsize=16)
        axis.set_xlim(8, 50)
        axis.set_ylim(0.94, 0.995)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.tick_params(axis="both", labelsize=16)
        axis.grid(alpha=0.18)
    axes[0].set_ylabel("Sensitivity to oracle-good candidates", fontsize=16)
    handles = [
        Line2D([0], [0], color=m.color, marker=m.marker, linestyle="none",
               markersize=7, label=m.label)
        for m in STOCHASTIC_METHODS
    ]
    figure.legend(handles, [h.get_label() for h in handles], loc="lower center",
                  bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False, fontsize=16)
    figure.tight_layout(rect=(0, 0.20, 1, 1))
    return save_figure_pair(figure, output_dir / f"{output_prefix}_all_method_replay_frontier")


def print_summary(
    rows: list[dict[str, Any]],
    replays: int,
    cutoff: int,
    *,
    condition_label: str,
) -> None:
    print(
        f"Conditional case-resampling bootstrap ({condition_label}): "
        f"{replays:,} paths per candidate"
    )
    print(f"Fixed-sample certification cutoff: at most {cutoff} failures in 48 draws")
    print("version\tmethod\tsensitivity\tfalse/null\tavg_draws\tdraw_saving")
    for row in rows:
        if row["method"] in {"no_filter", "oracle"}:
            continue
        print(
            "\t".join(
                [
                    row["candidate_version"],
                    row["method"],
                    interval(row, "sensitivity", percent=True),
                    interval(row, "false_null_rate", percent=True),
                    interval(row, "average_draws", percent=False),
                    interval(row, "draw_saving", percent=True),
                ]
            )
        )


def interval(row: dict[str, Any], metric: str, *, percent: bool) -> str:
    scale = 100 if percent else 1
    digits = 2 if percent else 2
    return (
        f"{scale * float(row[f'{metric}_mean']):.{digits}f}"
        f" [{scale * float(row[f'{metric}_p025']):.{digits}f},"
        f" {scale * float(row[f'{metric}_p975']):.{digits}f}]"
    )


def fixed_sample_cutoff(draws: int, q0: float, alpha: float) -> int:
    eligible = [
        failures
        for failures in range(draws + 1)
        if binomial_lower_tail(failures, draws, q0) <= alpha
    ]
    if not eligible:
        return -1
    return max(eligible)


def binomial_lower_tail(failures: int, draws: int, probability: float) -> float:
    return sum(
        math.comb(draws, value)
        * probability**value
        * (1.0 - probability) ** (draws - value)
        for value in range(failures + 1)
    )


def validate_design(
    q0: float,
    alpha: float,
    q_grid: np.ndarray,
    weights: np.ndarray,
    max_draws: int,
) -> None:
    if not 0 < alpha < 1:
        raise SystemExit("alpha must be in (0, 1)")
    if not 0 < q0 < 1:
        raise SystemExit("q0 must be in (0, 1)")
    if max_draws < 1:
        raise SystemExit("max_draws must be positive")
    if len(q_grid) != len(weights) or not len(q_grid):
        raise SystemExit("q1_grid and mixture_weights must have the same nonzero length")
    if np.any(q_grid <= 0) or np.any(q_grid >= q0):
        raise SystemExit("every q1 must lie strictly between 0 and q0")
    if np.any(weights <= 0) or not np.isclose(weights.sum(), 1.0):
        raise SystemExit("mixture weights must be positive and sum to one")


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 9,
            "axes.labelpad": 6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure_pair(figure: Any, stem: Path) -> list[Path]:
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return [png_path, pdf_path]


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"Missing input: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"Missing input: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "task_id",
        "difficulty",
        "candidate_version",
        "certification_fail_rate",
        "audit_failures",
        "audit_total",
    }
    if not rows:
        raise SystemExit(f"Empty input: {path}")
    missing = required - set(rows[0])
    if missing:
        raise SystemExit(f"{path} is missing columns: {', '.join(sorted(missing))}")
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise SystemExit(f"Refusing to write an empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def relative_display(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
