from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .paper1_analysis import summarize_method_results


def plot_null_validity(simulation_rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    rows = sorted(simulation_rows, key=lambda row: row["p_true"])
    _require_rows(rows, "simulation_rows")
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    p_values = [row["p_true"] for row in rows]
    for index, q1 in enumerate(rows[0]["q1_grid"]):
        axis.plot(
            p_values,
            [row["certification_probability_by_q1"][index] for row in rows],
            marker="o",
            linewidth=1.3,
            label=f"fixed q1={q1:g}",
        )
    axis.plot(
        p_values,
        [row["certification_probability_mix"] for row in rows],
        color="black",
        marker="s",
        linewidth=2.2,
        label="mixture",
    )
    axis.axhline(rows[0]["alpha"], color="tab:red", linestyle="--", label="alpha")
    axis.axvline(rows[0]["q0"], color="0.45", linestyle=":", label="q0")
    axis.set(xlabel="True failure probability p", ylabel="Certification probability", ylim=(-0.02, 1.02))
    axis.set_title("Null validity")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, ncol=2)
    return _save_figure(figure, output_path)


def plot_stopping_efficiency(simulation_rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    rows = sorted(simulation_rows, key=lambda row: row["p_true"])
    _require_rows(rows, "simulation_rows")
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    p_values = [row["p_true"] for row in rows]
    for index, q1 in enumerate(rows[0]["q1_grid"]):
        axis.plot(
            p_values,
            [row["mean_tau_by_q1"][index] for row in rows],
            marker="o",
            linewidth=1.2,
            label=f"fixed q1={q1:g}",
        )
    axis.plot(p_values, [row["mean_tau_mix"] for row in rows], color="black", marker="s", linewidth=2.2, label="mixture")
    axis.plot(
        p_values,
        [row["mean_tau_best_grid"] for row in rows],
        color="tab:green",
        linestyle="--",
        linewidth=1.8,
        label="best-grid oracle",
    )
    oracle_points = [
        (row["p_true"], row["mean_tau_continuous_oracle"])
        for row in rows
        if row.get("mean_tau_continuous_oracle") is not None
    ]
    if oracle_points:
        axis.plot(
            [point[0] for point in oracle_points],
            [point[1] for point in oracle_points],
            color="tab:purple",
            linestyle=":",
            linewidth=2.0,
            label="continuous oracle",
        )
    axis.axvline(rows[0]["q0"], color="0.45", linestyle=":", label="q0")
    axis.set(xlabel="True failure probability p", ylabel="Mean stopping time (censored at Tmax)")
    axis.set_title("Stopping efficiency")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, ncol=2)
    return _save_figure(figure, output_path)


def plot_regret_path(path_rows: list[dict[str, Any]], output_path: str | Path, *, title: str | None = None) -> Path:
    _require_rows(path_rows, "path_rows")
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    draws = [row["draw_index"] for row in path_rows]
    axis.plot(draws, [row["log_regret_to_best_grid"] for row in path_rows], color="black", linewidth=2, label="log regret")
    axis.plot(
        draws,
        [row["theoretical_log_regret_bound"] for row in path_rows],
        color="tab:red",
        linestyle="--",
        label="theoretical bound",
    )
    axis.set(xlabel="Certification draw", ylabel="Log regret")
    axis.set_title(title or "Mixture regret to best grid component")
    axis.grid(alpha=0.2)
    axis.legend()
    return _save_figure(figure, output_path)


def plot_evidence_path(
    path_rows: list[dict[str, Any]],
    q1_grid: list[float],
    alpha: float,
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    _require_rows(path_rows, "path_rows")
    if len(path_rows[0]["component_log_M"]) != len(q1_grid):
        raise ValueError("q1_grid length must match component_log_M paths")
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    draws = [row["draw_index"] for row in path_rows]
    for index, q1 in enumerate(q1_grid):
        axis.plot(draws, [row["component_log_M"][index] for row in path_rows], linewidth=1.2, label=f"fixed q1={q1:g}")
    axis.plot(draws, [row["mixture_log_M"] for row in path_rows], color="black", linewidth=2.3, label="mixture")
    axis.axhline(-math.log(alpha), color="tab:red", linestyle="--", label="log(1/alpha)")
    axis.set(xlabel="Certification draw", ylabel="Log e-process capital")
    axis.set_title(title or "Certification evidence paths")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, ncol=2)
    return _save_figure(figure, output_path)


def plot_real_benchmark(method_rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    _require_rows(method_rows, "method_rows")
    summaries = [row for row in summarize_method_results(method_rows) if row["difficulty"] != "all"]
    if not summaries:
        summaries = [row for row in summarize_method_results(method_rows) if row["difficulty"] == "all"]
    labels = [method_label(row) + f"\n{row['difficulty']}" for row in summaries]
    positions = list(range(len(summaries)))
    figure, axes = plt.subplots(1, 3, figsize=(max(10, 1.35 * len(labels)), 4.8), constrained_layout=True)
    metrics = [
        ("certification_rate", "Certification rate", (0, 1)),
        ("median_crossing_time_certified", "Median crossing time\n(certified tasks)", None),
        ("pooled_audit_fail_rate", "Pooled audit failure rate", (0, 1)),
    ]
    for axis, (field, ylabel, ylim) in zip(axes, metrics):
        values = [row.get(field) if row.get(field) is not None else 0.0 for row in summaries]
        axis.bar(positions, values, color="tab:blue", alpha=0.8)
        axis.set_xticks(positions, labels, rotation=45, ha="right", fontsize=8)
        axis.set_ylabel(ylabel)
        if ylim:
            axis.set_ylim(*ylim)
        axis.grid(axis="y", alpha=0.2)
    models = sorted({str(row.get("model")) for row in method_rows if row.get("model") is not None})
    figure.suptitle("Real benchmark summary" + (f" — {', '.join(models)}" if models else ""))
    return _save_figure(figure, output_path)


def method_label(summary_row: dict[str, Any]) -> str:
    method = str(summary_row.get("method"))
    q1 = summary_row.get("q1")
    return f"{method} q1={q1:g}" if q1 is not None else method


def _require_rows(rows: list[dict[str, Any]], name: str) -> None:
    if not rows:
        raise ValueError(f"{name} must not be empty")


def _save_figure(figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path
