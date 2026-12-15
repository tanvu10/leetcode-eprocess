from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .evalues import (
    bernoulli_kl_divergence,
    bernoulli_lr_expected_log_growth,
    compute_binomial_lr_log_evalue,
    compute_log_mixture,
)
from .paper1_analysis import summarize_method_results


COMPONENT_LINESTYLES = (
    (0, (1, 1)),
    (0, (6, 2)),
    "-.",
    (0, (5, 1, 1, 1)),
)
COMPONENT_MARKERS = ("o", "s", "^", "D")


def plot_expected_growth(
    q_grid: list[float], q0: float, output_path: str | Path, *, horizon: int = 48
) -> Path:
    """Plot fixed-component growth and the exact equal-weight mixture rate."""
    if not q_grid:
        raise ValueError("q_grid must not be empty")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    p_values = [q0 * index / 300 for index in range(301)]
    component_growth = [
        [bernoulli_lr_expected_log_growth(p, q0, q) for p in p_values]
        for q in q_grid
    ]
    weights = [1.0 / len(q_grid)] * len(q_grid)
    mixture_rate = [
        _finite_horizon_mixture_growth(p, q0, q_grid, weights, horizon)
        for p in p_values
    ]
    oracle_rate = [bernoulli_kl_divergence(p, q0) for p in p_values]

    figure, axis = plt.subplots(figsize=(8.3, 5.25))
    colors = ("#0072B2", "#E69F00", "#009E73", "#D55E00")
    for index, (q, values) in enumerate(zip(q_grid, component_growth)):
        axis.plot(
            p_values,
            values,
            color=colors[index % len(colors)],
            linestyle=COMPONENT_LINESTYLES[index % len(COMPONENT_LINESTYLES)],
            linewidth=2.0,
            label=fr"Fixed $q={q:g}$",
        )
    axis.plot(
        p_values,
        mixture_rate,
        color="black",
        linestyle="-",
        linewidth=2.8,
        label=fr"Mixture ($w_j=1/{len(q_grid)}$)",
    )
    axis.plot(
        p_values,
        oracle_rate,
        color="0.35",
        linestyle=(0, (7, 2)),
        linewidth=2.2,
        label=r"Hindsight oracle $q=p$",
    )
    axis.axhline(0.0, color="0.45", linestyle=(0, (1, 2)), linewidth=1.4)
    axis.axvline(q0, color="#B22222", linestyle=(0, (1, 2)), linewidth=2.0,
                 label=r"Null boundary $q_0$")
    axis.set_xlabel(r"True failure probability $p$", fontsize=15)
    axis.set_ylabel("Expected log-evidence gain per draw", fontsize=15)
    axis.tick_params(axis="both", labelsize=13)
    axis.grid(alpha=0.18)
    axis.legend(loc="lower left", ncol=2, fontsize=12)
    return _save_figure(figure, output_path)


def _finite_horizon_mixture_growth(
    p: float,
    q0: float,
    q_grid: list[float],
    weights: list[float],
    horizon: int,
) -> float:
    """Return E_p[log(sum_j w_j E_horizon(q_j))] / horizon exactly."""
    expected_log_mixture = 0.0
    for failures in range(horizon + 1):
        probability = (
            math.comb(horizon, failures)
            * p**failures
            * (1.0 - p) ** (horizon - failures)
        )
        component_logs = [
            compute_binomial_lr_log_evalue(failures, horizon, q0, q)
            for q in q_grid
        ]
        expected_log_mixture += probability * compute_log_mixture(
            component_logs, weights
        )
    return expected_log_mixture / horizon


def plot_null_validity(simulation_rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    rows = sorted(simulation_rows, key=lambda row: row["p_true"])
    _require_rows(rows, "simulation_rows")
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    p_values = [row["p_true"] for row in rows]
    for index, q1 in enumerate(rows[0]["q1_grid"]):
        axis.plot(
            p_values,
            [row["certification_probability_by_q1"][index] for row in rows],
            marker=COMPONENT_MARKERS[index % len(COMPONENT_MARKERS)],
            linestyle=COMPONENT_LINESTYLES[index % len(COMPONENT_LINESTYLES)],
            linewidth=1.8,
            label=fr"Fixed $q={q1:g}$",
        )
    axis.plot(
        p_values,
        [row["certification_probability_mix"] for row in rows],
        color="black",
        marker="P",
        linestyle="-",
        linewidth=2.8,
        label="Mixture",
    )
    axis.axhline(rows[0]["alpha"], color="#B22222", linestyle=(0, (7, 2)),
                 linewidth=1.9, label=r"Nominal $\alpha$")
    axis.axvline(rows[0]["q0"], color="0.40", linestyle=(0, (1, 2)),
                 linewidth=1.9, label=r"Boundary $q_0$")
    axis.set(xlabel=r"True failure probability $p$", ylabel="Certification probability", ylim=(-0.02, 1.02))
    axis.set_xlabel(r"True failure probability $p$", fontsize=15)
    axis.set_ylabel("Certification probability", fontsize=15)
    axis.tick_params(axis="both", labelsize=13)
    axis.grid(alpha=0.2)
    axis.legend(fontsize=12, ncol=2, loc="upper right")
    figure.tight_layout()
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
            marker=COMPONENT_MARKERS[index % len(COMPONENT_MARKERS)],
            linestyle=COMPONENT_LINESTYLES[index % len(COMPONENT_LINESTYLES)],
            linewidth=1.8,
            label=fr"Fixed $q={q1:g}$",
        )
    axis.plot(p_values, [row["mean_tau_mix"] for row in rows], color="black",
              marker="P", linestyle="-", linewidth=2.8, label="Mixture")
    axis.plot(
        p_values,
        [row["mean_tau_best_grid"] for row in rows],
        color="0.35",
        linestyle=(0, (7, 2)),
        linewidth=2.2,
        label="Best-grid oracle",
    )
    axis.axvline(rows[0]["q0"], color="0.40", linestyle=(0, (1, 2)),
                 linewidth=1.9, label=r"Boundary $q_0$")
    axis.set(xlabel=r"True failure probability $p$", ylabel=r"Mean stopping time (censored at $T_{\max}$)")
    axis.set_xlabel(r"True failure probability $p$", fontsize=15)
    axis.set_ylabel(r"Mean stopping time (censored at $T_{\max}$)", fontsize=15)
    axis.tick_params(axis="both", labelsize=13)
    axis.grid(alpha=0.2)
    axis.legend(fontsize=12, ncol=1, loc="lower right")
    figure.tight_layout()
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
