#!/usr/bin/env python3
"""Create the model-independent and oracle-agreement figures for Paper 1."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SIMULATION_PATH = REPO_ROOT / "outputs" / "paper1_synthetic_50k.json"
REPORT_ROOT = REPO_ROOT / "docs" / "analysis" / "paper1_benchmark_empirical_report"
REPLAY_ROOT = REPORT_ROOT / "replay"
FIGURE_ROOT = REPORT_ROOT / "figures"
MPL_CONFIG_DIR = REPO_ROOT / "outputs" / "tmp" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(REPO_ROOT / "outputs" / "tmp"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


@dataclass(frozen=True)
class Condition:
    key: str
    label: str


@dataclass(frozen=True)
class Method:
    label: str
    color: str
    marker: str


CONDITIONS = (
    Condition("gpt5_nano", "GPT-5 nano"),
    Condition("luna_low", "Luna low"),
    Condition("luna_medium", "Luna medium"),
    Condition("luna_high", "Luna high"),
)
FIXED_METHODS = (
    Method(r"Fixed $q=.02$", "#56B4E9", "o"),
    Method(r"Fixed $q=.05$", "#0072B2", "s"),
    Method(r"Fixed $q=.10$", "#E69F00", "^"),
    Method(r"Fixed $q=.20$", "#D55E00", "D"),
)
MIXTURE = Method("Mixture", "#000000", "P")
Q0 = 0.30
ALPHA = 0.10
BIN_EDGES = (-1e-12, 1e-12, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 1.000001)


def main() -> int:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    configure_style()
    simulation_rows = json.loads(SIMULATION_PATH.read_text(encoding="utf-8"))
    generated = plot_theoretical_validity_power(simulation_rows)

    candidate_rows = load_candidate_probabilities()
    paths, binned_rows = plot_pooled_oracle_agreement(candidate_rows, simulation_rows)
    generated.extend(paths)
    binned_path = REPLAY_ROOT / "pooled_mixture_oracle_agreement_binned.csv"
    write_csv(binned_path, binned_rows)

    for path in generated:
        print(f"Saved {path.relative_to(REPO_ROOT)}")
    print(
        "Saved "
        + str(
            binned_path.relative_to(REPO_ROOT)
        )
    )
    return 0


def plot_theoretical_validity_power(rows: list[dict[str, Any]]) -> list[Path]:
    rows = sorted(rows, key=lambda row: float(row["p_true"]))
    if not rows:
        raise SystemExit(f"No simulation rows found in {SIMULATION_PATH}")
    q_grid = [float(value) for value in rows[0]["q1_grid"]]
    if q_grid != [0.02, 0.05, 0.10, 0.20]:
        raise SystemExit(f"Unexpected q grid: {q_grid}")
    if any(float(row["q0"]) != Q0 or float(row["alpha"]) != ALPHA for row in rows):
        raise SystemExit("Synthetic simulation design does not match q0=.30 and alpha=.10")

    figure, axis = plt.subplots(figsize=(9.6, 5.6))
    p_values = [float(row["p_true"]) for row in rows]
    axis.axvspan(Q0, max(p_values), color="#CC3311", alpha=0.055, zorder=0)
    for index, method in enumerate(FIXED_METHODS):
        values = [float(row["certification_probability_by_q1"][index]) for row in rows]
        errors = [float(row["certification_probability_by_q1_se"][index]) for row in rows]
        plot_with_mc_band(axis, p_values, values, errors, method, linewidth=1.55)
    mixture_values = [float(row["certification_probability_mix"]) for row in rows]
    mixture_errors = [float(row["certification_probability_mix_se"]) for row in rows]
    plot_with_mc_band(axis, p_values, mixture_values, mixture_errors, MIXTURE, linewidth=2.6)

    axis.axvline(Q0, color="#CC3311", linestyle=":", linewidth=1.8)
    axis.axhline(ALPHA, color="#CC3311", linestyle="--", linewidth=1.5)
    axis.text(0.165, 0.055, "Alternative region: power", ha="center", color="0.25")
    axis.text(0.35, 0.83, "Null region", ha="center", color="#992211")
    axis.annotate(
        r"nominal $\alpha=.10$",
        xy=(0.395, ALPHA),
        xytext=(0.335, 0.18),
        color="#992211",
        fontsize=11,
        arrowprops={"arrowstyle": "-", "color": "#992211", "lw": 0.9},
    )
    axis.set_xlim(-0.005, 0.405)
    axis.set_ylim(-0.015, 1.025)
    axis.set_xlabel("True failure probability $p$")
    axis.set_ylabel(r"Probability of crossing $1/\alpha$ by draw 48")
    axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.grid(alpha=0.18)
    axis.set_title(
        "Model-independent operating characteristics of the sequential tests",
        fontweight="bold",
    )
    axis.legend(ncol=3, loc="upper right", fontsize=8.8)
    figure.text(
        0.5,
        0.01,
        "Points use 50,000 paths per p; shading is a 95% Monte Carlo interval. High is desirable left of q0; low is desirable at and right of q0.",
        ha="center",
        fontsize=8.3,
        color="0.35",
    )
    figure.tight_layout(rect=(0, 0.055, 1, 1))
    return save_pair(figure, FIGURE_ROOT / "theoretical_validity_power")


def plot_with_mc_band(
    axis,
    x_values: list[float],
    values: list[float],
    standard_errors: list[float],
    method: Method,
    *,
    linewidth: float,
) -> None:
    lower = [max(0.0, value - 1.96 * error) for value, error in zip(values, standard_errors)]
    upper = [min(1.0, value + 1.96 * error) for value, error in zip(values, standard_errors)]
    axis.fill_between(x_values, lower, upper, color=method.color, alpha=0.11)
    axis.plot(
        x_values,
        values,
        color=method.color,
        marker=method.marker,
        markersize=5.5 if method is MIXTURE else 4.5,
        linewidth=linewidth,
        label=method.label,
    )


def load_candidate_probabilities() -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        path = REPLAY_ROOT / condition.key / "replay_candidate_probabilities.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["method"] != "mixture":
                    continue
                output.append(
                    {
                        "condition": condition.key,
                        "condition_label": condition.label,
                        "candidate_version": row["candidate_version"],
                        "task_id": row["task_id"],
                        "p_fail": float(row["certification_fail_rate"]),
                        "certification_probability": float(row["certification_probability"]),
                    }
                )
    return output


def plot_pooled_oracle_agreement(
    rows: list[dict[str, Any]], simulation_rows: list[dict[str, Any]]
) -> tuple[list[Path], list[dict[str, Any]]]:
    if not rows:
        raise SystemExit("No mixture candidate rows found")
    figure, axis = plt.subplots(figsize=(10.5, 6.3))
    axis.scatter(
        [row["p_fail"] for row in rows],
        [row["certification_probability"] for row in rows],
        color="#9E2A2B",
        s=9,
        alpha=0.24,
        linewidths=0,
        rasterized=True,
        label="Individual frozen candidates",
    )
    binned_rows = bin_candidate_rows(rows, condition="all_models", version="pooled")
    axis.plot(
        [row["mean_failure_rate"] for row in binned_rows],
        [row["mean_certification_probability"] for row in binned_rows],
        color="black",
        marker="P",
        linestyle="-",
        markersize=6.5,
        linewidth=2.5,
        label="Pool-bootstrap binned mean",
    )
    synthetic = sorted(simulation_rows, key=lambda row: float(row["p_true"]))
    axis.plot(
        [float(row["p_true"]) for row in synthetic],
        [float(row["certification_probability_mix"]) for row in synthetic],
        color="#0072B2",
        marker="o",
        markersize=4.5,
        linestyle=(0, (7, 2)),
        linewidth=1.8,
        label="Synthetic mixture curve",
    )
    axis.step(
        [0.0, Q0, 1.0],
        [1.0, 0.0, 0.0],
        where="post",
        color="#CC79A7",
        linestyle="-.",
        linewidth=1.9,
        label="Finite-pool oracle",
    )
    axis.axvspan(Q0, 1.0, color="#CC3311", alpha=0.045, zorder=0)
    axis.axvline(Q0, color="#CC3311", linestyle=":", linewidth=1.6)
    axis.hlines(
        ALPHA,
        Q0,
        1.0,
        color="#CC3311",
        linestyle=":",
        linewidth=1.3,
    )
    axis.annotate(
        r"$q_0=0.3$",
        xy=(Q0, 0.12),
        xytext=(0.335, 0.23),
        color="#992211",
        fontsize=16,
        arrowprops={"arrowstyle": "-", "color": "#992211", "lw": 0.8},
    )
    axis.set_xlim(-0.015, 1.015)
    axis.set_ylim(-0.025, 1.035)
    axis.set_xlabel("Exact certification-pool failure rate", fontsize=16)
    axis.set_ylabel("Probability of mixture certification by draw 48", fontsize=16)
    axis.tick_params(axis="both", labelsize=16)
    axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.grid(alpha=0.17)
    axis.legend(loc="center right", ncol=1, fontsize=16)
    figure.tight_layout()
    paths = save_pair(figure, FIGURE_ROOT / "pooled_mixture_oracle_agreement")
    return paths, binned_rows


def bin_candidate_rows(
    rows: list[dict[str, Any]], *, condition: str, version: str
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for index in range(len(BIN_EDGES) - 1):
        low = BIN_EDGES[index]
        high = BIN_EDGES[index + 1]
        if index == 0:
            selected = [row for row in rows if row["p_fail"] == 0.0]
        else:
            selected = [row for row in rows if low < row["p_fail"] <= high]
        if not selected:
            continue
        output.append(
            {
                "condition": condition,
                "candidate_version": version,
                "bin_lower": max(0.0, low),
                "bin_upper": min(1.0, high),
                "candidates": len(selected),
                "mean_failure_rate": sum(row["p_fail"] for row in selected) / len(selected),
                "mean_certification_probability": sum(
                    row["certification_probability"] for row in selected
                )
                / len(selected),
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise SystemExit("No binned oracle-agreement rows")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_pair(figure, stem: Path) -> list[Path]:
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return [png_path, pdf_path]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 8,
            "axes.labelpad": 6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


if __name__ == "__main__":
    raise SystemExit(main())
