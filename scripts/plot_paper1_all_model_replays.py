#!/usr/bin/env python3
"""Combine the four Paper 1 conditional case-resampling bootstraps."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
REPLAY_ROOT = (
    REPO_ROOT / "docs" / "analysis" / "paper1_benchmark_empirical_report" / "replay"
)
FIGURE_ROOT = (
    REPO_ROOT / "docs" / "analysis" / "paper1_benchmark_empirical_report" / "figures"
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


@dataclass(frozen=True)
class Condition:
    key: str
    label: str


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    color: str
    marker: str
    linestyle: Any


CONDITIONS = (
    Condition("gpt5_nano", "GPT-5\nnano"),
    Condition("luna_low", "Luna\nlow"),
    Condition("luna_medium", "Luna\nmedium"),
    Condition("luna_high", "Luna\nhigh"),
)
METHODS = (
    Method("fixed_q_0.02", r"Fixed $q=.02$", "#56B4E9", "o", (0, (1, 1))),
    Method("fixed_q_0.05", r"Fixed $q=.05$", "#0072B2", "s", (0, (6, 2))),
    Method("fixed_q_0.10", r"Fixed $q=.10$", "#E69F00", "^", "-."),
    Method("fixed_q_0.20", r"Fixed $q=.20$", "#D55E00", "D", (0, (5, 1, 1, 1))),
    Method("mixture", "Mixture", "#000000", "P", "-"),
    Method("fixed_sample", "Fixed sample", "#009E73", "X", (0, (8, 2))),
)
VERSIONS = ("one_shot", "repaired")
VERSION_LABELS = {"one_shot": "One-shot", "repaired": "Repaired"}


def main() -> int:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    combined = []
    for condition in CONDITIONS:
        path = REPLAY_ROOT / condition.key / "replay_summary.csv"
        for row in read_csv(path):
            combined.append(
                {
                    "condition": condition.key,
                    "condition_label": condition.label.replace("\n", " "),
                    **row,
                }
            )
    write_csv(REPLAY_ROOT / "all_models_replay_summary.csv", combined)
    generated = plot_comparison(combined)
    for path in generated:
        print(f"Saved {path.relative_to(REPO_ROOT)}")
    print(f"Saved {(REPLAY_ROOT / 'all_models_replay_summary.csv').relative_to(REPO_ROOT)}")
    return 0


def plot_comparison(rows: list[dict[str, str]]) -> list[Path]:
    configure_style()
    figure, axes = plt.subplots(3, 2, figsize=(10.0, 11.3), sharex="col")
    positions = list(range(len(CONDITIONS)))
    for column, version in enumerate(VERSIONS):
        sensitivity_axis = axes[0, column]
        false_null_axis = axes[1, column]
        draws_axis = axes[2, column]
        for method in METHODS:
            selected = [
                unique_row(rows, condition.key, version, method.key)
                for condition in CONDITIONS
            ]
            sensitivity = [float(row["sensitivity_mean"]) for row in selected]
            sensitivity_low = [float(row["sensitivity_p025"]) for row in selected]
            sensitivity_high = [float(row["sensitivity_p975"]) for row in selected]
            false_null = [float(row["false_null_rate_mean"]) for row in selected]
            false_null_low = [float(row["false_null_rate_p025"]) for row in selected]
            false_null_high = [float(row["false_null_rate_p975"]) for row in selected]
            draws = [float(row["average_draws_mean"]) for row in selected]
            draws_low = [float(row["average_draws_p025"]) for row in selected]
            draws_high = [float(row["average_draws_p975"]) for row in selected]
            sensitivity_axis.plot(
                positions,
                sensitivity,
                color=method.color,
                marker=method.marker,
                linestyle=method.linestyle,
                linewidth=2.2 if method.key == "mixture" else 1.45,
                markersize=7 if method.key == "mixture" else 5.5,
            )
            sensitivity_axis.fill_between(
                positions, sensitivity_low, sensitivity_high, color=method.color, alpha=0.08
            )
            false_null_axis.plot(
                positions,
                false_null,
                color=method.color,
                marker=method.marker,
                linestyle=method.linestyle,
                linewidth=2.2 if method.key == "mixture" else 1.45,
                markersize=7 if method.key == "mixture" else 5.5,
            )
            false_null_axis.fill_between(
                positions,
                false_null_low,
                false_null_high,
                color=method.color,
                alpha=0.10,
            )
            false_null_axis.errorbar(
                positions,
                false_null,
                yerr=[
                    [mean - low for mean, low in zip(false_null, false_null_low)],
                    [high - mean for mean, high in zip(false_null, false_null_high)],
                ],
                fmt="none",
                ecolor=method.color,
                elinewidth=0.9,
                capsize=2.3,
                capthick=0.9,
                alpha=0.85,
            )
            draws_axis.plot(
                positions,
                draws,
                color=method.color,
                marker=method.marker,
                linestyle=method.linestyle,
                linewidth=2.2 if method.key == "mixture" else 1.45,
                markersize=7 if method.key == "mixture" else 5.5,
            )
            draws_axis.fill_between(
                positions, draws_low, draws_high, color=method.color, alpha=0.12
            )
            draws_axis.errorbar(
                positions,
                draws,
                yerr=[
                    [mean - low for mean, low in zip(draws, draws_low)],
                    [high - mean for mean, high in zip(draws, draws_high)],
                ],
                fmt="none",
                ecolor=method.color,
                elinewidth=1.0,
                capsize=2.5,
                capthick=1.0,
                alpha=0.9,
            )
        sensitivity_axis.set_title(
            VERSION_LABELS[version], fontweight="bold", fontsize=15
        )
        sensitivity_axis.axhline(1.0, color="#CC79A7", linestyle=":", linewidth=1.3)
        sensitivity_axis.set_ylim(0.93, 1.004)
        sensitivity_axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        false_null_axis.axhline(
            0.10,
            color="#CC3311",
            linestyle="--",
            linewidth=1.4,
            label=r"Nominal $\alpha=.10$",
        )
        false_null_axis.axhline(0.0, color="#CC79A7", linestyle=":", linewidth=1.3)
        false_null_axis.set_ylim(-0.003, 0.105)
        false_null_axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        draws_axis.set_ylim(8, 50.5)
        draws_axis.set_xticks(positions, [condition.label for condition in CONDITIONS])
        draws_axis.set_xlabel("Frozen model condition", fontsize=15)
        for axis in (sensitivity_axis, false_null_axis, draws_axis):
            axis.tick_params(axis="both", labelsize=15)
            axis.grid(alpha=0.18)
    axes[0, 0].set_ylabel("Oracle-good sensitivity", fontsize=15)
    axes[1, 0].set_ylabel("False/null certification rate", fontsize=15)
    axes[2, 0].set_ylabel("Average certification draws", fontsize=15)
    axes[0, 1].tick_params(labelleft=False)
    axes[1, 1].tick_params(labelleft=False)
    axes[2, 1].tick_params(labelleft=False)
    handles = [
        Line2D(
            [0],
            [0],
            color=method.color,
            marker=method.marker,
            linestyle=method.linestyle,
            linewidth=2,
            markersize=6,
            label=method.label,
        )
        for method in METHODS
    ]
    figure.legend(
        handles,
        [handle.get_label() for handle in handles],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=3,
        frameon=False,
        fontsize=15,
    )
    figure.tight_layout(rect=(0, 0.12, 1, 1), h_pad=2.4)
    stem = FIGURE_ROOT / "all_models_all_method_replay_comparison"
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return [png_path, pdf_path]


def unique_row(
    rows: list[dict[str, str]], condition: str, version: str, method: str
) -> dict[str, str]:
    matches = [
        row
        for row in rows
        if row["condition"] == condition
        and row["candidate_version"] == version
        and row["method"] == method
    ]
    if len(matches) != 1:
        raise SystemExit(
            f"Expected one row for {condition}/{version}/{method}, found {len(matches)}"
        )
    return matches[0]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"Missing replay summary: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise SystemExit("No combined replay rows to write")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 9,
            "axes.labelpad": 6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


if __name__ == "__main__":
    raise SystemExit(main())
