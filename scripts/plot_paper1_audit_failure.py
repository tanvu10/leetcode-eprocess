#!/usr/bin/env python3
"""Plot held-out audit failure rates for Paper 1.

The plot uses the frozen 2,000-path case-resampling summaries. It makes no
model API calls and does not execute candidate programs.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = REPO_ROOT / "docs" / "analysis" / "paper1_benchmark_empirical_report"
INPUT_PATH = REPORT_ROOT / "replay" / "all_models_replay_summary.csv"
OUTPUT_STEM = REPORT_ROOT / "figures" / "selected_audit_failure_rate"
BAR_OUTPUT_STEM = REPORT_ROOT / "figures" / "selected_audit_failure_rate_horizontal_bars"
ALL_METHOD_BAR_OUTPUT_STEM = (
    REPORT_ROOT / "figures" / "selected_audit_failure_rate_all_models_horizontal_bars"
)

MPL_CONFIG_DIR = REPO_ROOT / "outputs" / "tmp" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402


CONDITIONS = ("gpt5_nano", "luna_low", "luna_medium", "luna_high")
CONDITION_LABELS = {
    "gpt5_nano": "GPT-5 nano",
    "luna_low": "Luna low",
    "luna_medium": "Luna medium",
    "luna_high": "Luna high",
}
VERSIONS = (("one_shot", "One-shot"), ("repaired", "Repaired"))
METHODS = (
    ("no_filter", "No filter", "#666666", "X", -0.21),
    ("oracle", "Finite-pool oracle", "#CC79A7", "^", -0.07),
    ("fixed_sample", "Fixed sample", "#0072B2", "s", 0.07),
    ("mixture", "SCORE", "#D73027", "o", 0.21),
)
BAR_HATCHES = {
    "no_filter": "//",
    "oracle": "..",
    "fixed_sample": "xx",
    "mixture": "",
}


def main() -> int:
    rows = read_rows(INPUT_PATH)
    index = {
        (row["condition"], row["candidate_version"], row["method"]): row
        for row in rows
    }
    configure_style()
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 5.25), sharex=True, sharey=True)

    for axis, (version, version_label) in zip(axes, VERSIONS):
        for model_position, condition in enumerate(CONDITIONS):
            for method, _, color, marker, offset in METHODS:
                key = (condition, version, method)
                if key not in index:
                    raise SystemExit(f"Missing replay summary row: {key}")
                row = index[key]
                mean = float(row["audit_fail_rate_mean"])
                lower = float(row["audit_fail_rate_p025"])
                upper = float(row["audit_fail_rate_p975"])
                y = model_position + offset
                xerr = None
                if upper > lower:
                    xerr = [[mean - lower], [upper - mean]]
                axis.errorbar(
                    mean,
                    y,
                    xerr=xerr,
                    fmt=marker,
                    color=color,
                    markerfacecolor=color,
                    markeredgecolor="white" if method != "no_filter" else color,
                    markeredgewidth=0.7,
                    markersize=7.2,
                    elinewidth=1.6,
                    capsize=2.5,
                    zorder=4 if method == "mixture" else 3,
                )

                if method == "mixture":
                    axis.annotate(
                        f"{mean:.2%}",
                        (mean, y),
                        xytext=(6, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=7.7,
                        color="#A52019",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.2},
                    )

        axis.set_title(version_label, fontweight="bold")
        axis.set_xscale("log")
        axis.set_xlim(0.0048, 0.265)
        axis.xaxis.set_major_locator(FixedLocator([0.005, 0.01, 0.02, 0.05, 0.10, 0.20]))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
        axis.grid(axis="x", which="major", alpha=0.20)
        axis.set_xlabel("Held-out audit-pool failure rate (log scale)\n← Lower is better")
        axis.set_yticks(range(len(CONDITIONS)), [CONDITION_LABELS[c] for c in CONDITIONS])

    axes[0].invert_yaxis()

    handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color=color,
            markerfacecolor=color,
            markeredgecolor="white" if method != "no_filter" else color,
            linestyle="None",
            markersize=7.5,
            label=label,
        )
        for method, label, color, marker, _ in METHODS
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    figure.suptitle(
        "SCORE-selected programs have low failure rates on untouched audit cases",
        fontweight="bold",
        y=0.99,
    )
    figure.text(
        0.5,
        0.008,
        "Points are bootstrap means; horizontal intervals span the 2.5th–97.5th percentiles over 2,000 CP-resampling paths.",
        ha="center",
        fontsize=8,
        color="0.35",
    )
    figure.tight_layout(rect=(0, 0.13, 1, 0.94))
    paths = save_pair(figure, OUTPUT_STEM)
    paths.extend(plot_horizontal_bars(index))
    paths.extend(plot_all_method_horizontal_bars(index))
    for path in paths:
        print(f"Saved {path.relative_to(REPO_ROOT)}")
    return 0


def plot_horizontal_bars(
    index: dict[tuple[str, str, str], dict[str, str]],
) -> list[Path]:
    """Create the simpler applied-audience comparison requested for the paper."""
    configure_style()
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 5.2), sharex=True, sharey=True)
    bar_height = 0.30
    for axis, (version, version_label) in zip(axes, VERSIONS):
        for position, condition in enumerate(CONDITIONS):
            no_filter = index[(condition, version, "no_filter")]
            score = index[(condition, version, "mixture")]
            no_filter_mean = float(no_filter["audit_fail_rate_mean"])
            score_mean = float(score["audit_fail_rate_mean"])
            score_lower = float(score["audit_fail_rate_p025"])
            score_upper = float(score["audit_fail_rate_p975"])

            axis.barh(
                position - bar_height / 2,
                no_filter_mean,
                height=bar_height,
                color="#777777",
                alpha=0.90,
                label="No filter" if position == 0 else None,
            )
            axis.barh(
                position + bar_height / 2,
                score_mean,
                height=bar_height,
                color="#D73027",
                alpha=0.95,
                xerr=[[score_mean - score_lower], [score_upper - score_mean]],
                error_kw={"ecolor": "#9E201A", "elinewidth": 1.3, "capsize": 2.5},
                label="SCORE" if position == 0 else None,
            )
            axis.text(
                no_filter_mean + 0.002,
                position - bar_height / 2,
                f"{no_filter_mean:.2%}",
                va="center",
                ha="left",
                fontsize=8,
                color="0.30",
            )
            axis.text(
                score_mean + 0.002,
                position + bar_height / 2,
                f"{score_mean:.2%}",
                va="center",
                ha="left",
                fontsize=8,
                color="#A52019",
            )

        axis.set_title(version_label, fontweight="bold")
        axis.set_xlim(0.0, 0.235)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
        axis.grid(axis="x", alpha=0.20)
        axis.set_xlabel("Pooled held-out audit failure rate\n← Lower is better")
        axis.set_yticks(range(len(CONDITIONS)), [CONDITION_LABELS[c] for c in CONDITIONS])

    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.04),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    figure.suptitle(
        "SCORE filters candidate pools to programs with low held-out failure rates",
        fontweight="bold",
        y=0.99,
    )
    figure.text(
        0.5,
        0.008,
        "SCORE bars show bootstrap means; error bars span the 2.5th–97.5th percentiles over 2,000 CP-resampling paths.",
        ha="center",
        fontsize=8,
        color="0.35",
    )
    figure.tight_layout(rect=(0, 0.13, 1, 0.94))
    return save_pair(figure, BAR_OUTPUT_STEM)


def plot_all_method_horizontal_bars(
    index: dict[tuple[str, str, str], dict[str, str]],
) -> list[Path]:
    """Show the full cross-model audit comparison as grouped horizontal bars."""
    configure_style()
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 6.2), sharex=True, sharey=True)
    bar_height = 0.16
    offsets = (-0.27, -0.09, 0.09, 0.27)
    for axis, (version, version_label) in zip(axes, VERSIONS):
        for position, condition in enumerate(CONDITIONS):
            for (method, label, color, _, _), offset in zip(METHODS, offsets):
                row = index[(condition, version, method)]
                mean = float(row["audit_fail_rate_mean"])
                lower = float(row["audit_fail_rate_p025"])
                upper = float(row["audit_fail_rate_p975"])
                interval_args: dict[str, Any] = {}
                if upper > lower:
                    interval_args = {
                        "xerr": [[mean - lower], [upper - mean]],
                        "error_kw": {
                            "ecolor": color,
                            "elinewidth": 1.1,
                            "capsize": 2.0,
                        },
                    }
                axis.barh(
                    position + offset,
                    mean,
                    height=bar_height,
                    color=color,
                    alpha=0.92,
                    edgecolor="black",
                    linewidth=0.65,
                    hatch=BAR_HATCHES[method],
                    label=label if position == 0 else None,
                    **interval_args,
                )
                axis.text(
                    mean + 0.0012,
                    position + offset,
                    f"{mean:.2%}",
                    va="center",
                    ha="left",
                    fontsize=11,
                    color=color if method == "mixture" else "0.28",
                )

        axis.set_title(version_label, fontweight="bold", fontsize=16)
        axis.set_xlim(0.0, 0.245)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
        axis.grid(axis="x", alpha=0.20)
        axis.set_xlabel("Pooled held-out audit failure rate\n← Lower is better", fontsize=14.5)
        axis.tick_params(axis="both", labelsize=12)
        axis.set_yticks(range(len(CONDITIONS)), [CONDITION_LABELS[c] for c in CONDITIONS])

    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=4,
        frameon=False,
        fontsize=12.5,
    )
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    return save_pair(figure, ALL_METHOD_BAR_OUTPUT_STEM)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"Missing replay summary: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "condition",
        "candidate_version",
        "method",
        "audit_fail_rate_mean",
        "audit_fail_rate_p025",
        "audit_fail_rate_p975",
    }
    if not rows:
        raise SystemExit(f"Replay summary is empty: {path}")
    missing = required - set(rows[0])
    if missing:
        raise SystemExit(f"Replay summary is missing columns: {', '.join(sorted(missing))}")
    return rows


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 10,
            "axes.labelpad": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_pair(figure: Any, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return [png_path, pdf_path]


if __name__ == "__main__":
    raise SystemExit(main())
