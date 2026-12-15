#!/usr/bin/env python3
"""Generate cross-model empirical figures for Paper 1.

The figures use only frozen paired-exhaustive outputs. No model API calls or
candidate executions are made.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs" / "analysis" / "paper1" / "figures"
MPL_CONFIG_DIR = REPO_ROOT / "outputs" / "tmp" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
XDG_CACHE_HOME = REPO_ROOT / "outputs" / "tmp"
XDG_CACHE_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(XDG_CACHE_HOME))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    slug: str
    color: str
    linestyle: Any


CONDITIONS = (
    Condition("nano", "GPT-5 nano", "gpt5_nano", "#4D4D4D", (0, (1, 1))),
    Condition("low", "Luna low", "gpt56_luna_low", "#0072B2", (0, (6, 2))),
    Condition("medium", "Luna medium", "gpt56_luna_medium", "#E69F00", "-."),
    Condition("high", "Luna high", "gpt56_luna_high", "#009E73", "-"),
)
VERSIONS = (("one_shot", "One-shot"), ("repaired", "Repaired"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot full-pool reliability, certification efficiency, and repair effects."
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for PDF and PNG figures.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_rows = {condition.key: load_candidate_rows(condition) for condition in CONDITIONS}
    method_rows = {condition.key: load_method_rows(condition) for condition in CONDITIONS}

    generated: list[Path] = []
    generated.extend(plot_full_pool_ecdf(candidate_rows, output_dir))
    generated.extend(plot_candidate_quality_summary(candidate_rows, output_dir))
    generated.extend(plot_certification_frontier(method_rows, output_dir))
    generated.extend(plot_repair_transitions(candidate_rows, output_dir))
    for path in generated:
        print(f"Saved {relative_display(path)}")
    return 0


def load_candidate_rows(condition: Condition) -> list[dict[str, str]]:
    path = run_root(condition) / "candidate_results.csv"
    rows = read_csv(path)
    require_columns(
        rows,
        path,
        {
            "task_id",
            "candidate_version",
            "full_failures",
            "full_fail_rate",
            "oracle_good",
        },
    )
    return rows


def load_method_rows(condition: Condition) -> list[dict[str, str]]:
    path = run_root(condition) / "method_summary.csv"
    rows = read_csv(path)
    require_columns(
        rows,
        path,
        {
            "candidate_version",
            "difficulty",
            "method",
            "available_candidates",
            "selected_candidates",
            "false_selections",
            "sensitivity_to_oracle_good",
            "operational_certification_draws",
        },
    )
    return rows


def run_root(condition: Condition) -> Path:
    return REPO_ROOT / "outputs" / "runs" / f"paper1_{condition.slug}_paired_exhaustive_v1"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"Missing frozen benchmark table: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require_columns(rows: list[dict[str, str]], path: Path, required: set[str]) -> None:
    if not rows:
        raise SystemExit(f"Frozen benchmark table is empty: {path}")
    missing = required - set(rows[0])
    if missing:
        raise SystemExit(f"{path} is missing columns: {', '.join(sorted(missing))}")


def plot_full_pool_ecdf(
    candidate_rows: dict[str, list[dict[str, str]]],
    output_dir: Path,
) -> list[Path]:
    configure_style()
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), sharex=True, sharey=True)
    for axis, (version, version_label) in zip(axes, VERSIONS):
        for condition in CONDITIONS:
            values = sorted(
                float(row["full_fail_rate"])
                for row in candidate_rows[condition.key]
                if row["candidate_version"] == version
            )
            if not values:
                raise SystemExit(f"No {version} candidates for {condition.label}")
            unique_values, cumulative = compact_ecdf(values)
            axis.step(
                unique_values,
                cumulative,
                where="post",
                color=condition.color,
                linestyle=condition.linestyle,
                linewidth=2.1,
                label=condition.label,
            )
        axis.axvline(0.30, color="#CC3311", linestyle=":", linewidth=1.7)
        axis.set_title(version_label, fontweight="bold", fontsize=15)
        axis.set_xlabel("Exhaustive full-pool failure rate", fontsize=15)
        axis.set_xlim(-0.015, 1.0)
        axis.set_ylim(0.50, 1.005)
        axis.grid(alpha=0.18)
        axis.tick_params(axis="both", labelsize=15)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_ylabel("Cumulative fraction of candidates", fontsize=15)
    axes[1].annotate(
        r"$q_0=0.30$",
        xy=(0.30, 0.515),
        xytext=(0.335, 0.54),
        color="#AA2200",
        fontsize=16,
        arrowprops={"arrowstyle": "-", "color": "#AA2200", "lw": 0.8},
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=4,
        frameon=False,
        fontsize=15,
    )
    figure.tight_layout(rect=(0, 0.15, 1, 1))
    return save_figure_pair(figure, output_dir / "model_effort_full_pool_ecdf")


def compact_ecdf(values: list[float]) -> tuple[list[float], list[float]]:
    unique: list[float] = []
    cumulative: list[float] = []
    total = len(values)
    for index, value in enumerate(values, start=1):
        if unique and value == unique[-1]:
            cumulative[-1] = index / total
        else:
            unique.append(value)
            cumulative.append(index / total)
    return unique, cumulative


def plot_candidate_quality_summary(
    candidate_rows: dict[str, list[dict[str, str]]],
    output_dir: Path,
) -> list[Path]:
    """Turn the three quality columns in Table 2 into paired comparisons."""
    configure_style()
    summaries: dict[str, dict[str, dict[str, float]]] = {}
    for condition in CONDITIONS:
        summaries[condition.key] = {}
        for version, _ in VERSIONS:
            selected = [
                row
                for row in candidate_rows[condition.key]
                if row["candidate_version"] == version
            ]
            if not selected:
                raise SystemExit(f"No {version} candidates for {condition.label}")
            summaries[condition.key][version] = {
                "perfect": sum(int(row["full_failures"]) == 0 for row in selected)
                / len(selected),
                "oracle_good": sum(row["oracle_good"].lower() == "true" for row in selected)
                / len(selected),
                "mean_fail": sum(float(row["full_fail_rate"]) for row in selected)
                / len(selected),
            }

    panels = (
        ("perfect", "Full-pool perfect", (0.50, 0.86), "Higher is better →"),
        ("oracle_good", r"Oracle-good ($p_{cert}<0.30$)", (0.72, 0.99), "Higher is better →"),
        ("mean_fail", "Mean full-pool failure rate", (0.0, 0.23), "← Lower is better"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(11.2, 4.65), sharey=True)
    positions = list(range(len(CONDITIONS)))
    for axis, (metric, title, limits, direction) in zip(axes, panels):
        for position, condition in zip(positions, CONDITIONS):
            one_shot = summaries[condition.key]["one_shot"][metric]
            repaired = summaries[condition.key]["repaired"][metric]
            axis.plot(
                [one_shot, repaired],
                [position, position],
                color="0.68",
                linewidth=2.0,
                zorder=1,
            )
            axis.scatter(
                one_shot,
                position,
                facecolor="white",
                edgecolor="#555555",
                marker="o",
                s=60,
                linewidth=1.6,
                zorder=3,
            )
            axis.scatter(
                repaired,
                position,
                color="#0072B2",
                marker="D",
                s=48,
                edgecolor="white",
                linewidth=0.6,
                zorder=4,
            )
        axis.set_title(title, fontweight="bold", fontsize=10)
        axis.set_xlim(*limits)
        axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.grid(axis="x", alpha=0.20)
        axis.set_xlabel(direction, fontsize=9)
        axis.set_yticks(positions, [condition.label for condition in CONDITIONS])
        axis.invert_yaxis()

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#555555",
            markeredgewidth=1.6,
            linestyle="None",
            markersize=7,
            label="One-shot",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            markerfacecolor="#0072B2",
            markeredgecolor="white",
            linestyle="None",
            markersize=7,
            label="Repaired",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        "Candidate quality improves with model strength and repair",
        fontweight="bold",
        y=1.02,
    )
    figure.tight_layout(rect=(0, 0.10, 1, 0.96))
    return save_figure_pair(figure, output_dir / "model_effort_candidate_quality_summary")


def plot_certification_frontier(
    method_rows: dict[str, list[dict[str, str]]],
    output_dir: Path,
) -> list[Path]:
    configure_style()
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 4.55), sharex=True, sharey=True)
    annotation_offsets = {
        ("one_shot", "nano"): (5, -14),
        ("one_shot", "low"): (5, -13),
        ("one_shot", "medium"): (5, 5),
        ("one_shot", "high"): (5, 7),
        ("repaired", "nano"): (5, -14),
        ("repaired", "low"): (5, 7),
        ("repaired", "medium"): (5, -14),
        ("repaired", "high"): (5, 7),
    }
    for axis, (version, version_label) in zip(axes, VERSIONS):
        for condition in CONDITIONS:
            mixture = overall_method_row(method_rows[condition.key], version, "mixture")
            fixed = overall_method_row(method_rows[condition.key], version, "fixed_sample")
            mix_x = average_draws(mixture)
            fixed_x = average_draws(fixed)
            mix_y = float(mixture["sensitivity_to_oracle_good"])
            fixed_y = float(fixed["sensitivity_to_oracle_good"])
            axis.plot(
                [mix_x, fixed_x],
                [mix_y, fixed_y],
                color=condition.color,
                alpha=0.50,
                linewidth=1.4,
                zorder=1,
            )
            axis.scatter(
                mix_x,
                mix_y,
                color=condition.color,
                marker="o",
                s=58,
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
            axis.scatter(
                fixed_x,
                fixed_y,
                facecolor="white",
                edgecolor=condition.color,
                marker="s",
                s=58,
                linewidth=1.6,
                zorder=3,
            )
            false_count = int(mixture["false_selections"])
            axis.annotate(
                f"F={false_count}",
                (mix_x, mix_y),
                xytext=annotation_offsets[(version, condition.key)],
                textcoords="offset points",
                fontsize=7.5,
                color=condition.color,
            )
        axis.set_title(version_label, fontweight="bold")
        axis.set_xlabel("Average certification draws per candidate")
        axis.set_xlim(8, 50)
        axis.set_ylim(0.945, 0.995)
        axis.grid(alpha=0.18)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("Sensitivity to oracle-good candidates")
    condition_handles = [
        Line2D([0], [0], color=c.color, linewidth=2.5, label=c.label) for c in CONDITIONS
    ]
    method_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="0.35",
            markerfacecolor="0.35",
            linestyle="None",
            markersize=7,
            label="Mixture",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="0.35",
            markerfacecolor="white",
            linestyle="None",
            markersize=7,
            label="Fixed sample (48 draws)",
        ),
    ]
    figure.legend(
        [*condition_handles, *method_handles],
        [handle.get_label() for handle in [*condition_handles, *method_handles]],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.045),
        ncol=6,
        frameon=False,
        fontsize=8.3,
    )
    figure.suptitle(
        "Anytime mixture retains high sensitivity with far fewer tests",
        fontweight="bold",
        y=1.02,
    )
    figure.text(
        0.5,
        0.055,
        "F = realized false selections among exact-null candidates",
        ha="center",
        fontsize=8,
        color="0.35",
    )
    figure.tight_layout(rect=(0, 0.12, 1, 0.96))
    return save_figure_pair(figure, output_dir / "model_effort_certification_frontier")


def overall_method_row(
    rows: list[dict[str, str]],
    version: str,
    method: str,
) -> dict[str, str]:
    matches = [
        row
        for row in rows
        if row["candidate_version"] == version
        and row["difficulty"] == "Overall"
        and row["method"] == method
    ]
    if len(matches) != 1:
        raise SystemExit(f"Expected one Overall {version}/{method} row, found {len(matches)}")
    return matches[0]


def average_draws(row: dict[str, str]) -> float:
    return float(row["operational_certification_draws"]) / int(row["available_candidates"])


def plot_repair_transitions(
    candidate_rows: dict[str, list[dict[str, str]]],
    output_dir: Path,
) -> list[Path]:
    configure_style()
    labels: list[str] = []
    gain_rates: list[float] = []
    loss_rates: list[float] = []
    gain_counts: list[int] = []
    loss_counts: list[int] = []
    unchanged_counts: list[int] = []
    totals: list[int] = []
    for condition in CONDITIONS:
        by_key = {
            (row["task_id"], row["candidate_version"]): row
            for row in candidate_rows[condition.key]
        }
        task_ids = sorted(
            {task_id for task_id, version in by_key if version == "one_shot"}
            & {task_id for task_id, version in by_key if version == "repaired"}
        )
        gain = loss = unchanged = 0
        for task_id in task_ids:
            before = int(by_key[(task_id, "one_shot")]["full_failures"]) == 0
            after = int(by_key[(task_id, "repaired")]["full_failures"]) == 0
            if not before and after:
                gain += 1
            elif before and not after:
                loss += 1
            else:
                unchanged += 1
        labels.append(condition.label)
        totals.append(len(task_ids))
        gain_counts.append(gain)
        loss_counts.append(loss)
        unchanged_counts.append(unchanged)
        gain_rates.append(gain / len(task_ids))
        loss_rates.append(-loss / len(task_ids))

    figure, axis = plt.subplots(figsize=(8.2, 4.55))
    positions = list(range(len(labels)))
    axis.barh(positions, loss_rates, color="#D55E00", alpha=0.88, label="Perfect → imperfect")
    axis.barh(positions, gain_rates, color="#009E73", alpha=0.88, label="Imperfect → perfect")
    for index, (gain_rate, loss_rate, gain, loss, unchanged, total) in enumerate(
        zip(gain_rates, loss_rates, gain_counts, loss_counts, unchanged_counts, totals)
    ):
        axis.text(
            gain_rate + 0.0025,
            index,
            f"+{gain} ({gain/total:.1%})",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#006B4F",
        )
        axis.text(
            loss_rate - 0.0025,
            index,
            f"−{loss} ({loss/total:.1%})",
            va="center",
            ha="right",
            fontsize=8.5,
            color="#A13F00",
        )
        axis.text(
            0.002,
            index - 0.27,
            f"unchanged: {unchanged:,}",
            va="center",
            ha="left",
            fontsize=7.5,
            color="0.35",
        )
    axis.axvline(0, color="0.25", linewidth=0.9)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlim(-0.09, 0.155)
    axis.xaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_xlabel("Share of paired tasks changing perfect-status after repair")
    axis.set_title(
        "Repair helps on net, with diminishing gains for stronger generators",
        fontweight="bold",
    )
    axis.grid(axis="x", alpha=0.18)
    axis.legend(loc="lower right", frameon=False, fontsize=8.5)
    figure.tight_layout()
    return save_figure_pair(figure, output_dir / "model_effort_repair_transitions")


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


def relative_display(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
