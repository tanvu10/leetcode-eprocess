from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

EBH_COLUMNS = [
    "task_id",
    "difficulty",
    "arm",
    "model",
    "seed",
    "status",
    "selected_attempt",
    "final_e_value",
    "final_log_e_value",
    "certificate_decision",
    "audit_failures",
    "audit_total",
    "audit_fail_rate",
    "ebh_eligible",
    "ebh_rank",
    "ebh_total_eligible",
    "ebh_alpha",
    "ebh_e_threshold_at_rank",
    "ebh_log_threshold_at_rank",
    "ebh_selected",
]


def apply_ebh(
    rows: list[dict[str, Any]],
    *,
    alpha: float = 0.10,
    arm: str = "repair_eprocess",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

    report_rows = []
    eligible = []
    for input_index, row in enumerate(rows):
        if row.get("arm") != arm:
            continue
        report_row = {column: row.get(column) for column in EBH_COLUMNS if not column.startswith("ebh_")}
        log_e = _row_log_e_value(row)
        is_eligible = log_e is not None and math.isfinite(log_e)
        report_row.update(
            {
                "ebh_eligible": is_eligible,
                "ebh_rank": None,
                "ebh_total_eligible": None,
                "ebh_alpha": alpha,
                "ebh_e_threshold_at_rank": None,
                "ebh_log_threshold_at_rank": None,
                "ebh_selected": False,
            }
        )
        report_rows.append(report_row)
        if is_eligible:
            eligible.append((len(report_rows) - 1, input_index, log_e))

    total = len(eligible)
    ranked = sorted(eligible, key=lambda item: (-item[2], item[1]))
    selected_count = 0
    for rank, (report_index, _input_index, log_e) in enumerate(ranked, start=1):
        threshold = total / (alpha * rank)
        log_threshold = math.log(threshold)
        report_rows[report_index].update(
            {
                "ebh_rank": rank,
                "ebh_total_eligible": total,
                "ebh_e_threshold_at_rank": threshold,
                "ebh_log_threshold_at_rank": log_threshold,
            }
        )
        if log_e >= log_threshold:
            selected_count = rank

    selected_indices = {report_index for report_index, _input_index, _log_e in ranked[:selected_count]}
    for report_index in selected_indices:
        report_rows[report_index]["ebh_selected"] = True
    for report_row in report_rows:
        if report_row["ebh_total_eligible"] is None:
            report_row["ebh_total_eligible"] = total

    raw_nominal = sum(1 for row in report_rows if _truthy(row.get("certificate_decision")))
    summary = {
        "alpha": alpha,
        "arm": arm,
        "total_rows_for_arm": len(report_rows),
        "eligible_e_values": total,
        "raw_nominal_certificates": raw_nominal,
        "ebh_certificates": selected_count,
        "ebh_selected_task_ids": [row.get("task_id") for row in report_rows if row.get("ebh_selected")],
        "procedure": "e-BH: sort e-values descending; select largest k with E_(k) >= m / (alpha * k).",
    }
    return report_rows, summary


def write_ebh_report(
    procedure_root: Path,
    rows: list[dict[str, Any]],
    *,
    alpha: float = 0.10,
    arm: str = "repair_eprocess",
    stem: str = "eprocess_ebh",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    report_rows, summary = apply_ebh(rows, alpha=alpha, arm=arm)
    procedure_root.mkdir(parents=True, exist_ok=True)
    (procedure_root / f"{stem}_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (procedure_root / f"{stem}_results.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in report_rows),
        encoding="utf-8",
    )
    selected = [row for row in report_rows if row.get("ebh_selected")]
    (procedure_root / f"{stem}_selected.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in selected),
        encoding="utf-8",
    )
    with (procedure_root / f"{stem}_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EBH_COLUMNS)
        writer.writeheader()
        writer.writerows({_csv_key: _csv_value(value) for _csv_key, value in row.items()} for row in report_rows)
    return report_rows, summary


def read_result_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"expected .jsonl or .csv results file, got {path}")


def _row_log_e_value(row: dict[str, Any]) -> float | None:
    log_e = _optional_float(row.get("final_log_e_value"))
    if log_e is not None:
        return log_e
    e_value = _optional_float(row.get("final_e_value"))
    if e_value is None or e_value <= 0:
        return None
    return math.log(e_value)


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() == "true"
    return bool(value)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value
