from __future__ import annotations

from collections import defaultdict
from statistics import mean, median
from typing import Any, Iterable


def summarize_method_results(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for difficulty in [None, *sorted({row.get("difficulty") for row in rows if row.get("difficulty")})]:
        selected = rows if difficulty is None else [row for row in rows if row.get("difficulty") == difficulty]
        grouped: dict[tuple[str | None, float | None], list[dict[str, Any]]] = defaultdict(list)
        for row in selected:
            method = row.get("method")
            component_q1 = row.get("q1") if method == "fixed_q1" else None
            grouped[(method, component_q1)].append(row)
        for (method, q1), group in sorted(grouped.items(), key=_method_group_sort_key):
            summaries.append(_summarize_method_group(group, difficulty=difficulty, method=method, q1=q1))
    return summaries


def summarize_task_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "overall": _summarize_task_group(rows, difficulty=None),
        "by_difficulty": [
            _summarize_task_group(
                [row for row in rows if row.get("difficulty") == difficulty],
                difficulty=difficulty,
            )
            for difficulty in sorted({row.get("difficulty") for row in rows if row.get("difficulty")})
        ],
    }


def _summarize_method_group(
    rows: list[dict[str, Any]],
    *,
    difficulty: str | None,
    method: str | None,
    q1: float | None,
) -> dict[str, Any]:
    completed = [row for row in rows if row.get("status") == "ok"]
    decisions = [bool(row["certified"]) for row in completed if row.get("certified") is not None]
    crossings = [float(row["crossing_time"]) for row in completed if row.get("crossing_time") is not None]
    audit_rates = [float(row["audit_fail_rate"]) for row in completed if row.get("audit_fail_rate") is not None]
    audit_failures = sum(int(row["audit_failures"]) for row in completed if row.get("audit_failures") is not None)
    audit_total = sum(int(row["audit_total"]) for row in completed if row.get("audit_total") is not None)
    return {
        "difficulty": difficulty or "all",
        "method": method,
        "q1": q1,
        "weight": _constant_or_none(row.get("weight") for row in completed),
        "task_count": len(rows),
        "completed_task_count": len(completed),
        "decision_count": len(decisions),
        "certification_count": sum(decisions),
        "certification_rate": _rate(sum(decisions), len(decisions)),
        "noncertification_rate": _rate(len(decisions) - sum(decisions), len(decisions)),
        "crossing_count": len(crossings),
        "mean_crossing_time_certified": mean(crossings) if crossings else None,
        "median_crossing_time_certified": median(crossings) if crossings else None,
        "mean_task_audit_fail_rate": mean(audit_rates) if audit_rates else None,
        "pooled_audit_failures": audit_failures,
        "pooled_audit_total": audit_total,
        "pooled_audit_fail_rate": _rate(audit_failures, audit_total),
    }


def _summarize_task_group(rows: list[dict[str, Any]], *, difficulty: str | None) -> dict[str, Any]:
    completed = [row for row in rows if row.get("status") == "ok"]
    decisions = [bool(row["mixture_certified"]) for row in completed if row.get("mixture_certified") is not None]
    crossings = [float(row["mixture_tau"]) for row in completed if row.get("mixture_tau") is not None]
    regrets = [float(row["maximum_log_regret"]) for row in completed if row.get("maximum_log_regret") is not None]
    regret_checks = [bool(row["regret_bound_holds"]) for row in completed if row.get("regret_bound_holds") is not None]
    audit_rates = [float(row["audit_fail_rate"]) for row in completed if row.get("audit_fail_rate") is not None]
    audit_failures = sum(int(row["audit_failures"]) for row in completed if row.get("audit_failures") is not None)
    audit_total = sum(int(row["audit_total"]) for row in completed if row.get("audit_total") is not None)
    return {
        "difficulty": difficulty or "all",
        "task_count": len(rows),
        "completed_task_count": len(completed),
        "mixture_certification_count": sum(decisions),
        "mixture_certification_rate": _rate(sum(decisions), len(decisions)),
        "mixture_noncertification_rate": _rate(len(decisions) - sum(decisions), len(decisions)),
        "mean_mixture_crossing_time_certified": mean(crossings) if crossings else None,
        "median_mixture_crossing_time_certified": median(crossings) if crossings else None,
        "mean_maximum_log_regret": mean(regrets) if regrets else None,
        "maximum_log_regret": max(regrets) if regrets else None,
        "regret_check_count": len(regret_checks),
        "regret_violation_count": sum(not value for value in regret_checks),
        "mean_task_audit_fail_rate": mean(audit_rates) if audit_rates else None,
        "pooled_audit_failures": audit_failures,
        "pooled_audit_total": audit_total,
        "pooled_audit_fail_rate": _rate(audit_failures, audit_total),
    }


def _method_group_sort_key(item):
    (method, q1), _ = item
    return (str(method), q1 is None, q1 if q1 is not None else 0.0)


def _constant_or_none(values: Iterable[Any]) -> Any:
    observed = {value for value in values if value is not None}
    return next(iter(observed)) if len(observed) == 1 else None


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
