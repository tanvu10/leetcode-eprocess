from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .evalues import exp_or_boundary, should_stop_log, update_log_mixture_eprocess
from .jsonio import read_jsonl


def load_failure_path(path: str | Path) -> list[int]:
    rows = read_jsonl(path)
    failures = []
    for expected_draw_index, row in enumerate(rows, start=1):
        if int(row.get("draw_index", expected_draw_index)) != expected_draw_index:
            raise ValueError("certification outcome draw_index values must be consecutive and one-based")
        failures.append(_validate_failure(row.get("failure")))
    return failures


def analyze_certification_outcomes(
    failures: Sequence[int],
    *,
    q0: float,
    alpha: float,
    q1_grid: Sequence[float],
    mixture_weights: Sequence[float],
    initial_capital: float = 1.0,
) -> dict[str, Any]:
    if not failures:
        raise ValueError("failures must contain at least one observation")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be > 0")

    normalized_failures = [_validate_failure(value) for value in failures]
    q1_values = [float(value) for value in q1_grid]
    weights = [float(value) for value in mixture_weights]
    component_log_M = [math.log(initial_capital)] * len(q1_values)
    component_crossing_times: list[int | None] = [None] * len(q1_values)
    mixture_crossing_time = None
    cumulative_failures = 0
    paths = []

    for draw_index, failure in enumerate(normalized_failures, start=1):
        cumulative_failures += failure
        component_log_M, mixture_log_M = update_log_mixture_eprocess(
            component_log_M,
            z_fail=failure,
            m=1,
            q0=q0,
            q1_grid=q1_values,
            weights=weights,
        )
        for component_index, component_value in enumerate(component_log_M):
            if component_crossing_times[component_index] is None and should_stop_log(component_value, alpha):
                component_crossing_times[component_index] = draw_index
        if mixture_crossing_time is None and should_stop_log(mixture_log_M, alpha):
            mixture_crossing_time = draw_index

        best_component_index = max(range(len(q1_values)), key=component_log_M.__getitem__)
        best_component_log_M = component_log_M[best_component_index]
        log_regret = best_component_log_M - mixture_log_M
        paths.append(
            {
                "draw_index": draw_index,
                "failure": failure,
                "cumulative_failures": cumulative_failures,
                "component_log_M": list(component_log_M),
                "mixture_log_M": mixture_log_M,
                "best_component_q1": q1_values[best_component_index],
                "best_component_log_M": best_component_log_M,
                "log_regret_to_best_grid": log_regret,
                "theoretical_log_regret_bound": -math.log(weights[best_component_index]),
            }
        )

    best_grid_index = _best_grid_index(component_crossing_times)
    final_mixture_log_M = paths[-1]["mixture_log_M"]
    component_results = [
        {
            "q1": q1,
            "weight": weight,
            "certified": crossing_time is not None,
            "crossing_time": crossing_time,
            "final_log_M": final_log_M,
            "final_M": exp_or_boundary(final_log_M),
        }
        for q1, weight, crossing_time, final_log_M in zip(
            q1_values,
            weights,
            component_crossing_times,
            component_log_M,
        )
    ]
    return {
        "q0": q0,
        "alpha": alpha,
        "q1_grid": q1_values,
        "mixture_weights": weights,
        "initial_capital": initial_capital,
        "total_draws": len(normalized_failures),
        "total_failures": cumulative_failures,
        "component_results": component_results,
        "component_crossing_times": component_crossing_times,
        "mixture_certified": mixture_crossing_time is not None,
        "mixture_crossing_time": mixture_crossing_time,
        "mixture_final_log_M": final_mixture_log_M,
        "mixture_final_M": exp_or_boundary(final_mixture_log_M),
        "best_grid_q1": q1_values[best_grid_index] if best_grid_index is not None else None,
        "best_grid_crossing_time": (
            component_crossing_times[best_grid_index] if best_grid_index is not None else None
        ),
        "maximum_log_regret": max(row["log_regret_to_best_grid"] for row in paths),
        "regret_bound_holds": all(
            row["log_regret_to_best_grid"] <= row["theoretical_log_regret_bound"] + 1e-12
            for row in paths
        ),
        "paths": paths,
    }


def analyze_certification_file(
    path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    return analyze_certification_outcomes(load_failure_path(path), **kwargs)


def _validate_failure(value: Any) -> int:
    if value not in (0, 1, False, True):
        raise ValueError("failure observations must be binary values in {0, 1}")
    return int(value)


def _best_grid_index(crossing_times: Sequence[int | None]) -> int | None:
    observed = [
        (crossing_time, index)
        for index, crossing_time in enumerate(crossing_times)
        if crossing_time is not None
    ]
    return min(observed)[1] if observed else None
