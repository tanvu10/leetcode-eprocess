from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import mean, median
from typing import Any

from .evalues import exp_or_boundary, should_stop_log, update_log_mixture_eprocess


DEFAULT_FAILURE_PROBABILITIES = (0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60)


def simulate_certification_sequence(
    *,
    p_fail: float,
    rng: random.Random,
    batch_size: int,
    max_batches: int,
    q0: float,
    alpha: float,
    q1: float | None = None,
    q1_grid: Sequence[float] | None = None,
    mixture_weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    if not 0 <= p_fail <= 1:
        raise ValueError("p_fail must be in [0, 1]")
    if batch_size < 1 or max_batches < 1:
        raise ValueError("batch_size and max_batches must be >= 1")
    q1_values, weights = _resolve_mixture(q1=q1, q1_grid=q1_grid, mixture_weights=mixture_weights)

    max_draws = batch_size * max_batches
    failure_path = [int(rng.random() < p_fail) for _ in range(max_draws)]
    component_log_M = [0.0] * len(q1_values)
    component_crossing_times: list[int | None] = [None] * len(q1_values)
    mixture_crossing_time = None
    mixture_log_M = 0.0
    mixture_log_M_at_crossing = None
    failures_at_mixture_crossing = None

    for batch_index in range(max_batches):
        start = batch_index * batch_size
        end = start + batch_size
        z_fail = sum(failure_path[start:end])
        component_log_M, mixture_log_M = update_log_mixture_eprocess(
            component_log_M,
            z_fail=z_fail,
            m=batch_size,
            q0=q0,
            q1_grid=q1_values,
            weights=weights,
        )
        draw_index = end
        for component_index, component_value in enumerate(component_log_M):
            if component_crossing_times[component_index] is None and should_stop_log(component_value, alpha):
                component_crossing_times[component_index] = draw_index
        if mixture_crossing_time is None and should_stop_log(mixture_log_M, alpha):
            mixture_crossing_time = draw_index
            mixture_log_M_at_crossing = mixture_log_M
            failures_at_mixture_crossing = sum(failure_path[:draw_index])

    best_grid_crossing_time = _minimum_crossing_time(component_crossing_times)
    mixture_stop_draws = mixture_crossing_time or max_draws
    legacy_final_log_M = mixture_log_M_at_crossing if mixture_log_M_at_crossing is not None else mixture_log_M
    legacy_total_failures = failures_at_mixture_crossing if failures_at_mixture_crossing is not None else sum(failure_path)
    return {
        "q1_grid": q1_values,
        "mixture_weights": weights,
        "total_draws": max_draws,
        "path_total_failures": sum(failure_path),
        "component_certified": [crossing_time is not None for crossing_time in component_crossing_times],
        "component_crossing_times": component_crossing_times,
        "component_final_log_M": component_log_M,
        "mixture_certified": mixture_crossing_time is not None,
        "mixture_crossing_time": mixture_crossing_time,
        "mixture_final_log_M": mixture_log_M,
        "best_grid_crossing_time": best_grid_crossing_time,
        # Legacy aliases preserve the original single-q1 simulator contract.
        "certified": mixture_crossing_time is not None,
        "stop_reason": "threshold_crossed" if mixture_crossing_time is not None else "max_batches_reached",
        "stop_batch": mixture_stop_draws // batch_size,
        "stop_draws": mixture_stop_draws,
        "total_failures": legacy_total_failures,
        "final_log_M": legacy_final_log_M,
        "final_M": exp_or_boundary(legacy_final_log_M),
    }


def simulate_certification_grid(
    *,
    failure_probabilities: list[float] | tuple[float, ...] = DEFAULT_FAILURE_PROBABILITIES,
    trials: int = 50_000,
    seed: int = 20260712,
    batch_size: int = 16,
    max_batches: int = 3,
    q0: float = 0.30,
    alpha: float = 0.10,
    q1: float | None = None,
    q1_grid: Sequence[float] | None = None,
    mixture_weights: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    if trials < 1:
        raise ValueError("trials must be >= 1")
    q1_values, weights = _resolve_mixture(q1=q1, q1_grid=q1_grid, mixture_weights=mixture_weights)
    max_draws = batch_size * max_batches

    rows = []
    for p_fail in failure_probabilities:
        rng = random.Random(f"{seed}:p={p_fail}")
        outcomes = [
            simulate_certification_sequence(
                p_fail=p_fail,
                rng=rng,
                batch_size=batch_size,
                max_batches=max_batches,
                q0=q0,
                q1_grid=q1_values,
                mixture_weights=weights,
                alpha=alpha,
            )
            for _ in range(trials)
        ]
        mixture_crossing_times = [outcome["mixture_crossing_time"] for outcome in outcomes]
        component_crossing_times = [
            [outcome["component_crossing_times"][index] for outcome in outcomes]
            for index in range(len(q1_values))
        ]
        best_grid_crossing_times = [outcome["best_grid_crossing_time"] for outcome in outcomes]
        mixture_certified_count = sum(crossing_time is not None for crossing_time in mixture_crossing_times)
        mixture_probability = mixture_certified_count / trials
        mixture_probability_se = _binomial_standard_error(mixture_probability, trials)
        monte_carlo_tolerance = 3.0 * mixture_probability_se
        mixture_stop_draws = [_censored_time(value, max_draws) for value in mixture_crossing_times]
        row = {
            "p_fail": p_fail,
            "trials": trials,
            "q1_grid": q1_values,
            "mixture_weights": weights,
            "certification_probability_mix": mixture_probability,
            "certification_probability_mix_se": mixture_probability_se,
            "certification_probability_by_q1": [
                sum(value is not None for value in values) / trials
                for values in component_crossing_times
            ],
            "mean_tau_mix": mean(mixture_stop_draws),
            "median_tau_mix": median(mixture_stop_draws),
            "mean_tau_by_q1": [
                mean(_censored_time(value, max_draws) for value in values)
                for values in component_crossing_times
            ],
            "median_tau_by_q1": [
                median(_censored_time(value, max_draws) for value in values)
                for values in component_crossing_times
            ],
            "mean_tau_best_grid": mean(_censored_time(value, max_draws) for value in best_grid_crossing_times),
            "median_tau_best_grid": median(_censored_time(value, max_draws) for value in best_grid_crossing_times),
            "noncertification_rate_mix": 1.0 - mixture_probability,
            "noncertification_rate_by_q1": [
                sum(value is None for value in values) / trials
                for values in component_crossing_times
            ],
            "monte_carlo_tolerance": monte_carlo_tolerance,
            "mean_failure_rate_observed": sum(int(outcome["path_total_failures"]) for outcome in outcomes)
            / (trials * max_draws),
            "passes_alpha_check": p_fail < q0 or mixture_probability <= alpha + monte_carlo_tolerance,
            # Legacy aliases retain compatibility with existing reports.
            "certification_probability": mixture_probability,
            "certification_probability_se": mixture_probability_se,
            "average_tests_used": mean(mixture_stop_draws),
            "median_tests_used": median(mixture_stop_draws),
        }
        for stop_draw in range(batch_size, max_draws + 1, batch_size):
            row[f"prob_stop_after_{stop_draw}_draws"] = mixture_stop_draws.count(stop_draw) / trials
        rows.append(row)
    return rows


def _resolve_mixture(
    *,
    q1: float | None,
    q1_grid: Sequence[float] | None,
    mixture_weights: Sequence[float] | None,
) -> tuple[list[float], list[float]]:
    if q1 is not None and q1_grid is not None:
        raise ValueError("Specify either q1 or q1_grid, not both")
    if q1_grid is None:
        q1_values = [0.10 if q1 is None else float(q1)]
        if mixture_weights is not None:
            raise ValueError("mixture_weights requires q1_grid")
        weights = [1.0]
    else:
        q1_values = [float(value) for value in q1_grid]
        if mixture_weights is None:
            raise ValueError("mixture_weights is required with q1_grid")
        weights = [float(value) for value in mixture_weights]
    if not q1_values:
        raise ValueError("q1_grid must contain at least one value")
    if len(q1_values) != len(weights):
        raise ValueError("q1_grid and mixture_weights must have the same length")
    if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError("mixture_weights must be finite and > 0")
    if not math.isclose(sum(weights), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("mixture_weights must sum to 1")
    return q1_values, weights


def _minimum_crossing_time(crossing_times: Sequence[int | None]) -> int | None:
    observed = [value for value in crossing_times if value is not None]
    return min(observed) if observed else None


def _censored_time(crossing_time: int | None, max_draws: int) -> int:
    return crossing_time if crossing_time is not None else max_draws


def _binomial_standard_error(rate: float, n: int) -> float:
    return (rate * (1.0 - rate) / n) ** 0.5
