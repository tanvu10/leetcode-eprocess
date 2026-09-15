from __future__ import annotations

import random
from statistics import mean, median
from typing import Any

from .evalues import compute_binomial_lr_log_evalue, exp_or_boundary, should_stop_log


DEFAULT_FAILURE_PROBABILITIES = (0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60)


def simulate_certification_sequence(
    *,
    p_fail: float,
    rng: random.Random,
    batch_size: int,
    max_batches: int,
    q0: float,
    q1: float,
    alpha: float,
) -> dict[str, Any]:
    if not 0 <= p_fail <= 1:
        raise ValueError("p_fail must be in [0, 1]")
    if batch_size < 1 or max_batches < 1:
        raise ValueError("batch_size and max_batches must be >= 1")

    log_M = 0.0
    total_draws = 0
    total_failures = 0

    for batch_index in range(1, max_batches + 1):
        z_fail = sum(1 for _ in range(batch_size) if rng.random() < p_fail)
        total_failures += z_fail
        total_draws += batch_size
        log_M += compute_binomial_lr_log_evalue(z_fail, batch_size, q0, q1)
        if should_stop_log(log_M, alpha):
            return {
                "certified": True,
                "stop_reason": "threshold_crossed",
                "stop_batch": batch_index,
                "stop_draws": total_draws,
                "total_failures": total_failures,
                "final_log_M": log_M,
                "final_M": exp_or_boundary(log_M),
            }

    return {
        "certified": False,
        "stop_reason": "max_batches_reached",
        "stop_batch": max_batches,
        "stop_draws": total_draws,
        "total_failures": total_failures,
        "final_log_M": log_M,
        "final_M": exp_or_boundary(log_M),
    }


def simulate_certification_grid(
    *,
    failure_probabilities: list[float] | tuple[float, ...] = DEFAULT_FAILURE_PROBABILITIES,
    trials: int = 50_000,
    seed: int = 20260712,
    batch_size: int = 16,
    max_batches: int = 3,
    q0: float = 0.30,
    q1: float = 0.10,
    alpha: float = 0.10,
) -> list[dict[str, Any]]:
    if trials < 1:
        raise ValueError("trials must be >= 1")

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
                q1=q1,
                alpha=alpha,
            )
            for _ in range(trials)
        ]
        certified_count = sum(1 for outcome in outcomes if outcome["certified"])
        stop_draws = [int(outcome["stop_draws"]) for outcome in outcomes]
        stop_draw_values = [batch_size * batch_index for batch_index in range(1, max_batches + 1)]
        certification_probability = certified_count / trials
        certification_probability_se = _binomial_standard_error(certification_probability, trials)
        monte_carlo_tolerance = 3.0 * certification_probability_se
        row = {
            "p_fail": p_fail,
            "trials": trials,
            "certification_probability": certification_probability,
            "certification_probability_se": certification_probability_se,
            "monte_carlo_tolerance": monte_carlo_tolerance,
            "average_tests_used": mean(stop_draws),
            "median_tests_used": median(stop_draws),
            "mean_failure_rate_observed": sum(int(outcome["total_failures"]) for outcome in outcomes)
            / sum(stop_draws),
            "passes_alpha_check": p_fail < q0 or certification_probability <= alpha + monte_carlo_tolerance,
        }
        for stop_draw in stop_draw_values:
            row[f"prob_stop_after_{stop_draw}_draws"] = stop_draws.count(stop_draw) / trials
        rows.append(row)
    return rows


def _binomial_standard_error(rate: float, n: int) -> float:
    return (rate * (1.0 - rate) / n) ** 0.5
