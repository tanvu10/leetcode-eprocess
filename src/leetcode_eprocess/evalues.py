from __future__ import annotations
import math
from collections.abc import Sequence

LOG_FLOAT_MAX = math.log(float("1.7976931348623157e308"))
LOG_FLOAT_MIN = math.log(float("5e-324"))

def compute_binomial_lr_evalue(z_fail: int, m: int, q0: float, q1: float) -> float:
    return exp_or_boundary(compute_binomial_lr_log_evalue(z_fail, m, q0, q1))

def compute_binomial_lr_log_evalue(z_fail: int, m: int, q0: float, q1: float) -> float:
    if m < 1 or not 0 <= z_fail <= m:
        raise ValueError("Need m >= 1 and 0 <= z_fail <= m")
    if not 0 <= q1 < q0 <= 1:
        raise ValueError("Need 0 <= q1 < q0 <= 1")
    if q1 == 0.0:
        if z_fail != 0:
            return -math.inf
        return math.inf if q0 == 1.0 else -m * math.log1p(-q0)
    if q0 == 1.0:
        if z_fail == m:
            return m * math.log(q1)
        return math.inf
    return z_fail * (math.log(q1) - math.log(q0)) + (m - z_fail) * (math.log1p(-q1) - math.log1p(-q0))

def update_eprocess(prev_M: float, e_t: float) -> float:
    return prev_M * e_t

def update_log_eprocess(prev_log_M: float, log_e_t: float) -> float:
    return prev_log_M + log_e_t

def exp_or_boundary(log_value: float) -> float:
    if log_value == math.inf:
        return math.inf
    if log_value == -math.inf:
        return 0.0
    if log_value > LOG_FLOAT_MAX:
        return math.inf
    if log_value < LOG_FLOAT_MIN:
        return 0.0
    return math.exp(log_value)

def should_stop(M_t: float, alpha: float) -> bool:
    return M_t >= 1.0 / alpha

def should_stop_log(log_M_t: float, alpha: float) -> bool:
    return log_M_t >= math.log(1.0 / alpha)

def binomial_lower_tail_pvalue(z_fail: int, m: int, q0: float) -> float:
    if m < 1 or not 0 <= z_fail <= m:
        raise ValueError("Need m >= 1 and 0 <= z_fail <= m")
    if not 0 <= q0 <= 1:
        raise ValueError("q0 must be in [0, 1]")
    if q0 == 0.0:
        return 1.0
    if q0 == 1.0:
        return 1.0 if z_fail == m else 0.0
    return sum(math.comb(m, k) * (q0 ** k) * ((1.0 - q0) ** (m - k)) for k in range(z_fail + 1))

def bernoulli_kl_divergence(p: float, q: float) -> float:
    if not 0 <= p <= 1 or not 0 <= q <= 1:
        raise ValueError("p and q must be in [0, 1]")
    if p == q:
        return 0.0
    if q == 0.0 or q == 1.0:
        return math.inf
    if p == 0.0:
        return -math.log1p(-q)
    if p == 1.0:
        return -math.log(q)
    return p * (math.log(p) - math.log(q)) + (1.0 - p) * (math.log1p(-p) - math.log1p(-q))

def bernoulli_lr_expected_log_growth(p: float, q0: float, q1: float) -> float:
    if not 0 <= q1 < q0 <= 1:
        raise ValueError("Need 0 <= q1 < q0 <= 1")
    kl_p_q0 = bernoulli_kl_divergence(p, q0)
    kl_p_q1 = bernoulli_kl_divergence(p, q1)
    if kl_p_q0 == math.inf and kl_p_q1 == math.inf:
        raise ValueError("expected log growth is undefined at these boundary values")
    return kl_p_q0 - kl_p_q1

def logsumexp(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("values must contain at least one number")
    if any(math.isnan(value) for value in values):
        raise ValueError("values must not contain NaN")
    maximum = max(values)
    if maximum == math.inf:
        return math.inf
    if maximum == -math.inf:
        return -math.inf
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))

def compute_log_mixture(component_log_values: Sequence[float], weights: Sequence[float]) -> float:
    _validate_mixture_inputs(component_log_values, weights)
    return logsumexp([
        math.log(weight) + component_log_value
        for component_log_value, weight in zip(component_log_values, weights)
    ])

def update_log_mixture_eprocess(
    prev_component_log_values: Sequence[float],
    *,
    z_fail: int,
    m: int,
    q0: float,
    q1_grid: Sequence[float],
    weights: Sequence[float],
) -> tuple[list[float], float]:
    if len(prev_component_log_values) != len(q1_grid):
        raise ValueError("prev_component_log_values and q1_grid must have the same length")
    _validate_mixture_inputs(prev_component_log_values, weights)
    component_log_values = [
        update_log_eprocess(
            prev_log_M,
            compute_binomial_lr_log_evalue(z_fail, m, q0, q1),
        )
        for prev_log_M, q1 in zip(prev_component_log_values, q1_grid)
    ]
    return component_log_values, compute_log_mixture(component_log_values, weights)

def _validate_mixture_inputs(component_log_values: Sequence[float], weights: Sequence[float]) -> None:
    if not component_log_values:
        raise ValueError("component_log_values must contain at least one value")
    if len(component_log_values) != len(weights):
        raise ValueError("component_log_values and weights must have the same length")
    if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError("weights must be finite and > 0")
    if not math.isclose(sum(weights), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("weights must sum to 1")
