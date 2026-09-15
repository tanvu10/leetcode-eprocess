from __future__ import annotations
import math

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
