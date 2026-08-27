from __future__ import annotations
import math

def compute_binomial_lr_evalue(z_fail: int, m: int, q0: float, q1: float) -> float:
    if m < 1 or not 0 <= z_fail <= m:
        raise ValueError("Need m >= 1 and 0 <= z_fail <= m")
    if not 0 <= q1 < q0 <= 1:
        raise ValueError("Need 0 <= q1 < q0 <= 1")
    if q1 == 0.0:
        if z_fail != 0:
            return 0.0
        return math.inf if q0 == 1.0 else 1.0 / ((1.0 - q0) ** m)
    if q0 == 1.0:
        if z_fail == m:
            return q1 ** m
        numerator = (q1 ** z_fail) * ((1.0 - q1) ** (m - z_fail))
        return math.inf if numerator > 0.0 else 0.0
    log_e = z_fail * (math.log(q1) - math.log(q0)) + (m - z_fail) * (math.log1p(-q1) - math.log1p(-q0))
    return math.exp(log_e)

def update_eprocess(prev_M: float, e_t: float) -> float:
    return prev_M * e_t

def should_stop(M_t: float, alpha: float) -> bool:
    return M_t >= 1.0 / alpha

