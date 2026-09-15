import math

from leetcode_eprocess.evalues import (
    binomial_lower_tail_pvalue,
    compute_binomial_lr_evalue,
    compute_binomial_lr_log_evalue,
    should_stop,
    should_stop_log,
    update_eprocess,
    update_log_eprocess,
)

def test_evalue_zero_fail_grows_against_bad_failure_rate():
    e = compute_binomial_lr_evalue(z_fail=0, m=8, q0=0.30, q1=0.10)
    assert e > 1
    assert update_eprocess(1.0, e) == e
    assert should_stop(10.0, 0.1)

def test_log_evalue_matches_raw_evalue_and_log_stopping():
    log_e = compute_binomial_lr_log_evalue(z_fail=1, m=16, q0=0.30, q1=0.10)
    e = compute_binomial_lr_evalue(z_fail=1, m=16, q0=0.30, q1=0.10)

    assert math.exp(log_e) == e
    assert update_log_eprocess(0.0, log_e) == log_e
    assert should_stop_log(math.log(10.0), 0.1)

def test_exact_binomial_lower_tail_pvalue_for_fixed_sample_certification():
    assert binomial_lower_tail_pvalue(z_fail=9, m=48, q0=0.30) < 0.10
    assert binomial_lower_tail_pvalue(z_fail=10, m=48, q0=0.30) > 0.10
