from leetcode_eprocess.evalues import compute_binomial_lr_evalue, should_stop, update_eprocess

def test_evalue_zero_fail_grows_against_bad_failure_rate():
    e = compute_binomial_lr_evalue(z_fail=0, m=8, q0=0.30, q1=0.10)
    assert e > 1
    assert update_eprocess(1.0, e) == e
    assert should_stop(10.0, 0.1)

