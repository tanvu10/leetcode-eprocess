import math
import random

from leetcode_eprocess.evalues import (
    bernoulli_kl_divergence,
    bernoulli_lr_expected_log_growth,
    binomial_lower_tail_pvalue,
    compute_binomial_lr_evalue,
    compute_binomial_lr_log_evalue,
    compute_log_mixture,
    exp_or_boundary,
    logsumexp,
    should_stop,
    should_stop_log,
    update_eprocess,
    update_log_eprocess,
    update_log_mixture_eprocess,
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

def test_single_component_mixture_matches_fixed_eprocess_at_every_step():
    fixed_log_M = 0.0
    component_log_M = [0.0]

    for failure in [0, 0, 1, 0, 1, 0, 0]:
        fixed_log_M += compute_binomial_lr_log_evalue(failure, 1, 0.30, 0.10)
        component_log_M, mixture_log_M = update_log_mixture_eprocess(
            component_log_M,
            z_fail=failure,
            m=1,
            q0=0.30,
            q1_grid=[0.10],
            weights=[1.0],
        )

        assert component_log_M == [fixed_log_M]
        assert mixture_log_M == fixed_log_M

def test_log_mixture_matches_direct_weighted_sum():
    component_log_values = [math.log(2.0), math.log(5.0), math.log(0.25)]
    weights = [0.2, 0.3, 0.5]

    direct = sum(weight * math.exp(value) for value, weight in zip(component_log_values, weights))
    mixture_log_value = compute_log_mixture(component_log_values, weights)

    assert math.isclose(math.exp(mixture_log_value), direct, rel_tol=1e-12)

def test_pathwise_mixture_regret_bound_for_arbitrary_binary_paths():
    rng = random.Random(20260917)
    q1_grid = [0.02, 0.05, 0.10, 0.20]

    for weights in ([0.10, 0.20, 0.30, 0.40], [0.25, 0.25, 0.25, 0.25]):
        for _ in range(50):
            component_log_M = [0.0] * len(q1_grid)
            for _ in range(rng.randint(1, 200)):
                component_log_M, mixture_log_M = update_log_mixture_eprocess(
                    component_log_M,
                    z_fail=rng.randint(0, 1),
                    m=1,
                    q0=0.30,
                    q1_grid=q1_grid,
                    weights=weights,
                )
                for index, component_log_value in enumerate(component_log_M):
                    assert component_log_value - mixture_log_M <= -math.log(weights[index]) + 1e-12
                if len(set(weights)) == 1:
                    regret_to_best = max(component_log_M) - mixture_log_M
                    assert regret_to_best <= math.log(len(q1_grid)) + 1e-12

def test_log_space_mixture_remains_finite_when_direct_values_overflow():
    q1_grid = [0.02, 0.05, 0.10, 0.20]
    weights = [0.25, 0.25, 0.25, 0.25]
    component_log_M, mixture_log_M = update_log_mixture_eprocess(
        [0.0] * len(q1_grid),
        z_fail=0,
        m=10_000,
        q0=0.30,
        q1_grid=q1_grid,
        weights=weights,
    )

    assert all(math.isfinite(value) for value in component_log_M)
    assert math.isfinite(mixture_log_M)
    assert any(exp_or_boundary(value) == math.inf for value in component_log_M)

def test_logsumexp_handles_infinite_boundaries():
    assert logsumexp([-math.inf, -math.inf]) == -math.inf
    assert logsumexp([0.0, math.inf]) == math.inf

def test_bernoulli_kl_divergence_handles_interior_and_boundaries():
    expected = 0.10 * math.log(0.10 / 0.30) + 0.90 * math.log(0.90 / 0.70)

    assert math.isclose(bernoulli_kl_divergence(0.10, 0.30), expected)
    assert bernoulli_kl_divergence(0.0, 0.0) == 0.0
    assert bernoulli_kl_divergence(1.0, 1.0) == 0.0
    assert bernoulli_kl_divergence(0.10, 0.0) == math.inf
    assert bernoulli_kl_divergence(0.90, 1.0) == math.inf

def test_expected_log_growth_matches_kl_difference():
    growth = bernoulli_lr_expected_log_growth(0.05, 0.30, 0.10)
    expected = bernoulli_kl_divergence(0.05, 0.30) - bernoulli_kl_divergence(0.05, 0.10)

    assert math.isclose(growth, expected)
    assert growth > 0
