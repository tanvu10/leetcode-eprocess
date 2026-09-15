import random

from leetcode_eprocess.simulation import simulate_certification_grid, simulate_certification_sequence


def test_simulation_certifies_perfect_candidate_after_first_batch():
    result = simulate_certification_sequence(
        p_fail=0.0,
        rng=random.Random(1),
        batch_size=16,
        max_batches=3,
        q0=0.30,
        q1=0.10,
        alpha=0.10,
    )

    assert result["certified"]
    assert result["stop_reason"] == "threshold_crossed"
    assert result["stop_draws"] == 16
    assert result["total_failures"] == 0


def test_simulation_does_not_certify_always_failing_candidate():
    result = simulate_certification_sequence(
        p_fail=1.0,
        rng=random.Random(1),
        batch_size=16,
        max_batches=3,
        q0=0.30,
        q1=0.10,
        alpha=0.10,
    )

    assert not result["certified"]
    assert result["stop_reason"] == "max_batches_reached"
    assert result["stop_draws"] == 48
    assert result["total_failures"] == 48


def test_simulation_grid_reports_planned_stop_probabilities():
    rows = simulate_certification_grid(
        failure_probabilities=[0.0, 1.0],
        trials=10,
        seed=123,
        batch_size=16,
        max_batches=3,
        q0=0.30,
        q1=0.10,
        alpha=0.10,
    )

    assert rows[0]["certification_probability"] == 1.0
    assert rows[0]["prob_stop_after_16_draws"] == 1.0
    assert rows[1]["certification_probability"] == 0.0
    assert rows[1]["prob_stop_after_48_draws"] == 1.0
    assert all(row["passes_alpha_check"] for row in rows)
