import random

from leetcode_eprocess.simulation import simulate_certification_grid, simulate_certification_sequence


def test_simulation_records_exact_per_draw_crossing_for_perfect_candidate():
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
    assert result["stop_draws"] == 10
    assert result["stop_batch"] == 1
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


def test_single_component_grid_reproduces_legacy_scalar_sequence():
    common = {
        "p_fail": 0.12,
        "batch_size": 16,
        "max_batches": 3,
        "q0": 0.30,
        "alpha": 0.10,
    }
    scalar = simulate_certification_sequence(rng=random.Random(99), q1=0.10, **common)
    mixture = simulate_certification_sequence(
        rng=random.Random(99),
        q1_grid=[0.10],
        mixture_weights=[1.0],
        **common,
    )

    assert scalar == mixture
    assert mixture["component_crossing_times"] == [mixture["mixture_crossing_time"]]
    assert mixture["component_final_log_M"] == [mixture["mixture_final_log_M"]]


def test_multi_component_simulation_records_all_crossing_times_on_one_path():
    result = simulate_certification_sequence(
        p_fail=0.0,
        rng=random.Random(1),
        batch_size=16,
        max_batches=3,
        q0=0.30,
        q1_grid=[0.02, 0.05, 0.10, 0.20],
        mixture_weights=[0.25, 0.25, 0.25, 0.25],
        alpha=0.10,
    )

    assert result["total_draws"] == 48
    assert result["path_total_failures"] == 0
    assert len(result["component_crossing_times"]) == 4
    assert result["best_grid_crossing_time"] == min(
        value for value in result["component_crossing_times"] if value is not None
    )
    assert result["mixture_crossing_time"] is not None
    assert result["component_crossing_times"] == [7, 8, 10, 18]
    assert result["mixture_crossing_time"] == 9


def test_multi_component_grid_reports_method_level_probabilities_and_times():
    rows = simulate_certification_grid(
        failure_probabilities=[0.0, 1.0],
        trials=10,
        seed=123,
        batch_size=16,
        max_batches=3,
        q0=0.30,
        q1_grid=[0.02, 0.10, 0.20],
        mixture_weights=[0.2, 0.5, 0.3],
        alpha=0.10,
    )

    assert rows[0]["certification_probability_mix"] == 1.0
    assert rows[1]["certification_probability_mix"] == 0.0
    assert len(rows[0]["certification_probability_by_q1"]) == 3
    assert len(rows[0]["mean_tau_by_q1"]) == 3
    assert len(rows[0]["median_tau_by_q1"]) == 3
    assert rows[0]["mean_tau_best_grid"] <= rows[0]["mean_tau_mix"]
    assert rows[0]["continuous_oracle_available"]
    assert rows[0]["mean_tau_continuous_oracle"] is not None
    assert rows[0]["kl_p_q0"] > 0
    assert len(rows[0]["kl_p_q1"]) == 3
    assert len(rows[0]["growth_rate_by_q1"]) == 3
    assert rows[1]["continuous_oracle_available"] is False
    assert rows[1]["mean_tau_continuous_oracle"] is None
    assert rows[1]["tau_approx_continuous_oracle"] is None


def test_continuous_oracle_is_distinct_from_best_grid_oracle():
    result = simulate_certification_sequence(
        p_fail=0.07,
        rng=random.Random(7),
        batch_size=16,
        max_batches=3,
        q0=0.30,
        q1_grid=[0.02, 0.10, 0.20],
        mixture_weights=[0.2, 0.5, 0.3],
        alpha=0.10,
    )

    assert result["continuous_oracle_available"]
    assert "best_grid_crossing_time" in result
    assert "continuous_oracle_crossing_time" in result
