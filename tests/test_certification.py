import json
import math

from leetcode_eprocess.certification import analyze_certification_file, analyze_certification_outcomes
from leetcode_eprocess.evalues import compute_binomial_lr_log_evalue


def test_single_component_offline_analysis_matches_fixed_process_per_draw():
    failures = [0, 0, 1, 0, 0, 1, 0]
    result = analyze_certification_outcomes(
        failures,
        q0=0.30,
        alpha=0.10,
        q1_grid=[0.10],
        mixture_weights=[1.0],
    )

    expected_log_M = 0.0
    for failure, row in zip(failures, result["paths"]):
        expected_log_M += compute_binomial_lr_log_evalue(failure, 1, 0.30, 0.10)
        assert row["component_log_M"] == [expected_log_M]
        assert row["mixture_log_M"] == expected_log_M


def test_offline_analysis_records_exact_per_test_crossing_time():
    result = analyze_certification_outcomes(
        [0] * 48,
        q0=0.30,
        alpha=0.10,
        q1_grid=[0.10],
        mixture_weights=[1.0],
    )

    assert result["component_crossing_times"] == [10]
    assert result["mixture_crossing_time"] == 10
    assert result["best_grid_crossing_time"] == 10


def test_offline_mixture_paths_satisfy_identity_and_regret_bound():
    weights = [0.10, 0.20, 0.30, 0.40]
    result = analyze_certification_outcomes(
        [0, 1, 0, 0, 1, 0, 0, 0] * 5,
        q0=0.30,
        alpha=0.10,
        q1_grid=[0.02, 0.05, 0.10, 0.20],
        mixture_weights=weights,
    )

    for row in result["paths"]:
        direct = sum(
            weight * math.exp(component_log_M)
            for weight, component_log_M in zip(weights, row["component_log_M"])
        )
        assert math.isclose(math.exp(row["mixture_log_M"]), direct, rel_tol=1e-12)
        assert row["log_regret_to_best_grid"] <= row["theoretical_log_regret_bound"] + 1e-12
    assert result["regret_bound_holds"]


def test_stored_outcome_path_can_be_reanalyzed_with_a_different_grid(tmp_path):
    outcomes_path = tmp_path / "outcomes.jsonl"
    rows = [
        {"draw_index": index, "case_id": f"case_{index:04d}", "failure": failure}
        for index, failure in enumerate([0, 0, 1, 0, 0, 0], start=1)
    ]
    outcomes_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    scalar = analyze_certification_file(
        outcomes_path,
        q0=0.30,
        alpha=0.10,
        q1_grid=[0.10],
        mixture_weights=[1.0],
    )
    mixture = analyze_certification_file(
        outcomes_path,
        q0=0.30,
        alpha=0.10,
        q1_grid=[0.02, 0.10, 0.20],
        mixture_weights=[0.2, 0.5, 0.3],
    )

    assert scalar["total_draws"] == mixture["total_draws"] == len(rows)
    assert scalar["total_failures"] == mixture["total_failures"] == 1
    assert len(scalar["component_results"]) == 1
    assert len(mixture["component_results"]) == 3
