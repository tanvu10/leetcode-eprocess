import pytest

pytest.importorskip("matplotlib")

from leetcode_eprocess.paper1_plots import (
    plot_evidence_path,
    plot_null_validity,
    plot_real_benchmark,
    plot_regret_path,
    plot_stopping_efficiency,
)


def test_paper1_plot_functions_write_all_five_figures(tmp_path):
    simulation_rows = [simulation_row(0.1, 0.9, [0.8, 0.85]), simulation_row(0.3, 0.08, [0.07, 0.06])]
    path_rows = [
        {
            "draw_index": 1,
            "component_log_M": [0.2, 0.3],
            "mixture_log_M": 0.25,
            "log_regret_to_best_grid": 0.05,
            "theoretical_log_regret_bound": 0.7,
        },
        {
            "draw_index": 2,
            "component_log_M": [0.4, 0.7],
            "mixture_log_M": 0.6,
            "log_regret_to_best_grid": 0.1,
            "theoretical_log_regret_bound": 0.7,
        },
    ]
    method_rows = [
        method_row("task-1", "Easy", "fixed_q1", 0.1, True, 8),
        method_row("task-1", "Easy", "mixture", None, True, 9),
        method_row("task-1", "Easy", "best_grid_oracle", 0.1, True, 8),
        method_row("task-1", "Easy", "fixed_sample", None, True, 20),
    ]

    paths = [
        plot_null_validity(simulation_rows, tmp_path / "figure1.png"),
        plot_stopping_efficiency(simulation_rows, tmp_path / "figure2.png"),
        plot_regret_path(path_rows, tmp_path / "figure3.png"),
        plot_evidence_path(path_rows, [0.05, 0.10], 0.1, tmp_path / "figure4.png"),
        plot_real_benchmark(method_rows, tmp_path / "figure5.png"),
    ]

    assert all(path.exists() and path.stat().st_size > 1_000 for path in paths)


def simulation_row(p_true, mixture_probability, component_probabilities):
    return {
        "p_true": p_true,
        "q0": 0.3,
        "alpha": 0.1,
        "q1_grid": [0.05, 0.10],
        "certification_probability_by_q1": component_probabilities,
        "certification_probability_mix": mixture_probability,
        "mean_tau_by_q1": [12, 10],
        "mean_tau_mix": 11,
        "mean_tau_best_grid": 9,
        "mean_tau_continuous_oracle": 8 if p_true < 0.3 else None,
    }


def method_row(task_id, difficulty, method, q1, certified, crossing_time):
    return {
        "task_id": task_id,
        "difficulty": difficulty,
        "model": "reference",
        "status": "ok",
        "method": method,
        "q1": q1,
        "weight": 0.5 if method == "fixed_q1" else None,
        "certified": certified,
        "crossing_time": crossing_time,
        "audit_failures": 0,
        "audit_total": 10,
        "audit_fail_rate": 0.0,
    }
