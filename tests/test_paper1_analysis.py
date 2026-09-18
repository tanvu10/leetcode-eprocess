from leetcode_eprocess.paper1_analysis import summarize_method_results, summarize_task_results


def test_method_summary_reports_certification_stopping_and_audit_by_difficulty():
    rows = [
        method_row("easy-1", "Easy", "mixture", True, 10, audit_failures=0),
        method_row("hard-1", "Hard", "mixture", False, None, audit_failures=1),
        method_row("easy-1", "Easy", "fixed_q1", True, 8, q1=0.05, weight=0.5, audit_failures=0),
        method_row("hard-1", "Hard", "fixed_q1", False, None, q1=0.05, weight=0.5, audit_failures=1),
    ]

    summary = summarize_method_results(rows)

    mixture = next(row for row in summary if row["difficulty"] == "all" and row["method"] == "mixture")
    assert mixture["task_count"] == 2
    assert mixture["certification_rate"] == 0.5
    assert mixture["noncertification_rate"] == 0.5
    assert mixture["mean_crossing_time_certified"] == 10
    assert mixture["median_crossing_time_certified"] == 10
    assert mixture["pooled_audit_fail_rate"] == 0.05

    fixed = next(row for row in summary if row["difficulty"] == "all" and row["method"] == "fixed_q1")
    assert fixed["q1"] == 0.05
    assert fixed["weight"] == 0.5
    assert {row["difficulty"] for row in summary} == {"all", "Easy", "Hard"}


def test_task_summary_reports_regret_checks_and_mixture_metrics():
    rows = [
        task_row("easy-1", "Easy", True, 10, 0.3, True, audit_failures=0),
        task_row("hard-1", "Hard", False, None, 0.5, False, audit_failures=1),
    ]

    summary = summarize_task_results(rows)

    overall = summary["overall"]
    assert overall["mixture_certification_rate"] == 0.5
    assert overall["mixture_noncertification_rate"] == 0.5
    assert overall["mean_maximum_log_regret"] == 0.4
    assert overall["maximum_log_regret"] == 0.5
    assert overall["regret_violation_count"] == 1
    assert overall["pooled_audit_fail_rate"] == 0.05
    assert [row["difficulty"] for row in summary["by_difficulty"]] == ["Easy", "Hard"]


def test_best_grid_oracle_is_aggregated_as_one_method_not_by_winning_q1():
    rows = [
        method_row("task-1", "Easy", "best_grid_oracle", True, 7, q1=0.02),
        method_row("task-2", "Easy", "best_grid_oracle", True, 10, q1=0.10),
        method_row("task-3", "Easy", "best_grid_oracle", False, None, q1=None),
    ]

    overall = [
        row
        for row in summarize_method_results(rows)
        if row["difficulty"] == "all" and row["method"] == "best_grid_oracle"
    ]

    assert len(overall) == 1
    assert overall[0]["q1"] is None
    assert overall[0]["task_count"] == 3
    assert overall[0]["certification_rate"] == 2 / 3
    assert overall[0]["median_crossing_time_certified"] == 8.5


def method_row(task_id, difficulty, method, certified, crossing_time, *, q1=None, weight=None, audit_failures=0):
    return {
        "task_id": task_id,
        "difficulty": difficulty,
        "status": "ok",
        "method": method,
        "q1": q1,
        "weight": weight,
        "certified": certified,
        "crossing_time": crossing_time,
        "audit_failures": audit_failures,
        "audit_total": 10,
        "audit_fail_rate": audit_failures / 10,
    }


def task_row(task_id, difficulty, certified, crossing_time, regret, bound_holds, *, audit_failures=0):
    return {
        "task_id": task_id,
        "difficulty": difficulty,
        "status": "ok",
        "mixture_certified": certified,
        "mixture_tau": crossing_time,
        "maximum_log_regret": regret,
        "regret_bound_holds": bound_holds,
        "audit_failures": audit_failures,
        "audit_total": 10,
        "audit_fail_rate": audit_failures / 10,
    }
