from leetcode_eprocess.multiple_testing import apply_ebh, write_ebh_report


def row(task_id, e_value, *, raw=True, arm="repair_eprocess"):
    return {
        "task_id": task_id,
        "difficulty": "Hard",
        "arm": arm,
        "model": "reference",
        "seed": 20260712,
        "status": "ok",
        "selected_attempt": "attempt_001",
        "final_e_value": e_value,
        "certificate_decision": raw,
        "audit_failures": 0,
        "audit_total": 20,
        "audit_fail_rate": 0.0,
    }


def test_ebh_selects_largest_rank_meeting_evalue_threshold():
    rows, summary = apply_ebh(
        [
            row("task-a", 100),
            row("task-b", 20),
            row("task-c", 8, raw=False),
            row("task-d", 1, raw=False),
        ],
        alpha=0.10,
    )

    by_task = {item["task_id"]: item for item in rows}
    assert summary["eligible_e_values"] == 4
    assert summary["raw_nominal_certificates"] == 2
    assert summary["ebh_certificates"] == 2
    assert by_task["task-a"]["ebh_selected"]
    assert by_task["task-b"]["ebh_selected"]
    assert not by_task["task-c"]["ebh_selected"]
    assert by_task["task-a"]["ebh_e_threshold_at_rank"] == 40
    assert by_task["task-b"]["ebh_e_threshold_at_rank"] == 20


def test_ebh_can_be_stricter_than_raw_per_task_certificate():
    rows, summary = apply_ebh(
        [
            row("task-a", 20),
            row("task-b", 9, raw=False),
            row("task-c", 5, raw=False),
        ],
        alpha=0.10,
    )

    assert summary["raw_nominal_certificates"] == 1
    assert summary["ebh_certificates"] == 0
    assert all(not item["ebh_selected"] for item in rows)


def test_ebh_ignores_non_eprocess_and_missing_evalues_for_denominator():
    rows, summary = apply_ebh(
        [
            row("task-a", 20),
            row("task-b", None, raw=False),
            row("task-c", 10_000, arm="repair_fixed"),
        ],
        alpha=0.10,
    )

    assert len(rows) == 2
    assert summary["eligible_e_values"] == 1
    assert summary["ebh_certificates"] == 1
    assert rows[0]["ebh_selected"]
    assert not rows[1]["ebh_eligible"]


def test_write_ebh_report_creates_summary_results_and_selected_files(tmp_path):
    _, summary = write_ebh_report(
        tmp_path,
        [row("task-a", 20), row("task-b", 1, raw=False)],
        alpha=0.10,
    )

    assert summary["ebh_certificates"] == 1
    assert (tmp_path / "eprocess_ebh_summary.json").exists()
    assert (tmp_path / "eprocess_ebh_results.jsonl").exists()
    assert (tmp_path / "eprocess_ebh_selected.jsonl").exists()
    assert (tmp_path / "eprocess_ebh_results.csv").exists()
