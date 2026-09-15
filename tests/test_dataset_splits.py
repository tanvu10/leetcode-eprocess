import json

from leetcode_eprocess.dataset import ensure_case_split, load_case_split, validate_case_split
from leetcode_eprocess.evaluator import CandidateEvaluator
from leetcode_eprocess.prompting import PromptDecision, render_search_prompt
from leetcode_eprocess.types import (
    AttemptStatus,
    ExecutionResult,
    FailureReason,
    ProblemSpec,
    dataclass_to_dict,
)


def write_toy_problem(data_root, task_id, *, case_count=10):
    (data_root / "problems").mkdir(parents=True, exist_ok=True)
    (data_root / "cases").mkdir(parents=True, exist_ok=True)
    (data_root / "problems" / f"{task_id}.json").write_text(
        json.dumps(
            {
                "task_id": task_id,
                "question_id": 0,
                "difficulty": "Medium",
                "tags": [],
                "problem_description": "",
                "starter_code": "",
                "entry_point": "Solution().f",
                "cases_path": f"cases/{task_id}.jsonl",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with (data_root / "cases" / f"{task_id}.jsonl").open("w", encoding="utf-8") as f:
        for index in range(case_count):
            f.write(
                json.dumps(
                    {
                        "task_id": task_id,
                        "case_id": f"case_{index + 1:04d}",
                        "assertion": "assert candidate() == 1",
                    }
                )
                + "\n"
            )


def test_three_way_split_is_disjoint_reproducible_and_complete(tmp_path):
    write_toy_problem(tmp_path, "task-a", case_count=10)

    ensure_case_split(
        tmp_path,
        "task-a",
        seed=123,
        search_fraction=0.4,
        certification_fraction=0.3,
    )
    first = load_case_split(tmp_path, "task-a")

    assert first["split_version"] == 2
    assert len(first["search_indices"]) == 4
    assert len(first["certification_indices"]) == 3
    assert len(first["audit_indices"]) == 3

    pools = [
        set(first["search_indices"]),
        set(first["certification_indices"]),
        set(first["audit_indices"]),
    ]
    assert pools[0].isdisjoint(pools[1])
    assert pools[0].isdisjoint(pools[2])
    assert pools[1].isdisjoint(pools[2])
    assert set().union(*pools) == set(range(10))

    ensure_case_split(
        tmp_path,
        "task-a",
        seed=123,
        search_fraction=0.4,
        certification_fraction=0.3,
        overwrite=True,
    )
    assert load_case_split(tmp_path, "task-a") == first


def test_split_randomization_depends_on_task_id(tmp_path):
    write_toy_problem(tmp_path, "task-a", case_count=30)
    write_toy_problem(tmp_path, "task-b", case_count=30)

    kwargs = {"seed": 123, "search_fraction": 0.4, "certification_fraction": 0.3}
    ensure_case_split(tmp_path, "task-a", **kwargs)
    ensure_case_split(tmp_path, "task-b", **kwargs)

    split_a = load_case_split(tmp_path, "task-a")
    split_b = load_case_split(tmp_path, "task-b")
    assert (
        split_a["search_indices"],
        split_a["certification_indices"],
        split_a["audit_indices"],
    ) != (
        split_b["search_indices"],
        split_b["certification_indices"],
        split_b["audit_indices"],
    )


def test_stale_two_way_split_is_rewritten(tmp_path):
    write_toy_problem(tmp_path, "task-a", case_count=10)
    split_dir = tmp_path / "case_splits"
    split_dir.mkdir()
    (split_dir / "task-a.json").write_text(
        json.dumps(
            {
                "task_id": "task-a",
                "seed": 123,
                "search_fraction": 0.5,
                "total_cases": 10,
                "search_indices": [0, 1, 2, 3, 4],
                "certification_indices": [5, 6, 7, 8, 9],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    ensure_case_split(
        tmp_path,
        "task-a",
        seed=123,
        search_fraction=0.4,
        certification_fraction=0.3,
    )
    split = load_case_split(tmp_path, "task-a")
    validate_case_split(split)
    assert "audit_indices" in split
    assert len(split["search_indices"]) == 4
    assert len(split["certification_indices"]) == 3
    assert len(split["audit_indices"]) == 3


def test_certification_and_audit_case_ids_do_not_enter_search_feedback_or_prompt():
    problem = ProblemSpec(
        "toy-task",
        0,
        "Medium",
        [],
        "Return one.",
        "class Solution:\n    def f(self):\n        pass\n",
        "Solution().f",
    )
    result = ExecutionResult(
        "toy-task",
        "attempt_001",
        "search_case_0001",
        AttemptStatus.FAILURE,
        FailureReason.ASSERTION_FAILED,
    )
    feedback = CandidateEvaluator.__new__(CandidateEvaluator).build_feedback_summary([result])
    history = [
        {
            "attempt_id": "attempt_001",
            "z_fail": 1,
            "m": 1,
            "feedback_summary": dataclass_to_dict(feedback),
        }
    ]
    prompt = render_search_prompt(
        problem,
        history,
        PromptDecision("minimal_edit", "Repair the failed sampled cases."),
        previous_code=None,
        max_history_items=4,
    )

    assert "cert_case_0001" not in feedback.text_summary
    assert "audit_case_0001" not in feedback.text_summary
    assert "cert_case_0001" not in prompt
    assert "audit_case_0001" not in prompt
