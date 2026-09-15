from pathlib import Path

from leetcode_eprocess.procedure import run_certification_loop, run_search_loop, select_candidate
from leetcode_eprocess.types import AttemptRecord, AttemptResult, FeedbackSummary, ProblemSpec


class FakeProvider:
    def __init__(self, code_paths):
        self.code_paths = list(code_paths)

    def next_attempt(self, problem, history):
        if len(history) >= len(self.code_paths):
            return None
        attempt_number = len(history) + 1
        return AttemptRecord(
            f"attempt_{attempt_number:03d}",
            problem.task_id,
            "fake",
            self.code_paths[len(history)],
        )


class FakeEvaluator:
    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = []

    def evaluate_attempt(self, *, attempt, problem, cases, sample_size, seed, sample_with_replacement=False):
        call_number = len(self.calls)
        self.calls.append(
            {
                "attempt_id": attempt.attempt_id,
                "sample_size": sample_size,
                "seed": seed,
                "sample_with_replacement": sample_with_replacement,
            }
        )
        failure_cases = self.failures[call_number]
        success_cases = sample_size - failure_cases
        return AttemptResult(
            problem.task_id,
            attempt.attempt_id,
            sample_size,
            success_cases,
            failure_cases,
            [],
            [f"case_{index:04d}" for index in range(sample_size)],
            FeedbackSummary(
                sample_size,
                success_cases,
                failure_cases,
                {"assertion_failed": failure_cases} if failure_cases else {},
                f"failed {failure_cases}/{sample_size}",
                1.0 / (call_number + 1),
            ),
            1.0 / (call_number + 1),
            1.0 / (call_number + 1),
            1.0 / (call_number + 1),
        )


def base_config():
    return {
        "attempt_provider": {"max_attempts": 3},
        "sampling": {
            "split_seed": 20260712,
            "search_case_sample_size": 8,
            "certification_case_sample_size": 16,
            "sample_with_replacement": False,
        },
        "evalues": {"alpha": 0.1, "q0": 0.30, "q1": 0.10, "initial_capital": 1.0},
    }


def code_paths(tmp_path):
    paths = []
    for index in range(3):
        path = tmp_path / f"candidate_{index + 1}.py"
        path.write_text("class Solution:\n    pass\n", encoding="utf-8")
        paths.append(path)
    return paths


def test_search_uses_same_panel_and_stops_after_first_zero_failure_attempt(tmp_path):
    problem = ProblemSpec("toy-task", 0, "Medium", [], "", "", "Solution().f")
    evaluator = FakeEvaluator([2, 0, 3])

    state = run_search_loop(
        config=base_config(),
        problem=problem,
        cases=[],
        evaluator=evaluator,
        provider=FakeProvider(code_paths(tmp_path)),
        run_root=tmp_path / "search",
    )

    assert state.attempt_count == 2
    assert state.stopped
    assert state.stop_reason == "zero_fail_on_search_panel"
    assert [call["seed"] for call in evaluator.calls] == [
        "20260712:toy-task:search_panel",
        "20260712:toy-task:search_panel",
    ]
    assert not any(entry.stopped_after_attempt for entry in state.history)


def test_search_ties_keep_earliest_candidate(tmp_path):
    problem = ProblemSpec("toy-task", 0, "Medium", [], "", "", "Solution().f")
    evaluator = FakeEvaluator([2, 2, 2])

    state = run_search_loop(
        config=base_config(),
        problem=problem,
        cases=[],
        evaluator=evaluator,
        provider=FakeProvider(code_paths(tmp_path)),
        run_root=tmp_path / "search",
    )
    selected = select_candidate(state, problem.task_id)

    assert state.attempt_count == 3
    assert state.stop_reason == "max_attempts_reached"
    assert state.best_attempt_id == "attempt_001"
    assert selected is not None
    assert selected.code_path == Path(tmp_path / "candidate_1.py")


def test_certification_uses_with_replacement_and_log_capital(tmp_path):
    problem = ProblemSpec("toy-task", 0, "Medium", [], "", "", "Solution().f")
    evaluator = FakeEvaluator([0])
    candidate = AttemptRecord("attempt_001", problem.task_id, "selected_best", tmp_path / "candidate.py")
    candidate.code_path.write_text("class Solution:\n    pass\n", encoding="utf-8")

    state = run_certification_loop(
        config=base_config(),
        problem=problem,
        cases=[],
        evaluator=evaluator,
        attempt=candidate,
        run_root=tmp_path / "certification",
        rounds=3,
    )

    assert state.stop_reason == "threshold_crossed"
    assert evaluator.calls == [
        {
            "attempt_id": "attempt_001_cert_001",
            "sample_size": 16,
            "seed": "20260712:toy-task:certification:0",
            "sample_with_replacement": True,
        }
    ]
    assert state.current_log_M == state.history[-1].evalue.log_M_t
    assert state.current_M == state.history[-1].evalue.M_t
    assert state.final_summary()["total_draws"] == 16
    assert state.final_summary()["unique_case_count"] == 16
    assert state.final_summary()["total_failures"] == 0
