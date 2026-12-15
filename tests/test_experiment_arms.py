import json

import pytest
import requests

from leetcode_eprocess.experiment import (
    ARM_ONE_SHOT,
    ARM_REPAIR_EPROCESS,
    ARM_REPAIR_FIXED,
    flatten_experiment_summary,
    flatten_paper1_method_results,
    replace_task_summary,
    reset_incomplete_task_logs,
    run_experiment_tasks,
    run_experiment_one_task,
    write_experiment_results,
)
from leetcode_eprocess.evaluator import CandidateEvaluator
from leetcode_eprocess.openai_provider import OpenAIAttemptProvider
from leetcode_eprocess.runner import PythonCaseRunner
from leetcode_eprocess.types import ProblemSpec


def write_reference_toy_problem(data_root, task_id, *, case_count=60):
    (data_root / "problems").mkdir(parents=True, exist_ok=True)
    (data_root / "cases").mkdir(parents=True, exist_ok=True)
    (data_root / "reference_solutions").mkdir(parents=True, exist_ok=True)
    (data_root / "reference_solutions" / f"{task_id}.py").write_text(
        "class Solution:\n    def f(self):\n        return 1\n",
        encoding="utf-8",
    )
    (data_root / "problems" / f"{task_id}.json").write_text(
        json.dumps(
            {
                "task_id": task_id,
                "question_id": 0,
                "difficulty": "Medium",
                "tags": [],
                "problem_description": "Return one.",
                "starter_code": "class Solution:\n    def f(self):\n        pass\n",
                "entry_point": "Solution().f",
                "reference_solution_path": f"reference_solutions/{task_id}.py",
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


def experiment_config(tmp_path):
    return {
        "paths": {
            "data_root": str(tmp_path / "data"),
            "runs_root": str(tmp_path / "runs"),
            "temp_root": str(tmp_path / "tmp"),
        },
        "attempt_provider": {"provider_type": "reference", "max_attempts": 3},
        "sampling": {
            "split_seed": 20260712,
            "search_fraction": 0.4,
            "certification_fraction": 0.3,
            "search_case_sample_size": 8,
            "certification_case_sample_size": 16,
            "sample_with_replacement": False,
        },
        "execution": {"timeout_sec": 3, "cleanup_workdir": True},
        "evalues": {
            "alpha": 0.1,
            "q0": 0.30,
            "q1": 0.10,
            "q1_grid": [0.10],
            "mixture_weights": [1.0],
            "initial_capital": 1.0,
        },
        "certification": {"mode": "benchmark", "max_draws": 48, "deployed_method": "mixture"},
        "search_control": {"small_failure_threshold": 1, "moderate_failure_threshold": 3},
    }


def test_replace_task_summary_removes_stale_error_retries():
    summary = {
        "tasks": [
            {"task_id": "task-a", "status": "error", "error": "disconnect 1"},
            {"task_id": "task-b", "status": "ok"},
            {"task_id": "task-a", "status": "error", "error": "disconnect 2"},
        ]
    }

    replace_task_summary(summary, {"task_id": "task-a", "status": "ok"})

    assert summary["tasks"] == [
        {"task_id": "task-a", "status": "ok"},
        {"task_id": "task-b", "status": "ok"},
    ]


def test_reset_incomplete_task_logs_preserves_model_response_checkpoints(tmp_path):
    task_root = tmp_path / "task-toy"
    derived_log = task_root / "repair_search" / "grading.jsonl"
    response_checkpoint = (
        task_root
        / "repair_search"
        / "llm_attempts"
        / "task_toy"
        / "attempt_001"
        / "response.json"
    )
    derived_log.parent.mkdir(parents=True)
    response_checkpoint.parent.mkdir(parents=True)
    derived_log.write_text('{"duplicate": true}\n', encoding="utf-8")
    response_checkpoint.write_text('{"id": "response-checkpoint"}\n', encoding="utf-8")

    reset_incomplete_task_logs(task_root)

    assert not derived_log.exists()
    assert response_checkpoint.exists()


def test_resume_rejects_changed_config(tmp_path):
    cfg = experiment_config(tmp_path)
    write_reference_toy_problem(tmp_path / "data", "toy-task")
    run_experiment_tasks(
        config=cfg,
        task_ids=["toy-task"],
        run_label="resume-test",
        provider_type="reference",
    )
    changed = json.loads(json.dumps(cfg))
    changed["evalues"]["q0"] = 0.25

    with pytest.raises(ValueError, match="resume config differs"):
        run_experiment_tasks(
            config=changed,
            task_ids=["toy-task"],
            run_label="resume-test",
            provider_type="reference",
            resume=True,
        )


def test_three_arm_experiment_uses_shared_repair_candidate_and_cert_sequence(tmp_path):
    cfg = experiment_config(tmp_path)
    write_reference_toy_problem(tmp_path / "data", "toy-task")
    evaluator = CandidateEvaluator(PythonCaseRunner(tmp_path / "tmp", timeout_sec=3))

    summary = run_experiment_one_task(
        config=cfg,
        task_id="toy-task",
        procedure_root=tmp_path / "runs" / "unit",
        evaluator=evaluator,
        provider_type="reference",
        certification_rounds=3,
        overwrite_splits=True,
    )

    arms = summary["arms"]
    assert set(arms) == {ARM_ONE_SHOT, ARM_REPAIR_FIXED, ARM_REPAIR_EPROCESS}
    assert arms[ARM_ONE_SHOT]["audit"]["failed"] == 0
    assert arms[ARM_REPAIR_FIXED]["certified"]
    assert arms[ARM_REPAIR_EPROCESS]["certified"]
    assert arms[ARM_REPAIR_FIXED]["total_draws"] == 48
    assert arms[ARM_REPAIR_EPROCESS]["total_draws"] == 16
    assert arms[ARM_REPAIR_FIXED]["audit"] == arms[ARM_REPAIR_EPROCESS]["audit"]

    sequence = json.loads(
        (tmp_path / "runs" / "unit" / "task_toy-task" / "certification_sequence.json").read_text(encoding="utf-8")
    )
    fixed_grading = json.loads(
        (tmp_path / "runs" / "unit" / "task_toy-task" / ARM_REPAIR_FIXED / "grading.jsonl").read_text(encoding="utf-8")
    )
    eprocess_grading = json.loads(
        (tmp_path / "runs" / "unit" / "task_toy-task" / ARM_REPAIR_EPROCESS / "grading.jsonl").read_text(encoding="utf-8")
    )
    assert fixed_grading["sampled_case_ids"] == sequence["case_ids"]
    assert eprocess_grading["sampled_case_ids"] == sequence["case_ids"][:16]

    outcomes_path = tmp_path / "runs" / "unit" / "task_toy-task" / "certification" / "outcomes.jsonl"
    outcomes = [json.loads(line) for line in outcomes_path.read_text(encoding="utf-8").splitlines()]
    assert len(outcomes) == 48
    assert [row["draw_index"] for row in outcomes] == list(range(1, 49))
    assert [row["case_id"] for row in outcomes] == sequence["case_ids"]
    assert {row["failure"] for row in outcomes} == {0}


def test_certification_sequence_is_executed_only_once(tmp_path):
    class CountingRunner(PythonCaseRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.provider_calls = []

        def run_case(self, attempt, problem, case):
            self.provider_calls.append(attempt.provider_type)
            return super().run_case(attempt, problem, case)

    cfg = experiment_config(tmp_path)
    write_reference_toy_problem(tmp_path / "data", "toy-task")
    runner = CountingRunner(tmp_path / "tmp", timeout_sec=3)
    evaluator = CandidateEvaluator(runner)

    run_experiment_one_task(
        config=cfg,
        task_id="toy-task",
        procedure_root=tmp_path / "runs" / "unit",
        evaluator=evaluator,
        provider_type="reference",
        certification_rounds=3,
        overwrite_splits=True,
    )

    certification_calls = [value for value in runner.provider_calls if value.endswith("_certification_path")]
    assert len(certification_calls) == 48
    assert not any(value.endswith("_fixed_certification") for value in runner.provider_calls)
    assert not any(value.endswith("_certification") for value in runner.provider_calls)


def test_operational_mode_stops_execution_at_exact_mixture_crossing(tmp_path):
    class CountingRunner(PythonCaseRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.provider_calls = []

        def run_case(self, attempt, problem, case):
            self.provider_calls.append(attempt.provider_type)
            return super().run_case(attempt, problem, case)

    cfg = experiment_config(tmp_path)
    cfg["certification"]["mode"] = "operational"
    write_reference_toy_problem(tmp_path / "data", "toy-task")
    runner = CountingRunner(tmp_path / "tmp", timeout_sec=3)
    evaluator = CandidateEvaluator(runner)

    summary = run_experiment_one_task(
        config=cfg,
        task_id="toy-task",
        procedure_root=tmp_path / "runs" / "unit",
        evaluator=evaluator,
        provider_type="reference",
        certification_rounds=None,
        overwrite_splits=True,
    )

    certification_calls = [value for value in runner.provider_calls if value.endswith("_certification_path")]
    assert len(certification_calls) == 10
    assert summary["certification_mode"] == "operational"
    assert summary["arms"][ARM_REPAIR_FIXED]["status"] == "not_run_in_operational_mode"
    assert summary["arms"][ARM_REPAIR_EPROCESS]["certified"]
    assert summary["arms"][ARM_REPAIR_EPROCESS]["total_draws"] == 10
    outcomes_path = tmp_path / "runs" / "unit" / "task_toy-task" / "certification" / "outcomes.jsonl"
    assert len(outcomes_path.read_text(encoding="utf-8").splitlines()) == 10


def test_experiment_results_table_has_one_row_per_task_arm_seed(tmp_path):
    cfg = experiment_config(tmp_path)
    write_reference_toy_problem(tmp_path / "data", "toy-task")
    evaluator = CandidateEvaluator(PythonCaseRunner(tmp_path / "tmp", timeout_sec=3))
    task_summary = run_experiment_one_task(
        config=cfg,
        task_id="toy-task",
        procedure_root=tmp_path / "runs" / "unit",
        evaluator=evaluator,
        provider_type="reference",
        certification_rounds=3,
        overwrite_splits=True,
    )
    task_summary["status"] = "ok"
    summary = {
        "procedure_root": str(tmp_path / "runs" / "unit"),
        "mode": "experiment_arms",
        "provider_type": "reference",
        "arms": [ARM_ONE_SHOT, ARM_REPAIR_FIXED, ARM_REPAIR_EPROCESS],
        "task_ids": ["toy-task"],
        "tasks": [task_summary],
    }

    rows = write_experiment_results(tmp_path / "runs" / "unit", summary, cfg)
    rows_by_arm = {row["arm"]: row for row in rows}

    assert [row["seed"] for row in rows] == [20260712, 20260712, 20260712]
    assert set(rows_by_arm) == {ARM_ONE_SHOT, ARM_REPAIR_FIXED, ARM_REPAIR_EPROCESS}
    assert rows_by_arm[ARM_ONE_SHOT]["audit_failures"] == 0
    assert rows_by_arm[ARM_ONE_SHOT]["certification_draws"] is None
    assert rows_by_arm[ARM_REPAIR_FIXED]["certification_draws"] == 48
    assert rows_by_arm[ARM_REPAIR_FIXED]["fixed_sample_p_value"] is not None
    assert rows_by_arm[ARM_REPAIR_EPROCESS]["certification_draws"] == 16
    assert rows_by_arm[ARM_REPAIR_EPROCESS]["final_e_value"] is not None
    assert rows_by_arm[ARM_REPAIR_EPROCESS]["repair_gain_vs_one_shot_audit_fail_rate"] == 0.0
    assert rows_by_arm[ARM_ONE_SHOT]["execution_time_sec"] is not None
    assert rows_by_arm[ARM_REPAIR_FIXED]["execution_time_sec"] is not None
    assert rows_by_arm[ARM_REPAIR_EPROCESS]["execution_time_sec"] is not None
    assert (tmp_path / "runs" / "unit" / "task_arm_seed_results.jsonl").exists()
    assert (tmp_path / "runs" / "unit" / "task_arm_seed_results.csv").exists()
    assert (tmp_path / "runs" / "unit" / "eprocess_ebh_summary.json").exists()
    assert (tmp_path / "runs" / "unit" / "eprocess_ebh_results.csv").exists()

    paper1_task_path = tmp_path / "runs" / "unit" / "paper1_task_results.jsonl"
    paper1_method_path = tmp_path / "runs" / "unit" / "paper1_method_results.jsonl"
    paper1_tasks = [json.loads(line) for line in paper1_task_path.read_text(encoding="utf-8").splitlines()]
    paper1_methods = [json.loads(line) for line in paper1_method_path.read_text(encoding="utf-8").splitlines()]
    assert len(paper1_tasks) == 1
    assert paper1_tasks[0]["mixture_certified"]
    assert paper1_tasks[0]["mixture_tau"] == 10
    assert paper1_tasks[0]["best_grid_q1"] == 0.10
    assert paper1_tasks[0]["fixed_sample_certified"]
    assert paper1_tasks[0]["q1_grid"] == [0.10]
    assert {row["method"] for row in paper1_methods} == {
        "fixed_q1",
        "mixture",
        "best_grid_oracle",
        "fixed_sample",
    }
    mixture_row = next(row for row in paper1_methods if row["method"] == "mixture")
    fixed_q1_row = next(row for row in paper1_methods if row["method"] == "fixed_q1")
    assert mixture_row["crossing_time"] == 10
    assert mixture_row["final_log_M"] == fixed_q1_row["final_log_M"]
    assert (tmp_path / "runs" / "unit" / "paper1_task_results.csv").exists()
    assert (tmp_path / "runs" / "unit" / "paper1_method_results.csv").exists()


def test_flattened_error_task_keeps_three_arm_rows(tmp_path):
    cfg = experiment_config(tmp_path)
    summary = {
        "provider_type": "reference",
        "tasks": [
            {
                "task_id": "bad-task",
                "difficulty": "Hard",
                "status": "error",
                "error_type": "RuntimeError",
                "error": "boom",
            }
        ],
    }

    rows = flatten_experiment_summary(summary, cfg)
    assert len(rows) == 3
    assert {row["arm"] for row in rows} == {ARM_ONE_SHOT, ARM_REPAIR_FIXED, ARM_REPAIR_EPROCESS}
    assert all(row["status"] == "error" for row in rows)


def test_paper1_method_results_have_one_row_per_component_and_comparator(tmp_path):
    cfg = experiment_config(tmp_path)
    cfg["evalues"].update(
        {
            "q1_grid": [0.05, 0.10],
            "mixture_weights": [0.4, 0.6],
        }
    )
    summary = {
        "provider_type": "reference",
        "tasks": [
            {
                "task_id": "toy-task",
                "difficulty": "Medium",
                "status": "ok",
                "certification_mode": "benchmark",
                "certification_analysis": {
                    "total_draws": 20,
                    "total_failures": 1,
                    "component_results": [
                        {
                            "q1": 0.05,
                            "weight": 0.4,
                            "certified": True,
                            "crossing_time": 12,
                            "final_log_M": 3.0,
                            "final_M": 20.0,
                        },
                        {
                            "q1": 0.10,
                            "weight": 0.6,
                            "certified": True,
                            "crossing_time": 10,
                            "final_log_M": 4.0,
                            "final_M": 55.0,
                        },
                    ],
                    "mixture_certified": True,
                    "mixture_crossing_time": 11,
                    "mixture_final_log_M": 3.5,
                    "mixture_final_M": 33.0,
                    "best_grid_q1": 0.10,
                    "best_grid_crossing_time": 10,
                },
                "arms": {
                    ARM_REPAIR_FIXED: {"certified": True, "p_value": 0.01},
                    ARM_REPAIR_EPROCESS: {},
                },
            }
        ],
    }

    rows = flatten_paper1_method_results(summary, cfg)

    assert len(rows) == 5
    assert [row["q1"] for row in rows if row["method"] == "fixed_q1"] == [0.05, 0.10]
    oracle = next(row for row in rows if row["method"] == "best_grid_oracle")
    assert oracle["q1"] == 0.10
    assert oracle["crossing_time"] == 10
    fixed_sample = next(row for row in rows if row["method"] == "fixed_sample")
    assert fixed_sample["crossing_time"] == 20
    assert fixed_sample["p_value"] == 0.01


def test_openai_attempt_metadata_records_usage_and_latency(tmp_path, monkeypatch):
    class FakeResponse:
        ok = True

        def json(self):
            return {
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 13,
                    "total_tokens": 24,
                },
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "summary": "Return one.",
                                        "python_code": "class Solution:\n    def f(self):\n        return 1\n",
                                    }
                                ),
                            }
                        ],
                    }
                ],
            }

    class FakeSession:
        def post(self, *args, **kwargs):
            return FakeResponse()

    cfg = experiment_config(tmp_path)
    cfg["llm"] = {
        "model": "gpt-5-nano",
        "api_base": "https://api.openai.test/v1",
        "api_key_env_var": "OPENAI_API_KEY",
        "max_output_tokens": 8000,
        "timeout_sec": 120,
        "max_history_items": 4,
        "store": False,
        "reasoning_effort": "minimal",
    }
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    problem = ProblemSpec(
        task_id="toy-task",
        question_id=0,
        difficulty="Medium",
        tags=[],
        problem_description="Return one.",
        starter_code="class Solution:\n    def f(self):\n        pass\n",
        entry_point="Solution().f",
    )

    attempt = OpenAIAttemptProvider(
        task_id="toy-task",
        artifacts_root=tmp_path / "attempts",
        config=cfg,
        session=FakeSession(),
    ).next_attempt(problem, [])

    assert attempt.metadata["input_tokens"] == 11
    assert attempt.metadata["output_tokens"] == 13
    assert attempt.metadata["total_tokens"] == 24
    assert attempt.metadata["api_latency_sec"] >= 0


def test_openai_attempt_retries_transient_disconnect(tmp_path, monkeypatch):
    class FakeResponse:
        ok = True

        def json(self):
            return {
                "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "summary": "Return one.",
                                        "python_code": "class Solution:\n    def f(self):\n        return 1\n",
                                    }
                                ),
                            }
                        ],
                    }
                ],
            }

    class FakeSession:
        def __init__(self):
            self.calls = 0

        def post(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise requests.ConnectionError("remote disconnected")
            return FakeResponse()

    cfg = experiment_config(tmp_path)
    cfg["llm"] = {
        "model": "gpt-5-nano",
        "api_base": "https://api.openai.test/v1",
        "api_key_env_var": "OPENAI_API_KEY",
        "max_output_tokens": 8000,
        "timeout_sec": 120,
        "max_history_items": 4,
        "store": False,
        "reasoning_effort": "minimal",
        "max_retries": 1,
        "retry_initial_delay_sec": 0,
    }
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    problem = ProblemSpec(
        task_id="toy-task",
        question_id=0,
        difficulty="Medium",
        tags=[],
        problem_description="Return one.",
        starter_code="class Solution:\n    def f(self):\n        pass\n",
        entry_point="Solution().f",
    )
    session = FakeSession()

    attempt = OpenAIAttemptProvider(
        task_id="toy-task",
        artifacts_root=tmp_path / "attempts",
        config=cfg,
        session=session,
    ).next_attempt(problem, [])

    assert session.calls == 2
    assert attempt.metadata["openai_retry_count"] == 1
    assert attempt.metadata["total_tokens"] == 3


def test_openai_attempt_reuses_completed_response_checkpoint(tmp_path, monkeypatch):
    class FakeResponse:
        ok = True

        def json(self):
            return {
                "usage": {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12},
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "summary": "Return one.",
                                        "python_code": "class Solution:\n    def f(self):\n        return 1\n",
                                    }
                                ),
                            }
                        ],
                    }
                ],
            }

    class InitialSession:
        def __init__(self):
            self.calls = 0

        def post(self, *args, **kwargs):
            self.calls += 1
            return FakeResponse()

    class NoNetworkSession:
        def post(self, *args, **kwargs):
            raise AssertionError("a completed attempt checkpoint must not call the API again")

    cfg = experiment_config(tmp_path)
    cfg["llm"] = {
        "model": "gpt-5.6-luna",
        "api_base": "https://api.openai.test/v1",
        "api_key_env_var": "OPENAI_API_KEY",
        "max_output_tokens": 8000,
        "timeout_sec": 120,
        "max_history_items": 4,
        "store": False,
        "reasoning_effort": "low",
    }
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    problem = ProblemSpec(
        task_id="toy-task",
        question_id=0,
        difficulty="Medium",
        tags=[],
        problem_description="Return one.",
        starter_code="class Solution:\n    def f(self):\n        pass\n",
        entry_point="Solution().f",
    )
    artifacts_root = tmp_path / "attempts"
    initial_session = InitialSession()

    first = OpenAIAttemptProvider(
        task_id="toy-task",
        artifacts_root=artifacts_root,
        config=cfg,
        session=initial_session,
    ).next_attempt(problem, [])
    resumed = OpenAIAttemptProvider(
        task_id="toy-task",
        artifacts_root=artifacts_root,
        config=cfg,
        session=NoNetworkSession(),
    ).next_attempt(problem, [])

    assert initial_session.calls == 1
    assert first.metadata["resumed_from_checkpoint"] is False
    assert resumed.metadata["resumed_from_checkpoint"] is True
    assert resumed.metadata["total_tokens"] == 12
    assert resumed.code_path.read_text(encoding="utf-8") == first.code_path.read_text(encoding="utf-8")


def test_openai_attempt_repairs_malformed_json_with_code_field(tmp_path, monkeypatch):
    class FakeResponse:
        ok = True

        def json(self):
            return {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"summary":"Return one." "python_code":"class Solution:\\n    def f(self):\\n        return 1\\n"}',
                            }
                        ],
                    }
                ],
            }

    class FakeSession:
        def post(self, *args, **kwargs):
            return FakeResponse()

    cfg = experiment_config(tmp_path)
    cfg["llm"] = {
        "model": "gpt-5-nano",
        "api_base": "https://api.openai.test/v1",
        "api_key_env_var": "OPENAI_API_KEY",
        "max_output_tokens": 8000,
        "timeout_sec": 120,
        "max_history_items": 4,
        "store": False,
        "reasoning_effort": "minimal",
    }
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    problem = ProblemSpec(
        task_id="toy-task",
        question_id=0,
        difficulty="Medium",
        tags=[],
        problem_description="Return one.",
        starter_code="class Solution:\n    def f(self):\n        pass\n",
        entry_point="Solution().f",
    )

    attempt = OpenAIAttemptProvider(
        task_id="toy-task",
        artifacts_root=tmp_path / "attempts",
        config=cfg,
        session=FakeSession(),
    ).next_attempt(problem, [])
    structured = json.loads((tmp_path / "attempts" / "task_toy-task" / "attempt_001" / "structured_response.json").read_text(encoding="utf-8"))

    assert attempt.metadata["recovered_from_malformed_json"] is True
    assert structured["recovered_from_malformed_json"] is True
    assert "class Solution" in (tmp_path / "attempts" / "task_toy-task" / "attempt_001" / "candidate.py").read_text(encoding="utf-8")
