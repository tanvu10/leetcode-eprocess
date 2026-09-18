import json
from pathlib import Path

from leetcode_eprocess.evalues import binomial_lower_tail_pvalue
from leetcode_eprocess.jsonio import write_json, write_jsonl
from leetcode_eprocess.legacy_import import import_legacy_paper1_runs, sha256_file


def test_legacy_import_reuses_full_grading_path_without_mutating_source(tmp_path):
    source = tmp_path / "legacy"
    output = tmp_path / "derived"
    task_id = "toy-task"
    task_root = source / f"task_{task_id}"
    candidate_path = task_root / "repair_search" / "candidate.py"
    candidate_path.parent.mkdir(parents=True)
    candidate_path.write_text("class Solution:\n    pass\n", encoding="utf-8")
    selected = {
        "attempt_id": "attempt_001",
        "task_id": task_id,
        "provider_type": "selected_best",
        "code_path": str(candidate_path),
        "metadata": {},
    }
    audit = {"failed": 0, "total": 2, "fail_rate": 0.0, "runtime_sec_total": 0.02}
    p_value = binomial_lower_tail_pvalue(1, 3, 0.3)
    task = {
        "task_id": task_id,
        "difficulty": "Medium",
        "case_count": 10,
        "status": "ok",
        "selected_candidate": selected,
        "repair_search": {"attempt_count": 1},
        "repair_search_attempts": [{"used_model_call": True, "total_tokens": 20}],
        "arms": {
            "one_shot": {"status": "ok"},
            "repair_fixed": {
                "status": "ok",
                "selected_candidate": selected,
                "certified": False,
                "p_value": p_value,
                "audit": audit,
            },
            "repair_eprocess": {"status": "ok", "audit": audit},
        },
    }
    write_json(
        source / "config_snapshot.json",
        {
            "evalues": {"q0": 0.3, "alpha": 0.1, "q1": 0.1},
            "sampling": {"split_seed": 123},
            "llm": {"model": "gpt-5-nano"},
        },
    )
    write_json(source / "procedure_summary.json", {"provider_type": "openai", "tasks": [task]})
    sequence = {
        "seed": "123:toy-task:certification_sequence:3",
        "sample_with_replacement": True,
        "requested_draws": 3,
        "case_ids": ["case_1", "case_2", "case_1"],
    }
    write_json(task_root / "certification_sequence.json", sequence)
    case_results = [
        case_result(task_id, "case_1", "success", "pass", 0.01),
        case_result(task_id, "case_2", "failure", "assertion_failed", 0.02),
        case_result(task_id, "case_1", "success", "pass", 0.01),
    ]
    grading_path = task_root / "repair_fixed" / "grading.jsonl"
    write_jsonl(
        grading_path,
        [
            {
                "task_id": task_id,
                "attempt_id": "attempt_001_fixed_cert_001",
                "total_cases": 3,
                "success_cases": 2,
                "failure_cases": 1,
                "sampled_case_ids": sequence["case_ids"],
                "case_results": case_results,
                "runtime_sec_total": 0.04,
                "runtime_sec_mean": 0.04 / 3,
                "runtime_sec_max": 0.02,
                "metadata": {"sample_seed": sequence["seed"]},
            }
        ],
    )
    source_hash = sha256_file(grading_path)
    config = {
        "attempt_provider": {"provider_type": "openai"},
        "sampling": {"split_seed": 123},
        "evalues": {
            "q0": 0.3,
            "alpha": 0.1,
            "q1": 0.05,
            "q1_grid": [0.05, 0.10],
            "mixture_weights": [0.5, 0.5],
            "initial_capital": 1.0,
        },
        "certification": {"mode": "benchmark", "max_draws": 3, "deployed_method": "mixture"},
        "llm": {"model": "gpt-5-nano"},
    }

    result = import_legacy_paper1_runs(source_roots=[source], output_root=output, config=config)

    assert result["imported_tasks"] == 1
    assert result["model_api_calls"] == 0
    assert result["program_executions"] == 0
    assert sha256_file(grading_path) == source_hash
    outcomes = read_jsonl(output / f"task_{task_id}" / "certification" / "outcomes.jsonl")
    assert [row["failure"] for row in outcomes] == [0, 1, 0]
    methods = read_jsonl(output / "paper1_method_results.jsonl")
    assert len(methods) == 5
    assert [row["q1"] for row in methods if row["method"] == "fixed_q1"] == [0.05, 0.10]
    provenance = json.loads(
        (output / f"task_{task_id}" / "certification" / "provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["source_grading_sha256"] == source_hash
    assert provenance["derived_without_model_api_calls"]


def case_result(task_id, case_id, status, reason, duration):
    return {
        "task_id": task_id,
        "attempt_id": "attempt_001_fixed_cert_001",
        "case_id": case_id,
        "status": status,
        "reason": reason,
        "duration_sec": duration,
        "return_code": 0 if status == "success" else 1,
    }


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
