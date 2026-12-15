from pathlib import Path

import pytest

from leetcode_eprocess.batch_worker import evaluate_payload
from leetcode_eprocess.dataset import load_cases, load_problem
from leetcode_eprocess.jsonio import read_json, read_jsonl, write_json, write_jsonl
from leetcode_eprocess.paired_benchmark import (
    FrozenCandidate,
    _candidate_from_selected,
    _case_isolation_mode,
    _evaluate_with_case_controller,
    apply_task_exclusions,
    analyze_exhaustive_candidates,
    attach_separate_ebh,
    compare_legacy_audit,
    prespecified_case_sequence,
    summarize_methods,
    summarize_paired_candidates,
    write_or_amend_protocol,
)
from leetcode_eprocess.types import AttemptRecord


def test_published_candidate_prefers_relocated_code_and_preserves_summary(tmp_path):
    original = tmp_path / "old" / "final_model_medium"
    relocated = tmp_path / "new" / "final_model_medium"
    relative = Path("task_toy/one_shot/attempt_001/candidate.py")
    for root, content in ((original, "# original\n"), (relocated, "# relocated\n")):
        (root / relative).parent.mkdir(parents=True)
        (root / relative).write_text(content)
    selected = {"code_path": str(original / relative), "attempt_id": "attempt_001"}
    candidate = _candidate_from_selected(
        selected=selected, task_id="toy", difficulty="Medium", candidate_version="one_shot",
        source_root=relocated, source_task_status="ok", legacy_audit=None,
    )
    assert candidate is not None
    assert candidate.code_path == relocated / relative
    assert selected["code_path"] == str(original / relative)


def test_prespecified_sequence_is_reproducible_and_samples_with_replacement():
    cases = ["case_1", "case_2", "case_3"]

    first = prespecified_case_sequence(cases, seed="frozen:task", draws=20)
    second = prespecified_case_sequence(cases, seed="frozen:task", draws=20)

    assert first == second
    assert len(first) == 20
    assert set(first) <= set(cases)
    assert len(set(first)) < len(first)


def test_exhaustive_analysis_uses_exact_certification_pool_truth_and_shared_path(tmp_path):
    data_root = make_dataset(tmp_path)
    one = make_candidate(tmp_path, "one_shot", "one.py", "hash-one")
    repaired = make_candidate(tmp_path, "repaired", "repaired.py", "hash-repaired")
    common = [
        result("case_1", "success"),
        result("case_2", "success"),
        result("case_3", "success"),
        result("case_4", "failure"),
        result("case_5", "success"),
        result("case_6", "success"),
    ]
    evaluations = {
        ("toy", "hash-one"): {"case_results": common},
        ("toy", "hash-repaired"): {
            "case_results": [dict(row, status="success", reason="pass") for row in common]
        },
    }
    config = analysis_config(data_root)

    rows, paths = analyze_exhaustive_candidates(
        candidates=[one, repaired],
        evaluation_by_key=evaluations,
        config=config,
    )

    by_version = {row["candidate_version"]: row for row in rows}
    assert by_version["one_shot"]["certification_fail_rate"] == 0.5
    assert by_version["one_shot"]["null_true"]
    assert not by_version["one_shot"]["oracle_good"]
    assert by_version["repaired"]["certification_fail_rate"] == 0.0
    assert by_version["repaired"]["oracle_good"]
    assert by_version["one_shot"]["sequence_case_ids"] == by_version["repaired"]["sequence_case_ids"]
    assert len(paths) == 8


def test_method_and_paired_summaries_report_coverage_false_selection_and_repair_gain():
    rows = [
        benchmark_row("good", "one_shot", oracle_good=True, audit_failures=0),
        benchmark_row("bad", "one_shot", oracle_good=False, audit_failures=2),
        benchmark_row("good", "repaired", oracle_good=True, audit_failures=0),
        benchmark_row("bad", "repaired", oracle_good=True, audit_failures=0),
    ]
    rows[0]["mixture_certified"] = True
    rows[1]["mixture_certified"] = True
    rows[2]["mixture_certified"] = True
    rows[3]["mixture_certified"] = True
    rows, _ = attach_separate_ebh(rows, alpha=0.1)

    summaries = summarize_methods(rows)
    one_mixture = next(
        row
        for row in summaries
        if row["candidate_version"] == "one_shot"
        and row["difficulty"] == "Overall"
        and row["method"] == "mixture"
    )
    assert one_mixture["selected_candidates"] == 2
    assert one_mixture["false_selections"] == 1
    assert one_mixture["false_selection_rate_among_null"] == 1.0

    paired_rows, paired = summarize_paired_candidates(rows)
    assert len(paired_rows) == 2
    assert paired["one_shot_bad_to_repaired_good"] == 1


def test_audit_replay_compares_every_case_status():
    legacy = {
        "summary": {
            "sampled_case_ids": ["case_1", "case_2"],
            "failed": 1,
        },
        "case_statuses": {"case_1": "success", "case_2": "failure"},
    }
    current = {
        "case_1": result("case_1", "failure"),
        "case_2": result("case_2", "success"),
    }

    replay = compare_legacy_audit(legacy, current)

    assert replay["checked"]
    assert replay["mismatches"] == 2


def test_fork_worker_preserves_case_isolation_and_failure_reasons():
    if not hasattr(__import__("os"), "fork"):
        pytest.skip("fork backend is unavailable")
    payload = {
        "code": (
            "class Solution:\n"
            "    def solve(self, value):\n"
            "        if value < 0:\n"
            "            raise ValueError('bad')\n"
            "        return value\n"
        ),
        "entry_point": "Solution().solve",
        "timeout_sec": 1,
        "cases": [
            {"case_id": "pass", "assertion": "assert candidate(1) == 1"},
            {"case_id": "assert", "assertion": "assert candidate(1) == 2"},
            {"case_id": "runtime", "assertion": "assert candidate(-1) == 1"},
            {"case_id": "attribute", "assertion": "assert candidate.missing == 1"},
        ],
    }

    results = evaluate_payload(payload)["case_results"]

    assert [row["reason"] for row in results] == [
        "pass",
        "assertion_failed",
        "runtime_error",
        "missing_entrypoint",
    ]


def test_hybrid_worker_resets_namespace_and_routes_process_state_to_fork():
    payload = {
        "code": (
            "counter = 0\n"
            "class Solution:\n"
            "    def solve(self):\n"
            "        global counter\n"
            "        counter += 1\n"
            "        return counter\n"
        ),
        "entry_point": "Solution().solve",
        "timeout_sec": 1,
        "case_isolation": "fresh_namespace",
        "cases": [
            {"case_id": "first", "assertion": "assert candidate() == 1"},
            {"case_id": "second", "assertion": "assert candidate() == 1"},
        ],
    }

    results = evaluate_payload(payload)["case_results"]

    assert [row["status"] for row in results] == ["success", "success"]
    assert _case_isolation_mode("class Solution: pass", "hybrid_namespace_per_case") == "fresh_namespace"
    assert _case_isolation_mode("import random", "hybrid_namespace_per_case") == "fork_per_case"


def test_fresh_namespace_worker_records_timeout_without_leaking_alarm():
    payload = {
        "code": (
            "class Solution:\n"
            "    def solve(self, forever):\n"
            "        if forever:\n"
            "            while True:\n"
            "                pass\n"
            "        return 1\n"
        ),
        "entry_point": "Solution().solve",
        "timeout_sec": 0.02,
        "case_isolation": "fresh_namespace",
        "cases": [
            {"case_id": "timeout", "assertion": "assert candidate(True) == 1"},
            {"case_id": "after", "assertion": "assert candidate(False) == 1"},
        ],
    }

    results = evaluate_payload(payload)["case_results"]

    assert [row["status"] for row in results] == ["timeout", "success"]


def test_task_exclusion_removes_candidate_and_unavailable_version(tmp_path):
    candidate = make_candidate(tmp_path, "one_shot", "one.py", "hash-one")
    unavailable = [{"task_id": "toy", "candidate_version": "repaired"}]
    exclusion = [{"task_id": "toy", "excluded_on": "2026-09-20", "reason": "invalid pool"}]

    candidates, unavailable, records = apply_task_exclusions(
        [candidate], unavailable, exclusion
    )

    assert candidates == []
    assert unavailable == []
    assert records == [
        {
            **exclusion[0],
            "candidate_versions_excluded": ["one_shot"],
            "candidate_versions_already_unavailable": ["repaired"],
        }
    ]


def test_protocol_can_add_recorded_exclusion_without_invalidating_checkpoints(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    old_config = {"paper1": {"analysis_version": "v1"}, "config_path": "/tmp/config.yaml"}
    new_config = {
        "paper1": {
            "analysis_version": "v1",
            "excluded_tasks": [
                {"task_id": "toy", "excluded_on": "2026-09-20", "reason": "invalid pool"}
            ],
        },
        "config_path": "/tmp/config.yaml",
    }
    old_protocol = {"schema_version": 1, "config_sha256": "old"}
    new_protocol = {
        "schema_version": 1,
        "config_sha256": "new",
        "excluded_tasks": new_config["paper1"]["excluded_tasks"],
    }
    write_json(output / "config_snapshot.json", old_config)
    write_json(output / "frozen_protocol.json", old_protocol)
    checkpoint = output / "exhaustive" / "other" / "hash.json"
    write_json(checkpoint, {"preserved": True})

    write_or_amend_protocol(
        output_root=output,
        protocol_record=new_protocol,
        config=new_config,
    )

    assert checkpoint.exists()
    assert read_jsonl(output / "protocol_amendments.jsonl")[0]["added_exclusions"][0]["task_id"] == "toy"
    assert read_json(output / "frozen_protocol.json")["excluded_tasks"][0]["task_id"] == "toy"


def test_protocol_can_tighten_resource_policy_without_invalidating_checkpoints(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    old_config = {
        "paper1": {"analysis_version": "v1"},
        "execution": {"workers": 8},
        "config_path": "/tmp/config.yaml",
    }
    new_config = {
        "paper1": {"analysis_version": "v1"},
        "execution": {"workers": 2, "memory_limit_mb": 1024},
        "config_path": "/tmp/config.yaml",
    }
    old_protocol = {"schema_version": 1, "config_sha256": "old"}
    new_protocol = {
        "schema_version": 1,
        "config_sha256": "new",
        "execution_workers": 2,
        "memory_limit_mb": 1024,
    }
    write_json(output / "config_snapshot.json", old_config)
    write_json(output / "frozen_protocol.json", old_protocol)
    checkpoint = output / "exhaustive" / "toy" / "hash.json"
    write_json(checkpoint, {"preserved": True})

    write_or_amend_protocol(
        output_root=output,
        protocol_record=new_protocol,
        config=new_config,
    )

    amendment = read_jsonl(output / "protocol_amendments.jsonl")[0]
    assert checkpoint.exists()
    assert amendment["amendment_type"] == "resource_policy"
    assert amendment["previous_execution"] == {"workers": 8, "memory_limit_mb": None}
    assert amendment["amended_execution"] == {"workers": 2, "memory_limit_mb": 1024}


@pytest.mark.parametrize("case_isolation", ["fresh_namespace", "fork_per_case"])
def test_case_controller_stops_candidate_that_exceeds_memory_limit(tmp_path, case_isolation):
    if case_isolation == "fork_per_case" and not hasattr(__import__("os"), "fork"):
        pytest.skip("fork backend is unavailable")
    data_root = make_dataset(tmp_path)
    problem = load_problem(data_root, "toy")
    cases = load_cases(data_root, "toy")
    code_path = tmp_path / "memory_hog.py"
    code_path.write_text("# supplied directly to the controller\n", encoding="utf-8")
    attempt = AttemptRecord(
        attempt_id="memory-hog",
        task_id="toy",
        provider_type="test",
        code_path=code_path,
        metadata={},
    )
    code = (
        "import time\n"
        "class Solution:\n"
        "    def solve(self):\n"
        "        self.data = bytearray(128 * 1024 * 1024)\n"
        "        time.sleep(0.5)\n"
        "        return 1\n"
    )

    results, effective_isolation = _evaluate_with_case_controller(
        attempt=attempt,
        problem=problem,
        cases=cases,
        temp_root=tmp_path / "controllers",
        timeout_sec=2,
        code=code,
        case_isolation=case_isolation,
        memory_limit_mb=64,
    )

    assert len(results) == len(cases)
    assert {row["reason"] for row in results} == {"memory_limit"}
    assert effective_isolation == "fork_per_case"


def make_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    write_json(
        root / "problems" / "toy.json",
        {
            "task_id": "toy",
            "question_id": 1,
            "difficulty": "Medium",
            "tags": [],
            "problem_description": "toy",
            "starter_code": "",
            "entry_point": "Solution().solve",
            "source_split": "test",
            "reference_solution_path": "reference_solutions/toy.py",
            "cases_path": "cases/toy.jsonl",
        },
    )
    write_jsonl(
        root / "cases" / "toy.jsonl",
        [
            {"task_id": "toy", "case_id": f"case_{index}", "assertion": "assert candidate() == 1"}
            for index in range(1, 7)
        ],
    )
    write_json(
        root / "case_splits" / "toy.json",
        {
            "task_id": "toy",
            "total_cases": 6,
            "search_indices": [0, 1],
            "certification_indices": [2, 3],
            "audit_indices": [4, 5],
        },
    )
    return root


def make_candidate(tmp_path: Path, version: str, name: str, digest: str) -> FrozenCandidate:
    path = tmp_path / name
    path.write_text("class Solution:\n    pass\n", encoding="utf-8")
    return FrozenCandidate(
        task_id="toy",
        difficulty="Medium",
        candidate_version=version,
        attempt_id=f"{version}-attempt",
        code_path=path,
        code_sha256=digest,
        source_run=tmp_path,
        source_task_status="ok",
        legacy_audit=None,
    )


def analysis_config(data_root: Path) -> dict:
    return {
        "paths": {"data_root": str(data_root)},
        "paper1": {"certification_sequence_seed": "frozen"},
        "evalues": {
            "q0": 0.3,
            "alpha": 0.1,
            "q1_grid": [0.02, 0.1],
            "mixture_weights": [0.5, 0.5],
            "initial_capital": 1.0,
        },
        "certification": {"max_draws": 4},
    }


def result(case_id: str, status: str) -> dict:
    return {
        "case_id": case_id,
        "status": status,
        "reason": "pass" if status == "success" else "assertion_failed",
    }


def benchmark_row(task_id: str, version: str, *, oracle_good: bool, audit_failures: int) -> dict:
    return {
        "task_id": task_id,
        "difficulty": "Medium",
        "candidate_version": version,
        "attempt_id": f"{version}-{task_id}",
        "code_sha256": f"{version}-{task_id}",
        "sequence_seed": f"seed:{task_id}",
        "oracle_good": oracle_good,
        "null_true": not oracle_good,
        "mixture_certified": False,
        "mixture_crossing_time": 4,
        "mixture_operational_draws": 4,
        "mixture_final_e": 100.0 if oracle_good else 20.0,
        "mixture_final_log_e": 4.605 if oracle_good else 2.996,
        "fixed_sample_certified": oracle_good,
        "fixed_q1_0p02_certified": oracle_good,
        "fixed_q1_0p02_crossing_time": 4 if oracle_good else None,
        "audit_failures": audit_failures,
        "audit_total": 10,
        "audit_fail_rate": audit_failures / 10,
        "certification_fail_rate": 0.0 if oracle_good else 0.5,
    }
