from __future__ import annotations

import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

from .certification import analyze_certification_outcomes
from .dataset import ensure_case_split, load_case_split, load_cases, load_problem, subset_cases
from .evaluator import CandidateEvaluator
from .evalues import binomial_lower_tail_pvalue, should_stop_log, update_log_mixture_eprocess
from .jsonio import append_jsonl, read_json, write_json, write_jsonl
from .multiple_testing import write_ebh_report
from .openai_provider import OpenAIAttemptProvider, ReferenceAttemptProvider
from .procedure import build_history_entry, run_search_loop, select_candidate
from .runner import PythonCaseRunner
from .types import AttemptRecord, AttemptResult, AttemptStatus, LoopState, ProblemSpec, TestCase, dataclass_to_dict

ARM_ONE_SHOT = "one_shot"
ARM_REPAIR_FIXED = "repair_fixed"
ARM_REPAIR_EPROCESS = "repair_eprocess"
EXPERIMENT_ARMS = (ARM_ONE_SHOT, ARM_REPAIR_FIXED, ARM_REPAIR_EPROCESS)
RESULT_COLUMNS = [
    "task_id",
    "difficulty",
    "case_count",
    "arm",
    "model",
    "seed",
    "q0",
    "q1",
    "alpha",
    "status",
    "method",
    "model_calls",
    "search_failures_by_attempt",
    "selected_attempt",
    "certification_draws",
    "certification_unique_cases",
    "certification_failures",
    "final_e_value",
    "final_log_e_value",
    "fixed_sample_p_value",
    "certificate_decision",
    "certification_stop_reason",
    "audit_failures",
    "audit_total",
    "audit_fail_rate",
    "repair_gain_vs_one_shot_audit_fail_rate",
    "tokens",
    "cost",
    "latency_sec",
    "execution_time_sec",
    "error_type",
    "error",
]
PAPER1_TASK_COLUMNS = [
    "task_id",
    "difficulty",
    "model",
    "seed",
    "status",
    "certification_mode",
    "q0",
    "alpha",
    "q1_grid",
    "mixture_weights",
    "selected_candidate_id",
    "search_attempts",
    "certification_draws",
    "certification_failures",
    "mixture_certified",
    "mixture_tau",
    "mixture_final_log_M",
    "best_grid_q1",
    "best_grid_tau",
    "maximum_log_regret",
    "regret_bound_holds",
    "fixed_sample_certified",
    "fixed_sample_p_value",
    "audit_failures",
    "audit_total",
    "audit_fail_rate",
    "model_calls",
    "tokens",
    "cost",
    "latency_sec",
    "execution_time_sec",
    "error_type",
    "error",
]
PAPER1_METHOD_COLUMNS = [
    "task_id",
    "difficulty",
    "model",
    "seed",
    "status",
    "certification_mode",
    "q0",
    "alpha",
    "method",
    "q1",
    "weight",
    "certified",
    "crossing_time",
    "final_log_M",
    "final_M",
    "p_value",
    "total_draws",
    "total_failures",
    "audit_failures",
    "audit_total",
    "audit_fail_rate",
    "error_type",
    "error",
]


def run_experiment_tasks(
    *,
    config: dict[str, Any],
    task_ids: list[str],
    run_label: str | None = None,
    provider_type: str | None = None,
    certification_rounds: int | None = None,
    overwrite_splits: bool = False,
    continue_on_error: bool = True,
    resume: bool = False,
) -> dict[str, Any]:
    runs_root = Path(config["paths"]["runs_root"])
    label = run_label or datetime.now(timezone.utc).strftime("experiment_arms_%Y%m%dT%H%M%SZ")
    procedure_root = runs_root / label
    procedure_root.mkdir(parents=True, exist_ok=resume)
    config_snapshot_path = procedure_root / "config_snapshot.json"
    if resume and config_snapshot_path.exists():
        existing_config = read_json(config_snapshot_path)
        if existing_config != config:
            raise ValueError(
                f"resume config differs from the existing snapshot: {config_snapshot_path}"
            )
    else:
        write_json(config_snapshot_path, config)
    runner = PythonCaseRunner(
        config["paths"]["temp_root"],
        timeout_sec=config["execution"]["timeout_sec"],
        cleanup_workdir=config["execution"].get("cleanup_workdir", True),
    )
    evaluator = CandidateEvaluator(runner)
    summary_path = procedure_root / "procedure_summary.json"
    summary = read_json(summary_path) if resume and summary_path.exists() else {
        "procedure_root": str(procedure_root),
        "mode": "experiment_arms",
        "certification_mode": config.get("certification", {}).get("mode", "benchmark"),
        "arms": list(EXPERIMENT_ARMS),
        "provider_type": provider_type or config["attempt_provider"]["provider_type"],
        "task_ids": task_ids,
        "tasks": [],
    }
    if resume and summary_path.exists():
        if summary.get("task_ids") != task_ids:
            raise ValueError(
                "resume task list differs from procedure_summary.json; "
                "reuse the original config, filters, seed, and run label"
            )
        expected_provider = provider_type or config["attempt_provider"]["provider_type"]
        if summary.get("provider_type") != expected_provider:
            raise ValueError(
                "resume provider differs from procedure_summary.json: "
                f"{summary.get('provider_type')} != {expected_provider}"
            )
    completed = {task.get("task_id") for task in summary.get("tasks", []) if task.get("status") != "error"}
    provider_kind = provider_type or config["attempt_provider"]["provider_type"]
    print(f"procedure_root: {procedure_root}", flush=True)
    print(f"selected_tasks: {len(task_ids)}", flush=True)
    print(f"experiment_arms: {', '.join(EXPERIMENT_ARMS)}", flush=True)
    for index, task_id in enumerate(task_ids, start=1):
        if task_id in completed:
            print(f"\n[{index}/{len(task_ids)}] skipping already completed {task_id}", flush=True)
            continue
        print(f"\n[{index}/{len(task_ids)}] starting {task_id}", flush=True)
        task_exception: Exception | None = None
        try:
            task_summary = run_experiment_one_task(
                config=config,
                task_id=task_id,
                procedure_root=procedure_root,
                evaluator=evaluator,
                provider_type=provider_kind,
                certification_rounds=certification_rounds,
                overwrite_splits=overwrite_splits,
            )
            task_summary["status"] = "ok"
        except Exception as exc:
            task_exception = exc
            task_summary = {
                "status": "error",
                "task_id": task_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            print(f"[{index}/{len(task_ids)}] error {task_summary}", flush=True)
        replace_task_summary(summary, task_summary)
        write_json(summary_path, summary)
        write_experiment_results(procedure_root, summary, config)
        print_task_progress(index, len(task_ids), task_summary, procedure_root)
        if task_exception is not None and not continue_on_error:
            raise task_exception
    return summary


def replace_task_summary(summary: dict[str, Any], task_summary: dict[str, Any]) -> None:
    """Insert one canonical task record, replacing any earlier error retries."""
    task_id = task_summary.get("task_id")
    tasks = list(summary.get("tasks") or [])
    matching_indices = [index for index, task in enumerate(tasks) if task.get("task_id") == task_id]
    if not matching_indices:
        tasks.append(task_summary)
    else:
        insert_at = matching_indices[0]
        tasks = [task for task in tasks if task.get("task_id") != task_id]
        tasks.insert(insert_at, task_summary)
    summary["tasks"] = tasks


def run_experiment_one_task(
    *,
    config: dict[str, Any],
    task_id: str,
    procedure_root: Path,
    evaluator: CandidateEvaluator,
    provider_type: str,
    certification_rounds: int | None,
    overwrite_splits: bool,
) -> dict[str, Any]:
    data_root = Path(config["paths"]["data_root"])
    problem = load_problem(data_root, task_id)
    cases = load_cases(data_root, task_id)
    ensure_case_split(
        data_root,
        task_id,
        seed=config["sampling"]["split_seed"],
        search_fraction=config["sampling"]["search_fraction"],
        certification_fraction=config["sampling"]["certification_fraction"],
        overwrite=overwrite_splits,
    )
    split = load_case_split(data_root, task_id)
    search_cases = subset_cases(cases, split["search_indices"])
    cert_cases = subset_cases(cases, split["certification_indices"])
    audit_cases = subset_cases(cases, split["audit_indices"])
    task_root = procedure_root / f"task_{task_id}"
    task_root.mkdir(parents=True, exist_ok=True)
    reset_incomplete_task_logs(task_root)

    one_shot = run_one_shot_arm(
        config=config,
        problem=problem,
        audit_cases=audit_cases,
        evaluator=evaluator,
        provider=make_provider(provider_type, task_id, task_root / ARM_ONE_SHOT / "llm_attempts", config),
        run_root=task_root / ARM_ONE_SHOT,
    )

    repair_provider = make_provider(provider_type, task_id, task_root / "repair_search" / "llm_attempts", config)
    repair_search = run_search_loop(
        config=config,
        problem=problem,
        cases=search_cases,
        evaluator=evaluator,
        provider=repair_provider,
        run_root=task_root / "repair_search",
    )
    selected = select_candidate(repair_search, task_id)
    repair_fixed = {"arm": ARM_REPAIR_FIXED, "status": "no_selected_candidate"}
    repair_eprocess = {"arm": ARM_REPAIR_EPROCESS, "status": "no_selected_candidate"}
    certification_analysis = None
    certification_execution = None
    if selected is not None:
        certification_mode = config.get("certification", {}).get("mode", "benchmark")
        batch_size = int(config["sampling"]["certification_case_sample_size"])
        max_certification_draws = (
            batch_size * certification_rounds
            if certification_rounds is not None
            else int(config.get("certification", {}).get("max_draws", 3 * batch_size))
        )
        analysis_rounds = math.ceil(max_certification_draws / batch_size)
        cert_sequence_seed = certification_sequence_seed(config, task_id, max_certification_draws)
        cert_sequence = evaluator.select_cases(cert_cases, max_certification_draws, cert_sequence_seed, sample_with_replacement=True)
        write_json(
            task_root / "certification_sequence.json",
            {
                "seed": cert_sequence_seed,
                "sample_with_replacement": True,
                "requested_draws": max_certification_draws,
                "case_ids": [case.case_id for case in cert_sequence],
            },
        )
        certification_result = execute_certification_path(
            problem=problem,
            cert_sequence=cert_sequence,
            evaluator=evaluator,
            attempt=selected,
            sequence_seed=cert_sequence_seed,
            run_root=task_root / "certification",
            mode=certification_mode,
            config=config,
        )
        failure_path = [int(result.status != AttemptStatus.SUCCESS) for result in certification_result.case_results]
        certification_analysis = analyze_certification_outcomes(
            failure_path,
            q0=float(config["evalues"]["q0"]),
            alpha=float(config["evalues"]["alpha"]),
            q1_grid=config["evalues"]["q1_grid"],
            mixture_weights=config["evalues"]["mixture_weights"],
            initial_capital=float(config["evalues"]["initial_capital"]),
        )
        write_certification_analysis(task_root / "certification", certification_analysis)
        certification_execution = summarize_attempt_result(certification_result)
        if certification_mode == "benchmark":
            repair_fixed = run_repair_fixed_arm(
                config=config,
                problem=problem,
                evaluator=evaluator,
                attempt=selected,
                sequence_seed=cert_sequence_seed,
                certification_result=certification_result,
                run_root=task_root / ARM_REPAIR_FIXED,
            )
            repair_eprocess = run_repair_eprocess_arm(
                config=config,
                problem=problem,
                evaluator=evaluator,
                attempt=selected,
                sequence_seed=cert_sequence_seed,
                certification_result=certification_result,
                run_root=task_root / ARM_REPAIR_EPROCESS,
                rounds=analysis_rounds,
            )
        else:
            repair_fixed = {
                "arm": ARM_REPAIR_FIXED,
                "status": "not_run_in_operational_mode",
                "method": "fixed_sample_exact_binomial",
            }
            write_json(task_root / ARM_REPAIR_FIXED / "final_summary.json", repair_fixed)
            repair_eprocess = operational_mixture_summary(
                attempt=selected,
                certification_result=certification_result,
                analysis=certification_analysis,
            )
            write_json(task_root / ARM_REPAIR_EPROCESS / "final_summary.json", repair_eprocess)
        audit_result = evaluate_audit(config=config, problem=problem, audit_cases=audit_cases, evaluator=evaluator, attempt=selected)
        if certification_mode == "benchmark":
            attach_audit_result(task_root / ARM_REPAIR_FIXED, repair_fixed, audit_result)
        attach_audit_result(task_root / ARM_REPAIR_EPROCESS, repair_eprocess, audit_result)

    return {
        "task_id": task_id,
        "difficulty": problem.difficulty,
        "case_count": len(cases),
        "certification_mode": config.get("certification", {}).get("mode", "benchmark"),
        "split": split,
        "selected_candidate": dataclass_to_dict(selected) if selected else None,
        "certification_execution": certification_execution,
        "certification_analysis": certification_analysis_summary(certification_analysis),
        "repair_search": repair_search.final_summary(),
        "repair_search_attempts": summarize_history(repair_search),
        "arms": {
            ARM_ONE_SHOT: one_shot,
            ARM_REPAIR_FIXED: repair_fixed,
            ARM_REPAIR_EPROCESS: repair_eprocess,
        },
    }


def reset_incomplete_task_logs(task_root: Path) -> None:
    """Rebuild append-only derived logs while retaining paid API checkpoints."""
    for path in task_root.rglob("*.jsonl"):
        if "llm_attempts" not in path.parts:
            path.unlink()


def run_one_shot_arm(
    *,
    config: dict[str, Any],
    problem: ProblemSpec,
    audit_cases: list[TestCase],
    evaluator: CandidateEvaluator,
    provider,
    run_root: Path,
) -> dict[str, Any]:
    run_root.mkdir(parents=True, exist_ok=True)
    attempt = provider.next_attempt(problem, [])
    if attempt is None:
        summary = {"arm": ARM_ONE_SHOT, "status": "no_attempt"}
        write_json(run_root / "final_summary.json", summary)
        return summary
    append_jsonl(run_root / "attempts.jsonl", dataclass_to_dict(attempt))
    audit_result = evaluate_audit(config=config, problem=problem, audit_cases=audit_cases, evaluator=evaluator, attempt=attempt)
    append_jsonl(run_root / "audit.jsonl", dataclass_to_dict(audit_result))
    summary = {
        "arm": ARM_ONE_SHOT,
        "status": "ok",
        "selected_candidate": dataclass_to_dict(attempt),
        "model_calls": attempt_model_calls(attempt),
        "audit": summarize_attempt_result(audit_result),
    }
    write_json(run_root / "final_summary.json", summary)
    return summary


def run_repair_fixed_arm(
    *,
    config: dict[str, Any],
    problem: ProblemSpec,
    evaluator: CandidateEvaluator,
    attempt: AttemptRecord,
    sequence_seed: str,
    certification_result: AttemptResult,
    run_root: Path,
) -> dict[str, Any]:
    run_root.mkdir(parents=True, exist_ok=True)
    fixed_attempt = AttemptRecord(f"{attempt.attempt_id}_fixed_cert_001", attempt.task_id, f"{attempt.provider_type}_fixed_certification", attempt.code_path, dict(attempt.metadata))
    append_jsonl(run_root / "attempts.jsonl", dataclass_to_dict(fixed_attempt))
    grading = derive_certification_result(
        source=certification_result,
        attempt=fixed_attempt,
        evaluator=evaluator,
        start=0,
        end=certification_result.total_cases,
        sequence_seed=sequence_seed,
    )
    append_jsonl(run_root / "grading.jsonl", dataclass_to_dict(grading))
    p_value = binomial_lower_tail_pvalue(grading.failure_cases, grading.total_cases, float(config["evalues"]["q0"]))
    certified = p_value <= float(config["evalues"]["alpha"])
    summary = {
        "arm": ARM_REPAIR_FIXED,
        "status": "ok",
        "method": "fixed_sample_exact_binomial",
        "certified": certified,
        "stop_reason": "fixed_sample_rejected" if certified else "fixed_sample_not_rejected",
        "p_value": p_value,
        "selected_candidate": dataclass_to_dict(attempt),
        "total_draws": grading.total_cases,
        "unique_case_count": len(set(grading.sampled_case_ids)),
        "total_failures": grading.failure_cases,
        "certification": summarize_attempt_result(grading),
        "certification_runtime_sec_total": grading.runtime_sec_total,
    }
    write_json(run_root / "final_summary.json", summary)
    return summary


def run_repair_eprocess_arm(
    *,
    config: dict[str, Any],
    problem: ProblemSpec,
    evaluator: CandidateEvaluator,
    attempt: AttemptRecord,
    sequence_seed: str,
    certification_result: AttemptResult,
    run_root: Path,
    rounds: int,
) -> dict[str, Any]:
    run_root.mkdir(parents=True, exist_ok=True)
    batch_size = int(config["sampling"]["certification_case_sample_size"])
    initial_capital = float(config["evalues"]["initial_capital"])
    state = LoopState(problem.task_id, alpha=float(config["evalues"]["alpha"]), current_M=initial_capital, current_log_M=math.log(initial_capital), best_attempt_id=attempt.attempt_id, best_code_path=str(attempt.code_path))
    for idx in range(rounds):
        start = idx * batch_size
        end = min(start + batch_size, certification_result.total_cases)
        if start >= end:
            break
        round_attempt = AttemptRecord(f"{attempt.attempt_id}_cert_{idx + 1:03d}", attempt.task_id, f"{attempt.provider_type}_certification", attempt.code_path, dict(attempt.metadata))
        append_jsonl(run_root / "attempts.jsonl", dataclass_to_dict(round_attempt))
        grading = derive_certification_result(
            source=certification_result,
            attempt=round_attempt,
            evaluator=evaluator,
            start=start,
            end=end,
            sequence_seed=f"{sequence_seed}:batch:{idx}",
        )
        append_jsonl(run_root / "grading.jsonl", dataclass_to_dict(grading))
        entry = build_history_entry(config, round_attempt, grading, state.current_log_M)
        append_jsonl(run_root / "eprocess.jsonl", dataclass_to_dict(entry.evalue))
        state.history.append(entry)
        state.current_M = entry.evalue.M_t
        state.current_log_M = entry.evalue.log_M_t
        state.best_z_fail = entry.evalue.z_fail
        if entry.stopped_after_attempt:
            state.stopped = True
            state.stop_reason = "threshold_crossed"
            break
    if state.stop_reason is None:
        state.stop_reason = "max_certification_rounds_reached"
    summary = state.final_summary()
    summary.update({
        "arm": ARM_REPAIR_EPROCESS,
        "status": "ok",
        "method": "anytime_eprocess",
        "certified": state.stop_reason == "threshold_crossed",
        "selected_candidate": dataclass_to_dict(attempt),
        "certification_runtime_sec_total": sum(
            entry.grading.runtime_sec_total or 0.0
            for entry in state.history
        ),
    })
    write_json(run_root / "final_summary.json", summary)
    return summary


def execute_certification_path(
    *,
    problem: ProblemSpec,
    cert_sequence: list[TestCase],
    evaluator: CandidateEvaluator,
    attempt: AttemptRecord,
    sequence_seed: str,
    run_root: Path,
    mode: str,
    config: dict[str, Any],
) -> AttemptResult:
    run_root.mkdir(parents=True, exist_ok=True)
    path_attempt = AttemptRecord(
        f"{attempt.attempt_id}_certification_path",
        attempt.task_id,
        f"{attempt.provider_type}_certification_path",
        attempt.code_path,
        dict(attempt.metadata),
    )
    if mode == "benchmark":
        result = evaluator.evaluate_cases(
            attempt=path_attempt,
            problem=problem,
            cases=cert_sequence,
            sample_seed=sequence_seed,
            sample_with_replacement=True,
            requested_sample_size=len(cert_sequence),
        )
        operational_stop = False
    elif mode == "operational":
        result = evaluate_operational_certification_path(
            config=config,
            problem=problem,
            cert_sequence=cert_sequence,
            evaluator=evaluator,
            attempt=path_attempt,
            sequence_seed=sequence_seed,
        )
        operational_stop = result.total_cases < len(cert_sequence)
    else:
        raise ValueError(f"unknown certification mode {mode!r}")
    write_jsonl(run_root / "attempts.jsonl", [dataclass_to_dict(path_attempt)])
    write_jsonl(run_root / "grading.jsonl", [dataclass_to_dict(result)])
    outcomes = [
        {
            "draw_index": draw_index,
            "case_id": case_id,
            "failure": int(case_result.status != AttemptStatus.SUCCESS),
            "status": case_result.status.value,
            "reason": case_result.reason.value,
            "runtime_sec": case_result.duration_sec,
            "return_code": case_result.return_code,
            "sequence_seed": sequence_seed,
        }
        for draw_index, (case_id, case_result) in enumerate(
            zip(result.sampled_case_ids, result.case_results),
            start=1,
        )
    ]
    write_jsonl(run_root / "outcomes.jsonl", outcomes)
    write_json(
        run_root / "final_summary.json",
        {
            "task_id": problem.task_id,
            "selected_attempt_id": attempt.attempt_id,
            "mode": mode,
            "sequence_seed": sequence_seed,
            "planned_draws": len(cert_sequence),
            "total_draws": result.total_cases,
            "unique_case_count": len(set(result.sampled_case_ids)),
            "total_failures": result.failure_cases,
            "runtime_sec_total": result.runtime_sec_total,
            "operational_stop": operational_stop,
            "outcomes_path": str(run_root / "outcomes.jsonl"),
        },
    )
    return result


def evaluate_operational_certification_path(
    *,
    config: dict[str, Any],
    problem: ProblemSpec,
    cert_sequence: list[TestCase],
    evaluator: CandidateEvaluator,
    attempt: AttemptRecord,
    sequence_seed: str,
) -> AttemptResult:
    evalues = config["evalues"]
    component_log_M = [math.log(float(evalues["initial_capital"]))] * len(evalues["q1_grid"])
    case_results = []
    sampled_case_ids = []
    for draw_index, case in enumerate(cert_sequence, start=1):
        draw_result = evaluator.evaluate_cases(
            attempt=attempt,
            problem=problem,
            cases=[case],
            sample_seed=f"{sequence_seed}:draw:{draw_index}",
            sample_with_replacement=True,
            requested_sample_size=1,
        )
        case_results.extend(draw_result.case_results)
        sampled_case_ids.extend(draw_result.sampled_case_ids)
        failure = int(draw_result.failure_cases > 0)
        component_log_M, mixture_log_M = update_log_mixture_eprocess(
            component_log_M,
            z_fail=failure,
            m=1,
            q0=float(evalues["q0"]),
            q1_grid=evalues["q1_grid"],
            weights=evalues["mixture_weights"],
        )
        if should_stop_log(mixture_log_M, float(evalues["alpha"])):
            break
    return build_attempt_result(
        task_id=problem.task_id,
        attempt_id=attempt.attempt_id,
        case_results=case_results,
        sampled_case_ids=sampled_case_ids,
        evaluator=evaluator,
        metadata={
            "sample_seed": sequence_seed,
            "sample_with_replacement": True,
            "requested_sample_size": len(cert_sequence),
            "certification_mode": "operational",
        },
    )


def build_attempt_result(
    *,
    task_id: str,
    attempt_id: str,
    case_results: list,
    sampled_case_ids: list[str],
    evaluator: CandidateEvaluator,
    metadata: dict[str, Any],
) -> AttemptResult:
    success_cases = sum(result.status == AttemptStatus.SUCCESS for result in case_results)
    durations = [result.duration_sec for result in case_results if result.duration_sec is not None]
    return AttemptResult(
        task_id,
        attempt_id,
        len(case_results),
        success_cases,
        len(case_results) - success_cases,
        case_results,
        sampled_case_ids,
        evaluator.build_feedback_summary(case_results),
        sum(durations) if durations else None,
        mean(durations) if durations else None,
        max(durations) if durations else None,
        metadata,
    )


def write_certification_analysis(run_root: Path, analysis: dict[str, Any]) -> None:
    summary = certification_analysis_summary(analysis)
    write_json(run_root / "analysis_summary.json", summary)
    write_jsonl(run_root / "analysis_paths.jsonl", analysis["paths"])


def certification_analysis_summary(analysis: dict[str, Any] | None) -> dict[str, Any] | None:
    if analysis is None:
        return None
    return {key: value for key, value in analysis.items() if key != "paths"}


def operational_mixture_summary(
    *,
    attempt: AttemptRecord,
    certification_result: AttemptResult,
    analysis: dict[str, Any],
) -> dict[str, Any]:
    return {
        "arm": ARM_REPAIR_EPROCESS,
        "status": "ok",
        "method": "mixture_eprocess_operational",
        "certified": analysis["mixture_certified"],
        "stop_reason": "threshold_crossed" if analysis["mixture_certified"] else "max_draws_reached",
        "selected_candidate": dataclass_to_dict(attempt),
        "total_draws": certification_result.total_cases,
        "unique_case_count": len(set(certification_result.sampled_case_ids)),
        "total_failures": certification_result.failure_cases,
        "final_M": analysis["mixture_final_M"],
        "final_log_M": analysis["mixture_final_log_M"],
        "mixture_crossing_time": analysis["mixture_crossing_time"],
        "component_results": analysis["component_results"],
        "certification_runtime_sec_total": certification_result.runtime_sec_total,
    }


def derive_certification_result(
    *,
    source: AttemptResult,
    attempt: AttemptRecord,
    evaluator: CandidateEvaluator,
    start: int,
    end: int,
    sequence_seed: str,
) -> AttemptResult:
    case_results = [replace(result, attempt_id=attempt.attempt_id) for result in source.case_results[start:end]]
    sampled_case_ids = source.sampled_case_ids[start:end]
    success_cases = sum(result.status == AttemptStatus.SUCCESS for result in case_results)
    durations = [result.duration_sec for result in case_results if result.duration_sec is not None]
    return AttemptResult(
        source.task_id,
        attempt.attempt_id,
        len(case_results),
        success_cases,
        len(case_results) - success_cases,
        case_results,
        sampled_case_ids,
        evaluator.build_feedback_summary(case_results),
        sum(durations) if durations else None,
        mean(durations) if durations else None,
        max(durations) if durations else None,
        {
            "sample_seed": sequence_seed,
            "sample_with_replacement": True,
            "requested_sample_size": len(case_results),
            "derived_from_certification_path": True,
        },
    )


def evaluate_audit(*, config: dict[str, Any], problem: ProblemSpec, audit_cases: list[TestCase], evaluator: CandidateEvaluator, attempt: AttemptRecord):
    return evaluator.evaluate_cases(
        attempt=AttemptRecord(f"{attempt.attempt_id}_audit", attempt.task_id, f"{attempt.provider_type}_audit", attempt.code_path, dict(attempt.metadata)),
        problem=problem,
        cases=audit_cases,
        sample_seed=f"{config['sampling']['split_seed']}:{problem.task_id}:audit",
        sample_with_replacement=False,
        requested_sample_size=len(audit_cases),
    )


def summarize_attempt_result(result) -> dict[str, Any]:
    fail_rate = result.failure_cases / result.total_cases if result.total_cases else None
    return {
        "total": result.total_cases,
        "failed": result.failure_cases,
        "succeeded": result.success_cases,
        "fail_rate": fail_rate,
        "pass_rate": 1.0 - fail_rate if fail_rate is not None else None,
        "sampled_case_ids": list(result.sampled_case_ids),
        "unique_case_count": len(set(result.sampled_case_ids)),
        "feedback": result.feedback_summary.text_summary if result.feedback_summary else "",
        "runtime_sec_total": result.runtime_sec_total,
        "runtime_sec_mean": result.runtime_sec_mean,
        "runtime_sec_max": result.runtime_sec_max,
        "metadata": dict(result.metadata),
    }


def attach_audit_result(run_root: Path, summary: dict[str, Any], audit_result) -> None:
    append_jsonl(run_root / "audit.jsonl", dataclass_to_dict(audit_result))
    summary["audit"] = summarize_attempt_result(audit_result)
    write_json(run_root / "final_summary.json", summary)


def summarize_history(state: LoopState) -> list[dict[str, Any]]:
    return [
        {
            "attempt_id": entry.attempt.attempt_id,
            "provider_type": entry.attempt.provider_type,
            "failed": entry.grading.failure_cases,
            "total": entry.grading.total_cases,
            "fail_rate": entry.grading.failure_cases / entry.grading.total_cases if entry.grading.total_cases else None,
            "became_best_candidate": entry.became_best_candidate,
            "used_model_call": bool(entry.attempt.metadata.get("used_model_call", entry.attempt.provider_type == "openai")),
            "input_tokens": entry.attempt.metadata.get("input_tokens"),
            "output_tokens": entry.attempt.metadata.get("output_tokens"),
            "total_tokens": entry.attempt.metadata.get("total_tokens"),
            "cost": entry.attempt.metadata.get("cost"),
            "api_latency_sec": entry.attempt.metadata.get("api_latency_sec"),
        }
        for entry in state.history
    ]


def write_experiment_results(procedure_root: Path, summary: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [normalize_result_row(row) for row in flatten_experiment_summary(summary, config)]
    jsonl_path = procedure_root / "task_arm_seed_results.jsonl"
    csv_path = procedure_root / "task_arm_seed_results.csv"
    jsonl_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
            writer.writeheader()
            writer.writerows({_csv_key: _csv_value(value) for _csv_key, value in row.items()} for row in rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    write_paper1_results(procedure_root, summary, config)
    write_ebh_report(procedure_root, rows, alpha=float(config["evalues"]["alpha"]), arm=ARM_REPAIR_EPROCESS)
    return rows


def write_paper1_results(
    procedure_root: Path,
    summary: dict[str, Any],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    task_rows = [normalize_columns(row, PAPER1_TASK_COLUMNS) for row in flatten_paper1_task_results(summary, config)]
    method_rows = [normalize_columns(row, PAPER1_METHOD_COLUMNS) for row in flatten_paper1_method_results(summary, config)]
    write_result_table(procedure_root / "paper1_task_results", task_rows, PAPER1_TASK_COLUMNS)
    write_result_table(procedure_root / "paper1_method_results", method_rows, PAPER1_METHOD_COLUMNS)
    return task_rows, method_rows


def write_result_table(path_without_suffix: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    jsonl_path = path_without_suffix.with_suffix(".jsonl")
    csv_path = path_without_suffix.with_suffix(".csv")
    jsonl_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    if not rows:
        csv_path.write_text("", encoding="utf-8")
        return
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {column: _csv_value(row.get(column)) for column in columns}
            for row in rows
        )


def flatten_paper1_task_results(summary: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    experiment_seed, model = experiment_seed_and_model(summary, config)
    rows = []
    for task in summary.get("tasks", []):
        base = paper1_base_row(config, task, experiment_seed, model)
        if task.get("status") == "error":
            rows.append(base | {
                "status": "error",
                "error_type": task.get("error_type"),
                "error": task.get("error"),
            })
            continue
        analysis = task.get("certification_analysis") or {}
        arms = task.get("arms") or {}
        fixed = arms.get(ARM_REPAIR_FIXED) or {}
        repair = arms.get(ARM_REPAIR_EPROCESS) or {}
        audit = repair.get("audit") or fixed.get("audit") or {}
        execution = task.get("certification_execution") or {}
        rows.append(base | {
            "status": "ok" if analysis else repair.get("status", task.get("status", "ok")),
            "selected_candidate_id": (task.get("selected_candidate") or {}).get("attempt_id"),
            "search_attempts": (task.get("repair_search") or {}).get("attempt_count"),
            "certification_draws": analysis.get("total_draws"),
            "certification_failures": analysis.get("total_failures"),
            "mixture_certified": analysis.get("mixture_certified"),
            "mixture_tau": analysis.get("mixture_crossing_time"),
            "mixture_final_log_M": analysis.get("mixture_final_log_M"),
            "best_grid_q1": analysis.get("best_grid_q1"),
            "best_grid_tau": analysis.get("best_grid_crossing_time"),
            "maximum_log_regret": analysis.get("maximum_log_regret"),
            "regret_bound_holds": analysis.get("regret_bound_holds"),
            "fixed_sample_certified": fixed.get("certified"),
            "fixed_sample_p_value": fixed.get("p_value"),
            "audit_failures": audit.get("failed"),
            "audit_total": audit.get("total"),
            "audit_fail_rate": audit.get("fail_rate"),
            "model_calls": model_calls_for_arm(task, ARM_REPAIR_EPROCESS, repair),
            "tokens": tokens_for_arm(task, ARM_REPAIR_EPROCESS, repair),
            "cost": cost_for_arm(task, ARM_REPAIR_EPROCESS, repair),
            "latency_sec": latency_for_arm(task, ARM_REPAIR_EPROCESS, repair),
            "execution_time_sec": sum_optional_times(
                execution.get("runtime_sec_total"),
                audit.get("runtime_sec_total"),
            ),
        })
    return rows


def flatten_paper1_method_results(summary: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    experiment_seed, model = experiment_seed_and_model(summary, config)
    rows = []
    for task in summary.get("tasks", []):
        base = paper1_method_base_row(config, task, experiment_seed, model)
        if task.get("status") == "error":
            rows.extend(
                base | {
                    "status": "error",
                    "method": method,
                    "q1": q1,
                    "weight": weight,
                    "error_type": task.get("error_type"),
                    "error": task.get("error"),
                }
                for method, q1, weight in configured_paper1_methods(config)
            )
            continue

        analysis = task.get("certification_analysis") or {}
        arms = task.get("arms") or {}
        fixed = arms.get(ARM_REPAIR_FIXED) or {}
        repair = arms.get(ARM_REPAIR_EPROCESS) or {}
        audit = repair.get("audit") or fixed.get("audit") or {}
        common = base | {
            "status": "ok" if analysis else repair.get("status", task.get("status", "ok")),
            "total_draws": analysis.get("total_draws"),
            "total_failures": analysis.get("total_failures"),
            "audit_failures": audit.get("failed"),
            "audit_total": audit.get("total"),
            "audit_fail_rate": audit.get("fail_rate"),
        }
        components = analysis.get("component_results") or []
        component_rows = components or [
            {"q1": q1, "weight": weight}
            for q1, weight in zip(config["evalues"]["q1_grid"], config["evalues"]["mixture_weights"])
        ]
        rows.extend(
            common | {
                "method": "fixed_q1",
                "q1": component.get("q1"),
                "weight": component.get("weight"),
                "certified": component.get("certified"),
                "crossing_time": component.get("crossing_time"),
                "final_log_M": component.get("final_log_M"),
                "final_M": component.get("final_M"),
            }
            for component in component_rows
        )
        rows.append(common | {
            "method": "mixture",
            "certified": analysis.get("mixture_certified"),
            "crossing_time": analysis.get("mixture_crossing_time"),
            "final_log_M": analysis.get("mixture_final_log_M"),
            "final_M": analysis.get("mixture_final_M"),
        })
        best_component = component_for_q1(components, analysis.get("best_grid_q1"))
        rows.append(common | {
            "method": "best_grid_oracle",
            "q1": analysis.get("best_grid_q1"),
            "certified": analysis.get("best_grid_crossing_time") is not None,
            "crossing_time": analysis.get("best_grid_crossing_time"),
            "final_log_M": best_component.get("final_log_M") if best_component else None,
            "final_M": best_component.get("final_M") if best_component else None,
        })
        rows.append(common | {
            "method": "fixed_sample",
            "certified": fixed.get("certified"),
            "crossing_time": analysis.get("total_draws") if fixed.get("certified") else None,
            "p_value": fixed.get("p_value"),
        })
    return rows


def experiment_seed_and_model(summary: dict[str, Any], config: dict[str, Any]) -> tuple[int, str | None]:
    provider_type = summary.get("provider_type") or config.get("attempt_provider", {}).get("provider_type")
    model = config.get("llm", {}).get("model") if provider_type == "openai" else provider_type
    return config["sampling"]["split_seed"], model


def paper1_base_row(
    config: dict[str, Any],
    task: dict[str, Any],
    experiment_seed: int,
    model: str | None,
) -> dict[str, Any]:
    return paper1_method_base_row(config, task, experiment_seed, model) | {
        "q1_grid": list(config["evalues"]["q1_grid"]),
        "mixture_weights": list(config["evalues"]["mixture_weights"]),
    }


def paper1_method_base_row(
    config: dict[str, Any],
    task: dict[str, Any],
    experiment_seed: int,
    model: str | None,
) -> dict[str, Any]:
    return {
        "task_id": task.get("task_id"),
        "difficulty": task.get("difficulty"),
        "model": model,
        "seed": experiment_seed,
        "certification_mode": task.get("certification_mode") or config.get("certification", {}).get("mode", "benchmark"),
        "q0": config["evalues"]["q0"],
        "alpha": config["evalues"]["alpha"],
    }


def configured_paper1_methods(config: dict[str, Any]):
    for q1, weight in zip(config["evalues"]["q1_grid"], config["evalues"]["mixture_weights"]):
        yield "fixed_q1", q1, weight
    yield "mixture", None, None
    yield "best_grid_oracle", None, None
    yield "fixed_sample", None, None


def component_for_q1(components: list[dict[str, Any]], q1: float | None) -> dict[str, Any] | None:
    if q1 is None:
        return None
    return next((component for component in components if component.get("q1") == q1), None)


def sum_optional_times(*values: Any) -> float | None:
    numbers = [float(value) for value in values if value is not None]
    return sum(numbers) if numbers else None


def flatten_experiment_summary(summary: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    experiment_seed = config["sampling"]["split_seed"]
    provider_type = summary.get("provider_type") or config.get("attempt_provider", {}).get("provider_type")
    model = config.get("llm", {}).get("model") if provider_type == "openai" else provider_type
    for task in summary.get("tasks", []):
        if task.get("status") == "error":
            for arm in EXPERIMENT_ARMS:
                rows.append(base_result_row(config, task, arm, experiment_seed, model) | {
                    "status": "error",
                    "error_type": task.get("error_type"),
                    "error": task.get("error"),
                })
            continue
        arms = task.get("arms") or {}
        one_shot_audit = ((arms.get(ARM_ONE_SHOT) or {}).get("audit") or {})
        repair_audit = ((arms.get(ARM_REPAIR_EPROCESS) or {}).get("audit") or (arms.get(ARM_REPAIR_FIXED) or {}).get("audit") or {})
        one_shot_fail_rate = one_shot_audit.get("fail_rate")
        repair_fail_rate = repair_audit.get("fail_rate")
        repair_gain = None
        if one_shot_fail_rate is not None and repair_fail_rate is not None:
            repair_gain = one_shot_fail_rate - repair_fail_rate
        for arm in EXPERIMENT_ARMS:
            arm_summary = arms.get(arm) or {}
            audit = arm_summary.get("audit") or {}
            row = base_result_row(config, task, arm, experiment_seed, model)
            row.update(
                {
                    "status": arm_summary.get("status", task.get("status", "ok")),
                    "method": arm_summary.get("method"),
                    "model_calls": model_calls_for_arm(task, arm, arm_summary),
                    "search_failures_by_attempt": task.get("repair_search_attempts") if arm != ARM_ONE_SHOT else None,
                    "selected_attempt": selected_attempt_id(task, arm_summary),
                    "certification_draws": arm_summary.get("total_draws") if arm != ARM_ONE_SHOT else None,
                    "certification_unique_cases": arm_summary.get("unique_case_count") if arm != ARM_ONE_SHOT else None,
                    "certification_failures": arm_summary.get("total_failures") if arm != ARM_ONE_SHOT else None,
                    "final_e_value": arm_summary.get("final_M") if arm == ARM_REPAIR_EPROCESS else None,
                    "final_log_e_value": arm_summary.get("final_log_M") if arm == ARM_REPAIR_EPROCESS else None,
                    "fixed_sample_p_value": arm_summary.get("p_value") if arm == ARM_REPAIR_FIXED else None,
                    "certificate_decision": arm_summary.get("certified") if arm != ARM_ONE_SHOT else None,
                    "certification_stop_reason": arm_summary.get("stop_reason") if arm != ARM_ONE_SHOT else None,
                    "audit_failures": audit.get("failed"),
                    "audit_total": audit.get("total"),
                    "audit_fail_rate": audit.get("fail_rate"),
                    "repair_gain_vs_one_shot_audit_fail_rate": repair_gain if arm != ARM_ONE_SHOT else None,
                    "tokens": tokens_for_arm(task, arm, arm_summary),
                    "cost": cost_for_arm(task, arm, arm_summary),
                    "latency_sec": latency_for_arm(task, arm, arm_summary),
                    "execution_time_sec": execution_time_for_arm(arm, arm_summary),
                    "error_type": None,
                    "error": None,
                }
            )
            rows.append(row)
    return rows


def base_result_row(config: dict[str, Any], task: dict[str, Any], arm: str, experiment_seed: int, model: str | None) -> dict[str, Any]:
    return {
        "task_id": task.get("task_id"),
        "difficulty": task.get("difficulty"),
        "case_count": task.get("case_count"),
        "arm": arm,
        "model": model,
        "seed": experiment_seed,
        "q0": config["evalues"]["q0"],
        "q1": config["evalues"]["q1"],
        "alpha": config["evalues"]["alpha"],
    }


def model_calls_for_arm(task: dict[str, Any], arm: str, arm_summary: dict[str, Any]) -> int | None:
    if arm == ARM_ONE_SHOT:
        return arm_summary.get("model_calls")
    attempts = task.get("repair_search_attempts")
    if attempts is None:
        return None
    return sum(1 for attempt in attempts if attempt.get("used_model_call"))


def selected_attempt_id(task: dict[str, Any], arm_summary: dict[str, Any]) -> str | None:
    selected = arm_summary.get("selected_candidate") or task.get("selected_candidate") or {}
    return selected.get("attempt_id")


def attempt_model_calls(attempt: AttemptRecord) -> int:
    return int(bool(attempt.metadata.get("used_model_call", attempt.provider_type == "openai")))


def tokens_for_arm(task: dict[str, Any], arm: str, arm_summary: dict[str, Any]) -> int | None:
    if arm == ARM_ONE_SHOT:
        metadata = ((arm_summary.get("selected_candidate") or {}).get("metadata") or {})
        return _optional_int(metadata.get("total_tokens"))
    return _sum_optional_numbers((attempt.get("total_tokens") for attempt in task.get("repair_search_attempts") or []), coerce=int)


def cost_for_arm(task: dict[str, Any], arm: str, arm_summary: dict[str, Any]) -> float | None:
    if arm == ARM_ONE_SHOT:
        metadata = ((arm_summary.get("selected_candidate") or {}).get("metadata") or {})
        return _optional_float(metadata.get("cost"))
    return _sum_optional_numbers((attempt.get("cost") for attempt in task.get("repair_search_attempts") or []), coerce=float)


def latency_for_arm(task: dict[str, Any], arm: str, arm_summary: dict[str, Any]) -> float | None:
    if arm == ARM_ONE_SHOT:
        metadata = ((arm_summary.get("selected_candidate") or {}).get("metadata") or {})
        return _optional_float(metadata.get("api_latency_sec"))
    return _sum_optional_numbers((attempt.get("api_latency_sec") for attempt in task.get("repair_search_attempts") or []), coerce=float)


def execution_time_for_arm(arm: str, arm_summary: dict[str, Any]) -> float | None:
    audit_runtime = _optional_float((arm_summary.get("audit") or {}).get("runtime_sec_total")) or 0.0
    certification_runtime = 0.0 if arm == ARM_ONE_SHOT else (_optional_float(arm_summary.get("certification_runtime_sec_total")) or 0.0)
    total = audit_runtime + certification_runtime
    return total if total > 0 else None


def _sum_optional_numbers(values, *, coerce):
    total = 0
    seen = False
    for value in values:
        if value is None:
            continue
        total += coerce(value)
        seen = True
    return total if seen else None


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def _optional_float(value: Any) -> float | None:
    return float(value) if value is not None else None


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def normalize_result_row(row: dict[str, Any]) -> dict[str, Any]:
    return {column: row.get(column) for column in RESULT_COLUMNS}


def normalize_columns(row: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    return {column: row.get(column) for column in columns}


def make_provider(provider_type: str, task_id: str, artifacts_root: Path, config: dict[str, Any]):
    if provider_type == "reference":
        return ReferenceAttemptProvider()
    if provider_type == "openai":
        return OpenAIAttemptProvider(task_id=task_id, artifacts_root=artifacts_root, config=config)
    raise ValueError(f"unknown provider_type {provider_type!r}")


def certification_sequence_seed(config: dict[str, Any], task_id: str, total_draws: int) -> str:
    return f"{config['sampling']['split_seed']}:{task_id}:certification_sequence:{total_draws}"


def print_task_progress(index: int, total_tasks: int, task_summary: dict[str, Any], procedure_root: Path) -> None:
    if task_summary.get("status") == "error":
        print(f"[{index}/{total_tasks}] recorded error for {task_summary.get('task_id')}: {task_summary.get('error')}", flush=True)
        print(f"summary_so_far: {procedure_root / 'procedure_summary.json'}", flush=True)
        return
    arms = task_summary.get("arms") or {}
    fixed = arms.get(ARM_REPAIR_FIXED) or {}
    eprocess = arms.get(ARM_REPAIR_EPROCESS) or {}
    message = {
        "progress": f"{index}/{total_tasks}",
        "task_id": task_summary.get("task_id"),
        "difficulty": task_summary.get("difficulty"),
        "fixed_certified": fixed.get("certified"),
        "eprocess_certified": eprocess.get("certified"),
        "eprocess_draws": eprocess.get("total_draws"),
    }
    print(f"[{index}/{total_tasks}] finished {message}", flush=True)
    print(f"summary_so_far: {procedure_root / 'procedure_summary.json'}", flush=True)
