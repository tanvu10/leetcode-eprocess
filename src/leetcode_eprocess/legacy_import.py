from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .certification import analyze_certification_outcomes
from .evalues import binomial_lower_tail_pvalue
from .experiment import certification_analysis_summary, write_paper1_results
from .jsonio import read_json, read_jsonl, write_json, write_jsonl


@dataclass(slots=True)
class PreparedLegacyTask:
    task_summary: dict[str, Any]
    outcomes: list[dict[str, Any]]
    analysis_paths: list[dict[str, Any]]
    sequence: dict[str, Any]
    provenance: dict[str, Any]
    certification_summary: dict[str, Any]


def import_legacy_paper1_runs(
    *,
    source_roots: list[str | Path],
    output_root: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    sources = [Path(path).expanduser().resolve() for path in source_roots]
    destination = Path(output_root).expanduser().resolve()
    if not sources:
        raise ValueError("source_roots must contain at least one legacy run")
    if destination.exists():
        raise FileExistsError(f"output run already exists: {destination}")

    prepared_tasks: list[PreparedLegacyTask] = []
    error_tasks: list[dict[str, Any]] = []
    source_summaries = []
    seen_task_ids: set[str] = set()
    for source_root in sources:
        source_summary_path = source_root / "procedure_summary.json"
        source_config_path = source_root / "config_snapshot.json"
        if not source_summary_path.exists() or not source_config_path.exists():
            raise FileNotFoundError(f"legacy run is missing procedure_summary.json or config_snapshot.json: {source_root}")
        source_summary = read_json(source_summary_path)
        source_config = read_json(source_config_path)
        validate_source_config(source_root, source_config, config)
        default_difficulty = infer_run_difficulty(source_summary)
        source_counts = {"tasks": 0, "prepared": 0, "source_errors": 0}
        for task in source_summary.get("tasks", []):
            task_id = str(task.get("task_id") or "")
            if not task_id:
                raise ValueError(f"legacy run contains a task without task_id: {source_root}")
            if task_id in seen_task_ids:
                raise ValueError(f"duplicate task_id across legacy runs: {task_id}")
            seen_task_ids.add(task_id)
            source_counts["tasks"] += 1
            if task.get("status") == "error":
                error_tasks.append(
                    {
                        **task,
                        "difficulty": task.get("difficulty") or default_difficulty,
                        "source_run": str(source_root),
                    }
                )
                source_counts["source_errors"] += 1
                continue
            prepared_tasks.append(
                prepare_legacy_task(
                    source_root=source_root,
                    source_config=source_config,
                    task=task,
                    config=config,
                )
            )
            source_counts["prepared"] += 1
        source_summaries.append(
            {
                "source_run": str(source_root),
                "procedure_summary_sha256": sha256_file(source_summary_path),
                "config_snapshot_sha256": sha256_file(source_config_path),
                **source_counts,
            }
        )

    destination.mkdir(parents=True)
    for prepared in prepared_tasks:
        write_prepared_task(destination, prepared)

    derived_tasks = [prepared.task_summary for prepared in prepared_tasks] + error_tasks
    derived_tasks.sort(key=lambda task: (str(task.get("difficulty")), str(task.get("task_id"))))
    summary = {
        "procedure_root": str(destination),
        "mode": "paper1_legacy_offline_reanalysis",
        "certification_mode": "benchmark",
        "provider_type": "openai",
        "task_ids": [task["task_id"] for task in derived_tasks],
        "tasks": derived_tasks,
        "source_runs": source_summaries,
    }
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "procedure_summary.json", summary)
    write_paper1_results(destination, summary, config)
    import_summary = {
        "output_run": str(destination),
        "source_runs": source_summaries,
        "total_source_tasks": len(derived_tasks),
        "imported_tasks": len(prepared_tasks),
        "source_error_tasks": len(error_tasks),
        "q0": config["evalues"]["q0"],
        "alpha": config["evalues"]["alpha"],
        "q1_grid": list(config["evalues"]["q1_grid"]),
        "mixture_weights": list(config["evalues"]["mixture_weights"]),
        "max_draws": config["certification"]["max_draws"],
        "program_executions": 0,
        "model_api_calls": 0,
    }
    write_json(destination / "import_summary.json", import_summary)
    return import_summary


def prepare_legacy_task(
    *,
    source_root: Path,
    source_config: dict[str, Any],
    task: dict[str, Any],
    config: dict[str, Any],
) -> PreparedLegacyTask:
    task_id = task["task_id"]
    task_root = source_root / f"task_{task_id}"
    sequence_path = task_root / "certification_sequence.json"
    grading_path = task_root / "repair_fixed" / "grading.jsonl"
    if not sequence_path.exists() or not grading_path.exists():
        raise FileNotFoundError(f"task {task_id} is missing its legacy certification sequence or fixed grading")
    sequence = read_json(sequence_path)
    grading_rows = read_jsonl(grading_path)
    if len(grading_rows) != 1:
        raise ValueError(f"task {task_id} must have exactly one fixed-sample grading row")
    grading = grading_rows[0]
    max_draws = int(config["certification"]["max_draws"])
    case_ids = list(sequence.get("case_ids") or [])
    sampled_case_ids = list(grading.get("sampled_case_ids") or [])
    case_results = list(grading.get("case_results") or [])
    if sequence.get("sample_with_replacement") is not True:
        raise ValueError(f"task {task_id} certification sequence was not sampled with replacement")
    if int(sequence.get("requested_draws") or 0) != max_draws:
        raise ValueError(f"task {task_id} requested_draws does not match configured max_draws")
    if int(grading.get("total_cases") or 0) != max_draws:
        raise ValueError(f"task {task_id} fixed grading does not contain {max_draws} draws")
    if case_ids != sampled_case_ids:
        raise ValueError(f"task {task_id} grading case IDs do not match certification_sequence.json")
    if len(case_results) != max_draws:
        raise ValueError(f"task {task_id} does not contain one case result per certification draw")
    if [row.get("case_id") for row in case_results] != case_ids:
        raise ValueError(f"task {task_id} case-result order does not match the certification sequence")
    if grading.get("task_id") != task_id or any(row.get("task_id") != task_id for row in case_results):
        raise ValueError(f"task {task_id} contains mismatched task IDs in certification grading")

    selected = task.get("selected_candidate") or {}
    fixed = ((task.get("arms") or {}).get("repair_fixed") or {})
    fixed_selected = fixed.get("selected_candidate") or {}
    if not selected or selected.get("attempt_id") != fixed_selected.get("attempt_id"):
        raise ValueError(f"task {task_id} fixed arm does not use the frozen selected candidate")
    selected_code_path = Path(str(selected.get("code_path") or ""))
    if not selected_code_path.exists():
        raise FileNotFoundError(f"task {task_id} selected candidate code is missing: {selected_code_path}")

    failures = [int(row.get("status") != "success") for row in case_results]
    total_failures = sum(failures)
    if total_failures != int(grading.get("failure_cases") or 0):
        raise ValueError(f"task {task_id} failure count does not match its case results")
    if max_draws - total_failures != int(grading.get("success_cases") or 0):
        raise ValueError(f"task {task_id} success count does not match its case results")
    expected_p_value = binomial_lower_tail_pvalue(total_failures, max_draws, float(config["evalues"]["q0"]))
    if not math.isclose(expected_p_value, float(fixed.get("p_value")), rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError(f"task {task_id} legacy fixed-sample p-value does not reproduce")
    expected_certified = expected_p_value <= float(config["evalues"]["alpha"])
    if bool(fixed.get("certified")) != expected_certified:
        raise ValueError(f"task {task_id} legacy fixed-sample decision does not reproduce")

    sequence_seed = str(sequence.get("seed"))
    outcomes = [
        {
            "draw_index": index,
            "case_id": case_id,
            "failure": failure,
            "status": case_result.get("status"),
            "reason": case_result.get("reason"),
            "runtime_sec": case_result.get("duration_sec"),
            "return_code": case_result.get("return_code"),
            "sequence_seed": sequence_seed,
        }
        for index, (case_id, failure, case_result) in enumerate(
            zip(case_ids, failures, case_results),
            start=1,
        )
    ]
    analysis = analyze_certification_outcomes(
        failures,
        q0=float(config["evalues"]["q0"]),
        alpha=float(config["evalues"]["alpha"]),
        q1_grid=config["evalues"]["q1_grid"],
        mixture_weights=config["evalues"]["mixture_weights"],
        initial_capital=float(config["evalues"]["initial_capital"]),
    )
    execution = summarize_legacy_grading(grading)
    task_summary = {
        **task,
        "status": "ok",
        "certification_mode": "benchmark",
        "certification_execution": execution,
        "certification_analysis": certification_analysis_summary(analysis),
        "source_run": str(source_root),
    }
    certification_summary = {
        "task_id": task_id,
        "selected_attempt_id": selected["attempt_id"],
        "mode": "benchmark",
        "sequence_seed": sequence_seed,
        "planned_draws": max_draws,
        "total_draws": max_draws,
        "unique_case_count": len(set(case_ids)),
        "total_failures": total_failures,
        "runtime_sec_total": grading.get("runtime_sec_total"),
        "operational_stop": False,
        "legacy_source_run": str(source_root),
    }
    provenance = {
        "source_run": str(source_root),
        "source_task_root": str(task_root),
        "source_grading_path": str(grading_path),
        "source_grading_sha256": sha256_file(grading_path),
        "source_sequence_path": str(sequence_path),
        "source_sequence_sha256": sha256_file(sequence_path),
        "selected_candidate_id": selected["attempt_id"],
        "selected_candidate_code_path": str(selected_code_path),
        "selected_candidate_code_sha256": sha256_file(selected_code_path),
        "source_q0": source_config["evalues"]["q0"],
        "source_alpha": source_config["evalues"]["alpha"],
        "derived_without_program_execution": True,
        "derived_without_model_api_calls": True,
    }
    return PreparedLegacyTask(
        task_summary=task_summary,
        outcomes=outcomes,
        analysis_paths=analysis["paths"],
        sequence=sequence,
        provenance=provenance,
        certification_summary=certification_summary,
    )


def write_prepared_task(output_root: Path, prepared: PreparedLegacyTask) -> None:
    task_id = prepared.task_summary["task_id"]
    task_root = output_root / f"task_{task_id}"
    certification_root = task_root / "certification"
    write_json(task_root / "certification_sequence.json", prepared.sequence)
    write_jsonl(certification_root / "outcomes.jsonl", prepared.outcomes)
    write_jsonl(certification_root / "analysis_paths.jsonl", prepared.analysis_paths)
    write_json(certification_root / "analysis_summary.json", prepared.task_summary["certification_analysis"])
    write_json(certification_root / "final_summary.json", prepared.certification_summary)
    write_json(certification_root / "provenance.json", prepared.provenance)


def validate_source_config(source_root: Path, source: dict[str, Any], target: dict[str, Any]) -> None:
    checks = [
        ("evalues.q0", source["evalues"]["q0"], target["evalues"]["q0"]),
        ("evalues.alpha", source["evalues"]["alpha"], target["evalues"]["alpha"]),
        ("sampling.split_seed", source["sampling"]["split_seed"], target["sampling"]["split_seed"]),
        ("llm.model", source["llm"]["model"], target["llm"]["model"]),
    ]
    mismatches = [f"{name}: source={left!r}, target={right!r}" for name, left, right in checks if left != right]
    if mismatches:
        raise ValueError(f"legacy run {source_root} is incompatible: " + "; ".join(mismatches))


def infer_run_difficulty(summary: dict[str, Any]) -> str | None:
    values = {task.get("difficulty") for task in summary.get("tasks", []) if task.get("difficulty")}
    return next(iter(values)) if len(values) == 1 else None


def summarize_legacy_grading(grading: dict[str, Any]) -> dict[str, Any]:
    total = int(grading["total_cases"])
    failed = int(grading["failure_cases"])
    return {
        "total": total,
        "failed": failed,
        "succeeded": int(grading["success_cases"]),
        "fail_rate": failed / total if total else None,
        "pass_rate": 1.0 - failed / total if total else None,
        "sampled_case_ids": list(grading["sampled_case_ids"]),
        "unique_case_count": len(set(grading["sampled_case_ids"])),
        "runtime_sec_total": grading.get("runtime_sec_total"),
        "runtime_sec_mean": grading.get("runtime_sec_mean"),
        "runtime_sec_max": grading.get("runtime_sec_max"),
        "metadata": dict(grading.get("metadata") or {}),
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
