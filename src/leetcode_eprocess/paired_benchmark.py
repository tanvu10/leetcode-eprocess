from __future__ import annotations

import csv
import copy
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import psutil

from .certification import analyze_certification_outcomes
from .dataset import load_case_split, load_cases, load_manifest, load_problem
from .evalues import binomial_lower_tail_pvalue
from .jsonio import read_json, read_jsonl, write_json, write_jsonl
from .legacy_import import sha256_file
from .multiple_testing import apply_ebh
from .runner import PythonCaseRunner, strip_code_fences
from .types import AttemptRecord, AttemptStatus, dataclass_to_dict


SCHEMA_VERSION = 1
PYTHON_HASH_SEED = "0"
CANDIDATE_RANDOM_SEED = "paper1-paired-candidate-random-v1"
CANDIDATE_VERSIONS = ("one_shot", "repaired")
SPLIT_NAMES = ("search", "certification", "audit")


@dataclass(frozen=True, slots=True)
class FrozenCandidate:
    task_id: str
    difficulty: str
    candidate_version: str
    attempt_id: str
    code_path: Path
    code_sha256: str
    source_run: Path
    source_task_status: str
    legacy_audit: dict[str, Any] | None


def resolve_protocol_paths(config: dict[str, Any]) -> tuple[list[Path], Path]:
    config_path = Path(config["config_path"])
    repo_root = config_path.parent.parent
    paper1 = config.get("paper1") or {}
    source_roots = [_resolve_from(repo_root, value) for value in paper1.get("source_runs") or []]
    output_root = _resolve_from(repo_root, paper1["output_run"])
    return source_roots, output_root


def validate_frozen_protocol(config: dict[str, Any], source_roots: list[Path]) -> dict[str, Any]:
    paper1 = config.get("paper1") or {}
    expected_manifest = str(paper1.get("dataset_manifest_sha256") or "")
    actual_manifest = sha256_file(Path(config["paths"]["data_root"]) / "manifest.json")
    if not expected_manifest or actual_manifest != expected_manifest:
        raise ValueError(
            f"dataset manifest hash mismatch: expected {expected_manifest!r}, observed {actual_manifest!r}"
        )
    expected_summaries = list(paper1.get("source_procedure_summary_sha256") or [])
    if len(expected_summaries) != len(source_roots):
        raise ValueError("one frozen procedure-summary hash is required for each source run")
    sources = []
    for source_root, expected_hash in zip(source_roots, expected_summaries):
        summary_path = source_root / "procedure_summary.json"
        config_path = source_root / "config_snapshot.json"
        actual_hash = sha256_file(summary_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"source summary hash mismatch for {source_root}: expected {expected_hash}, observed {actual_hash}"
            )
        source_config = read_json(config_path)
        checks = {
            "sampling.split_seed": (
                source_config["sampling"]["split_seed"],
                config["sampling"]["split_seed"],
            ),
            "sampling.search_fraction": (
                source_config["sampling"]["search_fraction"],
                config["sampling"]["search_fraction"],
            ),
            "sampling.certification_fraction": (
                source_config["sampling"]["certification_fraction"],
                config["sampling"]["certification_fraction"],
            ),
            "llm.model": (source_config["llm"]["model"], config["llm"]["model"]),
        }
        mismatches = [name for name, (observed, expected) in checks.items() if observed != expected]
        if mismatches:
            raise ValueError(f"source config mismatch for {source_root}: {', '.join(mismatches)}")
        sources.append(
            {
                "source_run": str(source_root),
                "procedure_summary_sha256": actual_hash,
                "config_snapshot_sha256": sha256_file(config_path),
            }
        )
    return {"dataset_manifest_sha256": actual_manifest, "source_runs": sources}


def discover_frozen_candidates(
    *, source_roots: list[Path], data_root: str | Path
) -> tuple[list[FrozenCandidate], list[dict[str, Any]]]:
    manifest = load_manifest(data_root)
    manifest_tasks = {row["task_id"]: row for row in manifest["tasks"]}
    candidates: list[FrozenCandidate] = []
    unavailable: list[dict[str, Any]] = []
    seen_tasks: set[str] = set()

    for source_root in source_roots:
        source_summary = read_json(source_root / "procedure_summary.json")
        for task in source_summary.get("tasks") or []:
            task_id = str(task["task_id"])
            if task_id in seen_tasks:
                raise ValueError(f"duplicate task across source runs: {task_id}")
            seen_tasks.add(task_id)
            if task_id not in manifest_tasks:
                raise ValueError(f"source task is absent from the frozen dataset manifest: {task_id}")
            task_root = source_root / f"task_{task_id}"
            found_versions: set[str] = set()

            one_summary_path = task_root / "one_shot" / "final_summary.json"
            if one_summary_path.exists():
                one_summary = read_json(one_summary_path)
                selected = one_summary.get("selected_candidate") or {}
                one = _candidate_from_selected(
                    selected=selected,
                    task_id=task_id,
                    difficulty=manifest_tasks[task_id]["difficulty"],
                    candidate_version="one_shot",
                    source_root=source_root,
                    source_task_status=str(task.get("status") or "unknown"),
                    legacy_audit=_load_legacy_audit(
                        one_summary.get("audit"),
                        task_root / "one_shot" / "audit.jsonl",
                    ),
                )
                if one is not None:
                    candidates.append(one)
                    found_versions.add("one_shot")

            repaired_summary_path = task_root / "repair_search" / "final_summary.json"
            if repaired_summary_path.exists():
                repaired_summary = read_json(repaired_summary_path)
                selected = {
                    "attempt_id": repaired_summary.get("best_attempt_id"),
                    "code_path": repaired_summary.get("best_code_path"),
                }
                audit = None
                repair_audit_path = task_root / "repair_eprocess" / "final_summary.json"
                if repair_audit_path.exists():
                    audit = _load_legacy_audit(
                        read_json(repair_audit_path).get("audit"),
                        task_root / "repair_eprocess" / "audit.jsonl",
                    )
                repaired = _candidate_from_selected(
                    selected=selected,
                    task_id=task_id,
                    difficulty=manifest_tasks[task_id]["difficulty"],
                    candidate_version="repaired",
                    source_root=source_root,
                    source_task_status=str(task.get("status") or "unknown"),
                    legacy_audit=audit,
                )
                if repaired is not None:
                    candidates.append(repaired)
                    found_versions.add("repaired")

            for version in CANDIDATE_VERSIONS:
                if version not in found_versions:
                    unavailable.append(
                        {
                            "task_id": task_id,
                            "difficulty": manifest_tasks[task_id]["difficulty"],
                            "candidate_version": version,
                            "source_task_status": task.get("status"),
                            "source_error": task.get("error"),
                            "source_run": str(source_root),
                        }
                    )

    missing_source_tasks = sorted(set(manifest_tasks) - seen_tasks)
    if missing_source_tasks:
        raise ValueError(f"frozen source runs omit {len(missing_source_tasks)} manifest tasks")
    candidates.sort(key=lambda row: (row.task_id, row.candidate_version))
    unavailable.sort(key=lambda row: (row["task_id"], row["candidate_version"]))
    return candidates, unavailable


def run_paired_exhaustive_benchmark(
    *,
    config: dict[str, Any],
    source_roots: list[Path],
    output_root: Path,
    workers: int | None = None,
    task_ids: set[str] | None = None,
) -> dict[str, Any]:
    if str(config["execution"].get("python_hash_seed")) != PYTHON_HASH_SEED:
        raise ValueError(f"execution.python_hash_seed must be {PYTHON_HASH_SEED!r}")
    if str(config["execution"].get("candidate_random_seed")) != CANDIDATE_RANDOM_SEED:
        raise ValueError(f"execution.candidate_random_seed must be {CANDIDATE_RANDOM_SEED!r}")
    protocol = validate_frozen_protocol(config, source_roots)
    candidates, unavailable = discover_frozen_candidates(
        source_roots=source_roots,
        data_root=config["paths"]["data_root"],
    )
    excluded_specs = normalize_excluded_tasks(config["paper1"].get("excluded_tasks") or [])
    candidates, unavailable, excluded_records = apply_task_exclusions(
        candidates,
        unavailable,
        excluded_specs,
    )
    if task_ids is not None:
        candidates = [candidate for candidate in candidates if candidate.task_id in task_ids]
        unavailable = [row for row in unavailable if row["task_id"] in task_ids]
    if not candidates:
        raise ValueError("no frozen candidates were available for exhaustive evaluation")

    output_root.mkdir(parents=True, exist_ok=True)
    protocol_record = {
        "schema_version": SCHEMA_VERSION,
        "analysis_version": config["paper1"]["analysis_version"],
        "protocol_stage": config["paper1"]["protocol_stage"],
        "frozen_on": config["paper1"]["frozen_on"],
        "config_path": config["config_path"],
        "config_sha256": sha256_file(config["config_path"]),
        "q0": config["evalues"]["q0"],
        "alpha": config["evalues"]["alpha"],
        "q1_grid": config["evalues"]["q1_grid"],
        "mixture_weights": config["evalues"]["mixture_weights"],
        "max_draws": config["certification"]["max_draws"],
        "certification_sequence_seed": config["paper1"]["certification_sequence_seed"],
        "candidate_versions": list(CANDIDATE_VERSIONS),
        "excluded_tasks": excluded_specs,
        "execution_backend": config["execution"].get("backend", "subprocess_per_case"),
        "execution_workers": int(config["execution"].get("workers", 1)),
        "memory_limit_mb": int(config["execution"]["memory_limit_mb"]),
        "python_hash_seed": str(config["execution"].get("python_hash_seed")),
        "candidate_random_seed": str(config["execution"].get("candidate_random_seed")),
        "strict_oracle_target": "certification_pool_failure_rate < q0",
        "null_hypothesis": "certification_pool_failure_rate >= q0",
        "model_api_calls": 0,
        **protocol,
    }
    protocol_path = output_root / "frozen_protocol.json"
    write_or_amend_protocol(
        output_root=output_root,
        protocol_record=protocol_record,
        config=config,
    )
    write_json(output_root / "config_snapshot.json", config)
    write_jsonl(output_root / "unavailable_candidates.jsonl", unavailable)
    write_jsonl(output_root / "excluded_tasks.jsonl", excluded_records)

    evaluation_by_key, execution_summary = _execute_unique_candidates(
        candidates=candidates,
        data_root=Path(config["paths"]["data_root"]),
        output_root=output_root,
        temp_root=Path(config["paths"]["temp_root"]),
        timeout_sec=int(config["execution"]["timeout_sec"]),
        cleanup_workdir=bool(config["execution"]["cleanup_workdir"]),
        execution_backend=str(config["execution"].get("backend", "subprocess_per_case")),
        workers=workers or int(config["execution"].get("workers", 1)),
        memory_limit_mb=int(config["execution"]["memory_limit_mb"]),
    )
    rows, paths = analyze_exhaustive_candidates(
        candidates=candidates,
        evaluation_by_key=evaluation_by_key,
        config=config,
    )
    rows, ebh_summaries = attach_separate_ebh(
        rows,
        alpha=float(config["paper1"]["familywise_analysis"]["ebh_alpha"]),
    )
    method_summary = summarize_methods(rows)
    paired_rows, paired_summary = summarize_paired_candidates(rows)
    theory = summarize_theory_validation(rows, paths, ebh_summaries)

    write_jsonl(output_root / "candidate_results.jsonl", rows)
    _write_csv(output_root / "candidate_results.csv", rows)
    write_jsonl(output_root / "certification_paths.jsonl", paths)
    write_jsonl(output_root / "method_summary.jsonl", method_summary)
    _write_csv(output_root / "method_summary.csv", method_summary)
    write_jsonl(output_root / "paired_task_results.jsonl", paired_rows)
    _write_csv(output_root / "paired_task_results.csv", paired_rows)
    write_json(output_root / "paired_summary.json", paired_summary)
    write_json(output_root / "theory_validation.json", theory)
    write_json(output_root / "ebh_summary.json", ebh_summaries)

    run_summary = {
        "output_root": str(output_root),
        "available_candidates": len(candidates),
        "one_shot_candidates": sum(row.candidate_version == "one_shot" for row in candidates),
        "repaired_candidates": sum(row.candidate_version == "repaired" for row in candidates),
        "paired_tasks": paired_summary["paired_tasks"],
        "unavailable_candidate_versions": len(unavailable),
        "excluded_tasks": len(excluded_records),
        "excluded_task_ids": [row["task_id"] for row in excluded_records],
        "unique_task_code_pairs": execution_summary["unique_task_code_pairs"],
        "program_executions_this_invocation": execution_summary["program_executions_this_invocation"],
        "program_executions_total": execution_summary["program_executions_total"],
        "reused_cached_task_code_pairs": execution_summary["reused_cached_task_code_pairs"],
        "model_api_calls": 0,
        "audit_replay_mismatches": theory["audit_replay_mismatches"],
        "regret_bound_violations": theory["regret_bound_violations"],
    }
    write_json(output_root / "run_summary.json", run_summary)
    (output_root / "report.md").write_text(
        render_markdown_report(
            run_summary,
            method_summary,
            paired_summary,
            theory,
            model=str(config["llm"]["model"]),
        ),
        encoding="utf-8",
    )
    return run_summary


def normalize_excluded_tasks(values: list[Any]) -> list[dict[str, str]]:
    normalized = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, dict):
            raise ValueError("paper1.excluded_tasks entries must be mappings")
        task_id = str(value.get("task_id") or "").strip()
        reason = str(value.get("reason") or "").strip()
        excluded_on = str(value.get("excluded_on") or "").strip()
        if not task_id or not reason or not excluded_on:
            raise ValueError("each excluded task requires task_id, excluded_on, and reason")
        if task_id in seen:
            raise ValueError(f"duplicate excluded task: {task_id}")
        seen.add(task_id)
        normalized.append(
            {"task_id": task_id, "excluded_on": excluded_on, "reason": reason}
        )
    return sorted(normalized, key=lambda row: row["task_id"])


def apply_task_exclusions(
    candidates: list[FrozenCandidate],
    unavailable: list[dict[str, Any]],
    excluded_specs: list[dict[str, str]],
) -> tuple[list[FrozenCandidate], list[dict[str, Any]], list[dict[str, Any]]]:
    excluded_ids = {row["task_id"] for row in excluded_specs}
    known_ids = {candidate.task_id for candidate in candidates} | {
        str(row["task_id"]) for row in unavailable
    }
    unknown = sorted(excluded_ids - known_ids)
    if unknown:
        raise ValueError(f"excluded tasks are absent from the frozen source runs: {', '.join(unknown)}")
    records = []
    for spec in excluded_specs:
        task_id = spec["task_id"]
        present_versions = sorted(
            candidate.candidate_version for candidate in candidates if candidate.task_id == task_id
        )
        unavailable_versions = sorted(
            str(row["candidate_version"]) for row in unavailable if row["task_id"] == task_id
        )
        records.append(
            {
                **spec,
                "candidate_versions_excluded": present_versions,
                "candidate_versions_already_unavailable": unavailable_versions,
            }
        )
    return (
        [candidate for candidate in candidates if candidate.task_id not in excluded_ids],
        [row for row in unavailable if row["task_id"] not in excluded_ids],
        records,
    )


def write_or_amend_protocol(
    *,
    output_root: Path,
    protocol_record: dict[str, Any],
    config: dict[str, Any],
) -> None:
    protocol_path = output_root / "frozen_protocol.json"
    if not protocol_path.exists():
        write_json(protocol_path, protocol_record)
        return
    existing = read_json(protocol_path)
    if existing == protocol_record:
        return
    previous_config_path = output_root / "config_snapshot.json"
    if not previous_config_path.exists():
        raise ValueError(f"existing output has no config snapshot: {previous_config_path}")
    previous_config = read_json(previous_config_path)
    if _config_without_exclusions(previous_config) != _config_without_exclusions(config):
        raise ValueError(f"existing output has a materially different frozen protocol: {protocol_path}")
    previous_execution = previous_config.get("execution") or {}
    current_execution = config.get("execution") or {}
    previous_workers = previous_execution.get("workers")
    current_workers = current_execution.get("workers")
    previous_memory_limit = previous_execution.get("memory_limit_mb")
    current_memory_limit = current_execution.get("memory_limit_mb")
    if previous_workers is not None and (
        current_workers is None or int(current_workers) > int(previous_workers)
    ):
        raise ValueError("a resource amendment may reduce execution workers but may not increase them")
    if previous_memory_limit is not None and current_memory_limit != previous_memory_limit:
        raise ValueError("a resource amendment may add a memory limit but may not change or remove it")
    if current_memory_limit is not None and int(current_memory_limit) < 1:
        raise ValueError("execution.memory_limit_mb must be >= 1")
    resource_changed = (
        previous_workers != current_workers
        or previous_memory_limit != current_memory_limit
    )
    previous_exclusions = {
        row["task_id"]: row for row in normalize_excluded_tasks(existing.get("excluded_tasks") or [])
    }
    current_exclusions = {
        row["task_id"]: row
        for row in normalize_excluded_tasks(protocol_record.get("excluded_tasks") or [])
    }
    if not previous_exclusions.keys() <= current_exclusions.keys():
        raise ValueError("a frozen protocol amendment may add exclusions but may not remove them")
    changed_existing = [
        task_id
        for task_id, prior in previous_exclusions.items()
        if current_exclusions[task_id] != prior
    ]
    if changed_existing:
        raise ValueError("a frozen protocol amendment may not modify an existing exclusion")
    if _protocol_without_exclusions(existing) != _protocol_without_exclusions(protocol_record):
        raise ValueError(f"existing output has a materially different frozen protocol: {protocol_path}")
    additions = [
        current_exclusions[task_id]
        for task_id in sorted(current_exclusions.keys() - previous_exclusions.keys())
    ]
    if not additions and not resource_changed:
        raise ValueError(f"existing output has a different frozen protocol: {protocol_path}")
    amendment = {
        "amendment_type": (
            "safety_controls" if additions and resource_changed
            else "exclude_tasks" if additions
            else "resource_policy"
        ),
        "added_exclusions": additions,
        "previous_execution": {
            "workers": previous_workers,
            "memory_limit_mb": previous_memory_limit,
        },
        "amended_execution": {
            "workers": current_workers,
            "memory_limit_mb": current_memory_limit,
        },
        "previous_config_sha256": existing["config_sha256"],
        "amended_config_sha256": protocol_record["config_sha256"],
        "preserved_exhaustive_checkpoints": True,
    }
    amendment_path = output_root / "protocol_amendments.jsonl"
    amendments = read_jsonl(amendment_path)
    if amendment not in amendments:
        write_jsonl(amendment_path, [*amendments, amendment])
    write_json(protocol_path, protocol_record)


def _config_without_exclusions(config: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(config)
    normalized.get("paper1", {}).pop("excluded_tasks", None)
    normalized.get("execution", {}).pop("workers", None)
    normalized.get("execution", {}).pop("memory_limit_mb", None)
    return normalized


def _protocol_without_exclusions(protocol: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(protocol)
    normalized.pop("excluded_tasks", None)
    normalized.pop("config_sha256", None)
    normalized.pop("execution_workers", None)
    normalized.pop("memory_limit_mb", None)
    return normalized


def analyze_exhaustive_candidates(
    *,
    candidates: list[FrozenCandidate],
    evaluation_by_key: dict[tuple[str, str], dict[str, Any] | Path],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data_root = Path(config["paths"]["data_root"])
    q0 = float(config["evalues"]["q0"])
    alpha = float(config["evalues"]["alpha"])
    max_draws = int(config["certification"]["max_draws"])
    sequence_seed_root = str(config["paper1"]["certification_sequence_seed"])
    rows = []
    all_paths = []
    sequence_cache: dict[str, list[str]] = {}
    loaded_key: tuple[str, str] | None = None
    loaded_evaluation: dict[str, Any] | None = None

    for candidate in candidates:
        key = (candidate.task_id, candidate.code_sha256)
        if key != loaded_key:
            source = evaluation_by_key[key]
            loaded_evaluation = read_json(source) if isinstance(source, Path) else source
            loaded_key = key
        assert loaded_evaluation is not None
        evaluation = loaded_evaluation
        case_results = {row["case_id"]: row for row in evaluation["case_results"]}
        cases = load_cases(data_root, candidate.task_id)
        split = load_case_split(data_root, candidate.task_id)
        split_case_ids = {
            name: [cases[index].case_id for index in split[f"{name}_indices"]]
            for name in SPLIT_NAMES
        }
        split_summaries = {
            name: summarize_case_ids(split_case_ids[name], case_results)
            for name in SPLIT_NAMES
        }
        full = summarize_case_ids([case.case_id for case in cases], case_results)
        if candidate.task_id not in sequence_cache:
            sequence_cache[candidate.task_id] = prespecified_case_sequence(
                split_case_ids["certification"],
                seed=f"{sequence_seed_root}:{candidate.task_id}",
                draws=max_draws,
            )
        sequence = sequence_cache[candidate.task_id]
        failures = [int(case_results[case_id]["status"] != AttemptStatus.SUCCESS.value) for case_id in sequence]
        analysis = analyze_certification_outcomes(
            failures,
            q0=q0,
            alpha=alpha,
            q1_grid=config["evalues"]["q1_grid"],
            mixture_weights=config["evalues"]["mixture_weights"],
            initial_capital=float(config["evalues"]["initial_capital"]),
        )
        fixed_p = binomial_lower_tail_pvalue(sum(failures), len(failures), q0)
        exact_p = split_summaries["certification"]["fail_rate"]
        oracle_good = exact_p < q0
        audit_replay = compare_legacy_audit(candidate.legacy_audit, case_results)
        row = {
            "task_id": candidate.task_id,
            "difficulty": candidate.difficulty,
            "candidate_version": candidate.candidate_version,
            "attempt_id": candidate.attempt_id,
            "code_sha256": candidate.code_sha256,
            "source_run": str(candidate.source_run),
            "source_task_status": candidate.source_task_status,
            "total_cases": full["total"],
            "full_failures": full["failures"],
            "full_fail_rate": full["fail_rate"],
            "full_pass_rate": full["pass_rate"],
            **_flatten_split_summaries(split_summaries),
            "oracle_good": oracle_good,
            "null_true": not oracle_good,
            "sequence_seed": f"{sequence_seed_root}:{candidate.task_id}",
            "sequence_case_ids": sequence,
            "sequence_unique_cases": len(set(sequence)),
            "sequence_failures": sum(failures),
            "mixture_certified": analysis["mixture_certified"],
            "mixture_crossing_time": analysis["mixture_crossing_time"],
            "mixture_operational_draws": analysis["mixture_crossing_time"] or max_draws,
            "mixture_final_log_e": analysis["mixture_final_log_M"],
            "mixture_final_e": analysis["mixture_final_M"],
            "best_grid_q1": analysis["best_grid_q1"],
            "best_grid_crossing_time": analysis["best_grid_crossing_time"],
            "maximum_log_regret": analysis["maximum_log_regret"],
            "regret_bound_holds": analysis["regret_bound_holds"],
            "fixed_sample_p_value": fixed_p,
            "fixed_sample_certified": fixed_p <= alpha,
            "audit_replay_checked": audit_replay["checked"],
            "audit_replay_mismatches": audit_replay["mismatches"],
        }
        for component in analysis["component_results"]:
            suffix = _q1_suffix(component["q1"])
            row[f"fixed_q1_{suffix}_certified"] = component["certified"]
            row[f"fixed_q1_{suffix}_crossing_time"] = component["crossing_time"]
            row[f"fixed_q1_{suffix}_final_log_e"] = component["final_log_M"]
        rows.append(row)
        for path_row in analysis["paths"]:
            all_paths.append(
                {
                    "task_id": candidate.task_id,
                    "difficulty": candidate.difficulty,
                    "candidate_version": candidate.candidate_version,
                    "oracle_good": oracle_good,
                    **path_row,
                }
            )
    rows.sort(key=lambda row: (row["task_id"], row["candidate_version"]))
    return rows, all_paths


def attach_separate_ebh(
    rows: list[dict[str, Any]], *, alpha: float
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    updated = [dict(row, ebh_selected=False, ebh_rank=None) for row in rows]
    summaries = {}
    for version in CANDIDATE_VERSIONS:
        inputs = [
            {
                "task_id": row["task_id"],
                "difficulty": row["difficulty"],
                "arm": version,
                "model": "gpt-5-nano",
                "seed": row["sequence_seed"],
                "status": "ok",
                "selected_attempt": row["attempt_id"],
                "final_e_value": row["mixture_final_e"],
                "final_log_e_value": row["mixture_final_log_e"],
                "certificate_decision": row["mixture_certified"],
                "audit_failures": row["audit_failures"],
                "audit_total": row["audit_total"],
                "audit_fail_rate": row["audit_fail_rate"],
            }
            for row in rows
            if row["candidate_version"] == version
        ]
        report_rows, summary = apply_ebh(inputs, alpha=alpha, arm=version)
        by_task = {row["task_id"]: row for row in report_rows}
        for row in updated:
            if row["candidate_version"] == version:
                report = by_task[row["task_id"]]
                row["ebh_selected"] = report["ebh_selected"]
                row["ebh_rank"] = report["ebh_rank"]
        summaries[version] = summary
    return updated, summaries


def summarize_methods(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    q1_suffixes = sorted(
        {
            key.removeprefix("fixed_q1_").removesuffix("_certified")
            for row in rows
            for key in row
            if key.startswith("fixed_q1_") and key.endswith("_certified")
        }
    )
    for version in CANDIDATE_VERSIONS:
        version_rows = [row for row in rows if row["candidate_version"] == version]
        difficulties = ["Overall"] + sorted({row["difficulty"] for row in version_rows})
        methods = [
            ("no_filter", lambda row: True, None),
            ("mixture", lambda row: bool(row["mixture_certified"]), "mixture_operational_draws"),
            ("fixed_sample", lambda row: bool(row["fixed_sample_certified"]), None),
            ("ebh", lambda row: bool(row["ebh_selected"]), None),
            ("oracle", lambda row: bool(row["oracle_good"]), None),
        ]
        methods.extend(
            (
                f"fixed_q1_{suffix}",
                lambda row, suffix=suffix: bool(row[f"fixed_q1_{suffix}_certified"]),
                f"fixed_q1_{suffix}_crossing_time",
            )
            for suffix in q1_suffixes
        )
        for difficulty in difficulties:
            group = version_rows if difficulty == "Overall" else [
                row for row in version_rows if row["difficulty"] == difficulty
            ]
            for method, selector, crossing_key in methods:
                selected = [row for row in group if selector(row)]
                output.append(
                    method_summary_row(
                        group=group,
                        selected=selected,
                        candidate_version=version,
                        difficulty=difficulty,
                        method=method,
                        crossing_key=crossing_key,
                    )
                )
    return output


def method_summary_row(
    *,
    group: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    candidate_version: str,
    difficulty: str,
    method: str,
    crossing_key: str | None,
) -> dict[str, Any]:
    total = len(group)
    good = sum(bool(row["oracle_good"]) for row in group)
    null = total - good
    selected_good = sum(bool(row["oracle_good"]) for row in selected)
    false_selected = len(selected) - selected_good
    audit_failures = sum(int(row["audit_failures"]) for row in selected)
    audit_total = sum(int(row["audit_total"]) for row in selected)
    stopping_times = []
    if crossing_key:
        for row in selected:
            value = row.get(crossing_key)
            if value is not None:
                stopping_times.append(int(value))
    if method.startswith("fixed_q1_"):
        operational_draws = sum(
            int(row.get(crossing_key) or 48) for row in group
        )
    elif method == "mixture":
        operational_draws = sum(int(row["mixture_operational_draws"]) for row in group)
    elif method in {"fixed_sample", "ebh"}:
        operational_draws = 48 * total
    else:
        operational_draws = 0
    return {
        "candidate_version": candidate_version,
        "difficulty": difficulty,
        "method": method,
        "available_candidates": total,
        "oracle_good_candidates": good,
        "null_candidates": null,
        "selected_candidates": len(selected),
        "selection_rate": _ratio(len(selected), total),
        "selected_oracle_good": selected_good,
        "false_selections": false_selected,
        "false_selection_rate_among_null": _ratio(false_selected, null),
        "false_discovery_proportion": _ratio(false_selected, len(selected)),
        "sensitivity_to_oracle_good": _ratio(selected_good, good),
        "selected_pooled_audit_fail_rate": _ratio(audit_failures, audit_total),
        "selected_macro_audit_fail_rate": _mean([row["audit_fail_rate"] for row in selected]),
        "selected_mean_certification_fail_rate": _mean(
            [row["certification_fail_rate"] for row in selected]
        ),
        "mean_crossing_time_among_selected": _mean(stopping_times),
        "median_crossing_time_among_selected": statistics.median(stopping_times) if stopping_times else None,
        "operational_certification_draws": operational_draws,
    }


def summarize_paired_candidates(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_task[row["task_id"]][row["candidate_version"]] = row
    paired = []
    for task_id, versions in by_task.items():
        if set(versions) != set(CANDIDATE_VERSIONS):
            continue
        one = versions["one_shot"]
        repaired = versions["repaired"]
        paired.append(
            {
                "task_id": task_id,
                "difficulty": one["difficulty"],
                "same_code_sha256": one["code_sha256"] == repaired["code_sha256"],
                "one_shot_certification_fail_rate": one["certification_fail_rate"],
                "repaired_certification_fail_rate": repaired["certification_fail_rate"],
                "repair_delta_certification_fail_rate": repaired["certification_fail_rate"] - one["certification_fail_rate"],
                "one_shot_audit_fail_rate": one["audit_fail_rate"],
                "repaired_audit_fail_rate": repaired["audit_fail_rate"],
                "repair_delta_audit_fail_rate": repaired["audit_fail_rate"] - one["audit_fail_rate"],
                "one_shot_oracle_good": one["oracle_good"],
                "repaired_oracle_good": repaired["oracle_good"],
                "one_shot_mixture_certified": one["mixture_certified"],
                "repaired_mixture_certified": repaired["mixture_certified"],
                "one_shot_ebh_selected": one["ebh_selected"],
                "repaired_ebh_selected": repaired["ebh_selected"],
            }
        )
    paired.sort(key=lambda row: row["task_id"])
    cert_deltas = [row["repair_delta_certification_fail_rate"] for row in paired]
    audit_deltas = [row["repair_delta_audit_fail_rate"] for row in paired]
    summary = {
        "paired_tasks": len(paired),
        "byte_identical_candidate_pairs": sum(row["same_code_sha256"] for row in paired),
        "repair_improved_certification_rate": sum(delta < 0 for delta in cert_deltas),
        "repair_unchanged_certification_rate": sum(delta == 0 for delta in cert_deltas),
        "repair_worsened_certification_rate": sum(delta > 0 for delta in cert_deltas),
        "mean_repair_delta_certification_fail_rate": _mean(cert_deltas),
        "repair_improved_audit_rate": sum(delta < 0 for delta in audit_deltas),
        "repair_unchanged_audit_rate": sum(delta == 0 for delta in audit_deltas),
        "repair_worsened_audit_rate": sum(delta > 0 for delta in audit_deltas),
        "mean_repair_delta_audit_fail_rate": _mean(audit_deltas),
        "one_shot_bad_to_repaired_good": sum(
            not row["one_shot_oracle_good"] and row["repaired_oracle_good"] for row in paired
        ),
        "one_shot_good_to_repaired_bad": sum(
            row["one_shot_oracle_good"] and not row["repaired_oracle_good"] for row in paired
        ),
    }
    return paired, summary


def summarize_theory_validation(
    rows: list[dict[str, Any]],
    paths: list[dict[str, Any]],
    ebh_summaries: dict[str, Any],
) -> dict[str, Any]:
    by_version = {}
    for version in CANDIDATE_VERSIONS:
        group = [row for row in rows if row["candidate_version"] == version]
        null = [row for row in group if row["null_true"]]
        discoveries = [row for row in group if row["mixture_certified"]]
        ebh = [row for row in group if row["ebh_selected"]]
        by_version[version] = {
            "candidates": len(group),
            "exact_null_candidates_p_ge_q0": len(null),
            "exact_good_candidates_p_lt_q0": len(group) - len(null),
            "mixture_false_certifications": sum(row["mixture_certified"] for row in null),
            "mixture_empirical_type_i_rate": _ratio(
                sum(row["mixture_certified"] for row in null), len(null)
            ),
            "mixture_discoveries": len(discoveries),
            "mixture_false_discovery_proportion": _ratio(
                sum(row["null_true"] for row in discoveries), len(discoveries)
            ),
            "fixed_sample_false_certifications": sum(row["fixed_sample_certified"] for row in null),
            "fixed_sample_empirical_type_i_rate": _ratio(
                sum(row["fixed_sample_certified"] for row in null), len(null)
            ),
            "ebh_discoveries": len(ebh),
            "ebh_false_discoveries": sum(row["null_true"] for row in ebh),
            "ebh_realized_false_discovery_proportion": _ratio(
                sum(row["null_true"] for row in ebh), len(ebh)
            ),
            "ebh_procedure_summary": ebh_summaries[version],
        }
    return {
        "interpretation": (
            "Exact certification-pool rates define the finite-population null. Empirical error rates from "
            "one path per candidate are diagnostics, not a replacement for the anytime-valid theorem."
        ),
        "candidate_version_results": by_version,
        "maximum_observed_log_regret": max(row["log_regret_to_best_grid"] for row in paths),
        "maximum_theoretical_log_regret_bound": max(
            row["theoretical_log_regret_bound"] for row in paths
        ),
        "regret_bound_violations": sum(
            row["log_regret_to_best_grid"] > row["theoretical_log_regret_bound"] + 1e-12
            for row in paths
        ),
        "candidate_level_regret_bound_violations": sum(not row["regret_bound_holds"] for row in rows),
        "audit_replay_candidates_checked": sum(row["audit_replay_checked"] for row in rows),
        "audit_replay_mismatches": sum(row["audit_replay_mismatches"] for row in rows),
        "paired_sequences_identical_by_construction": True,
        "model_api_calls": 0,
    }


def prespecified_case_sequence(case_ids: list[str], *, seed: str, draws: int) -> list[str]:
    if not case_ids:
        raise ValueError("certification pool must not be empty")
    if draws < 1:
        raise ValueError("draws must be >= 1")
    rng = random.Random(seed)
    return [rng.choice(case_ids) for _ in range(draws)]


def summarize_case_ids(
    case_ids: Iterable[str], case_results: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    ids = list(case_ids)
    missing = [case_id for case_id in ids if case_id not in case_results]
    if missing:
        raise ValueError(f"exhaustive result is missing {len(missing)} cases")
    failures = sum(case_results[case_id]["status"] != AttemptStatus.SUCCESS.value for case_id in ids)
    return {
        "total": len(ids),
        "failures": failures,
        "fail_rate": _ratio(failures, len(ids)),
        "pass_rate": _ratio(len(ids) - failures, len(ids)),
    }


def compare_legacy_audit(
    legacy_audit: dict[str, Any] | None,
    case_results: dict[str, dict[str, Any]],
) -> dict[str, int | bool]:
    if not legacy_audit:
        return {"checked": False, "mismatches": 0}
    summary = legacy_audit.get("summary") or {}
    case_ids = list(summary.get("sampled_case_ids") or [])
    if not case_ids:
        return {"checked": False, "mismatches": 0}
    legacy_statuses = legacy_audit.get("case_statuses") or {}
    if set(legacy_statuses) != set(case_ids):
        raise ValueError("legacy audit case results do not match its sampled case IDs")
    mismatches = sum(
        case_results[case_id]["status"] != legacy_statuses[case_id]
        for case_id in case_ids
    )
    observed_failures = sum(
        case_results[case_id]["status"] != AttemptStatus.SUCCESS.value for case_id in case_ids
    )
    if observed_failures != int(summary["failed"]):
        mismatches = max(1, mismatches)
    return {
        "checked": True,
        "mismatches": mismatches,
    }


def render_markdown_report(
    run_summary: dict[str, Any],
    methods: list[dict[str, Any]],
    paired: dict[str, Any],
    theory: dict[str, Any],
    *,
    model: str,
) -> str:
    lines = [
        f"# {model} paired exhaustive benchmark",
        "",
        f"This run reused frozen {model} one-shot and repaired candidates. It made zero model API calls.",
        "Every available candidate was evaluated on every unique dataset case, and both candidate versions",
        "used the same prespecified 48-draw certification sequence within each task.",
        "",
        "## Run accounting",
        "",
        f"- Available candidates: `{run_summary['available_candidates']}`",
        f"- One-shot candidates: `{run_summary['one_shot_candidates']}`",
        f"- Repaired candidates: `{run_summary['repaired_candidates']}`",
        f"- Paired tasks: `{run_summary['paired_tasks']}`",
        f"- Excluded tasks: `{run_summary['excluded_tasks']}`",
        f"- Program executions: `{run_summary['program_executions_total']}`",
        f"- Model API calls: `{run_summary['model_api_calls']}`",
        "",
        "## Overall benchmark",
        "",
        "| Version | Method | Selected | Coverage | False selections | Null error rate | Audit failure rate | Operational draws |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in methods:
        if row["difficulty"] != "Overall" or row["method"] not in {
            "no_filter", "mixture", "fixed_sample", "ebh", "oracle"
        }:
            continue
        lines.append(
            "| {candidate_version} | {method} | {selected_candidates} | {selection_rate} | "
            "{false_selections} | {false_selection_rate_among_null} | "
            "{selected_pooled_audit_fail_rate} | {operational_certification_draws} |".format(
                **{key: _format_report_value(value) for key, value in row.items()}
            )
        )
    lines.extend(
        [
            "",
            "## Paired repair comparison",
            "",
            f"- Improved certification-pool failure rate: `{paired['repair_improved_certification_rate']}`",
            f"- Unchanged: `{paired['repair_unchanged_certification_rate']}`",
            f"- Worsened: `{paired['repair_worsened_certification_rate']}`",
            f"- Bad one-shot to good repaired: `{paired['one_shot_bad_to_repaired_good']}`",
            f"- Good one-shot to bad repaired: `{paired['one_shot_good_to_repaired_bad']}`",
            "",
            "## Theory checks",
            "",
            f"- Regret-bound violations: `{theory['regret_bound_violations']}`",
            f"- Audit replay mismatches: `{theory['audit_replay_mismatches']}`",
            f"- Maximum observed log regret: `{theory['maximum_observed_log_regret']}`",
            f"- Maximum theoretical log-regret bound: `{theory['maximum_theoretical_log_regret_bound']}`",
            "",
            "The finite-pool oracle uses the strict alternative `p_cert < 0.30`; candidates with",
            "`p_cert >= 0.30` belong to the null. Aggregate empirical error is a diagnostic because",
            "the theorem is a per-candidate anytime-valid guarantee.",
            "",
        ]
    )
    return "\n".join(lines)


def _execute_unique_candidates(
    *,
    candidates: list[FrozenCandidate],
    data_root: Path,
    output_root: Path,
    temp_root: Path,
    timeout_sec: int,
    cleanup_workdir: bool,
    execution_backend: str,
    workers: int,
    memory_limit_mb: int,
) -> tuple[dict[tuple[str, str], Path], dict[str, int]]:
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if memory_limit_mb < 1:
        raise ValueError("memory_limit_mb must be >= 1")
    unique: dict[tuple[str, str], FrozenCandidate] = {}
    for candidate in candidates:
        unique.setdefault((candidate.task_id, candidate.code_sha256), candidate)
    # Keep only paths in the parent.  A cache that is 100 MB on disk expands
    # substantially when thousands of JSON payloads are retained as Python
    # dicts/lists, which made a resumed run consume avoidable memory.
    evaluations: dict[tuple[str, str], Path] = {}
    pending: dict[tuple[str, str], tuple[FrozenCandidate, Path]] = {}
    cached = 0
    total_executions = 0

    for key, candidate in unique.items():
        cache_path = _evaluation_cache_path(output_root, candidate)
        cached_payload = _read_valid_evaluation_cache(
            cache_path,
            candidate=candidate,
            data_root=data_root,
            timeout_sec=timeout_sec,
            execution_backend=execution_backend,
            memory_limit_mb=memory_limit_mb,
        )
        if cached_payload is not None:
            evaluations[key] = cache_path
            cached += 1
            total_executions += int(cached_payload["program_executions"])
        else:
            pending[key] = (candidate, cache_path)

    completed = 0
    executions_this_invocation = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _evaluate_one_candidate,
                candidate,
                data_root=data_root,
                temp_root=temp_root,
                timeout_sec=timeout_sec,
                cleanup_workdir=cleanup_workdir,
                execution_backend=execution_backend,
                memory_limit_mb=memory_limit_mb,
            ): (key, cache_path)
            for key, (candidate, cache_path) in pending.items()
        }
        for future in as_completed(futures):
            key, cache_path = futures.pop(future)
            payload = future.result()
            write_json(cache_path, payload)
            evaluations[key] = cache_path
            completed += 1
            executions = int(payload["program_executions"])
            executions_this_invocation += executions
            total_executions += executions
            if completed == 1 or completed % 50 == 0 or completed == len(pending):
                print(
                    f"exhaustive progress: {completed}/{len(pending)} new task-code pairs; "
                    f"{cached} cached; {executions_this_invocation} case executions",
                    flush=True,
                )
    return evaluations, {
        "unique_task_code_pairs": len(unique),
        "reused_cached_task_code_pairs": cached,
        "program_executions_this_invocation": executions_this_invocation,
        "program_executions_total": total_executions,
    }


def _evaluate_one_candidate(
    candidate: FrozenCandidate,
    *,
    data_root: Path,
    temp_root: Path,
    timeout_sec: int,
    cleanup_workdir: bool,
    execution_backend: str,
    memory_limit_mb: int,
) -> dict[str, Any]:
    problem = load_problem(data_root, candidate.task_id)
    cases = load_cases(data_root, candidate.task_id)
    attempt = AttemptRecord(
        attempt_id=f"exhaustive_{candidate.code_sha256[:12]}",
        task_id=candidate.task_id,
        provider_type="frozen_candidate",
        code_path=candidate.code_path,
        metadata={"candidate_version": candidate.candidate_version},
    )
    if execution_backend in {"fork_per_case", "hybrid_namespace_per_case"}:
        code = strip_code_fences(attempt.code_path.read_text(encoding="utf-8"))
        case_isolation = _case_isolation_mode(code, execution_backend)
        case_results, case_isolation = _evaluate_with_case_controller(
            attempt=attempt,
            problem=problem,
            cases=cases,
            temp_root=temp_root,
            timeout_sec=timeout_sec,
            code=code,
            case_isolation=case_isolation,
            memory_limit_mb=memory_limit_mb,
        )
    elif execution_backend == "subprocess_per_case":
        case_isolation = "fresh_interpreter"
        runner = PythonCaseRunner(
            temp_root,
            timeout_sec=timeout_sec,
            cleanup_workdir=cleanup_workdir,
        )
        case_results = []
        for case in cases:
            result = runner.run_case(attempt, problem, case)
            serialized = dataclass_to_dict(result)
            serialized.pop("stdout", None)
            serialized.pop("stderr", None)
            serialized.pop("work_dir", None)
            case_results.append(serialized)
    else:
        raise ValueError(f"unknown exhaustive execution backend: {execution_backend}")
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": candidate.task_id,
        "difficulty": candidate.difficulty,
        "code_path": str(candidate.code_path),
        "code_sha256": candidate.code_sha256,
        "cases_sha256": sha256_file(problem.cases_path),
        "split_sha256": sha256_file(data_root / "case_splits" / f"{candidate.task_id}.json"),
        "timeout_sec": timeout_sec,
        "execution_backend": execution_backend,
        "memory_limit_mb": memory_limit_mb,
        "case_isolation": case_isolation,
        "program_executions": len(cases),
        "case_results": case_results,
    }


def _read_valid_evaluation_cache(
    path: Path,
    *,
    candidate: FrozenCandidate,
    data_root: Path,
    timeout_sec: int,
    execution_backend: str,
    memory_limit_mb: int,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = read_json(path)
    problem = load_problem(data_root, candidate.task_id)
    expected = {
        "schema_version": SCHEMA_VERSION,
        "task_id": candidate.task_id,
        "code_sha256": candidate.code_sha256,
        "cases_sha256": sha256_file(problem.cases_path),
        "split_sha256": sha256_file(data_root / "case_splits" / f"{candidate.task_id}.json"),
        "timeout_sec": timeout_sec,
        "execution_backend": execution_backend,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError(f"stale or incompatible exhaustive cache: {path}")
    cached_memory_limit = payload.get("memory_limit_mb")
    if cached_memory_limit is not None and cached_memory_limit != memory_limit_mb:
        raise ValueError(f"stale or incompatible exhaustive cache: {path}")
    if len(payload.get("case_results") or []) != len(load_cases(data_root, candidate.task_id)):
        raise ValueError(f"incomplete exhaustive cache: {path}")
    return payload


def _evaluate_with_case_controller(
    *,
    attempt: AttemptRecord,
    problem: Any,
    cases: list[Any],
    temp_root: Path,
    timeout_sec: int,
    code: str,
    case_isolation: str,
    memory_limit_mb: int,
) -> tuple[list[dict[str, Any]], str]:
    worker_path = Path(__file__).with_name("batch_worker.py")
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"paired-{problem.task_id}-", dir=temp_root) as temporary:
        work_dir = Path(temporary)
        payload_path = work_dir / "payload.json"
        output_path = work_dir / "results.json"
        payload = {
            "code": code,
            "entry_point": problem.entry_point,
            "timeout_sec": timeout_sec,
            "case_isolation": case_isolation,
            "memory_limit_mb": memory_limit_mb,
            "candidate_random_seed": (
                f"{CANDIDATE_RANDOM_SEED}:{attempt.attempt_id}:{problem.task_id}"
            ),
            "cases": [
                {"case_id": case.case_id, "assertion": case.assertion}
                for case in cases
            ],
        }
        write_json(payload_path, payload)
        maximum_runtime = timeout_sec * len(cases) + max(60, len(cases))
        controller_environment = os.environ.copy()
        controller_environment["PYTHONHASHSEED"] = PYTHON_HASH_SEED
        process, memory_exceeded = _run_monitored_controller(
            [sys.executable, str(worker_path), str(payload_path), str(output_path)],
            cwd=work_dir,
            env=controller_environment,
            timeout_sec=maximum_runtime,
            memory_limit_mb=memory_limit_mb,
        )
        if memory_exceeded and case_isolation == "fresh_namespace":
            # The batch controller cannot persist partial results if its own
            # process is killed. Retry in per-case children so the resource
            # failure is attributed only to the cases that actually exceed
            # the limit instead of pessimistically failing the entire pool.
            case_isolation = "fork_per_case"
            payload["case_isolation"] = case_isolation
            write_json(payload_path, payload)
            output_path.unlink(missing_ok=True)
            process, memory_exceeded = _run_monitored_controller(
                [sys.executable, str(worker_path), str(payload_path), str(output_path)],
                cwd=work_dir,
                env=controller_environment,
                timeout_sec=maximum_runtime,
                memory_limit_mb=memory_limit_mb,
            )
        if memory_exceeded:
            raw_results = [
                {
                    "case_id": case.case_id,
                    "status": AttemptStatus.FAILURE.value,
                    "reason": "memory_limit",
                    "return_code": process.returncode,
                    "duration_sec": None,
                }
                for case in cases
            ]
        elif process.returncode != 0 or not output_path.exists():
            raise RuntimeError(
                f"fork controller failed for {problem.task_id} "
                f"(return code {process.returncode}): "
                f"{process.stderr[-2000:]}"
            )
        else:
            raw_results = list(read_json(output_path).get("case_results") or [])
    if [row.get("case_id") for row in raw_results] != [case.case_id for case in cases]:
        raise ValueError(f"fork controller returned incomplete or reordered cases for {problem.task_id}")
    return [
        {
            "task_id": problem.task_id,
            "attempt_id": attempt.attempt_id,
            "case_id": row["case_id"],
            "status": row["status"],
            "reason": row["reason"],
            "return_code": row.get("return_code"),
            "duration_sec": row.get("duration_sec"),
            "metadata": {},
        }
        for row in raw_results
    ], case_isolation


def _run_monitored_controller(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: float,
    memory_limit_mb: int,
) -> tuple[subprocess.CompletedProcess[str], bool]:
    """Run one candidate controller while bounding its process-tree RSS."""
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    deadline = time.monotonic() + timeout_sec
    memory_limit_bytes = memory_limit_mb * 1024 * 1024
    memory_exceeded = False
    stdout = ""
    stderr = ""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _kill_process_group(process)
            stdout, stderr = process.communicate()
            raise subprocess.TimeoutExpired(command, timeout_sec, output=stdout, stderr=stderr)
        try:
            stdout, stderr = process.communicate(timeout=min(0.02, remaining))
            break
        except subprocess.TimeoutExpired:
            if _process_tree_rss_bytes(process.pid) > memory_limit_bytes:
                memory_exceeded = True
                _kill_process_group(process)
                stdout, stderr = process.communicate()
                break
    completed = subprocess.CompletedProcess(
        command,
        process.returncode,
        stdout or "",
        stderr or "",
    )
    return completed, memory_exceeded


def _process_tree_rss_bytes(pid: int) -> int:
    try:
        # The controller itself owns candidate allocations in fresh-namespace
        # mode. Fork-isolated children are monitored from batch_worker, which
        # knows their PIDs without needing process-table enumeration (blocked
        # in some macOS sandbox configurations).
        return psutil.Process(pid).memory_info().rss
    except (psutil.Error, OSError):
        return 0


def _kill_process_group(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def _case_isolation_mode(code: str, execution_backend: str) -> str:
    if execution_backend == "fork_per_case":
        return "fork_per_case"
    risky_process_state = re.compile(
        r"\b(random|signal|os|subprocess|multiprocessing|threading|builtins|BaseException)\b|\bsys\s*\."
    )
    return "fork_per_case" if risky_process_state.search(code) else "fresh_namespace"


def _candidate_from_selected(
    *,
    selected: dict[str, Any],
    task_id: str,
    difficulty: str,
    candidate_version: str,
    source_root: Path,
    source_task_status: str,
    legacy_audit: dict[str, Any] | None,
) -> FrozenCandidate | None:
    code_value = selected.get("code_path")
    attempt_id = selected.get("attempt_id")
    if not code_value or not attempt_id:
        return None
    code_path = Path(str(code_value)).expanduser()
    # Prefer the candidate inside this source run after moving a published run
    # to another checkout. Historical summaries retain their original bytes so
    # their frozen SHA-256 hashes remain verifiable.
    parts = code_path.parts
    if source_root.name in parts:
        index = parts.index(source_root.name)
        relative = Path(*parts[index + 1:])
        relocated = (source_root / relative).resolve()
        if relocated.is_relative_to(source_root.resolve()) and relocated.is_file():
            code_path = relocated
    if not code_path.is_absolute():
        code_path = (source_root / code_path).resolve()
    if not code_path.is_file():
        return None
    return FrozenCandidate(
        task_id=task_id,
        difficulty=str(difficulty),
        candidate_version=candidate_version,
        attempt_id=str(attempt_id),
        code_path=code_path,
        code_sha256=sha256_file(code_path),
        source_run=source_root,
        source_task_status=source_task_status,
        legacy_audit=legacy_audit,
    )


def _load_legacy_audit(
    summary: dict[str, Any] | None,
    audit_path: Path,
) -> dict[str, Any] | None:
    if not summary or not audit_path.exists():
        return None
    rows = read_jsonl(audit_path)
    if len(rows) != 1:
        raise ValueError(f"expected one legacy audit row: {audit_path}")
    case_rows = list(rows[0].get("case_results") or [])
    statuses = {str(row["case_id"]): str(row["status"]) for row in case_rows}
    if len(statuses) != len(case_rows):
        raise ValueError(f"legacy audit repeats case IDs: {audit_path}")
    return {"summary": summary, "case_statuses": statuses}


def _flatten_split_summaries(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for name, summary in summaries.items():
        output[f"{name}_total"] = summary["total"]
        output[f"{name}_failures"] = summary["failures"]
        output[f"{name}_fail_rate"] = summary["fail_rate"]
        output[f"{name}_pass_rate"] = summary["pass_rate"]
    return output


def _evaluation_cache_path(output_root: Path, candidate: FrozenCandidate) -> Path:
    return output_root / "exhaustive" / candidate.task_id / f"{candidate.code_sha256}.json"


def _q1_suffix(q1: float) -> str:
    return format(float(q1), ".12g").replace(".", "p")


def _resolve_from(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def _mean(values: Iterable[int | float | None]) -> float | None:
    observed = [float(value) for value in values if value is not None]
    return statistics.mean(observed) if observed else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value
                    for key, value in row.items()
                }
            )


def _format_report_value(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
