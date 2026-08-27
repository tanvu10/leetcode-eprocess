#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leetcode_eprocess.config import load_config
from leetcode_eprocess.dataset import load_cases, load_problem
from leetcode_eprocess.evaluator import CandidateEvaluator
from leetcode_eprocess.runner import PythonCaseRunner
from leetcode_eprocess.types import AttemptRecord


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a LeetCode e-process run: search improvement, certification evidence, and empirical failure rates.",
    )
    parser.add_argument(
        "run",
        help="Run directory or procedure_summary.json, e.g. outputs/runs/hard30_gpt41_nano_test_v1",
    )
    parser.add_argument(
        "--config",
        default="configs/gpt5_nano.yaml",
        help="Config used to locate data/temp roots for optional --full-eval.",
    )
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="Evaluate each selected candidate on all local generated test cases to estimate empirical true failure/pass rates.",
    )
    parser.add_argument(
        "--csv",
        help="Optional path to write a per-task CSV table.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_root, summary_path = resolve_run_paths(args.run)
    summary = read_json(summary_path)
    config_snapshot = read_json(run_root / "config_snapshot.json") if (run_root / "config_snapshot.json").exists() else None
    cfg = load_config(args.config)
    if config_snapshot:
        cfg = merge_runtime_paths(cfg, config_snapshot)

    rows = []
    evaluator = None
    if args.full_eval:
        runner = PythonCaseRunner(
            cfg["paths"]["temp_root"],
            timeout_sec=cfg["execution"]["timeout_sec"],
            cleanup_workdir=cfg["execution"].get("cleanup_workdir", True),
        )
        evaluator = CandidateEvaluator(runner)

    print_header(run_root, summary, cfg)

    for index, task in enumerate(summary.get("tasks", []), start=1):
        row = analyze_task(run_root, task, cfg, evaluator=evaluator)
        rows.append(row)
        print_task(row, index=index)

    print_aggregate(rows, cfg)
    print_interpretation(cfg)

    if args.csv:
        write_csv(Path(args.csv), rows)
        print(f"\nWrote CSV: {args.csv}")
    return 0


def resolve_run_paths(raw: str) -> tuple[Path, Path]:
    path = Path(raw).expanduser().resolve()
    if path.name == "procedure_summary.json":
        return path.parent, path
    return path, path / "procedure_summary.json"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def merge_runtime_paths(cfg: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
    # The snapshot contains absolute paths from the original run. Reuse them for analysis.
    for section in ["paths", "sampling", "evalues", "execution"]:
        if section in snapshot:
            cfg[section].update(snapshot[section])
    return cfg


def analyze_task(
    run_root: Path,
    task: dict[str, Any],
    cfg: dict[str, Any],
    *,
    evaluator: CandidateEvaluator | None,
) -> dict[str, Any]:
    task_id = task.get("task_id")
    if task.get("status") == "error":
        return {
            "task_id": task_id,
            "difficulty": task.get("difficulty"),
            "status": "error",
            "error": task.get("error"),
        }

    task_dir = run_root / f"task_{task_id}"
    search_grading = read_jsonl(task_dir / "search" / "grading.jsonl")
    search_e = read_jsonl(task_dir / "search" / "eprocess.jsonl")
    cert_grading = read_jsonl(task_dir / "certification" / "grading.jsonl")
    cert_e = read_jsonl(task_dir / "certification" / "eprocess.jsonl")

    selected = task.get("selected_candidate") or {}
    full_eval = None
    if evaluator is not None and selected.get("code_path"):
        full_eval = run_full_eval(task_id, selected["code_path"], cfg, evaluator)

    return {
        "status": task.get("status", "ok"),
        "task_id": task_id,
        "difficulty": task.get("difficulty"),
        "case_count": task.get("case_count"),
        "search_attempts": build_phase_attempts(search_grading, search_e),
        "cert_attempts": build_phase_attempts(cert_grading, cert_e),
        "search_summary": summarize_phase(search_grading, search_e),
        "cert_summary": summarize_phase(cert_grading, cert_e),
        "full_eval": full_eval,
        "search_stop": (task.get("search") or {}).get("stop_reason"),
        "cert_stop": (task.get("certification") or {}).get("stop_reason") if task.get("certification") else None,
        "selected_code_path": selected.get("code_path"),
    }


def build_phase_attempts(grading_rows: list[dict[str, Any]], e_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attempts = []
    e_by_attempt = {row.get("attempt_id"): row for row in e_rows}
    for grading in grading_rows:
        attempt_id = grading.get("attempt_id")
        e = e_by_attempt.get(attempt_id, {})
        total = int(grading.get("total_cases") or 0)
        fail = int(grading.get("failure_cases") or 0)
        attempts.append(
            {
                "attempt_id": attempt_id,
                "failed": fail,
                "total": total,
                "fail_rate": fail / total if total else None,
                "pass_rate": 1 - fail / total if total else None,
                "e_t": e.get("e_t"),
                "M_t": e.get("M_t"),
                "feedback": ((grading.get("feedback_summary") or {}).get("text_summary") or ""),
            }
        )
    return attempts


def summarize_phase(grading_rows: list[dict[str, Any]], e_rows: list[dict[str, Any]]) -> dict[str, Any]:
    attempts = build_phase_attempts(grading_rows, e_rows)
    if not attempts:
        return {}
    first = attempts[0]
    last = attempts[-1]
    best = min(attempts, key=lambda row: (row["failed"], row["fail_rate"] if row["fail_rate"] is not None else 1.0))
    pooled_fail = sum(row["failed"] for row in attempts)
    pooled_total = sum(row["total"] for row in attempts)
    return {
        "first_failed": first["failed"],
        "first_total": first["total"],
        "first_fail_rate": first["fail_rate"],
        "last_failed": last["failed"],
        "last_total": last["total"],
        "last_fail_rate": last["fail_rate"],
        "best_failed": best["failed"],
        "best_total": best["total"],
        "best_fail_rate": best["fail_rate"],
        "best_attempt_id": best["attempt_id"],
        "delta_first_to_best": first["failed"] - best["failed"],
        "delta_first_to_last": first["failed"] - last["failed"],
        "pooled_failed": pooled_fail,
        "pooled_total": pooled_total,
        "pooled_fail_rate": pooled_fail / pooled_total if pooled_total else None,
        "final_M": attempts[-1].get("M_t"),
    }


def run_full_eval(task_id: str, code_path: str, cfg: dict[str, Any], evaluator: CandidateEvaluator) -> dict[str, Any]:
    problem = load_problem(cfg["paths"]["data_root"], task_id)
    cases = load_cases(cfg["paths"]["data_root"], task_id)
    result = evaluator.evaluate_attempt(
        attempt=AttemptRecord("selected_full_eval", task_id, "analysis_full_eval", Path(code_path)),
        problem=problem,
        cases=cases,
        sample_size=len(cases),
        seed=0,
        sample_with_replacement=False,
    )
    fail_rate = result.failure_cases / result.total_cases if result.total_cases else None
    return {
        "failed": result.failure_cases,
        "total": result.total_cases,
        "fail_rate": fail_rate,
        "pass_rate": 1 - fail_rate if fail_rate is not None else None,
        "feedback": result.feedback_summary.text_summary if result.feedback_summary else "",
    }


def print_header(run_root: Path, summary: dict[str, Any], cfg: dict[str, Any]) -> None:
    e = cfg["evalues"]
    sampling = cfg["sampling"]
    print(f"Run: {run_root}")
    print(f"Tasks in summary: {len(summary.get('tasks', []))}")
    print(
        "E-process setup: "
        f"alpha={e['alpha']}, threshold=1/alpha={1 / e['alpha']:.3g}, "
        f"q0_bad_fail_rate={e['q0']}, q1_good_fail_rate={e['q1']}"
    )
    print(
        "Sampling: "
        f"search m={sampling['search_case_sample_size']}, "
        f"certification m={sampling['certification_case_sample_size']}"
    )


def print_task(row: dict[str, Any], *, index: int) -> None:
    print(f"\n[{index}] {row.get('task_id')} ({row.get('difficulty')})")
    if row.get("status") == "error":
        print(f"  ERROR: {row.get('error')}")
        return

    search = row["search_summary"]
    cert = row["cert_summary"]
    print_phase("search", search, row["search_attempts"], stop=row.get("search_stop"))
    print_phase("cert", cert, row["cert_attempts"], stop=row.get("cert_stop"))
    if row.get("full_eval"):
        full = row["full_eval"]
        print(
            "  full local empirical: "
            f"failed {full['failed']}/{full['total']} "
            f"(p_fail={pct(full['fail_rate'])}, p_pass={pct(full['pass_rate'])})"
        )


def print_phase(name: str, summary: dict[str, Any], attempts: list[dict[str, Any]], *, stop: str | None) -> None:
    if not summary:
        print(f"  {name}: not run")
        return
    print(
        f"  {name}: first {summary['first_failed']}/{summary['first_total']} "
        f"-> best {summary['best_failed']}/{summary['best_total']} "
        f"-> last {summary['last_failed']}/{summary['last_total']} "
        f"(improved first-to-best by {summary['delta_first_to_best']} failures; stop={stop}; final_M={fmt(summary['final_M'])})"
    )
    trajectory = " | ".join(
        f"{a['attempt_id']}:{a['failed']}/{a['total']},M={fmt(a['M_t'])}" for a in attempts
    )
    print(f"    trajectory: {trajectory}")


def print_aggregate(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
    ok_rows = [row for row in rows if row.get("status") != "error"]
    error_rows = [row for row in rows if row.get("status") == "error"]
    print("\nAggregate")
    print(f"  ok_tasks={len(ok_rows)} error_tasks={len(error_rows)}")
    if error_rows:
        print("  errors: " + ", ".join(str(row.get("task_id")) for row in error_rows))
    for phase_name, key in [("search", "search_summary"), ("cert", "cert_summary")]:
        summaries = [row[key] for row in ok_rows if row.get(key)]
        if not summaries:
            continue
        best_rates = [s["best_fail_rate"] for s in summaries if s.get("best_fail_rate") is not None]
        last_rates = [s["last_fail_rate"] for s in summaries if s.get("last_fail_rate") is not None]
        first_rates = [s["first_fail_rate"] for s in summaries if s.get("first_fail_rate") is not None]
        improvements = [s["delta_first_to_best"] for s in summaries]
        zero_best = sum(s.get("best_failed") == 0 for s in summaries)
        threshold_crossed = sum((s.get("final_M") or 0) >= 1 / cfg["evalues"]["alpha"] for s in summaries)
        print(
            f"  {phase_name}: zero-best={zero_best}/{len(summaries)}, "
            f"mean first p_fail={pct(mean(first_rates))}, "
            f"mean best p_fail={pct(mean(best_rates))}, "
            f"mean last p_fail={pct(mean(last_rates))}, "
            f"median improvement={median(improvements)}, "
            f"threshold crossed={threshold_crossed}/{len(summaries)}"
        )
    full = [row["full_eval"] for row in ok_rows if row.get("full_eval")]
    if full:
        rates = [row["fail_rate"] for row in full if row.get("fail_rate") is not None]
        zero_full = sum(row["failed"] == 0 for row in full)
        print(
            f"  full local empirical: zero-fail={zero_full}/{len(full)}, "
            f"mean p_fail={pct(mean(rates))}, median p_fail={pct(median(rates))}"
        )


def print_interpretation(cfg: dict[str, Any]) -> None:
    e = cfg["evalues"]
    q0 = e["q0"]
    q1 = e["q1"]
    alpha = e["alpha"]
    search_m = cfg["sampling"]["search_case_sample_size"]
    cert_m = cfg["sampling"]["certification_case_sample_size"]
    print("\nE-process / conformal-style interpretation")
    print(
        f"  Null H0: candidate failure probability is at least q0={q0:.3f} "
        f"(bad or not certified enough)."
    )
    print(
        f"  Alternative design point H1: candidate failure probability is around q1={q1:.3f} "
        f"(good target)."
    )
    print(
        f"  Each batch computes a likelihood-ratio e-value. Under H0, the e-process has expected capital <= 1; "
        f"stopping when M >= 1/alpha = {1 / alpha:.3g} controls false certification at alpha={alpha:.3f}."
    )
    print(
        f"  Expected log-evidence per search batch if true p_fail=q1: "
        f"{expected_log_e(search_m, q1, q0, q1):.3f}; per cert batch: "
        f"{expected_log_e(cert_m, q1, q0, q1):.3f}."
    )
    print(
        f"  Expected log-evidence per cert batch if true p_fail=q0: "
        f"{expected_log_e(cert_m, q0, q0, q1):.3f} "
        "(negative/near zero is what protects against false certification)."
    )
    print(
        "  The run's observed p_fail is an empirical estimate from sampled cases. "
        "With --full-eval, p_fail is measured on all generated local tests for the selected candidate; "
        "that is the closest available local proxy for the true problem failure probability."
    )


def expected_log_e(m: int, p_true: float, q0: float, q1: float) -> float:
    if q0 in {0, 1} or q1 in {0, 1}:
        return float("nan")
    return m * (
        p_true * math.log(q1 / q0)
        + (1 - p_true) * math.log((1 - q1) / (1 - q0))
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "task_id",
        "difficulty",
        "status",
        "search_first_failed",
        "search_best_failed",
        "search_last_failed",
        "search_final_M",
        "cert_first_failed",
        "cert_best_failed",
        "cert_last_failed",
        "cert_final_M",
        "full_failed",
        "full_total",
        "full_fail_rate",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            search = row.get("search_summary") or {}
            cert = row.get("cert_summary") or {}
            full = row.get("full_eval") or {}
            writer.writerow(
                {
                    "task_id": row.get("task_id"),
                    "difficulty": row.get("difficulty"),
                    "status": row.get("status"),
                    "search_first_failed": search.get("first_failed"),
                    "search_best_failed": search.get("best_failed"),
                    "search_last_failed": search.get("last_failed"),
                    "search_final_M": search.get("final_M"),
                    "cert_first_failed": cert.get("first_failed"),
                    "cert_best_failed": cert.get("best_failed"),
                    "cert_last_failed": cert.get("last_failed"),
                    "cert_final_M": cert.get("final_M"),
                    "full_failed": full.get("failed"),
                    "full_total": full.get("total"),
                    "full_fail_rate": full.get("fail_rate"),
                }
            )


def pct(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{100 * value:.1f}%"


def fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
