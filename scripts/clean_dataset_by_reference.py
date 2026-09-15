#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leetcode_eprocess.jsonio import read_json, read_jsonl, write_json
from leetcode_eprocess.runner import COMMON_PREAMBLE, strip_code_fences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a clean dataset by keeping only tasks whose saved reference solution passes every local case.",
    )
    parser.add_argument("--source-data-root", default="data_all_splits")
    parser.add_argument("--dest-data-root", default="data_all_splits_clean")
    parser.add_argument("--timeout-sec", type=int, default=20)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing destination dataset directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_root = Path(args.source_data_root).expanduser().resolve()
    dest_root = Path(args.dest_data_root).expanduser().resolve()
    if not (source_root / "manifest.json").exists():
        raise SystemExit(f"Missing source manifest: {source_root / 'manifest.json'}")
    if dest_root.exists():
        if not args.overwrite:
            raise SystemExit(f"Destination already exists: {dest_root}. Pass --overwrite to replace it.")
        shutil.rmtree(dest_root)
    for subdir in ["problems", "cases", "reference_solutions"]:
        (dest_root / subdir).mkdir(parents=True, exist_ok=True)

    manifest = read_json(source_root / "manifest.json")
    tasks = list(manifest.get("tasks") or [])
    if args.limit:
        tasks = tasks[: args.limit]

    started = time.time()
    clean_tasks = []
    validation_failures = []
    for index, task in enumerate(tasks, start=1):
        result = validate_task(source_root, task, timeout_sec=args.timeout_sec)
        if result["passed"]:
            copy_task_files(source_root, dest_root, task)
            clean_tasks.append(task | {"reference_validation": result})
        else:
            validation_failures.append(task | {"reason": result["reason"], "reference_validation": result})
        if args.progress_every and (index == 1 or index % args.progress_every == 0 or index == len(tasks)):
            print(
                {
                    "progress": f"{index}/{len(tasks)}",
                    "clean": len(clean_tasks),
                    "failed": len(validation_failures),
                    "elapsed_sec": round(time.time() - started, 1),
                },
                flush=True,
            )

    clean_manifest = build_clean_manifest(
        source_manifest=manifest,
        clean_tasks=clean_tasks,
        validation_failures=validation_failures,
        source_root=source_root,
        timeout_sec=args.timeout_sec,
        elapsed_sec=time.time() - started,
        limit=args.limit,
    )
    write_json(dest_root / "manifest.json", clean_manifest)
    write_json(dest_root / "reference_validation_failures.json", validation_failures)
    print(
        {
            "source_data_root": str(source_root),
            "dest_data_root": str(dest_root),
            "source_task_count": len(tasks),
            "clean_task_count": len(clean_tasks),
            "reference_failure_count": len(validation_failures),
            "difficulty_counts": clean_manifest["difficulty_counts"],
            "source_split_counts": clean_manifest["source_split_counts"],
        },
        flush=True,
    )
    return 0 if not validation_failures else 2


def validate_task(source_root: Path, task: dict[str, Any], *, timeout_sec: int) -> dict[str, Any]:
    problem_path = source_root / "problems" / f"{task['task_id']}.json"
    problem = read_json(problem_path)
    cases = read_jsonl(source_root / problem["cases_path"])
    code = strip_code_fences((source_root / problem["reference_solution_path"]).read_text(encoding="utf-8"))
    driver = build_driver(code, problem["entry_point"], cases)
    with tempfile.TemporaryDirectory(prefix=f"validate-{task['task_id']}-") as temp_dir:
        driver_path = Path(temp_dir) / "driver.py"
        driver_path.write_text(driver, encoding="utf-8")
        start = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, str(driver_path)],
                cwd=temp_dir,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "passed": False,
                "reason": "reference_timeout",
                "total_cases": len(cases),
                "failed_cases": None,
                "duration_sec": time.time() - start,
                "stdout": (exc.stdout or "")[-4000:],
                "stderr": (exc.stderr or "")[-4000:],
            }
    if proc.returncode != 0:
        parsed = parse_validation_stdout(proc.stdout)
        return {
            "passed": False,
            "reason": parsed.get("reason") or classify_stderr(proc.stderr),
            "total_cases": len(cases),
            "failed_cases": parsed.get("failed_cases"),
            "duration_sec": time.time() - start,
            "stdout": proc.stdout[-4000:],
            "stderr": proc.stderr[-4000:],
        }
    parsed = parse_validation_stdout(proc.stdout)
    failed_cases = int(parsed.get("failed_cases") or 0)
    return {
        "passed": failed_cases == 0,
        "reason": "ok" if failed_cases == 0 else "reference_validation_failed",
        "total_cases": len(cases),
        "failed_cases": failed_cases,
        "duration_sec": time.time() - start,
        "failure_examples": parsed.get("failure_examples") or [],
    }


def build_driver(code: str, entry_point: str, cases: list[dict[str, Any]]) -> str:
    case_payload = [
        {
            "case_id": case["case_id"],
            "assertion": case["assertion"],
        }
        for case in cases
    ]
    return "\n".join(
        [
            COMMON_PREAMBLE,
            "import json as _json",
            "# reference code",
            code,
            "",
            f"_cases = {json.dumps(case_payload)}",
            "_failed = []",
            "for _case in _cases:",
            "    _scope = dict(globals())",
            "    try:",
            f"        _scope['candidate'] = {entry_point}",
            "        exec(_case['assertion'], _scope, _scope)",
            "    except BaseException as exc:",
            "        _failed.append({'case_id': _case['case_id'], 'error_type': type(exc).__name__, 'error': repr(exc)[:500]})",
            "print(_json.dumps({'reason': 'reference_validation_failed' if _failed else 'ok', 'total_cases': len(_cases), 'failed_cases': len(_failed), 'failure_examples': _failed[:5]}))",
        ]
    )


def parse_validation_stdout(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def classify_stderr(stderr: str) -> str:
    if "SyntaxError" in stderr or "IndentationError" in stderr:
        return "reference_syntax_error"
    if "NameError: name 'Solution'" in stderr or "AttributeError" in stderr:
        return "missing_entrypoint"
    return "reference_runtime_error"


def copy_task_files(source_root: Path, dest_root: Path, task: dict[str, Any]) -> None:
    problem = read_json(source_root / "problems" / f"{task['task_id']}.json")
    for rel_path in [
        Path("problems") / f"{task['task_id']}.json",
        Path(problem["cases_path"]),
        Path(problem["reference_solution_path"]),
    ]:
        destination = dest_root / rel_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_root / rel_path, destination)


def build_clean_manifest(
    *,
    source_manifest: dict[str, Any],
    clean_tasks: list[dict[str, Any]],
    validation_failures: list[dict[str, Any]],
    source_root: Path,
    timeout_sec: int,
    elapsed_sec: float,
    limit: int | None,
) -> dict[str, Any]:
    exclusions = list(source_manifest.get("exclusions") or [])
    exclusions.extend(
        {
            "task_id": task.get("task_id"),
            "question_id": task.get("question_id"),
            "difficulty": task.get("difficulty"),
            "tags": task.get("tags") or [],
            "case_count": task.get("case_count"),
            "source_split": task.get("source_split"),
            "estimated_date": task.get("estimated_date"),
            "reason": task.get("reason"),
            "reference_validation": task.get("reference_validation"),
        }
        for task in validation_failures
    )
    return {
        key: value
        for key, value in source_manifest.items()
        if key not in {"task_count", "difficulty_counts", "source_split_counts", "tasks", "exclusions", "exclusion_counts"}
    } | {
        "cleaned_from_data_root": str(source_root),
        "reference_validation": {
            "required_reference_passes_all_cases": True,
            "timeout_sec": timeout_sec,
            "elapsed_sec": elapsed_sec,
            "validated_task_count": len(clean_tasks) + len(validation_failures),
            "reference_failure_count": len(validation_failures),
            "limit": limit,
        },
        "task_count": len(clean_tasks),
        "difficulty_counts": dict(Counter(task["difficulty"] for task in clean_tasks)),
        "source_split_counts": dict(Counter(task["source_split"] for task in clean_tasks)),
        "exclusion_counts": nested_exclusion_counts(exclusions),
        "tasks": clean_tasks,
        "exclusions": exclusions,
    }


def nested_exclusion_counts(exclusions: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = {}
    for row in exclusions:
        key = f"{row.get('source_split')}:{row.get('difficulty')}"
        counts.setdefault(key, Counter())[row.get("reason") or "unknown"] += 1
    return {key: dict(value) for key, value in sorted(counts.items())}


if __name__ == "__main__":
    raise SystemExit(main())
