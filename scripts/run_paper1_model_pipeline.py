#!/usr/bin/env python3
"""Run and resume the complete Paper 1 pipeline for one OpenAI model.

The launcher is intentionally restartable. It records stage state atomically,
uses the experiment runner's task/API-response checkpoints, freezes only fully
completed generation runs, and then invokes the checkpointed exhaustive stage.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from leetcode_eprocess.jsonio import read_json, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run/resume Paper 1 generation, freezing, and exhaustive evaluation."
    )
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--slug", default="gpt56_luna_low")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--pilot-limit", type=int, default=3)
    parser.add_argument("--max-stage-restarts", type=int, default=8)
    parser.add_argument("--restart-delay-sec", type=float, default=15.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--skip-reference-smoke", action="store_true")
    parser.add_argument("--skip-paid-pilot", action="store_true")
    parser.add_argument(
        "--generation-only",
        action="store_true",
        help="Stop after the complete Medium and Hard generation runs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.pilot_limit < 1:
        raise SystemExit("--pilot-limit must be at least 1")
    if args.max_stage_restarts < 0:
        raise SystemExit("--max-stage-restarts cannot be negative")
    if args.restart_delay_sec < 0:
        raise SystemExit("--restart-delay-sec cannot be negative")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    config_path = REPO_ROOT / "configs" / f"paper1_{args.slug}.yaml"
    frozen_config_path = REPO_ROOT / "configs" / f"paper1_{args.slug}_paired_exhaustive.yaml"
    state_path = REPO_ROOT / "outputs" / "runs" / f"paper1_{args.slug}_pipeline_state.json"
    state = load_or_initialize_state(state_path, args)

    ensure_generation_config(config_path, args, state, state_path)
    config = load_yaml(config_path)
    validate_generation_config(config, args)
    data_root = resolve_config_path(config_path, config["paths"]["data_root"])
    manifest = read_json(data_root / "manifest.json")

    if not args.skip_reference_smoke:
        run_generation_stage(
            stage="reference_smoke",
            config_path=config_path,
            run_label=f"paper1_{args.slug}_reference_smoke",
            expected_task_ids=select_tasks(manifest, "Hard")[:3],
            extra_args=["--provider", "reference", "--difficulty", "Hard", "--limit", "3"],
            state=state,
            state_path=state_path,
            args=args,
        )

    if not args.skip_paid_pilot:
        run_generation_stage(
            stage="paid_pilot",
            config_path=config_path,
            run_label=f"paper1_{args.slug}_pilot",
            expected_task_ids=select_tasks(manifest, "Hard")[: args.pilot_limit],
            extra_args=["--difficulty", "Hard", "--limit", str(args.pilot_limit)],
            state=state,
            state_path=state_path,
            args=args,
        )

    for difficulty in ("Medium", "Hard"):
        run_generation_stage(
            stage=f"full_{difficulty.lower()}",
            config_path=config_path,
            run_label=f"final_{args.slug}_{difficulty.lower()}_all_clean",
            expected_task_ids=select_tasks(manifest, difficulty),
            extra_args=["--difficulty", difficulty],
            state=state,
            state_path=state_path,
            args=args,
        )

    if args.generation_only:
        mark_stage(state, state_path, "pipeline", "generation_complete")
        print("Generation is complete; --generation-only requested, so stopping before freeze.", flush=True)
        return 0

    run_freeze_stage(config_path, frozen_config_path, state, state_path, args)
    run_exhaustive_stage(frozen_config_path, state, state_path, args)
    mark_stage(state, state_path, "pipeline", "complete")
    print(f"Pipeline complete. State: {state_path.relative_to(REPO_ROOT)}", flush=True)
    return 0


def load_or_initialize_state(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    identity = {
        "model": args.model,
        "slug": args.slug,
        "reasoning_effort": args.reasoning_effort,
    }
    if path.exists():
        state = read_json(path)
        if state.get("identity") != identity:
            raise SystemExit(
                f"Pipeline identity differs from the existing state file: {path}. "
                "Use the same model/slug/effort or a new slug."
            )
        return state
    state = {"identity": identity, "stages": {}}
    write_json(path, state)
    return state


def ensure_generation_config(
    config_path: Path,
    args: argparse.Namespace,
    state: dict[str, Any],
    state_path: Path,
) -> None:
    if config_path.exists():
        mark_stage(state, state_path, "config", "reused")
        return
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "prepare_paper1_model_configs.py"),
        "init",
        "--model",
        args.model,
        "--slug",
        args.slug,
        "--reasoning-effort",
        args.reasoning_effort,
        "--max-retries",
        "5",
        "--retry-initial-delay-sec",
        "2",
        "--retry-backoff",
        "2",
    ]
    run_checked(command)
    mark_stage(state, state_path, "config", "complete")


def validate_generation_config(config: dict[str, Any], args: argparse.Namespace) -> None:
    observed = (config["llm"]["model"], config["llm"].get("reasoning_effort"))
    expected = (args.model, args.reasoning_effort)
    if observed != expected:
        raise SystemExit(f"Generation config model/effort mismatch: {observed!r} != {expected!r}")


def run_generation_stage(
    *,
    stage: str,
    config_path: Path,
    run_label: str,
    expected_task_ids: list[str],
    extra_args: list[str],
    state: dict[str, Any],
    state_path: Path,
    args: argparse.Namespace,
) -> None:
    config = load_yaml(config_path)
    run_root = resolve_config_path(config_path, config["paths"]["runs_root"]) / run_label
    summary_path = run_root / "procedure_summary.json"
    completion = generation_completion(summary_path, expected_task_ids)
    if completion["complete"]:
        mark_stage(state, state_path, stage, "complete", **completion)
        print(f"[{stage}] already complete; reusing {run_root.relative_to(REPO_ROOT)}", flush=True)
        return

    for restart in range(args.max_stage_restarts + 1):
        command = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_experiment_arms.py"),
            "--config",
            str(config_path),
            *extra_args,
            "--run-label",
            run_label,
            "--stop-on-error",
        ]
        if run_root.exists():
            command.append("--resume")
        mark_stage(
            state,
            state_path,
            stage,
            "running",
            restart=restart,
            run_root=str(run_root.relative_to(REPO_ROOT)),
            **completion,
        )
        return_code = run_command(command)
        completion = generation_completion(summary_path, expected_task_ids)
        if completion["complete"]:
            mark_stage(state, state_path, stage, "complete", **completion)
            return
        mark_stage(
            state,
            state_path,
            stage,
            "retry_pending",
            restart=restart,
            return_code=return_code,
            **completion,
        )
        if restart >= args.max_stage_restarts:
            raise SystemExit(
                f"[{stage}] remains incomplete after {restart + 1} invocation(s); "
                f"rerun this same pipeline command after resolving the reported error."
            )
        print(
            f"[{stage}] incomplete ({completion['completed_tasks']}/{completion['expected_tasks']}); "
            f"retrying in {args.restart_delay_sec:g}s",
            flush=True,
        )
        time.sleep(args.restart_delay_sec)


def generation_completion(summary_path: Path, expected_task_ids: list[str]) -> dict[str, Any]:
    expected = set(expected_task_ids)
    if not summary_path.exists():
        return {"complete": False, "completed_tasks": 0, "expected_tasks": len(expected), "errors": 0}
    try:
        summary = read_json(summary_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return {"complete": False, "completed_tasks": 0, "expected_tasks": len(expected), "errors": 0}
    declared = set(summary.get("task_ids") or [])
    if declared != expected:
        raise SystemExit(
            f"Existing run has a different task set: {summary_path}. "
            "Use the original filters/run label or a new slug."
        )
    tasks = {row.get("task_id"): row for row in summary.get("tasks") or []}
    completed = sum(task_id in tasks and tasks[task_id].get("status") != "error" for task_id in expected)
    errors = sum(task_id in tasks and tasks[task_id].get("status") == "error" for task_id in expected)
    return {
        "complete": completed == len(expected),
        "completed_tasks": completed,
        "expected_tasks": len(expected),
        "errors": errors,
    }


def run_freeze_stage(
    generation_config: Path,
    frozen_config: Path,
    state: dict[str, Any],
    state_path: Path,
    args: argparse.Namespace,
) -> None:
    if frozen_config.exists():
        mark_stage(state, state_path, "freeze", "complete", reused=True)
        return
    mark_stage(state, state_path, "freeze", "running")
    run_checked(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_paper1_model_configs.py"),
            "freeze",
            "--slug",
            args.slug,
            "--generation-config",
            str(generation_config),
            "--workers",
            str(args.workers),
        ]
    )
    mark_stage(state, state_path, "freeze", "complete")


def run_exhaustive_stage(
    frozen_config: Path,
    state: dict[str, Any],
    state_path: Path,
    args: argparse.Namespace,
) -> None:
    config = load_yaml(frozen_config)
    output_root = resolve_config_path(frozen_config, config["paper1"]["output_run"])
    summary_path = output_root / "run_summary.json"
    if summary_path.exists():
        mark_stage(state, state_path, "exhaustive", "complete", reused=True)
        return
    mark_stage(state, state_path, "exhaustive", "running")
    run_checked(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_paired_exhaustive_benchmark.py"),
            "--config",
            str(frozen_config),
            "--workers",
            str(args.workers),
        ]
    )
    if not summary_path.exists():
        raise SystemExit(f"Exhaustive command finished without {summary_path}")
    mark_stage(state, state_path, "exhaustive", "complete")


def mark_stage(
    state: dict[str, Any],
    state_path: Path,
    stage: str,
    status: str,
    **details: Any,
) -> None:
    state.setdefault("stages", {})[stage] = {"status": status, **details}
    write_json(state_path, state)


def run_checked(command: list[str]) -> None:
    return_code = run_command(command)
    if return_code != 0:
        raise SystemExit(f"Command failed with exit code {return_code}: {display_command(command)}")


def run_command(command: list[str]) -> int:
    env = os.environ.copy()
    source_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = source_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print(f"\n$ {display_command(command)}", flush=True)
    try:
        return subprocess.run(command, cwd=REPO_ROOT, env=env, check=False).returncode
    except KeyboardInterrupt:
        print("Interrupted. Rerun the identical command to continue from checkpoints.", flush=True)
        raise


def display_command(command: list[str]) -> str:
    return " ".join(json.dumps(part) if any(char.isspace() for char in part) else part for part in command)


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"Expected YAML mapping: {path}")
    return value


def resolve_config_path(config_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (config_path.parent.parent / path).resolve()


def select_tasks(manifest: dict[str, Any], difficulty: str) -> list[str]:
    return [row["task_id"] for row in manifest["tasks"] if row.get("difficulty") == difficulty]


if __name__ == "__main__":
    raise SystemExit(main())
