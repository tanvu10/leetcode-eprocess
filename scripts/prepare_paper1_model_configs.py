#!/usr/bin/env python3
"""Prepare reproducible Paper 1 configs for an additional OpenAI model.

This helper deliberately does not make model API calls or execute candidates.
It has two stages:

1. ``init`` copies the frozen Paper 1 generation settings and changes only
   model-related fields.
2. ``freeze`` hashes two completed source runs and writes the paired exhaustive
   benchmark config that consumes their frozen candidates.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_CONFIG = REPO_ROOT / "configs" / "paper1_gpt5_nano_pilot.yaml"
KNOWN_EXCLUSIONS = [
    {
        "task_id": "number-of-great-partitions",
        "excluded_on": "2026-09-20",
        "reason": (
            "generated pool contains 30 cases outside the declared k <= 1000 domain, "
            "including k = 10000000000, causing an out-of-memory controller exit"
        ),
    }
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create generation and frozen paired-exhaustive configs for another Paper 1 model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser(
        "init",
        help="Create the model-generation config while preserving the frozen statistical protocol.",
    )
    init.add_argument("--model", required=True, help="Exact OpenAI API model ID.")
    init.add_argument("--slug", required=True, help="Filesystem-safe short name used in config and run paths.")
    init.add_argument("--reasoning-effort", default="low")
    init.add_argument("--llm-timeout-sec", type=int, default=180)
    init.add_argument("--max-output-tokens", type=int, default=16_000)
    init.add_argument("--max-retries", type=int, default=5)
    init.add_argument("--retry-initial-delay-sec", type=float, default=2.0)
    init.add_argument("--retry-backoff", type=float, default=2.0)
    init.add_argument("--base-config", default=str(DEFAULT_BASE_CONFIG))
    init.add_argument("--output-config", help="Default: configs/paper1_<slug>.yaml")
    init.add_argument("--force", action="store_true", help="Overwrite an existing generated config.")

    freeze = subparsers.add_parser(
        "freeze",
        help="Hash completed Medium/Hard source runs and create the exhaustive benchmark config.",
    )
    freeze.add_argument("--slug", required=True)
    freeze.add_argument("--generation-config", help="Default: configs/paper1_<slug>.yaml")
    freeze.add_argument("--medium-run", help="Default: outputs/runs/final_<slug>_medium_all_clean")
    freeze.add_argument("--hard-run", help="Default: outputs/runs/final_<slug>_hard_all_clean")
    freeze.add_argument("--output-config", help="Default: configs/paper1_<slug>_paired_exhaustive.yaml")
    freeze.add_argument("--output-run", help="Default: outputs/runs/paper1_<slug>_paired_exhaustive_v1")
    freeze.add_argument("--frozen-on", default=date.today().isoformat())
    freeze.add_argument("--workers", type=int, default=2)
    freeze.add_argument("--memory-limit-mb", type=int, default=1024)
    freeze.add_argument("--force", action="store_true", help="Overwrite an existing generated config.")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    slug = validate_slug(args.slug)
    if args.command == "init":
        return init_generation_config(args, slug)
    return freeze_exhaustive_config(args, slug)


def init_generation_config(args: argparse.Namespace, slug: str) -> int:
    base_path = resolve_path(args.base_config)
    config = read_yaml(base_path)
    data_root = resolve_path(config["paths"]["data_root"])
    manifest_path = data_root / "manifest.json"
    require_file(manifest_path, "dataset manifest")

    base_paper1 = config.get("paper1") or {}
    config["paper1"] = {
        "protocol_stage": "model_comparison_generation",
        "comparison_protocol": "paper1-mixture-v1",
        "prepared_on": date.today().isoformat(),
        "model_slug": slug,
        "prompt_sha256": base_paper1.get("prompt_sha256"),
        "dataset_manifest_sha256": sha256_file(manifest_path),
    }
    config["llm"]["model"] = args.model
    config["llm"]["reasoning_effort"] = args.reasoning_effort
    config["llm"]["timeout_sec"] = args.llm_timeout_sec
    config["llm"]["max_output_tokens"] = args.max_output_tokens
    config["llm"]["max_retries"] = args.max_retries
    config["llm"]["retry_initial_delay_sec"] = args.retry_initial_delay_sec
    config["llm"]["retry_backoff"] = args.retry_backoff

    output_path = resolve_path(args.output_config or f"configs/paper1_{slug}.yaml")
    require_config_directory(output_path)
    write_yaml(output_path, config, force=args.force)
    print(f"Wrote generation config: {relative_display(output_path)}")
    print("Statistical settings were copied unchanged from:", relative_display(base_path))
    print("Next: run the reference smoke, paid pilot, then full Medium and Hard source runs.")
    return 0


def freeze_exhaustive_config(args: argparse.Namespace, slug: str) -> int:
    generation_path = resolve_path(args.generation_config or f"configs/paper1_{slug}.yaml")
    generation = read_yaml(generation_path)
    medium_root = resolve_path(args.medium_run or f"outputs/runs/final_{slug}_medium_all_clean")
    hard_root = resolve_path(args.hard_run or f"outputs/runs/final_{slug}_hard_all_clean")
    source_roots = [medium_root, hard_root]

    expected_model = str(generation["llm"]["model"])
    summary_hashes: list[str] = []
    for source_root in source_roots:
        summary_path = source_root / "procedure_summary.json"
        snapshot_path = source_root / "config_snapshot.json"
        require_file(summary_path, "source procedure summary")
        require_file(snapshot_path, "source config snapshot")
        validate_source_snapshot(
            json.loads(snapshot_path.read_text(encoding="utf-8")),
            generation,
            source_root,
        )
        summary_hashes.append(sha256_file(summary_path))

    data_root = resolve_path(generation["paths"]["data_root"])
    manifest_path = data_root / "manifest.json"
    require_file(manifest_path, "dataset manifest")
    manifest_hash = sha256_file(manifest_path)
    recorded_manifest_hash = str((generation.get("paper1") or {}).get("dataset_manifest_sha256") or "")
    if recorded_manifest_hash and recorded_manifest_hash != manifest_hash:
        raise SystemExit(
            "Dataset manifest changed after generation config preparation: "
            f"expected {recorded_manifest_hash}, observed {manifest_hash}"
        )

    output_run = args.output_run or f"outputs/runs/paper1_{slug}_paired_exhaustive_v1"
    config = copy.deepcopy(generation)
    config["paper1"] = {
        "protocol_stage": "confirmatory_frozen",
        "analysis_version": "paired_exhaustive_v1",
        "frozen_on": args.frozen_on,
        "model_slug": slug,
        "source_runs": [relative_repo_path(path) for path in source_roots],
        "source_procedure_summary_sha256": summary_hashes,
        "dataset_manifest_sha256": manifest_hash,
        "output_run": output_run,
        "candidate_versions": ["one_shot", "repaired"],
        "certification_sequence_seed": f"paper1-{slug}-paired-confirmatory-v1",
        "reuse_identical_candidate_hashes": True,
        "excluded_tasks": copy.deepcopy(KNOWN_EXCLUSIONS),
        # The current evaluator expects this field and writes the diagnostic.
        # It need not be included in the paper report.
        "familywise_analysis": {
            "separate_ebh_by_candidate_version": True,
            "ebh_alpha": float(config["evalues"]["alpha"]),
        },
    }
    config["paths"]["temp_root"] = f"outputs/tmp/paper1_{slug}_paired_exhaustive"
    config["attempt_provider"] = {
        "provider_type": "frozen_candidates",
        "max_attempts": 1,
        "temperature": 0.0,
    }
    config["execution"].update(
        {
            "workers": args.workers,
            "memory_limit_mb": args.memory_limit_mb,
            "backend": "hybrid_namespace_per_case",
            "python_hash_seed": "0",
            "candidate_random_seed": "paper1-paired-candidate-random-v1",
        }
    )
    config["certification"] = {
        "mode": "benchmark",
        "max_draws": 48,
        "deployed_method": "mixture",
    }

    output_path = resolve_path(args.output_config or f"configs/paper1_{slug}_paired_exhaustive.yaml")
    require_config_directory(output_path)
    write_yaml(output_path, config, force=args.force)
    print(f"Wrote frozen exhaustive config: {relative_display(output_path)}")
    print(f"Model: {expected_model}")
    print(f"Medium summary SHA-256: {summary_hashes[0]}")
    print(f"Hard summary SHA-256:   {summary_hashes[1]}")
    print(f"Dataset manifest SHA-256: {manifest_hash}")
    print("Next command:")
    print(
        "  python scripts/run_paired_exhaustive_benchmark.py "
        f"--config {relative_display(output_path)} --workers {args.workers}"
    )
    return 0


def validate_source_snapshot(
    snapshot: dict[str, Any], generation: dict[str, Any], source_root: Path
) -> None:
    comparisons = {
        "llm.model": (snapshot["llm"]["model"], generation["llm"]["model"]),
        "sampling.split_seed": (
            snapshot["sampling"]["split_seed"],
            generation["sampling"]["split_seed"],
        ),
        "sampling.search_fraction": (
            snapshot["sampling"]["search_fraction"],
            generation["sampling"]["search_fraction"],
        ),
        "sampling.certification_fraction": (
            snapshot["sampling"]["certification_fraction"],
            generation["sampling"]["certification_fraction"],
        ),
        "evalues.q0": (snapshot["evalues"]["q0"], generation["evalues"]["q0"]),
        "evalues.alpha": (snapshot["evalues"]["alpha"], generation["evalues"]["alpha"]),
    }
    mismatches = [name for name, values in comparisons.items() if values[0] != values[1]]
    if mismatches:
        raise SystemExit(f"Source run {relative_display(source_root)} mismatches: {', '.join(mismatches)}")


def validate_slug(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
        raise SystemExit("--slug must contain only lowercase letters, digits, underscores, or hyphens")
    return value


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def relative_repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError as exc:
        raise SystemExit(f"Source run must be inside the repository: {path}") from exc


def relative_display(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def require_config_directory(path: Path) -> None:
    expected = (REPO_ROOT / "configs").resolve()
    if path.parent.resolve() != expected:
        raise SystemExit(
            f"Generated configs must be written directly under {expected}; "
            "the repository resolves relative data/output paths from that location"
        )


def read_yaml(path: Path) -> dict[str, Any]:
    require_file(path, "YAML config")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"Expected a YAML mapping: {path}")
    return value


def write_yaml(path: Path, value: dict[str, Any], *, force: bool) -> None:
    if path.exists() and not force:
        raise SystemExit(f"Refusing to overwrite existing config without --force: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise SystemExit(f"Missing {description}: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
