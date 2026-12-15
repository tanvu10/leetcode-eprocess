#!/usr/bin/env python3
"""Export and verify the frozen paper evidence; materialize it without API calls.

Archives contain path/text records, never executable archive members. Dataset
assertions, descriptions and reference solutions are downloaded separately.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results" / "paper1"
SLUGS = ("gpt5_nano", "gpt56_luna_low", "gpt56_luna_medium", "gpt56_luna_high")
DATASET_REVISION = "215604aeed660029df7de2fea5a4d7b6ed476a08"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def safe_path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes destination: {value}")
    return path


def write_records(path: Path, files: list[Path], relative_to: Path) -> None:
    # Fixed gzip timestamp and blank original filename make exports repeatable.
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
        for source in sorted(set(files)):
            record = {"path": source.relative_to(relative_to).as_posix(),
                      "text": source.read_bytes().decode("utf-8")}
            out.write((json.dumps(record, sort_keys=True) + "\n").encode())


def restore_records(archive: Path, root: Path) -> None:
    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            path = safe_path(root, record["path"])
            content = record["text"].encode("utf-8")
            if path.exists():
                if path.read_bytes() != content:
                    raise ValueError(f"Refusing to overwrite different local evidence: {path}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


def export() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from leetcode_eprocess.config import load_config
    from leetcode_eprocess.paired_benchmark import discover_frozen_candidates, validate_frozen_protocol

    if (BUNDLE / "SHA256SUMS").exists():
        raise SystemExit("Bundle already frozen; export into a new checkout to replace it deliberately.")
    BUNDLE.mkdir(parents=True, exist_ok=True)
    data_root = ROOT / "data_all_splits_clean"
    metadata = [data_root / "manifest.json", data_root / "reference_validation_failures.json"]
    metadata += sorted((data_root / "case_splits").glob("*.json"))
    write_records(BUNDLE / "dataset_metadata.jsonl.gz", metadata, data_root)
    hashes = {p.relative_to(data_root).as_posix(): digest(p)
              for sub in ("problems", "cases", "reference_solutions", "case_splits")
              for p in sorted((data_root / sub).iterdir()) if p.is_file()}
    (BUNDLE / "dataset_files.sha256.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    inventory = {"schema_version": 1, "dataset_source": "newfacade/LeetCodeDataset",
                 "dataset_revision": DATASET_REVISION,
                 "dataset_manifest_sha256": digest(data_root / "manifest.json"), "conditions": {}}
    for slug in SLUGS:
        print(f"Exporting {slug}", flush=True)
        config = load_config(ROOT / "configs" / f"paper1_{slug}_paired_exhaustive.yaml")
        sources = [ROOT / p for p in config["paper1"]["source_runs"]]
        validate_frozen_protocol(config, sources)
        candidates, _ = discover_frozen_candidates(source_roots=sources, data_root=data_root)
        run = ROOT / "outputs" / "runs" / f"paper1_{slug}_paired_exhaustive_v1"
        dest = BUNDLE / slug
        dest.mkdir(exist_ok=True)
        # Only completed final result tables, protocols and diagnostics, no pilots.
        top = sorted(p for p in run.iterdir() if p.is_file() and p.suffix in {".csv", ".json", ".jsonl", ".md"})
        for p in top:
            if p.suffix == ".jsonl":
                write_records(dest / (p.name + ".gz"), [p], run)
            else:
                shutil.copyfile(p, dest / p.name)
        source_files = []
        for source in sources:
            source_files += [source / "procedure_summary.json", source / "config_snapshot.json"]
            summary = json.loads((source / "procedure_summary.json").read_text())
            for task in summary["tasks"]:
                task_root = source / f"task_{task['task_id']}"
                for name in ("one_shot/final_summary.json", "one_shot/audit.jsonl",
                             "repair_search/final_summary.json", "repair_eprocess/final_summary.json",
                             "repair_eprocess/audit.jsonl"):
                    p = task_root / name
                    if p.is_file():
                        source_files.append(p)
        source_files += [c.code_path for c in candidates]
        write_records(dest / "source_candidates.jsonl.gz", source_files, ROOT / "outputs" / "runs")
        write_records(dest / "exhaustive.jsonl.gz", list((run / "exhaustive").rglob("*.json")), run)
        with (run / "candidate_results.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        candidate_hashes = {(c.task_id, c.candidate_version): c.code_sha256 for c in candidates}
        for row in rows:
            key = (row["task_id"], row["candidate_version"])
            if candidate_hashes.get(key) != row["code_sha256"]:
                raise ValueError(f"Selected program differs from published results: {slug}/{key}")
        inventory["conditions"][slug] = {
            "run_name": run.name, "source_runs": [p.name for p in sources],
            "one_shot": sum(r["candidate_version"] == "one_shot" for r in rows),
            "repaired": sum(r["candidate_version"] == "repaired" for r in rows),
            "source_candidates_including_excluded_task": len(candidates),
        }
    for name in ("paper1_synthetic_50k.json", "paper1_synthetic_50k.csv"):
        shutil.copyfile(ROOT / "outputs" / name, BUNDLE / name)
    (BUNDLE / "inventory.json").write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    # Include published replay data in the same integrity check.
    replay = ROOT / "docs/analysis/paper1_benchmark_empirical_report/replay"
    protected = [p for p in BUNDLE.rglob("*") if p.is_file() and p.name not in {"SHA256SUMS", "README.md"}]
    protected += [p for slug in ("gpt5_nano", "luna_low", "luna_medium", "luna_high")
                  for p in (replay / slug).iterdir() if p.suffix in {".csv", ".json"}]
    protected += [replay / "all_models_replay_summary.csv", replay / "pooled_mixture_oracle_agreement_binned.csv"]
    (BUNDLE / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in sorted(protected)))


def verify(*, root: Path = ROOT) -> None:
    count = 0
    for line in (root / "results/paper1/SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = safe_path(root, name)
        if digest(path) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
        count += 1
    print(f"Verified {count} publication files.")


def materialize(slugs: list[str], *, candidates: bool, outcomes: bool) -> None:
    verify()
    for slug in slugs:
        source = BUNDLE / slug
        run = ROOT / "outputs/runs" / f"paper1_{slug}_paired_exhaustive_v1"
        run.mkdir(parents=True, exist_ok=True)
        for p in source.iterdir():
            if p.suffix in {".csv", ".json", ".md"}:
                target = run / p.name
                if target.exists() and target.read_bytes() != p.read_bytes():
                    raise ValueError(f"Different local result exists: {target}")
                if not target.exists():
                    shutil.copyfile(p, target)
        for p in source.glob("*.jsonl.gz"):
            if p.name == "source_candidates.jsonl.gz":
                if candidates:
                    restore_records(p, ROOT / "outputs/runs")
            elif p.name == "exhaustive.jsonl.gz":
                if outcomes:
                    restore_records(p, run)
            else:
                restore_records(p, run)
    for p in BUNDLE.glob("paper1_synthetic_50k.*"):
        target = ROOT / "outputs" / p.name
        if target.exists() and target.read_bytes() != p.read_bytes():
            raise ValueError(f"Different local simulation exists: {target}")
        if not target.exists():
            shutil.copyfile(p, target)
    print("Materialized publication evidence under outputs/.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "verify", "materialize"))
    parser.add_argument("--condition", choices=SLUGS, action="append")
    parser.add_argument("--with-candidates", action="store_true")
    parser.add_argument("--with-outcomes", action="store_true")
    args = parser.parse_args()
    if args.action == "export":
        export()
    elif args.action == "verify":
        verify()
    else:
        materialize(args.condition or list(SLUGS), candidates=args.with_candidates, outcomes=args.with_outcomes)


if __name__ == "__main__":
    main()
