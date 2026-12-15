#!/usr/bin/env python3
"""Download the pinned source and restore the paper's exact dataset membership."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from publication_bundle import BUNDLE, digest, restore_records, safe_path, verify
from leetcode_eprocess.dataset import write_problem_from_row


def check_files(data_root: Path) -> None:
    expected = json.loads((BUNDLE / "dataset_files.sha256.json").read_text())
    bad = [name for name, checksum in expected.items()
           if not safe_path(data_root, name).is_file() or digest(safe_path(data_root, name)) != checksum]
    inventory = json.loads((BUNDLE / "inventory.json").read_text())
    manifest = data_root / "manifest.json"
    if not manifest.is_file() or digest(manifest) != inventory["dataset_manifest_sha256"]:
        bad.append("manifest.json")
    if bad:
        raise ValueError(f"Dataset differs from the frozen paper ({len(bad)} files): {bad[:10]}")
    print(f"Verified {len(expected)} dataset files and the frozen manifest.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data_all_splits_clean")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    verify()
    data_root = args.data_root.expanduser().resolve()
    if args.verify_only:
        check_files(data_root)
        return
    from datasets import load_dataset

    inventory = json.loads((BUNDLE / "inventory.json").read_text())
    restore_records(BUNDLE / "dataset_metadata.jsonl.gz", data_root)
    manifest = json.loads((data_root / "manifest.json").read_text())
    wanted = {row["task_id"]: row["source_split"] for row in manifest["tasks"]}
    hashes = json.loads((BUNDLE / "dataset_files.sha256.json").read_text())
    seen = set()
    for split in ("train", "test"):
        for row in load_dataset(inventory["dataset_source"], revision=inventory["dataset_revision"], split=split):
            task_id = str(row["task_id"])
            if wanted.get(task_id) != split:
                continue
            paths = [data_root / sub / f"{task_id}{ext}" for sub, ext in
                     (("problems", ".json"), ("cases", ".jsonl"), ("reference_solutions", ".py"))]
            for path in paths:
                key = path.relative_to(data_root).as_posix()
                if path.exists() and digest(path) != hashes[key]:
                    raise ValueError(f"Refusing to overwrite modified dataset file: {path}")
            write_problem_from_row(dict(row), source_split=split, data_root=data_root)
            seen.add(task_id)
    if set(wanted) != seen:
        raise ValueError(f"Pinned source is missing tasks: {sorted(set(wanted) - seen)}")
    check_files(data_root)


if __name__ == "__main__":
    main()
