#!/usr/bin/env python3
"""Copy publishable working files to a new directory without Git history."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess

from publication_bundle import verify

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    verify()
    target = args.destination.expanduser().resolve()
    if target.exists():
        raise SystemExit("Destination must not already exist.")
    if target.is_relative_to(ROOT):
        raise SystemExit("Choose a destination outside this repository.")
    listing = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT)
    names = sorted(set(n for n in listing.split(b"\0") if n))
    ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"], input=b"\0".join(names) + b"\0",
        cwd=ROOT, stdout=subprocess.PIPE, check=False)
    if ignored.returncode not in (0, 1):
        raise SystemExit("Could not check release exclusions.")
    excluded = set(ignored.stdout.split(b"\0"))
    target.mkdir(parents=True)
    count = 0
    for name in names:
        if name in excluded:
            continue
        relative = Path(name.decode())
        source = ROOT / relative
        if source.is_symlink():
            raise SystemExit(f"Review symlink before publication: {relative}")
        if not source.is_file():
            continue
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        count += 1
    verify(root=target)
    print(f"Exported {count} working files to {target}; no .git directory or old history copied.")


if __name__ == "__main__":
    main()
