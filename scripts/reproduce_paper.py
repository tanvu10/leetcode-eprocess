#!/usr/bin/env python3
"""Reproduce paper figures, optionally rerunning the bootstrap or simulation."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from publication_bundle import ROOT, SLUGS, materialize


def run(script: str, *args: str) -> None:
    env = os.environ.copy()
    cache = ROOT / "outputs/tmp/matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(cache))
    env.setdefault("XDG_CACHE_HOME", str(ROOT / "outputs/tmp"))
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    command = [sys.executable, str(ROOT / "scripts" / script), *args]
    print("Running", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Recompute all four 2,000-path bootstraps")
    parser.add_argument("--simulation", action="store_true", help="Recompute the 50,000-path synthetic study")
    args = parser.parse_args()
    materialize(list(SLUGS), candidates=False, outcomes=False)
    report = Path("docs/analysis/paper1_benchmark_empirical_report")
    if args.simulation:
        run("simulate_certification.py", "--config", "configs/paper1_gpt5_nano_pilot.yaml",
            "--trials", "50000", "--seed", "20260712", "--max-batches", "3",
            "--p-grid", "0,.01,.02,.05,.1,.15,.2,.25,.3,.35,.4",
            "--json", "outputs/paper1_synthetic_50k.json", "--csv", "outputs/paper1_synthetic_50k.csv")
    if args.bootstrap:
        for slug, key, label in zip(SLUGS,
                                  ("gpt5_nano", "luna_low", "luna_medium", "luna_high"),
                                  ("GPT-5 nano", "Luna low", "Luna medium", "Luna high")):
            run("replay_paper1_certification.py", "--run-root", f"outputs/runs/paper1_{slug}_paired_exhaustive_v1",
                "--output-dir", str(report / "replay" / key), "--condition-label", label,
                "--output-prefix", key, "--replays", "2000", "--seed", "20261019", "--chunk-size", "64")
    for stem in ("luna_medium_all_method_replay_curves", "luna_medium_all_method_replay_frontier"):
        for extension in ("pdf", "png"):
            name = f"{stem}.{extension}"
            shutil.copyfile(ROOT / report / "replay/luna_medium" / name, ROOT / report / "figures" / name)
    run("plot_paper1_model_comparison.py", "--output-dir", str(report / "figures"))
    run("plot_paper1_all_model_replays.py")
    run("plot_paper1_audit_failure.py")
    run("plot_paper1_statistical_figures.py")
    run("plot_paper1.py", "--simulation-json", "outputs/paper1_synthetic_50k.json",
        "--publication-names", "--output-dir", "docs/analysis/paper1/figures")
    print("Reproduced figures. Inspect Git diff before replacing frozen publication artifacts.")


if __name__ == "__main__":
    main()
