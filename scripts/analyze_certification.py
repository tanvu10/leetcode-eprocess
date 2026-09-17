#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leetcode_eprocess.certification import analyze_certification_file
from leetcode_eprocess.config import load_config
from leetcode_eprocess.jsonio import write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a stored binary certification path offline.")
    parser.add_argument("outcomes", help="Path to certification/outcomes.jsonl")
    parser.add_argument("--config", default="configs/gpt5_nano_all_splits_clean.yaml")
    parser.add_argument("--q0", type=float)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--q1-grid", help="Comma-separated q1 values overriding the config")
    parser.add_argument("--weights", help="Comma-separated mixture weights overriding the config")
    parser.add_argument("--output-dir", help="Optional directory for summary and draw-level JSONL outputs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    evalues = cfg["evalues"]
    q1_grid = _float_list(args.q1_grid) if args.q1_grid else list(evalues["q1_grid"])
    weights = _float_list(args.weights) if args.weights else list(evalues["mixture_weights"])
    result = analyze_certification_file(
        args.outcomes,
        q0=args.q0 if args.q0 is not None else float(evalues["q0"]),
        alpha=args.alpha if args.alpha is not None else float(evalues["alpha"]),
        q1_grid=q1_grid,
        mixture_weights=weights,
        initial_capital=float(evalues["initial_capital"]),
    )
    summary = {key: value for key, value in result.items() if key != "paths"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
        write_json(output_dir / "summary.json", summary)
        write_jsonl(output_dir / "paths.jsonl", result["paths"])
    return 0


def _float_list(raw: str) -> list[float]:
    values = [float(value) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("list override must contain at least one number")
    return values


if __name__ == "__main__":
    raise SystemExit(main())
