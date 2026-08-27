#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leetcode_eprocess.prompting import compact_problem_text, sanitize_prompt_text


WATCH_WORDS = [
    "road", "roads", "city", "cities", "damage", "kill", "kills", "attack",
    "attacks", "enemy", "enemies", "dead", "pawns", "piston", "pistons",
    "car", "engine", "spam", "message", "messages", "robber", "money",
    "profit", "locked", "unlock", "break", "delete", "remove", "removing",
    "project", "performer", "performers", "jury", "award", "band", "stage",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit prompt-sensitive words in selected benchmark tasks.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--difficulty", choices=["Medium", "Hard"])
    args = parser.parse_args()

    root = Path(args.data_root).expanduser().resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = manifest["tasks"]
    if args.difficulty:
        rows = [row for row in rows if row["difficulty"] == args.difficulty]

    for task in rows:
        problem = json.loads((root / "problems" / f"{task['task_id']}.json").read_text(encoding="utf-8"))
        original = task["task_id"] + "\n" + problem.get("problem_description", "")
        sanitized = sanitize_prompt_text(task["task_id"]) + "\n" + compact_problem_text(sanitize_prompt_text(problem.get("problem_description", "")))
        before = find_words(original)
        after = find_words(sanitized)
        if before or after:
            print(f"{task['difficulty']} {task['task_id']}")
            print(f"  before: {', '.join(before) if before else '-'}")
            print(f"  after:  {', '.join(after) if after else '-'}")
    return 0


def find_words(text: str) -> list[str]:
    found = []
    lowered = text.lower()
    for word in WATCH_WORDS:
        if re.search(r"\b" + re.escape(word) + r"\b", lowered):
            found.append(word)
    return found


if __name__ == "__main__":
    raise SystemExit(main())
