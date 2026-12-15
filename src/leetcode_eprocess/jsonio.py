from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile
from typing import Any

def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path: str | Path, payload: Any) -> None:
    _atomic_write_text(
        Path(path),
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
    )

def append_jsonl(path: str | Path, payload: Any) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")

def write_jsonl(path: str | Path, payloads: list[Any]) -> None:
    _atomic_write_text(
        Path(path),
        "".join(json.dumps(payload, sort_keys=True) + "\n" for payload in payloads),
    )

def read_jsonl(path: str | Path) -> list[Any]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _atomic_write_text(path: Path, text: str) -> None:
    """Replace a text file atomically so an interrupted run keeps the old copy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
