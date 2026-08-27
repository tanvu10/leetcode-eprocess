from __future__ import annotations
import ast, json, random
from pathlib import Path
from typing import Any, Iterable
from .jsonio import read_json, read_jsonl, write_json
from .types import ProblemSpec, TestCase

HELPER_TOKENS = ("list_node", "tree_node", "is_same_tree", "is_same_list", "Node(", "NestedInteger")

def extract_assertions(test_source: str) -> list[str]:
    module = ast.parse(test_source)
    funcs = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "check"]
    if not funcs:
        raise ValueError("test source does not define check(candidate)")
    assertions = []
    for stmt in funcs[0].body:
        if isinstance(stmt, ast.Assert):
            segment = ast.get_source_segment(test_source, stmt)
            if segment:
                assertions.append(" ".join(segment.strip().split()))
    if not assertions:
        raise ValueError("test source did not contain top-level assert statements")
    return assertions

def is_simple_single_function_row(row: dict[str, Any], *, min_cases: int, exclude_helper_structures: bool) -> tuple[bool, str, int]:
    if not str(row.get("entry_point", "")).startswith("Solution()."):
        return False, "entry_point_not_solution_method", 0
    test_source = str(row.get("test") or "")
    if exclude_helper_structures and any(token in test_source for token in HELPER_TOKENS):
        return False, "helper_structure_case", 0
    try:
        assertions = extract_assertions(test_source)
    except Exception as exc:
        return False, f"parse_error:{type(exc).__name__}", 0
    if len(assertions) < min_cases:
        return False, "too_few_cases", len(assertions)
    return True, "ok", len(assertions)

def write_problem_from_row(row: dict[str, Any], *, source_split: str, data_root: Path) -> dict[str, Any]:
    task_id = str(row["task_id"])
    assertions = extract_assertions(str(row["test"]))
    for sub in ["problems", "cases", "reference_solutions"]:
        (data_root / sub).mkdir(parents=True, exist_ok=True)
    ref_path = data_root / "reference_solutions" / f"{task_id}.py"
    ref_path.write_text(str(row.get("completion") or "").rstrip() + "\n", encoding="utf-8")
    cases_path = data_root / "cases" / f"{task_id}.jsonl"
    with cases_path.open("w", encoding="utf-8") as f:
        for index, assertion in enumerate(assertions, start=1):
            f.write(json.dumps({"task_id": task_id, "case_id": f"case_{index:04d}", "assertion": assertion, "metadata": {"source_index": index - 1}}, sort_keys=True) + "\n")
    problem = {
        "task_id": task_id,
        "question_id": int(row["question_id"]),
        "difficulty": str(row["difficulty"]),
        "tags": list(row.get("tags") or []),
        "problem_description": str(row.get("problem_description") or ""),
        "starter_code": str(row.get("starter_code") or ""),
        "entry_point": str(row.get("entry_point") or ""),
        "estimated_date": str(row.get("estimated_date")) if row.get("estimated_date") is not None else None,
        "source_split": source_split,
        "reference_solution_path": str(ref_path.relative_to(data_root)),
        "cases_path": str(cases_path.relative_to(data_root)),
        "case_count": len(assertions),
        "metadata": {"hf_dataset": "newfacade/LeetCodeDataset", "license": "apache-2.0"},
    }
    write_json(data_root / "problems" / f"{task_id}.json", problem)
    return problem

def load_manifest(data_root: str | Path) -> dict[str, Any]:
    return read_json(Path(data_root) / "manifest.json")

def load_problem(data_root: str | Path, task_id: str) -> ProblemSpec:
    data_root = Path(data_root)
    p = read_json(data_root / "problems" / f"{task_id}.json")
    return ProblemSpec(p["task_id"], int(p["question_id"]), p["difficulty"], list(p.get("tags") or []), p.get("problem_description") or "", p.get("starter_code") or "", p["entry_point"], p.get("estimated_date"), p.get("source_split"), data_root / p["reference_solution_path"], data_root / p["cases_path"], p.get("metadata") or {})

def load_cases(data_root: str | Path, task_id: str) -> list[TestCase]:
    data_root = Path(data_root)
    problem = read_json(data_root / "problems" / f"{task_id}.json")
    return [TestCase(row["task_id"], row["case_id"], row["assertion"], row.get("metadata") or {}) for row in read_jsonl(data_root / problem["cases_path"])]

def list_task_ids(data_root: str | Path, *, difficulty: str | None = None) -> list[str]:
    tasks = load_manifest(data_root)["tasks"]
    if difficulty:
        tasks = [t for t in tasks if t["difficulty"].lower() == difficulty.lower()]
    return [t["task_id"] for t in tasks]

def ensure_case_split(data_root: str | Path, task_id: str, *, seed: int, search_fraction: float, overwrite: bool = False) -> Path:
    data_root = Path(data_root)
    split_path = data_root / "case_splits" / f"{task_id}.json"
    if split_path.exists() and not overwrite:
        return split_path
    cases = load_cases(data_root, task_id)
    indices = list(range(len(cases)))
    rng = random.Random(f"{seed}:{task_id}")
    rng.shuffle(indices)
    n_search = max(1, min(len(cases) - 1, round(len(cases) * search_fraction)))
    payload = {"task_id": task_id, "seed": seed, "search_fraction": search_fraction, "total_cases": len(cases), "search_indices": sorted(indices[:n_search]), "certification_indices": sorted(indices[n_search:])}
    write_json(split_path, payload)
    return split_path

def load_case_split(data_root: str | Path, task_id: str) -> dict[str, Any]:
    return read_json(Path(data_root) / "case_splits" / f"{task_id}.json")

def subset_cases(cases: list[TestCase], indices: Iterable[int]) -> list[TestCase]:
    return [cases[i] for i in indices]

