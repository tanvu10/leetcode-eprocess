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
            assertions.append(" ".join(ast.unparse(stmt).strip().split()))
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

def ensure_case_split(
    data_root: str | Path,
    task_id: str,
    *,
    seed: int,
    search_fraction: float,
    certification_fraction: float,
    overwrite: bool = False,
) -> Path:
    data_root = Path(data_root)
    split_path = data_root / "case_splits" / f"{task_id}.json"
    if split_path.exists() and not overwrite:
        existing = read_json(split_path)
        if _case_split_matches(existing, seed=seed, search_fraction=search_fraction, certification_fraction=certification_fraction):
            return split_path
    cases = load_cases(data_root, task_id)
    indices = list(range(len(cases)))
    rng = random.Random(f"{seed}:{task_id}")
    rng.shuffle(indices)
    n_search, n_certification, n_audit = _split_counts(len(cases), search_fraction, certification_fraction)
    search_end = n_search
    certification_end = n_search + n_certification
    payload = {
        "task_id": task_id,
        "split_version": 2,
        "seed": seed,
        "search_fraction": search_fraction,
        "certification_fraction": certification_fraction,
        "audit_fraction": 1.0 - search_fraction - certification_fraction,
        "total_cases": len(cases),
        "search_indices": sorted(indices[:search_end]),
        "certification_indices": sorted(indices[search_end:certification_end]),
        "audit_indices": sorted(indices[certification_end:certification_end + n_audit]),
    }
    write_json(split_path, payload)
    return split_path

def load_case_split(data_root: str | Path, task_id: str) -> dict[str, Any]:
    split = read_json(Path(data_root) / "case_splits" / f"{task_id}.json")
    validate_case_split(split)
    return split

def validate_case_split(split: dict[str, Any]) -> None:
    required = ["search_indices", "certification_indices", "audit_indices"]
    missing = [key for key in required if key not in split]
    if missing:
        raise ValueError(f"case split missing required fields: {', '.join(missing)}")
    pools = {key: list(split[key]) for key in required}
    all_indices = [index for values in pools.values() for index in values]
    if len(all_indices) != len(set(all_indices)):
        raise ValueError("case split pools overlap")
    total_cases = int(split["total_cases"])
    expected = set(range(total_cases))
    if set(all_indices) != expected:
        raise ValueError("case split pools must cover every case exactly once")
    if any(not values for values in pools.values()):
        raise ValueError("case split pools must all be non-empty")

def subset_cases(cases: list[TestCase], indices: Iterable[int]) -> list[TestCase]:
    return [cases[i] for i in indices]

def _case_split_matches(
    split: dict[str, Any],
    *,
    seed: int,
    search_fraction: float,
    certification_fraction: float,
) -> bool:
    try:
        validate_case_split(split)
        split_seed = int(split.get("seed"))
        split_search_fraction = float(split.get("search_fraction"))
        split_certification_fraction = float(split.get("certification_fraction"))
    except Exception:
        return False
    return (
        split_seed == seed
        and split_search_fraction == float(search_fraction)
        and split_certification_fraction == float(certification_fraction)
    )

def _split_counts(total_cases: int, search_fraction: float, certification_fraction: float) -> tuple[int, int, int]:
    if total_cases < 3:
        raise ValueError("Need at least 3 cases for search/certification/audit split")
    if not 0 < search_fraction < 1:
        raise ValueError("search_fraction must be in (0, 1)")
    if not 0 < certification_fraction < 1:
        raise ValueError("certification_fraction must be in (0, 1)")
    if search_fraction + certification_fraction >= 1:
        raise ValueError("search_fraction + certification_fraction must be less than 1")
    n_search = max(1, round(total_cases * search_fraction))
    n_certification = max(1, round(total_cases * certification_fraction))
    while n_search + n_certification > total_cases - 1:
        if n_search >= n_certification and n_search > 1:
            n_search -= 1
        elif n_certification > 1:
            n_certification -= 1
        else:
            break
    n_audit = total_cases - n_search - n_certification
    if n_audit < 1:
        raise ValueError("split fractions did not leave any audit cases")
    return n_search, n_certification, n_audit
