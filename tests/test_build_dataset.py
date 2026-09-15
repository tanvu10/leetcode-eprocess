from argparse import Namespace
import importlib.util
from pathlib import Path


def load_build_dataset_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_dataset.py"
    spec = importlib.util.spec_from_file_location("build_dataset", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def fake_row(task_id, question_id, difficulty, *, case_count=60, entry_point="Solution().f", test_suffix=""):
    assertions = "\n".join(f"    assert candidate({index}) == {index}" for index in range(case_count))
    return {
        "task_id": task_id,
        "question_id": question_id,
        "difficulty": difficulty,
        "tags": ["array"],
        "problem_description": "Return the input.",
        "starter_code": "class Solution:\n    def f(self, x):\n        pass\n",
        "entry_point": entry_point,
        "completion": "class Solution:\n    def f(self, x):\n        return x\n",
        "test": f"def check(candidate):\n{assertions}\n{test_suffix}",
        "estimated_date": "2025-01-01",
    }


def test_all_eligible_uses_test_split_only_and_min_60_by_default(monkeypatch, tmp_path):
    build_dataset = load_build_dataset_module()
    seen_splits = []

    def fake_load_dataset(_name, *, split):
        seen_splits.append(split)
        assert split == "test"
        return [
            fake_row("medium-ok", 1, "Medium", case_count=60),
            fake_row("hard-ok", 2, "Hard", case_count=61),
            fake_row("medium-too-few", 3, "Medium", case_count=59),
            fake_row("hard-helper", 4, "Hard", case_count=60, test_suffix="    x = TreeNode(1)\n"),
            fake_row("hard-not-solution", 5, "Hard", case_count=60, entry_point="f"),
            fake_row("easy-ignored", 6, "Easy", case_count=60),
        ]

    monkeypatch.setattr(build_dataset, "load_dataset", fake_load_dataset)
    args = Namespace(
        data_root=str(tmp_path),
        all_eligible=True,
        all_source_splits=False,
        count_medium=80,
        count_hard=80,
        seed=20260712,
        min_cases=None,
        include_helper_structures=False,
    )

    min_cases = build_dataset.resolved_min_cases(args)
    selected, exclusions, selection = build_dataset.select_all_eligible(args, min_cases=min_cases)
    task_entries = build_dataset.write_selected_tasks(selected, tmp_path)
    manifest = build_dataset.build_manifest(
        args=args,
        min_cases=min_cases,
        task_entries=task_entries,
        exclusions=exclusions,
        selection=selection,
    )

    assert seen_splits == ["test"]
    assert min_cases == 60
    assert selection["mode"] == "all_eligible_test"
    assert not selection["uses_train_fallback"]
    assert [task["task_id"] for task in task_entries] == ["medium-ok", "hard-ok"]
    assert manifest["difficulty_counts"] == {"Medium": 1, "Hard": 1}
    assert manifest["source_split_counts"] == {"test": 2}
    assert {row["reason"] for row in manifest["exclusions"]} == {
        "too_few_cases",
        "helper_structure_case",
        "entry_point_not_solution_method",
    }
    assert all(task["source_split"] == "test" for task in manifest["tasks"])


def test_sampled_mode_keeps_legacy_min_20_default_and_records_unsampled(monkeypatch):
    build_dataset = load_build_dataset_module()

    def fake_load_dataset(_name, *, split):
        assert split == "test"
        return [
            fake_row("medium-a", 1, "Medium", case_count=20),
            fake_row("medium-b", 2, "Medium", case_count=20),
            fake_row("hard-a", 3, "Hard", case_count=20),
            fake_row("hard-b", 4, "Hard", case_count=20),
        ]

    monkeypatch.setattr(build_dataset, "load_dataset", fake_load_dataset)
    args = Namespace(
        data_root="data",
        all_eligible=False,
        all_source_splits=False,
        count_medium=1,
        count_hard=1,
        seed=123,
        min_cases=None,
        include_helper_structures=False,
    )

    min_cases = build_dataset.resolved_min_cases(args)
    selected, exclusions, selection = build_dataset.select_sampled_with_train_fallback(args, min_cases=min_cases)

    assert min_cases == 20
    assert selection["mode"] == "stratified_random_sample"
    assert len(selected) == 2
    assert len([row for row in exclusions if row["reason"] == "eligible_not_sampled"]) == 2


def test_all_eligible_all_source_splits_uses_train_and_test(monkeypatch):
    build_dataset = load_build_dataset_module()
    seen_splits = []

    def fake_load_dataset(_name, *, split):
        seen_splits.append(split)
        if split == "train":
            return [
                fake_row("train-medium", 1, "Medium", case_count=60),
                fake_row("duplicate-task", 2, "Hard", case_count=60),
            ]
        if split == "test":
            return [
                fake_row("test-hard", 3, "Hard", case_count=60),
                fake_row("duplicate-task", 4, "Hard", case_count=60),
            ]
        raise AssertionError(split)

    monkeypatch.setattr(build_dataset, "load_dataset", fake_load_dataset)
    args = Namespace(
        data_root="data",
        all_eligible=True,
        all_source_splits=True,
        count_medium=80,
        count_hard=80,
        seed=20260712,
        min_cases=None,
        include_helper_structures=False,
    )

    selected, exclusions, selection = build_dataset.select_all_eligible(args, min_cases=60)

    assert seen_splits == ["train", "test"]
    assert selection["mode"] == "all_eligible_all_source_splits"
    assert selection["source_splits"] == ["train", "test"]
    assert selection["uses_train_as_primary_source"]
    assert {row["task_id"] for row in selected} == {"train-medium", "duplicate-task", "test-hard"}
    assert [row["reason"] for row in exclusions] == ["duplicate_task_id"]
