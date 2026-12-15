import json

from leetcode_eprocess.jsonio import read_json, read_jsonl, write_json, write_jsonl


def test_atomic_json_writers_leave_complete_files_and_no_temporary_files(tmp_path):
    json_path = tmp_path / "state.json"
    jsonl_path = tmp_path / "rows.jsonl"

    write_json(json_path, {"stage": "generation", "complete": False})
    write_json(json_path, {"stage": "generation", "complete": True})
    write_jsonl(jsonl_path, [{"task": 1}, {"task": 2}])

    assert read_json(json_path) == {"stage": "generation", "complete": True}
    assert read_jsonl(jsonl_path) == [{"task": 1}, {"task": 2}]
    assert json.loads(json_path.read_text(encoding="utf-8"))["complete"] is True
    assert list(tmp_path.glob(".*.tmp")) == []
