import gzip
import importlib.util
import json
from pathlib import Path

import pytest


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/publication_bundle.py"
    spec = importlib.util.spec_from_file_location("publication_bundle", path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_evidence_round_trip_is_repeatable_and_refuses_changed_files(tmp_path):
    bundle = module()
    source = tmp_path / "source"
    source.mkdir()
    (source / "evidence.json").write_bytes(b'{"value": 1}\r\n\r\n')
    first, second = tmp_path / "a.gz", tmp_path / "b.gz"
    for path in (first, second):
        bundle.write_records(path, [source / "evidence.json"], source)
    assert first.read_bytes() == second.read_bytes()
    dest = tmp_path / "dest"
    bundle.restore_records(first, dest)
    bundle.restore_records(first, dest)
    assert (dest / "evidence.json").read_bytes() == (source / "evidence.json").read_bytes()
    (dest / "evidence.json").write_text("changed")
    with pytest.raises(ValueError, match="overwrite"):
        bundle.restore_records(first, dest)


def test_evidence_archive_cannot_write_outside_destination(tmp_path):
    bundle = module()
    archive = tmp_path / "unsafe.gz"
    with gzip.open(archive, "wt") as handle:
        handle.write(json.dumps({"path": "../outside", "text": "bad"}) + "\n")
    with pytest.raises(ValueError, match="escapes"):
        bundle.restore_records(archive, tmp_path / "dest")
    assert not (tmp_path / "outside").exists()


def test_verify_checks_exported_checkout_including_required_figure_inputs(tmp_path):
    bundle = module()
    manifest = tmp_path / "results/paper1/SHA256SUMS"
    manifest.parent.mkdir(parents=True)
    relative = "docs/analysis/paper1_benchmark_empirical_report/replay/summary.csv"
    evidence = tmp_path / relative
    evidence.parent.mkdir(parents=True)
    evidence.write_text("method,value\nmixture,1\n")
    manifest.write_text(f"{bundle.digest(evidence)}  {relative}\n")
    bundle.verify(root=tmp_path)
    evidence.unlink()
    with pytest.raises(FileNotFoundError):
        bundle.verify(root=tmp_path)
