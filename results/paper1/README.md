# Frozen SCORE evidence

This directory is intentionally publishable. Local `outputs/` and raw `data*/`
directories are ignored. The release has four conditions: `gpt5_nano`,
`gpt56_luna_low`, `gpt56_luna_medium`, and `gpt56_luna_high`.

Run `python scripts/publication_bundle.py verify` from the repository root.
See [REPRODUCING.md](../../REPRODUCING.md) for all reproduction commands.
The paper explains the method and interpretation of the results.

## Condition files

| File | Contents |
| --- | --- |
| `candidate_results.csv`, `candidate_results.jsonl.gz` | Candidate ID/version/code hash, exact split/full-pool failure counts, certification decisions and stopping times |
| `method_summary.csv`, `method_summary.jsonl.gz` | Single-prespecified-path method results by candidate version and difficulty; bootstrap means are under `docs/.../replay/` |
| `paired_task_results.*`, `paired_summary.json` | Within-task one-shot/repair changes |
| `certification_paths.jsonl.gz` | The complete sampled primary certification paths and component/mixture evidence |
| `source_candidates.jsonl.gz` | Original source summaries, selected program text and audit records; sufficient to rediscover the frozen programs |
| `exhaustive.jsonl.gz` | Per-case execution outcomes, reasons, durations, code/case/split hashes and execution settings |
| `frozen_protocol.json`, `config_snapshot.json` | Original frozen design and provenance |
| `excluded_tasks.jsonl.gz`, `unavailable_candidates.jsonl.gz` | Invalid-domain exclusions and missing candidate records |
| `protocol_amendments.jsonl.gz` (nano) | Historical safety/resource amendment |
| `theory_validation.json`, `ebh_summary.json` | Regret checks and legacy multiple-testing diagnostic; e-BH is not the paper's primary decision rule |
| `run_summary.json`, `report.md` | Original execution summary and concise single-path report |

All `.jsonl.gz` files use a path/text record container: each compressed JSON line
has `path` and `text` keys. `text` contains the original file bytes decoded as
UTF-8. Use the materializer instead of treating these as direct candidate rows:

```bash
python scripts/publication_bundle.py materialize
# Also restore selected code and per-case outcomes when needed:
python scripts/publication_bundle.py materialize \
  --condition gpt56_luna_medium --with-candidates --with-outcomes
```

Restoration refuses to overwrite different local evidence. It writes under
ignored `outputs/`, leaving this frozen directory unchanged. Source records
include the later-excluded task when a program was generated for it; exhaustive
tables consistently apply the frozen task exclusion.

## Shared files

`inventory.json` records candidate counts, dataset revision, source run names and
the frozen dataset-manifest hash. `dataset_metadata.jsonl.gz` contains only the
historical selection/validation manifests and case split indices.
`dataset_files.sha256.json` records the 7,108 hashes needed to verify the
downloaded problem/case/reference files and restored case splits.
`paper1_synthetic_50k.{json,csv}` contains the model-independent synthetic study.

`SHA256SUMS` covers the experiment data files in this bundle and the four
published replay conditions' CSV/JSON files, including combined summaries. It
does not certify manuscript correctness, original runtime identity, or arbitrary
future edits. It deliberately omits this README and generated figure bytes.

The bundle retains original metadata paths to preserve provenance. No API key is
needed to verify it, plot it, resample certification paths, or reevaluate saved
programs. New model generation is a separate paid experiment.
