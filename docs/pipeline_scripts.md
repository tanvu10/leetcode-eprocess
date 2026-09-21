# Pipeline And Script Guide

This document explains what the repository does and which scripts to run. The goal of the repo is to test LLM-generated Python code on LeetCode-style tasks using a search phase, a certification phase, and e-process evidence.

Run all commands from:

```bash
cd /Users/vuh/Documents/leetcode-eprocess
```

## Repository Layout

```text
configs/
  gpt5_nano.yaml

data/
  manifest.json
  problems/
  cases/
  reference_solutions/
  case_splits/

scripts/
  build_dataset.py
  verify_reference.py
  run_llm_procedure.py
  summarize_results.py
  analyze_run.py
  audit_prompt_words.py

src/leetcode_eprocess/
  config.py
  dataset.py
  runner.py
  evaluator.py
  openai_provider.py
  prompting.py
  procedure.py
  evalues.py

outputs/runs/
  <run_label>/
```

## Config File

The main config is:

```text
configs/gpt5_nano.yaml
```

Important fields:

```yaml
attempt_provider:
  provider_type: openai
  max_attempts: 3

sampling:
  search_fraction: 0.5
  search_case_sample_size: 8
  certification_case_sample_size: 16

evalues:
  alpha: 0.1
  q0: 0.30
  q1: 0.10

llm:
  model: gpt-5-nano
```

You can change the model, for example:

```yaml
llm:
  model: gpt-4.1-nano
```

You can make the benchmark stricter by increasing sample sizes:

```yaml
sampling:
  search_case_sample_size: 20
  certification_case_sample_size: 50
```

## 1. Build The Dataset

Command:

```bash
python scripts/build_dataset.py \
  --data-root data \
  --count-medium 80 \
  --count-hard 80
```

Expanded source-test benchmark:

```bash
python scripts/build_dataset.py \
  --data-root data_expanded \
  --all-eligible
```

Larger train+test benchmark:

```bash
python scripts/build_dataset.py \
  --data-root data_all_splits \
  --all-eligible \
  --all-source-splits

python scripts/clean_dataset_by_reference.py \
  --source-data-root data_all_splits \
  --dest-data-root data_all_splits_clean \
  --overwrite
```

What it does:

1. Loads `newfacade/LeetCodeDataset` from Hugging Face.
2. Selects Medium and Hard tasks.
3. Extracts assertion tests from each task.
4. Saves problem metadata under `data/problems`.
5. Saves test cases under `data/cases`.
6. Saves accepted reference solutions under `data/reference_solutions`.
7. Writes `data/manifest.json`.

In the default sampled mode, the builder keeps the original stratified random target counts and may use train fallback only for shortfalls. In `--all-eligible` mode, it uses every eligible Medium/Hard task from the source `test` split only by default, uses at least 60 extracted assertion cases, avoids train fallback, and records inclusion/exclusion reasons in the manifest. Add `--all-source-splits` to use both Hugging Face `train` and `test` as the task pool. For large train+test runs, use `clean_dataset_by_reference.py` afterward so every retained task has a saved reference solution that passes all generated local cases.

You usually do not need to rerun this unless you want to rebuild or change the dataset selection.

Check the dataset:

```bash
python - <<'PY'
import json
from pathlib import Path

m = json.loads(Path("data/manifest.json").read_text())
print(m["task_count"])
print(m["difficulty_counts"])
print(m["source_split_counts"])
PY
```

## 2. Verify Reference Solutions

Command:

```bash
PYTHONPATH=src python scripts/verify_reference.py \
  --config configs/gpt5_nano.yaml \
  --limit 3
```

What it does:

1. Loads the saved accepted reference solutions.
2. Runs them against the local generated tests.
3. Confirms that the runner and test cases are working.

This does not call an LLM and does not cost money.

For a full check:

```bash
PYTHONPATH=src python scripts/verify_reference.py \
  --config configs/gpt5_nano.yaml
```

## 3. Audit Prompt Words

Command:

```bash
PYTHONPATH=src python scripts/audit_prompt_words.py \
  --data-root data \
  --difficulty Hard
```

What it does:

1. Scans selected problem statements.
2. Finds story words that may trigger API prompt validation.
3. Shows what those words look like before and after prompt sanitization.

This script does not change the benchmark data. It only checks the prompt sanitizer.

Example output:

```text
Hard minimum-amount-of-damage-dealt-to-bob
  before: damage, attack, enemy, enemies, dead
  after:  -
```

The actual test cases and reference solutions are unchanged.

## 4. Run The LLM Procedure

Basic command:

```bash
export OPENAI_API_KEY=...

PYTHONPATH=src python scripts/run_llm_procedure.py \
  --config configs/gpt5_nano.yaml \
  --difficulty Hard \
  --source-split test \
  --limit 30 \
  --run-label hard30_test_v1
```

What it does for each task:

1. Loads the problem.
2. Splits test cases into search and certification pools.
3. Sends a sanitized prompt to the LLM.
4. Saves the prompt, request, response, structured response, and candidate code.
5. Runs candidate code against sampled search tests.
6. Gives the LLM simple feedback and optionally asks for another attempt.
7. Selects the best search candidate.
8. Freezes the selected candidate.
9. Runs certification on separate tests.
10. Updates e-process capital.
11. Saves all results under `outputs/runs/<run_label>`.

Useful options:

```text
--difficulty Medium
--difficulty Hard
```

Selects task difficulty.

```text
--source-split test
```

Uses only tasks from the dataset's test split. This is useful for avoiding older fallback tasks.

```text
--limit 30
```

Runs only the first 30 selected tasks.

```text
--run-label hard30_test_v1
```

Names the output folder.

```text
--resume
```

Continues an existing run folder and skips tasks already completed in `procedure_summary.json`.

```text
--provider reference
```

Runs the same pipeline using saved reference solutions instead of an LLM. This is useful for checking the pipeline mechanics.

Example reference-only run:

```bash
PYTHONPATH=src python scripts/run_llm_procedure.py \
  --config configs/gpt5_nano.yaml \
  --provider reference \
  --difficulty Hard \
  --limit 3 \
  --run-label hard3_reference_check
```

## Progress Printed During A Run

The script prints progress after each task:

```text
[1/30] starting shortest-distance-after-road-addition-queries-ii
[1/30] finished {
  'search_stop': 'threshold_crossed',
  'search_attempts': 2,
  'search_best_z_fail': 0,
  'cert_stop': 'threshold_crossed',
  'cert_attempts': 1,
  'cert_best_z_fail': 0
}
summary_so_far: outputs/runs/<run_label>/procedure_summary.json
```

Meaning:

```text
search_best_z_fail
```

The fewest failed sampled tests among search attempts.

```text
cert_best_z_fail
```

The fewest failed sampled tests during certification.

```text
threshold_crossed
```

The e-process capital crossed `1 / alpha`.

## Output Files

Each run creates:

```text
outputs/runs/<run_label>/
  config_snapshot.json
  procedure_summary.json
  task_<task_id>/
    search/
      attempts.jsonl
      grading.jsonl
      eprocess.jsonl
      final_summary.json
    certification/
      attempts.jsonl
      grading.jsonl
      eprocess.jsonl
      final_summary.json
    llm_attempts/
      task_<task_id>/
        attempt_001/
          prompt.md
          request.json
          response.json
          structured_response.json
          candidate.py
```

Important files:

```text
prompt.md
```

The exact LLM prompt.

```text
candidate.py
```

The code generated by the model.

```text
grading.jsonl
```

Per-attempt test results.

```text
eprocess.jsonl
```

Per-attempt e-value and capital.

```text
procedure_summary.json
```

Run-level summary across tasks.

## 5. Quick Summary

Command:

```bash
python scripts/summarize_results.py \
  outputs/runs/hard30_test_v1/procedure_summary.json
```

What it does:

Prints one compact line per task:

```text
task_id
difficulty
search_best_z_fail
search_stop
cert_best_z_fail
cert_stop
```

This is useful for a quick look, but it is not the full analysis.

## 6. Full Analysis

Command:

```bash
PYTHONPATH=src python scripts/analyze_run.py \
  outputs/runs/hard30_test_v1 \
  --config configs/gpt5_nano.yaml
```

What it does:

1. Reads `procedure_summary.json`.
2. Reads search `grading.jsonl` and `eprocess.jsonl`.
3. Reads certification `grading.jsonl` and `eprocess.jsonl`.
4. Prints attempt-by-attempt search improvement.
5. Prints certification results.
6. Prints aggregate failure rates.
7. Prints e-process interpretation.

Example output:

```text
search: first 7/8 -> best 0/8 -> last 0/8
  trajectory: attempt_001:7/8,M=0.000588 | attempt_002:5/8,M=5.14e-06 | attempt_003:0/8,M=3.84e-05

cert: first 0/16 -> best 0/16 -> last 0/16
  trajectory: attempt_003_cert_001:0/16,M=55.8
```

This means search improved from 7 failed tests to 0 failed tests, and the selected final code passed the certification sample.

## 7. Full Local Evaluation

Command:

```bash
PYTHONPATH=src python scripts/analyze_run.py \
  outputs/runs/hard30_test_v1 \
  --config configs/gpt5_nano.yaml \
  --full-eval \
  --csv outputs/runs/hard30_test_v1/analysis.csv
```

What it does:

Evaluates each selected candidate on all local generated tests for that task.

This gives a local empirical failure rate:

```text
full local empirical: failed 12/101 (p_fail=11.9%, p_pass=88.1%)
```

This is the best local proxy for the candidate's true failure probability. It is not the official LeetCode hidden-test probability.

## Experiment Flow

For a small smoke run:

```bash
PYTHONPATH=src python scripts/run_llm_procedure.py \
  --config configs/gpt5_nano.yaml \
  --difficulty Hard \
  --source-split test \
  --limit 5 \
  --run-label hard5_smoke_v1
```

Analyze it:

```bash
PYTHONPATH=src python scripts/analyze_run.py \
  outputs/runs/hard5_smoke_v1 \
  --config configs/gpt5_nano.yaml \
  --full-eval
```

For a larger run:

```bash
PYTHONPATH=src python scripts/run_llm_procedure.py \
  --config configs/gpt5_nano.yaml \
  --difficulty Hard \
  --source-split test \
  --limit 30 \
  --run-label hard30_main_v1
```

If the run is interrupted:

```bash
PYTHONPATH=src python scripts/run_llm_procedure.py \
  --config configs/gpt5_nano.yaml \
  --difficulty Hard \
  --source-split test \
  --limit 30 \
  --run-label hard30_main_v1 \
  --resume
```

## What To Report

For each experiment, report:

```text
number of tasks
number of task errors
search mean first failure rate
search mean best failure rate
certification mean best failure rate
number of certification threshold crossings
full local empirical failure rate, if --full-eval was used
```

This separates three ideas:

1. Did search improve the model's code?
2. Did the frozen selected candidate pass certification samples?
3. Did the e-process reject the bad-failure-rate null?

## 8. Paired Exhaustive Paper 1 Benchmark

Command:

```bash
python scripts/run_paired_exhaustive_benchmark.py \
  --config configs/paper1_gpt5_nano_paired_exhaustive.yaml
```

This command makes no model API calls. It recovers each retained GPT-5 nano
one-shot candidate and repaired candidate, evaluates each distinct task/code
pair on every unique local case, and checkpoints each exhaustive result under
the configured output run. Re-running the command validates and reuses those
checkpoints.

The frozen evaluator sets `PYTHONHASHSEED=0` and a deterministic candidate
random seed. Ordinary candidates receive a fresh namespace for every case;
candidates that touch process-global facilities are automatically routed to a
fork-isolated case runner. This removes the legacy run's hash-order
nondeterminism while retaining per-case isolation for stateful code.

Task exclusions are declared in the frozen config with a date and reason. A
resume may add an exclusion as a recorded protocol amendment, but it cannot
silently remove or modify an earlier exclusion. Existing per-candidate
checkpoints remain reusable because excluded tasks are omitted from analysis.

For each task and code version, the output reports exact failure rates for the
search, certification, audit, and full finite pools. It then draws one frozen
48-observation sequence with replacement from the certification pool. The same
case sequence is used for the one-shot and repaired versions, which makes their
comparison paired.

The generated tables compare:

- no certification filter;
- the mixture e-process;
- each fixed alternative in the mixture grid;
- a fixed-sample exact-binomial test;
- e-BH applied separately to the one-shot and repaired families;
- the finite-pool oracle defined by `p_cert < q0`.

The audit pool remains separate in the results. Search-pool and whole-pool
rates are descriptive because the repair procedure observed search cases; the
certification-pool rate is the exact finite-population truth for the e-process,
and the audit-pool rate is the held-out generalization diagnostic.
