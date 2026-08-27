# leetcode-eprocess

Python benchmark pipeline for testing the same search/certification e-process idea from `statllm-r-eprocess` on LeetCode-style coding problems.

The local dataset is built from [`newfacade/LeetCodeDataset`](https://huggingface.co/datasets/newfacade/LeetCodeDataset), an Apache-2.0 Hugging Face dataset with LeetCode problem metadata, accepted completions, entry points, and generated assertion tests. The default builder selects 80 Medium and 80 Hard single-function tasks and excludes linked-list/tree/design helper cases for the first clean experiment.

## Run Order

```bash
cd /Users/vuh/Documents/leetcode-eprocess
python scripts/build_dataset.py --data-root data --count-medium 80 --count-hard 80
PYTHONPATH=src python scripts/verify_reference.py --config configs/gpt5_nano.yaml --limit 3
```

Optional full reference check:

```bash
PYTHONPATH=src python scripts/verify_reference.py --config configs/gpt5_nano.yaml
```

Run a cheap LLM smoke experiment using the same cheapest model configured in the R repo (`gpt-5-nano`):

```bash
export OPENAI_API_KEY=...
PYTHONPATH=src python scripts/run_llm_procedure.py \
  --config configs/gpt5_nano.yaml \
  --difficulty Medium \
  --limit 5 \
  --run-label medium5_gpt5_nano_smoke
```

Summarize:

```bash
python scripts/summarize_results.py outputs/runs/medium5_gpt5_nano_smoke/procedure_summary.json
```

Detailed e-process analysis:

```bash
PYTHONPATH=src python scripts/analyze_run.py \
  outputs/runs/medium5_gpt5_nano_smoke \
  --config configs/gpt5_nano.yaml
```

Audit prompt-sensitive story words before a run:

```bash
PYTHONPATH=src python scripts/audit_prompt_words.py --data-root data --difficulty Hard
PYTHONPATH=src python scripts/audit_prompt_words.py --data-root data --difficulty Medium
```

Add `--full-eval` to evaluate each selected candidate on all local generated
test cases. This is slower, but it gives the closest local proxy for the true
problem failure/pass probability:

```bash
PYTHONPATH=src python scripts/analyze_run.py \
  outputs/runs/medium5_gpt5_nano_smoke \
  --config configs/gpt5_nano.yaml \
  --full-eval \
  --csv outputs/runs/medium5_gpt5_nano_smoke/analysis.csv
```

For larger runs, remove `--limit 5`, or run Hards separately with `--difficulty Hard`.

## Pipeline Match To `statllm-r-eprocess`

1. Deterministically split cases into search and certification pools.
2. Ask an attempt provider for a candidate solution.
3. Evaluate sampled cases and record coarse feedback only.
4. Update a binomial likelihood-ratio e-value from the sampled failure count.
5. Stop search on e-process threshold, zero-failure confirmation, stagnation, or max attempts.
6. Freeze the best search candidate and evaluate it on fresh certification batches.

For LeetCode, the runner is simpler: each case is a Python assertion executed against `Solution().method` in a subprocess with a timeout.

## Reference-Only Pipeline Check

```bash
PYTHONPATH=src python scripts/run_llm_procedure.py \
  --config configs/gpt5_nano.yaml \
  --provider reference \
  --difficulty Hard \
  --limit 3 \
  --run-label hard3_reference_pipeline
```

The dataset uses generated tests rather than official hidden LeetCode tests. That is useful here: the goal is a well-defined, reproducible verifier to test whether the e-process idea behaves sensibly before worrying about platform-specific judging details.
