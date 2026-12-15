# SCORE: sequential reliability certification for LLM-generated code

Research code and frozen experiment artifacts for **SCORE: Anytime-Valid
Sequential Certification of Reliability through E-Processes for LLM-Generated
Code**, by Vu Huynh and Yili Hong.

SCORE freezes a candidate program, samples tests from an independent certification
pool, and accumulates a finite mixture of likelihood-ratio e-processes. A program
is certified when its evidence reaches `1 / alpha`. The benchmark uses
`q0 = 0.30`, `alpha = 0.10`, alternatives `[0.02, 0.05, 0.10, 0.20]`, equal
weights, and at most 48 certification draws.

Certification concerns failure probability under the specified finite test
distribution. It does not establish correctness on every possible input.

## Start here

Use Python 3.11 on Linux or macOS. The exhaustive evaluator uses POSIX process
isolation; use Linux/WSL for a Windows machine.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python -m pip install --no-deps -e .
python scripts/publication_bundle.py verify
python scripts/reproduce_paper.py
python -m pytest -q
```

The default reproduction regenerates figures from the published tables without
an API key or a dataset download. See [REPRODUCING.md](REPRODUCING.md) for the
data download, 2,000-path bootstrap, synthetic simulation, frozen-program
reevaluation, and paid model-generation commands.

To generate new programs with your own paid API account, restore the data,
configure `OPENAI_API_KEY` in the shell or a local `.env`, then run:

```bash
python scripts/restore_paper_dataset.py
python scripts/run_paper1_model_pipeline.py \
  --model gpt-5.6-luna --slug reader_luna_medium \
  --reasoning-effort medium --pilot-limit 3 --workers 2
```

This runs generation, repair and exhaustive evaluation for a new experiment.
Use a fresh slug and an API model ID available to your account. The complete
key setup, model conditions, resumption and new-result analysis commands are in
section 6 of [REPRODUCING.md](REPRODUCING.md).

Read the paper for the method, interpretation and discussion of the figures.
This repository provides the implementation, experiment settings, saved results
and commands needed to reproduce them.

## Published experiment

| Condition | One-shot programs | Repaired programs |
| --- | ---: | ---: |
| GPT-5 nano | 1,756 | 1,717 |
| GPT-5.6 Luna, low effort | 1,776 | 1,776 |
| GPT-5.6 Luna, medium effort | 1,776 | 1,776 |
| GPT-5.6 Luna, high effort | 1,776 | 1,776 |

The cleaned source collection contains 1,777 tasks (1,210 Medium, 567 Hard).
`number-of-great-partitions` is excluded from **all four** exhaustive conditions
because its generated tests include out-of-domain inputs. Historical nano
generation errors further reduce its available-candidate denominators.

The data source is
[`newfacade/LeetCodeDataset`](https://huggingface.co/datasets/newfacade/LeetCodeDataset),
revision `215604aeed660029df7de2fea5a4d7b6ed476a08`. Tests are generated
assertions from that dataset, not official LeetCode hidden tests. Train and test
source splits are both included; this is a fixed benchmark, not a claim about
unseen task generalization.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/leetcode_eprocess/` | Dataset splits, model prompts, execution, e-processes and analyses |
| `configs/paper1_*.yaml` | Generation settings and frozen exhaustive protocols |
| `scripts/` | Dataset, experiment, analysis and reproduction entry points |
| `tests/` | Statistical, execution and pipeline checks using synthetic fixtures |
| `results/paper1/` | Final tables, compressed selected programs and per-case outcomes, dataset metadata, checksums |
| `docs/analysis/paper1_benchmark_empirical_report/figures/` | Generated empirical and statistical figures |
| `docs/analysis/paper1_benchmark_empirical_report/replay/` | Four-condition bootstrap tables, metadata and generated figures |
| `docs/analysis/paper1/figures/` | Generated simulation and evidence-path figures |
| `data*/`, `outputs/`, `.local/` | Ignored local data, runs, scratch files and archived working notes |

The publication bundle excludes raw problem descriptions, assertions and
reference solutions; the restoration script downloads those from the pinned
source and verifies their hashes. Older experiments remain local and ignored.
See [the bundle inventory](results/paper1/README.md) for file definitions.

## Citation and reuse

Citation metadata is in [CITATION.cff](CITATION.cff). Repository-authored code
is released under the [MIT license](LICENSE). Upstream dataset material and
third-party generated artifacts retain their applicable provenance and terms.
