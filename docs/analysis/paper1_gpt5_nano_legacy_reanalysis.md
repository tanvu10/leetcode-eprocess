# Paper 1 GPT-5-nano full legacy reanalysis

This report records the offline finite-mixture reanalysis of the existing final
GPT-5-nano Medium and Hard benchmark runs. No model API calls were made and no
candidate programs were executed during this reanalysis.

## Source runs

- `outputs/runs/final_gpt5_nano_medium_all_clean`
- `outputs/runs/final_gpt5_nano_hard_all_clean`

Both runs used GPT-5 nano, `q0 = 0.30`, `alpha = 0.10`, split seed `20260712`,
and a full 48-draw fixed-sample certification path for every successfully
selected candidate.

The importer validated, per task:

- the selected candidate matched the fixed-sample arm candidate;
- the candidate source file still existed and was hashed;
- the certification sequence contained exactly 48 draws sampled with replacement;
- grading case IDs and order exactly matched `certification_sequence.json`;
- all 48 individual case results were present;
- success and failure counts reproduced from those individual results;
- the original exact-binomial p-value and decision reproduced numerically.

## Derived configuration

- `q1_grid = [0.02, 0.05, 0.10, 0.20]`
- `mixture_weights = [0.25, 0.25, 0.25, 0.25]`
- `q0 = 0.30`
- `alpha = 0.10`
- `Tmax = 48`
- statistical updates: one update per certification draw

## Import totals

| Source | Total tasks | Imported | Original errors |
|---|---:|---:|---:|
| Medium | 1,210 | 1,185 | 25 |
| Hard | 567 | 532 | 35 |
| **Combined** | **1,777** | **1,717** | **60** |

The derived run contains 82,416 analyzed certification observations
(`1,717 * 48`). Across every observation, the stable log-sum-exp mixture
identity had maximum numerical error `0.0`, and the pathwise regret bound had
zero violations.

## Main method comparison

Rates below use the 1,717 successfully imported tasks as the denominator.
Crossing-time summaries are conditional on certification.

| Method | Certified | Certification rate | Mean crossing | Median crossing |
|---|---:|---:|---:|---:|
| Fixed q1=0.02 | 1,427 | 83.11% | 7.56 | 7 |
| Fixed q1=0.05 | 1,439 | 83.81% | 8.67 | 8 |
| Fixed q1=0.10 | 1,451 | 84.51% | 10.76 | 10 |
| Fixed q1=0.20 | 1,437 | 83.69% | 18.84 | 18 |
| Mixture | 1,441 | 83.93% | 9.81 | 9 |
| Best-grid oracle | 1,453 | 84.62% | 7.82 | 7 |
| Fixed-sample exact binomial | 1,452 | 84.57% | 48.00 | 48 |

The best-grid row is an oracle comparator that selects the earliest finite-grid
crossing after observing the path. It is not a deployable post-hoc procedure.

The mixture and fixed-sample decisions agreed on 1,694 of 1,717 tasks:

- both certified: 1,435;
- neither certified: 259;
- fixed-sample only: 17;
- mixture only: 6.

## Difficulty split

| Difficulty | Imported | Mixture certified | Mixture rate | Mean crossing | Median crossing | Pooled audit failure rate |
|---|---:|---:|---:|---:|---:|---:|
| Medium | 1,185 | 1,032 | 87.09% | 9.72 | 9 | 8.13% |
| Hard | 532 | 409 | 76.88% | 10.02 | 9 | 14.46% |
| **Combined** | **1,717** | **1,441** | **83.93%** | **9.81** | **9** | **10.10%** |

## Audit separation

The audit set remained held out from search and certification.

| Mixture decision | Tasks | Audit failures | Audit tests | Pooled audit failure rate | Tasks with zero audit failures |
|---|---:|---:|---:|---:|---:|
| Certified | 1,441 | 515 | 45,338 | 1.14% | 1,254 (87.02%) |
| Not certified | 276 | 4,971 | 8,965 | 55.45% | 1 (0.36%) |

This is descriptive held-out validation, not an additional e-process guarantee
for the audit distribution. It nevertheless shows strong separation between
the candidates that did and did not receive the mixture certificate.

## Reproduction

```bash
python scripts/import_legacy_paper1_run.py \
  --source-run outputs/runs/final_gpt5_nano_medium_all_clean \
  --source-run outputs/runs/final_gpt5_nano_hard_all_clean \
  --output-run outputs/runs/paper1_gpt5_nano_full_legacy_reanalysis \
  --config configs/paper1_gpt5_nano_pilot.yaml

python scripts/analyze_paper1.py \
  outputs/runs/paper1_gpt5_nano_full_legacy_reanalysis

python scripts/plot_paper1.py \
  --run outputs/runs/paper1_gpt5_nano_full_legacy_reanalysis
```

Important derived artifacts:

- `paper1_task_results.jsonl`
- `paper1_method_results.jsonl`
- `analysis/paper1/paper1_analysis_summary.json`
- `analysis/paper1/figures/figure3_mixture_regret.png`
- `analysis/paper1/figures/figure4_evidence_paths.png`
- `analysis/paper1/figures/figure5_real_benchmark.png`

SHA-256 checksums:

```text
aa31cb55e080d7586d2db7d4a65c1166ab875599d654ccd6be55d1273a82733b  import_summary.json
6dc1782b392a9952c12c429ecc93acfd8ea972e13429809109725152ddfe0859  paper1_task_results.jsonl
224afb8f0c6f9c126ff6cbe36ab5550ece2658a8ab4ebbd3eb804f6aa45fbe80  paper1_method_results.jsonl
7a36019298cbdd766160449fd49b3be1f283f0af74b3253cc873241e111b02ce  paper1_analysis_summary.json
```
