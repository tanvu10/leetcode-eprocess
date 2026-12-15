# Conditional case-resampling bootstrap

These files come from 2,000 independently bootstrapped certification paths for
every frozen candidate in four model conditions, separately for one-shot and
repaired code.  Every draw samples a case position uniformly with replacement
from an equivalent finite pool defined by that candidate's observed
certification failure count:

- GPT-5 nano;
- GPT-5.6 Luna low;
- GPT-5.6 Luna medium;
- GPT-5.6 Luna high.

Methods included:

- fixed alternatives at `q = 0.02, 0.05, 0.10, 0.20`;
- the equal-weight mixture;
- the 48-draw fixed-sample exact binomial test;
- no-filter and finite-pool-oracle deterministic references.

This is a conditional case-resampling bootstrap, not model regeneration and
not a bootstrap over tasks. No API calls or candidate-code executions are
made. The percentile intervals quantify repeated certification-path sampling
from the fixed pools; they are not population-level confidence intervals over
models or programming tasks.

The condition-specific files are stored in `gpt5_nano/`, `luna_low/`,
`luna_medium/`, and `luna_high/`. The root also contains the combined
summary and binned plotting inputs. Duplicate older medium-only outputs remain
local and are not part of the release.

After materializing the frozen inputs with
`python scripts/publication_bundle.py materialize`, regenerate the four
condition-specific outputs from the repository root with:

```bash
python scripts/replay_paper1_certification.py \
  --run-root outputs/runs/paper1_gpt5_nano_paired_exhaustive_v1 \
  --output-dir docs/analysis/paper1_benchmark_empirical_report/replay/gpt5_nano \
  --condition-label "GPT-5 nano" \
  --output-prefix gpt5_nano \
  --replays 2000 \
  --chunk-size 64

python scripts/replay_paper1_certification.py \
  --run-root outputs/runs/paper1_gpt56_luna_low_paired_exhaustive_v1 \
  --output-dir docs/analysis/paper1_benchmark_empirical_report/replay/luna_low \
  --condition-label "Luna low" \
  --output-prefix luna_low \
  --replays 2000 \
  --chunk-size 64

python scripts/replay_paper1_certification.py \
  --run-root outputs/runs/paper1_gpt56_luna_medium_paired_exhaustive_v1 \
  --output-dir docs/analysis/paper1_benchmark_empirical_report/replay/luna_medium \
  --condition-label "Luna medium" \
  --output-prefix luna_medium \
  --replays 2000 \
  --chunk-size 64

python scripts/replay_paper1_certification.py \
  --run-root outputs/runs/paper1_gpt56_luna_high_paired_exhaustive_v1 \
  --output-dir docs/analysis/paper1_benchmark_empirical_report/replay/luna_high \
  --condition-label "Luna high" \
  --output-prefix luna_high \
  --replays 2000 \
  --chunk-size 64

python scripts/plot_paper1_all_model_replays.py
python scripts/plot_paper1_statistical_figures.py
```

`replay_summary.csv` contains method-level means and 2.5th/97.5th percentiles.
`replay_replication_metrics.csv` contains one aggregate row per replay and
method. `replay_candidate_probabilities.csv` contains candidate-level
certification probabilities and mean draw counts. `replay_metadata.json`
records the frozen design and seed.

`all_models_replay_summary.csv` combines the method-level results across all
four conditions.  The companion cross-model figure is written to
`../figures/all_models_all_method_replay_comparison.{png,pdf}`.
`pooled_mixture_oracle_agreement_binned.csv` records the binned points used in
the pooled candidate-level oracle-agreement figure.
