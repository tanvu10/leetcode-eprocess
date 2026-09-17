# Paper 1 synthetic validation — 50,000 trials per probability

This records the first serious finite-mixture Bernoulli validation run after the
simulator was changed to record exact per-draw crossing times.

## Frozen settings

- seed: `20260712`
- trials per true failure probability: `50,000`
- true failure probabilities: `0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40`
- maximum draws: `48`
- null boundary: `q0 = 0.30`
- threshold: `alpha = 0.10`
- grid: `[0.02, 0.05, 0.10, 0.20]`
- weights: `[0.25, 0.25, 0.25, 0.25]`

Command:

```bash
python scripts/simulate_certification.py \
  --config configs/paper1_reference_smoke.yaml \
  --trials 50000 \
  --p-grid 0,.01,.02,.05,.1,.15,.2,.25,.3,.35,.4 \
  --json outputs/paper1_synthetic_50k.json \
  --csv outputs/paper1_synthetic_50k.csv
```

## Null-region calibration

| true p | mixture certification | Monte Carlo SE | fixed q1=0.02 | fixed q1=0.05 | fixed q1=0.10 | fixed q1=0.20 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.0656 | 0.0011 | 0.0938 | 0.0827 | 0.0799 | 0.0300 |
| 0.35 | 0.0287 | 0.0007 | 0.0530 | 0.0411 | 0.0324 | 0.0058 |
| 0.40 | 0.0124 | 0.0005 | 0.0301 | 0.0201 | 0.0121 | 0.0010 |

Every fixed component and the mixture passed the configured check
`estimated probability <= alpha + 3 * Monte Carlo SE` for every simulated
`p >= q0`.

For a perfect path (`p = 0`), the best grid component crossed at draw 7, the
continuous oracle at draw 7, and the mixture at draw 9. At `p = 0.10`, the
mixture certification probability was `0.8960` and its censored mean stopping
time was `21.56` draws, versus `16.99` for the best-grid oracle comparator.

## Saved artifacts

The generated artifacts are intentionally under the gitignored `outputs/`
tree:

- `outputs/paper1_synthetic_50k.json`
- `outputs/paper1_synthetic_50k.csv`
- `outputs/paper1_synthetic_50k_figures/figure1_null_validity.png`
- `outputs/paper1_synthetic_50k_figures/figure2_stopping_efficiency.png`

SHA-256 checksums:

```text
17d0ac505e023ce4a7cf65eac6f55db06ee94e39547429c181888818ac6acfca  paper1_synthetic_50k.json
8d5cf71057c9297c32823401ae95e89cf5610b7c311574348939c05db9b24c8a  paper1_synthetic_50k.csv
```
