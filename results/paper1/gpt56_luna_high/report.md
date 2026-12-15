# gpt-5.6-luna paired exhaustive benchmark

This run reused frozen gpt-5.6-luna one-shot and repaired candidates. It made zero model API calls.
Every available candidate was evaluated on every unique dataset case, and both candidate versions
used the same prespecified 48-draw certification sequence within each task.

## Run accounting

- Available candidates: `3552`
- One-shot candidates: `1776`
- Repaired candidates: `1776`
- Paired tasks: `1776`
- Excluded tasks: `1`
- Program executions: `360019`
- Model API calls: `0`

## Overall benchmark

| Version | Method | Selected | Coverage | False selections | Null error rate | Audit failure rate | Operational draws |
|---|---|---:|---:|---:|---:|---:|---:|
| one_shot | no_filter | 1776 | 1.0000 | 104 | 1.0000 | 0.0490 | 0 |
| one_shot | mixture | 1643 | 0.9251 | 0 | 0.0000 | 0.0068 | 21940 |
| one_shot | fixed_sample | 1651 | 0.9296 | 0 | 0.0000 | 0.0075 | 85248 |
| one_shot | ebh | 1630 | 0.9178 | 0 | 0.0000 | 0.0058 | 85248 |
| one_shot | oracle | 1672 | 0.9414 | 0 | 0.0000 | 0.0102 | 0 |
| repaired | no_filter | 1776 | 1.0000 | 63 | 1.0000 | 0.0314 | 0 |
| repaired | mixture | 1689 | 0.9510 | 0 | 0.0000 | 0.0067 | 20164 |
| repaired | fixed_sample | 1696 | 0.9550 | 0 | 0.0000 | 0.0075 | 85248 |
| repaired | ebh | 1676 | 0.9437 | 0 | 0.0000 | 0.0059 | 85248 |
| repaired | oracle | 1713 | 0.9645 | 0 | 0.0000 | 0.0092 | 0 |

## Paired repair comparison

- Improved certification-pool failure rate: `98`
- Unchanged: `1632`
- Worsened: `46`
- Bad one-shot to good repaired: `48`
- Good one-shot to bad repaired: `7`

## Theory checks

- Regret-bound violations: `0`
- Audit replay mismatches: `27`
- Maximum observed log regret: `1.3862943611198872`
- Maximum theoretical log-regret bound: `1.3862943611198906`

The finite-pool oracle uses the strict alternative `p_cert < 0.30`; candidates with
`p_cert >= 0.30` belong to the null. Aggregate empirical error is a diagnostic because
the theorem is a per-candidate anytime-valid guarantee.
