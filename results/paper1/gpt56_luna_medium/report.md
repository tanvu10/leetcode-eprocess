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
- Program executions: `360603`
- Model API calls: `0`

## Overall benchmark

| Version | Method | Selected | Coverage | False selections | Null error rate | Audit failure rate | Operational draws |
|---|---|---:|---:|---:|---:|---:|---:|
| one_shot | no_filter | 1776 | 1.0000 | 119 | 1.0000 | 0.0582 | 0 |
| one_shot | mixture | 1623 | 0.9139 | 2 | 0.0168 | 0.0080 | 22756 |
| one_shot | fixed_sample | 1635 | 0.9206 | 0 | 0.0000 | 0.0090 | 85248 |
| one_shot | ebh | 1615 | 0.9093 | 0 | 0.0000 | 0.0067 | 85248 |
| one_shot | oracle | 1657 | 0.9330 | 0 | 0.0000 | 0.0118 | 0 |
| repaired | no_filter | 1776 | 1.0000 | 60 | 1.0000 | 0.0321 | 0 |
| repaired | mixture | 1679 | 0.9454 | 0 | 0.0000 | 0.0065 | 20455 |
| repaired | fixed_sample | 1692 | 0.9527 | 0 | 0.0000 | 0.0078 | 85248 |
| repaired | ebh | 1672 | 0.9414 | 0 | 0.0000 | 0.0059 | 85248 |
| repaired | oracle | 1716 | 0.9662 | 0 | 0.0000 | 0.0105 | 0 |

## Paired repair comparison

- Improved certification-pool failure rate: `110`
- Unchanged: `1621`
- Worsened: `45`
- Bad one-shot to good repaired: `64`
- Good one-shot to bad repaired: `5`

## Theory checks

- Regret-bound violations: `0`
- Audit replay mismatches: `8`
- Maximum observed log regret: `1.3862943611198872`
- Maximum theoretical log-regret bound: `1.3862943611198906`

The finite-pool oracle uses the strict alternative `p_cert < 0.30`; candidates with
`p_cert >= 0.30` belong to the null. Aggregate empirical error is a diagnostic because
the theorem is a per-candidate anytime-valid guarantee.
