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
- Program executions: `359543`
- Model API calls: `0`

## Overall benchmark

| Version | Method | Selected | Coverage | False selections | Null error rate | Audit failure rate | Operational draws |
|---|---|---:|---:|---:|---:|---:|---:|
| one_shot | no_filter | 1776 | 1.0000 | 155 | 1.0000 | 0.0745 | 0 |
| one_shot | mixture | 1579 | 0.8891 | 2 | 0.0129 | 0.0075 | 24291 |
| one_shot | fixed_sample | 1595 | 0.8981 | 2 | 0.0129 | 0.0095 | 85248 |
| one_shot | ebh | 1566 | 0.8818 | 0 | 0.0000 | 0.0060 | 85248 |
| one_shot | oracle | 1621 | 0.9127 | 0 | 0.0000 | 0.0125 | 0 |
| repaired | no_filter | 1776 | 1.0000 | 70 | 1.0000 | 0.0370 | 0 |
| repaired | mixture | 1675 | 0.9431 | 2 | 0.0286 | 0.0075 | 20701 |
| repaired | fixed_sample | 1686 | 0.9493 | 1 | 0.0143 | 0.0085 | 85248 |
| repaired | ebh | 1665 | 0.9375 | 0 | 0.0000 | 0.0062 | 85248 |
| repaired | oracle | 1706 | 0.9606 | 0 | 0.0000 | 0.0108 | 0 |

## Paired repair comparison

- Improved certification-pool failure rate: `154`
- Unchanged: `1580`
- Worsened: `42`
- Bad one-shot to good repaired: `94`
- Good one-shot to bad repaired: `9`

## Theory checks

- Regret-bound violations: `0`
- Audit replay mismatches: `12`
- Maximum observed log regret: `1.3862943611198872`
- Maximum theoretical log-regret bound: `1.3862943611198906`

The finite-pool oracle uses the strict alternative `p_cert < 0.30`; candidates with
`p_cert >= 0.30` belong to the null. Aggregate empirical error is a diagnostic because
the theorem is a per-candidate anytime-valid guarantee.
