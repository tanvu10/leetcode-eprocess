# GPT-5 nano paired exhaustive benchmark

This run reused frozen one-shot and repaired candidates. It made zero model API calls.
Every available candidate was evaluated on every unique dataset case, and both candidate versions
used the same prespecified 48-draw certification sequence within each task.

## Run accounting

- Available candidates: `3473`
- One-shot candidates: `1756`
- Repaired candidates: `1717`
- Paired tasks: `1717`
- Excluded tasks: `1`
- Program executions: `366129`
- Model API calls: `0`

## Overall benchmark

| Version | Method | Selected | Coverage | False selections | Null error rate | Audit failure rate | Operational draws |
|---|---|---:|---:|---:|---:|---:|---:|
| one_shot | no_filter | 1756 | 1.0000 | 427 | 1.0000 | 0.2106 | 0 |
| one_shot | mixture | 1266 | 0.7210 | 0 | 0.0000 | 0.0143 | 36136 |
| one_shot | fixed_sample | 1276 | 0.7267 | 0 | 0.0000 | 0.0156 | 84288 |
| one_shot | ebh | 1251 | 0.7124 | 0 | 0.0000 | 0.0115 | 84288 |
| one_shot | oracle | 1329 | 0.7568 | 0 | 0.0000 | 0.0222 | 0 |
| repaired | no_filter | 1717 | 1.0000 | 219 | 1.0000 | 0.1013 | 0 |
| repaired | mixture | 1433 | 0.8346 | 1 | 0.0046 | 0.0109 | 27679 |
| repaired | fixed_sample | 1450 | 0.8445 | 0 | 0.0000 | 0.0126 | 82416 |
| repaired | ebh | 1419 | 0.8264 | 0 | 0.0000 | 0.0092 | 82416 |
| repaired | oracle | 1498 | 0.8725 | 0 | 0.0000 | 0.0193 | 0 |

## Paired repair comparison

- Improved certification-pool failure rate: `375`
- Unchanged: `1232`
- Worsened: `110`
- Bad one-shot to good repaired: `218`
- Good one-shot to bad repaired: `38`

## Theory checks

- Regret-bound violations: `0`
- Audit replay mismatches: `65`
- Maximum observed log regret: `1.3862943611198872`
- Maximum theoretical log-regret bound: `1.3862943611198906`

The finite-pool oracle uses the strict alternative `p_cert < 0.30`; candidates with
`p_cert >= 0.30` belong to the null. Aggregate empirical error is a diagnostic because
the theorem is a per-candidate anytime-valid guarantee.
