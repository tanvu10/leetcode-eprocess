# Method Specification: Certification Claim

This document defines the statistical claim for the next `leetcode-eprocess`
pipeline revision. It is intentionally narrow: the goal is to make the
certification result valid, reproducible, and easy to explain before running
new model experiments.

## Research Question

The first revised benchmark asks:

```text
Can an e-process certify a frozen LLM-generated program earlier than a
fixed-sample test while keeping the false-certification rate under control?
```

The benchmark separates this into three phases:

1. Search: generate and repair candidate code.
2. Certification: freeze one selected candidate and test it with a valid
   binomial e-process.
3. Audit: evaluate the frozen candidate on untouched held-out cases after
   certification is complete.

Only the certification phase makes a formal statistical claim.

## Certification Distribution

For each task `j`, split the generated local assertion cases into three
disjoint pools:

```text
search pool
certification pool
audit pool
```

The certification distribution for task `j` is:

```text
Draw one case uniformly with replacement from task j's certification pool.
```

For a frozen candidate program `c`, define:

```text
p_j(c) = P(candidate c fails a case drawn uniformly with replacement
           from task j's certification pool)
```

This is a finite-pool randomized distribution. It is not the official LeetCode
hidden-test distribution, and it is not a guarantee about all possible inputs.

## Hypotheses

Use the initial design values:

```text
q0 = 0.30
q1 = 0.10
alpha = 0.10
```

For a frozen candidate `c` on task `j`, the null hypothesis is:

```text
H0: p_j(c) >= q0
```

In words, the candidate is too unreliable on the certification distribution: it
fails at least 30% of certification-pool draws.

The design alternative is:

```text
H1: p_j(c) is near q1
```

In words, the e-process is tuned to gain evidence quickly when the candidate's
failure probability is near 10%. `q1` is a design point for power. Rejecting
`H0` does not prove that `p_j(c) <= q1`.

## Certification Sampling Rule

Certification samples are drawn with replacement from the certification pool.
This is required for the first corrected implementation because the current
batch e-value uses a binomial likelihood ratio.

For a batch of `m` certification draws:

```text
z = number of failed draws
```

Under the with-replacement sampling rule, `z` follows a binomial sampling model
for a fixed candidate. The batch e-value is:

```text
e_t = (q1 / q0)^z * ((1 - q1) / (1 - q0))^(m - z)
```

The e-process capital starts at:

```text
M_0 = 1
```

and updates as:

```text
M_t = M_(t-1) * e_t
```

The stopping rule is:

```text
certify when M_t >= 1 / alpha
```

With `alpha = 0.10`, the certification threshold is:

```text
1 / alpha = 10
```

The first revision uses:

```text
batch size = 16
maximum batches = 3
maximum certification draws = 48
```

If the threshold is not crossed after 48 draws, the candidate is not certified.

## Meaning of a Certificate

A certificate means:

```text
The observed certification evidence rejects H0: p_j(c) >= 0.30
for the frozen candidate and the stated with-replacement certification
distribution.
```

A certificate does not mean:

- the code is perfectly correct;
- the failure probability is definitely below 10%;
- the program will pass official LeetCode hidden tests;
- the program is certified for cases outside the defined certification
  distribution;
- the search phase has made a formal statistical claim.

## Search Is Diagnostic

The search phase may evaluate multiple candidate programs and may give the LLM
coarse feedback from search cases. Search cases may be reused because search is
not used for the final certificate.

The search phase answers only:

```text
Did limited feedback help produce a candidate that performs better on the
search pool?
```

The selected candidate must be frozen before certification begins. Once
certification starts, the code, thresholds, batch size, maximum rounds, and
sampling rule must not change based on observed certification results.

## Audit Is Held-Out Measurement

The audit pool is untouched by search, candidate selection, certification, and
stopping. After the procedure ends, evaluate the frozen candidate once on every
audit case.

The audit result is a held-out empirical measurement. It is useful for reporting
whether certified programs also look good outside the certification draws, but
it is not a perfect oracle for the true failure probability. Report audit
failure rates with uncertainty, especially when the audit pool is small.

## Implementation Contract

The implementation should enforce and log:

- disjoint search, certification, and audit pools;
- the exact split seed and task ID used to create the pools;
- frozen candidate identity before certification starts;
- with-replacement certification draw sequence;
- every sampled certification case ID, including repeats;
- total certification draws and unique certification cases;
- certification failures, final log-capital, final e-value, and stopping reason;
- audit failures and audit total after certification is complete;
- task/API/execution failures as first-class outcomes.

Do not run new model experiments until this contract is implemented and the
no-API simulation verifies the planned stopping rule.
