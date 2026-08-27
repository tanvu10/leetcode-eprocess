# Method: E-Process Certification for LLM-Generated Code

This project tests whether an e-process can be used as a simple statistical layer on top of LLM code generation. The main question is not only whether a model can produce code that passes tests, but whether the final code has enough evidence to reject the claim that it is a high-failure solution.

The benchmark is based on LeetCode-style Python programming tasks. Each task has a problem statement, starter code, a required entry point such as `Solution().methodName`, generated assertion tests, and a reference solution. The model writes candidate Python code. The pipeline evaluates that code on sampled test cases and updates an e-process from the observed number of failures.

## What We Want To Test

For each task, we want to measure two things:

1. Whether search improves the model's code.
2. Whether the final selected code can be statistically certified against a bad failure-rate threshold.

These are different questions. A model can improve during search but still remain unreliable. A model can also pass one small batch by luck. The e-process gives a way to track evidence over sampled batches while controlling the risk of falsely certifying a bad candidate.

## Failure Probability

For a fixed task and a fixed candidate program, imagine drawing a hidden test case from the task's test distribution. Define:

```text
p = P(candidate fails a test case)
```

In this local benchmark, the true LeetCode hidden-test distribution is unknown. The generated local tests are used as the reproducible test pool. When `scripts/analyze_run.py --full-eval` is used, the script evaluates the selected candidate on all local generated tests and reports an empirical failure rate. That is the closest local proxy for the candidate's true failure probability.

## Hypotheses

The e-process is built around two failure-rate values:

```text
q0 = bad failure-rate threshold
q1 = target good failure-rate
```

The default config uses:

```text
q0 = 0.30
q1 = 0.10
```

The null hypothesis is:

```text
H0: p >= q0
```

In words: the candidate is bad or not reliable enough, because it fails at least 30% of cases.

The design alternative is:

```text
H1: p is around q1
```

In words: the candidate is close to a good target, failing around 10% of cases.

Crossing the e-process threshold gives evidence against `H0`. It does not prove that `p <= q1`. The value `q1` is used to build a powerful likelihood-ratio update for candidates near the target quality level.

## One-Batch E-Value

For one sampled batch, let:

```text
m      = number of sampled test cases in the batch
z_fail = number of failed test cases in the batch
```

The batch failure count is modeled with a binomial likelihood ratio:

```text
e_t = Bin(z_fail; m, q1) / Bin(z_fail; m, q0)
```

The binomial coefficient cancels, so:

```text
e_t =
  (q1 / q0)^z_fail
  *
  ((1 - q1) / (1 - q0))^(m - z_fail)
```

If the candidate has few failures, `e_t` is usually greater than 1. If the candidate has many failures, `e_t` is usually less than 1.

Example with default values:

```text
q0 = 0.30
q1 = 0.10
m  = 16
```

If `z_fail = 0`, then:

```text
e_t = ((1 - 0.10) / (1 - 0.30))^16
    = (0.90 / 0.70)^16
    ≈ 55.8
```

This is strong evidence against the bad-failure-rate null. If `z_fail` is large, the e-value becomes small.

## E-Process Capital

The e-process capital starts at:

```text
M_0 = 1
```

After each batch:

```text
M_t = M_{t-1} * e_t
```

So the capital grows when the candidate repeatedly passes sampled tests, and shrinks when the candidate fails many sampled tests.

The stopping rule is:

```text
Stop and reject H0 when M_t >= 1 / alpha
```

With the default:

```text
alpha = 0.10
1 / alpha = 10
```

So if:

```text
M_t >= 10
```

then the pipeline rejects:

```text
H0: p >= 0.30
```

In plain language: there is enough sequential evidence to say the candidate does not look like a high-failure solution, under the sampled test process.

## Search Phase

The search phase lets the LLM improve its code.

For each task:

1. The model receives the problem statement, starter code, tags, and required entry point.
2. The candidate code is evaluated on a sample from the search test split.
3. The model receives only simple feedback, such as:

```text
Passed 3/8 sampled assertion tests. Failures: 5 assertion_failed.
```

The model does not see exact hidden inputs, expected outputs, or actual outputs. This is intentional. The goal is to test whether the model can repair code from limited feedback without leaking test cases.

The search phase records:

```text
attempt_001: z_fail / m
attempt_002: z_fail / m
attempt_003: z_fail / m
```

The best candidate is selected by the lowest number of failures, with runtime used as a secondary tie-breaker.

## Certification Phase

After search, the selected candidate is frozen. The model no longer edits the code.

The frozen candidate is evaluated on a separate certification split. This matters because search feedback can overfit to the search samples. Certification asks a cleaner question:

```text
Does the selected code still look reliable on tests that were not used during repair?
```

The certification phase has its own e-process capital starting from `M_0 = 1`. This makes certification evidence independent of the search-phase capital. A candidate may do poorly early in search, recover later, and still certify if the final frozen code performs well on certification tests.

## How To Read Results

The analysis script reports lines like:

```text
search: first 7/8 -> best 0/8 -> last 0/8
```

This means:

```text
first attempt failed 7 out of 8 sampled tests
best attempt failed 0 out of 8 sampled tests
last attempt failed 0 out of 8 sampled tests
```

If the certification line is:

```text
cert: first 0/16 -> best 0/16 -> last 0/16; final_M=55.8
```

then the frozen candidate passed the sampled certification batch. With the default `alpha=0.10`, `final_M=55.8` crosses the threshold `10`, so the certification phase rejects the bad-failure-rate null.

Aggregate results include:

```text
zero-best
```

Number of tasks where at least one attempt had zero sampled failures.

```text
mean first p_fail
```

Average sampled failure rate for the first attempt.

```text
mean best p_fail
```

Average sampled failure rate for the best attempt.

```text
threshold crossed
```

Number of tasks where the e-process capital crossed `1 / alpha`.

## What Counts As Success

A strong result has:

```text
search first p_fail high
search best p_fail low
certification p_fail low
certification M >= 1 / alpha
```

That means search helped, and the frozen candidate also had enough evidence on the certification split.

A weak result has:

```text
search improves, but certification p_fail remains high
```

This means the model may be improving locally but still not producing reliable final code.

## Limits Of The Method

The generated test cases are not the official LeetCode hidden tests. They are useful because they give a reproducible benchmark, but they are still an approximation.

The e-process controls evidence under the chosen sampling setup and hypotheses. It does not prove that a candidate is correct for all possible inputs.

The values `q0`, `q1`, `alpha`, and batch sizes affect the behavior. Larger certification batches give stronger evidence when the candidate is good, and they make false confidence less likely when the candidate is bad.

## Main Research Question

The central question is:

```text
Can an LLM, using only simple test-feedback counts, improve code enough that a separate certification e-process rejects a bad failure-rate null?
```

This lets us study not just final pass rates, but the whole process of search, repair, selection, and statistical certification.
