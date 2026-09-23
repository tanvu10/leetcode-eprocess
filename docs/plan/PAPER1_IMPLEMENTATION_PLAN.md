# Paper 1 Implementation Plan
## Mixture e-Process Reliability Certification for LLM-Generated Code

This document is the implementation roadmap for **Paper 1** in the `leetcode-eprocess` repository.

The purpose of this plan is to extend the current working pipeline from a **single fixed alternative \(q_1\)** to a **mixture e-process over multiple \(q_1\) values**, while preserving the existing candidate-generation, testing, and certification pipeline.

The implementation should be done **step by step**, with each stage tested before moving on. The main priority is statistical correctness and reproducibility. Avoid large refactors unless they are necessary.

---

# 1. Paper 1 Goal

The current pipeline certifies a fixed candidate using one fixed betting alternative \(q_1\).

The Paper 1 extension should answer:

> Can we obtain an anytime-valid reliability certificate without knowing in advance which \(q_1\) will be efficient?

The null hypothesis is

\[
H_0: p \ge q_0,
\]

where \(p\) is the true failure probability of a frozen candidate under a clearly defined target test distribution.

The alternative is

\[
H_1: p < q_0.
\]

For one fixed \(q_1 < q_0\), the current process uses the likelihood-ratio e-factor

\[
L_t(q_1)
=
\left(\frac{q_1}{q_0}\right)^{Y_t}
\left(\frac{1-q_1}{1-q_0}\right)^{1-Y_t},
\]

where

\[
Y_t =
\begin{cases}
1, & \text{test fails},\\
0, & \text{test passes}.
\end{cases}
\]

The fixed-\(q_1\) e-process is

\[
E_t(q_1)
=
\prod_{i=1}^{t} L_i(q_1).
\]

Paper 1 will extend this to

\[
E_t^{\text{mix}}
=
\sum_{k=1}^{K} w_k E_t(q_k),
\]

where

\[
q_k < q_0,
\qquad
w_k > 0,
\qquad
\sum_{k=1}^{K} w_k = 1.
\]

The important implementation principle is:

> **The same candidate and the same certification observations must be reused for every \(q_k\) and for the mixture.**

The expensive parts are LLM generation and program execution. The multiple \(q_1\) calculations are cheap statistical post-processing.

---

# 2. Scope of Paper 1

Paper 1 should focus on the **certification problem for a frozen candidate**.

The pipeline may still use the existing search/repair procedure to generate a candidate, but once a candidate is selected, the certification analysis should treat that candidate as fixed.

The Paper 1 statistical comparison should include:

1. Fixed-\(q_1\) e-processes.
2. Mixture e-process.
3. Best fixed grid component as an oracle comparator.
4. Continuous oracle \(q=p\) in synthetic simulation only.
5. Fixed-sample exact binomial test as a baseline.

Adaptive candidate repair during certification should **not** be added to Paper 1. That belongs to a later paper.

Adaptive test selection should also **not** be added to Paper 1. That belongs to a later paper.

---

# 3. Existing Code to Preserve

The current project already contains the major pieces needed for Paper 1.

Important existing components include:

- `src/leetcode_eprocess/config.py`
- `src/leetcode_eprocess/evalues.py`
- `src/leetcode_eprocess/procedure.py`
- `src/leetcode_eprocess/experiment.py`
- `src/leetcode_eprocess/simulation.py`
- `scripts/simulate_certification.py`
- `scripts/run_experiment_arms.py`
- `scripts/analyze_run.py`
- `tests/test_evalues.py`
- `tests/test_simulation.py`
- `tests/test_experiment_arms.py`

The goal is to extend these components rather than replace them.

---

# 4. Development Rules

Follow these rules throughout implementation.

## 4.1 Make one small change at a time

Each major step below should ideally correspond to one clear commit.

Example commit sequence:

```text
support q1 grid and mixture weights in config
add log-sum-exp mixture e-process utilities
add mixture e-process unit tests
extend certification simulation to multiple q1 values
store reusable certification outcome paths
add offline multi-q1 certification analysis
record component and mixture crossing times
add Paper 1 result tables
add Paper 1 analysis plots
```

Do not combine all Paper 1 changes into one large commit.

## 4.2 Preserve backward compatibility

A grid with one component

\[
K=1,
\qquad
q_1=0.10,
\qquad
w_1=1
\]

must reproduce the current single-\(q_1\) behavior.

This should become a regression test.

## 4.3 Work in log space

Do not compute long products directly.

Maintain

\[
\ell_t(q_k)
=
\log E_t(q_k)
\]

and

\[
\ell_t^{\text{mix}}
=
\log E_t^{\text{mix}}.
\]

Use a numerically stable `logsumexp` implementation for the mixture.

## 4.4 Separate program execution from statistical stopping

For benchmark experiments, do not physically stop producing observations when one method crosses its threshold.

Instead:

1. Generate a full certification sequence up to \(T_{\max}\).
2. Execute the frozen candidate on the sequence once.
3. Store the resulting binary failure path.
4. Compute all methods on that path offline.
5. Record the first threshold-crossing time for each method.

This is necessary for fair stopping-time comparisons.

## 4.5 Never rerun the LLM for a different \(q_1\)

Changing

```text
q1_grid
mixture_weights
alpha
```

should not require another LLM call if the frozen candidate and certification outcome path already exist.

---

# 5. Phase 0 — Freeze the Current Pipeline

Before modifying the code:

1. Create a new development branch.

Suggested name:

```bash
git checkout -b paper1-mixture-eprocess
```

2. Run the current test suite.

```bash
pytest -q
```

3. Run one small existing certification experiment.

4. Save the output as a regression reference.

5. Record the current single-\(q_1\) configuration.

The purpose is to ensure that later changes do not silently alter the existing behavior.

### Completion criterion

Phase 0 is complete when:

- all current tests pass;
- one current run is saved;
- the exact current fixed-\(q_1\) output can be reproduced.

---

# 6. Phase 1 — Extend Configuration to Multiple \(q_1\) Values

## 6.1 Current concept

The current configuration has one value:

```yaml
evalues:
  alpha: 0.10
  q0: 0.30
  q1: 0.10
  initial_capital: 1.0
```

## 6.2 New configuration

Add support for:

```yaml
evalues:
  alpha: 0.10
  q0: 0.30

  q1_grid:
    - 0.02
    - 0.05
    - 0.10
    - 0.20

  mixture_weights:
    - 0.25
    - 0.25
    - 0.25
    - 0.25

  initial_capital: 1.0
```

The exact grid above is only an initial engineering grid. It is not yet the final Paper 1 grid.

The final grid may later be motivated by KL geometry.

## 6.3 Required validation

Add checks that:

\[
0 \le q_k < q_0
\]

for every \(q_k\),

\[
w_k > 0,
\]

and

\[
\sum_{k=1}^{K} w_k = 1.
\]

Also require:

```python
len(q1_grid) == len(mixture_weights)
```

Use a small numerical tolerance for the weight sum.

## 6.4 Backward compatibility

If an older config only contains

```yaml
q1: 0.10
```

internally normalize it to

```python
q1_grid = [0.10]
mixture_weights = [1.0]
```

### Tests to add

- valid single-component config;
- valid multi-component config;
- invalid \(q_k \ge q_0\);
- invalid negative weight;
- invalid weight sum;
- length mismatch.

### Completion criterion

The rest of the code can access:

```python
cfg["evalues"]["q1_grid"]
cfg["evalues"]["mixture_weights"]
```

for all configs.

---

# 7. Phase 2 — Add Mixture e-Process Primitives

Modify:

```text
src/leetcode_eprocess/evalues.py
```

The current fixed-\(q_1\) likelihood-ratio calculation should remain unchanged.

Add utilities for multiple components.

## 7.1 Component update

For a batch containing \(z_t\) failures among \(m_t\) tests:

\[
\Delta \ell_t(q_k)
=
z_t
\log\frac{q_k}{q_0}
+
(m_t-z_t)
\log\frac{1-q_k}{1-q_0}.
\]

Then:

\[
\ell_t(q_k)
=
\ell_{t-1}(q_k)
+
\Delta \ell_t(q_k).
\]

## 7.2 Stable mixture calculation

The mixture is

\[
E_t^{\text{mix}}
=
\sum_{k=1}^{K}
w_k e^{\ell_t(q_k)}.
\]

Therefore

\[
\ell_t^{\text{mix}}
=
\log
\sum_{k=1}^{K}
\exp\left(
\log w_k + \ell_t(q_k)
\right).
\]

Implement a stable function such as:

```python
def logsumexp(values: list[float]) -> float:
    ...
```

Then a function such as:

```python
def compute_log_mixture(
    component_log_values: list[float],
    weights: list[float],
) -> float:
    ...
```

## 7.3 Optional state object

A small state class may be useful:

```python
MixtureEProcessState
```

Possible fields:

```text
q0
q1_grid
weights
component_log_M
mixture_log_M
component_crossing_times
mixture_crossing_time
```

Keep this object simple.

Do not build an unnecessary framework.

### Completion criterion

Given one sequence of failures, the code can update all fixed components and the mixture in one call.

---

# 8. Phase 3 — Add Core Mathematical Unit Tests

Before changing the experiment pipeline, test the mathematics.

Modify or extend:

```text
tests/test_evalues.py
```

## 8.1 Single-component equivalence

For

\[
K=1,
\quad
w_1=1,
\]

verify:

\[
E_t^{\text{mix}}
=
E_t(q_1).
\]

This must hold numerically at every step.

## 8.2 Direct mixture identity

For moderate values where direct arithmetic is safe, verify:

\[
E_t^{\text{mix}}
=
\sum_{k=1}^{K} w_k E_t(q_k).
\]

## 8.3 Pathwise oracle-regret bound

For every component \(j\),

\[
E_t^{\text{mix}}
\ge
w_j E_t(q_j).
\]

Therefore:

\[
\log E_t(q_j)
-
\log E_t^{\text{mix}}
\le
-\log w_j.
\]

Test this numerically on many arbitrary binary paths.

For equal weights:

\[
\max_k \log E_t(q_k)
-
\log E_t^{\text{mix}}
\le
\log K.
\]

This test directly corresponds to one of the main Paper 1 theoretical results.

## 8.4 Log-space stability

Test sequences long enough that direct multiplication becomes unstable while log-space calculations remain finite.

### Completion criterion

All mixture mathematics is tested independently of the LLM and LeetCode pipeline.

---

# 9. Phase 4 — Upgrade the Synthetic Simulator First

Modify:

```text
src/leetcode_eprocess/simulation.py
scripts/simulate_certification.py
```

Do this **before** modifying the full LLM experiment.

The synthetic simulator is the safest environment for verifying statistical behavior.

## 9.1 New simulator input

Replace the single `q1` argument with:

```text
q1_grid
mixture_weights
```

while preserving support for the old single-\(q_1\) call if useful.

## 9.2 For every simulated sequence, compute

For each \(q_k\):

\[
\tau_k
=
\inf\left\{
t:
E_t(q_k)\ge\frac{1}{\alpha}
\right\}.
\]

For the mixture:

\[
\tau_{\text{mix}}
=
\inf\left\{
t:
E_t^{\text{mix}}\ge\frac{1}{\alpha}
\right\}.
\]

Also compute the best-grid oracle comparator:

\[
\tau_{\text{best-grid}}
=
\min_k \tau_k.
\]

## 9.3 Continuous oracle in simulation

Because the true \(p\) is known in synthetic data, also calculate the oracle process using

\[
q^\star=p.
\]

This gives:

\[
\tau_{\text{continuous-oracle}}.
\]

Do **not** use the continuous oracle as a deployable method.

It is only a theoretical benchmark.

## 9.4 Distinguish both oracle concepts

Always report separately:

```text
best_grid_oracle
continuous_oracle
```

The best grid oracle chooses among the finite candidate values.

The continuous oracle uses the true \(p\).

They are different.

---

# 10. Phase 5 — Add KL and Growth-Rate Diagnostics

Add helper functions for Bernoulli KL divergence:

\[
D_{\mathrm{KL}}(p\Vert q)
=
p\log\frac{p}{q}
+
(1-p)\log\frac{1-p}{1-q}.
\]

Handle boundary cases carefully.

For every simulation value of \(p\), compute:

\[
D_{\mathrm{KL}}(p\Vert q_0)
\]

and

\[
D_{\mathrm{KL}}(p\Vert q_k).
\]

Then compute the theoretical fixed-component expected log-growth rate:

\[
G(p,q_k)
=
D_{\mathrm{KL}}(p\Vert q_0)
-
D_{\mathrm{KL}}(p\Vert q_k).
\]

Also save the approximate stopping-time prediction:

\[
\tau_{\text{approx}}(q_k)
=
\frac{\log(1/\alpha)}
{G(p,q_k)}
\]

whenever \(G(p,q_k)>0\).

For the oracle:

\[
G(p,p)
=
D_{\mathrm{KL}}(p\Vert q_0).
\]

This simulation output will be useful while proving the stopping-time result.

---

# 11. Phase 6 — Upgrade Simulation Output

For every true failure probability \(p\), save at least:

```text
p_true
q0
alpha
q1_grid
mixture_weights

certification_probability_mix
mean_tau_mix
median_tau_mix

mean_tau_by_q1
median_tau_by_q1

mean_tau_best_grid
median_tau_best_grid

mean_tau_continuous_oracle
median_tau_continuous_oracle

noncertification_rate_mix
noncertification_rate_by_q1

kl_p_q0
kl_p_q1
growth_rate_by_q1
```

Also save the Monte Carlo standard error for null certification probabilities.

For

\[
p\ge q_0,
\]

verify empirically:

\[
P(\text{mixture certifies})
\le \alpha
\]

up to Monte Carlo error.

### Completion criterion

Synthetic simulation demonstrates that:

1. all fixed components remain valid;
2. the mixture remains valid;
3. the mixture behaves similarly to strong fixed components;
4. the regret bound holds pathwise;
5. stopping-time behavior matches theoretical intuition.

---

# 12. Phase 7 — Separate Certification Outcomes from Statistical Analysis

This is the most important experiment-pipeline refactor.

The current system should be changed conceptually from:

```text
execute batch
-> update one e-process
-> possibly stop
-> execute next batch
```

to:

```text
generate full certification sequence
-> execute candidate once
-> save binary outcome path
-> analyze all statistical methods offline
```

## 12.1 Store the outcome path

For each frozen candidate, create a file such as:

```text
certification/outcomes.jsonl
```

Each row should contain:

```json
{
  "draw_index": 1,
  "case_id": "case_001",
  "failure": 0
}
```

Possible additional fields:

```text
runtime_sec
exception_type
raw_result
sequence_seed
```

The main statistical field is:

```text
failure
```

## 12.2 Outcome path must be reusable

After the path exists, it must be possible to change:

```text
q1_grid
mixture_weights
alpha
```

and recompute the statistical results without executing the candidate again.

This is critical for reproducibility.

---

# 13. Phase 8 — Use Per-Test Statistical Updates

The current implementation often works with a batch count of failures.

For Paper 1 stopping-time analysis, prefer one binary update per test case:

\[
Y_t\in\{0,1\}.
\]

Then:

\[
\log L_t(q_k)
=
Y_t\log\frac{q_k}{q_0}
+
(1-Y_t)\log\frac{1-q_k}{1-q_0}.
\]

This allows exact crossing times:

```text
37 tests
```

instead of only:

```text
16, 32, 48, ...
```

Program execution may still happen in batches for efficiency.

The key is that the **statistical updates should be performed one observation at a time after the execution results are available**.

### Completion criterion

Every method has a first crossing time measured in individual test draws.

---

# 14. Phase 9 — Create an Offline Certification Analyzer

Create a reusable function or module that accepts:

```text
binary outcome path
q0
alpha
q1_grid
mixture_weights
```

and returns all statistical paths.

For every draw \(t\), save:

```text
draw_index
failure
cumulative_failures

component_log_M
mixture_log_M

best_component_q1
best_component_log_M

log_regret_to_best_grid
theoretical_log_regret_bound
```

The regret should be:

\[
R_t
=
\max_k \log E_t(q_k)
-
\log E_t^{\text{mix}}.
\]

For equal weights:

\[
R_t\le\log K.
\]

Also record first threshold-crossing times.

---

# 15. Phase 10 — Add Benchmark Mode and Operational Mode

Introduce a clear distinction.

## Benchmark mode

Used for Paper 1 experiments.

```yaml
certification:
  mode: benchmark
```

Behavior:

- evaluate the full certification path up to \(T_{\max}\);
- never stop execution just because one procedure crosses;
- record crossing times for all procedures.

## Operational mode

Used later for deployment-like experiments.

```yaml
certification:
  mode: operational
```

Behavior:

- stop once the chosen deployed procedure certifies.

Paper 1 should use **benchmark mode**.

---

# 16. Phase 11 — Define the Paper 1 Comparators

The real-data analysis should include the following.

## 16.1 Fixed components

For every grid point \(q_k\):

\[
E_t(q_k).
\]

Record:

```text
q1
certified
crossing_time
final_log_M
```

## 16.2 Mixture

\[
E_t^{\text{mix}}
=
\sum_k w_k E_t(q_k).
\]

Record:

```text
certified
crossing_time
final_log_M
```

## 16.3 Best fixed grid oracle

Define:

\[
\tau_{\text{best-grid}}
=
\min_k \tau_k.
\]

This is an oracle comparator.

It is **not** the deployed procedure.

Do not describe it as a valid post-hoc selection procedure.

## 16.4 Fixed-sample exact binomial test

Keep the existing exact binomial baseline.

Use the same certification observations when possible.

---

# 17. Phase 12 — Restructure Experiment Outputs

The current result format is primarily designed around one \(q_1\).

Paper 1 needs both task-level and method-level results.

## 17.1 Task-level table

Suggested columns:

```text
task_id
difficulty
model
seed

q0
alpha
q1_grid
mixture_weights

selected_candidate_id
search_attempts

mixture_certified
mixture_tau
mixture_final_log_M

best_grid_q1
best_grid_tau

fixed_sample_certified
fixed_sample_p_value

audit_failures
audit_total
audit_fail_rate

model_calls
tokens
cost
latency_sec
execution_time_sec
```

## 17.2 Long-format statistical table

Create a separate table with one row per task-method combination:

```text
task_id
model
method
q1
weight
certified
crossing_time
final_log_M
```

Possible `method` values:

```text
fixed_q1
mixture
fixed_sample
best_grid_oracle
```

The long format will simplify analysis and plotting.

---

# 18. Phase 13 — Add Paper 1 Analysis Outputs

Extend:

```text
scripts/analyze_run.py
```

or create a dedicated script:

```text
scripts/analyze_paper1.py
```

The analysis should generate summary tables for:

```text
certification rate
median crossing time
mean crossing time
noncertification rate
audit failure rate
difficulty
model
method
```

Also include component-level comparisons.

---

# 19. Phase 14 — Add Main Paper Figures

The first version of Paper 1 should aim to produce the following figures.

## Figure 1 — Null validity

Synthetic simulation:

\[
p
\quad\text{vs}\quad
P(\text{certification}).
\]

Include:

- fixed components;
- mixture;
- horizontal line at \(\alpha\);
- vertical line at \(q_0\).

Primary question:

> Under \(p\ge q_0\), does false certification remain below \(\alpha\)?

## Figure 2 — Stopping efficiency

Synthetic simulation:

\[
p
\quad\text{vs}\quad
\text{median or mean stopping time}.
\]

Include:

- each fixed \(q_k\);
- mixture;
- best-grid oracle;
- continuous oracle.

## Figure 3 — Mixture regret

Plot:

\[
R_t
=
\max_k \log E_t(q_k)
-
\log E_t^{\text{mix}}.
\]

Overlay the theoretical bound:

\[
\log K
\]

for equal weights.

## Figure 4 — Example evidence paths

For one or two representative tasks, plot:

\[
\log E_t(q_1),\ldots,\log E_t(q_K),
\log E_t^{\text{mix}}.
\]

Include the certification boundary:

\[
\log(1/\alpha).
\]

## Figure 5 — Real benchmark summary

For GPT-5 nano:

- certification rate;
- stopping time;
- audit failure rate;
- task difficulty;
- fixed components versus mixture.

---

# 20. Phase 15 — Smoke Test Without API Calls

Before using GPT-5 nano:

1. Use the reference provider or already stored candidate code.
2. Select approximately 5–10 tasks.
3. Generate certification outcome paths.
4. Run all fixed components and the mixture.
5. Verify manually that:

\[
E_t^{\text{mix}}
=
\sum_k w_k E_t(q_k).
\]

6. Verify:

\[
R_t
\le
-\log w_{k^\star}.
\]

7. Verify changing the \(q_1\) grid does not change the candidate or execution results.

### Completion criterion

The full Paper 1 statistical pipeline works with zero LLM API cost.

---

# 21. Phase 16 — Run a Serious Synthetic Study

Before the main GPT experiment, run a large Monte Carlo study.

The final grid depends on the chosen \(q_0\).

For example, if later:

\[
q_0=0.10,
\]

a possible \(p\)-grid might be:

\[
0,\;
0.005,\;
0.01,\;
0.02,\;
0.04,\;
0.06,\;
0.08,\;
0.10,\;
0.12,\;
0.15.
\]

Use enough repetitions to estimate null certification rates precisely.

At each \(p\), compare:

```text
fixed q1 components
mixture
best grid oracle
continuous oracle
```

This study should be completed before the expensive full LLM benchmark.

---

# 22. Phase 17 — GPT-5 Nano Pilot

Do not start with the entire dataset.

Start with approximately:

\[
20\text{–}30
\]

tasks.

Freeze:

```text
model
prompt
temperature
seed
q0
alpha
q1_grid
weights
Tmax
search procedure
```

The pilot is for engineering validation.

Check:

```text
API failures
bad tasks
execution failures
candidate-selection behavior
certification path lengths
failure-rate distribution
runtime
cost
output correctness
```

Do not tune the method task-by-task.

---

# 23. Phase 18 — Freeze the Main Paper Configuration

After the pilot, create:

```text
configs/paper1_gpt5_nano.yaml
```

This configuration should contain all settings needed to reproduce the main experiment.

Include at least:

```yaml
llm:
  model: gpt-5-nano

sampling:
  split_seed: ...

evalues:
  alpha: ...
  q0: ...
  q1_grid: [...]
  mixture_weights: [...]

certification:
  mode: benchmark
  max_draws: ...
```

Also record:

```text
prompt version
dataset version
number of tasks
difficulty sampling rule
search parameters
execution timeout
```

Commit this config **before** the main run.

---

# 24. Phase 19 — Run the Full GPT-5 Nano Experiment

For each task:

1. Load the problem and splits.
2. Run the existing candidate search procedure.
3. Select the best candidate.
4. Freeze the candidate.
5. Construct the certification sequence.
6. Execute the frozen candidate once over the full sequence.
7. Save the binary outcome path.
8. Compute every fixed-\(q_1\) process.
9. Compute the mixture process.
10. Record every crossing time.
11. Compute the fixed-sample baseline.
12. Run the held-out audit.
13. Save all raw and summarized outputs.

The important architecture is:

```text
LLM candidate generation
        |
        v
candidate search
        |
        v
freeze candidate
        |
        v
one certification execution path
        |
        +-------------------------+
        |                         |
        v                         v
fixed q1 processes          mixture process
        |                         |
        +-----------+-------------+
                    |
                    v
             stopping analysis
                    |
                    v
                audit
```

---

# 25. Phase 20 — Main Statistical Checks After the Run

Before interpreting model performance, verify the pipeline itself.

## Check 1

For every task and time:

\[
E_t^{\text{mix}}
=
\sum_k w_k E_t(q_k).
\]

## Check 2

For every task and time:

\[
\max_k\log E_t(q_k)
-
\log E_t^{\text{mix}}
\le
-\log w_{k^\star}.
\]

For equal weights:

\[
\le\log K.
\]

## Check 3

Single-component mixture reproduces the old single-\(q_1\) implementation.

## Check 4

Changing the \(q_1\) grid offline does not change the stored outcome path.

## Check 5

No audit observations are used during candidate search or certification.

---

# 26. Phase 21 — Only Then Add Other Models

After GPT-5 nano is fully complete:

1. Keep the statistical pipeline unchanged.
2. Keep the dataset and split rules unchanged.
3. Keep \(q_0\), \(\alpha\), grid, weights, and \(T_{\max}\) unchanged unless there is a documented methodological reason.
4. Change only the model-related configuration.

Then repeat the exact same experiment for additional LLMs.

The purpose of additional models is to test generalization of the methodology, not to redesign the procedure.

---

# 27. Theoretical Results the Code Should Support

The code should directly correspond to the Paper 1 theory.

## Result 1 — Fixed-\(q_1\) validity

The code should support demonstrating:

\[
P_{p\ge q_0}
\left(
\sup_t E_t(q_1)
\ge
1/\alpha
\right)
\le
\alpha.
\]

The simulation should empirically confirm this.

## Result 2 — Mixture validity

The code should support:

\[
E_t^{\text{mix}}
=
\sum_k w_k E_t(q_k).
\]

Simulation should verify null calibration.

## Result 3 — Oracle comparison

The code should directly compute:

\[
R_t
=
\max_k\log E_t(q_k)
-
\log E_t^{\text{mix}}.
\]

The theoretical result is:

\[
R_t
\le
-\log w_{k^\star}.
\]

For equal weights:

\[
R_t\le\log K.
\]

## Result 4 — Stopping-time efficiency

The code should record:

\[
\tau_k,
\qquad
\tau_{\text{mix}},
\qquad
\tau_{\text{best-grid}},
\qquad
\tau_{\text{continuous-oracle}}
\]

in simulation.

This allows empirical study of:

\[
\frac{\tau_{\text{mix}}}
{\tau_{\text{best-grid}}}
\]

and possible asymptotic results.

---

# 28. What Not to Add Yet

Do not add the following to Paper 1 implementation unless absolutely necessary:

```text
adaptive q1 chosen using future outcomes
adaptive test-case selection
active learning
bandit test selection
candidate repair during certification
continuous mixture integration
multiple candidate switching
complex Bayesian priors
large software abstractions
```

These may become later papers or extensions.

The first goal is a clean and defensible finite-grid mixture result.

---

# 29. Recommended Codex Task Order

Give Codex one task at a time.

## Task 1

> Update the configuration system to support `q1_grid` and `mixture_weights`, preserving backward compatibility with the current scalar `q1`. Add config validation and tests. Do not modify experiment behavior yet.

## Task 2

> Add numerically stable finite-mixture e-process utilities in `evalues.py`. Keep the current fixed-\(q1\) functions unchanged. Add unit tests for single-component equivalence, direct mixture identity, and the pathwise log-regret bound.

## Task 3

> Extend the synthetic certification simulator to evaluate every fixed \(q1\) component and the finite mixture on the same Bernoulli sequence. Record first crossing times for all methods. Do not modify the LLM experiment yet.

## Task 4

> Add Bernoulli KL-divergence and expected log-growth diagnostics to the simulation outputs, including the continuous oracle \(q=p\).

## Task 5

> Refactor certification execution so a frozen candidate can be evaluated once on a full predetermined certification sequence and the binary outcome path is saved independently of any e-process stopping rule.

## Task 6

> Add an offline certification analyzer that consumes the stored binary outcome path and computes all fixed-\(q1\) e-process paths, the mixture path, crossing times, best-grid oracle statistics, and regret diagnostics.

## Task 7

> Add benchmark mode so certification execution always reaches \(T_{\max}\), while still recording when each method would have stopped.

## Task 8

> Extend experiment result files to include Paper 1 task-level outputs and long-format method-level outputs.

## Task 9

> Extend the analysis script to summarize certification rate, stopping time, regret, and audit failure rate by method and difficulty.

## Task 10

> Add plotting utilities for the main Paper 1 figures.

## Task 11

> Run all tests and a no-API smoke test using the reference provider.

## Task 12

> Run the large synthetic Bernoulli validation experiment.

## Task 13

> Run a 20–30 task GPT-5-nano pilot.

## Task 14

> Freeze `configs/paper1_gpt5_nano.yaml`.

## Task 15

> Run the full GPT-5-nano benchmark.

Do not move to the next task until the current task passes tests and the output has been inspected.

---

# 30. Definition of Done for Paper 1 Pipeline

The Paper 1 implementation is complete when all of the following are true.

### Statistical implementation

- [ ] arbitrary finite \(q_1\) grids are supported;
- [ ] arbitrary valid mixture weights are supported;
- [ ] fixed components are computed in log space;
- [ ] mixture is computed using stable log-sum-exp;
- [ ] single-component mixture reproduces the current pipeline;
- [ ] all first crossing times are recorded;
- [ ] best-grid oracle is computed;
- [ ] continuous oracle is available in simulation;
- [ ] regret is computed and verified.

### Experimental design

- [ ] candidate is frozen before certification;
- [ ] certification sequence is fixed;
- [ ] candidate execution is performed once per certification path;
- [ ] raw binary outcomes are saved;
- [ ] all statistical methods reuse the same path;
- [ ] benchmark mode does not stop data generation early;
- [ ] audit data remain held out.

### Simulation

- [ ] null validity is checked;
- [ ] mixture validity is checked;
- [ ] stopping times are recorded;
- [ ] KL growth rates are reported;
- [ ] oracle comparisons are reported.

### Real benchmark

- [ ] GPT-5 nano pilot completes;
- [ ] main config is frozen;
- [ ] full GPT-5 nano run completes;
- [ ] per-task raw outcomes are retained;
- [ ] component-level results are retained;
- [ ] mixture results are retained;
- [ ] fixed-sample baseline results are retained;
- [ ] audit results are retained.

### Paper outputs

- [ ] validity figure;
- [ ] stopping-time efficiency figure;
- [ ] regret figure;
- [ ] representative e-process trajectory figure;
- [ ] real benchmark summary table;
- [ ] reproducible config and seeds.

---

# 31. Final Research Workflow

The intended workflow for the next stage of the project is:

```text
study e-value theory
        |
        v
prove fixed-q1 validity
        |
        v
prove mixture validity
        |
        v
prove oracle-regret bound
        |
        v
study stopping-time result
        |
        +--------------------+
        |                    |
        v                    v
synthetic simulation    implement pipeline
        |                    |
        +---------+----------+
                  |
                  v
          GPT-5 nano pilot
                  |
                  v
          freeze protocol
                  |
                  v
        full GPT-5 nano run
                  |
                  v
          analyze Paper 1
                  |
                  v
        add other LLM models
```

The theory and implementation should develop together.

The code should be used to check understanding of the theory, but simulation should never replace proof.

The final Paper 1 story should remain simple:

\[
\boxed{
\text{unknown efficient }q_1
\rightarrow
\text{finite mixture e-process}
\rightarrow
\text{anytime validity}
\rightarrow
\text{bounded oracle regret}
\rightarrow
\text{small stopping-time cost}
\rightarrow
\text{LLM code reliability application}
}
\]

That is the scope to preserve while implementing the project.
