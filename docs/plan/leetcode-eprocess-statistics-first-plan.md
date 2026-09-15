# Statistics-First Plan for `leetcode-eprocess`

## Main decision

The next version should answer one simple research question:

> Can an e-process certify a frozen LLM-generated program earlier than a fixed-sample test while keeping the false-certification rate under control?

For now, do not add multiple grader policies, advanced conformal machinery, complicated prompt experiments, or many stopping rules. The first priority is to make the statistical logic correct and easy to explain.

The revised pipeline will have three clearly separated phases:

1. **Search:** The LLM generates and repairs code. No formal statistical claim is made here.
2. **Certification:** The selected code is frozen and tested using a valid binomial e-process.
3. **Audit:** A final untouched set of cases measures held-out performance after the certificate decision.

---

## Phase 1: Write down the exact statistical claim

For task `j`, let:

```text
p_j = probability that the frozen program fails when a case is drawn
      uniformly with replacement from its held-out certification pool
```

Use the same initial hypotheses:

```text
H0: p_j >= 0.30     the program is too unreliable
H1: p_j is near 0.10
alpha = 0.10
```

The certificate means only:

> The observed certification evidence rejects the claim that the frozen program's failure rate is 30% or higher on the defined certification distribution.

It does not mean that the code is perfectly correct, that its failure rate is definitely below 10%, or that it will pass official LeetCode hidden tests.

The audit pool is an independent held-out measurement of the final program. It is useful for estimating whether certified programs also look good outside the certification draws, but it is not the literal truth of the certification-pool claim. Report audit results as a held-out proxy with uncertainty.

### Why use sampling with replacement first?

Sampling certification cases **with replacement** makes each draw independent from the same finite distribution. The resulting failure count follows the binomial model used by the current e-value formula.

This is the simplest valid repair to the current mismatch. A repeated case is allowed under this design and is statistically valid, although it is computationally inefficient. Record both total draws and unique cases so the amount of repetition is visible.

A more efficient without-replacement or hypergeometric e-process can be a later extension. Do not implement it in the first revision.

### Completion check

Create a short method document stating:

- the definition of `p_j`;
- `H0`, `H1`, and `alpha`;
- why certification samples with replacement;
- what a certificate does and does not mean;
- that search results are diagnostic rather than inferential.

Phase 1 deliverable: [`docs/method_certification_claim.md`](../method_certification_claim.md).

Do not proceed to model experiments until this statement is fixed.

---

## Phase 2: Replace the two-way split with three pools

For every problem, randomly divide its generated cases using a saved seed:

```text
40% search
30% certification
30% audit
```

Each case must belong to exactly one pool.

### Search pool

The LLM may receive feedback based only on search cases. Search cases may be reused during repair because no final statistical claim is made from search performance.

Use one fixed search panel for all attempts on a task. This makes candidate comparisons fair because every attempt is evaluated on the same cases.

### Certification pool

The certification pool stays completely hidden during search. Once a candidate is selected and frozen, draw certification cases uniformly with replacement from this pool.

### Audit pool

The audit pool is not used for prompting, candidate selection, certification, or stopping. After the complete procedure ends, evaluate the frozen candidate once on every audit case.

The audit result should be described as held-out empirical performance. Do not treat a small audit pool as a perfect oracle for the true failure probability.

### Required split checks

Add tests confirming that:

- the three pools do not overlap;
- their union contains every available case;
- the same seed recreates the same split;
- different task IDs do not accidentally receive identical randomization;
- certification and audit case IDs never appear in an LLM prompt or search feedback.

---

## Phase 3: Simplify the search logic

Remove inferential language from the search phase. The search e-process may be deleted or retained only as an exploratory diagnostic, but it must not be called a certificate.

Use this simple procedure:

1. Ask for an initial solution.
2. Evaluate it on the fixed search panel.
3. Give the model only the number and categories of failures.
4. Allow at most two repairs, for a maximum of three model attempts.
5. Stop early if an attempt has zero failures on the search panel.
6. Select the candidate with the fewest search failures.
7. If candidates tie, select the earlier attempt. This rule is simple and reproducible.

Do not run a second “confirmation” on the same deterministic search cases. Repeating the same code on the same cases gives no new information.

The search phase answers only:

> Did limited feedback help the model produce a candidate that performs better on the search panel?

The certification and audit phases determine whether that improvement generalizes.

---

## Phase 4: Correct the certification e-process

Freeze the selected candidate before looking at any certification result.

Use:

```text
batch size = 16
maximum batches = 3
maximum certification draws = 48
q0 = 0.30
q1 = 0.10
alpha = 0.10
initial capital M_0 = 1
```

For each batch, calculate:

```text
e_t = (q1/q0)^z * ((1-q1)/(1-q0))^(m-z)
M_t = M_(t-1) * e_t
```

Stop and certify when:

```text
M_t >= 1/alpha = 10
```

Otherwise stop after 48 draws without certification.

### Important implementation rules

- Draw case indices randomly with replacement.
- Save the seed and every sampled case ID.
- Never change the code after certification begins.
- Never change `q0`, `q1`, `alpha`, batch size, or maximum rounds after seeing results.
- Accumulate `log(M)` rather than repeatedly multiplying raw values, preventing overflow and underflow.
- Save the stopped e-value even when the threshold is crossed early.
- Report total draws, unique cases, failures, final e-value, and stopping reason.

---

## Phase 5: Add a no-API statistical simulation

Before spending money on model calls, simulate the certification procedure.

Use failure probabilities:

```text
p = 0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60
```

For each value, simulate at least 50,000 certification sequences using the exact planned stopping rule.

Report:

- probability of certification;
- average number of tests used;
- median number of tests used;
- probability of stopping after 16, 32, and 48 draws.

### Required statistical result

For every simulated `p >= 0.30`, the estimated probability of false certification should be no greater than `alpha = 0.10`, allowing for small Monte Carlo error.

At `p = 0.10`, certification power should be high. The earlier review estimated approximately 92% power under the ideal three-batch design, so the simulation should be near that value.

If this calibration check fails, stop and fix the sampler or e-value calculation before using an LLM.

---

## Phase 6: Run only three experimental arms

To understand whether repair and e-process stopping are useful, begin with three arms.

### Arm A: One-shot baseline

- Generate one solution.
- Do not give repair feedback.
- Evaluate the final solution on the audit pool.

This measures ordinary `pass@1` performance.

### Arm B: Repair plus fixed-sample certification

- Use the three-attempt search procedure.
- Freeze the selected candidate.
- Generate one prespecified sequence of 48 certification draws with replacement.
- Evaluate all 48 certification draws.
- Use a one-sided exact binomial test of `H0: p >= 0.30` at `alpha = 0.10`.
- Evaluate the final candidate on the audit pool.

This is the fixed-sample comparison.

### Arm C: Repair plus e-process certification

- Use the same searched candidate as Arm B, or equivalently rerun the same deterministic search procedure with the same task, model output, and seed.
- Use the same prespecified sequence of 48 certification draws as Arm B.
- Use the e-process with batches of 16 and early stopping.
- Evaluate the final candidate on the audit pool.

Arms B and C should use matched tasks, model settings, model outputs, selected candidates, and certification draw sequences. Their main difference is fixed-sample versus anytime certification.

This comparison answers:

> Does the e-process reach similar reliability decisions while using fewer certification tests?

Do not add more arms until these three work correctly.

---

## Phase 7: Define the results before running the experiment

Status: implemented for the experiment harness. The three-arm runner now writes one normalized result row per `task × experimental arm × random seed` to:

- `task_arm_seed_results.jsonl`
- `task_arm_seed_results.csv`

Create one table row for each combination of:

```text
task × experimental arm × random seed
```

Record:

- task ID and difficulty;
- model and seed;
- API/task status;
- number of model calls;
- search failures by attempt;
- selected attempt;
- certification draws and unique cases;
- certification failures;
- final e-value or fixed-sample p-value;
- certificate decision;
- audit failures and audit total;
- tokens, cost, latency, and execution time.

### Primary outcome measures

Keep the main report limited to:

1. **Audit failure rate:** performance on untouched audit cases.
2. **Certified high-audit-failure rate:** certified tasks whose audit failure rate is at least 30%, reported as a noisy held-out proxy rather than a perfect false-certificate label.
3. **Certificate rate:** proportion of tasks certified.
4. **Repair gain:** difference between one-shot and repaired final audit performance.
5. **Certification cost:** average number of certification tests used.
6. **Task/API error rate:** proportion of tasks lost to infrastructure problems.

Report results separately for Medium and Hard tasks, followed by an overall weighted summary.

Use paired bootstrap confidence intervals across tasks for differences between arms. This is simpler to explain than a complicated regression model and respects the matched-task design.

### Current implementation note

The results table currently includes the planned columns for tokens, cost, latency, and execution time, but these are recorded as empty values until the OpenAI provider stores usage and timing metadata per attempt. This is acceptable for the no-API/reference smoke runs, but should be filled before the paid model experiment.

---

## Phase 8: Handle many tasks without making a false global claim

When hundreds of tasks are tested, per-task `alpha = 0.10` does not mean that the entire collection has a 10% error rate.

Use two reporting layers:

1. Report the raw per-task e-values and nominal threshold crossings for transparency.
2. If publishing a final list of certified programs, apply e-BH at a prespecified 10% false discovery rate to the stopped e-values.

Do not describe the raw number of threshold crossings as a globally 90%-reliable set.

The multiple-testing step should be performed only after the individual e-values have been produced. It does not change the search or per-task certification procedure.

---

## Phase 9: Expand the LeetCode dataset after the core logic works

Status: implemented in the dataset builder. The original sampled mode remains available. The source-test-only expanded benchmark is:

```bash
python scripts/build_dataset.py --data-root data_expanded --all-eligible
```

The larger train+test benchmark is:

```bash
python scripts/build_dataset.py --data-root data_all_splits --all-eligible --all-source-splits
```

This produced 1,812 usable tasks on the cached Hugging Face snapshot:

```text
Medium: 1,227
Hard:     585
train:  1,660
test:     152
```

The reference-cleaned version is now recommended for large runs:

```bash
python scripts/clean_dataset_by_reference.py \
  --source-data-root data_all_splits \
  --dest-data-root data_all_splits_clean \
  --overwrite
```

This removed 35 tasks whose saved reference solution failed or timed out on the generated local cases, leaving 1,777 clean tasks:

```text
Medium: 1,210
Hard:     567
train:  1,626
test:     151
```

Use `configs/gpt5_nano_all_splits_clean.yaml` for runs against this cleaned expanded pool.

Continue using `newfacade/LeetCodeDataset`, but do not expand the dataset until the three-way split, certification sampler, audit evaluation, simulation suite, and three-arm pilot harness are working on the existing dataset.

After that, remove the fixed limit of 80 Medium and 80 Hard tasks. Add a builder option such as:

```text
--all-eligible
```

The expanded benchmark should:

- use every eligible single-function Medium and Hard task from the source test split;
- require at least 60 generated assertion cases per task;
- exclude unsupported helper/design problems for now;
- avoid train-split fallback problems in the primary benchmark;
- save every inclusion and exclusion reason;
- keep difficulty, date, tags, case count, and source split in the manifest.

Easy tasks can be added as a separate stratum later. Do not mix Easy, Medium, and Hard into one undifferentiated average because a model may nearly always solve Easy tasks and rarely solve Hard tasks.

### Why the minimum number of cases matters

With a 40/30/30 split, 60 cases produce approximately:

```text
24 search cases
18 certification cases
18 audit cases
```

Certification can still make 48 draws because it samples with replacement. Tasks with more cases will have fewer repeats and a stronger audit set. Because small audit pools are noisy, report audit uncertainty and avoid strong per-task truth labels from audit alone.

Do not force a particular final task count. The number should be “all tasks satisfying the prespecified eligibility rules,” not an arbitrary target such as 160, 300, or 500.

---

## Phase 10: Run the work in manageable stages

### Stage 1: Logic-only validation

- Implement three-way splitting.
- Implement with-replacement certification sampling.
- Simplify search.
- Add audit evaluation.
- Add the simulation suite.
- Add the three experimental arms and a tidy task-arm-seed results table.
- Run unit tests.

No model API calls.

### Stage 2: Reference-solution check

Run 10 Medium and 10 Hard reference solutions through the entire pipeline.

Expected result: nearly all should have zero audit failures and should certify quickly. Any failure probably indicates a dataset, runner, or split problem.

### Stage 3: Small model pilot

Run:

```text
20 Medium tasks
20 Hard tasks
one model
one seed
three experimental arms
```

Review calibration, API failures, output tables, and cost. Do not interpret this as the final study.

### Stage 4: Dataset expansion

Add `--all-eligible`, rebuild the manifest with inclusion/exclusion reasons, and re-run the no-API validation checks on the expanded dataset.

### Stage 5: Medium benchmark

Run approximately 100 Medium and 100 Hard tasks if that many eligible tasks exist. Use at least two random seeds.

### Stage 6: Full benchmark

Run all eligible tasks with the final locked configuration and three seeds if the budget allows.

Do not change prompts, thresholds, split fractions, or analysis rules after the full run starts.

---

## Engineering work to postpone

The following issues matter, but they should not distract from the statistical redesign:

- advanced containers and cross-platform sandbox infrastructure;
- multiple grader policies;
- adaptive choices of `q1`;
- LiveCodeBench or other benchmark families;
- large prompt factorial experiments;
- multiple programming languages;
- elaborate dashboards.

Before any model-generated code is executed, make one minimal safety fix: run candidate subprocesses with an explicit minimal environment that does not include `OPENAI_API_KEY`. Full network, memory, CPU, and process isolation can follow after the statistics-first pilot.

---

## Exact implementation order for Codex

When Codex begins making repository changes, use this order and complete one step before starting the next:

1. Add a new method specification document.
2. Change dataset splits from search/certification to search/certification/audit.
3. Add split validation tests.
4. Simplify search and fix deterministic tie-breaking.
5. Change certification sampling to with replacement.
6. Accumulate e-process capital in log space.
7. Add untouched audit evaluation.
8. Build and pass the statistical simulation suite.
9. Add the three experiment arms.
10. Make Arms B and C reuse the same frozen candidate and 48 certification draw sequence.
11. Produce one tidy task-arm-seed results table.
12. Run the reference check.
13. Run the 40-task pilot.
14. Add `--all-eligible` dataset construction only after the pilot harness works.
15. Review the pilot before authorizing the larger study.

Every step should have its own descriptive Git commit. Do not combine the full redesign into one commit.

---

## Definition of success

The redesign is ready for a larger model experiment only when:

- search, certification, and audit pools are disjoint;
- the candidate is frozen before certification;
- certification draws are IID with replacement;
- simulation shows false certification at or below 10% for every `p >= 0.30`;
- the audit pool is never used for search or stopping;
- audit results are reported as held-out empirical performance with uncertainty, not as a perfect oracle;
- the reference-solution pipeline works;
- the three experimental arms use matched tasks, seeds, selected candidates, and certification draw sequences where applicable;
- task/API failures remain in the reported denominator;
- the full configuration and analysis rules are locked before the large run.

At that point, the research claim becomes understandable and defensible:

> The e-process is being tested as a way to reduce certification cost for adaptively repaired LLM programs while maintaining a prespecified false-certification guarantee under a clearly defined randomized test distribution.
