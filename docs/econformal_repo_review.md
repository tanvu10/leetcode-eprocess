# Deep research review: `leetcode-eprocess`

Date: 2026-08-27  
Audience: project owner and statistical/LLM-code-evaluation collaborators

## Executive answer

This repository is a solid prototype of an **adaptive LLM code-repair pipeline with likelihood-ratio e-process certification**. It is implementing the central idea in Sections 5.2-5.3 of your PDF: test a program on sampled cases, turn the failure count into a binomial likelihood-ratio e-value, multiply evidence over time, and stop at `1/alpha`.

It is **not yet conformal prediction in the usual sense**. There are no conformal prediction sets, calibration-score ranks, or conformal p/e-values over labels. The best description is “an LR e-process inspired by e-conformal work, applied to LLM code reliability.” This distinction matters for the paper's claims.

The repo already contains a dataset and several real model runs, but it does **not yet contain a decisive benchmark of the method itself**. It compares models and records search/certification trajectories, but there is no controlled baseline showing that the e-process improves reliability or reduces cost relative to fixed-budget repair and fixed-sample certification.

The immediate priority is **not the prompt**. Fix the statistical sampling contract and infrastructure errors first; then run controlled prompt ablations.

## What the repository currently does

The pipeline is:

1. Load one of 160 LeetCode-style Python tasks: 80 Medium and 80 Hard.
2. Split its generated assertion cases 50/50 into search and certification pools.
3. Ask an LLM for up to three candidate programs.
4. Test each search candidate on eight sampled cases and return only coarse failure counts/reasons.
5. Select the candidate with the fewest sampled failures.
6. Freeze that program, reset e-capital to one, and test it in up to three certification rounds of nominally 16 cases.
7. For a batch with `z` failures among `m` cases, compute

   ```text
   E = (q1/q0)^z * ((1-q1)/(1-q0))^(m-z)
   ```

   with `q0=0.30`, `q1=0.10`, and multiply `M <- M*E`.
8. Nominally certify when `M >= 1/alpha = 10`, with `alpha=0.10`.

The implementation is compact and readable. The most relevant files are [`procedure.py`](../src/leetcode_eprocess/procedure.py), [`evalues.py`](../src/leetcode_eprocess/evalues.py), [`evaluator.py`](../src/leetcode_eprocess/evaluator.py), [`prompting.py`](../src/leetcode_eprocess/prompting.py), and [`gpt5_nano.yaml`](../configs/gpt5_nano.yaml).

Good design choices already present include the search/certification separation, freezing the selected candidate, resetting certification capital, deterministic artifacts, coarse non-leaking feedback, a reference-solution provider, temporal task metadata, and subprocess timeouts.

## Which part of the PDF is implemented?

| PDF component | Status in repo | Assessment |
|---|---|---|
| Sections 2-3: conformal p-values and conformal e-values from exchangeability | Not implemented | No rank/calibration construction or prediction sets |
| Section 4: conditional likelihood-ratio e-factors | Partly implemented | The binomial LR is present, but the data-generating/sampling law needs alignment |
| Sections 5.2-5.3: `H0: q(c)>=q0`, `H1: q(c)≈q1`, binomial LR product | Implemented | This is the core of the repo |
| Section 5.4: time-varying `q1,t` or adaptive betting | Not implemented | `q0` and `q1` are fixed config values |
| Sections 6.2-6.4: multiple grader policies, predictable mixtures, random policy sampling | Not implemented | Only pass/fail plus diagnostic reason labels exist; there are no per-policy e-factors |
| Section 6.5: post-hoc policy selection | Not implemented | No policy-specific processes or multiplicity layer |
| Section 7: 207-task StatLLM-R experiment | Not in this repo | This repo is the Python/LeetCode analogue with 160 tasks |

There is one useful nuance: multiplying search e-values across changing programs can test the pathwise null that **every proposed program remains bad**, if every round uses valid fresh conditional tests. It does not by itself certify the final selected program. The repo correctly resets capital and freezes the program for certification, so the paper should treat search capital as a search-control diagnostic and certification capital as the final-program claim.

## What the existing results say

The repository contains more than smoke tests, but the runs are not yet a clean experiment.

| Run | Completed | Search mean best sampled failure | Certification mean best sampled failure | Nominal certification crossing |
|---|---:|---:|---:|---:|
| GPT-4.1 nano, 30 Hard | 30/30 | 41.7% | 46.2% | 10/30 |
| GPT-5 nano, 30 Hard | 22/30 | 14.8% | 14.5% | 16/22 |
| GPT-5 nano clean-prompt, 50 Hard | 38/50 | 17.4% | 18.8% | 25/38 |
| GPT-5 nano, 5 Medium | 5/5 | 2.5% | 3.8% | 4/5 |

On the 22 Hard tasks completed by both main models, GPT-5 nano had a 15.9% mean best certification failure rate versus 36.9% for GPT-4.1 nano, with 16 versus 10 nominal crossings. That is a real signal that GPT-5 nano performed better in this run, but it is not yet a defensible model ranking: there is one replicate, fixed task order/seeds, no confidence interval, and eight GPT-5 tasks failed at the API/parsing layer.

The clean-prompt run is not evidence that prompt cleaning helped. Twelve of 50 tasks errored, the task set differs, and the cleaning function both rewrites words and removes all worked examples. Those are separate interventions that need separate arms.

Under the **ideal IID binomial model**, the current certification design is reasonably powered but conservative: exact enumeration for three rounds of 16 cases gives a 4.24% chance of ever crossing at the null boundary `p=0.30`, and 92.31% power at `p=0.10`. These figures validate the arithmetic under the ideal model, not the current repository sampling implementation.

## The most important improvements

### 1. Align the certificate with the test-sampling law

The PDF assumes fresh IID tests from a task distribution `D_j`. The repository samples from a fixed finite case pool without replacement within each round, and it may resample the same case in later rounds. Every multi-round certification in the analyzed LLM runs reused cases; the mean number of repeats ranged from 12 to 21.14 per task.

That means the implemented binomial likelihood is not exactly the observed finite-pool sampling law. Choose one estimand explicitly:

- **Superpopulation reliability:** `p = P_{T~D_j}(program fails T)`. Generate fresh independent hidden tests each round and never reuse them. The binomial LR then matches the design.
- **Finite-pool reliability:** `p_N = failures/N` on the saved hidden pool. Reveal a random permutation without replacement and use a hypergeometric/without-replacement e-process or confidence sequence. Waudby-Smith and Ramdas provide the directly relevant framework for time-uniform finite-population inference ([NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html)); Ryu and Wornell give a newer gambling construction ([ICML 2024](https://proceedings.mlr.press/v235/ryu24a.html)).

For the current static dataset, the second option is the cleanest first repair. Create one shuffled certification queue per task and consume disjoint cases. Do not restart sampling from the entire pool each round.

### 2. Add a third, untouched audit split

The current full evaluation reuses search and certification cases. It therefore cannot be the unbiased endpoint for a candidate selected on search cases and stopped using certification cases.

Use three pools:

```text
search (LLM feedback) -> certification (stopping/certificate) -> audit (final evaluation only)
```

The audit pool should measure the final empirical failure rate and determine whether a nominal certificate was true or false. Never send audit results back to the model or stopping rule.

### 3. Repair API and execution reliability before prompt tuning

The main GPT-5 run lost 8/30 tasks; the clean-prompt run lost 12/50. Errors include policy-filter 400s and malformed/truncated structured outputs. Report these as first-class benchmark outcomes, retry only infrastructure failures under a prespecified policy, and preserve attempt-level error categories.

The runner also executes model-generated Python with only a timeout. It does not isolate network, filesystem, memory, process count, or inherited environment variables. Because the API key is loaded into the parent environment, candidate subprocesses can inherit it. Before larger runs:

- pass a minimal explicit `env` to subprocesses;
- run code in a locked-down container or sandbox with no network;
- enforce CPU, memory, file-size, and process limits;
- mount only the driver/test material needed for that case;
- treat security/infrastructure failures separately from assertion failures.

### 4. Add actual control arms

The repository currently benchmarks model outputs, not the value of the e-process. On exactly the same task/model/random-seed blocks, compare:

1. one-shot generation (`pass@1`);
2. three independent generations with no feedback;
3. fixed three-round repair using coarse feedback, no early stopping;
4. the same repair loop with e-process search stopping;
5. frozen-candidate fixed-`n` certification using an exact binomial upper bound;
6. frozen-candidate anytime certification using the corrected e-process/confidence sequence.

Arms 3 versus 4 isolate cost savings from e-stopping. Arms 5 versus 6 compare fixed-sample and anytime-valid certification. All arms need the untouched audit split.

### 5. Treat the prompt as a factorial experiment

After the above fixes, test these independently:

- original statement versus story-word sanitization;
- examples retained versus examples removed;
- previous code included versus restart;
- count-only feedback versus failure-category feedback;
- one, three, and five repair attempts;
- minimal versus higher reasoning effort.

Use matched tasks and seeds, record tokens/cost/latency, and analyze paired differences. Do not select a prompt on the same audit set used for the final claim.

### 6. Add multiplicity across tasks

Per-task `alpha=0.10` does not imply a 10% error rate for a statement about all 160 tasks. Decide whether the paper targets per-task error, family-wise error, false discovery rate, or a global average claim. If many programs are declared certified, e-BH is a natural e-value-based FDR layer and works under arbitrary dependence ([Wang and Ramdas, 2022](https://academic.oup.com/jrsssb/article/84/3/822/7056146)).

### 7. Expand tests and numerical robustness

There are currently only two unit tests. Add:

- exact expectation checks over `p>=q0`;
- threshold boundary and `q1=0`, `q0=1` cases;
- log-capital accumulation to avoid underflow/overflow;
- deterministic no-overlap sampling tests;
- simulations that recover the nominal type-I bound;
- tests showing invalid samplers fail calibration;
- selected-candidate freeze and audit-isolation tests;
- API incomplete/refusal/malformed-output fixtures;
- runner security and resource-limit tests.

## A defensible benchmark design

### Statistical calibration suite

Before spending on models, simulate Bernoulli and finite-population outcomes for `p` on a grid such as `{0, .05, .10, .20, .30, .40, .60}`. Include adaptive stopping, time-varying alternatives, and deliberately adversarial repair histories. For each method report:

- false certification probability for every `p>=q0`;
- power for `p<=q1`;
- expected tests and rounds to decision;
- confidence-sequence coverage;
- sensitivity to `q0`, `q1`, batch size, and alpha;
- Monte Carlo uncertainty.

This is the benchmark that supports the theorem-to-code link.

### Coding benchmark suite

Use three tiers:

- the existing 160-task LeetCodeDataset suite for continuity;
- a current temporal slice of LiveCodeBench, which includes code generation and self-repair scenarios ([paper](https://arxiv.org/abs/2403.07974));
- HumanEval+/MBPP+ through EvalPlus as a secondary test-strength sanity check, not as the primary contamination-resistant result ([paper](https://arxiv.org/abs/2305.01210)).

The current local tasks date from August-December 2024. A temporal split that was useful when LeetCodeDataset was created is not automatically contamination-free for models evaluated in 2026. LiveCodeBench's rolling time windows or a post-model-cutoff private task collection are stronger primary evidence. LeetCodeDataset remains useful because it supplies many tests and explicit temporal metadata ([dataset paper](https://arxiv.org/abs/2504.14655)).

Report at least:

- audit `pass@1` and task solve rate;
- first-to-final repair gain;
- nominal certificate rate;
- false-certificate rate using the audit pool;
- power to certify audit-good programs;
- tests, model calls, tokens, dollars, and wall time per solved/certified task;
- API/policy/parser/execution error rates;
- paired confidence intervals across tasks and repeated seeds.

## Corrections to make in the PDF before building multi-policy code

1. In Section 6.5, the sentence `max_pi M_pi >= |Pi| * M_avg` is false; the correct inequalities are `M_avg <= max_pi M_pi <= |Pi|*M_avg`. The event inclusion used afterward is still correct: if one process exceeds `|Pi|/alpha`, then the average exceeds `1/alpha`.
2. The “global null” in Section 6 needs a logical definition. If unreliability means **at least one** policy is bad, that is a union null and it does not follow that every policy e-factor has expectation at most one. Mixture validity requires all mixed factors to be valid under every distribution in the stated null. Use separate policy claims with multiplicity control, or construct the appropriate intersection-union test.
3. Predictable mixtures and random selection of valid e-factors are standard consequences of conditional e-value theory. The likely novel contribution is the LLM coding protocol, benchmark, and empirically useful policy design—not the linearity proof alone. Frame novelty after a fuller related-work review.
4. Replace “without exchangeability” with the more precise trade: exchangeability is replaced by a correctly specified conditional null/sampling model. This is powerful, but it is not assumption-free. The conditional-e-value requirement and optional continuation result are described clearly in [Safe Testing](https://academic.oup.com/jrsssb/article/86/5/1091/7623686).
5. Cite conformal e-prediction as the conceptual neighbor, but distinguish it from the implemented reliability test. Modern work explicitly describes conformal e-prediction as an exchangeability-based alternative to rank/p-value conformal methods ([Gauthier, Bach, and Jordan, 2025](https://arxiv.org/abs/2503.13050)).

## Recommended roadmap

### Milestone 1: valid and safe core

- Declare the finite-pool or superpopulation estimand.
- Implement non-reused certification sampling and its matching e-process/CS.
- Add search/certification/audit splits.
- isolate candidate execution and strip inherited secrets;
- handle API infrastructure errors with typed, prespecified retries;
- add simulation calibration and at least 20-30 focused tests.

### Milestone 2: benchmark harness

- Add experiment-arm configs and matched task/seed blocks.
- Add cost/token/latency logging and failure-aware summaries.
- Produce paired CSV/Parquet tables with uncertainty intervals.
- Run the six control arms on a cheap pilot before a full model sweep.

### Milestone 3: full study

- Run at least two model strengths, multiple seeds, Medium and Hard strata.
- Add a current LiveCodeBench temporal slice.
- Lock prompts and analysis before evaluating the final audit set.
- Report calibration, power, repair benefit, and cost—not only threshold crossings.

### Milestone 4: research extensions

- predictable mixtures over several `q1` values to reduce sensitivity to one design point;
- multiple grader policies after the union/intersection null is formalized;
- e-BH or another explicit multiple-task target;
- randomized policy sampling as a cost/leakage tradeoff;
- cross-language and runtime/memory reliability policies;
- online fresh-test generation with generator-quality audits;
- a direct replication on the 207 StatLLM-R tasks to connect the Python and R projects.

## Bottom line

You already have the skeleton of a good research project. The publishable claim should become:

> A statistically calibrated, anytime-valid certification layer can reduce evaluation cost while preserving reliability for adaptively repaired LLM programs under a clearly specified randomized test protocol.

The current repository demonstrates feasibility and gives promising model trajectories. It does not yet validate that claim. Fix the sampling law, untouched audit set, execution isolation, and experimental controls first. Prompt work comes after those changes, as a measured ablation rather than the project’s foundation.
