# Source ledger: e-conformal repository review

Audience: Vu Huynh and technical collaborators  
Research date: 2026-08-27  
Scope: `/Users/vuh/Documents/leetcode-eprocess`, the supplied nine-page PDF `Vu_Huynh_e_conformal.pdf`, and primary literature/official benchmark sources available through 2026-08-27.

## Direct answer

The repository is a functional prototype of the PDF's Section 5 binomial likelihood-ratio e-process for adaptive LLM code generation. It is not an implementation of conformal p-prediction or conformal e-prediction. It has useful model runs, but no experiment yet isolates the causal value of the e-process and its nominal certificate is not aligned with the actual finite, reused test-pool sampling law. The first improvement should therefore be statistical-protocol validity and execution reliability, followed by controlled benchmark arms; prompt tuning is third.

## Claim/gap matrix

| Claim | Repository or source evidence | Confidence | Contradiction / gap | Next action |
|---|---|---:|---|---|
| The repo implements the PDF's LR e-process | `evalues.py`; `procedure.py`; PDF Sections 5.2-5.3 | High | Search evidence has a different hypothesis from final-candidate certification | State estimands separately and test them |
| Certification is nominally anytime-valid | Fixed candidate and reset capital in `procedure.py` | Medium | Sampling is from a finite pool without replacement within rounds and cases recur across rounds, while the LR assumes binomial fresh draws | Use fresh IID generated tests or a without-replacement process |
| GPT-5 nano outperformed GPT-4.1 nano on the completed paired subset | 22 common completed tasks: cert mean 15.9% vs 36.9%; 16 vs 10 crossings | Medium | One run, fixed tasks/seeds, eight GPT-5 errors, no uncertainty interval | Paired repeated benchmark with failure-aware reporting |
| Prompt cleaning is beneficial | Clean-prompt run has 25/38 nominal certificates | Low | Different task count; 12/50 errors; examples removed; no matched randomization | Factorial prompt ablation after infrastructure repair |
| Current benchmark is contamination-free | Dataset has temporal split and tasks dated Aug-Dec 2024 | Low for 2026 models | Those tasks predate this 2026 evaluation and may be in contemporary training data | Use current LiveCodeBench windows or post-cutoff private tasks |
| Multi-policy averaging is valid | PDF Section 6 under a shared global-null assumption | Conditional | A union null ('at least one criterion bad') does not make every policy e-factor valid; Section 6.5 also contains a false max/average inequality sentence | Formalize intersection/union nulls before implementation |

## Local evidence snapshot

- Dataset: 160 tasks; 80 Hard and 80 Medium; 157 source-test and 3 source-train; 30-266 tests per task, median 100.5.
- Tests: `pytest` reports 2 passing tests and one collection warning.
- Main outcomes from `analyze_run.py`:
  - GPT-4.1 nano Hard-30: 30/30 completed; search mean best sampled failure 41.7%; certification mean best 46.2%; 10/30 nominal certification crossings.
  - GPT-5 nano Hard-30: 22/30 completed; search mean best 14.8%; certification mean best 14.5%; 16/22 nominal crossings; 8 errors.
  - Clean-prompt GPT-5 nano: 38/50 completed; search mean best 17.4%; certification mean best 18.8%; 25/38 nominal crossings; 12 errors.
  - Medium smoke: 5/5 completed; 4/5 nominal crossings; four selected programs failed zero tests in the full local pool.
- On the 22 tasks completed by both main models, GPT-4.1 nano versus GPT-5 nano certification mean best sampled failure was 36.9% versus 15.9%, and nominal crossings were 10/22 versus 16/22.
- Every multi-round certification observed in the four analyzed LLM runs reused cases across rounds. Mean repeat counts were 19.5 (GPT-4.1 Hard-30), 21.14 (GPT-5 Hard-30), 17.53 (clean-prompt), and 12 (Medium smoke).
- Under the idealized IID binomial design with `q0=.3`, `q1=.1`, `alpha=.1`, `m=16`, and at most three rounds, exact enumeration gives crossing probabilities 0.0424 at `p=.3` and 0.9231 at `p=.1`.

## Claim-to-source ledger

| Source | Publisher / authors | Date | URL | Used for |
|---|---|---|---|---|
| E-Values Expand the Scope of Conformal Prediction | Gauthier, Bach, Jordan | 2025-05-06 v3 | https://arxiv.org/abs/2503.13050 | Distinguishing conformal e-prediction from LR testing; exchangeability context |
| Safe testing | Grünwald, de Heide, Koolen; JRSS B | 2024 | https://academic.oup.com/jrsssb/article/86/5/1091/7623686 | Conditional e-values, composite nulls, optional continuation, running products |
| Time-uniform, nonparametric, nonasymptotic confidence sequences | Howard, Ramdas, McAuliffe, Sekhon; Annals of Statistics | 2021 | https://doi.org/10.1214/20-AOS1991 | Confidence-sequence baseline and anytime-valid estimation |
| Confidence sequences for sampling without replacement | Waudby-Smith, Ramdas; NeurIPS | 2020 | https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html | Correct finite-population sequential alternative |
| False Discovery Rate Control with E-values | Wang, Ramdas; JRSS B | 2022 | https://academic.oup.com/jrsssb/article/84/3/822/7056146 | Multiple-task e-BH extension |
| LeetCodeDataset | Xia et al. | 2025 | https://arxiv.org/abs/2504.14655 | Dataset temporal split, 100+ test motivation |
| LiveCodeBench | Jain et al. | 2024 | https://arxiv.org/abs/2403.07974 | Temporal coding evaluation, self-repair scenario, pass@k controls |
| EvalPlus | Liu et al. | 2023 | https://arxiv.org/abs/2305.01210 | Stronger test suites and audit benchmark |
| Gambling-Based Confidence Sequences for Bounded Random Vectors | Ryu, Wornell; ICML | 2024 | https://proceedings.mlr.press/v235/ryu24a.html | More recent finite-population gambling alternative |

## Research stop rationale

The main claims have direct repository evidence and primary-source support. The remaining uncertainty is empirical rather than bibliographic: it requires rerunning controlled experiments after the sampling protocol, API failures, and audit split are fixed. Additional broad searches would not resolve those experiment-dependent gaps.
