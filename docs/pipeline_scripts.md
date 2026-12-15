# Script guide

The complete reader workflow is [REPRODUCING.md](../REPRODUCING.md).

| Script | Use |
| --- | --- |
| `publication_bundle.py verify` | Verify final result and replay files |
| `publication_bundle.py materialize` | Restore final evidence under ignored `outputs/` |
| `restore_paper_dataset.py` | Download the pinned source and verify the exact paper dataset |
| `reproduce_paper.py` | Rebuild figures; optionally rerun simulation and bootstrap |
| `run_experiment_arms.py` | Generate one-shot and repair arms; supports a reference provider and resumption |
| `run_paper1_model_pipeline.py` | Run/resume a new model condition through freezing and exhaustive evaluation |
| `prepare_paper1_model_configs.py` | Prepare generation configs and freeze completed source runs |
| `run_paired_exhaustive_benchmark.py` | Evaluate saved candidates and replay the primary certification sequence |
| `replay_paper1_certification.py` | Recompute the historical conditional bootstrap from exact finite-pool counts |
| `simulate_certification.py` | Simulate model-independent Bernoulli paths |
| `plot_paper1*.py` | Produce supporting theory, candidate-quality, bootstrap and audit figures |
| `build_dataset.py`, `clean_dataset_by_reference.py` | Build a new exploratory dataset; use restoration for paper reproduction |
| `verify_reference.py`, `audit_prompt_words.py` | Reference and prompt diagnostics |
| `export_publication_checkout.py` | Export release files without local data or old Git history |

The older `run_llm_procedure.py`, `analyze_run.py`, `analyze_paper1.py`,
`analyze_certification.py`, `apply_ebh.py`, `import_legacy_paper1_run.py` and
`summarize_results.py` remain for compatibility with earlier run formats. They
are not the maintained entry points for reproducing the final four-condition
SCORE experiment. The frozen results, source summaries and tests still provide
reasons to retain the corresponding analysis code.
