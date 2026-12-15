# Experiment configurations

The final exhaustive protocols are `paper1_<condition>_paired_exhaustive.yaml`
for `gpt5_nano`, `gpt56_luna_low`, `gpt56_luna_medium`, and
`gpt56_luna_high`. They contain the frozen source-summary hashes, dataset hash,
case-sampling seeds, exclusion rule and statistical design.

The Luna generation configs are `paper1_gpt56_luna_{low,medium,high}.yaml`.
The nano generation protocol is preserved in the bundle's source config
snapshots; `paper1_gpt5_nano_pilot.yaml` supplies the shared design used by the
new-model config preparer. `paper1_reference_smoke.yaml` supports reference and
simulation checks.

The older `gpt5_nano*.yaml` and `gpt56_luna_low_all_splits_clean.yaml` configs
are compatibility settings for the legacy scripts. They are not the final
confirmatory protocol. Local reevaluation configs named `paper1_local_*.yaml`
are ignored. Never put API keys in any configuration file.

See [REPRODUCING.md](../REPRODUCING.md) for supported commands.
