# Manuscript fixed-denominator gated results

These files expose the exact aggregation layer used for the revised manuscript
tables and figures. They are derived from the archived 22-model
`legacy-v1-report` results associated with the immutable Hugging Face dataset
revision [`manuscript-v1.0.0`](https://huggingface.co/datasets/prirdata4ai/GlycoDA-Bench/tree/manuscript-v1.0.0).

This is an aggregation contract named `legacy-v1-manuscript-gated`; it is not a
third metric implementation and does not rescore archived runs with the current
`aspect-v3-eleven-metric` evaluator.

## Gate and denominator

For every model-case pair:

```text
gate_valid = (plan_valid == true) AND (run_status == completed)
```

When `gate_valid` is true, the archived case-level DSR, DRQ, BRQ, and BSP values
are retained. Otherwise all four contributions are set to `0`. The denominator
remains the fixed benchmark size of 648 cases for each model, or the full size of
the relevant scenario/signal/complexity stratum. Missing source rows are retained
in the constructed model-case grid and therefore also contribute zero.

## Files

- `gated_case_metrics.csv`: the complete 14,256-row grid (22 models x 648 cases).
  It records the two gate inputs, source-row presence flags, gate decision, and
  both ungated source values and gated contributions for all four outcomes. It
  therefore contains the requested per-case DRQ values for all 22 models, so
  separate duplicate per-model DRQ files are unnecessary.
- `table3_gated_values.csv`: model-level means over the fixed 648-case denominator.
- `figure6_gated_values.csv`: model-by-scenario means used for Figure 6.
- `figure7_gated_summary.csv`: cross-model mean and range by metric and complexity tier.
- `table4_gated_values.csv`: signal-regime means used for Table 4.
- `manifest.json`: immutable file hashes, row counts, revision, and aggregation contract.

## Reproduction

Download the archived leaderboard CSVs, historical per-case DRQ CSVs, and
`scenario_index.csv` from the pinned manuscript release to reconstruct the full
case grid from historical sources:

```bash
python scripts/generate_gated_figures.py \
  --raw-dir PATH/TO/legacy_leaderboards \
  --aspect-dir PATH/TO/historical_drq_csvs \
  --scenario-index PATH/TO/scenario_index.csv \
  --outdir results/manuscript_v1_gated
```

The published case grid is also self-contained. To regenerate all derived tables
and figures without any private path or source directory, run:

```bash
python scripts/generate_gated_figures.py \
  --case-metrics results/manuscript_v1_gated/gated_case_metrics.csv \
  --outdir PATH/TO/REGENERATED/OUTPUTS
```

In raw-input mode the script constructs the complete model-case grid before
applying the gate. In either mode it checks published reference values and grand
means before writing outputs.
