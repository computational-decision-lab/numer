# Training Date-Density Ablation Design

## Intent

Determine whether the recent development-period improvement from wider training
support is also explained by training-date coverage. The experiment keeps the
stock count, K512 feature order, LightGBM parameters, target, validation support,
and scoring implementation fixed. Only the training-date grid changes.

## Alternatives

1. Reuse historical sparse OOF models. This is rejected because the historical
   artifacts combine date sparsity with a different stock-membership and row-order
   procedure.
2. Refit each arm with its own feature selection. This is rejected because the
   feature-selection procedure would become another experimental variable.
3. Use one deterministic 2,048-stock hash sample on every available weekly date,
   then fit the same fold-local K512 lists on 4-week, 2-week, and weekly grids.
   This is the selected approach because it isolates date density while preserving
   a common support contract.

## Contract

- Target: `target_jupiter_60`.
- Validation folds: eras 836-939 and 940-1096, with the existing 13-era embargo.
- Common training endpoints: era 821 for fold 0 and era 925 for fold 1. The
  wider fold cutoffs are era 822 and 926 respectively, so all three density arms
  share the latest date on the anchored 4-week grid while retaining more than
  the required 13-era embargo.
- Date grids: eras `1, 1+stride, ...` through each fold cutoff, for strides 4, 2,
  and 1. The grid is anchored at era 1 and each selected date uses the same
  deterministic SHA256-selected 2,048-stock rule. The membership differs from
  the legacy `all_support` 2,048 sample, so existing OOF scores are not used as
  a causal control.
- Features: the existing frozen fold-local K512 ordered lists.
- Model: the existing 300-tree LightGBM parameters, one process/thread.
- Primary comparison: per-era neutralized public-benchmark contribution proxy on
  the complete validation cross-sections, with paired 13-era block bootstrap.
- Secondary diagnostics: raw CORR/BMC, neutral correlation, recent-200 eras,
  fold/year deltas, prediction correlation, coverage, runtime and memory.

## Safety

The run is a consumed-development diagnostic. Every registration and result is
marked `selection_eligible=false`, `production_promotion=false`, and
`submission_performed=false`. It cannot mutate the hosted model or call the
Numerai submission path. Partial outputs are never overwritten, and the script
refuses to fit unless the frozen registration and source hashes verify.

## Deliverables

- `competition/date_density_ablation.py`
- `competition/tests/test_date_density_ablation.py`
- `local_research/date_density_ablation_20261118/registration.json`
- `local_research/date_density_ablation_20261118/summary.json`
- `local_research/date_density_ablation_20261118/experiment.md`

The decision rule is diagnostic. A density arm may be considered a development
lead only when its paired interval is positive and the direction is consistent
across both chronological folds. No result establishes official NMMC or Top 1%.
