# Multi-Horizon Feature Factory

Status: implemented as a research-only, causal tile writer. It does not change the official target, train a model, or alter the hosted Champion.

The factory resolves the Unity v6.0 `medium` contract against the physical parquet schema before generating features. The current audit finds 351 declared fields, 350 eligible numeric fields, and 334 numeric fields that were not included in the earlier 16-field temporal materialization. The 16-field limit was an execution scope, not a limitation of the Unity contract.

The default input horizons are 4, 13, 26, 52 and 104 weeks. They are lookback windows for features; every candidate still predicts `target_jupiter_60`. The supported feature families are:

| Family | Causal transforms |
|---|---|
| `temporal` | own-history rank, rolling mean, rolling standard deviation, weeks since high, weeks since low |
| `trend_momentum` | short/long mean delta, slope, acceleration, reversal, directional persistence |
| `stability_decay` | staleness, rolling volatility, missing rate |

All windows use the current row and earlier rows for the same `numerai_ticker`. Calendar-span and finite-observation gates retain insufficient histories as missing. No future fill or cross-sectional future value is used.

The factory writes one parquet tile per feature block and date block. Each tile records the source hash, feature block, date range, warmup start, row count and point-in-time rule. A partial manifest is kept while a run is in progress; a run is complete only when `manifest.json` has `status=complete`.

The frozen execution plan generated on 2026-11-07 is:

- 350 numeric Unity fields;
- 5 horizons;
- 3 executable families;
- 21,350 candidate columns;
- 16 features per block and 52 dates per block;
- official target `target_jupiter_60`.

The plan is recorded at `storage/experiments/multi_horizon_alpha_v1_20261107/multi_horizon_factory_plan.json` and its companion Markdown report. It is a feature-generation contract, not evidence that any candidate has predictive value. Predictive selection still requires mature cross-fitted OOF results, consumed-period controls and prospective shadow evaluation.

Example:

```bash
example-scripts/.venv/bin/python -m competition.multi_horizon_feature_factory plan \
  --features storage/datasets/v6.0/features.json \
  --input storage/datasets/v6.0/prepared/medium_development.parquet \
  --output storage/experiments/multi_horizon_alpha_v1_20261107/multi_horizon_factory_plan.json
```

The materializer is intentionally separate from model training. A large run must be explicitly started after reviewing the plan and available memory; it is not invoked by a submission or production command.
