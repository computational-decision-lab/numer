# Experiment Reproducibility Report

Report date: 2026-11-07\
Scope: Unity Historical Alpha v1 and the initial Multi-Horizon Alpha Discovery infrastructure.

## Executed and reproduced

| Item | Evidence | Status |
|---|---|---|
| v1 data support | `dataset_manifest.json`, source/prepared SHA-256 | Reproducible |
| v1 transform list | `competition/historical_alpha_validation.py`, v1 configs | Reproducible |
| v1 folds and embargo | 2 explicit expanding folds, 13 eras | Reproducible |
| v1 result table | `summary.json`, prediction parquet files | Reproducible |
| Feature universe audit | `feature_coverage.json` | Executed |
| Alpha Registry | `alpha_registry.json`, 17 pre-registered records | Executed |
| Multi-horizon causal smoke | 800 rows, 3 features, five horizons, 53 output columns | Passed |
| Full-panel streaming boundary check | 2,816-row probe, reference backend, `dates_per_chunk=8` vs `1000` | Passed; all 16 generated columns equal |
| Rank-only kernel reference check | 16 history features, five horizons, exact comparison on the probe | Passed |
| First temporal horizon OOF round | 962,560-row support; 350 raw fields plus 16 history-rank fields per candidate; five LightGBM candidates | Executed; no candidate validated |
| Unit tests | `competition/tests`: 94 passed, 6 parameterized subtests passed | Passed |
| Full repository pytest | Cache directories are collected as third-party packages | Environment-blocked; not a code failure |

## Multi-horizon smoke evidence

Output: `storage/experiments/multi_horizon_alpha_v1_20261107/multi_horizon_smoke.parquet`\
SHA-256: `a6d9507f048cad601958acf39a099b9a2f3221024fefc4248f7f74f9250b3dbb`\
Rows: 800\
Columns: 53\
Input features: `feature_intelligence_1`, `feature_charisma_2`, `feature_strength_2`\
Horizons: 4, 13, 26, 52, 104 weeks

Generated columns use explicit horizon names such as `feature_intelligence_1__hist_rank_4w` and `feature_intelligence_1__mean_delta_26_104w`. A future-row perturbation test confirms prior outputs are unchanged.

The same probe was recomputed from the complete source panel with a single large date block and with small streaming blocks. After sorting by `(date, numerai_ticker)`, keys and all 16 generated values were exactly equal, including the carried staleness state. This validates the block-boundary implementation for the tested support; it is not a predictive result.

## First OOF horizon round

The bounded rank-only materialization uses the same 350 numeric Unity fields as the v1 raw control and adds 16 history-rank columns for one horizon at a time. The complete dataset has 962,560 rows and is recorded in `multi_horizon_dataset.parquet.manifest.json`. The five candidates and their paired diagnostics are recorded in `TEMPORAL_HORIZON_ABLATION_REPORT.md` and `multi_horizon_summary.json`.

The 26-week candidate has the largest development-period BMC proxy (0.002710) and paired delta (+0.000886), but its 95% moving-block interval is [-0.001839, 0.003598] and the two fold deltas are +0.002441 and -0.000143. All candidates have Holm-adjusted p-values of 1.0. These are consumed-period diagnostics; no candidate is `VALIDATED`, `SHADOW`, or `PRODUCTION`.

## Not yet claimed

- No multi-horizon OOF prediction has been selected.
- No new Alpha has status `VALIDATED`, `SHADOW`, or `PRODUCTION`.
- No official NCORR/NMMC is available for the current live round.
- The current hosted Champion has not been modified.
- No upload, manual submission, stake, or account setting change was performed.

## Reproduction commands

```bash
example-scripts/.venv/bin/python -m competition.alpha_discovery audit \
  --features storage/datasets/v6.0/features.json \
  --input storage/datasets/v6.0/prepared/medium_development.parquet \
  --temporal-manifest storage/architecture/unity_history_temporal_tiles_v1_20261106/manifest.json \
  --output storage/experiments/multi_horizon_alpha_v1_20261107/feature_coverage.json \
  --markdown storage/experiments/multi_horizon_alpha_v1_20261107/FEATURE_UNIVERSE_COVERAGE_REPORT.md

example-scripts/.venv/bin/python -m competition.alpha_discovery plan \
  --features storage/datasets/v6.0/features.json \
  --output storage/experiments/multi_horizon_alpha_v1_20261107/alpha_registry.json \
  --markdown storage/experiments/multi_horizon_alpha_v1_20261107/ALPHA_REGISTRY.md

example-scripts/.venv/bin/python -m pytest -q competition/tests
```

The coverage audit and registry are deterministic research inputs. Their presence does not turn a pre-registered hypothesis into a positive result.
