# Unity Historical Alpha v1 Forensic Audit

Audit date: 2026-11-07\
Scope: reproduce the data contract and explain the apparent 16-feature limitation.\
Decision scope: diagnostic only; no production promotion.

## Finding: 16 is a materialization subset, not the Unity medium universe

The official local `features.json` declares:

- `small`: 101 fields;
- `medium`: 351 fields;
- `all`: 1,040 fields;
- `signals`: 23 fields.

`feature_country` is categorical and excluded from the numeric historical transform, leaving 350 medium numeric candidates. The source parquet contains all 351 declared medium fields. The previous temporal manifest contains 16 base features, all from the first bounded intelligence block, and 334 numeric medium candidates were not materialized there.

| Layer | Count | Evidence |
|---|---:|---|
| Declared medium fields | 351 | `storage/datasets/v6.0/features.json` |
| Raw medium fields present | 351 | `storage/datasets/v6.0/prepared/medium_development.parquet` |
| Numeric candidates after `feature_country` | 350 | v1 feature contract |
| Temporal materialized base features | 16 | `unity_history_temporal_coverage_v1_20261106.json` |
| Numeric candidates not materialized in v1 tiles | 334 | coverage audit generated 2026-11-07 |

Therefore the earlier v1 experiment tested a bounded 16-feature block. It did not test the full medium feature set and did not reveal a missing-data problem in the official feature universe.

## Reproduction contract

- Source sample: `example-scripts/numerai/v6.0/jupiter_cpu/scale.parquet`.
- Source SHA-256: `5702ca265b4fedeb76c5a23b2208ae41e1dea7803278854475c63d6821278bd7`.
- Prepared experiment: `storage/experiments/unity_historical_alpha_v1_20261106/historical_alpha_scale.parquet`.
- Prepared SHA-256: `5bfea737ef08f9d072a4d542f31941c84529c2f30bfb97f0f0cfb29a4763212b`.
- Support: 962,560 rows, 470 eras, 2,048 rows per sampled era.
- OOF support: 534,528 rows and 261 validation eras.
- Folds: validation eras 836–939 and 940–1096, with a 13-era embargo.
- Target: explicit `target_jupiter_60`.
- Benchmark: public `lgbm_jupiter_60` prediction.
- Development period: previously consumed 2019–2023 window.

## Transform audit

The v1 factory computes current-and-past-only transforms grouped by `numerai_ticker` and ordered by UTC date:

1. 52-week own-history rank.
2. 13/52-week mean difference.
3. Weeks since trailing 52-week high.
4. Feature staleness.

Short histories remain missing until the contract's minimum observation rule is met. Duplicate keys fail. Future-row perturbation and reference/accelerated-backend equivalence tests pass in `competition/tests/test_historical_feature_factory.py`.

## v1 predictive result

| LightGBM variant | CORR | BMC proxy | Recent 200 eras | Paired delta vs raw | 95% paired interval |
|---|---:|---:|---:|---:|---|
| Raw control | 0.01690 | 0.00182 | 0.00353 | 0 | [0, 0] |
| Historical rank | 0.01571 | 0.00180 | 0.00193 | -0.00002 | [-0.00319, 0.00310] |
| Mean delta | 0.01314 | -0.00002 | 0.00059 | -0.00185 | [-0.00416, 0.00074] |
| High distance | 0.01472 | 0.00063 | 0.00213 | -0.00119 | [-0.00383, 0.00173] |
| Staleness | 0.01724 | 0.00303 | 0.00310 | +0.00120 | [-0.00145, 0.00413] |
| All four | 0.01497 | 0.00357 | 0.00212 | +0.00175 | [-0.00237, 0.00596] |

The paired intervals cross zero and fold directions are inconsistent. BMC proxy is not official NMMC. No v1 variant is promoted.

## Next forensic action

The remaining 334 numeric candidates should be expanded only through bounded feature blocks and streaming temporal tiles. Storage is finite, so an all-feature, all-horizon Cartesian materialization is explicitly out of scope. The first multi-horizon round therefore remains pre-registered and small; each expansion must include schema/hash/key coverage and a fixed OOF evaluation before the next family is added.
