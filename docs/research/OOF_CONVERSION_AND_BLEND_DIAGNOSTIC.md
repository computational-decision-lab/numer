# OOF Conversion and Fixed-Weight Diagnostic

The legacy experiment runners wrote `id/era` prediction files. `competition/convert_oof_predictions.py` now joins those artifacts to the exact v6.0 development benchmark support and writes the versioned `competition.oof_store` schema with:

- `date`, `numerai_ticker`, `era`, model/version and validation fold;
- `target_jupiter_60` and the aligned `lgbm_jupiter_60` benchmark prediction;
- data snapshot, feature schema and source prediction hashes;
- an explicit maturity cutoff and governance status.

The current conversion contains 19 stores, each with 534,528 rows over 261 eras and two cross-fitting folds. The common support is 2019-01-04 through 2023-12-29. This is the consumed development period recorded in `experiments/consumed_periods.yaml`; every store is marked `selection_eligible=false` and `governance_status=consumed_development_2019_2023`.

The full support and metadata audit is in `storage/experiments/multi_horizon_alpha_v1_20261107/oof_diagnostic_v1/full_oof_quality.json`. The read-only fixed-weight diagnostic is in `storage/experiments/multi_horizon_alpha_v1_20261107/oof_diagnostic_v1/OOF_AND_ENSEMBLE_READINESS.md`.

The representative six-model diagnostic gives the following development-period observations:

| Candidate | CORR | BMC proxy | Paired BMC delta vs LightGBM raw | 95% block interval |
|---|---:|---:|---:|---|
| LightGBM raw control | 0.016898 | 0.001823 | — | — |
| LightGBM 26+52 week rank | 0.018980 | 0.004236 | +0.002413 | [-0.000823, 0.005602] |
| LightGBM 52+104 week rank | 0.017070 | 0.004527 | +0.002704 | [-0.000857, 0.006443] |
| Market breadth | 0.019075 | 0.003332 | +0.001509 | [-0.000929, 0.004463] |
| Ridge raw control | 0.011394 | 0.000380 | -0.001444 | [-0.004752, 0.001231] |
| Ridge 52+104 week rank | 0.012707 | 0.001561 | -0.000262 | [-0.003561, 0.002727] |

The fixed grid used only satellite weights 0%, 10%, 20% and 30%, after cross-sectional rank normalization. The strongest observed diagnostic was a 30% 52+104 LightGBM satellite blend: BMC proxy `0.002920`, paired delta `+0.001097`, interval `[-0.000019, 0.002317]`. The interval still crosses zero, and all rows remain selection-ineligible.

Prediction similarity explains why the tree candidates are useful diagnostics: their mean per-date Spearman similarity to the raw LightGBM control is 0.616 for 26+52 weeks and 0.589 for 52+104 weeks. Ridge is more different but does not add predictive value in this grid; market breadth is more similar to the core at 0.731.

These results do not establish fresh Alpha, official NCORR or NMMC. The next valid step is to create exact-support shadow predictions on a new Jupiter round and wait for target maturity. No production weight, upload, submission or Champion replacement is authorized by this diagnostic.
