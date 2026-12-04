# Weekly Capacity Ablation Design

## Intent

Measure whether adding more target-independent training securities per weekly date improves the Jupiter-60 predictor after date density, fold-local K512 features, LightGBM parameters, and validation support are held fixed.

The experiment compares the completed weekly 2,048-row arm with a new nested 2,304-row arm. Both arms use the same SHA256 date-security ordering, so the smaller training set is an exact prefix of the larger set for every date.

## Goals

- Test one capacity hypothesis with a paired, reproducible OOF comparison.
- Preserve exact target, feature, fold, date, ticker, and validation support alignment.
- Report raw CORR/BMC and sampled-support neutralized diagnostics with block-bootstrap intervals.
- Record memory, runtime, source hashes, model hashes, and prediction hashes.
- Keep the current production model, model IDs, uploads, submissions, and stakes unchanged.

## Non-goals

- No feature search, hyperparameter search, target change, residual-label training, or ensemble.
- No official NMMC/NCORR claim from the offline public-benchmark proxy.
- No model promotion, upload, submission, or staking.
- No use of 2019-2023 data as fresh independent evidence.

## Constraints

- Target `target_jupiter_60`.
- Fold-local frozen K512 feature lists from the existing date-density experiment.
- LightGBM 300 trees with the registered original parameters.
- Weekly training dates anchored at era 1 through each fold's existing train end.
- Exactly 2,048 and 2,304 selected rows per training date. The source minimum is 2,399 rows per date.
- Complete validation support eras 836-1096 and the existing neutralizer cache.
- 13-era moving-block bootstrap, 4,000 resamples, seed 20261118.

## Approaches

The first approach expands the model family or feature factory. It is deferred because it changes several causal factors at once.

The second approach uses every available security per date. It is deferred because the early universe is smaller than the desired capacity and full matrices may exceed the available memory alongside existing services.

The chosen approach is a nested 2,304-row capacity arm against the completed 2,048-row weekly control. It isolates the capacity increment while retaining a bounded memory profile and exact paired support.

## Design

Prepare a new immutable registration and fold-local 2,304-row panels. Reuse the existing 2,048-row weekly predictions only after verifying their registration, hashes, and exact validation support. Fit one 2,304-row model per fold, predict the complete validation cross-sections, and score both arms on the same eras.

The primary contrast is `weekly_2304 - weekly_2048` in neutralized public-benchmark contribution proxy. A capacity arm is `UNCONFIRMED` unless its paired interval lower bound is positive and the delta is positive in both chronological folds and every calendar year. This is a diagnostic gate, not a production gate.

## Deliverables

- `competition/weekly_capacity_ablation.py`
- `competition/tests/test_weekly_capacity_ablation.py`
- `local_research/weekly_capacity_ablation_20261118/registration.json`
- `local_research/weekly_capacity_ablation_20261118/summary.json`
- `local_research/weekly_capacity_ablation_20261118/experiment.md`
- immutable model, prediction, score, and provenance artifacts under the experiment directory
