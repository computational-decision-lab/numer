# OOF Prediction Store

`competition/oof_store.py` now provides a versioned Parquet snapshot contract for cross-fitted predictions. Required identity is:

`(date, numerai_ticker, model_id, model_version)`

Each row also records experiment ID, fold, prediction, target name, dataset version, data snapshot hash and feature schema hash. Targets are required for evaluation stores and must be in `[0, 1]`; duplicate keys, null identity, nonfinite predictions and incompatible metadata fail loudly.

The writer refuses to overwrite an existing snapshot by default (replacement requires explicit `overwrite=True`) and writes a sidecar manifest with row/date/ticker counts, model versions, schema and SHA-256. An optional consumed-period gate rejects rows that overlap the revealed Jupiter development/final holdout ledger. Evaluation stores require an explicit target-maturity cutoff; it must come from a dated maturity audit or current round contract and is never inferred from a nominal horizon. `competition/target_maturity.py` produces the date-level diagnostic used to review that cutoff. `merge_oof_stores` verifies each sidecar schema, row count, data hash and maturity cutoff before concatenating, so an OOF-only meta learner cannot silently consume malformed, duplicated or explicitly immature predictions.

Tests cover sorting, duplicate/nonfinite rejection, consumed-window rejection, explicit maturity cutoffs, hash verification and multi-model merge. This is a storage/validation layer; it does not claim to reproduce official NMMC and does not select ensemble weights.

## Legacy artifact conversion

`competition/convert_oof_predictions.py` converts the existing `id/era` prediction artifacts into the audited schema. It joins to the official development benchmark to recover the canonical date/ticker support and verifies the target against the prepared v6.0 panel. The converter writes a sidecar source hash and explicit governance fields. Consumed development rows may be written for reproducibility, but they are marked `selection_eligible=false` and must not be treated as fresh OOF.

`competition/oof_ensemble_diagnostic.py` consumes these stores for read-only model complementarity and a predeclared 100/0, 90/10, 80/20 and 70/30 rank-blend grid. It reports BMC as an offline benchmark proxy and leaves official NMMC/NCORR unavailable until the matching Numerai scoring inputs exist.
