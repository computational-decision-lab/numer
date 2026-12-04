# Component Inventory

| Component | Existing implementation | Condition | Required action |
|---|---|---|---|
| Numerai ingestion | `competition/release_status.py`, local v6 Parquet | partial | refresh active contract after cutover; add immutable snapshot manifests |
| SEC ingestion | `example-scripts/signals/sec_fundamental/collect.py`, `sec_client.py` | implemented for research | keep one compliant User-Agent and serial rate-limited collection; expand audited cohort |
| PIT feature store | `competition/pit_feature_store.py`, `pipeline.py`, `pit_features.py`, mapping/audit manifests | partial | the immutable wide-panel/lineage contract is implemented; add Classic universe coverage and a real audited snapshot |
| Unity historical factory | `competition/historical_feature_factory.py` | partial, temporal tiles verified on 16/350 medium features | extend only after reviewing remaining feature cost; preserve missing short history and key coverage |
| Model training | `example-scripts/numerai/agents/code/modeling` | implemented | retarget configs to contract and common date/ticker support |
| Walk-forward validation | modeling pipeline and experiment configs | partial | add immutable consumed-period gate and target-maturity audit |
| OOF prediction storage | experiment prediction Parquet files | partial | build one schema keyed by date/ticker/model/version |
| NMMC scoring | no exact local implementation | blocked | wait for matching official Meta Model/neutralizer inputs; report unavailable otherwise |
| Neutral Churn | raw rank proxy in SEC diagnostic | proxy only | implement only from active official rule and neutralizer |
| Ensemble | `select_ensemble.py`, `portable_predict.py` | partial | OOF-only stacking after fixed-weight ablation |
| Hosted deployment | `portable_predict.py`, `package_model.py` | partial | Python 3.13 golden prediction and resource test |
| Hybrid submission | no authorized client | missing by design | implement only after explicit approval and production gates |
| Monitoring | `competition/live_scorecard.py`, `docs/operations/NUMERAI_LIVE_SCORECARD.md` | partial | continue dry-run round/prediction/score resolver refreshes; official score maturity is still pending |
