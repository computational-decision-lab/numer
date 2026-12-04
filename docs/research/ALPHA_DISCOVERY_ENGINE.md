# Alpha Discovery Engine

Status: governed experiment planning and evidence intake implemented. The engine connects the existing multi-horizon factories, family validators and Alpha Registry. It does not train a model, call Numerai, select a candidate or modify the hosted Champion.

The official target is fixed at `target_jupiter_60`. Lookback horizons describe input history only. The first pre-registered execution group compares own-history ranks at 4, 13, 26, 52 and 104 weeks against a same-support raw Unity control. Trend, stability and market-state groups are gated behind the initial round. SEC PIT and peer-relative groups are blocked until their point-in-time data contracts exist. Cross-family interactions are deferred until single-family evidence establishes complementarity.

Generate a plan from the multidimensional registry:

```bash
python -m competition.alpha_discovery multidimensional-plan \
  --output docs/research/MULTIDIMENSIONAL_ALPHA_REGISTRY_20261108.json

python -m competition.alpha_discovery_engine plan \
  --registry docs/research/MULTIDIMENSIONAL_ALPHA_REGISTRY_20261108.json \
  --experiment-id unity_multi_horizon_alpha_v2 \
  --input-manifest storage/datasets/v6.0/prepared/manifest.json \
  --output storage/experiments/multi_horizon_alpha_v2_20261108/plan.json
```

The plan records exact Alpha IDs, stage dependencies, data-manifest hashes, maturity requirements and non-production actions. It includes a separate raw-control stage so every registered Alpha, including the control, belongs to exactly one stage. It is a pre-registration contract; a stage marked `READY` still requires the relevant validation runner to produce OOF predictions.

Diagnostic evidence can be attached to an Alpha record with `record-evidence`. The evidence file must identify the registered `alpha_id`, the official target, data availability, coverage, genuinely out-of-sample row/era counts and optional offline metrics. `nmmc`, lifecycle status, selection eligibility and production status are rejected by this intake. Official scores continue to be recorded through the live scorecard using resolved Numerai score entries.

Example evidence payload:

```json
{
  "alpha_id": "alpha_<registered-id>",
  "target": "target_jupiter_60",
  "data_availability": "VERIFIED",
  "coverage": 1.0,
  "oof_results": {
    "rows": 1000,
    "eras": 50,
    "genuinely_oos": true,
    "target_maturity": "MATURE",
    "period_status": "consumed_development_diagnostic"
  },
  "nbmc": 0.001,
  "confidence_intervals": {"nbmc": [-0.001, 0.003]},
  "evidence_artifacts": [
    {"path": "path/to/oof-summary.json", "sha256": "<sha256-of-that-file>"}
  ]
}
```

When NCORR or NBMC is supplied, evidence intake requires mature targets, verified data availability, a measured coverage value and at least one existing artifact with a matching SHA-256 digest.

Evidence intake preserves `selection_eligible=false`, does not change the registry lifecycle status and cannot promote a candidate. Consumed development evidence remains diagnostic. `NBMC` is an offline benchmark proxy, not official `NMMC`; resolved official score entries and prospective mature evidence remain separate promotion requirements.
