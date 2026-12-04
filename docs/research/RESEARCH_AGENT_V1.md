# Research Agent Governance v1

The Research Agent is an orchestration aid, not a statistical authority. It may read experiment manifests, identify untested feature families, draft a pre-registered configuration, run an approved local job and summarize artifacts.

It may not:

- change the official target or validation windows after seeing results;
- inspect or reuse a locked holdout for selection;
- call upload, submission, staking or account mutation endpoints;
- mark an Alpha `PRODUCTION`;
- replace the hosted Champion;
- call BMC/NBMC official NMMC;
- train a stacker on in-sample predictions.

Deterministic code in the feature factory, OOF store, quality engine, shadow challenger and production gate owns all acceptance decisions. Every Agent-generated hypothesis must receive a stable experiment ID, source hash, configuration hash and explicit status in the Alpha Registry. Failed experiments remain recorded with rejection or blocking reasons.
