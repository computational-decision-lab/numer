# Tournament Contract

The versioned contract is [`config/tournament_contracts/unity_v6_research_20261105.yaml`](../../config/tournament_contracts/unity_v6_research_20261105.yaml). It is a research contract, not proof that the current live round has switched to v6. The later read-only check is [`release_status_20261106.json`](../../storage/architecture/release_status_20261106.json).

At the 2026-11-06 00:17:45 CST read-only check, the public API still reported round 1392 with `target_ender_60` and the old payout configuration. The v6 release gate was false because the cutover date/new round had not yet been observed in UTC. After the cutover, rerun `competition/release_status.py` and create a new dated contract snapshot. The active round API remains authoritative for target, dataset, payout, neutralizer, close time and runtime.

The local v6 feature manifest contains four feature sets (`small=101`, `medium=351`, `all=1040`, `signals=23`) and explicitly lists `target_jupiter_60`. Local train/validation and benchmark files are present. Local live and neutralizer files are absent, so production scoring and deployment remain blocked.

Never use `target_ender_60` as a substitute for Jupiter v6, and never hardcode the historical `8 × NCORR + 32 × NMMC` or any other payout formula without a fresh round configuration.
