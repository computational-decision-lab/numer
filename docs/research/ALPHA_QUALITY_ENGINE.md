# Alpha Quality Engine

`competition/alpha_quality_engine.py` is the deterministic research decision layer between OOF predictions and the Alpha Registry.

It evaluates:

- per-date CORR and the public Numerai `correlation_contribution` BMC proxy when a benchmark is supplied;
- paired candidate-versus-baseline deltas and moving-block bootstrap intervals;
- chronological block stability and positive-block count;
- prediction redundancy with the baseline;
- block-level decay diagnostics;
- concentration of absolute diagnostic contribution in the largest 1% and 5% of securities.

The engine accepts both the repository OOF schema (`date`, `numerai_ticker`, `target`, `prediction`) and the standard Numerai prediction layout (`id`, `era`, `target_jupiter_60`, `prediction`). It rejects duplicate keys, non-finite values, target values outside `[0,1]`, incomplete benchmark support and candidate/baseline support mismatches.

The default gates require at least 52 dates, two chronological blocks, two positive blocks, a positive-date fraction of at least 55%, a positive paired bootstrap lower bound, and no excessive top-1% concentration. A consumed or unresolved period blocks validation even when the historical score looks promising. Gate thresholds are part of the output JSON and changing them requires a new registered experiment.

Possible output statuses are intentionally limited to `RESEARCH` and `VALIDATED`. `VALIDATED` means only that the research gates passed on the supplied mature OOF period. Every result includes `production_authorized=false`, `requires_prospective_shadow=true` and `requires_explicit_user_approval=true`. Official NCORR, NMMC and Neutral Churn remain unavailable unless the matching official scoring inputs are supplied.

The executed diagnostic at `storage/experiments/multi_horizon_alpha_v1_20261107/alpha_quality_engine_v1.json` compared the existing raw control with the 26-week history-rank and market-breadth candidates. The 26-week paired BMC proxy delta was approximately `+0.000886`; market breadth was approximately `+0.001509`. Both intervals crossed zero and both overlapped consumed development periods, so both remain `RESEARCH`.
