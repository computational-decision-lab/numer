# Multi-Dimensional Alpha Discovery Registry

This registry combines pre-registered hypotheses with execution status for the six Alpha families. It does not materialize an unrestricted Cartesian product and it cannot authorize upload, submission, staking or Champion replacement.

| Family | Records | Contract status | Executed status | Selection eligible |
|---|---:|---|---|---|
| `control` | 1 | READY | PROPOSED | false |
| `cross_sectional` | 3 | BLOCKED_DATA_CONTRACT | PROPOSED | false |
| `fundamental` | 9 | BLOCKED_DATA_CONTRACT | PROPOSED | false |
| `interaction` | 6 | BLOCKED_DATA_CONTRACT, DEFERRED | PROPOSED | false |
| `market_state` | 4 | READY | PROPOSED | false |
| `stability_decay` | 3 | READY | PROPOSED | false |
| `temporal` | 25 | READY | PROPOSED | false |
| `trend_momentum` | 30 | READY | 25 PROPOSED, 5 RESEARCH | false |

The registry contains 81 records across the five input horizons. Fundamental candidates cover revenue QoQ/YoY/acceleration, gross-profit growth, gross-margin change, OCF/FCF TTM, accrual quality and guidance change; all remain blocked until Classic-wide PIT mapping and filing-time coverage pass. Every record is selection-ineligible.

Five trailing OLS-slope records were pre-registered and executed on all 350
numeric Unity medium features. They remain `RESEARCH`: all paired 95% intervals
cross zero and the best point estimate (52 weeks) has Holm-adjusted `p=0.708`.
The full result is in
`local_research/multi_horizon_alpha_v3_trend_slope_350_20261108/MULTI_HORIZON_TREND_SLOPE_ABLATION.md`.

## Governance

- Every record is `selection_eligible=false` until a deterministic quality gate and a fresh mature shadow period pass.
- `BLOCKED_DATA_CONTRACT` means the hypothesis is retained, but its required point-in-time input is absent or unverified.
- `VALIDATED` remains a research status; production requires official scoring evidence and explicit approval.
- BMC/NBMC is an offline benchmark proxy and is never reported as official NMMC.
