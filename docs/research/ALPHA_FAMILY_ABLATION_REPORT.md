# Multi-Dimensional Alpha Discovery Status

Date: 2026-11-07

The current evidence is a consumed-period diagnostic on the same Jupiter-60 target, support, LightGBM protocol, expanding folds and public benchmark. It is useful for research triage and is not fresh independent evidence or official NMMC.

| Family | Candidate | Paired BMC proxy delta | 95% block interval | Fold stability | Status |
|---|---|---:|---|---|---|
| Temporal | history rank, 26 weeks | `+0.000886` | `[-0.001784, 0.003779]` | one fold direction changes | `RESEARCH` |
| Trend/momentum | mean delta, 13 weeks | `+0.000527` | `[-0.002313, 0.003747]` | one fold direction changes | `RESEARCH` |
| Market state | breadth | `+0.001509` | `[-0.001226, 0.004460]` | positive in both consumed folds | `RESEARCH` |
| Market state | correlation proxy | `-0.000452` | `[-0.002767, 0.002431]` | negative in both consumed folds | `RESEARCH` |
| SEC PIT | Classic-wide fundamental | unavailable | unavailable | data contract blocked | `BLOCKED_DATA_CONTRACT` |
| Cross-sectional | sector/peer relative | unavailable | unavailable | mapping contract blocked | `BLOCKED_DATA_CONTRACT` |

The Alpha Quality Engine reproduced the public contribution calculation and added redundancy, decay and concentration diagnostics. The historical candidates remain below the quality gate because the paired intervals cross zero and the periods overlap the consumed research ledger. No candidate is `VALIDATED`, `SHADOW` or `PRODUCTION`.

The next experiment is a prospective shadow run on a new Jupiter round using the full feature factory in reviewed feature blocks. A model comparison with Ridge or TabM remains deferred until at least one feature family has evidence that survives the fresh-period gate.
