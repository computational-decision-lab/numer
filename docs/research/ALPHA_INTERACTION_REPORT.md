# Alpha Interaction Report

Status: interaction search deliberately deferred pending fresh feature-family evidence.

The system now has separate temporal, trend/momentum, stability/decay and market-state feature boundaries. The existing consumed-period diagnostics show positive point estimates for 26-week history rank, 13-week mean delta and market breadth, but every paired interval crosses zero. SEC PIT and peer-relative families remain blocked by missing Classic-wide point-in-time data contracts.

The first state-conditioned diagnostic is now available in
`storage/experiments/multi_horizon_alpha_v1_20261107/ADAPTIVE_ALPHA_RESEARCH_V1.md`.
It finds conditional sign changes for the 26-week candidate, but its global
increment is negative and every result is from the consumed development
period. State buckets are therefore a research lens only; they do not justify
dynamic weighting or production promotion.

No cross-family interaction is selected from those results. The next interaction stage is pre-registered as:

1. adjacent temporal horizons: 4+13, 13+26, 26+52, 52+104;
2. short-versus-long rank differences only after single-horizon OOF support is complete;
3. one market-state interaction with the best independently supported Unity family;
4. no SEC or peer interaction until availability and mapping audits pass.

Every interaction must use the same ticker/date support, a cross-fitted OOF prediction, a chronological embargo, and a paired quality-engine decision. A higher full-period development score alone cannot move an interaction beyond `RESEARCH`.

The first support-controlled long-horizon check is now complete. 26-week and
104-week history-rank predictions were evaluated on the exact 385,809-row
intersection of finite rank support across 261 eras. The paired BMC proxy deltas
versus the same-support raw control were `+0.002027` and `+0.005023`, with
95% block intervals `[-0.001801, 0.005147]` and `[-0.000836, 0.010016]`,
respectively. The point estimates are useful for triage, but both intervals
cross zero and the period is consumed development data. No interaction or
candidate was promoted.

The reproducible audit is
`storage/experiments/multi_horizon_alpha_v2_full_350_20261108/SUPPORT_CONTROLLED_HORIZON_AUDIT.md`.
