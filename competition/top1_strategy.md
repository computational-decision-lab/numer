# Numerai Top 1%: live rank and evidence-based route

Snapshot time: 2026-11-05 UTC. Tournament operations below are read-only. The account has one Classic model and no Signals model. The Classic model has zero submissions and zero scored rounds, so it currently has **no official performance rank**. This is an unranked account model, not a low rank.

## Live reference

The authenticated API reports Classic round 1391 with target `target_ender_60`; the payout scores are `corr60` at multiplier 3 and `mmc60` at multiplier 15. The model leaderboard returned 18,409 rows; its largest rank field was 16,583. Using that rank field, the approximate Top 1% boundary is rank 166. The current Top 1% cohort has these reputation-field summaries:

| Field | 10th percentile | Median | Interpretation |
|---|---:|---:|---|
| `corj60Rep` | 0.0138 | 0.0214 | Jupiter-60 reputation field |
| `mmcRep` | 0.0037 | 0.0057 | Meta-model contribution reputation field |
| `bmcRep` | 0.0096 | 0.0120 | Benchmark contribution reputation field |
| `corr20V2Rep` | 0.0075 | 0.0137 | 20-day correlation reputation field |

These are descriptive values among models currently ranked in the Top 1%; they are not a deterministic threshold, guarantee, or direct proxy for the current round's Ender-60 payout scores. The leaderboard exposes several reputation fields, and the rank cannot be mapped to one of them as a hard cutoff. Chasing a single displayed metric is not a sound selection rule. Refresh the snapshot after each material leaderboard change with `competition/rank_audit.py`.

## What the existing research says

The most recent Jupiter v6 candidate was a 50/50 ranked LightGBM + three-seed ResNet ensemble. It was selected on 261 development weeks, then scored once on a frozen 135-week full-cross-section holdout. Holdout CORR was 0.0140 and single-benchmark BMC was -0.00210, versus benchmark CORR 0.0317. Its 95% block-bootstrap interval for BMC was [-0.00648, 0.00158]. It failed the production gate. The holdout is spent and must not be reused to select a new blend.

This result does not establish a probability of reaching the live Top 1% boundary. It does establish that the current candidate has not demonstrated the positive incremental contribution needed to justify release. The current account model has no live record from which to estimate a personal rank probability.

The available v6 validation data ends with fully labeled `target_jupiter_60` dates on 2026-07-31. Later rows through 2026-10-30 are unlabeled. Therefore, there is no newer mature historical window in the downloaded data that can serve as a fresh confirmation test today.

## Research and release policy

1. **Align every experiment to the actual round.** Read the round target, payout score configuration, cutoff time, and data version at each release. Do not optimize Jupiter-60 proxies for a round scored on a different target.
2. **Optimize the official objective jointly.** For a round paying `3 × CORR60 + 15 × MMC60`, report both scores and their weighted score. Treat BMC against one public model as a diagnostic proxy, not actual MMC. Avoid selecting on CORR alone.
3. **Use prequential walk-forward evaluation.** At each historical prediction date, train only on labels mature by that date, retain at least a 13-week embargo, and score complete cross-sections. Report yearly blocks, regime blocks, 13-week moving-block intervals, and drawdowns. Keep final model selection outside the locked validation window.
4. **Build incremental signals against the benchmark.** Retain the public benchmark as a control, then test small, predeclared satellite families. The satellite must add score after neutralization and in distinct years; lower benchmark similarity by itself is not evidence of alpha.
5. **Control selection and ensemble risk.** Compare a stable core with a small satellite weight using development OOF only. Choose the weight by a conservative lower confidence bound on the official joint score, with CORR and MMC floors. Do not assume 80/20, 50/50, or any fixed blend before evidence.
6. **Require a genuine new confirmation period.** The candidate should show positive incremental contribution in at least three distinct temporal blocks, with a positive one-sided 90% block-bootstrap lower bound on the primary contribution proxy and no severe drawdown concentration. Confirm on new mature weekly outcomes before raising its weight.
7. **Measure live rank over the full reputation horizon.** A one-round top percentile is noise. Establish a low-risk, un-staked live track record after the model passes offline gates, monitor the exact round scores and selected-submission status, and use a rolling 52-week score window before calling the rank stable. Do not increase stake to compensate for weak evidence.

## Decision gates

| Gate | Required evidence | Current status |
|---|---|---|
| Account rank | At least one scored Classic submission | Not met: 0 submissions, 0 scored rounds |
| Candidate quality | Positive out-of-time CORR and incremental contribution | Not met: frozen Jupiter candidate BMC -0.00210 |
| Fresh confirmation | Mature labels after the exposed holdout | Not available: latest fully labeled date 2026-07-31 |
| Live Top 1% probability | Calibrated against the full official score and a long live track record | Not estimable yet |

The practical objective is to earn the right to estimate Top 1% probability: first pass prospective validation, then accumulate round-aligned live scores. No defensible model can promise or currently support a high probability of Top 1% for this account.

## Reproducibility

Run the authenticated, read-only audit:

```bash
source .env
python3 competition/rank_audit.py --output storage/competition/rank_snapshot.json
```

The snapshot includes only model names, submission/score counts, rank summaries, current round configuration, and Top 1% metric distributions. It excludes API credentials, account identifiers, wallet fields, and stake balances.
