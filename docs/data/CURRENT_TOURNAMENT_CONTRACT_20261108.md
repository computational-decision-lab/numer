# Current Numerai Tournament Contract

Read-only public GraphQL refresh at `2026-11-08T00:02:51+08:00`.
This document does not authorize upload, submission or staking.  The active
round API remains authoritative.

## Active round

| Field | Value |
|---|---|
| Round | `1394` |
| Target | `target_jupiter_60` |
| Open | `2026-11-07T21:12:20+08:00` |
| Close | `2026-11-10T20:00:00+08:00` |
| Staking close | `2026-11-09T00:00:00+08:00` |
| Resolve | `2027-02-05T00:00:00+08:00` |
| API mode | public, unauthenticated |

## Payout scores

| Display name | Multiplier | Window | Delay |
|---|---:|---:|---:|
| `neutral_mmc` | `32` | 60 scoring days | 2 data-delay days |
| `neutral_corr` | `8` | 60 scoring days | 2 data-delay days |

## Release gate

The public query confirms the round, target, window and payout configuration.
It does not expose the authenticated v6 upload-version list, Python 3.13
runtime list or selected support for Round 1394.  Therefore the release gate is
`ready=false` for any future upload check.  No upload, submission, staking,
model-ID change or Champion replacement was performed.

## Research interpretation

Round 1394 shadow predictions remain read-only and unsubmitted.  Official
NCORR, NMMC and Neutral Churn remain unavailable until a selected submission
has an explicit resolved score entry.  Offline BMC/NBMC remains a benchmark
proxy and is not substituted for NMMC.
