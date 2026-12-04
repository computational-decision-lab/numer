# Current Numerai Tournament Contract

This is a dated, read-only contract snapshot. The active round API is authoritative; this document does not authorize upload, submission or staking.

- Retrieved UTC: `2026-11-08T10:31:21.817094+00:00`
- Retrieved Beijing time: `2026-11-08T18:31:21.817094+08:00`
- Authenticated API fields: `no`
- Expected target: `target_jupiter_60`

## Active Round

| Field | Value |
|---|---|
| Round | `1394` |
| Target | `target_jupiter_60` |
| Open | `2026-11-07T21:12:20+08:00` |
| Close | `2026-11-10T20:00:00+08:00` |
| Staking close | `2026-11-09T00:00:00+08:00` |
| Resolve | `2027-02-05T00:00:00+08:00` |

## Payout Scores

| Display name | Score | Multiplier | Total days | Returns lag | Data delay |
|---|---|---:|---:|---:|---:|
| `neutral_mmc` | `neutral_contribution` | 32.0 | 60 | 2 | 2 |
| `neutral_corr` | `neutral_correlation` | 8.0 | 60 | 2 | 2 |

## Release Gates

| Gate | Status |
|---|---|
| `minimum_date_reached` | **yes** |
| `new_round_opened_after_cutover` | **yes** |
| `submission_window_open` | **yes** |
| `expected_target_confirmed` | **yes** |
| `payout_configuration_present` | **yes** |
| `v6_upload_version_listed` | **no** |
| `python313_supported` | **no** |

- Ready for release checks: **no**
- Runtime and v6 upload-version fields require an authenticated read-only query when the public API omits them.

## Blockers

- 尚未从本次 API 确认 version=6.0；该字段需要认证的只读查询。
- 尚未从本次 API 确认非 v5 的 Python 3.13 运行环境；该字段需要认证的只读查询。

The snapshot is evidence for research and operations only. It must not be interpreted as a submission result or official score.
