# Agent Governance

## Authority matrix

| Action | Research Agent | Deterministic code | Explicit user approval |
|---|---|---|---|
| Propose a hypothesis | yes | records it | no |
| Generate local features | may invoke | validates causality | no |
| Compute OOF diagnostics | may invoke | owns metrics and gates | no |
| Mark `VALIDATED` | no | quality gate may mark research status | no |
| Upload or submit | no | disabled by default | required, after separate release review |
| Stake NMR | no | disabled | required |
| Replace Champion | no | disabled | required |
| Mark `PRODUCTION` | no | promotion gate only reports readiness | required |

## Required invariants

- The official target remains `target_jupiter_60` unless a fresh contract explicitly changes it.
- Consumed development and revealed holdout periods are diagnostic only.
- Every OOF row has date/ticker support, model and feature hashes, target name and validation fold.
- Every shadow snapshot is immutable and `submission_performed=false`.
- Official `NCORR`, `NMMC` and Neutral Churn are `unavailable` until the API exposes a resolved score entry.
- The current hosted Champion remains unchanged while a Challenger is researched.

The plan validator in `competition/research_agent.py` enforces the hard invariants. Human review is still required for any action that leaves the machine or changes the production account.
