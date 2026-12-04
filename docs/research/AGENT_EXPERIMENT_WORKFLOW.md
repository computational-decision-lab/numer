# Agent Experiment Workflow

Every Agent-run experiment follows the same deterministic sequence.

1. **Read the contract.** Confirm the active target, dataset version, feature schema, consumed periods and current Champion snapshot.
2. **Register the hypothesis.** Record family, horizon, source, transform, expected direction and why the information may be independent.
3. **Freeze the plan.** Write `agent_plan_<hash>.json` with source hashes, chronological folds, embargo, target-maturity requirement and `selection_eligible=false`.
4. **Validate before execution.** `competition/research_agent.py` must report no errors. Missing inputs are a blocked experiment, not an invitation to substitute another dataset.
5. **Run deterministic research.** Generate causal features, train only the declared candidates, and write cross-fitted OOF predictions with lineage and `selection_eligible=false` for consumed periods.
6. **Evaluate.** Use the shared quality engine for per-date metrics, paired block bootstrap, redundancy, decay, concentration and support. Keep NBMC/BMC separate from official NMMC.
7. **Record the decision.** Use `PROPOSED`, `RESEARCH`, `VALIDATED`, `REJECTED` or `BLOCKED_DATA_CONTRACT`. The Agent cannot assign `PRODUCTION`.
8. **Shadow prospective candidates.** On a new Jupiter round, save immutable Champion/Challenger predictions with hashes and do not submit automatically.
9. **Wait for maturity.** Evaluate the official target only after the actual target and score entry mature. Adjacent overlapping rounds are not independent observations.

The workflow is intentionally conservative: a higher consumed-period score may justify a follow-up shadow experiment, but cannot replace the Champion or authorize a submission.
