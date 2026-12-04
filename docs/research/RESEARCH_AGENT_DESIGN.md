# Research Agent Design

The Research Agent is a bounded orchestration layer for the Multi-Dimensional Alpha Discovery Engine. It turns a registered hypothesis into a reproducible local experiment plan, runs only approved research commands, and summarizes immutable outputs.

The Agent is not a model selector, statistician of record, or production operator. The official target remains `target_jupiter_60`; an input lookback such as 4, 13, 26, 52 or 104 weeks never changes that target.

## Responsibilities

- Read the Alpha Registry, consumed-period ledger and feature/data manifests.
- Identify untested families or horizons without inspecting a locked holdout for selection.
- Produce a pre-registered plan with a stable plan ID, source hashes, target, embargo and expected outputs.
- Invoke deterministic local feature, training and quality commands when the plan passes validation.
- Preserve rejected, blocked and incomplete experiments.
- Render a report that separates research evidence, shadow evidence and official score evidence.

## Prohibited actions

The Agent cannot upload a pickle, submit predictions, stake NMR, create or modify a model ID, replace the Champion, or promote a candidate to production. It also cannot call BMC/NBMC an official NMMC result or train a stacker on in-sample predictions.

The deterministic contract is implemented in `competition/research_agent.py`. It rejects a plan when the target is changed, holdout selection is enabled, `selection_eligible` is true, or any account-changing action is enabled.

## Decision boundary

The Agent can recommend the next experiment. `competition/alpha_quality_engine.py`, target-maturity checks, OOF lineage checks and the production promotion gate decide whether the evidence is sufficient. Production still requires prospective shadow evaluation, mature official scores and explicit user approval.
