"""Deterministic, non-mutating Research Agent workflow contracts.

The Research Agent may propose and execute a local experiment, but it is not a
statistical or production authority.  This module validates a plan before a
job is started and makes all account-changing actions explicit hard failures.
It does not train, upload, submit, stake, create model IDs or promote a model.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


VERSION = "research-agent-workflow-v1"
TARGET = "target_jupiter_60"
FORBIDDEN_ACTIONS = (
    "upload",
    "submit",
    "stake",
    "mutate_model_id",
    "replace_champion",
    "promote_production",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_plan(
    *,
    objective: str,
    family: str,
    hypothesis: str,
    experiment_id: str,
    source_paths: Iterable[str | Path] = (),
    horizon_weeks: int | None = None,
    target: str = TARGET,
    dataset_version: str = "v6.0",
    embargo_eras: int = 13,
    consumed_period_policy: str = "diagnostic_only",
) -> dict[str, Any]:
    """Build a pre-registered local experiment plan with immutable inputs."""
    if not objective.strip() or not family.strip() or not hypothesis.strip() or not experiment_id.strip():
        raise ValueError("objective, family, hypothesis and experiment_id are required")
    if horizon_weeks is not None and horizon_weeks < 1:
        raise ValueError("horizon_weeks must be positive or None")
    if embargo_eras < 0:
        raise ValueError("embargo_eras must be non-negative")
    artifacts = []
    for raw_path in source_paths:
        path = Path(raw_path)
        artifacts.append({
            "path": str(path),
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
        })
    core = {
        "objective": objective,
        "family": family,
        "hypothesis": hypothesis,
        "experiment_id": experiment_id,
        "horizon_weeks": horizon_weeks,
        "target": target,
        "dataset_version": dataset_version,
        "embargo_eras": embargo_eras,
        "consumed_period_policy": consumed_period_policy,
        "artifacts": artifacts,
    }
    plan_id = "agent_plan_" + canonical_hash(core)[:16]
    return {
        "version": VERSION,
        "plan_id": plan_id,
        "created_utc": _utc_now(),
        **core,
        "validation": {
            "method": "nested_walk_forward_prequential",
            "selection_eligible": False,
            "holdout_selection": False,
            "target_maturity_required": True,
            "official_nmmc_required_for_production": True,
        },
        "actions": {
            "train_local": True,
            "write_oof": True,
            "write_shadow": True,
            "upload": False,
            "submit": False,
            "stake": False,
            "mutate_model_id": False,
            "replace_champion": False,
            "promote_production": False,
        },
        "status": "PROPOSED",
        "decision_authority": "deterministic_quality_gate_and_explicit_user_approval",
    }


def validate_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Return deterministic validation findings; never mutate the plan."""
    errors: list[str] = []
    warnings: list[str] = []
    if plan.get("version") != VERSION:
        errors.append("unsupported_plan_version")
    for field in ("plan_id", "objective", "family", "hypothesis", "experiment_id"):
        if not str(plan.get(field, "")).strip():
            errors.append(f"missing:{field}")
    if plan.get("target") != TARGET:
        errors.append("official_target_must_remain_target_jupiter_60")
    validation = plan.get("validation") if isinstance(plan.get("validation"), Mapping) else {}
    if validation.get("selection_eligible") is not False:
        errors.append("selection_eligible_must_be_false_before_fresh_mature_evidence")
    if validation.get("holdout_selection") is not False:
        errors.append("holdout_selection_must_be_false")
    if validation.get("target_maturity_required") is not True:
        errors.append("target_maturity_gate_missing")
    actions = plan.get("actions") if isinstance(plan.get("actions"), Mapping) else {}
    for action in FORBIDDEN_ACTIONS:
        if actions.get(action) is not False:
            errors.append(f"forbidden_action_enabled:{action}")
    if plan.get("status") not in {"PROPOSED", "RESEARCH"}:
        errors.append("agent_cannot_assign_validated_or_production_status")
    if plan.get("consumed_period_policy") != "diagnostic_only":
        warnings.append("consumed_period_policy_is_not_diagnostic_only")
    artifacts = plan.get("artifacts") if isinstance(plan.get("artifacts"), list) else []
    missing = [row.get("path") for row in artifacts if row.get("exists") is not True]
    if missing:
        warnings.append(f"missing_source_artifacts:{len(missing)}")
    return {
        "version": VERSION,
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "mutations_allowed": False,
        "production_authorized": False,
        "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable", "neutral_churn": "unavailable"},
    }


def render_plan(plan: Mapping[str, Any], validation: Mapping[str, Any]) -> str:
    lines = [
        "# Research Agent Experiment Plan",
        "",
        f"- Plan: `{plan.get('plan_id')}`",
        f"- Status: `{plan.get('status')}`",
        f"- Target: `{plan.get('target')}`",
        f"- Validation: `{validation.get('valid')}`",
        "",
        "The plan is a deterministic local research contract. It cannot upload, submit, stake, modify model IDs, replace the Champion or promote production.",
        "",
        "## Hypothesis",
        "",
        str(plan.get("hypothesis", "")),
        "",
        "## Checks",
        "",
    ]
    lines.extend(f"- Error: `{value}`" for value in validation.get("errors", []))
    lines.extend(f"- Warning: `{value}`" for value in validation.get("warnings", []))
    if not validation.get("errors") and not validation.get("warnings"):
        lines.append("- No validation findings.")
    lines += [
        "",
        "The Research Agent may prepare an experiment and summarize artifacts. Statistical acceptance remains with deterministic quality gates; production promotion requires explicit user approval and mature official NMMC evidence.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    validation = validate_plan(plan)
    payload = {"plan": plan, "validation": validation}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(render_plan(plan, validation), encoding="utf-8")
    print(json.dumps({"valid": validation["valid"], "output": str(args.output)}, ensure_ascii=False))
    return 0 if validation["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
