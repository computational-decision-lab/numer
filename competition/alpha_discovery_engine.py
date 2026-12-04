"""Governed plan and evidence intake for multi-dimensional Alpha discovery.

The engine connects the existing feature factories, validation runners and
Alpha registry through a small reproducible contract. It does not train models
or contact Numerai. All experiment evidence remains selection-ineligible until
independent deterministic gates and explicit production review are completed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from competition.alpha_discovery import (
    ALPHA_MULTIPLE_TESTING_STATUSES,
    AlphaRegistry,
    AlphaSpec,
    DEFAULT_HORIZONS,
    sha256_file,
)


VERSION = "alpha-discovery-engine-v1"
TARGET = "target_jupiter_60"
FAMILY_ORDER = (
    "temporal",
    "trend_momentum",
    "fundamental",
    "market_state",
    "cross_sectional",
    "stability_decay",
    "interaction",
)
FORBIDDEN_ACTIONS = (
    "selection",
    "upload",
    "submit",
    "stake",
    "mutate_model_id",
    "replace_champion",
    "promote_production",
)
FORBIDDEN_EVIDENCE_KEYS = {
    "nmmc",
    "selection_eligible",
    "selection_decision",
    "production_status",
}
ALLOWED_EVIDENCE_KEYS = {
    "alpha_id",
    "target",
    "data_availability",
    "coverage",
    "model_configuration",
    "oof_results",
    "ncorr",
    "nbmc",
    "confidence_intervals",
    "time_block_stability",
    "model_correlation",
    "incremental_contribution",
    "multiple_testing_status",
    "evidence_artifacts",
    "notes",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    import hashlib

    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _normalize_horizons(horizons: Iterable[int]) -> tuple[int, ...]:
    values = tuple(dict.fromkeys(int(value) for value in horizons))
    if not values or any(value < 1 for value in values):
        raise ValueError("horizons must contain positive integers")
    return values


def build_plan(
    registry: AlphaRegistry,
    *,
    experiment_id: str,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    input_manifests: Iterable[str | Path] = (),
    consumed_period_policy: str = "diagnostic_only",
) -> dict[str, Any]:
    """Create a bounded, ordered plan from pre-registered Alpha hypotheses."""
    if not experiment_id.strip():
        raise ValueError("experiment_id is required")
    horizons = _normalize_horizons(horizons)
    records = registry.records()
    by_key = {
        (record.family, record.transform, record.horizon_weeks): record
        for record in records
    }
    missing_rank = [
        horizon for horizon in horizons
        if ("temporal", "hist_rank", horizon) not in by_key
    ]
    if missing_rank:
        raise ValueError(f"registry is missing pre-registered rank horizons: {missing_rank}")

    rank_candidates = [
        by_key[("temporal", "hist_rank", horizon)] for horizon in horizons
    ]
    controls = [record for record in records if record.family == "control"]
    if len(controls) != 1:
        raise ValueError(f"registry must contain exactly one control record, found {len(controls)}")
    candidates_by_family: dict[str, list[AlphaSpec]] = {
        family: [record for record in records if record.family == family]
        for family in FAMILY_ORDER
    }
    stages = [
        {
            "stage_id": "baseline_control",
            "title": "Same-support raw Unity control",
            "status": "READY",
            "purpose": "Freeze the control prediction and benchmark alignment used by every staged comparison.",
            "candidate_alpha_ids": [controls[0].alpha_id],
            "candidate_count": 1,
            "requires": ["same_support", "same_target", "immutable_prediction_snapshot"],
        },
        {
            "stage_id": "temporal_horizon_rank",
            "title": "Single-horizon own-history rank ablation",
            "status": "READY",
            "purpose": "Compare the predefined input horizons against the same raw Unity control.",
            "candidate_alpha_ids": [record.alpha_id for record in rank_candidates],
            "candidate_count": len(rank_candidates),
            "requires": ["same_support", "same_target", "same_model", "chronological_oof"],
        },
        {
            "stage_id": "temporal_family_followups",
            "title": "Additional temporal transforms",
            "status": "GATED",
            "purpose": "Evaluate rolling levels, variability and high/low distance only after the rank control round is recorded.",
            "candidate_alpha_ids": [
                record.alpha_id
                for record in candidates_by_family["temporal"]
                if record.transform != "hist_rank"
            ],
            "candidate_count": sum(
                record.transform != "hist_rank" for record in candidates_by_family["temporal"]
            ),
            "requires": ["same_support", "same_target", "chronological_oof"],
        },
    ]

    stage_specs = {
        "trend_momentum": (
            "trend_momentum_ablation",
            "Trend and momentum feature-family ablation",
            "GATED",
            "Execute after the single-horizon temporal rank round is recorded.",
        ),
        "stability_decay": (
            "stability_decay_ablation",
            "Stability and signal-freshness ablation",
            "GATED",
            "Use matured historical outcomes for predictive decay; feature staleness is only an input diagnostic.",
        ),
        "market_state": (
            "market_state_ablation",
            "Market-state conditional diagnostic",
            "GATED",
            "Evaluate state variables as diagnostics before testing state-conditioned predictions.",
        ),
        "fundamental": (
            "fundamental_pit_ablation",
            "SEC point-in-time fundamental ablation",
            "BLOCKED_DATA_CONTRACT",
            "Requires Classic-wide historical security mapping, filing availability and delisted-security coverage.",
        ),
        "cross_sectional": (
            "peer_relative_ablation",
            "Sector and peer-relative ablation",
            "BLOCKED_DATA_CONTRACT",
            "Requires a verified historical sector or peer map; current-era ranks are not a substitute.",
        ),
    }
    for family in FAMILY_ORDER[1:-1]:
        stage_id, title, status, rationale = stage_specs[family]
        family_records = candidates_by_family[family]
        stages.append({
            "stage_id": stage_id,
            "title": title,
            "status": status,
            "purpose": rationale,
            "candidate_alpha_ids": [record.alpha_id for record in family_records],
            "candidate_count": len(family_records),
            "requires": [],
        })
    interactions = candidates_by_family["interaction"]
    deferred_interactions = [record for record in interactions if record.contract_status == "DEFERRED"]
    blocked_interactions = [record for record in interactions if record.contract_status == "BLOCKED_DATA_CONTRACT"]
    stages.extend([
        {
            "stage_id": "cross_horizon_and_state_interactions",
            "title": "Cross-horizon and market-state interactions",
            "status": "DEFERRED",
            "purpose": "Test only after the corresponding single-family OOF candidates show complementary value.",
            "candidate_alpha_ids": [record.alpha_id for record in deferred_interactions],
            "candidate_count": len(deferred_interactions),
            "requires": ["single_family_oof_evidence", "same_support", "cross_fitted_evaluation"],
        },
        {
            "stage_id": "temporal_sec_complementarity",
            "title": "Temporal Alpha complemented by SEC PIT",
            "status": "BLOCKED_DATA_CONTRACT",
            "purpose": "Requires Classic-wide point-in-time SEC mapping and independent OOF candidates.",
            "candidate_alpha_ids": [record.alpha_id for record in blocked_interactions],
            "candidate_count": len(blocked_interactions),
            "requires": ["classic_wide_sec_mapping", "filing_availability", "delisted_security_coverage"],
        },
    ])

    manifests = []
    for raw_path in input_manifests:
        path = Path(raw_path)
        manifests.append({
            "path": str(path.resolve()),
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
        })

    core = {
        "experiment_id": experiment_id,
        "target": TARGET,
        "dataset_version": "v6.0",
        "horizons_weeks": list(horizons),
        "consumed_period_policy": consumed_period_policy,
        "registry_alpha_ids": [record.alpha_id for record in records],
        "stages": stages,
        "input_manifests": manifests,
    }
    return {
        "version": VERSION,
        "plan_id": "alpha_plan_" + _canonical_hash(core)[:16],
        "created_utc": _utc_now(),
        **core,
        "validation_contract": {
            "method": "nested_walk_forward_prequential",
            "target_maturity_required": True,
            "consumed_period_selection_allowed": False,
            "benchmark_proxy_is_nmmc": False,
            "selection_eligible": False,
        },
        "actions": {action: False for action in FORBIDDEN_ACTIONS},
        "production_champion_changed": False,
        "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable", "neutral_churn": "unavailable"},
    }


def validate_plan(plan: Mapping[str, Any], registry: AlphaRegistry) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if plan.get("version") != VERSION:
        errors.append("unsupported_plan_version")
    if plan.get("target") != TARGET:
        errors.append("official_target_must_remain_target_jupiter_60")
    validation = plan.get("validation_contract")
    if not isinstance(validation, Mapping):
        validation = {}
    if validation.get("selection_eligible") is not False:
        errors.append("selection_must_remain_disabled")
    if validation.get("target_maturity_required") is not True:
        errors.append("target_maturity_gate_missing")
    actions = plan.get("actions")
    if not isinstance(actions, Mapping):
        actions = {}
    for action in FORBIDDEN_ACTIONS:
        if actions.get(action) is not False:
            errors.append(f"forbidden_action_enabled:{action}")

    registry_by_id = {record.alpha_id: record for record in registry.records()}
    plan_ids = plan.get("registry_alpha_ids")
    if not isinstance(plan_ids, list) or set(plan_ids) != set(registry_by_id):
        errors.append("registry_snapshot_mismatch")
    seen: set[str] = set()
    stages = plan.get("stages") if isinstance(plan.get("stages"), list) else []
    for stage in stages:
        stage_id = str(stage.get("stage_id", ""))
        candidate_ids = stage.get("candidate_alpha_ids")
        if not isinstance(candidate_ids, list):
            errors.append(f"candidate_ids_missing:{stage_id}")
            continue
        for alpha_id in candidate_ids:
            if alpha_id in seen:
                errors.append(f"candidate_registered_in_multiple_stages:{alpha_id}")
            seen.add(alpha_id)
            record = registry_by_id.get(alpha_id)
            if record is None:
                errors.append(f"candidate_not_in_registry:{alpha_id}")
                continue
            if record.selection_eligible:
                errors.append(f"registry_candidate_selection_enabled:{alpha_id}")
            if stage.get("status") == "READY" and record.contract_status != "READY":
                errors.append(f"ready_stage_has_unready_contract:{alpha_id}")
        if int(stage.get("candidate_count", -1)) != len(candidate_ids):
            errors.append(f"candidate_count_mismatch:{stage_id}")
        if stage.get("status") == "BLOCKED_DATA_CONTRACT" and not stage.get("purpose"):
            warnings.append(f"blocked_stage_missing_rationale:{stage_id}")

    if seen != set(registry_by_id):
        missing = sorted(set(registry_by_id).difference(seen))
        extra = sorted(seen.difference(registry_by_id))
        errors.append(f"stage_registry_coverage_mismatch:missing={missing[:3]},extra={extra[:3]}")

    return {
        "version": VERSION,
        "plan_id": plan.get("plan_id"),
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "selection_eligible": False,
        "production_authorized": False,
        "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable", "neutral_churn": "unavailable"},
    }


def record_diagnostic_evidence(
    registry: AlphaRegistry,
    payload: Mapping[str, Any],
) -> AlphaRegistry:
    """Attach diagnostic evidence without changing lifecycle or selection state."""
    def nested_keys(value: Any) -> set[str]:
        if isinstance(value, Mapping):
            return {str(key).lower() for key in value} | set().union(*(nested_keys(item) for item in value.values()))
        if isinstance(value, (list, tuple)):
            return set().union(*(nested_keys(item) for item in value)) if value else set()
        return set()

    supplied_forbidden = sorted(FORBIDDEN_EVIDENCE_KEYS.intersection(nested_keys(payload)))
    if supplied_forbidden:
        raise ValueError(f"evidence intake cannot set governance fields: {supplied_forbidden}")
    unknown = sorted(set(payload).difference(ALLOWED_EVIDENCE_KEYS))
    if unknown:
        raise ValueError(f"unknown evidence fields: {unknown}")
    alpha_id = str(payload.get("alpha_id", ""))
    record = next((value for value in registry.records() if value.alpha_id == alpha_id), None)
    if record is None:
        raise ValueError(f"unknown alpha_id: {alpha_id}")
    if payload.get("target") != TARGET:
        raise ValueError("evidence target must be target_jupiter_60")
    oof = payload.get("oof_results")
    if not isinstance(oof, Mapping):
        raise ValueError("oof_results must be an object")
    if oof.get("genuinely_oos") is not True:
        raise ValueError("evidence requires genuinely out-of-sample predictions")
    if int(oof.get("rows", 0)) < 1 or int(oof.get("eras", 0)) < 1:
        raise ValueError("oof_results must include positive row and era counts")
    if (payload.get("ncorr") is not None or payload.get("nbmc") is not None):
        if oof.get("target_maturity") != "MATURE":
            raise ValueError("scored OOF evidence requires target_maturity=MATURE")
        if payload.get("data_availability") != "VERIFIED":
            raise ValueError("scored OOF evidence requires verified data availability")
        if payload.get("coverage") is None:
            raise ValueError("scored OOF evidence requires a measured coverage value")
        if not payload.get("evidence_artifacts"):
            raise ValueError("scored OOF evidence requires at least one hashed evidence artifact")
    if payload.get("data_availability") not in {"VERIFIED", "BLOCKED"}:
        raise ValueError("data_availability must be VERIFIED or BLOCKED")
    if payload.get("multiple_testing_status", "NOT_RUN") not in ALPHA_MULTIPLE_TESTING_STATUSES:
        raise ValueError("unknown multiple_testing_status")
    for artifact in payload.get("evidence_artifacts", []):
        path = Path(str(artifact.get("path", "")))
        if not path.is_file():
            raise ValueError(f"evidence artifact is missing: {path}")
        expected_hash = artifact.get("sha256")
        if not expected_hash:
            raise ValueError(f"evidence artifact requires sha256: {path}")
        if sha256_file(path) != expected_hash:
            raise ValueError(f"evidence artifact hash mismatch: {path}")

    evidence = {
        "data_availability": payload["data_availability"],
        "coverage": payload.get("coverage"),
        "model_configuration": payload.get("model_configuration", {}),
        "oof_results": dict(oof),
        "ncorr": payload.get("ncorr"),
        "nbmc": payload.get("nbmc"),
        "confidence_intervals": payload.get("confidence_intervals", {}),
        "time_block_stability": payload.get("time_block_stability", {}),
        "model_correlation": payload.get("model_correlation"),
        "incremental_contribution": payload.get("incremental_contribution"),
        "multiple_testing_status": payload.get("multiple_testing_status", "NOT_RUN"),
        "notes": payload.get("notes", "Diagnostic evidence only; no selection or production decision."),
    }
    registry.update_evidence(alpha_id, **evidence)
    return registry


def render_plan(plan: Mapping[str, Any], validation: Mapping[str, Any]) -> str:
    lines = [
        "# Alpha Discovery Engine Plan",
        "",
        f"- Plan ID: `{plan.get('plan_id')}`",
        f"- Experiment: `{plan.get('experiment_id')}`",
        f"- Target: `{plan.get('target')}`",
        f"- Horizons: `{', '.join(str(value) + 'w' for value in plan.get('horizons_weeks', []))}`",
        f"- Valid: `{validation.get('valid')}`",
        "- Production Champion changed: `false`",
        "",
        "## Stages",
        "",
        "| Stage | Status | Candidates | Purpose |",
        "|---|---|---:|---|",
    ]
    for stage in plan.get("stages", []):
        purpose = str(stage.get("purpose", "")).replace("|", "\\|")
        lines.append(f"| `{stage['stage_id']}` | `{stage['status']}` | {stage['candidate_count']} | {purpose} |")
    lines += [
        "",
        "## Governance",
        "",
        "The plan is pre-registration and execution governance, not a model result. Consumed periods remain diagnostic only. NBMC is not official NMMC. This engine cannot select, upload, submit, stake, change model IDs, replace the Champion or promote production.",
        "",
    ]
    for error in validation.get("errors", []):
        lines.append(f"- Error: `{error}`")
    for warning in validation.get("warnings", []):
        lines.append(f"- Warning: `{warning}`")
    return "\n".join(lines)


def _parse_horizons(value: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("horizons must be comma-separated positive integers") from exc
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("horizons must contain positive integers")
    return values


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan_parser = sub.add_parser("plan")
    plan_parser.add_argument("--registry", type=Path, required=True)
    plan_parser.add_argument("--experiment-id", required=True)
    plan_parser.add_argument("--horizons", type=_parse_horizons, default=list(DEFAULT_HORIZONS))
    plan_parser.add_argument("--input-manifest", action="append", default=[])
    plan_parser.add_argument("--output", type=Path, required=True)
    plan_parser.add_argument("--overwrite", action="store_true")

    evidence_parser = sub.add_parser("record-evidence")
    evidence_parser.add_argument("--registry", type=Path, required=True)
    evidence_parser.add_argument("--evidence", type=Path, required=True)
    evidence_parser.add_argument("--output", type=Path, required=True)
    evidence_parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    registry = AlphaRegistry.read(args.registry)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    if args.command == "plan":
        plan = build_plan(
            registry,
            experiment_id=args.experiment_id,
            horizons=args.horizons,
            input_manifests=args.input_manifest,
        )
        validation = validate_plan(plan, registry)
        payload = {"plan": plan, "validation": validation}
        _write_json(args.output, payload)
        args.output.with_suffix(".md").write_text(render_plan(plan, validation), encoding="utf-8")
        print(json.dumps({"plan_id": plan["plan_id"], "valid": validation["valid"], "output": str(args.output)}, ensure_ascii=False))
        return 0 if validation["valid"] else 2

    evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
    updated = record_diagnostic_evidence(registry, evidence)
    updated.write(args.output, provenance={
        "source_registry": str(args.registry),
        "source_registry_sha256": sha256_file(args.registry),
        "evidence": str(args.evidence),
        "evidence_sha256": sha256_file(args.evidence),
        "decision_authority": "deterministic_quality_gate_and_explicit_user_approval",
    })
    print(json.dumps({"alpha_id": evidence["alpha_id"], "output": str(args.output), "selection_eligible": False, "nmmc": "unavailable"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
