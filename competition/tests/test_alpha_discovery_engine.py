import pytest

from competition.alpha_discovery import AlphaRegistry, build_multidimensional_registry
from competition.alpha_discovery_engine import (
    TARGET,
    build_plan,
    record_diagnostic_evidence,
    validate_plan,
)


def _registry():
    return build_multidimensional_registry(horizons=[4, 13, 26, 52, 104], experiment_id="engine-test")


def test_plan_stages_horizons_and_blocks_missing_data_contracts():
    registry = _registry()
    plan = build_plan(registry, experiment_id="engine-test")
    result = validate_plan(plan, registry)
    stages = {stage["stage_id"]: stage for stage in plan["stages"]}

    assert result["valid"] is True
    assert plan["target"] == TARGET
    assert plan["validation_contract"]["selection_eligible"] is False
    assert stages["baseline_control"]["candidate_count"] == 1
    assert stages["temporal_horizon_rank"]["candidate_count"] == 5
    assert stages["fundamental_pit_ablation"]["status"] == "BLOCKED_DATA_CONTRACT"
    assert stages["peer_relative_ablation"]["status"] == "BLOCKED_DATA_CONTRACT"
    assert stages["cross_horizon_and_state_interactions"]["status"] == "DEFERRED"
    assert stages["cross_horizon_and_state_interactions"]["candidate_count"] == 5
    assert stages["temporal_sec_complementarity"]["status"] == "BLOCKED_DATA_CONTRACT"
    assert stages["temporal_sec_complementarity"]["candidate_count"] == 1
    assert all(value is False for value in plan["actions"].values())


def test_plan_rejects_target_or_production_action_mutation():
    registry = _registry()
    plan = build_plan(registry, experiment_id="engine-test")
    changed = dict(plan)
    changed["target"] = "target_jupiter_20"
    changed["actions"] = {**plan["actions"], "submit": True}
    result = validate_plan(changed, registry)
    assert result["valid"] is False
    assert "official_target_must_remain_target_jupiter_60" in result["errors"]
    assert "forbidden_action_enabled:submit" in result["errors"]


def test_diagnostic_evidence_does_not_change_lifecycle_or_enable_selection(tmp_path):
    registry = _registry()
    alpha = next(record for record in registry.records() if record.transform == "hist_rank" and record.horizon_weeks == 13)
    artifact = tmp_path / "oof-summary.json"
    artifact.write_text('{"rows": 1000}', encoding="utf-8")
    evidence = {
        "alpha_id": alpha.alpha_id,
        "target": TARGET,
        "data_availability": "VERIFIED",
        "coverage": 1.0,
        "model_configuration": {"type": "LightGBM", "seed": 73},
        "oof_results": {"rows": 1000, "eras": 50, "genuinely_oos": True, "target_maturity": "MATURE", "period_status": "consumed_development_diagnostic"},
        "ncorr": 0.01,
        "nbmc": 0.002,
        "confidence_intervals": {"nbmc": [-0.001, 0.004]},
        "time_block_stability": {"positive_blocks": 2, "blocks": 4},
        "model_correlation": 0.8,
        "incremental_contribution": 0.002,
        "multiple_testing_status": "ADJUSTED",
        "evidence_artifacts": [{"path": str(artifact), "sha256": __import__("hashlib").sha256(artifact.read_bytes()).hexdigest()}],
    }
    updated = record_diagnostic_evidence(registry, evidence)
    result = next(record for record in updated.records() if record.alpha_id == alpha.alpha_id)

    assert result.status == "PROPOSED"
    assert result.selection_eligible is False
    assert result.selection_decision == "PENDING"
    assert result.production_status == "NOT_PRODUCTION"
    assert result.nmmc is None
    assert result.nbmc == 0.002


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"target": "target_jupiter_20"}, "target_jupiter_60"),
        ({"nmmc": 0.5}, "governance fields"),
        ({"metrics": {"NMMC": 0.5}}, "governance fields"),
        ({"oof_results": {"rows": 10, "eras": 2, "genuinely_oos": False}}, "genuinely out-of-sample"),
        ({"oof_results": {"rows": 0, "eras": 2, "genuinely_oos": True}}, "positive row and era"),
        ({"oof_results": {"rows": 10, "eras": 2, "genuinely_oos": True, "target_maturity": "UNMATURED"}}, "target_maturity=MATURE"),
    ],
)
def test_evidence_intake_rejects_invalid_contract(changes, match):
    registry = _registry()
    alpha = next(record for record in registry.records() if record.transform == "hist_rank" and record.horizon_weeks == 13)
    evidence = {
        "alpha_id": alpha.alpha_id,
        "target": TARGET,
        "data_availability": "VERIFIED",
        "coverage": 1.0,
        "oof_results": {"rows": 1000, "eras": 50, "genuinely_oos": True},
        "nbmc": 0.002,
    }
    evidence.update(changes)
    with pytest.raises(ValueError, match=match):
        record_diagnostic_evidence(registry, evidence)


def test_registry_roundtrip_after_evidence_intake(tmp_path):
    registry = _registry()
    alpha = registry.records()[0]
    evidence = {
        "alpha_id": alpha.alpha_id,
        "target": TARGET,
        "data_availability": "BLOCKED",
        "coverage": 0.0,
        "oof_results": {"rows": 1, "eras": 1, "genuinely_oos": True},
    }
    updated = record_diagnostic_evidence(registry, evidence)
    output = tmp_path / "registry.json"
    updated.write(output)
    decoded = AlphaRegistry.read(output)
    restored = next(record for record in decoded.records() if record.alpha_id == alpha.alpha_id)
    assert restored.data_availability == "BLOCKED"
    assert restored.selection_eligible is False
