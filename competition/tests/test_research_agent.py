from competition.research_agent import build_plan, validate_plan


def test_agent_plan_is_stable_and_non_mutating(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("source", encoding="utf-8")
    plan = build_plan(
        objective="test a stability hypothesis",
        family="stability_decay",
        hypothesis="freshness may add information",
        experiment_id="test_exp",
        source_paths=[source],
    )
    validation = validate_plan(plan)
    assert validation["valid"] is True
    assert validation["mutations_allowed"] is False
    assert validation["production_authorized"] is False
    assert plan["validation"]["selection_eligible"] is False
    assert plan["actions"]["submit"] is False
    assert plan["artifacts"][0]["sha256"]


def test_agent_plan_rejects_mutating_actions_and_wrong_target():
    plan = build_plan(
        objective="test",
        family="temporal",
        hypothesis="test",
        experiment_id="test_exp",
    )
    plan["target"] = "target_ender_60"
    plan["actions"]["submit"] = True
    result = validate_plan(plan)
    assert result["valid"] is False
    assert "official_target_must_remain_target_jupiter_60" in result["errors"]
    assert "forbidden_action_enabled:submit" in result["errors"]
