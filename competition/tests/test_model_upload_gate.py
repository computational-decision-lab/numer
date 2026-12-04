from datetime import datetime, timezone

from competition.model_upload_gate import evaluate_activation_gate


NOW = datetime(2026, 11, 6, 12, 30, tzinfo=timezone.utc)
ROUND = {
    "number": 1393,
    "target": "target_jupiter_60",
    "openTime": "2026-11-06T12:00:00Z",
    "closeTime": "2026-11-06T13:00:00Z",
}
MODEL = {
    "id": "model-id",
    "submissionWebhook": None,
    "computePickleUpload": {
        "id": "pickle-id",
        "validationStatus": "validated",
        "dataVersion": "v6.0",
        "dockerImage": "numerai_predict_py_3_13:e782c7d",
        "dockerImageName": "Python 3.13",
        "runtime": "Python 3.13",
        "assignedModelSlots": [],
    },
}


def test_validated_v6_upload_can_activate_only_on_open_jupiter_round():
    result = evaluate_activation_gate(ROUND, MODEL, "pickle-id", now=NOW)
    assert result["ready"] is True
    assert result["blockers"] == []
    assert result["already_assigned"] is False


def test_old_ender_round_is_blocked_even_when_pickle_is_validated():
    old_round = dict(ROUND, number=1392, target="target_ender_60",
                     openTime="2026-11-05T13:00:00Z")
    result = evaluate_activation_gate(old_round, MODEL, "pickle-id", now=NOW)
    assert result["ready"] is False
    assert any("切换前开放" in reason for reason in result["blockers"])
    assert any("不是 target_jupiter_60" in reason for reason in result["blockers"])


def test_v5_runtime_and_webhook_conflicts_are_blocked():
    model = {**MODEL, "submissionWebhook": "https://example.invalid/hook",
             "computePickleUpload": {**MODEL["computePickleUpload"],
                                     "dockerImage": "numerai_predict_py_3_10:f1a3f48",
                                     "dockerImageName": "Python 3.10 (v5)",
                                     "runtime": "Python 3.10 (v5)"}}
    result = evaluate_activation_gate(ROUND, model, "pickle-id", now=NOW)
    assert result["ready"] is False
    assert any("Python 3.13" in reason for reason in result["blockers"])
    assert any("webhook" in reason for reason in result["blockers"])


def test_activation_requires_open_window_and_matching_upload_id():
    closed_round = dict(ROUND, closeTime="2026-11-06T12:30:00Z")
    result = evaluate_activation_gate(closed_round, MODEL, "other-id", now=NOW)
    assert result["ready"] is False
    assert any("没有开放中" in reason for reason in result["blockers"])
    assert any("不属于该模型" in reason for reason in result["blockers"])
