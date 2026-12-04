import json
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from competition import activate_model_upload


def _numerai_payload(assigned_slots):
    now = datetime.now(timezone.utc)
    round_record = {
        "number": 1404,
        "target": "target_jupiter_60",
        "openTime": (now - timedelta(minutes=1)).isoformat(),
        "closeTime": (now + timedelta(hours=1)).isoformat(),
        "resolveTime": (now + timedelta(days=60)).isoformat(),
    }
    model = {
        "id": "model-id",
        "name": "challenger",
        "tournament": 8,
        "submissionWebhook": None,
        "computePickleUpload": {
            "id": "pickle-id",
            "filename": "model.pkl",
            "validationStatus": "validated",
            "triggerStatus": "success",
            "dataVersion": "v6.0",
            "dockerImage": "numerai_predict_py_3_13:e782c7d",
            "dockerImageName": "Python 3.13",
            "runtime": "Python 3.13",
            "assignedModelSlots": assigned_slots,
            "modelId": "model-id" if assigned_slots else None,
        },
    }
    return round_record, model


def _run_cli(monkeypatch, tmp_path, assigned_slots, assignment_result=True):
    round_record, model = _numerai_payload(assigned_slots)
    calls = []

    class FakeNumerAPI:
        def __init__(self, **kwargs):
            assert kwargs == {
                "public_id": "public-id",
                "secret_key": "secret-key",
                "show_progress_bars": False,
            }

        def raw_query(self, query, variables=None, authorization=False):
            calls.append(query)
            if query == activate_model_upload.STATUS_QUERY:
                return {"data": {
                    "rounds": [round_record],
                    "account": {"models": [model]},
                }}
            if query == activate_model_upload.SUBMISSIONS_QUERY:
                return {"data": {"submissions": []}}
            if "assignPickleToModel" in query:
                return {"data": {"assignPickleToModel": assignment_result}}
            raise AssertionError("Unexpected Numerai query")

    monkeypatch.setenv("NUMERAI_MCP_AUTH", "public-id$secret-key")
    monkeypatch.setitem(sys.modules, "numerapi", SimpleNamespace(NumerAPI=FakeNumerAPI))
    report_path = tmp_path / "activation-report.json"
    result = activate_model_upload.main([
        "--model-name", "challenger",
        "--pickle-id", "pickle-id",
        "--report", str(report_path),
        "--activate",
    ])
    return result, calls, json.loads(report_path.read_text(encoding="utf-8"))


def test_already_assigned_report_distinguishes_current_state_from_this_run(
        monkeypatch, tmp_path, capsys):
    result, calls, report = _run_cli(
        monkeypatch, tmp_path, [{"id": "model-id"}]
    )

    assert result == 0
    assert report["activation_requested"] is True
    assert report["currently_assigned"] is True
    assert report["activation_performed"] is False
    assert "activated" not in report
    assert not any("assignPickleToModel" in query for query in calls)
    assert json.loads(capsys.readouterr().out) == report


def test_successful_assignment_report_records_final_state(
        monkeypatch, tmp_path, capsys):
    result, calls, report = _run_cli(monkeypatch, tmp_path, [])

    assert result == 0
    assert report["activation_requested"] is True
    assert report["currently_assigned"] is True
    assert report["activation_performed"] is True
    assert "activated" not in report
    assert sum("assignPickleToModel" in query for query in calls) == 1
    assert json.loads(capsys.readouterr().out) == report
