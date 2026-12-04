import math

from competition.live_scorecard import summarize_scorecard


def test_scorecard_separates_unselected_submission_from_pending_score():
    report = summarize_scorecard(
        model={"id": "model-id", "name": "pilot"},
        current_round={"number": 1392, "target": "target_ender_60"},
        submissions=[{
            "id": "submission-id",
            "selected": False,
            "tickersAcceptedCount": 7128,
            "tickersSubmittedCount": 7128,
            "round": {"number": 1392, "target": "target_ender_60"},
        }],
        scores=[],
    )
    assert report["summary"]["submission_count"] == 1
    assert report["summary"]["selected_rounds"] == []
    assert report["summary"]["official_score_status"] == "pending_or_unavailable"
    assert report["submissions"][0]["coverage_fraction"] == 1.0
    assert report["summary"]["offline_bmc_is_not_nmmc"] is True


def test_scorecard_groups_resolved_metrics_without_calling_bmc_nmmc():
    report = summarize_scorecard(
        model={"id": "model-id", "name": "pilot"},
        current_round={"number": 1393, "target": "target_jupiter_60"},
        submissions=[{
            "selected": True,
            "tickersAcceptedCount": 10,
            "tickersSubmittedCount": 12,
            "round": {"number": 1393, "target": "target_jupiter_60"},
        }],
        scores=[
            {"roundNumber": 1393, "displayName": "ncorj60", "value": 0.01, "resolved": True},
            {"roundNumber": 1393, "displayName": "nmmc60", "value": 0.02, "resolved": True},
        ],
    )
    assert report["summary"]["selected_rounds"] == [1393]
    assert report["summary"]["resolved_rounds"] == [1393]
    assert report["summary"]["mature_score_rounds"] == [1393]
    assert report["summary"]["provisional_score_rounds"] == []
    assert report["summary"]["score_value_count"] == 2
    assert report["summary"]["provisional_score_entry_count"] == 0
    assert report["summary"]["official_score_status"] == "resolved"
    assert report["round_summaries"] == [{
        "round_number": 1393,
        "score_entry_count": 2,
        "score_value_count": 2,
        "resolved_score_entry_count": 2,
        "provisional_score_entry_count": 0,
        "scores": [
            {"display_name": "ncorj60", "value": 0.01, "version": None,
             "day": None, "date": None, "submission_id": None, "resolved": True},
            {"display_name": "nmmc60", "value": 0.02, "version": None,
             "day": None, "date": None, "submission_id": None, "resolved": True},
        ],
        "resolved": True,
        "score_status": "resolved",
    }]
    assert report["submissions"][0]["coverage_fraction"] == 10 / 12


def test_scorecard_marks_unresolved_metric_as_provisional_when_value_exists():
    report = summarize_scorecard(
        model={"id": "model-id", "name": "pilot"},
        current_round=None,
        submissions=[],
        scores=[{"roundNumber": 1393, "displayName": "nmmc60", "value": 0.02, "resolved": False}],
    )
    assert report["summary"]["resolved_score_entry_count"] == 0
    assert report["summary"]["score_value_count"] == 1
    assert report["summary"]["provisional_score_entry_count"] == 1
    assert report["summary"]["mature_score_rounds"] == []
    assert report["summary"]["provisional_score_rounds"] == [1393]
    assert report["summary"]["official_score_status"] == "provisional_pending"
    assert report["round_summaries"][0]["resolved"] is False
    assert report["round_summaries"][0]["score_status"] == "provisional_pending"


def test_scorecard_does_not_count_missing_or_nonfinite_values_as_provisional():
    report = summarize_scorecard(
        model={"id": "model-id", "name": "pilot"},
        current_round=None,
        submissions=[],
        scores=[
            {"roundNumber": 1393, "displayName": "nmmc60", "value": None, "resolved": False},
            {"roundNumber": 1393, "displayName": "ncorj60", "value": math.inf, "resolved": False},
        ],
    )
    assert report["summary"]["score_value_count"] == 0
    assert report["summary"]["provisional_score_entry_count"] == 0
    assert report["summary"]["provisional_score_rounds"] == []
    assert report["summary"]["official_score_status"] == "pending_or_unavailable"


def test_scorecard_keeps_mature_state_visible_when_newer_rows_are_provisional():
    report = summarize_scorecard(
        model={"id": "model-id", "name": "pilot"},
        current_round=None,
        submissions=[],
        scores=[
            {"roundNumber": 1393, "displayName": "nmmc60", "value": 0.02, "resolved": True},
            {"roundNumber": 1394, "displayName": "nmmc60", "value": 0.01, "resolved": False},
        ],
    )
    assert report["summary"]["mature_score_rounds"] == [1393]
    assert report["summary"]["provisional_score_rounds"] == [1394]
    assert report["summary"]["official_score_status"] == "provisional_pending"


def test_scorecard_preserves_same_metric_versions_and_nulls_nonfinite_values():
    report = summarize_scorecard(
        model={"id": "model-id", "name": "pilot"},
        current_round=None,
        submissions=[],
        scores=[
            {"roundNumber": 1393, "displayName": "nmmc60", "value": 0.01,
             "version": "v1", "resolved": False},
            {"roundNumber": 1393, "displayName": "nmmc60", "value": math.nan,
             "version": "v2", "resolved": True},
        ],
    )
    rows = report["round_summaries"][0]["scores"]
    assert [row["version"] for row in rows] == ["v1", "v2"]
    assert rows[1]["value"] is None
