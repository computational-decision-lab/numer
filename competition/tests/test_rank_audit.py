import pytest

from competition.rank_audit import _scored_round_count, parse_auth, summarize_leaderboard


def test_rank_summary_uses_top_fraction_of_rank_field_and_reports_joint_metrics():
    rows = [
        {"rank": rank, "corj60Rep": rank / 1000, "mmcRep": 0.01 - rank / 10000,
         "bmcRep": 0.02 - rank / 10000}
        for rank in range(1, 101)
    ]
    result = summarize_leaderboard(rows, top_fraction=0.01)
    assert result["max_rank"] == 100
    assert result["top_rank_cutoff"] == 1
    assert result["top_rank_entries"] == 1
    assert result["top_rank_metric_summary"]["corj60Rep"]["median"] == 0.001
    assert result["top_rank_metric_summary"]["mmcRep"]["n"] == 1


def test_rank_summary_handles_ties_and_missing_metric_values():
    rows = [
        {"rank": 1, "corj60Rep": 0.02},
        {"rank": 1, "corj60Rep": 0.04, "mmcRep": 0.01},
        {"rank": 2, "corj60Rep": 0.01},
    ]
    result = summarize_leaderboard(rows, top_fraction=0.5)
    assert result["top_rank_cutoff"] == 1
    assert result["top_rank_entries"] == 2
    assert result["top_rank_metric_summary"]["corj60Rep"]["median"] == 0.03
    assert result["top_rank_metric_summary"]["bmcRep"]["n"] == 0


def test_rank_summary_rejects_invalid_fraction_and_empty_ranked_board():
    with pytest.raises(ValueError, match="top_fraction"):
        summarize_leaderboard([], top_fraction=0)
    assert summarize_leaderboard([{"rank": None}])["top_rank_cutoff"] is None


@pytest.mark.parametrize("auth", ["", "abc", "Token public$", "Token $secret"])
def test_parse_auth_rejects_incomplete_credentials(auth):
    with pytest.raises(ValueError, match="public/secret"):
        parse_auth(auth)


def test_parse_auth_accepts_token_prefix_without_exposing_values():
    assert parse_auth("Token public-id$secret-key") == ("public-id", "secret-key")


def test_scored_round_count_deduplicates_score_metrics_within_each_round():
    scores = [
        {"roundNumber": 10, "displayName": "corr60"},
        {"roundNumber": 10, "displayName": "mmc60"},
        {"roundNumber": 11, "displayName": "corr60"},
        {"roundNumber": None, "displayName": "pending"},
    ]
    assert _scored_round_count(scores) == 2
