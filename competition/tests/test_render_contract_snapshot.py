from competition.render_contract_snapshot import render_markdown


def test_contract_renderer_reports_round_payout_and_gates_without_secrets():
    markdown = render_markdown({
        "retrieved_at_utc": "2026-11-07T00:00:00+00:00",
        "retrieved_at_cst": "2026-11-07T08:00:00+08:00",
        "authenticated": False,
        "expected_target": "target_jupiter_60",
        "current_round": {"number": 1393, "target": "target_jupiter_60"},
        "current_round_times_cst": {"closeTime": "2026-11-07T20:00:00+08:00"},
        "payout_scores": [{
            "displayName": "neutral_mmc",
            "name": "neutral_contribution",
            "defaultMultiplier": 32.0,
            "totalScoreDays": 60,
            "returnsLagDays": 2,
            "dataDelayDays": 2,
        }],
        "gates": {"expected_target_confirmed": True, "python313_supported": False},
        "ready_for_release_checks": False,
        "blockers": ["runtime requires authenticated read-only query"],
    })
    assert "Round | `1393`" in markdown
    assert "neutral_mmc" in markdown
    assert "python313_supported" in markdown
    assert "runtime requires authenticated read-only query" in markdown
    assert "secret" not in markdown.lower()
