import json
from pathlib import Path

from competition.master_goal_acceptance_audit import render_markdown, run_audit


ROOT = Path(__file__).resolve().parents[2]


def test_master_goal_audit_is_read_only_and_keeps_unresolved_gates_explicit():
    result = run_audit(ROOT)

    assert result["read_only"] is True
    assert result["overall_status"] == "INCOMPLETE"
    assert result["non_negotiable"] == {
        "production_changed": False,
        "automatic_submission": False,
        "automatic_staking": False,
        "nmmc_fabricated": False,
        "consumed_holdout_reused_for_selection": False,
    }
    assert result["status_counts"]["BLOCKED"] >= 1
    assert any(row["requirement"] == "SEC Classic-wide PIT contract" and row["status"] == "BLOCKED" for row in result["records"])
    assert any(
        row["requirement"] == "PIT feature store contract and lineage gate"
        and row["status"] == "PARTIAL"
        for row in result["records"]
    )
    assert any(
        row["requirement"] == "TabM evaluated on fair full support"
        and row["status"] == "PASS"
        and any("TABM_FULL_SUPPORT_ALPHA_QUALITY.json" in evidence for evidence in row["evidence"])
        for row in result["records"]
    )
    assert any(
        row["requirement"] == "prospective shadow challenger"
        and row["status"] == "PASS"
        and any("prospective_shadow_" in evidence for evidence in row["evidence"])
        for row in result["records"]
    )
    family_row = next(row for row in result["records"] if row["requirement"] == "six Alpha family boundaries evaluated")
    assert any("cross_sectional_v1/CROSS_SECTIONAL_ALPHA_REPORT_V1.md" in evidence for evidence in family_row["evidence"])
    assert any("CROSS_SECTIONAL_ALPHA_AUDIT_V1.md" in evidence for evidence in family_row["evidence"])
    assert "normalization diagnostic only" in family_row["note"]
    assert "resolved official NMMC/NCORR" in result["next_gate"]

    markdown = render_markdown(result)
    assert "official NMMC" in markdown
    assert "selection-ineligible" in markdown


def test_master_goal_audit_uses_fresh_public_contract_and_blocks_missing_auth_fields(tmp_path):
    snapshot_path = tmp_path / "round-contract.json"
    snapshot_path.write_text(
        json.dumps({
            "read_only": True,
            "authenticated": False,
            "current_round": {"number": 1394, "target": "target_jupiter_60"},
            "payout_scores": [{"displayName": "neutral_mmc", "defaultMultiplier": 32}],
            "gates": {"v6_upload_version_listed": False, "python313_supported": False},
        }),
        encoding="utf-8",
    )

    result = run_audit(ROOT, contract_snapshot=snapshot_path)
    public_contract = next(
        row for row in result["records"]
        if row["requirement"] == "public active tournament target and score contract verified"
    )
    runtime_gate = next(
        row for row in result["records"]
        if row["requirement"] == "authenticated v6 upload version and Python 3.13 runtime confirmed"
    )

    assert public_contract["status"] == "PASS"
    assert "round 1394" in public_contract["note"]
    assert runtime_gate["status"] == "BLOCKED"
