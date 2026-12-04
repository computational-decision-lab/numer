from pathlib import Path

from competition.architecture_audit import build_audit, render_markdown


ROOT = Path(__file__).resolve().parents[2]


def test_architecture_audit_is_read_only_and_target_aligned():
    audit = build_audit(ROOT)
    assert audit["read_only"] is True
    assert audit["contract"]["payload"]["data"]["target"] == "target_jupiter_60"
    assert audit["data"]["feature_manifest"]["target_present"] is True
    assert audit["data"]["train"]["exists"] is (ROOT / "storage/datasets/v6.0/train.parquet").is_file()
    assert audit["data"]["validation"]["exists"] is (ROOT / "storage/datasets/v6.0/validation.parquet").is_file()
    assert any(item["name"] == "Official scoring engine" and item["status"] == "partial" for item in audit["components"])
    assert any(item["name"] == "PIT feature store contract" and item["status"] == "partial" for item in audit["components"])


def test_architecture_audit_refuses_to_claim_production_ready():
    audit = build_audit(ROOT)
    assert audit["architecture_decision"] == "research_ready_but_not_production_ready"
    assert "Official NMMC and post-neutralization Neutral Churn are not locally reproducible yet." in audit["release_blockers"]
    markdown = render_markdown(audit)
    assert "BMC/NBMC 代理指标" in markdown
    assert "临时邮箱" in markdown


def test_audit_report_has_component_table():
    markdown = render_markdown(build_audit(ROOT))
    assert "| 模块 | 状态 | 当前证据 | 主要缺口 |" in markdown
    assert "PIT feature factory" in markdown
    assert "Hybrid external submission channel" in markdown
