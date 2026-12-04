import json

from competition.ender60_alignment_audit import (
    TARGET,
    build_audit,
    inspect_feature_manifest,
    render_markdown,
)


def test_feature_manifest_detects_jupiter_without_ender(tmp_path):
    path = tmp_path / "features.json"
    path.write_text(json.dumps({
        "feature_sets": {"medium": ["a", "b"]},
        "targets": ["target_jupiter_60"],
    }))
    result = inspect_feature_manifest(path)
    assert result["target_present"] is False
    assert TARGET not in result["targets"]


def test_build_audit_blocks_when_target_and_official_manifest_are_missing(tmp_path):
    manifest = tmp_path / "features.json"
    manifest.write_text(json.dumps({"feature_sets": {}, "targets": ["target_jupiter_60"]}))
    audit = build_audit(
        feature_manifest=manifest,
        parquet_roots=[tmp_path],
        include_api=False,
        read_target_values=False,
    )
    assert audit["status"] == "blocked_target_unavailable"
    assert audit["training_started"] is False
    assert audit["model_training_allowed"] is False
    assert any("没有发现" in blocker for blocker in audit["blockers"])
    assert "target_ender_60" in render_markdown(audit)


def test_build_audit_accepts_a_local_target_file_for_schema_stage(tmp_path):
    import pandas as pd

    manifest = tmp_path / "features.json"
    manifest.write_text(json.dumps({"feature_sets": {}, "targets": [TARGET]}))
    frame = pd.DataFrame({
        "numerai_ticker": ["A", "B"],
        "date": ["2020-01-03", "2020-01-03"],
        TARGET: [0.1, 0.2],
    })
    data = tmp_path / "ender.parquet"
    frame.to_parquet(data)
    audit = build_audit(
        target=TARGET,
        feature_manifest=manifest,
        parquet_roots=[data],
        include_api=False,
        read_target_values=True,
    )
    assert audit["target_files"]
    assert audit["target_files"][0]["target_present"] is True
    assert audit["target_files"][0]["target_nonnull"] == 2
