from pathlib import Path

import pandas as pd
import pytest

from competition.pit_feature_store import (
    read_feature_store,
    validate_feature_frame,
    write_feature_store,
)


HASH_A = "a" * 64
HASH_B = "b" * 64


def _inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(
        {
            "numerai_ticker": ["AAA", "BBB"],
            "date": ["2024-01-05", "2024-01-05"],
            "available_at": ["2024-01-03T12:00:00Z", "2024-01-04T12:00:00Z"],
            "revenue_yoy": [0.1, 0.2],
            "cash_flow_quality": [0.4, 0.5],
        }
    )
    lineage = pd.DataFrame(
        {
            "feature_id": ["sec.revenue_yoy", "sec.cash_flow_quality"],
            "feature_name": ["revenue_yoy", "cash_flow_quality"],
            "feature_family": ["fundamental", "fundamental"],
            "source": ["SEC", "SEC"],
            "feature_version": ["sec-v2", "sec-v2"],
            "source_hash": [HASH_A, HASH_B],
            "calculation_version": ["calc-1", "calc-1"],
            "knowledge_cutoff": ["2024-01-04T00:00:00Z", "2024-01-04T00:00:00Z"],
        }
    )
    return frame, lineage


def test_pit_frame_requires_strictly_prior_information():
    frame, lineage = _inputs()
    validated, canonical, columns = validate_feature_frame(frame, lineage)
    assert len(validated) == 2
    assert list(canonical["feature_name"]) == ["cash_flow_quality", "revenue_yoy"]
    assert columns == ["revenue_yoy", "cash_flow_quality"]

    same_day = frame.copy()
    same_day.loc[0, "available_at"] = "2024-01-05T00:00:00Z"
    with pytest.raises(ValueError, match="future or same-timestamp"):
        validate_feature_frame(same_day, lineage)


def test_pit_frame_rejects_duplicate_keys_and_missing_lineage():
    frame, lineage = _inputs()
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate keys"):
        validate_feature_frame(duplicate, lineage)

    missing = lineage.iloc[[0]].copy()
    with pytest.raises(ValueError, match="missing lineage"):
        validate_feature_frame(frame, missing)


def test_write_is_immutable_and_records_hashes(tmp_path: Path):
    frame, lineage = _inputs()
    output = tmp_path / "features.parquet"
    manifest = write_feature_store(frame, lineage, output, source_snapshot_hash=HASH_A)
    assert manifest["schema_version"] == "pit-feature-store-v1"
    assert manifest["selection_eligible"] is False
    assert Path(str(output) + ".lineage.parquet").is_file()
    assert Path(str(output) + ".manifest.json").is_file()
    restored, restored_lineage, verified = read_feature_store(output, require_selection_eligible=False)
    assert len(restored) == 2
    assert len(restored_lineage) == 2
    assert verified["feature_count"] == 2
    with pytest.raises(FileExistsError, match="overwrite"):
        write_feature_store(frame, lineage, output, source_snapshot_hash=HASH_A)


def test_invalid_source_hash_is_rejected():
    frame, lineage = _inputs()
    with pytest.raises(ValueError, match="SHA-256"):
        write_feature_store(frame, lineage, "/tmp/pit-feature-store-test.parquet", source_snapshot_hash="bad")


def test_lineage_knowledge_cutoff_cannot_be_in_the_future():
    frame, lineage = _inputs()
    lineage["knowledge_cutoff"] = "2024-01-05T00:00:00Z"
    with pytest.raises(ValueError, match="knowledge_cutoff"):
        validate_feature_frame(frame, lineage)
