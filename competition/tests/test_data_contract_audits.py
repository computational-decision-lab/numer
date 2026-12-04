import json

import pandas as pd

from competition.cross_sectional_alpha_audit import audit_cross_sectional_contract
from competition.sec_pit_classic_audit import audit_sec_inputs


def test_cross_sectional_audit_requires_point_in_time_group_map(tmp_path):
    manifest = tmp_path / "features.json"
    source = tmp_path / "source.parquet"
    manifest.write_text(json.dumps({"feature_sets": {"medium": ["feature_a", "feature_country"]}}))
    pd.DataFrame(
        {
            "id": ["2020-01-03:AAA US"],
            "date": ["2020-01-03"],
            "feature_a": [2],
            "feature_country": ["US"],
        }
    ).to_parquet(source, index=False)
    audit = audit_cross_sectional_contract(feature_manifest=manifest, source=source)
    assert audit["decision"] == "BLOCKED_DATA_CONTRACT"
    assert audit["group_columns"]["country_only"] == ["feature_country"]
    assert audit["group_columns"]["sector_or_industry"] == []


def test_sec_audit_distinguishes_pipeline_code_from_classic_data(tmp_path):
    classic = tmp_path / "classic.parquet"
    validation = tmp_path / "validation.parquet"
    frame = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US", "BBB US"],
            "date": ["2020-01-03", "2020-01-03"],
            "target_jupiter_60": [0.2, 0.8],
        }
    )
    frame.to_parquet(classic, index=False)
    frame.to_parquet(validation, index=False)
    audit = audit_sec_inputs(classic_path=classic, validation_path=validation, search_roots=[tmp_path / "empty"])
    assert audit["gates"]["classic_source_present"] is True
    assert audit["gates"]["classic_historical_mapping_present"] is False
    assert audit["gates"]["classic_pit_feature_table_present"] is False
    assert audit["decision"] == "BLOCKED_DATA_CONTRACT"
