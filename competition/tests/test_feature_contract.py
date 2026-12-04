import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def test_unity_history_feature_contract_matches_manifest():
    contract = yaml.safe_load(
        (ROOT / "config/features/unity_historical_features.yaml").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (ROOT / contract["source"]["feature_manifest"]).read_text(encoding="utf-8")
    )
    declared = manifest["feature_sets"][contract["source"]["feature_set"]]
    selected = [
        feature
        for feature in declared
        if feature not in contract["source"]["exclude_features"]
    ]
    assert len(declared) == contract["source"]["base_feature_count_declared"]
    assert len(selected) == contract["source"]["numeric_feature_count_after_exclusion"]
    assert contract["source"]["target"] == "target_jupiter_60"
    assert [item["name"] for item in contract["transforms"]] == [
        "hist_rank_52w",
        "mean_delta_13_52w",
        "weeks_since_high_52w",
        "staleness_w",
    ]
