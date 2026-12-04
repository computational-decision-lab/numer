import cloudpickle
import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from competition.portable_predict import save_bundle
from competition.run_prospective_shadow import _raw_subset_features, run_shadow
from competition.train_feature_family_shadow_challenger import materialize_training_panel


FEATURE_COUNT = 688


def _feature_contract(path):
    numeric = [f"feature_{index:03d}" for index in range(FEATURE_COUNT)]
    selected = [*numeric, "feature_country"]
    payload = {
        "group_removed": "constitution",
        "selected_features": selected,
        "selected_features_sha256": hashlib.sha256(
            json.dumps(selected, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return numeric


def test_raw_subset_contract_requires_explicit_order_and_numeric_scope():
    features = ["a", "b"]
    assert _raw_subset_features({"input_contract": "registered_temporal_v1"}) is None
    declared = {
        "input_contract": "raw_feature_subset_v1",
        "feature_names": features,
        "feature_names_sha256": hashlib.sha256(json.dumps(features, separators=(",", ":")).encode()).hexdigest(),
    }
    assert _raw_subset_features(declared) == features
    with pytest.raises(ValueError, match="exclude feature_country"):
        _raw_subset_features({**declared, "feature_names": ["feature_country"]})
    with pytest.raises(ValueError, match="unique"):
        _raw_subset_features({**declared, "feature_names": ["a", "a"]})


def test_materialize_training_panel_joins_full_features_and_respects_cutoff(tmp_path):
    feature_manifest = tmp_path / "features.json"
    features = _feature_contract(feature_manifest)
    train_path = tmp_path / "train.parquet"
    validation_path = tmp_path / "validation.parquet"
    sample_path = tmp_path / "sample.parquet"
    output = tmp_path / "panel.parquet"

    def raw_frame(rows):
        values = {
            "date": [row[0] for row in rows],
            "numerai_ticker": [row[1] for row in rows],
            "data_type": [row[2] for row in rows],
            "target_jupiter_60": np.array([row[3] for row in rows], dtype=np.float32),
        }
        values.update({feature: np.full(len(rows), index % 5, dtype=np.int8) for index, feature in enumerate(features)})
        return pd.DataFrame(values)

    raw_frame([
        ("2020-01-03", "AAA US", "train", 0.25),
    ]).to_parquet(train_path, index=False)
    raw_frame([
        ("2020-01-10", "BBB US", "validation", 0.75),
        ("2020-02-07", "LATE US", "validation", 0.50),
    ]).to_parquet(validation_path, index=False)
    pd.DataFrame({
        "id": ["2020-01-03:AAA US", "2020-01-10:BBB US"],
        "date": ["2020-01-03", "2020-01-10"],
        "numerai_ticker": ["AAA US", "BBB US"],
        "data_type": ["train", "validation"],
        "target_jupiter_60": np.array([0.25, 0.75], dtype=np.float32),
    }).to_parquet(sample_path, index=False)

    result = materialize_training_panel(
        output_path=output,
        sample_path=sample_path,
        train_path=train_path,
        validation_path=validation_path,
        feature_manifest_path=feature_manifest,
        maturity_cutoff="2020-01-31",
    )

    panel = pd.read_parquet(output)
    assert len(panel) == 2
    assert panel.id.tolist() == ["2020-01-03:AAA US", "2020-01-10:BBB US"]
    assert panel.date.max() == "2020-01-10"
    assert panel[features].shape == (2, FEATURE_COUNT)
    assert "target_jupiter_60" not in features
    assert "feature_country" not in features
    assert result["last_date"] == "2020-01-10"
    assert result["feature_count"] == FEATURE_COUNT
    assert pq.ParquetFile(output).schema.names == ["id", "date", "numerai_ticker", "target_jupiter_60", *features]


class _Champion:
    def __call__(self, frame, _benchmark):
        return pd.DataFrame({"prediction": np.linspace(0.2, 0.8, len(frame))}, index=frame.index)


def test_raw_subset_shadow_skips_history_and_excludes_targets(tmp_path):
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps({"current_round": {"number": 1394, "target": "target_jupiter_60"}}), encoding="utf-8")
    live_path = tmp_path / "live_round1394_fixture.parquet"
    pd.DataFrame({
        "date": ["2026-11-06", "2026-11-06"],
        "numerai_ticker": ["AAA US", "BBB US"],
        "raw_champion": [0.1, 0.9],
        "raw_challenger": [0.8, 0.2],
        "target_jupiter_60": [0.0, 1.0],
    }).to_parquet(live_path, index=False)
    feature_manifest = tmp_path / "feature_sets.json"
    feature_manifest.write_text(json.dumps({"feature_sets": {"all": ["raw_champion"], "medium": ["raw_challenger"]}}), encoding="utf-8")
    champion_path = tmp_path / "champion.pkl"
    with champion_path.open("wb") as stream:
        cloudpickle.dump(_Champion(), stream)
    bundle_dir = tmp_path / "bundle"
    save_bundle(
        [{"kind": "ridge", "format_version": 1, "features": ["raw_challenger"], "coef": np.array([1.0]), "intercept": 0.0}],
        [1.0],
        bundle_dir,
        metadata={
            "candidate": "all_minus_constitution_full",
            "input_contract": "raw_feature_subset_v1",
            "feature_names": ["raw_challenger"],
            "feature_names_sha256": hashlib.sha256(b'["raw_challenger"]').hexdigest(),
        },
    )
    history_path = tmp_path / "history.parquet"
    history_path.write_bytes(b"unused-for-raw-subset")

    summary = run_shadow(
        live_path=live_path,
        contract_path=contract,
        feature_manifest=feature_manifest,
        history_path=history_path,
        champion_model=champion_path,
        challenger_bundle=bundle_dir,
        output_dir=tmp_path / "shadow",
    )

    assert summary["round_number"] == 1394
    assert summary["inputs"]["input_contract"] == "raw_feature_subset_v1"
    assert summary["inputs"]["challenger_feature_names"] == ["raw_challenger"]
    assert summary["inputs"]["challenger_horizon_feature_count"] == 0
    assert summary["inputs"]["history_rank_coverage_by_horizon"] == {}
    assert summary["history_path"] is None
    assert "target_jupiter_60" in summary["inputs"]["target_columns_excluded"]
    assert summary["submission_performed"] is False
    assert summary["comparison"]["support"]["rows"] == 2
    predictions = pd.read_parquet(tmp_path / "shadow/challenger_predictions.parquet")
    assert len(predictions) == 2
