import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from competition import refit_residual_ic_shadow as refit
from competition.deterministic_sampling import (
    HASH_SAMPLING_VERSION,
    select_per_date_hash_keys,
    selected_ids_sha256,
)
from competition.refit_residual_ic_shadow import (
    canonical_sha256,
    load_frozen_recipe,
    materialize_training_panel,
    load_hash_sampled_panel,
    fit_shadow_bundle,
)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_recipe(tmp_path):
    features = [f"feature_{index:03d}" for index in range(512)]
    feature_path = tmp_path / "features.json"
    feature_path.write_text(
        json.dumps({"feature_sets": {"all": [*features, "feature_country"]}}),
        encoding="utf-8",
    )
    payload = {
        "status": "SHADOW_ONLY",
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
        "fit_end_date": "2026-07-31",
        "feature_order": features,
        "feature_count": len(features),
        "feature_sha256": hashlib.sha256(json.dumps(features, separators=(",", ":")).encode()).hexdigest(),
        "input_contract": {"features_json_sha256": _sha256(feature_path)},
    }
    payload["manifest_sha256"] = canonical_sha256(payload)
    manifest_path = tmp_path / "recipe.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path, feature_path, features


def test_load_frozen_recipe_checks_hashes_and_shadow_gates(tmp_path):
    manifest, metadata, features = _write_recipe(tmp_path)
    recipe, loaded_features = load_frozen_recipe(manifest, metadata)
    assert loaded_features == features
    assert recipe["status"] == "SHADOW_ONLY"

    payload = json.loads(manifest.read_text())
    payload["feature_order"][0] = "feature_not_in_metadata"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        load_frozen_recipe(manifest, metadata)


def test_materialize_panel_uses_exact_sample_keys_and_frozen_cutoff(tmp_path):
    manifest, feature_metadata, features = _write_recipe(tmp_path)
    train_path = tmp_path / "train.parquet"
    validation_path = tmp_path / "validation.parquet"
    sample_path = tmp_path / "sample.parquet"
    output = tmp_path / "panel.parquet"

    def source_frame(rows):
        values = {
            "date": [row[0] for row in rows],
            "numerai_ticker": [row[1] for row in rows],
            "data_type": [row[2] for row in rows],
            "target_jupiter_60": np.asarray([row[3] for row in rows], dtype=np.float32),
        }
        values.update(
            {
                feature: np.full(len(rows), index % 5, dtype=np.int8)
                for index, feature in enumerate(features)
            }
        )
        return pd.DataFrame(values)

    source_frame([("2026-07-24", "AAA US", "train", 0.25)]).to_parquet(train_path, index=False)
    source_frame([
        ("2026-07-31", "BBB US", "validation", 0.75),
        ("2026-08-07", "LATE US", "validation", 0.50),
    ]).to_parquet(validation_path, index=False)
    pd.DataFrame(
        {
            "id": ["2026-07-24:AAA US", "2026-07-31:BBB US"],
            "date": ["2026-07-24", "2026-07-31"],
            "numerai_ticker": ["AAA US", "BBB US"],
            "data_type": ["train", "validation"],
            "target_jupiter_60": np.asarray([0.25, 0.75], dtype=np.float32),
        }
    ).to_parquet(sample_path, index=False)

    payload = materialize_training_panel(
        output_path=output,
        manifest_path=manifest,
        sample_path=sample_path,
        train_path=train_path,
        validation_path=validation_path,
        features_path=feature_metadata,
    )
    panel = pd.read_parquet(output)
    assert panel.id.tolist() == ["2026-07-24:AAA US", "2026-07-31:BBB US"]
    assert panel.date.max() == "2026-07-31"
    assert panel[features].shape == (2, 512)
    assert payload["rows"] == 2
    assert payload["training_sampling"].startswith("existing target-independent")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        materialize_training_panel(
            output_path=output,
            manifest_path=manifest,
            sample_path=sample_path,
            train_path=train_path,
            validation_path=validation_path,
            features_path=feature_metadata,
        )


def _keys():
    dates = ["2026-07-17"] * 9 + ["2026-07-24"] * 6 + ["2026-07-31"] * 2
    tickers = [f"{index:04d} US" for index in range(len(dates))]
    return pd.DataFrame({
        "id": [f"{date}:{ticker}" for date, ticker in zip(dates, tickers)],
        "date": dates,
        "numerai_ticker": tickers,
    })


def _write_panel(tmp_path, keys=None, features=None, manifest=None, labels=None):
    keys = _keys() if keys is None else keys.copy()
    features = ["feature_a", "feature_b"] if features is None else features
    labels = np.resize(np.array([0.0, 0.25, 0.5, 0.75, 1.0]), len(keys)) if labels is None else labels
    values = pd.DataFrame({
        refit.TARGET: labels,
        **{name: ((np.arange(len(keys)) + number) % 5).astype(np.int8) for number, name in enumerate(features)},
    }, index=keys.index)
    panel = pd.concat([keys, values], axis=1)
    path = tmp_path / "panel.parquet"
    panel.to_parquet(path, index=False, row_group_size=3)
    contract = {
        "status": "complete", "target": refit.TARGET, "data_version": "v6.0",
        "maturity_cutoff": refit.CUTOFF, "feature_names": features, "feature_count": len(features),
        "feature_sha256": hashlib.sha256(json.dumps(features, separators=(",", ":")).encode()).hexdigest(),
        "rows": len(panel), "dates": int(panel.date.nunique()),
        "first_date": panel.date.min(), "last_date": panel.date.max(),
        "output_sha256": _sha256(path),
        "training_sampling": "target-independent source sample",
        "selection_manifest_sha256": _sha256(manifest) if manifest is not None else "unused-in-loader-test",
    }
    sidecar = path.with_suffix(".parquet.manifest.json")
    sidecar.write_text(json.dumps(contract))
    return path, sidecar, features, panel


def test_hash_sampling_is_order_and_label_independent_and_keeps_each_date():
    keys = _keys()
    selected = select_per_date_hash_keys(keys, 4, seed=12)
    shuffled = keys.sample(frac=1, random_state=71).assign(target_jupiter_60=np.nan)
    pd.testing.assert_frame_equal(selected, select_per_date_hash_keys(shuffled, 4, seed=12))
    assert selected.groupby("date").size().tolist() == [4, 4, 2]
    assert set(selected[selected.date == "2026-07-31"].id) == set(keys[keys.date == "2026-07-31"].id)
    assert selected_ids_sha256(selected) == selected_ids_sha256(select_per_date_hash_keys(shuffled, 4, seed=12))
    assert selected_ids_sha256(selected) != selected_ids_sha256(select_per_date_hash_keys(keys, 4, seed=13))
    larger = select_per_date_hash_keys(keys, 6, seed=12)
    assert set(selected.id).issubset(set(larger.id))
    identifier = selected.id.iloc[0]
    expected = hashlib.sha256(json.dumps([HASH_SAMPLING_VERSION, 12, identifier], separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    assert selected.sampling_hash.iloc[0] == expected


@pytest.mark.parametrize("column,value,match", [
    ("id", None, "non-null"), ("id", "", "nonempty"),
    ("id", 17, "strings"), ("date", None, "non-null"),
    ("date", "2026-07-17 12:00:00", "dates|time|format"),
])
def test_hash_sampler_rejects_invalid_keys(column, value, match):
    keys = _keys()
    keys.loc[0, column] = value
    with pytest.raises(ValueError, match=match):
        select_per_date_hash_keys(keys, 3)


def test_hash_sampler_rejects_duplicates_and_invalid_limits():
    keys = _keys()
    with pytest.raises(ValueError, match="unique"):
        select_per_date_hash_keys(pd.concat([keys, keys.iloc[[0]]]), 3)
    for limit in [0, -1, 1.5, True]:
        with pytest.raises(ValueError, match="positive integer"):
            select_per_date_hash_keys(keys, limit)
    with pytest.raises(ValueError, match="seed"):
        select_per_date_hash_keys(keys, 3, seed=1.2)


def test_panel_loader_reads_keys_first_and_features_in_bounded_batches(tmp_path, monkeypatch):
    path, _, features, panel = _write_panel(tmp_path)
    original_parquet_file = refit.pq.ParquetFile
    scans = []

    class RecordingReader:
        def __init__(self, filename):
            self.reader = original_parquet_file(filename)
            self.metadata = self.reader.metadata
            self.schema_arrow = self.reader.schema_arrow

        def iter_batches(self, *, batch_size, columns):
            scans.append(columns)
            for batch in self.reader.iter_batches(batch_size=batch_size, columns=columns):
                assert len(batch) <= 2
                yield batch

    monkeypatch.setattr(refit.pq, "ParquetFile", RecordingReader)
    monkeypatch.setattr(refit.pd, "read_parquet", lambda *args, **kwargs: pytest.fail("loader must not eagerly load panel"))
    frame, contract, sampling = load_hash_sampled_panel(path, features=features, rows_per_date=4, sampling_seed=12, batch_size=2)
    assert scans[0] == ["id", "date", "numerai_ticker"]
    assert scans[1] == ["id", refit.TARGET, *features]
    selection = select_per_date_hash_keys(panel, 4, seed=12)
    pd.testing.assert_frame_equal(frame, panel.set_index("id").loc[selection.id].reset_index())
    assert len(frame) == 10
    assert sampling["source_rows"] == contract["rows"] == 17
    assert sampling["selected_dates"] == 3
    assert sampling["selected_ids_sha256"] == selected_ids_sha256(selection)
    assert sampling["sampling_version"] == HASH_SAMPLING_VERSION
    assert sampling["sampling_seed"] == 12
    assert sampling["all_panel_labels_validated"] is True


def test_panel_loader_order_invariant_with_matching_feature_values(tmp_path):
    path, sidecar, features, panel = _write_panel(tmp_path)
    first, _, sampling = load_hash_sampled_panel(path, features=features, rows_per_date=4, sampling_seed=12, batch_size=2)
    panel.sample(frac=1, random_state=99).to_parquet(path, index=False, row_group_size=4)
    contract = json.loads(sidecar.read_text())
    contract["output_sha256"] = _sha256(path)
    sidecar.write_text(json.dumps(contract))
    second, _, other_sampling = load_hash_sampled_panel(path, features=features, rows_per_date=4, sampling_seed=12, batch_size=5)
    pd.testing.assert_frame_equal(first, second)
    assert sampling["selected_ids_sha256"] == other_sampling["selected_ids_sha256"]


@pytest.mark.parametrize("field,value,match", [
    ("output_sha256", "0" * 64, "file hash"),
    ("rows", 99, "row count"), ("dates", 99, "row/date support"),
    ("last_date", "2026-07-24", "row/date support"),
    ("feature_sha256", "0" * 64, "feature hash"),
    ("maturity_cutoff", "2026-08-07", "maturity contract"),
])
def test_panel_loader_verifies_sidecar_contract(tmp_path, field, value, match):
    path, sidecar, features, _ = _write_panel(tmp_path)
    contract = json.loads(sidecar.read_text())
    contract[field] = value
    sidecar.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match=match):
        load_hash_sampled_panel(path, features=features)


@pytest.mark.parametrize("bad_label", [np.nan, np.inf, -0.25, 1.25])
def test_panel_loader_rejects_invalid_labels_even_on_unselected_rows(tmp_path, bad_label):
    keys = _keys()
    selection = select_per_date_hash_keys(keys, 1)
    unselected = keys.index[~keys.id.isin(selection.id)][0]
    labels = np.full(len(keys), 0.5)
    labels[unselected] = bad_label
    path, _, features, _ = _write_panel(tmp_path, labels=labels)
    with pytest.raises(ValueError, match="labels are invalid"):
        load_hash_sampled_panel(path, features=features, rows_per_date=1)


@pytest.mark.parametrize("invalid", ["duplicate", "null_id", "null_ticker", "mismatched_id", "immature"])
def test_panel_loader_rejects_corrupt_or_immature_keys(tmp_path, invalid):
    keys = _keys()
    if invalid == "duplicate":
        keys.loc[1, "id"] = keys.id.iloc[0]
    elif invalid == "null_id":
        keys.loc[0, "id"] = None
    elif invalid == "null_ticker":
        keys.loc[0, "numerai_ticker"] = None
    elif invalid == "mismatched_id":
        keys.loc[0, "id"] = "wrong"
    else:
        keys.loc[0, "date"] = "2026-08-07"
        keys.loc[0, "id"] = "2026-08-07:" + keys.numerai_ticker.iloc[0]
    path, _, features, _ = _write_panel(tmp_path, keys=keys)
    with pytest.raises(ValueError, match="unique|non-null|date:ticker|mature target cutoff"):
        load_hash_sampled_panel(path, features=features)


def test_fit_records_sampling_contract_and_preserves_golden_index(tmp_path, monkeypatch):
    manifest, feature_metadata, features = _write_recipe(tmp_path)
    panel_path, _, _, panel = _write_panel(tmp_path, features=features, manifest=manifest)
    monkeypatch.setattr(refit, "LOW_MEMORY_PARAMS", {
        "n_estimators": 3, "num_leaves": 3, "min_child_samples": 1,
        "random_state": 1337, "n_jobs": 1, "verbosity": -1,
    })
    output = tmp_path / "test_bundle"
    result = fit_shadow_bundle(
        panel_path=panel_path, output_dir=output, manifest_path=manifest,
        features_path=feature_metadata, rows_per_date=4, sampling_seed=12, batch_size=2,
    )
    selected = select_per_date_hash_keys(panel, 4, seed=12)
    assert result["training_rows"] == 10
    assert result["training_rows_before_memory_cap"] == 17
    assert result["sampling_seed"] == 12
    assert result["sampling_version"] == HASH_SAMPLING_VERSION
    assert result["selected_ids_sha256"] == selected_ids_sha256(selected)
    assert result["status"] == "SHADOW_ONLY"
    assert result["production_authorized"] is False
    fixture = pd.read_parquet(output / "golden_features.parquet")
    expected = pd.read_parquet(output / "golden_predictions.parquet")
    assert isinstance(fixture.index, pd.MultiIndex)
    assert fixture.index.names == ["date", "numerai_ticker"]
    assert "date" not in fixture.columns and "numerai_ticker" not in fixture.columns
    pd.testing.assert_index_equal(fixture.index, expected.index)
    bundle = refit.load_frozen_recipe(manifest, feature_metadata)
    assert len(bundle[1]) == 512
    from competition.portable_predict import load_bundle, make_predict
    exported = load_bundle(output / "inference_bundle")
    assert exported["metadata"]["sampling"]["selected_ids_sha256"] == result["selected_ids_sha256"]
    actual = make_predict(exported["components"], exported["weights"])(fixture)
    pd.testing.assert_frame_equal(expected, actual)
