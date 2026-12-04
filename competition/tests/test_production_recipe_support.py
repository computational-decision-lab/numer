import json

import numpy as np
import pandas as pd
import pytest

from competition import production_recipe_support as support


def keys_for_eras(eras, rows_per_date=2):
    rows = []
    for era in eras:
        date = (pd.Timestamp("2003-01-03") + pd.Timedelta(weeks=era - 1)).strftime("%Y-%m-%d")
        for ticker in [f"S{i} US" for i in range(rows_per_date)]:
            rows.append({"id": date + ":" + ticker, "date": date, "numerai_ticker": ticker,
                         "era": era, support.TARGET: np.float32(0.25)})
    return pd.DataFrame(rows)


def test_dense_fold_support_keeps_parent_order_and_selection_cutoff():
    parent = keys_for_eras(range(1, 1097))
    parent = parent.groupby("date", sort=False).apply(lambda frame: frame.iloc[::-1], include_groups=True).reset_index(drop=True)
    dates = parent.loc[parent.era.between(836, 939), "date"].unique().tolist()
    result = support.select_fold_support(parent, fold=0, validation_dates=dates, selection_era_max=821, rows_per_date=2)
    assert result["contract"]["train_rows"] == 822 * 2
    assert result["contract"]["validation_rows"] == 104 * 2
    assert result["contract"]["train_era_max"] == 822
    assert result["contract"]["selection_era_max"] == 821
    assert result["train_keys"].id.tolist() == parent.loc[parent.era.le(822), "id"].tolist()


def test_support_requires_exact_weekly_eras_and_13_era_embargo():
    parent = keys_for_eras(range(1, 1097))
    dates = parent.loc[parent.era.between(836, 939), "date"].unique().tolist()
    with pytest.raises(ValueError, match="weekly support"):
        support.select_fold_support(parent.loc[parent.era.ne(2)], fold=0,
            validation_dates=dates, selection_era_max=821, rows_per_date=2)
    with pytest.raises(ValueError, match="cutoff/embargo"):
        support.select_fold_support(parent, fold=0,
            validation_dates=dates, selection_era_max=823, rows_per_date=2)
    with pytest.raises(ValueError, match="date support"):
        support.select_fold_support(parent, fold=0,
            validation_dates=dates[:-1], selection_era_max=821, rows_per_date=2)


def test_null_strings_wrong_ids_and_unmature_targets_rejected():
    valid = keys_for_eras([1, 2])
    for column, value, message in [("id", None, "nonempty strings"),
                                   ("id", "2003-01-03:FAKE US", "inconsistent"),
                                   ("era", 999, "date grid"),
                                   (support.TARGET, np.nan, "finite mature")]:
        bad = valid.copy()
        bad.loc[0, column] = value
        with pytest.raises(ValueError, match=message):
            support.normalize_keys(bad)


def fixture_panels(tmp_path):
    keys = keys_for_eras([1, 2])
    panel = keys.drop(columns="era").copy()
    panel["feature_level"] = pd.Series([0, 1, 2, 3], dtype="int8")
    panel_path = tmp_path / "panel.parquet"
    panel.to_parquet(panel_path, index=False)
    raw = keys.drop(columns=["id", "era"]).copy()
    raw["feature_extra"] = np.asarray([1, np.nan, 3, 4], dtype=np.float32)
    raw_path = tmp_path / "raw.parquet"
    raw.to_parquet(raw_path, index=False)
    extra = tmp_path / "extra.parquet"
    support._write_extra_features(extra, keys=keys, features=["feature_extra"],
        source_paths=[raw_path], source_hashes={str(raw_path): support.sha256_file(raw_path)})
    return keys, panel_path, raw_path, extra


def test_extra_panel_and_matrix_keep_order_dtype_nans_and_values(tmp_path):
    keys, panel_path, raw_path, extra = fixture_panels(tmp_path)
    shuffled = keys.iloc[[3, 1, 0]].reset_index(drop=True)
    matrix = support.load_feature_matrix(shuffled, ["feature_extra", "feature_level"],
        panel_path=panel_path, extra_path=extra, batch_size=2)
    np.testing.assert_array_equal(matrix, np.asarray([[4, 3], [np.nan, 1], [1, 0]], dtype=np.float32))
    assert matrix.dtype == np.float32
    assert matrix.flags.f_contiguous
    with pytest.raises(FileExistsError):
        support._write_extra_features(extra, keys=keys, features=["feature_extra"],
            source_paths=[raw_path], source_hashes={str(raw_path): support.sha256_file(raw_path)})


def test_matrix_fails_missing_rows_duplicate_keys_targets_or_corrupt_extra(tmp_path):
    keys, panel_path, raw_path, extra = fixture_panels(tmp_path)
    bad_keys = keys.copy()
    bad_keys.loc[0, support.TARGET] = 0.75
    with pytest.raises(ValueError, match="target mismatch"):
        support.load_feature_matrix(bad_keys, ["feature_level"], panel_path=panel_path)
    with pytest.raises(ValueError, match="missing feature columns"):
        support.load_feature_matrix(keys, ["feature_extra"], panel_path=panel_path)
    outside = keys_for_eras([3])
    with pytest.raises(ValueError, match="cover all"):
        support.load_feature_matrix(outside, ["feature_level"], panel_path=panel_path)
    extra.write_bytes(extra.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="hash/sidecar"):
        support.load_feature_matrix(keys, ["feature_extra"], panel_path=panel_path, extra_path=extra)


def test_materialization_rejects_target_mismatch_and_preserves_partial(tmp_path):
    keys = keys_for_eras([1, 2])
    raw = keys.drop(columns=["id", "era"]).copy()
    raw.loc[0, support.TARGET] = 0.75
    raw["feature_extra"] = np.asarray([1, 2, 3, 4], dtype=np.float32)
    raw_path = tmp_path / "bad_raw.parquet"
    raw.to_parquet(raw_path, index=False)
    with pytest.raises(ValueError, match="target mismatch"):
        support._write_extra_features(tmp_path / "extra.parquet", keys=keys,
            features=["feature_extra"], source_paths=[raw_path], source_hashes={})
    assert not (tmp_path / "extra.parquet").exists()


def test_load_parent_matches_membership_but_uses_panel_physical_order(tmp_path):
    keys = keys_for_eras([1, 2])
    sample_path, panel_path = tmp_path / "sample.parquet", tmp_path / "panel.parquet"
    keys.to_parquet(sample_path, index=False)
    keys.iloc[::-1].drop(columns="era").to_parquet(panel_path, index=False)
    result = support.load_parent_keys(panel_path=panel_path, sample_path=sample_path, verify_hashes=False)
    assert result.id.tolist() == keys.iloc[::-1].id.tolist()
    bad = keys.copy()
    bad.loc[0, support.TARGET] = 0.75
    bad.to_parquet(sample_path, index=False)
    with pytest.raises(ValueError, match="target_jupiter_60 differ"):
        support.load_parent_keys(panel_path=panel_path, sample_path=sample_path, verify_hashes=False)
