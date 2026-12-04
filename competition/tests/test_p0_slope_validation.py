"""Bounded experiment integrity tests; never fit or prepare real data."""
import copy
import json
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from competition import p0_slope_validation as slope


@pytest.fixture(autouse=True)
def prohibit_training(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("integrity tests must never fit or launch workers")
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", forbidden)
    monkeypatch.setattr(slope.subprocess, "run", forbidden)


@pytest.fixture
def keys():
    return pd.DataFrame({
        "id": ["2020-01-03:b", "2020-01-03:a", "2020-01-10:d", "2020-01-10:c"],
        "date": ["2020-01-03"] * 2 + ["2020-01-10"] * 2,
        "era": [836, 836, 837, 837],
        slope.TARGET: np.asarray([.25, .5, .75, 1.], dtype=np.float32)})


@pytest.fixture
def slope_frame(keys):
    frame = keys.assign(a__slope_52w=np.asarray([.5, np.nan, 0., -.5], dtype=np.float32),
                        b__slope_52w=np.asarray([1., np.nan, np.nan, -.25], dtype=np.float32))
    return frame.iloc[[3, 1, 0, 2]].reset_index(drop=True)


def test_id_join_preserves_order_values_nan_and_coverage(keys, slope_frame):
    features = ["a__slope_52w", "b__slope_52w"]
    aligned = slope.aligned_slopes(keys, slope_frame, features)
    assert aligned.id.tolist() == keys.id.tolist()
    assert aligned[features].dtypes.tolist() == [np.dtype("float32")] * 2
    np.testing.assert_array_equal(aligned[features[0]], [.5, np.nan, 0., -.5])
    report, cohorts = slope.coverage(aligned, features)
    assert report["cohort_rows"] == {"finite_history": 2, "missing_history": 1, "partial_history": 1}
    assert not report["masks_identical"]
    assert cohorts.tolist() == ["finite_history", "missing_history", "partial_history", "finite_history"]


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "date", "era", "target", "inf", "float64", "extra_column"])
def test_join_rejects_integrity_drift(keys, slope_frame, corruption):
    bad = slope_frame.copy()
    if corruption == "missing": bad = bad.iloc[:-1]
    elif corruption == "duplicate": bad = pd.concat([bad, bad.iloc[:1]], ignore_index=True)
    elif corruption == "date": bad.loc[0, "date"] = "2020-01-11"
    elif corruption == "era": bad.loc[0, "era"] = 838
    elif corruption == "target": bad.loc[0, slope.TARGET] = .125
    elif corruption == "inf": bad.loc[0, "a__slope_52w"] = np.inf
    elif corruption == "float64": bad["a__slope_52w"] = bad.a__slope_52w.astype("float64")
    else: bad["unexpected"] = 1
    with pytest.raises(ValueError):
        slope.aligned_slopes(keys, bad, ["a__slope_52w", "b__slope_52w"])


def test_equal_null_counts_do_not_imply_equal_masks(keys):
    frame = keys.assign(a=np.asarray([np.nan, 0, 0, 1], dtype=np.float32),
                        b=np.asarray([0, np.nan, 0, 1], dtype=np.float32))
    report, cohort = slope.coverage(frame, ["a", "b"])
    assert report["per_feature"]["a"] == report["per_feature"]["b"]
    assert report["masks_identical"] is False
    assert report["cohort_rows"]["partial_history"] == 2


def test_batches_preserve_physical_support_and_features(tmp_path, keys, slope_frame):
    source = keys.assign(raw_b=np.asarray([4, 2, 0, 1], dtype=np.int8),
                         raw_a=np.asarray([.25, np.nan, .5, .75], dtype=np.float32))
    path = tmp_path / "raw.parquet"
    source.to_parquet(path, index=False)
    aligned = slope.aligned_slopes(keys, slope_frame, ["a__slope_52w", "b__slope_52w"])
    parts = list(slope.augmented_batches(path, keys, ["raw_a", "raw_b"], aligned,
                                         ["a__slope_52w", "b__slope_52w"], [836, 837], batch_size=1))
    assert all(x.dtype == np.float32 and x.flags.f_contiguous for _, x in parts)
    actual = np.concatenate([x for _, x in parts])
    expected = np.column_stack([source.raw_a, source.raw_b, aligned.a__slope_52w, aligned.b__slope_52w])
    np.testing.assert_array_equal(actual, expected)
    pd.testing.assert_frame_equal(pd.concat([k for k, _ in parts], ignore_index=True), keys)
    assert np.isnan(actual[1, 0]) and actual[1, 1] == 2


def test_batches_reject_wrong_source_order(tmp_path, keys, slope_frame):
    source = keys.iloc[::-1].assign(raw=np.asarray([4, 2, 0, 1], dtype=np.int8))
    path = tmp_path / "raw.parquet"; source.to_parquet(path, index=False)
    aligned = slope.aligned_slopes(keys, slope_frame, ["a__slope_52w", "b__slope_52w"])
    with pytest.raises(ValueError, match="row order"):
        list(slope.augmented_batches(path, keys, ["raw"], aligned,
                                    ["a__slope_52w", "b__slope_52w"], [836, 837]))


def real_design():
    parent = json.loads((slope.P0 / "PREREGISTRATION.json").read_text())
    tiles = json.loads(slope.TILE_MANIFEST.read_text())
    available = [f for tile in tiles["tiles"] for f in tile["features"]]
    folds = []
    for old in parent["folds"]:
        raw = old["recipes"]["p0"]["features"]
        features, appended = slope.eligible_features(raw, available, old["fold"])
        fold = {k: copy.deepcopy(v) for k, v in old.items() if k != "recipes"}
        fold.update(raw_features=raw, features=features, slope_features=appended,
                    feature_order_sha256=slope.p0.ordered_ids_hash(features))
        folds.append(fold)
    return {"version": slope.VERSION, "candidate": slope.CANDIDATE, "target": slope.TARGET,
            "params": copy.deepcopy(slope.p0.PARAMS), "primary": copy.deepcopy(slope.PRIMARY),
            **slope.FLAGS, "slope_source_features": available, "folds": folds}


def test_real_proposal_legal_scope_is_exactly_128_129():
    design = real_design()
    slope._validate_design(design)
    assert [len(f["slope_features"]) for f in design["folds"]] == [128, 129]
    assert [len(f["features"]) for f in design["folds"]] == [640, 641]


@pytest.mark.parametrize("drift", ["order", "feature", "promote", "target", "fold2", "rows", "embargo", "params", "bootstrap"])
def test_frozen_design_rejects_scope_recipe_or_temporal_drift(drift):
    design = real_design(); fold = design["folds"][0]
    if drift == "order": fold["features"] = list(reversed(fold["features"]))
    elif drift == "feature": fold["slope_features"][0] = "new_slope"
    elif drift == "promote": design["production_promotion"] = True
    elif drift == "target": design["target"] = "target_other"
    elif drift == "fold2": fold["fold"] = 2
    elif drift == "rows": fold["train_rows"] -= 1
    elif drift == "embargo": fold["train_eras"].append(fold["validation_eras"][0])
    elif drift == "params": design["params"]["max_bin"] = 63
    else: design["primary"]["block_length"] = 1
    with pytest.raises(ValueError): slope._validate_design(design)


def test_memory_guard_honors_available_cgroup_and_address_limit(monkeypatch):
    monkeypatch.setattr(slope.p0, "resources", lambda: {"MemAvailable_bytes": 16 * slope.GIB})
    report = slope.memory_preflight(614400, 641)
    assert report["required_available_bytes"] == 614400 * 641 * 4 * 2 + 3 * slope.GIB
    for snapshot in ({"MemAvailable_bytes": slope.GIB},
                     {"MemAvailable_bytes": 16 * slope.GIB, "process_cgroup_memory.max": str(4 * slope.GIB),
                      "process_cgroup_memory.current": str(slope.GIB)},
                     {"MemAvailable_bytes": 16 * slope.GIB, "rlimit_as": [slope.GIB, slope.GIB]}):
        monkeypatch.setattr(slope.p0, "resources", lambda: snapshot)
        with pytest.raises(MemoryError, match="no downsizing"): slope.memory_preflight(614400, 641)


def test_attempts_exclusive_and_folds_bounded(tmp_path):
    for subdir in ("models", "results", "predictions", "attempts"): (tmp_path / subdir).mkdir()
    registration = {"registration_sha256": "fixed"}
    slope.begin_attempt(tmp_path, 0, "fit", registration)
    original = slope.paths(tmp_path, 0)["fit_attempt"].read_bytes()
    with pytest.raises(FileExistsError): slope.begin_attempt(tmp_path, 0, "fit", registration)
    assert slope.paths(tmp_path, 0)["fit_attempt"].read_bytes() == original
    with pytest.raises(ValueError): slope.begin_attempt(tmp_path, 2, "fit", registration)
    with pytest.raises(ValueError): slope.begin_attempt(tmp_path, 1, "other", registration)


def test_prepare_never_overwrites_existing_output(tmp_path, monkeypatch):
    marker = tmp_path / "existing"; marker.write_text("keep")
    monkeypatch.setattr(slope, "_p0_verified", lambda: pytest.fail("reject existing path first"))
    with pytest.raises(FileExistsError): slope.prepare(tmp_path)
    assert marker.read_text() == "keep"


def scores_fixture():
    rng = np.random.default_rng(121); rows = []
    for era in range(30):
        target = np.linspace(0, 1, 20, dtype=np.float32)
        for stock in range(20):
            rows.append({"id": f"2020-01-{era+1:02d}:{stock}", "date": f"2020-01-{era+1:02d}",
                         "era": era, "cv_fold": int(era >= 15), slope.TARGET: target[stock],
                         "prediction": float(target[stock] + rng.normal(0, .5))})
    control = pd.DataFrame(rows); candidate = control.copy()
    candidate["prediction"] = candidate[slope.TARGET].to_numpy() + rng.normal(0, .2, len(candidate))
    benchmark = control[["id", "era"]].copy()
    benchmark[slope.p0.BENCHMARK] = control[slope.TARGET].to_numpy() + rng.normal(0, .4, len(control))
    return candidate, control, benchmark


def test_pairing_and_bootstrap_frozen_settings(monkeypatch):
    candidate, control, benchmark = scores_fixture(); calls = []
    original = slope.moving_block_bootstrap_delta
    def recorded(c, b, **kwargs):
        calls.append(kwargs); return original(c, b, **kwargs)
    monkeypatch.setattr(slope, "moving_block_bootstrap_delta", recorded)
    summary, scores, base = slope.paired_summary(candidate.iloc[::-1], control, benchmark.iloc[::-1])
    assert calls == [{k: slope.PRIMARY[k] for k in ("block_length", "n_resamples", "seed", "confidence")}]
    assert summary["metrics"]["candidate"]["coverage"]["prediction_rows"] == 600
    assert summary["paired_bmc_delta"]["mean_delta"] == pytest.approx((scores.bmc - base.bmc).mean())
    assert set(summary["fold_bmc_delta"]) == {"0", "1"}
    with pytest.raises(ValueError): slope.paired_summary(candidate.iloc[:-1], control, benchmark)
    drift = candidate.copy(); drift.loc[0, slope.TARGET] = .1
    with pytest.raises(ValueError): slope.paired_summary(drift, control, benchmark)


def test_registration_rejects_checksum_before_read(tmp_path, monkeypatch):
    data = real_design(); data["registration_sha256"] = "forged"
    (tmp_path / "PREREGISTRATION.json").write_text(json.dumps(data))
    monkeypatch.setattr(slope.p0, "runtime", lambda: pytest.fail("reject digest first"))
    with pytest.raises(ValueError, match="checksum"): slope.load_registration(tmp_path)
