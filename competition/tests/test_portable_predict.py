"""Parity checks against fitted research models, not formula-only assertions."""

from pathlib import Path
from datetime import datetime, timezone
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

from competition.portable_predict import (
    export_lgbm,
    export_ridge,
    export_torch,
    make_predict,
    predict_component,
    save_bundle,
    load_bundle,
)
from competition.release_status import evaluate_release_status


RESEARCH_ROOT = Path(__file__).resolve().parents[2] / "example-scripts" / "numerai"
sys.path.insert(0, str(RESEARCH_ROOT))
try:
    from agents.code.modeling.models.torch_tabular_regressor import TorchTabularRegressor
except ModuleNotFoundError as error:
    # Keep the LightGBM/Ridge and bundle-contract tests runnable in the
    # lightweight research environment.  Neural export tests are skipped when
    # the optional Torch dependency is not installed.
    if error.name != "torch":
        raise
    TorchTabularRegressor = None


NEURAL_EXPORT_AVAILABLE = TorchTabularRegressor is not None


@pytest.fixture(scope="module")
def neural_frame():
    rng = np.random.default_rng(17)
    frame = pd.DataFrame({
        "feature_a": rng.integers(0, 5, 64).astype(np.float32),
        "feature_b": rng.integers(0, 5, 64).astype(np.float32),
        "feature_country": np.resize(np.array(["US", "JP", "GB", None], dtype=object), 64),
        "date": np.resize(pd.to_datetime(["2024-01-05", "2024-01-12"]), 64),
        "unrelated_metadata": "ignore me",
    }, index=pd.Index([f"ticker_{i}" for i in range(64)], name="numerai_ticker"))
    frame.loc[frame.index[:4], "feature_a"] = [np.nan, -1, np.inf, -0.25]
    target = rng.uniform(0.1, 0.9, len(frame)).astype(np.float32)
    return frame, target


@pytest.mark.skipif(not NEURAL_EXPORT_AVAILABLE, reason="Torch is not installed")
@pytest.mark.parametrize("architecture", ["linear", "mlp", "resnet", "gated", "cross"])
def test_fitted_neural_export_preserves_all_architectures_and_preprocessing(neural_frame, architecture, monkeypatch):
    frame, target = neural_frame
    model = TorchTabularRegressor(
        feature_cols=["feature_a", "feature_b", "feature_country"],
        architecture=architecture, width=8, depth=2, dropout=0.25,
        epochs=2, batch_size=16, random_state=73, n_threads=2,
    ).fit(frame, target)
    live = frame.iloc[[13, 4, 7, 0, 2, 3, 15, 8, 20]].copy()
    live.loc[live.index[0], "feature_country"] = "UNSEEN"
    live.loc[live.index[1], "feature_country"] = pd.NA
    # Verify feature selection and trained feature order despite metadata/order.
    live = live[["date", "feature_country", "unrelated_metadata", "feature_b", "feature_a"]]
    expected = model.predict(live)
    exported = export_torch(model)
    assert exported["numeric_features"] == ["feature_a", "feature_b"]
    assert exported["categorical_features"]["feature_country"] == ["GB", "JP", "US"]
    assert all(isinstance(value, np.ndarray) for value in exported["state"].values())
    # Exported inference must continue working without Torch or repository imports.
    monkeypatch.setitem(sys.modules, "torch", None)
    actual = predict_component(exported, live)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(actual, predict_component(exported, live))
    assert actual.dtype == np.float32
    assert predict_component(exported, live.iloc[:0]).shape == (0,)
    with pytest.raises(ValueError, match="Missing required feature"):
        predict_component(exported, live.drop(columns="feature_country"))


def test_ridge_native_coefficients_preserve_fitted_predictions_and_feature_order():
    rng = np.random.default_rng(29)
    training = pd.DataFrame(rng.normal(size=(60, 3)), columns=["f0", "f1", "f2"])
    target = training.f0 * 0.3 - training.f1 * 0.2 + rng.normal(0, 0.01, 60)
    model = Ridge(alpha=0.2).fit(training, target)
    component = export_ridge(model, training.columns)
    live = training.iloc[[5, 2, 17]].copy()
    live["date"] = pd.Timestamp("2024-01-05")
    live = live[["f2", "date", "f0", "f1"]]
    np.testing.assert_allclose(predict_component(component, live), model.predict(live[training.columns]), atol=1e-12)
    with pytest.raises(ValueError, match="feature order"):
        export_ridge(model, ["f2", "f1", "f0"])
    with pytest.raises(ValueError, match="finite"):
        predict_component(component, live.assign(f0=np.nan))


def test_ridge_folded_scaler_and_fitted_median_preserve_missing_input_pipeline():
    rng = np.random.default_rng(41)
    training = pd.DataFrame(rng.normal(size=(60, 3)), columns=["f0", "f1", "f2"])
    training.f1 = training.f1 * 7 + 12
    target = training.f0 * 0.4 - training.f1 * 0.03 + training.f2 * 0.2
    training.loc[[2, 7, 15], "f1"] = np.nan
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=0.3))
    pipeline.fit(training, target)
    imputer, scaler, ridge = pipeline.steps[0][1], pipeline.steps[1][1], pipeline.steps[2][1]
    component = export_ridge(ridge, training.columns)
    component["coef"] = ridge.coef_ / scaler.scale_
    component["intercept"] = float(ridge.intercept_ - component["coef"] @ scaler.mean_)
    component["impute_values"] = imputer.statistics_.copy()
    live = training.iloc[[7, 2, 18, 39]].copy()
    live.loc[live.index[-1], "f0"] = np.nan
    np.testing.assert_allclose(predict_component(component, live), pipeline.predict(live), atol=1e-12, rtol=1e-12)
    # Explicit nonfinite handling follows the exported median contract.
    infinite = live.copy()
    infinite.iloc[0, 2] = np.inf
    finite_equivalent = infinite.replace([np.inf, -np.inf], np.nan)
    np.testing.assert_allclose(predict_component(component, infinite), pipeline.predict(finite_equivalent), atol=1e-12)


def test_lightgbm_native_text_matches_fitted_booster_and_lazy_ensemble():
    rng = np.random.default_rng(31)
    training = pd.DataFrame(rng.normal(size=(90, 3)), columns=["f0", "f1", "f2"])
    training.loc[2, "f1"] = np.nan
    target = training.f0 * 0.5 + training.f2 * training.f2
    model = lgb.LGBMRegressor(
        n_estimators=12, num_leaves=7, min_child_samples=5, n_jobs=2, verbosity=-1,
    ).fit(training, target)
    component = export_lgbm(model, training.columns)
    assert isinstance(component["model_text"], str)
    assert all(not isinstance(value, lgb.Booster) for value in component.values())
    live = training.iloc[[21, 2, 8, 11, 0]].copy()
    live["date"] = ["d1", "d2", "d1", "d2", "d1"]
    live = live[["date", "f2", "f0", "f1"]]
    expected = model.predict(live[training.columns])
    np.testing.assert_allclose(predict_component(component, live), expected, atol=1e-12)
    native = export_lgbm(model.booster_, training.columns)
    np.testing.assert_allclose(predict_component(native, live), expected, atol=1e-12)
    predictor = make_predict([component], [1])
    first = predictor(live)
    pd.testing.assert_frame_equal(first, predictor(live))
    assert first.index.equals(live.index)
    assert first.prediction.between(0, 1).all()
    with pytest.raises(ValueError, match="feature order"):
        export_lgbm(model, ["f2", "f1", "f0"])


def _linear_component(coefficient, feature="f"):
    return {
        "kind": "ridge", "format_version": 1, "features": [feature],
        "coef": np.array([coefficient], dtype=np.float64), "intercept": 0.0,
    }


def test_rank_blend_preserves_interleaved_dates_index_and_average_ties():
    frame = pd.DataFrame({"f": [1, 3, 1, 1, 2, 2], "date": ["b", "a", "a", "b", "a", "b"]},
                         index=pd.Index(["t4", "t1", "t3", "t5", "t2", "t6"], name="numerai_ticker"))
    components = [_linear_component(1), _linear_component(-1)]
    weights = [3, 1]
    predictor = make_predict(components, weights)
    output = predictor(frame)
    expected = frame.groupby("date", sort=False).f.rank(method="average", pct=True).rename("prediction").to_frame()
    pd.testing.assert_frame_equal(output, expected)
    # Immutable builder selection and permutation-invariant ties.
    components[0]["coef"][0] = -99
    weights[0] = 0
    pd.testing.assert_frame_equal(predictor(frame), expected)
    permuted = frame.iloc[[4, 1, 5, 0, 3, 2]]
    pd.testing.assert_frame_equal(predictor(permuted).reindex(frame.index), expected)
    multi = frame.set_index("date", append=True)
    multi_output = predictor(multi)
    assert multi_output.index.equals(multi.index)
    np.testing.assert_array_equal(multi_output.prediction, expected.prediction)
    without_date = frame.drop(columns="date")
    np.testing.assert_array_equal(predictor(without_date).prediction, without_date.f.rank(pct=True))
    assert predictor(frame.iloc[:0]).shape == (0, 1)


def test_seed_rank_average_and_final_blend_match_development_selection_formula():
    frame = pd.DataFrame({
        "tree": [1, 5, 3, 4, 2, 2, 6, 1],
        "nn_a": [8, 1, 5, 3, 4, 6, 2, 7],
        "nn_b": [2, 7, 1, 5, 8, 3, 6, 4],
        "date": ["d1", "d1", "d1", "d1", "d2", "d2", "d2", "d2"],
    }, index=pd.Index([f"ticker_{i}" for i in range(8)], name="numerai_ticker"))
    tree = _linear_component(1, "tree")
    seed_a = _linear_component(1, "nn_a")
    seed_b = _linear_component(1, "nn_b")
    weight = 0.2
    tree_rank = frame.groupby("date", sort=False).tree.rank(method="average", pct=True)
    seed_ranks = [frame.groupby("date", sort=False)[feature].rank(method="average", pct=True)
                  for feature in ["nn_a", "nn_b"]]
    neural_ensemble = sum(seed_ranks) / len(seed_ranks)
    development_mix = ((1 - weight) * tree_rank + weight * neural_ensemble)
    development_prediction = development_mix.groupby(frame.date, sort=False).rank(method="average", pct=True)
    hosted_prediction = make_predict([tree, seed_a, seed_b], [1 - weight, weight / 2, weight / 2])(frame)
    np.testing.assert_array_equal(hosted_prediction.prediction.to_numpy(), development_prediction.to_numpy())


def test_missing_columns_invalid_dates_and_invalid_weights_fail_clearly():
    component = _linear_component(1)
    predictor = make_predict([component], [1])
    with pytest.raises(ValueError, match="Missing required feature"):
        predictor(pd.DataFrame({"unrelated": [1]}))
    with pytest.raises(ValueError, match="Date grouping"):
        predictor(pd.DataFrame({"f": [1], "date": [None]}))
    with pytest.raises(ValueError, match="unique"):
        predictor(pd.DataFrame([[1, 2]], columns=["f", "f"]))
    for weights in [[0], [-1], [np.nan], [np.inf], [1, 2]]:
        with pytest.raises(ValueError):
            make_predict([component], weights)
    with pytest.raises(ValueError):
        make_predict([], [])


@pytest.mark.skipif(not NEURAL_EXPORT_AVAILABLE, reason="Torch is not installed")
def test_safe_bundle_roundtrip_preserves_fitted_neural_arrays_dtype_and_metadata(neural_frame, tmp_path):
    frame, target = neural_frame
    model = TorchTabularRegressor(
        feature_cols=["feature_a", "feature_b", "feature_country"], architecture="gated",
        width=8, depth=1, epochs=1, batch_size=16, n_threads=2,
    ).fit(frame, target)
    components = [export_torch(model)]
    weights = np.array([0.75], dtype=np.float32)
    metadata = {"selection_path": "/data/research/selected.json", "configuration": {"depth": 1},
                "tuple": ("frozen", 7), "array": np.arange(4, dtype=np.int16).reshape(2, 2)}
    manifest = save_bundle(components, weights, tmp_path / "bundle", metadata)
    assert manifest.name == "bundle.json"
    assert not list(manifest.parent.glob("*.pkl"))
    loaded = load_bundle(manifest.parent)
    assert loaded["weights"].dtype == weights.dtype
    np.testing.assert_array_equal(loaded["weights"], weights)
    assert loaded["metadata"]["selection_path"] == metadata["selection_path"]
    assert loaded["metadata"]["tuple"] == metadata["tuple"]
    assert loaded["metadata"]["array"].dtype == np.int16
    np.testing.assert_array_equal(loaded["metadata"]["array"], metadata["array"])
    for key, original in components[0]["state"].items():
        restored = loaded["components"][0]["state"][key]
        assert restored.dtype == original.dtype
        np.testing.assert_array_equal(restored, original)
    np.testing.assert_allclose(predict_component(loaded["components"][0], frame), model.predict(frame), atol=2e-6, rtol=2e-6)
    pd.testing.assert_frame_equal(make_predict(loaded["components"], loaded["weights"])(frame),
                                  make_predict(components, weights)(frame))
    # An archive edit must fail the manifest-integrity gate, before any loading.
    array_path = manifest.parent / "arrays.npz"
    with array_path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_bundle(manifest.parent)


def test_safe_bundle_rejects_object_arrays_functions_and_nonfinite_json(tmp_path):
    for invalid in [np.array([object()], dtype=object), lambda x: x]:
        with pytest.raises(TypeError):
            save_bundle([_linear_component(1)], [1], tmp_path / "bad", {"invalid": invalid})
    with pytest.raises(ValueError, match="Nonfinite"):
        save_bundle([_linear_component(1)], [1], tmp_path / "bad", {"invalid": float("nan")})
    assert not (tmp_path / "bad").exists()


def _release_fixture(target="target_jupiter_60", opened="2026-11-06T12:00:00Z"):
    return {"data": {
        "rounds": [{"number": 1393, "target": target, "openTime": opened,
                    "closeTime": "2026-11-06T13:00:00Z", "closeStakingTime": "2026-11-06T13:00:00Z",
                    "roundScoreConfigs": [{"displayName": "corr60", "isPayout": True, "defaultMultiplier": 3}]}],
        "computePickleDockerImages": [{"name": "Python 3.13", "image": "numerai_predict_py_3_13:e782c7d", "default": True}],
        "computePickleDataVersions": [{"name": "v6.0", "version": "6.0", "default": False}],
    }}


def test_release_gate_requires_calendar_new_actual_round_target_and_open_window():
    before = datetime(2026, 11, 4, 0, tzinfo=timezone.utc)
    status = evaluate_release_status(_release_fixture(), before)
    assert status["read_only"] and not status["authenticated"]
    assert not status["ready_for_release_checks"]
    assert not status["gates"]["minimum_date_reached"]
    assert not status["gates"]["new_round_opened_after_cutover"]
    during = datetime(2026, 11, 6, 12, 30, tzinfo=timezone.utc)
    ready = evaluate_release_status(_release_fixture(), during)
    assert ready["ready_for_release_checks"]
    assert ready["current_round_times_cst"]["closeTime"] == "2026-11-06T21:00:00+08:00"
    ender = evaluate_release_status(_release_fixture(target="target_ender_60"), during)
    assert not ender["ready_for_release_checks"]
    assert not ender["gates"]["expected_target_confirmed"]
    stale = evaluate_release_status(_release_fixture(opened="2026-11-05T12:00:00Z"), during)
    assert not stale["gates"]["new_round_opened_after_cutover"]
    after = evaluate_release_status(_release_fixture(), datetime(2026, 11, 6, 13, tzinfo=timezone.utc))
    assert not after["gates"]["submission_window_open"]


@pytest.mark.skipif(sys.version_info[:2] == (3, 13), reason="Guard exercised only in the research Python")
def test_packaging_rejects_research_python_before_creating_any_pickle(tmp_path):
    root = Path(__file__).resolve().parents[2]
    process = subprocess.run(
        [sys.executable, str(root / "competition/package_model.py"), "--bundle", str(tmp_path / "not_ready"),
         "--output", str(tmp_path / "model.pkl"), "--test-features", str(tmp_path / "not_ready.parquet"),
         "--expected-predictions", str(tmp_path / "not_ready_predictions.parquet")],
        capture_output=True, text=True,
    )
    assert process.returncode != 0
    assert "requires Python 3.13" in process.stderr
    assert not (tmp_path / "model.pkl").exists()
