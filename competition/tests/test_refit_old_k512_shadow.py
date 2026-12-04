"""Integrity gates and memory-safe loading; no research fits or raw materialization."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from competition import refit_old_k512_shadow as refit


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _panel(tmp_path, monkeypatch):
    features = ["feature_a", "feature_b"]
    dates = ["2026-07-24"] * 1024 + ["2026-07-31"] * 1024
    tickers = [f"T{number:04} US" for number in range(len(dates))]
    frame = pd.DataFrame({"id": [f"{date}:{ticker}" for date, ticker in zip(dates, tickers)],
        "date": dates, "numerai_ticker": tickers, refit.TARGET: np.full(len(dates), .5, dtype=np.float32),
        "feature_a": (np.arange(len(dates)) % 5).astype(np.int8),
        "feature_b": (np.arange(len(dates)) / 13).astype(np.float32)})
    frame.loc[0, "feature_b"] = np.nan
    # Deliberately neither lexical nor hash order: the loader must preserve it.
    frame = frame.sample(frac=1, random_state=7).reset_index(drop=True)
    support = {"rows": len(frame), "dates": 2, "first_date": min(dates), "last_date": max(dates)}
    monkeypatch.setattr(refit, "EXPECTED_SUPPORT", support)
    monkeypatch.setattr(refit.p0, "resources", lambda: {"MemAvailable_bytes": 12 * refit.GIB})
    sample = tmp_path / "sample.parquet"
    frame[["id"]].sample(frac=1, random_state=31).to_parquet(sample, index=False)
    sources = {"sample": {"path": str(sample), "sha256": refit.sha256_file(sample)},
        "train": {"path": str(tmp_path / "train.parquet"), "sha256": "train_hash"},
        "validation": {"path": str(tmp_path / "validation.parquet"), "sha256": "validation_hash"}}
    recipe = {"training_sources": sources, "manifest_sha256": "recipe_contract",
              "selection_evidence": "consumed history", "refit_limitation": "shadow only"}
    manifest = tmp_path / "manifest.json"
    _write_json(manifest, recipe)
    panel = tmp_path / "panel.parquet"
    frame.to_parquet(panel, index=False, row_group_size=137)
    contract = {"status": "complete", "target": refit.TARGET, "data_version": "v6.0",
        "candidate": refit.CANDIDATE, "refit_version": refit.VERSION,
        "maturity_cutoff": refit.CUTOFF, "feature_names": features, "feature_count": len(features),
        "feature_sha256": refit.feature_hash(features), "selection_manifest_sha256": refit.sha256_file(manifest),
        "selection_manifest_contract_sha256": recipe["manifest_sha256"],
        "sample_path": str(sample), "sample_sha256": refit.sha256_file(sample),
        "sources": {sources[role]["path"]: sources[role]["sha256"] for role in ("train", "validation")},
        "output_sha256": refit.sha256_file(panel), **support,
        "selection_eligible": False, "production_authorized": False, "submission_performed": False}
    sidecar = panel.with_suffix(".parquet.manifest.json")
    _write_json(sidecar, contract)
    return panel, manifest, recipe, features, frame, sidecar


def _load(parts):
    panel, manifest, recipe, features, _, _ = parts
    return refit.load_physical_matrix(panel_path=panel, manifest_path=manifest, recipe=recipe,
                                     features=features, batch_size=53)


def test_physical_loader_keeps_all_rows_values_nan_and_order(tmp_path, monkeypatch):
    parts = _panel(tmp_path, monkeypatch)
    matrix, labels, keys, audit = _load(parts)
    source, features = parts[4], parts[3]
    assert matrix.dtype == np.float32 and matrix.flags.f_contiguous
    assert len(matrix) == len(source) == 2048
    np.testing.assert_array_equal(matrix, source[features].to_numpy(dtype=np.float32))
    np.testing.assert_array_equal(labels, source[refit.TARGET].to_numpy())
    pd.testing.assert_frame_equal(keys, source[["id", "date", "numerai_ticker"]])
    assert audit["ordered_ids_sha256"] == refit.p0.ordered_ids_hash(source.id)
    assert "no additional sampling" in audit["row_order"]
    frame = pd.DataFrame(matrix, columns=features, copy=False)
    assert np.shares_memory(matrix, frame.to_numpy(copy=False))


@pytest.mark.parametrize("field,value", [
    ("selection_manifest_contract_sha256", "other_recipe"), ("sample_sha256", "wrong"),
    ("output_sha256", "wrong"), ("production_authorized", True), ("rows", 256),
])
def test_panel_contract_rejected_before_matrix_allocation(tmp_path, monkeypatch, field, value):
    parts = _panel(tmp_path, monkeypatch)
    sidecar = parts[-1]
    contract = json.loads(sidecar.read_text()); contract[field] = value
    _write_json(sidecar, contract)
    monkeypatch.setattr(refit, "memory_preflight", lambda *args: pytest.fail("must reject contract first"))
    with pytest.raises(ValueError, match="contract mismatch"):
        _load(parts)


@pytest.mark.parametrize("change,match", [("target", "labels"), ("inf", "infinite"),
                                        ("float64", "dtype"), ("duplicate", "coverage")])
def test_panel_data_corruption_fails_closed(tmp_path, monkeypatch, change, match):
    parts = _panel(tmp_path, monkeypatch)
    panel, _, _, _, frame, sidecar = parts
    if change == "target":
        frame.loc[1, refit.TARGET] = np.nan
    elif change == "inf":
        frame.loc[1, "feature_b"] = np.inf
    elif change == "float64":
        frame["feature_b"] = frame.feature_b.astype(np.float64)
    else:
        frame.loc[1, ["id", "date", "numerai_ticker"]] = frame.loc[0, ["id", "date", "numerai_ticker"]]
    frame.to_parquet(panel, index=False)
    contract = json.loads(sidecar.read_text()); contract["output_sha256"] = refit.sha256_file(panel)
    _write_json(sidecar, contract)
    with pytest.raises(ValueError, match=match):
        _load(parts)


def test_memory_guard_requires_headroom_and_honors_address_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(refit.p0, "resources", lambda: {"MemAvailable_bytes": refit.GIB})
    with pytest.raises(MemoryError, match="no downsizing fallback"):
        refit.memory_preflight(1260544, 512)
    monkeypatch.setattr(refit.p0, "resources", lambda: {"MemAvailable_bytes": 12 * refit.GIB})
    report = refit.memory_preflight(1260544, 512)
    assert report["matrix_bytes"] == 1260544 * 512 * 4
    assert report["required_available_bytes"] == 2 * report["matrix_bytes"] + 2 * refit.GIB
    monkeypatch.setattr(refit.p0, "resources", lambda: {
        "MemAvailable_bytes": 12 * refit.GIB, "rlimit_as": [1, 1]})
    with pytest.raises(MemoryError):
        refit.memory_preflight(1260544, 512)


def test_forged_legacy_cannot_be_rewrapped(tmp_path, monkeypatch):
    forged = tmp_path / "legacy.json"
    _write_json(forged, {"selected_features": [{"feature": f"feature_{i}"} for i in range(512)]})
    monkeypatch.setattr(refit.p0, "load_registration", lambda *args: pytest.fail("hash rejection must come first"))
    with pytest.raises(ValueError, match="frozen P0 fold1"):
        refit.write_shadow_manifest(legacy_path=forged, output_path=tmp_path / "new.json")
    assert not (tmp_path / "new.json").exists()


def test_preserves_existing_v1_manifest(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    original = '{"version":"old-k512-fold1-refit-shadow-v1"}\n'
    path.write_text(original)
    monkeypatch.setattr(refit, "validated_legacy", lambda *args: pytest.fail("must not replace existing artifact"))
    with pytest.raises(FileExistsError):
        refit.write_shadow_manifest(legacy_path=tmp_path / "unused", output_path=path)
    assert path.read_text() == original


def test_generic_shadow_or_changed_parameters_cannot_enter_fit(tmp_path, monkeypatch):
    generic = {"version": "other", "status": "SHADOW_ONLY"}
    monkeypatch.setattr(refit, "load_frozen_recipe", lambda *args: (generic, ["feature_a"]))
    with pytest.raises(ValueError, match="frozen v2"):
        refit.validated_recipe(tmp_path / "unused", tmp_path / "unused")


def test_fit_failure_has_attempt_record_and_prohibits_retry(tmp_path, monkeypatch):
    def reject(*args):
        raise ValueError("frozen recipe failure")
    monkeypatch.setattr(refit, "validated_recipe", reject)
    output = tmp_path / "fit"
    with pytest.raises(ValueError, match="frozen recipe"):
        refit.fit_shadow_bundle_original(panel_path=tmp_path / "panel", output_dir=output,
                                         manifest_path=tmp_path / "manifest")
    assert (output / "fit_attempt.json").exists()
    assert json.loads((output / "fit_failure.json").read_text())["error_type"] == "ValueError"
    assert not (output / "shadow_challenger.json").exists()
    with pytest.raises(FileExistsError, match="attempted"):
        refit.fit_shadow_bundle_original(panel_path=tmp_path / "panel", output_dir=output,
                                         manifest_path=tmp_path / "manifest")


class FakeBooster:
    """A deterministic serialization double; tests run no LightGBM training."""
    best_iteration = 0
    def __init__(self, features=None, model_file=None, model_str=None):
        if model_file:
            model_str = Path(model_file).read_text()
        self.features = features if features is not None else json.loads(model_str.splitlines()[1])
        self.params = dict(refit.ORIGINAL_PARAMS)
    def num_feature(self): return len(self.features)
    def feature_name(self): return self.features
    def current_iteration(self): return 300
    def model_to_string(self, num_iteration=None):
        return "[max_bin: 255]\n" + json.dumps(self.features)
    def save_model(self, path): Path(path).write_text(self.model_to_string())
    def predict(self, frame, **kwargs):
        return .4 + np.nan_to_num(np.asarray(frame, dtype=np.float64)).sum(axis=1) / 10000


class FakeRegressor:
    def __init__(self, **params):
        assert params == refit.ORIGINAL_PARAMS
        self.params = {**params, "subsample_for_bin": 200000, "subsample_freq": 0}
    def get_params(self): return self.params
    def fit(self, frame, labels):
        assert frame.to_numpy(copy=False).flags.f_contiguous
        assert frame.to_numpy(copy=False).dtype == np.float32
        self.n_estimators_ = 300
        self.booster_ = FakeBooster(features=frame.columns.tolist())
    def predict(self, frame): return self.booster_.predict(frame)


@pytest.mark.parametrize("corrupt", [False, True])
def test_native_export_serialization_gate_and_completion(tmp_path, monkeypatch, corrupt):
    import lightgbm as lgb
    parts = _panel(tmp_path, monkeypatch)
    panel, manifest, recipe, features, _, _ = parts
    monkeypatch.setattr(refit, "validated_recipe", lambda *args: (recipe, features))
    monkeypatch.setattr(lgb, "LGBMRegressor", FakeRegressor)
    monkeypatch.setattr(lgb, "Booster", FakeBooster)
    monkeypatch.setattr(refit.p0, "runtime", lambda: {"test_double": True})
    if corrupt:
        original = refit.predict_component
        monkeypatch.setattr(refit, "predict_component", lambda component, fixture: original(component, fixture) + .1)
    output = tmp_path / "fit"
    if corrupt:
        with pytest.raises(ValueError, match="portable raw export golden parity"):
            refit.fit_shadow_bundle_original(panel_path=panel, output_dir=output, manifest_path=manifest)
        assert (output / "fit_failure.json").exists()
        assert not (output / "shadow_challenger.json").exists()
        assert not (output / "inference_bundle").exists()
    else:
        result = refit.fit_shadow_bundle_original(panel_path=panel, output_dir=output, manifest_path=manifest)
        assert result["training_rows"] == 2048
        assert result["actual_trees"] == 300
        assert result["golden_bundle_raw_max_abs_error"] == 0
        assert result["golden_bundle_rank_max_abs_error"] == 0
        assert result["model_params"] == refit.ORIGINAL_PARAMS
        for flag in refit.FLAGS:
            assert result[flag] is False
        assert (output / "model.txt").is_file()
        assert (output / "golden_raw.npz").is_file()
        assert (output / "inference_bundle/bundle.json").is_file()
        assert (output / "shadow_challenger.json").is_file()
        assert not (output / "inference_bundle_pending").exists()


def test_real_frozen_legacy_is_bound_to_verified_p0_gate(monkeypatch):
    registration = json.loads((refit.P0_DIRECTORY / "PREREGISTRATION.json").read_text())
    calls = []
    monkeypatch.setattr(refit.p0, "load_registration", lambda path: registration)
    monkeypatch.setattr(refit.p0, "require_p0_pass", lambda path, data: calls.append((path, data)))
    legacy, features, _ = refit.validated_legacy(refit.LEGACY_MANIFEST, refit.DEFAULT_FEATURES)
    assert len(features) == 512
    assert legacy["manifest_sha256"] == refit.LEGACY_CONTRACT_SHA256
    assert calls == [(refit.P0_DIRECTORY, registration)]
    def failed_gate(*args):
        raise ValueError("P0 reproduction failed")
    monkeypatch.setattr(refit.p0, "require_p0_pass", failed_gate)
    with pytest.raises(ValueError, match="P0 reproduction failed"):
        refit.validated_legacy(refit.LEGACY_MANIFEST, refit.DEFAULT_FEATURES)


@pytest.mark.parametrize("change", ["params", "target", "promotion", "version", "legacy"])
def test_refit_rejects_unsupported_recipe_even_if_generically_shadow(tmp_path, monkeypatch, change):
    recipe = {"version": refit.VERSION, "candidate": refit.CANDIDATE, "target": refit.TARGET,
        "data_version": "v6.0", "model_params": dict(refit.ORIGINAL_PARAMS),
        "p0_registration_sha256": refit.P0_REGISTRATION_SHA256,
        "legacy_manifest_sha256": refit.LEGACY_FILE_SHA256,
        "legacy_manifest_contract_sha256": refit.LEGACY_CONTRACT_SHA256,
        "expected_support": refit.EXPECTED_SUPPORT,
        "row_order": "source physical order; no additional sampling", **refit.FLAGS}
    if change == "params": recipe["model_params"]["n_estimators"] = 120
    if change == "target": recipe["target"] = "target_ender_60"
    if change == "promotion": recipe["production_authorized"] = True
    if change == "version": recipe["version"] = "old-k512-fold1-refit-shadow-v1"
    if change == "legacy": recipe["legacy_manifest_contract_sha256"] = "other_selection"
    monkeypatch.setattr(refit, "load_frozen_recipe", lambda *args: (recipe, ["feature_a"]))
    monkeypatch.setattr(refit, "validated_legacy", lambda *args: pytest.fail("must reject wrong recipe before source loading"))
    with pytest.raises(ValueError, match="frozen v2"):
        refit.validated_recipe(tmp_path / "unused", tmp_path / "unused")


def test_materializer_labels_only_new_panel_and_preserves_originals(tmp_path, monkeypatch):
    sources = {role: {"path": str(tmp_path / role)} for role in ("sample", "train", "validation")}
    monkeypatch.setattr(refit, "validated_recipe", lambda *args: ({"training_sources": sources}, []))
    def fake_materialize(**kwargs):
        path = kwargs["output_path"]
        path.write_bytes(b"synthetic panel receipt")
        result = {"candidate": "residual_ic_k512_full_mature", "output_path": str(path)}
        _write_json(path.with_suffix(path.suffix + ".manifest.json"), result)
        return result
    monkeypatch.setattr(refit, "materialize_training_panel", fake_materialize)
    output = tmp_path / "new.parquet"
    result = refit.materialize_shadow_panel(output_path=output, manifest_path=tmp_path / "manifest")
    assert result["candidate"] == refit.CANDIDATE
    assert result["refit_version"] == refit.VERSION
    sidecar = output.with_suffix(".parquet.manifest.json")
    assert json.loads(sidecar.read_text()) == result
    original = sidecar.read_bytes()
    with pytest.raises(FileExistsError, match="existing materialized"):
        refit.materialize_shadow_panel(output_path=output, manifest_path=tmp_path / "manifest")
    assert sidecar.read_bytes() == original


def test_parquet_string_backend_index_equivalence_without_key_coercion(tmp_path):
    index = pd.MultiIndex.from_arrays([
        np.array(["2026-07-24", "2026-07-31"], dtype=object),
        pd.array(["000100 KR", "AAA US"], dtype="string")], names=["date", "numerai_ticker"])
    original = pd.DataFrame({"prediction": [.2, .8]}, index=index)
    path = tmp_path / "roundtrip.parquet"
    original.to_parquet(path)
    restored = pd.read_parquet(path)
    refit.assert_string_key_index_equal(original.index, restored.index)
    object_index = pd.MultiIndex.from_tuples(original.index.tolist(), names=original.index.names)
    refit.assert_string_key_index_equal(original.index, object_index)
    with pytest.raises(AssertionError):
        refit.assert_string_key_index_equal(original.index, object_index[::-1])
    changed = pd.MultiIndex.from_tuples([("2026-07-24", "000100 KR"), ("2026-07-31", "OTHER US")], names=original.index.names)
    with pytest.raises(AssertionError):
        refit.assert_string_key_index_equal(original.index, changed)
    for bad in [17, None, ""]:
        invalid = pd.MultiIndex.from_tuples([("2026-07-24", "000100 KR"), ("2026-07-31", bad)], names=original.index.names)
        with pytest.raises(ValueError, match="without coercion"):
            refit.assert_string_key_index_equal(original.index, invalid)


@pytest.mark.parametrize("corrupt_keys", [False, True])
def test_saved_fit_recovery_uses_no_training_preserves_failure_and_fit_provenance(tmp_path, monkeypatch, corrupt_keys):
    import lightgbm as lgb
    parts = _panel(tmp_path, monkeypatch)
    panel, manifest, recipe, features, _, _ = parts
    monkeypatch.setattr(refit, "validated_recipe", lambda *args: (recipe, features))
    monkeypatch.setattr(lgb, "LGBMRegressor", FakeRegressor)
    monkeypatch.setattr(lgb, "Booster", FakeBooster)
    monkeypatch.setattr(FakeBooster, "num_trees", lambda self: 300, raising=False)
    monkeypatch.setattr(refit.p0, "runtime", lambda: {"test_double": True})
    monkeypatch.setattr(refit, "RECOVERABLE_FIT_CODE_SHA256", refit.sha256_file(Path(refit.__file__)))
    source = tmp_path / "failed_fit"
    original_assert = pd.testing.assert_index_equal
    calls = []
    def roundtrip_storage_failure(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise AssertionError('MultiIndex level [1] dtype StringDtype object')
        return original_assert(*args, **kwargs)
    with monkeypatch.context() as local:
        local.setattr(pd.testing, "assert_index_equal", roundtrip_storage_failure)
        with pytest.raises(AssertionError, match="StringDtype"):
            refit.fit_shadow_bundle_original(panel_path=panel, output_dir=source, manifest_path=manifest)
    assert (source / "inference_bundle_pending").exists()
    if corrupt_keys:
        expected = pd.read_parquet(source / "golden_predictions.parquet")
        expected.iloc[::-1].to_parquet(source / "golden_predictions.parquet")
    before = {str(path.relative_to(source)): refit.sha256_file(path) for path in source.rglob("*") if path.is_file()}
    def forbidden_fit(*args, **kwargs):
        pytest.fail("recovery must never call model.fit")
    monkeypatch.setattr(FakeRegressor, "fit", forbidden_fit)
    output = tmp_path / "recovered"
    if corrupt_keys:
        with pytest.raises(AssertionError):
            refit.recover_saved_fit(source_dir=source, output_dir=output)
        assert (output / "recovery_failure.json").exists()
        assert not (output / "shadow_challenger.json").exists()
    else:
        result = refit.recover_saved_fit(source_dir=source, output_dir=output)
        saved_metadata = refit.load_bundle(source / "inference_bundle_pending")["metadata"]
        assert result["fit_seconds"] == saved_metadata["fit_seconds"]
        assert result["fit_started_utc"] == saved_metadata["fit_started_utc"]
        assert result["recovery"]["refit_performed"] is False
        assert result["recovery"]["original_code_sha256"] == refit.RECOVERABLE_FIT_CODE_SHA256
        assert result["golden_bundle_raw_max_abs_error"] == 0
        assert result["golden_bundle_rank_max_abs_error"] == 0
        assert (output / "shadow_challenger.json").exists()
        assert refit.sha256_file(output / "model.txt") == before["model.txt"]
        assert refit.sha256_file(output / "source_fit_failure.json") == before["fit_failure.json"]
        with pytest.raises(FileExistsError):
            refit.recover_saved_fit(source_dir=source, output_dir=output)
    after = {str(path.relative_to(source)): refit.sha256_file(path) for path in source.rglob("*") if path.is_file()}
    assert before == after
