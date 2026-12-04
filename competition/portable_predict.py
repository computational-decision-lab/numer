"""Portable Numerai inference without training-repository or Torch imports.

Export training objects to plain arrays, dictionaries, and LightGBM model text.
The final callable must be cloudpickled by value in the selected hosted Python
environment; this module deliberately does not create or upload pickle files.

Torch preprocessing is an exact copy of the fitted training contract, including
midpoint replacement of negative numeric values. Correcting that training policy
requires retraining and must not happen silently at inference time.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from collections.abc import Sequence

import numpy as np
import pandas as pd


_ARCHITECTURES = {"linear", "mlp", "resnet", "gated", "cross"}


def _features(features) -> list[str]:
    result = list(features)
    if not result or any(not isinstance(name, str) for name in result):
        raise ValueError("A nonempty explicit string feature list is required")
    if len(set(result)) != len(result):
        raise ValueError("Feature names must be unique")
    return result


def _require_columns(frame: pd.DataFrame, features: Sequence[str]) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("live_features must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("Input column names must be unique")
    missing = [name for name in features if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")


def export_torch(model) -> dict:
    """Export a fitted TorchTabularRegressor without retaining Torch objects."""
    if not hasattr(model, "model_"):
        raise ValueError("Torch model must be fitted before export")
    architecture = model.architecture
    if architecture not in _ARCHITECTURES:
        raise ValueError(f"Unsupported neural architecture: {architecture}")
    features = _features(model.feature_cols)
    if not hasattr(model, "numeric_features_") or not hasattr(model, "categorical_features_"):
        raise ValueError("Export requires the feature schema from fitting a DataFrame")
    numeric = list(model.numeric_features_)
    categorical = {name: list(values) for name, values in model.categorical_features_.items()}
    if set(numeric).intersection(categorical) or set(numeric).union(categorical) != set(features):
        raise ValueError("Fitted numeric/categorical schema differs from feature_cols")
    state = {
        name: tensor.detach().cpu().numpy().copy()
        for name, tensor in model.model_.state_dict().items()
    }
    layer_norm_eps = {
        name: float(module.eps)
        for name, module in model.model_.named_modules()
        if module.__class__.__name__ == "LayerNorm"
    }
    return {
        "kind": "torch_numpy",
        "format_version": 1,
        "architecture": architecture,
        "features": features,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "n_features_in": int(model.n_features_in_),
        "width": int(model.width),
        "depth": int(model.depth),
        "batch_size": int(model.batch_size),
        "state": state,
        "layer_norm_eps": layer_norm_eps,
        "preprocessing": "midpoint_nonfinite_or_negative_v1",
        "target_mean": 0.5,
        "target_scale": float(np.sqrt(0.05)),
    }


def export_lgbm(model, features) -> dict:
    """Export a fitted sklearn/wrapped LightGBM model or native Booster."""
    feature_names = _features(features)
    booster = getattr(model, "booster_", None)
    if booster is None and hasattr(model, "model_to_string"):
        booster = model
    if booster is None:
        raise ValueError("Expected a fitted LightGBM model or Booster")
    if int(booster.num_feature()) != len(feature_names):
        raise ValueError("LightGBM feature count differs from the explicit feature list")
    trained_names = list(booster.feature_name())
    anonymous = [f"Column_{i}" for i in range(len(feature_names))]
    if trained_names != feature_names and trained_names != anonymous:
        raise ValueError("LightGBM feature order differs from its fitted feature names")
    best_iteration = int(getattr(booster, "best_iteration", 0) or 0)
    iterations = best_iteration if best_iteration > 0 else int(booster.current_iteration())
    return {
        "kind": "lightgbm",
        "format_version": 1,
        "features": feature_names,
        "model_text": booster.model_to_string(num_iteration=iterations),
        "num_iteration": iterations,
    }


def export_ridge(model, features) -> dict:
    """Export a fitted single-output sklearn Ridge with untransformed features.

    External scalers or imputers are not inferred. Callers may fold a fitted
    scaler into coef/intercept and attach an ``impute_values`` median vector.
    """
    feature_names = _features(features)
    if not hasattr(model, "coef_") or not hasattr(model, "intercept_"):
        raise ValueError("Ridge model must be fitted before export")
    coefficients = np.asarray(model.coef_)
    if coefficients.ndim == 2 and coefficients.shape[0] == 1:
        coefficients = coefficients.reshape(-1)
    if coefficients.ndim != 1 or len(coefficients) != len(feature_names):
        raise ValueError("Only single-output Ridge with matching feature count is supported")
    intercept = np.asarray(model.intercept_)
    if intercept.size != 1:
        raise ValueError("Only single-output Ridge is supported")
    trained_names = getattr(model, "feature_names_in_", None)
    if trained_names is not None and list(trained_names) != feature_names:
        raise ValueError("Ridge feature order differs from its fitted feature names")
    if not np.isfinite(coefficients).all() or not np.isfinite(intercept).all():
        raise ValueError("Ridge parameters must be finite")
    return {
        "kind": "ridge",
        "format_version": 1,
        "features": feature_names,
        "coef": coefficients.copy(),
        "intercept": float(intercept.reshape(-1)[0]),
    }


def _torch_array(component: dict, frame: pd.DataFrame) -> np.ndarray:
    if component.get("preprocessing") != "midpoint_nonfinite_or_negative_v1":
        raise ValueError("Unsupported neural preprocessing contract")
    numeric = np.asarray(frame[component["numeric_features"]], dtype=np.float32)
    numeric = np.where(np.isfinite(numeric) & (numeric >= 0), numeric, 2.0)
    numeric = (numeric - 2.0) / 2.0
    arrays = [numeric]
    for name, categories in component["categorical_features"].items():
        mapping = {value: i + 1 for i, value in enumerate(categories)}
        indices = frame[name].astype("string").map(mapping).fillna(0).to_numpy(dtype=np.int64)
        arrays.append(np.eye(len(categories) + 1, dtype=np.float32)[indices])
    result = np.concatenate(arrays, axis=1) if len(arrays) > 1 else numeric
    if result.shape[1] != component["n_features_in"]:
        raise ValueError("Neural feature count differs from fitted input size")
    return np.ascontiguousarray(result, dtype=np.float32)


def _linear(x: np.ndarray, state: dict, name: str) -> np.ndarray:
    prefix = name + "." if name else ""
    return x @ state[prefix + "weight"].T + state[prefix + "bias"]


def _layer_norm(x: np.ndarray, component: dict, name: str) -> np.ndarray:
    mean = x.mean(axis=1, keepdims=True)
    centered = x - mean
    variance = (centered * centered).mean(axis=1, keepdims=True)
    state = component["state"]
    return (
        centered / np.sqrt(variance + component["layer_norm_eps"][name])
        * state[name + ".weight"] + state[name + ".bias"]
    )


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0, -x))


def _forward(component: dict, x: np.ndarray) -> np.ndarray:
    architecture, depth, state = component["architecture"], component["depth"], component["state"]
    if architecture == "linear":
        return _linear(x, state, "")
    if architecture == "mlp":
        for layer in range(depth):
            x = _relu(_linear(x, state, str(layer * 3)))
        return _linear(x, state, str(depth * 3))
    if architecture in {"resnet", "gated"}:
        x = _linear(x, state, "0")
        for layer in range(1, depth + 1):
            name = str(layer)
            if architecture == "resnet":
                z = _layer_norm(x, component, name + ".layers.0")
                z = _relu(_linear(z, state, name + ".layers.1"))
                x = x + _linear(z, state, name + ".layers.4")
            else:
                z = _layer_norm(x, component, name + ".norm")
                value = _linear(z, state, name + ".value")
                gate = _linear(z, state, name + ".gate")
                x = x + value * _sigmoid(value) * _sigmoid(gate)
        x = _relu(_layer_norm(x, component, str(depth + 1)))
        return _linear(x, state, str(depth + 3))
    if architecture == "cross":
        original, cross = x, x
        for layer in range(depth):
            cross = (
                original * (cross @ state[f"weights.{layer}"])[:, None]
                + state[f"biases.{layer}"] + cross
            )
        deep = _relu(_linear(original, state, "deep.0"))
        deep = _relu(_linear(deep, state, "deep.3"))
        return _linear(np.concatenate([cross, deep], axis=1), state, "head")
    raise ValueError(f"Unsupported neural architecture: {architecture}")


def _predict_component(component: dict, frame: pd.DataFrame) -> np.ndarray:
    _require_columns(frame, component["features"])
    kind = component["kind"]
    if kind not in {"torch_numpy", "lightgbm", "ridge"}:
        raise ValueError(f"Unsupported component kind: {kind}")
    if not len(frame):
        return np.empty(0, dtype=np.float32 if kind == "torch_numpy" else np.float64)
    if kind == "torch_numpy":
        features = _torch_array(component, frame)
        batch_size = int(component["batch_size"])
        if batch_size < 1:
            raise ValueError("Neural batch_size must be positive")
        chunks = [
            _forward(component, features[start:start + batch_size]).reshape(-1)
            for start in range(0, len(features), batch_size)
        ]
        predictions = (
            np.concatenate(chunks) * component["target_scale"] + component["target_mean"]
        ).astype(np.float32)
    elif kind == "ridge":
        features = np.asarray(frame[component["features"]], dtype=component["coef"].dtype)
        if "impute_values" in component:
            imputation = np.asarray(component["impute_values"], dtype=features.dtype)
            if imputation.shape != (features.shape[1],) or not np.isfinite(imputation).all():
                raise ValueError("Ridge impute_values must be finite and match its feature count")
            features = np.where(np.isfinite(features), features, imputation)
        if not np.isfinite(features).all():
            raise ValueError("Ridge features must be finite; export matching preprocessing explicitly")
        predictions = features @ component["coef"] + component["intercept"]
    else:
        # Keep native dependencies lazy and avoid retaining a Python-version-bound
        # Booster in the exported bundle or the final callable's closure.
        import lightgbm as lgb

        booster = lgb.Booster(model_str=component["model_text"])
        predictions = booster.predict(
            frame[component["features"]], num_iteration=component["num_iteration"], num_threads=1,
        )
    predictions = np.asarray(predictions).reshape(-1)
    if len(predictions) != len(frame) or not np.isfinite(predictions).all():
        raise ValueError("Component returned misaligned or nonfinite predictions")
    return predictions


def predict_component(component: dict, frame: pd.DataFrame) -> np.ndarray:
    """Return raw predictions in input row order, without ranking or blending."""
    return _predict_component(component, frame)


def _rank_per_date(values: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    series = pd.Series(values, index=pd.RangeIndex(len(frame)), dtype=np.float64)
    dates = None
    if "date" in frame.columns:
        dates = frame["date"].to_numpy()
    elif "date" in frame.index.names:
        dates = frame.index.get_level_values("date").to_numpy()
    if dates is None:
        return series.rank(method="average", pct=True).to_numpy()
    if pd.isna(dates).any():
        raise ValueError("Date grouping must not contain missing values")
    groups = pd.Series(dates, index=series.index)
    return series.groupby(groups, sort=False).rank(method="average", pct=True).to_numpy()


def make_predict(components, weights):
    """Create predict(live_features, live_benchmark_models=None).

    Each component is ranked within date before its weighted blend; the blend is
    ranked again within date. Ties use their average percentile, independent of
    row order. Without date metadata, the whole live frame is one cross-section.
    The builder snapshots components/weights so later research mutations cannot
    change an already selected model. Native LightGBM objects live only within a
    prediction call, so testing the callable cannot contaminate its portable state.
    """
    exported = tuple(copy.deepcopy(list(components)))
    blend_weights = np.asarray(weights, dtype=np.float64).copy()
    if not exported or blend_weights.ndim != 1 or len(exported) != len(blend_weights):
        raise ValueError("Provide one weight for each nonempty component list")
    if not np.isfinite(blend_weights).all() or np.any(blend_weights < 0) or blend_weights.sum() <= 0:
        raise ValueError("Weights must be finite, nonnegative, with a positive sum")
    blend_weights /= blend_weights.sum()
    for component in exported:
        _features(component["features"])
    def predict(live_features, live_benchmark_models=None):
        if not isinstance(live_features, pd.DataFrame):
            raise TypeError("live_features must be a pandas DataFrame")
        if not live_features.columns.is_unique:
            raise ValueError("Input column names must be unique")
        combined = np.zeros(len(live_features), dtype=np.float64)
        for component, weight in zip(exported, blend_weights):
            raw = _predict_component(component, live_features)
            combined += weight * _rank_per_date(raw, live_features)
        ranked = _rank_per_date(combined, live_features)
        return pd.DataFrame({"prediction": ranked}, index=live_features.index)

    return predict


def save_bundle(components, weights, directory, metadata=None) -> Path:
    """Save plain export data as recursive JSON descriptors and a safe NPZ.

    Returns the manifest path. Arrays retain shape/dtype; object arrays, arbitrary
    objects, functions and non-string mapping keys are rejected. No intermediate
    research object is pickled. ``load_bundle`` returns the three payload fields.
    """
    arrays = {}

    def describe(value):
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError("Object arrays are forbidden in portable bundles")
            name = f"array_{len(arrays):06d}"
            arrays[name] = np.array(value, copy=True)
            return {"type": "ndarray", "key": name}
        if isinstance(value, np.generic):
            return describe(value.item())
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise TypeError("Portable bundle mapping keys must be strings")
            return {"type": "dict", "items": [[key, describe(item)] for key, item in value.items()]}
        if isinstance(value, (list, tuple)):
            return {"type": "tuple" if isinstance(value, tuple) else "list", "items": [describe(item) for item in value]}
        if value is None or isinstance(value, (str, bool, int, float)):
            if isinstance(value, float) and not np.isfinite(value):
                raise ValueError("Nonfinite JSON scalars are forbidden in portable bundles")
            return {"type": "scalar", "value": value}
        raise TypeError(f"Unsupported portable bundle value type: {type(value).__name__}")

    component_list = list(components)
    weight_array = np.asarray(weights)
    if not component_list or weight_array.ndim != 1 or len(component_list) != len(weight_array):
        raise ValueError("Provide one weight for each nonempty component list")
    if not np.isfinite(weight_array).all() or np.any(weight_array < 0) or not np.any(weight_array > 0):
        raise ValueError("Weights must be finite, nonnegative, with a positive sum")
    payload = {
        "components": component_list,
        "weights": weight_array,
        "metadata": {} if metadata is None else metadata,
    }
    descriptor = describe(payload)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Staging avoids leaving a partially written ZIP or manifest on exceptions.
    with tempfile.TemporaryDirectory(prefix=".bundle-", dir=directory) as staging:
        array_path = Path(staging) / "arrays.npz"
        np.savez(array_path, **arrays)
        arrays_hash = hashlib.sha256(array_path.read_bytes()).hexdigest()
        manifest = {
            "format": "numerai_portable_bundle",
            "format_version": 1,
            "arrays_file": "arrays.npz",
            "arrays_sha256": arrays_hash,
            "payload": descriptor,
        }
        manifest_path = Path(staging) / "bundle.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        array_path.replace(directory / "arrays.npz")
        manifest_path.replace(directory / "bundle.json")
    return directory / "bundle.json"


def load_bundle(directory) -> dict:
    """Load verified JSON+NPZ exports, with ``allow_pickle=False`` throughout."""
    directory = Path(directory)
    manifest = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "numerai_portable_bundle" or manifest.get("format_version") != 1:
        raise ValueError("Unsupported portable bundle manifest")
    if manifest.get("arrays_file") != "arrays.npz":
        raise ValueError("Unsupported bundle array filename")
    array_path = directory / "arrays.npz"
    if hashlib.sha256(array_path.read_bytes()).hexdigest() != manifest.get("arrays_sha256"):
        raise ValueError("Portable bundle arrays SHA-256 mismatch")
    with np.load(array_path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}

    def restore(descriptor):
        kind = descriptor.get("type")
        if kind == "ndarray":
            key = descriptor["key"]
            if key not in arrays:
                raise ValueError(f"Missing portable array: {key}")
            return arrays[key]
        if kind == "dict":
            items = descriptor["items"]
            keys = [item[0] for item in items]
            if any(not isinstance(key, str) for key in keys) or len(set(keys)) != len(keys):
                raise ValueError("Invalid portable mapping keys")
            return {key: restore(value) for key, value in items}
        if kind in {"list", "tuple"}:
            values = [restore(value) for value in descriptor["items"]]
            return tuple(values) if kind == "tuple" else values
        if kind == "scalar":
            value = descriptor["value"]
            if value is not None and not isinstance(value, (str, bool, int, float)):
                raise ValueError("Invalid portable scalar")
            if isinstance(value, float) and not np.isfinite(value):
                raise ValueError("Invalid nonfinite portable scalar")
            return value
        raise ValueError(f"Unsupported portable descriptor type: {kind}")

    payload = restore(manifest["payload"])
    if not isinstance(payload, dict) or set(payload) != {"components", "weights", "metadata"}:
        raise ValueError("Portable bundle payload fields are invalid")
    if not isinstance(payload["components"], list) or not isinstance(payload["weights"], np.ndarray):
        raise ValueError("Portable bundle components or weights are invalid")
    return payload
