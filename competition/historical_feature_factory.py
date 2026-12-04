"""Point-in-time historical transforms for Unity cross-sectional features.

For each ``numerai_ticker`` and base feature, this module computes only from
the current row and earlier observations for that ticker:

* percentile rank in the trailing calendar-week window;
* short-vs-long trailing calendar-week mean difference;
* elapsed weeks since the trailing historical high;
* elapsed weeks since the last observed value change.

Windows are selected by UTC dates, so a ticker missing an era does not make a
52-week window silently stretch across multiple years. The output keeps short
histories as missing values and never fills them with future information. It
is a feature factory, not a model or a claim of predictive value.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


VERSION = "unity-history-features-v2"
FEATURE_CONTRACT_VERSION = "unity-history-feature-contract-v2"
DEFAULT_ID = "numerai_ticker"
DEFAULT_DATE = "date"
_DAY_NS = 86_400_000_000_000
_DAYS_PER_WEEK = 7


def _group_bounds(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return contiguous group boundaries after the caller has sorted rows."""
    codes = pd.factorize(values, sort=False)[0]
    if len(codes) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1].astype(np.int64)
    ends = np.r_[starts[1:], len(codes)].astype(np.int64)
    return starts, ends


def _is_unity_binned(values: pd.Series) -> bool:
    """Whether a feature follows Unity's numeric 0--4 bin contract.

    The check deliberately rejects missing values.  The fast implementation
    can represent missing values, but requiring a complete binned column keeps
    the dispatch rule conservative and makes a failed schema assumption fall
    back to the reference implementation.
    """
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64")
    if not len(numeric) or not np.isfinite(numeric).all():
        return False
    return bool(np.all(numeric >= 0) and np.all(numeric <= 4) and np.all(numeric == np.floor(numeric)))


def _binned_numba_transform(
    values: np.ndarray,
    date_days: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    short_window: int,
    long_window: int,
    min_periods: int,
) -> np.ndarray:
    """Fast causal transform for complete Unity 0--4 binned columns.

    Numba is imported lazily so research and hosted code can still use the
    pandas reference path when the optional accelerator is unavailable.  The
    implementation uses rolling bin counts, sums, and a monotone deque; it
    therefore avoids the Python loop over every ticker for every row.
    """
    try:
        from numba import njit
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("numba is required for backend='binned_numba'") from exc

    @njit(cache=True)
    def _run(array, days, group_starts, group_ends, short, long, minimum):
        n = array.shape[0]
        result = np.full((n, 4), np.nan, dtype=np.float64)
        short_span_days = (short - 1) * 7
        long_span_days = (long - 1) * 7
        for group in range(group_starts.shape[0]):
            start = group_starts[group]
            end = group_ends[group]
            capacity = end - start
            counts = np.zeros(5, dtype=np.int64)
            short_sum = 0.0
            long_sum = 0.0
            short_count = 0
            long_count = 0
            short_start = start
            long_start = start
            deque_idx = np.empty(capacity, dtype=np.int64)
            deque_values = np.empty(capacity, dtype=np.float64)
            deque_head = 0
            deque_tail = 0
            deque_size = 0
            has_previous = False
            previous = 0.0
            previous_day = 0
            last_change_day = days[start]
            for index in range(start, end):
                current = array[index]
                current_day = days[index]
                # The input is prevalidated as finite 0--4, but retain this
                # branch so the kernel remains safe for direct callers.
                finite = np.isfinite(current) and current >= 0 and current <= 4 and current == np.floor(current)
                if finite:
                    value = int(current)
                    counts[value] += 1
                    short_sum += current
                    long_sum += current
                    short_count += 1
                    long_count += 1
                    while deque_size > 0 and deque_values[(deque_tail - 1) % capacity] <= current:
                        deque_tail = (deque_tail - 1) % capacity
                        deque_size -= 1
                    deque_idx[deque_tail] = index
                    deque_values[deque_tail] = current
                    deque_tail = (deque_tail + 1) % capacity
                    deque_size += 1
                    if (not has_previous) or current_day - previous_day > 7 or current != previous:
                        last_change_day = current_day
                    result[index, 3] = (current_day - last_change_day) // 7
                    previous = current
                    previous_day = current_day
                    has_previous = True
                else:
                    has_previous = False

                short_cutoff = current_day - short_span_days
                while short_start <= index and days[short_start] < short_cutoff:
                    old_value = array[short_start]
                    if np.isfinite(old_value) and old_value >= 0 and old_value <= 4 and old_value == np.floor(old_value):
                        short_sum -= old_value
                        short_count -= 1
                    short_start += 1

                long_cutoff = current_day - long_span_days
                while long_start <= index and days[long_start] < long_cutoff:
                    old_value = array[long_start]
                    if np.isfinite(old_value) and old_value >= 0 and old_value <= 4 and old_value == np.floor(old_value):
                        old_int = int(old_value)
                        counts[old_int] -= 1
                        long_sum -= old_value
                        long_count -= 1
                    long_start += 1

                while deque_size > 0 and days[deque_idx[deque_head]] < long_cutoff:
                    deque_head = (deque_head + 1) % capacity
                    deque_size -= 1

                long_history_mature = current_day - days[start] >= long_span_days
                short_history_mature = current_day - days[start] >= short_span_days
                if long_count >= minimum and long_history_mature and finite:
                    lower = 0
                    for bin_index in range(int(current)):
                        lower += counts[bin_index]
                    ties = counts[int(current)]
                    result[index, 0] = (lower + 0.5 * ties) / long_count

                if short_count >= min(short, minimum) and short_history_mature and long_count >= minimum and long_history_mature:
                    result[index, 1] = short_sum / short_count - long_sum / long_count

                if long_count >= minimum and long_history_mature and deque_size > 0 and finite:
                    result[index, 2] = (current_day - days[deque_idx[deque_head]]) // 7
        return result

    return _run(
        np.asarray(values, dtype=np.float64),
        np.asarray(date_days, dtype=np.int64),
        np.asarray(starts, dtype=np.int64),
        np.asarray(ends, dtype=np.int64),
        int(short_window),
        int(long_window),
        int(min_periods),
    )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_schema_manifest(
    feature_cols: Sequence[str],
    *,
    dataset_version: str,
    id_col: str,
    date_col: str,
    short_window: int,
    long_window: int,
    min_periods: int,
) -> dict[str, object]:
    base_features = list(feature_cols)
    transforms = [
        "hist_rank_52w",
        "mean_delta_13_52w",
        "weeks_since_high_52w",
        "staleness_w",
    ]
    descriptor: dict[str, object] = {
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "dataset_version": dataset_version,
        "id_columns": [id_col, date_col],
        "base_features": base_features,
        "generated_feature_columns": [f"{feature}__{transform}" for feature in base_features for transform in transforms],
        "transforms": transforms,
        "short_window_weeks": short_window,
        "long_window_weeks": long_window,
        "window_rule": "current weekly era plus previous N-1 calendar weeks, selected by UTC date",
        "min_periods": min_periods,
        "missing_policy": "finite-observation-count-gate; retain null until full calendar span and min_periods",
        "point_in_time_rule": "current row plus earlier rows for same ticker only",
    }
    canonical = json.dumps(descriptor, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    descriptor["feature_schema_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return descriptor


def _require_columns(frame: pd.DataFrame, id_col: str, date_col: str, features: Sequence[str]) -> None:
    required = [id_col, date_col, *features]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")
    if frame[[id_col, date_col]].isna().any().any():
        raise ValueError("identifier and date columns cannot contain nulls")
    if frame.duplicated([id_col, date_col]).any():
        raise ValueError("input must have unique (numerai_ticker, date) keys")


def _rolling_features(
    values: pd.Series,
    dates: pd.Series,
    short_window: int,
    long_window: int,
    min_periods: int,
) -> pd.DataFrame:
    """Compute calendar-week windows while retaining observation-count gates."""
    numeric = pd.to_numeric(values, errors="coerce").astype("float64")
    array = numeric.to_numpy(dtype="float64")
    date_days = dates.array.asi8 // _DAY_NS
    short_span_days = (short_window - 1) * _DAYS_PER_WEEK
    long_span_days = (long_window - 1) * _DAYS_PER_WEEK
    short_min_periods = min(short_window, min_periods)
    finite_indices = np.flatnonzero(np.isfinite(array))
    first_finite_day = int(date_days[finite_indices[0]]) if len(finite_indices) else None
    rank = np.full(len(array), np.nan, dtype="float64")
    mean_delta = np.full(len(array), np.nan, dtype="float64")
    distance = np.full(len(numeric), np.nan, dtype="float64")
    staleness = np.full(len(array), np.nan, dtype="float64")
    last_change_day: int | None = None
    previous_day: int | None = None
    previous: float | None = None
    for index, current in enumerate(array):
        current_day = int(date_days[index])
        if not np.isfinite(current):
            previous = None
            previous_day = None
            last_change_day = None
            continue
        if previous is None or previous_day is None or current_day - previous_day > 7 or current != previous:
            last_change_day = current_day
        staleness[index] = (current_day - int(last_change_day)) // _DAYS_PER_WEEK
        previous = current
        previous_day = current_day

        short_start = int(np.searchsorted(date_days, current_day - short_span_days, side="left"))
        long_start = int(np.searchsorted(date_days, current_day - long_span_days, side="left"))
        short_values = array[short_start : index + 1]
        long_values = array[long_start : index + 1]
        short_values = short_values[np.isfinite(short_values)]
        long_values = long_values[np.isfinite(long_values)]
        if first_finite_day is None or current_day - first_finite_day < long_span_days or len(long_values) < min_periods:
            continue

        lower = np.count_nonzero(long_values < current)
        ties = np.count_nonzero(long_values == current)
        rank[index] = (lower + 0.5 * ties) / len(long_values)
        latest_high = np.flatnonzero(np.isfinite(array[long_start : index + 1]) & (array[long_start : index + 1] == np.max(long_values)))
        if len(latest_high):
            high_index = long_start + int(latest_high[-1])
            distance[index] = (current_day - date_days[high_index]) // _DAYS_PER_WEEK
        if (
            current_day - first_finite_day >= short_span_days
            and len(short_values) >= short_min_periods
        ):
            mean_delta[index] = float(short_values.mean() - long_values.mean())
    return pd.DataFrame(
        {
            "hist_rank_52w": rank,
            "mean_delta_13_52w": mean_delta,
            "weeks_since_high_52w": distance,
            "staleness_w": staleness,
        },
        index=values.index,
    )


def transform_history(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    id_col: str = DEFAULT_ID,
    date_col: str = DEFAULT_DATE,
    short_window: int = 13,
    long_window: int = 52,
    min_periods: int | None = None,
    backend: str = "auto",
) -> pd.DataFrame:
    """Append four strictly trailing transforms for each base feature."""
    features = list(feature_cols)
    if not features:
        raise ValueError("feature_cols must be nonempty")
    if len(set(features)) != len(features):
        raise ValueError("feature_cols must be unique")
    if short_window < 1 or long_window < short_window:
        raise ValueError("require 1 <= short_window <= long_window")
    if min_periods is None:
        min_periods = long_window
    if not 1 <= min_periods <= long_window:
        raise ValueError("min_periods must be between 1 and long_window")
    if backend not in {"auto", "reference", "binned_numba"}:
        raise ValueError("backend must be one of: auto, reference, binned_numba")
    _require_columns(frame, id_col, date_col, features)
    result = frame.copy()
    result[date_col] = pd.to_datetime(result[date_col], format="mixed", errors="raise", utc=True)
    result = result.sort_values([id_col, date_col], kind="mergesort").reset_index(drop=True)
    starts, ends = _group_bounds(result[id_col])
    date_days = result[date_col].array.asi8 // _DAY_NS
    new_columns: dict[str, pd.Series] = {}
    for feature in features:
        output_names = [
            f"{feature}__hist_rank_52w",
            f"{feature}__mean_delta_13_52w",
            f"{feature}__weeks_since_high_52w",
            f"{feature}__staleness_w",
        ]
        for name in output_names:
            if name in result.columns:
                raise ValueError(f"output column already exists: {name}")
        binned = _is_unity_binned(result[feature])
        if backend == "binned_numba" and not binned:
            raise ValueError(
                f"backend='binned_numba' requires complete integral 0-4 values: {feature}"
            )
        use_fast = backend == "binned_numba" or (backend == "auto" and binned)
        if use_fast:
            try:
                values_array = _binned_numba_transform(
                    pd.to_numeric(result[feature], errors="coerce").to_numpy(dtype="float64"),
                    date_days,
                    starts,
                    ends,
                    short_window,
                    long_window,
                    min_periods,
                )
                values = pd.DataFrame(
                    values_array,
                    columns=["hist_rank_52w", "mean_delta_13_52w", "weeks_since_high_52w", "staleness_w"],
                )
            except RuntimeError:
                if backend == "binned_numba":
                    raise
                use_fast = False
        if not use_fast:
            transformed = []
            for _, group in result.groupby(id_col, sort=False, dropna=False):
                transformed.append(
                    _rolling_features(
                        group[feature], group[date_col], short_window, long_window, min_periods
                    )
                )
            values = pd.concat(transformed).sort_index()
        for source_name, output_name in zip(
            ("hist_rank_52w", "mean_delta_13_52w", "weeks_since_high_52w", "staleness_w"),
            output_names,
        ):
            new_columns[output_name] = values[source_name].to_numpy()
    for name, values in new_columns.items():
        result[name] = values
    return result


def write_features(
    input_path: str | Path,
    output_path: str | Path,
    feature_cols: Sequence[str],
    *,
    id_col: str = DEFAULT_ID,
    date_col: str = DEFAULT_DATE,
    short_window: int = 13,
    long_window: int = 52,
    min_periods: int | None = None,
    dataset_version: str = "v6.0",
    backend: str = "auto",
    overwrite: bool = False,
) -> dict:
    input_path, output_path = Path(input_path), Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing output: {output_path}")
    frame = pd.read_parquet(input_path)
    transformed = transform_history(
        frame,
        feature_cols,
        id_col=id_col,
        date_col=date_col,
        short_window=short_window,
        long_window=long_window,
        min_periods=min_periods,
        backend=backend,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    transformed.to_parquet(output_path, index=False)
    schema = _feature_schema_manifest(
        feature_cols,
        dataset_version=dataset_version,
        id_col=id_col,
        date_col=date_col,
        short_window=short_window,
        long_window=long_window,
        min_periods=min_periods if min_periods is not None else long_window,
    )
    manifest = {
        "version": VERSION,
        "dataset_version": dataset_version,
        **schema,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"path": str(input_path), "sha256": sha256_file(input_path)},
        "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
        "rows": int(len(transformed)),
        "base_features": list(feature_cols),
        "generated_features": int(len(feature_cols) * 4),
        "id_col": id_col,
        "date_col": date_col,
        "short_window_weeks": short_window,
        "long_window_weeks": long_window,
        "window_rule": "current weekly era plus previous N-1 weeks; observed rows selected by UTC date",
        "min_periods": min_periods if min_periods is not None else long_window,
        "backend": backend,
        "point_in_time_rule": "current row plus earlier rows for same ticker only",
    }
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def write_feature_chunks(
    input_path: str | Path,
    output_dir: str | Path,
    feature_cols: Sequence[str],
    *,
    keep_columns: Sequence[str] | None = None,
    chunk_size: int = 16,
    id_col: str = DEFAULT_ID,
    date_col: str = DEFAULT_DATE,
    short_window: int = 13,
    long_window: int = 52,
    min_periods: int | None = None,
    dataset_version: str = "v6.0",
    backend: str = "auto",
    overwrite: bool = False,
) -> dict:
    """Write column-partitioned feature chunks without materializing all output.

    Each chunk contains the key columns, optional carry-through columns, the
    selected base features, and their four derived columns.  Reading each
    feature group independently keeps the peak memory bounded by
    ``chunk_size``; callers can join chunks on ``(numerai_ticker, date)`` or
    load only the feature family needed by an experiment.
    """
    input_path, output_dir = Path(input_path), Path(output_dir)
    features = list(feature_cols)
    if not features or len(set(features)) != len(features):
        raise ValueError("feature_cols must be nonempty and unique")
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if keep_columns is None:
        keep = [id_col, date_col]
    else:
        keep = list(dict.fromkeys(keep_columns))
        for column in (id_col, date_col):
            if column not in keep:
                keep.insert(0, column)
    if len(set(keep).intersection(features)):
        raise ValueError("keep_columns cannot overlap feature_cols")
    try:
        import pyarrow.parquet as pq

        available = set(pq.ParquetFile(input_path).schema.names)
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("pyarrow is required for chunked feature writing") from exc
    missing = sorted(set(keep + features).difference(available))
    if missing:
        raise ValueError(f"input is missing requested columns: {missing}")
    output_dir.mkdir(parents=True, exist_ok=True)
    input_hash = sha256_file(input_path)
    effective_min_periods = min_periods if min_periods is not None else long_window
    schema = _feature_schema_manifest(
        features,
        dataset_version=dataset_version,
        id_col=id_col,
        date_col=date_col,
        short_window=short_window,
        long_window=long_window,
        min_periods=effective_min_periods,
    )
    chunks = []
    for chunk_index, start in enumerate(range(0, len(features), chunk_size)):
        selected = features[start : start + chunk_size]
        output_path = output_dir / f"features-{chunk_index:04d}.parquet"
        manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
        if (output_path.exists() or manifest_path.exists()) and not overwrite:
            raise FileExistsError(f"refusing to overwrite existing chunk: {output_path}")
        frame = pd.read_parquet(input_path, columns=list(dict.fromkeys(keep + selected)))
        transformed = transform_history(
            frame,
            selected,
            id_col=id_col,
            date_col=date_col,
            short_window=short_window,
            long_window=long_window,
            min_periods=min_periods,
            backend=backend,
        )
        transformed.to_parquet(output_path, index=False)
        chunk_schema = _feature_schema_manifest(
            selected,
            dataset_version=dataset_version,
            id_col=id_col,
            date_col=date_col,
            short_window=short_window,
            long_window=long_window,
            min_periods=effective_min_periods,
        )
        chunk_manifest = {
            "version": VERSION,
            "dataset_version": dataset_version,
            **chunk_schema,
            "parent_feature_schema_hash": schema["feature_schema_hash"],
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "chunk_index": chunk_index,
            "input": {"path": str(input_path), "sha256": input_hash},
            "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
            "rows": int(len(transformed)),
            "base_features": selected,
            "generated_features": int(len(selected) * 4),
            "keep_columns": keep,
            "id_col": id_col,
            "date_col": date_col,
            "short_window_weeks": short_window,
            "long_window_weeks": long_window,
            "window_rule": "current weekly era plus previous N-1 weeks; observed rows selected by UTC date",
            "min_periods": effective_min_periods,
            "backend": backend,
            "point_in_time_rule": "current row plus earlier rows for same ticker only",
        }
        manifest_path.write_text(json.dumps(chunk_manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        chunks.append(chunk_manifest)
    manifest = {
        "version": VERSION,
        "dataset_version": dataset_version,
        **schema,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"path": str(input_path), "sha256": input_hash},
        "output_dir": str(output_dir),
        "chunk_size_features": chunk_size,
        "base_features": features,
        "generated_features": int(len(features) * 4),
        "keep_columns": keep,
        "chunks": chunks,
        "id_col": id_col,
        "date_col": date_col,
        "short_window_weeks": short_window,
        "long_window_weeks": long_window,
        "window_rule": "current weekly era plus previous N-1 weeks; observed rows selected by UTC date",
        "min_periods": effective_min_periods,
        "backend": backend,
        "join_key": [id_col, date_col],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _dataframe_sha256(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    descriptor = json.dumps(
        {"columns": list(frame.columns), "dtypes": [str(dtype) for dtype in frame.dtypes]},
        sort_keys=True,
        separators=(",", ":"),
    )
    digest.update(descriptor.encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64).tobytes())
    return digest.hexdigest()


def _date_filter_value(value: pd.Timestamp, arrow_type) -> object:
    import pyarrow as pa

    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return value.strftime("%Y-%m-%d")
    if pa.types.is_date(arrow_type):
        return value.date()
    if pa.types.is_timestamp(arrow_type):
        bound = value if arrow_type.tz else value.tz_localize(None)
        return bound.to_pydatetime()
    raise TypeError(f"unsupported parquet date type: {arrow_type}")


def _update_staleness_for_block(
    frame: pd.DataFrame,
    feature: str,
    state: dict[object, tuple[float, int, int]],
    *,
    id_col: str,
    date_col: str,
) -> None:
    """Apply exact staleness values using the last emitted row as carry state."""
    output_col = f"{feature}__staleness_w"
    if frame.empty:
        return

    numeric = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=np.float64)
    days = pd.to_datetime(frame[date_col], utc=True).array.asi8 // _DAY_NS
    grouped = frame.groupby(id_col, sort=False, dropna=False)
    previous_values = grouped[feature].shift().to_numpy(dtype=np.float64)
    previous_days = (
        pd.Series(days, index=frame.index)
        .groupby(frame[id_col], sort=False, dropna=False)
        .shift()
        .to_numpy(dtype=np.float64)
    )
    first_rows = grouped.cumcount().to_numpy() == 0
    identifiers = frame[id_col]
    seed_values = identifiers.map({key: value[0] for key, value in state.items()}).to_numpy(dtype=np.float64)
    seed_days = identifiers.map({key: value[1] for key, value in state.items()}).to_numpy(dtype=np.float64)
    seed_changes = identifiers.map({key: value[2] for key, value in state.items()}).to_numpy(dtype=np.float64)
    previous_values[first_rows] = seed_values[first_rows]
    previous_days[first_rows] = seed_days[first_rows]

    finite = np.isfinite(numeric)
    changed = finite & (
        ~np.isfinite(previous_values)
        | ~np.isfinite(previous_days)
        | ((days - np.where(np.isfinite(previous_days), previous_days, days)) > 7)
        | (numeric != previous_values)
    )
    sentinel = np.iinfo(np.int64).min
    markers = np.full(len(frame), sentinel, dtype=np.int64)
    markers[changed] = days[changed]
    seeded_unchanged = first_rows & finite & ~changed & np.isfinite(seed_changes)
    markers[seeded_unchanged] = seed_changes[seeded_unchanged].astype(np.int64)
    last_changes = (
        pd.Series(markers, index=frame.index)
        .groupby(frame[id_col], sort=False, dropna=False)
        .cummax()
        .to_numpy(dtype=np.int64)
    )
    staleness = np.full(len(frame), np.nan, dtype=np.float64)
    valid_change = finite & (last_changes != sentinel)
    staleness[valid_change] = (days[valid_change] - last_changes[valid_change]) // _DAYS_PER_WEEK
    frame[output_col] = staleness

    last_rows = grouped.tail(1)
    for index in last_rows.index:
        ticker = frame.at[index, id_col]
        if finite[index] and last_changes[index] != sentinel:
            state[ticker] = (float(numeric[index]), int(days[index]), int(last_changes[index]))
        else:
            state.pop(ticker, None)


def write_temporal_feature_chunks(
    input_path: str | Path,
    output_dir: str | Path,
    feature_cols: Sequence[str],
    *,
    keep_columns: Sequence[str] | None = None,
    chunk_size_features: int = 16,
    dates_per_chunk: int = 52,
    id_col: str = DEFAULT_ID,
    date_col: str = DEFAULT_DATE,
    short_window: int = 13,
    long_window: int = 52,
    min_periods: int | None = None,
    dataset_version: str = "v6.0",
    backend: str = "auto",
    date_start: str | None = None,
    date_end: str | None = None,
    overwrite: bool = False,
) -> dict:
    """Write causal feature tiles with bounded temporal and feature windows.

    Each tile reads at most the requested output eras plus the trailing
    long-window prehistory. Staleness is carried between emitted date blocks,
    so the warmup boundary cannot reset a ticker's longer-lived state.
    """
    input_path, output_dir = Path(input_path), Path(output_dir)
    features = list(feature_cols)
    if not features or len(set(features)) != len(features):
        raise ValueError("feature_cols must be nonempty and unique")
    if not isinstance(chunk_size_features, int) or chunk_size_features < 1:
        raise ValueError("chunk_size_features must be a positive integer")
    if not isinstance(dates_per_chunk, int) or dates_per_chunk < 1:
        raise ValueError("dates_per_chunk must be a positive integer")
    if long_window < 1 or short_window < 1 or short_window > long_window:
        raise ValueError("require 1 <= short_window <= long_window")
    if min_periods is None:
        min_periods = long_window
    if not 1 <= min_periods <= long_window:
        raise ValueError("min_periods must be between 1 and long_window")
    if backend not in {"auto", "reference", "binned_numba"}:
        raise ValueError("backend must be one of: auto, reference, binned_numba")

    if keep_columns is None:
        keep = [id_col, date_col]
    else:
        keep = list(dict.fromkeys(keep_columns))
        for column in (id_col, date_col):
            if column not in keep:
                keep.insert(0, column)
    if set(keep).intersection(features):
        raise ValueError("keep_columns cannot overlap feature_cols")

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("pyarrow is required for temporal feature writing") from exc

    parquet = pq.ParquetFile(input_path)
    available = set(parquet.schema.names)
    missing = sorted(set(keep + features).difference(available))
    if missing:
        raise ValueError(f"input is missing requested columns: {missing}")
    date_type = parquet.schema_arrow.field(date_col).type
    raw_dates = pq.read_table(input_path, columns=[date_col]).column(date_col).unique().to_pylist()
    if not raw_dates or any(value is None for value in raw_dates):
        raise ValueError("date column must contain at least one non-null value")
    all_dates = pd.DatetimeIndex(pd.to_datetime(raw_dates, utc=True, errors="raise")).normalize()
    all_dates = all_dates.unique().sort_values()
    emit_start = all_dates[0]
    emit_end = all_dates[-1]
    if date_start is not None:
        parsed_start = pd.Timestamp(date_start)
        emit_start = parsed_start.tz_localize("UTC") if parsed_start.tzinfo is None else parsed_start.tz_convert("UTC")
        emit_start = emit_start.normalize()
    if date_end is not None:
        parsed_end = pd.Timestamp(date_end)
        emit_end = parsed_end.tz_localize("UTC") if parsed_end.tzinfo is None else parsed_end.tz_convert("UTC")
        emit_end = emit_end.normalize()
    if emit_start > emit_end:
        raise ValueError("date_start must be on or before date_end")
    emit_dates = all_dates[(all_dates >= emit_start) & (all_dates <= emit_end)]
    process_dates = all_dates[all_dates <= emit_end]
    if len(emit_dates) == 0:
        raise ValueError("date range selects no input rows")

    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"refusing to write into non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    input_hash = sha256_file(input_path)
    schema = _feature_schema_manifest(
        features,
        dataset_version=dataset_version,
        id_col=id_col,
        date_col=date_col,
        short_window=short_window,
        long_window=long_window,
        min_periods=min_periods,
    )
    all_chunks: list[dict[str, object]] = []
    expected_rows_per_feature_block: list[int] = []
    target_start_bound = emit_dates[0]
    target_end_bound = emit_dates[-1]
    target_end_exclusive = target_end_bound + pd.Timedelta(days=1)
    output_date_block_count = 0

    for feature_block_index, feature_start in enumerate(range(0, len(features), chunk_size_features)):
        selected = features[feature_start : feature_start + chunk_size_features]
        feature_dir = output_dir / f"features-{feature_block_index:04d}"
        feature_dir.mkdir(parents=True, exist_ok=True)
        staleness_states: dict[str, dict[object, tuple[float, int, int]]] = {
            feature: {} for feature in selected
        }
        block_expected_rows = 0

        for date_block_index, date_offset in enumerate(range(0, len(process_dates), dates_per_chunk)):
            block_dates = process_dates[date_offset : date_offset + dates_per_chunk]
            block_start = block_dates[0]
            block_end = block_dates[-1]
            block_end_exclusive = block_end + pd.Timedelta(days=1)
            warmup_start = block_start - pd.Timedelta(days=(long_window - 1) * _DAYS_PER_WEEK)
            frame = pd.read_parquet(
                input_path,
                engine="pyarrow",
                columns=list(dict.fromkeys(keep + selected)),
                filters=[
                    (date_col, ">=", _date_filter_value(warmup_start, date_type)),
                    (date_col, "<", _date_filter_value(block_end_exclusive, date_type)),
                ],
            )
            if frame.empty:
                raise ValueError(f"empty input window for {block_start.date()} to {block_end.date()}")
            input_window_hash = _dataframe_sha256(frame)
            transformed = transform_history(
                frame,
                selected,
                id_col=id_col,
                date_col=date_col,
                short_window=short_window,
                long_window=long_window,
                min_periods=min_periods,
                backend=backend,
            )
            transformed_dates = pd.to_datetime(transformed[date_col], utc=True)
            process_mask = (transformed_dates >= block_start) & (transformed_dates < block_end_exclusive)
            emit_mask = (
                process_mask
                & (transformed_dates >= target_start_bound)
                & (transformed_dates < target_end_exclusive)
            )
            expected_rows = int(emit_mask.sum())
            block_expected_rows += expected_rows
            for feature in selected:
                if date_block_index == 0:
                    # The first tile also consumes its warmup rows so the
                    # carry state reflects the complete prefix before the
                    # first emitted date.
                    _update_staleness_for_block(
                        transformed,
                        feature,
                        staleness_states[feature],
                        id_col=id_col,
                        date_col=date_col,
                    )
                else:
                    state_frame = transformed.loc[process_mask].reset_index(drop=True)
                    _update_staleness_for_block(
                        state_frame,
                        feature,
                        staleness_states[feature],
                        id_col=id_col,
                        date_col=date_col,
                    )
                    transformed.loc[process_mask, f"{feature}__staleness_w"] = state_frame[
                        f"{feature}__staleness_w"
                    ].to_numpy()

            tile = transformed.loc[emit_mask].reset_index(drop=True)
            if tile.empty:
                del transformed, frame
                gc.collect()
                continue

            tile_path = feature_dir / f"dates-{date_block_index:04d}.parquet"
            tile_manifest_path = tile_path.with_suffix(tile_path.suffix + ".manifest.json")
            if (tile_path.exists() or tile_manifest_path.exists()) and not overwrite:
                raise FileExistsError(f"refusing to overwrite existing tile: {tile_path}")
            tile.to_parquet(tile_path, index=False)
            generated_columns = [f"{feature}__{transform}" for feature in selected for transform in schema["transforms"]]
            tile_manifest = {
                "version": VERSION,
                "dataset_version": dataset_version,
                "feature_contract_version": FEATURE_CONTRACT_VERSION,
                "feature_schema_hash": schema["feature_schema_hash"],
                "parent_feature_schema_hash": schema["feature_schema_hash"],
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "feature_block_index": feature_block_index,
                "date_block_index": date_block_index,
                "input": {
                    "path": str(input_path),
                    "sha256": input_hash,
                    "window_sha256": input_window_hash,
                    "window_start": warmup_start.date().isoformat(),
                    "window_end_exclusive": block_end_exclusive.date().isoformat(),
                    "window_rows": int(len(frame)),
                },
                "output": {
                    "path": str(tile_path),
                    "sha256": sha256_file(tile_path),
                    "rows": int(len(tile)),
                },
                "target_date_start": block_start.date().isoformat(),
                "target_date_end": block_end.date().isoformat(),
                "expected_target_rows": expected_rows,
                "base_features": selected,
                "generated_feature_columns": generated_columns,
                "keep_columns": keep,
                "id_col": id_col,
                "date_col": date_col,
                "short_window_weeks": short_window,
                "long_window_weeks": long_window,
                "window_rule": schema["window_rule"],
                "min_periods": min_periods,
                "missing_policy": schema["missing_policy"],
                "backend": backend,
                "point_in_time_rule": schema["point_in_time_rule"],
                "staleness_state_carried_between_date_blocks": True,
                "output_finite_fraction": {
                    column: float(tile[column].notna().mean()) for column in generated_columns
                },
            }
            tile_manifest_path.write_text(
                json.dumps(tile_manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            all_chunks.append(tile_manifest)
            if feature_block_index == 0:
                output_date_block_count += 1
            del transformed, frame, tile
            gc.collect()

        expected_rows_per_feature_block.append(block_expected_rows)

    manifest = {
        "version": VERSION,
        "dataset_version": dataset_version,
        **schema,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"path": str(input_path), "sha256": input_hash},
        "output_dir": str(output_dir),
        "chunk_size_features": chunk_size_features,
        "dates_per_chunk": dates_per_chunk,
        "date_range": {
            "start": target_start_bound.date().isoformat(),
            "end": target_end_bound.date().isoformat(),
            "distinct_dates": int(len(emit_dates)),
            "state_replay_start": all_dates[0].date().isoformat(),
        },
        "base_features": features,
        "generated_features": int(len(features) * len(schema["transforms"])),
        "keep_columns": keep,
        "feature_block_count": len(range(0, len(features), chunk_size_features)),
        "date_block_count": output_date_block_count,
        "expected_rows_per_feature_block": expected_rows_per_feature_block,
        "chunks": all_chunks,
        "id_col": id_col,
        "date_col": date_col,
        "short_window_weeks": short_window,
        "long_window_weeks": long_window,
        "window_rule": schema["window_rule"],
        "min_periods": min_periods,
        "backend": backend,
        "join_key": [id_col, date_col],
        "output_layout": "features-<block>/dates-<block>.parquet; each tile has a sidecar manifest",
        "predictive_value_claim": "none; engineering output only",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _feature_columns_from_manifest(path: Path, feature_set: str) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload.get("feature_sets", {}).get(feature_set)
    if not values:
        raise ValueError(f"feature set {feature_set!r} not found in {path}")
    return [str(value) for value in values if str(value) != "feature_country"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--chunks-dir", type=Path, default=None)
    parser.add_argument(
        "--temporal-chunks-dir",
        type=Path,
        default=None,
        help="bounded date tiles with trailing warmup and carried staleness state",
    )
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--dates-per-chunk", type=int, default=52)
    parser.add_argument("--keep-column", action="append", default=[])
    parser.add_argument("--features", type=Path, default=None, help="JSON feature manifest")
    parser.add_argument("--feature", action="append", dest="feature_cols", default=[])
    parser.add_argument("--feature-set", default="medium")
    parser.add_argument("--id-col", default=DEFAULT_ID)
    parser.add_argument("--date-col", default=DEFAULT_DATE)
    parser.add_argument("--short-window", type=int, default=13)
    parser.add_argument("--long-window", type=int, default=52)
    parser.add_argument("--min-periods", type=int, default=None)
    parser.add_argument("--date-start", default=None, help="first date to emit in temporal mode")
    parser.add_argument("--date-end", default=None, help="last date to emit in temporal mode")
    parser.add_argument("--dataset-version", default="v6.0")
    parser.add_argument(
        "--backend",
        choices=["auto", "reference", "binned_numba"],
        default="auto",
        help="auto uses the optional binned accelerator only for complete 0-4 Unity columns",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    selected_outputs = [bool(args.output), bool(args.chunks_dir), bool(args.temporal_chunks_dir)]
    if sum(selected_outputs) != 1:
        raise SystemExit("provide exactly one of --output, --chunks-dir, or --temporal-chunks-dir")
    features = list(args.feature_cols)
    if args.features:
        features = _feature_columns_from_manifest(args.features, args.feature_set)
    if not features:
        raise SystemExit("provide --feature at least once or --features + --feature-set")
    if args.temporal_chunks_dir:
        manifest = write_temporal_feature_chunks(
            args.input,
            args.temporal_chunks_dir,
            features,
            keep_columns=args.keep_column or None,
            chunk_size_features=args.chunk_size,
            dates_per_chunk=args.dates_per_chunk,
            id_col=args.id_col,
            date_col=args.date_col,
            short_window=args.short_window,
            long_window=args.long_window,
            min_periods=args.min_periods,
            dataset_version=args.dataset_version,
            backend=args.backend,
            date_start=args.date_start,
            date_end=args.date_end,
            overwrite=args.overwrite,
        )
    elif args.chunks_dir:
        manifest = write_feature_chunks(
            args.input,
            args.chunks_dir,
            features,
            keep_columns=args.keep_column or None,
            chunk_size=args.chunk_size,
            id_col=args.id_col,
            date_col=args.date_col,
            short_window=args.short_window,
            long_window=args.long_window,
            min_periods=args.min_periods,
            dataset_version=args.dataset_version,
            backend=args.backend,
            overwrite=args.overwrite,
        )
    else:
        manifest = write_features(
            args.input,
            args.output,
            features,
            id_col=args.id_col,
            date_col=args.date_col,
            short_window=args.short_window,
            long_window=args.long_window,
            min_periods=args.min_periods,
            dataset_version=args.dataset_version,
            backend=args.backend,
            overwrite=args.overwrite,
        )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
