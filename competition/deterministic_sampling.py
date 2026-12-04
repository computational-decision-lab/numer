"""Label-independent, row-order-independent sampling of dated security keys."""

from __future__ import annotations

import hashlib
import json
from numbers import Integral

import pandas as pd


HASH_SAMPLING_VERSION = "sha256-date-id-v1"
DEFAULT_SAMPLING_SEED = 1337


def normalize_sampling_dates(values: pd.Series) -> pd.Series:
    """Return ISO calendar dates, refusing nulls, times and timezone conversion."""
    if values.isna().any():
        raise ValueError("sampling dates must be non-null")
    parsed = pd.to_datetime(values, errors="raise")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        raise ValueError("sampling dates must be timezone-naive calendar dates")
    if parsed.isna().any() or not parsed.eq(parsed.dt.normalize()).all():
        raise ValueError("sampling dates must be non-null calendar dates without times")
    return parsed.dt.strftime("%Y-%m-%d")


def select_per_date_hash_keys(
    keys: pd.DataFrame,
    rows_per_date: int,
    seed: int = DEFAULT_SAMPLING_SEED,
) -> pd.DataFrame:
    """Select min(k, n) IDs per date in stable (date, SHA256, ID) order.

    Only ``id`` and ``date`` are read. The digest is SHA256 of UTF-8 compact
    JSON ``["sha256-date-id-v1", integer_seed, string_id]`` with
    ``ensure_ascii=True``. ID breaks hypothetical digest ties. Small groups
    retain every row; labels and input row/index order cannot affect selection.
    """
    if isinstance(rows_per_date, bool) or not isinstance(rows_per_date, Integral) or rows_per_date <= 0:
        raise ValueError("rows_per_date must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("sampling seed must be an integer")
    if not keys.columns.is_unique or not {"id", "date"}.issubset(keys.columns):
        raise ValueError("sampling requires unique id and date columns")
    selected = keys.loc[:, ["id", "date"]].reset_index(drop=True).copy()
    if selected.empty:
        raise ValueError("sampling requires nonempty keys")
    identifiers = selected["id"]
    if identifiers.isna().any() or not identifiers.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("sampling IDs must be non-null, nonempty strings")
    if identifiers.duplicated().any():
        raise ValueError("sampling IDs must be unique")
    selected["date"] = normalize_sampling_dates(selected["date"])
    selected["sampling_hash"] = [
        hashlib.sha256(
            json.dumps([HASH_SAMPLING_VERSION, int(seed), identifier], separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        for identifier in identifiers
    ]
    return (
        selected.sort_values(["date", "sampling_hash", "id"], kind="stable")
        .groupby("date", sort=False, group_keys=False)
        .head(int(rows_per_date))
        .reset_index(drop=True)
    )


def selected_ids_sha256(selected_keys: pd.DataFrame) -> str:
    """Hash the ordered ID list returned by ``select_per_date_hash_keys``."""
    encoded = json.dumps(selected_keys["id"].tolist(), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
