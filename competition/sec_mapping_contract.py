"""Strict, opt-in SEC historical identity intervals; no inferred backfilling.

The contract validates retained evidence and intervals, not the semantic truth
of a human-reviewed security linkage. Existing legacy mapping code is retained.
"""
from __future__ import annotations

import hashlib
from numbers import Number
from pathlib import Path
import re

import numpy as np
import pandas as pd

VERSION = "sec-historical-mapping-contract-v1"
COLUMNS = ["mapping_id", "numerai_ticker", "cik", "valid_from", "valid_to",
           "public_at", "source_path", "source_sha256"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dates(values, name):
    if values.map(lambda value: isinstance(value, Number)).any():
        raise ValueError(f"{name} numeric timestamps require explicit unit conversion")
    result = pd.to_datetime(values, format="mixed", errors="raise", utc=True)
    if result.isna().any():
        raise ValueError(f"{name} must have explicit timestamps")
    return result


def _text(values, name):
    if values.isna().any() or not values.map(lambda x: isinstance(x, str) and bool(x) and x.strip() == x).all():
        raise ValueError(f"{name} must be nonempty exact strings")


def validate_mapping(records: pd.DataFrame, *, evidence_root: Path) -> pd.DataFrame:
    """Verify explicit [valid_from, valid_to) intervals and local evidence bytes.

    No open-ended bounds, single-CIK interval union, ticker normalization, or
    inferred change dates. Separate share classes may map to the same CIK.
    """
    if not isinstance(records, pd.DataFrame) or set(COLUMNS).difference(records.columns):
        raise ValueError("mapping requires explicit interval and evidence columns")
    result = records[COLUMNS].copy()
    if result.empty:
        return result
    for name in ("mapping_id", "numerai_ticker", "cik", "source_path", "source_sha256"):
        _text(result[name], name)
    if result.mapping_id.duplicated().any():
        raise ValueError("duplicate mapping_id")
    if not result.cik.map(lambda x: bool(re.fullmatch(r"\d{1,10}", x)) and int(x) > 0).all():
        raise ValueError("CIK must be a positive 1-10 digit string")
    result["cik"] = result.cik.str.zfill(10)
    for name in ("valid_from", "valid_to", "public_at"):
        result[name] = _dates(result[name], name)
    if (result.valid_from >= result.valid_to).any():
        raise ValueError("mapping intervals must be nonempty and half-open")
    if not result.source_sha256.map(lambda x: bool(re.fullmatch(r"[0-9a-f]{64}", x))).all():
        raise ValueError("invalid evidence SHA-256")
    result = result.sort_values(["numerai_ticker", "valid_from", "valid_to"], kind="stable").reset_index(drop=True)
    for _, group in result.groupby("numerai_ticker", sort=False):
        if len(group) > 1 and (group.valid_from.iloc[1:].reset_index(drop=True)
                              < group.valid_to.iloc[:-1].cummax().reset_index(drop=True)).any():
            raise ValueError("overlapping historical mapping intervals")
    verified = {}
    for path_text, expected in zip(result.source_path, result.source_sha256):
        source = Path(path_text)
        source = source if source.is_absolute() else evidence_root / source
        source = source.resolve()
        if source not in verified:
            if not source.is_file(): raise ValueError("mapping evidence file is absent")
            verified[source] = sha256(source)
        if verified[source] != expected: raise ValueError("mapping evidence hash mismatch")
    return result


def apply_mapping(observations: pd.DataFrame, records: pd.DataFrame, *, evidence_root: Path) -> pd.DataFrame:
    """Preserve every observation; only attach a public, in-interval CIK.

    This is intentionally conservative: later mapping evidence cannot silently
    backdate availability. Source public time is distinct from collection time.
    """
    if not isinstance(observations, pd.DataFrame) or observations.empty:
        raise ValueError("nonempty observations required")
    if not {"numerai_ticker", "date"}.issubset(observations):
        raise ValueError("ticker/date support required")
    derived = {"cik", "mapping_id", "mapping_status", "mapping_public_at", "mapping_source_sha256"}
    if derived.intersection(observations):
        raise ValueError("refusing to overwrite preexisting identity fields")
    result = observations.copy()
    _text(result.numerai_ticker, "numerai_ticker")
    date = _dates(result.date, "date")
    if not date.equals(date.dt.normalize()):
        raise ValueError("observation date must be a UTC midnight daily key")
    timestamp = (_dates(result.prediction_timestamp, "prediction_timestamp")
                 if "prediction_timestamp" in result else date.dt.normalize())
    if not timestamp.dt.normalize().equals(date.dt.normalize()):
        raise ValueError("prediction timestamp date differs from support date")
    key = pd.DataFrame({"ticker": result.numerai_ticker.to_numpy(), "date": date.to_numpy()})
    if key.duplicated().any(): raise ValueError("duplicate observation keys")
    mapping = validate_mapping(records, evidence_root=evidence_root)
    count = len(result)
    cik, ids, statuses, hashes = [[None] * count for _ in range(4)]
    public = [pd.NaT] * count
    statuses[:] = ["unmapped_no_evidence"] * count
    if not mapping.empty:
        groups = {ticker: g.reset_index(drop=True) for ticker, g in mapping.groupby("numerai_ticker", sort=False)}
        for ticker, positions in result.reset_index(drop=True).groupby("numerai_ticker", sort=False).indices.items():
            if ticker not in groups: continue
            group = groups[ticker]
            starts = group.valid_from.astype("int64").to_numpy()
            ends = group.valid_to.astype("int64").to_numpy()
            visible = group.public_at.astype("int64").to_numpy()
            times = timestamp.iloc[positions].astype("int64").to_numpy()
            indexes = np.searchsorted(starts, times, side="right") - 1
            for pos, time, index in zip(positions, times, indexes):
                statuses[pos] = "unmapped_outside_interval"
                if index < 0 or time >= ends[index]: continue
                statuses[pos] = "unmapped_not_yet_public"
                if visible[index] >= time: continue
                row = group.iloc[index]
                cik[pos], ids[pos], hashes[pos], public[pos] = row.cik, row.mapping_id, row.source_sha256, row.public_at
                statuses[pos] = "verified_historical"
    result["cik"] = pd.array(cik, dtype="string")
    result["mapping_id"] = pd.array(ids, dtype="string")
    result["mapping_status"] = statuses
    result["mapping_public_at"] = pd.to_datetime(public, utc=True)
    result["mapping_source_sha256"] = pd.array(hashes, dtype="string")
    return result
