"""Opt-in, accession-backed quarterly revenue YoY with a restricted PIT contract.

This module does not replace ``pit_features.build_features`` or accept raw
CompanyFacts as historical version evidence. Callers must supply observations
with a separately verified historical mapping and facts extracted/verified from
the referenced accession payload. Payload existence/hash are checked here;
``version_verified`` attests the separate extraction audit, not a conclusion
inferred from a matching file hash. SEC CompanyFacts ``fy``/``fp`` are not used.

Only standalone 77--105 day quarters on an unchanged verified fiscal calendar
are eligible. Both period endpoints must be 350--378 days apart, with duration
difference <= 7 days. This deliberately excludes unverified fiscal changes and
annual/YTD-derived Q4 values; it is not a universal fiscal-calendar resolver.
There is no network I/O, model fitting, label reading, or production integration.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VERSION = "sec-quarterly-revenue-yoy-v2.0"
FEATURE = "sec_revenue_q_yoy_v2"
DELAY = pd.Timedelta(hours=24)
REVENUE_CONCEPTS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
)
FACT_COLUMNS = frozenset({
    "cik", "namespace", "concept", "unit", "value", "start", "end",
    "accession_number", "acceptance_datetime", "available_at", "source_uri",
    "document_path", "document_sha256", "version_verified", "period_basis",
    "fiscal_calendar_id", "entity_scope",
})
OBSERVATION_COLUMNS = frozenset({"id", "numerai_ticker", "date", "cik", "mapping_status"})
LINEAGE_FIELDS = (
    "accession_number", "start", "end", "acceptance_datetime", "available_at",
    "source_uri", "document_path", "document_sha256", "namespace", "concept",
    "unit", "value", "fiscal_calendar_id", "period_basis", "entity_scope",
)
OUTPUT_COLUMNS = [
    FEATURE, f"{FEATURE}_coverage", f"{FEATURE}_status", f"{FEATURE}_definition_version",
    f"{FEATURE}_available_at",
    *(f"{FEATURE}_{role}_{field}" for role in ("current", "prior") for field in LINEAGE_FIELDS),
]


def _stamp(values: pd.Series) -> pd.Series:
    # For this version, timestamps must be date/ISO strings or Timestamp objects.
    # Numeric SEC epoch serialization must first pass the collector's explicit
    # units normalization; pandas' implicit nanoseconds are not accepted here.
    if any(isinstance(v, (int, float, np.number)) and not pd.isna(v) for v in values):
        raise ValueError("normalize numeric timestamps explicitly before v2")
    return pd.to_datetime(values, utc=True, errors="coerce", format="mixed")


def _cik(value: Any) -> str | None:
    if pd.isna(value):
        return None
    value = str(value).strip()
    return value.zfill(10) if value.isdigit() and len(value) <= 10 else None


def _present(value: Any) -> bool:
    return not pd.isna(value) and bool(str(value).strip())


def _payload_status(row: pd.Series, cache: dict[str, str | None]) -> str | None:
    if not isinstance(row.version_verified, (bool, np.bool_)) or not row.version_verified:
        return "unverified_accession_version"
    for name in ("accession_number", "source_uri", "fiscal_calendar_id"):
        if not _present(row[name]):
            return "missing_" + name
    digest = str(row.document_sha256)
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return "invalid_payload_hash"
    if not _present(row.document_path):
        return "missing_payload"
    path = str(row.document_path)
    if path not in cache:
        try:
            sha = hashlib.sha256()
            with Path(path).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(chunk)
            cache[path] = sha.hexdigest()
        except (OSError, ValueError):
            cache[path] = None
    if cache[path] is None:
        return "missing_payload"
    if cache[path] != digest:
        return "payload_hash_mismatch"
    return None


def _prepare_facts(facts: pd.DataFrame) -> pd.DataFrame:
    missing = FACT_COLUMNS.difference(facts.columns)
    if missing:
        raise ValueError(f"v2 requires accession-backed fact columns: {sorted(missing)}")
    frame = facts.copy()
    frame["cik"] = frame.cik.map(_cik)
    for name in ("start", "end", "acceptance_datetime", "available_at"):
        frame[name] = _stamp(frame[name])
    if frame[["start", "end", "acceptance_datetime", "available_at", "cik"]].isna().any().any():
        raise ValueError("v2 requires valid CIK, period endpoints and exact availability timestamps")
    if not frame.start.eq(frame.start.dt.normalize()).all() or not frame.end.eq(frame.end.dt.normalize()).all():
        raise ValueError("period endpoints must be calendar dates")
    if (frame.end < frame.start).any() or (frame.acceptance_datetime < frame.end + pd.Timedelta(days=1)).any():
        raise ValueError("filing acceptance must follow a valid completed period")
    # An amendment's own acceptance is used; its comparative period must never
    # inherit the original accession's earlier availability.
    frame["available_at"] = pd.concat(
        [frame.available_at, frame.acceptance_datetime + DELAY], axis=1
    ).max(axis=1)
    frame["value"] = pd.to_numeric(frame.value, errors="coerce")
    frame["_days"] = (frame.end - frame.start).dt.days + 1
    return frame


def _latest_version(frame: pd.DataFrame) -> tuple[pd.Series | None, str | None]:
    """Fail on inconsistent payload identity before selecting a visible revision."""
    identity = ["cik", "accession_number", "namespace", "concept", "unit", "start", "end"]
    for _, group in frame.groupby(identity, dropna=False, sort=False):
        for field in ("value", "document_sha256", "acceptance_datetime", "fiscal_calendar_id", "entity_scope"):
            if group[field].nunique(dropna=False) != 1:
                return None, "conflicting_accession_fact"
    # First select the latest accepted version, independently of input order.
    # Two different accessions accepted at the same instant are ambiguous.
    latest = frame[frame.acceptance_datetime.eq(frame.acceptance_datetime.max())]
    if latest.accession_number.nunique(dropna=False) != 1:
        return None, "ambiguous_latest_accession"
    if latest[["start", "end"]].drop_duplicates().shape[0] != 1:
        return None, "ambiguous_period"
    # Duplicate extraction rows can conservatively delay availability, never
    # accelerate it. Provenance disagreement on version_verified is rejected.
    if latest.version_verified.nunique(dropna=False) != 1:
        return None, "conflicting_version_evidence"
    return latest.sort_values(["available_at", "document_path"], kind="stable").iloc[-1], None


def _lineage(output: dict[str, Any], role: str, fact: pd.Series) -> None:
    for field in LINEAGE_FIELDS:
        output[f"{FEATURE}_{role}_{field}"] = fact[field]


def _select_yoy(visible: pd.DataFrame, payload_cache: dict[str, str | None]) -> dict[str, Any]:
    out: dict[str, Any] = {FEATURE: math.nan, f"{FEATURE}_coverage": 0}

    def reject(reason: str) -> dict[str, Any]:
        out[f"{FEATURE}_status"] = reason
        return out

    if visible.empty:
        return reject("no_visible_revenue")
    # Never backtrack to an older quarter because a new quarter lacks a safe
    # denominator, a USD/consolidated fact, or a verified standalone context.
    current = visible[visible.end.eq(visible.end.max())]
    current = current[
        current.unit.eq("USD") & current.entity_scope.eq("consolidated")
        & current.period_basis.eq("standalone_quarter") & current._days.between(77, 105)
    ]
    if current.empty:
        return reject("no_standalone_quarter_at_latest_period")
    chosen_concept = next(name for name in REVENUE_CONCEPTS if current.concept.eq(name).any())
    current = current[current.concept.eq(chosen_concept)]
    if current[["start", "end", "fiscal_calendar_id"]].drop_duplicates().shape[0] != 1:
        return reject("ambiguous_current_period")
    numerator, error = _latest_version(current)
    if error:
        return reject(error)
    assert numerator is not None
    _lineage(out, "current", numerator)
    error = _payload_status(numerator, payload_cache)
    if error:
        return reject("current_" + error)
    if not np.isfinite(numerator.value):
        return reject("current_nonfinite_value")

    start_distance = (numerator.start - visible.start).dt.days
    end_distance = (numerator.end - visible.end).dt.days
    prior = visible[
        visible.namespace.eq(numerator.namespace) & visible.concept.eq(numerator.concept)
        & visible.unit.eq(numerator.unit) & visible.entity_scope.eq(numerator.entity_scope)
        & visible.fiscal_calendar_id.eq(numerator.fiscal_calendar_id)
        & visible.period_basis.eq("standalone_quarter") & visible._days.between(77, 105)
        & start_distance.between(350, 378) & end_distance.between(350, 378)
        & (visible._days - numerator._days).abs().le(7)
    ]
    if prior.empty:
        return reject("no_comparable_prior_quarter")
    if prior[["start", "end"]].drop_duplicates().shape[0] != 1:
        return reject("ambiguous_prior_period")
    denominator, error = _latest_version(prior)
    if error:
        return reject(error)
    assert denominator is not None
    _lineage(out, "prior", denominator)
    error = _payload_status(denominator, payload_cache)
    if error:
        return reject("prior_" + error)
    if not np.isfinite(denominator.value):
        return reject("prior_nonfinite_value")
    if denominator.value == 0:
        return reject("zero_prior_value")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        value = float(numerator.value / denominator.value - 1)
    if not np.isfinite(value):
        return reject("nonfinite_ratio")
    out.update({FEATURE: value, f"{FEATURE}_coverage": 1, f"{FEATURE}_status": "available"})
    out[f"{FEATURE}_available_at"] = max(numerator.available_at, denominator.available_at)
    return out


def build_quarterly_revenue_v2(observations: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    """Append one feature, coverage flag, reasons and two-sided accession lineage.

    ``observations`` must preserve original global support. Mapping status must
    be ``verified_historical``; other statuses remain present with no value.
    This function does not certify the mapping. ``facts.version_verified`` must
    come from an extraction/version audit of the actual referenced raw payload.
    ``fiscal_calendar_id`` identifies a verified stable calendar, not CompanyFacts
    ``fy``/``fp``. ``date`` must be a UTC-midnight daily key. An explicit
    ``prediction_timestamp`` must stay on that UTC day; all input availability
    cutoffs must be strictly earlier than that timestamp.
    """
    missing = OBSERVATION_COLUMNS.difference(observations.columns)
    if missing:
        raise ValueError(f"missing observation columns: {sorted(missing)}")
    if any(str(c).startswith(FEATURE) for c in observations.columns):
        raise ValueError("refusing to overwrite existing v2 feature columns")
    result = observations.copy()
    if result.id.isna().any() or result.id.duplicated().any():
        raise ValueError("observation IDs must be nonmissing and unique")
    dates = _stamp(result.date)
    if dates.isna().any() or result.numerai_ticker.isna().any():
        raise ValueError("prediction support requires valid dates and tickers")
    if not dates.eq(dates.dt.normalize()).all():
        raise ValueError("observation date must be a UTC midnight daily key")
    if pd.DataFrame({"ticker": result.numerai_ticker.to_numpy(), "date": dates.to_numpy()}).duplicated().any():
        raise ValueError("duplicate ticker/date observation keys")
    prediction = _stamp(result.prediction_timestamp) if "prediction_timestamp" in result else dates
    if prediction.isna().any():
        raise ValueError("invalid prediction timestamp")
    if not prediction.dt.normalize().eq(dates).all():
        raise ValueError("prediction timestamp date differs from support date")
    prepared = _prepare_facts(facts)
    groups = {
        str(cik): group.sort_values("available_at", kind="stable")
        for cik, group in prepared[
            prepared.namespace.eq("us-gaap") & prepared.concept.isin(REVENUE_CONCEPTS)
        ].groupby("cik", sort=False)
    }
    payload_cache: dict[str, str | None] = {}
    snapshots: dict[tuple[str, int], dict[str, Any]] = {}
    records = []
    for row, timestamp in zip(result.itertuples(index=False), prediction, strict=True):
        cik = _cik(row.cik)
        if not isinstance(row.mapping_status, str) or row.mapping_status != "verified_historical" or cik is None:
            values = {FEATURE: math.nan, f"{FEATURE}_coverage": 0, f"{FEATURE}_status": "unverified_mapping"}
        else:
            group = groups.get(cik)
            if group is None:
                values = {FEATURE: math.nan, f"{FEATURE}_coverage": 0, f"{FEATURE}_status": "no_visible_revenue"}
            else:
                stop = int(group.available_at.searchsorted(timestamp, side="left"))
                cache_key = (cik, stop)
                if cache_key not in snapshots:
                    # Prepared acceptance follows end; acceptance+24h strictly
                    # preceding prediction also proves the period has finished.
                    snapshots[cache_key] = _select_yoy(group.iloc[:stop], payload_cache)
                values = snapshots[cache_key].copy()
        values[f"{FEATURE}_definition_version"] = VERSION
        records.append(values)
    additions = pd.DataFrame(records, index=result.index, columns=OUTPUT_COLUMNS)
    additions[f"{FEATURE}_coverage"] = additions[f"{FEATURE}_coverage"].astype("uint8")
    for column in OUTPUT_COLUMNS:
        if column.endswith(("_start", "_end", "_acceptance_datetime", "_available_at")):
            additions[column] = pd.to_datetime(additions[column], utc=True)
    return pd.concat([result, additions], axis=1)
