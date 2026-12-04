"""Point-in-time SEC filing features for Numerai Signals.

The functions in this module are deliberately deterministic and do not make network
requests.  A collector can persist the returned provenance columns together with its
raw documents, then call :func:`build_features` during a historical replay.  Filing
availability is strict: a document is usable only when ``available_at < prediction``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_CONSERVATIVE_DELAY = pd.Timedelta(hours=24)
LEXICON_EXTRACTION_VERSION = "sec-lexicon-v1"

_CONCEPTS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("ProfitLoss", "NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "debt": ("LongTermDebtNoncurrent", "LongTermDebtCurrent", "DebtCurrent"),
    "shares": ("EntityCommonStockSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"),
}
_CONCEPT_TO_METRIC = {concept: metric for metric, concepts in _CONCEPTS.items() for concept in concepts}
_DURATION_METRICS = frozenset(
    {"revenue", "gross_profit", "operating_income", "net_income", "operating_cash_flow"}
)

_POSITIVE = re.compile(
    r"\b(beat|exceed(?:ed|s)?|strong|record|growth|raised|increase(?:d|s)?|optimistic|reaffirm(?:ed|s)?)\b",
    re.I,
)
_NEGATIVE = re.compile(
    r"\b(miss(?:ed|es)?|weak|loss(?:es)?|decline(?:d|s)?|decrease(?:d|s)?|lowered|withdraw(?:n|s)?|warn(?:ed|s)?|cautious|uncertain(?:ty)?)\b",
    re.I,
)
_GUIDANCE = re.compile(r"\b(guidance|guided|outlook|forecast|expects?|expectations?)\b", re.I)


def _as_frame(rows: Any) -> pd.DataFrame:
    if isinstance(rows, pd.DataFrame):
        return rows.copy()
    if rows is None:
        return pd.DataFrame()
    if isinstance(rows, Mapping):
        return pd.DataFrame([rows])
    return pd.DataFrame(list(rows))


def _first_column(frame: pd.DataFrame, names: Iterable[str]) -> pd.Series:
    for name in names:
        if name in frame:
            return frame[name]
    return pd.Series(pd.NaT, index=frame.index)


def _series_column(frame: pd.DataFrame, name: str, default: Any = pd.NaT) -> pd.Series:
    """Return a frame-aligned column even when the optional field is absent."""

    if name in frame:
        return frame[name]
    return pd.Series(default, index=frame.index)


def _utc(values: Any) -> pd.Series:
    """Parse ISO timestamps and SEC collector epoch values without unit drift.

    ``DataFrame.to_json`` commonly serializes timestamps as epoch milliseconds
    when the raw metadata is read back as JSONL.  Pandas defaults numeric input
    to nanoseconds, which would move a 2019 filing into January 1970 and make it
    visible in every historical prediction.  Parse numeric values explicitly by
    their epoch magnitude, while retaining normal ISO/date parsing for strings.
    """

    source = values.copy() if isinstance(values, pd.Series) else pd.Series(values)
    output = pd.Series(pd.NaT, index=source.index, dtype="datetime64[ns, UTC]")
    numeric = pd.to_numeric(source, errors="coerce")
    numeric_mask = numeric.notna() & source.notna()
    if numeric_mask.any():
        magnitude = float(numeric[numeric_mask].abs().median())
        if magnitude >= 1e17:
            unit = "ns"
        elif magnitude >= 1e14:
            unit = "us"
        elif magnitude >= 1e11:
            unit = "ms"
        elif magnitude >= 1e8:
            unit = "s"
        else:
            unit = "ns"
        output.loc[numeric_mask] = pd.to_datetime(
            numeric.loc[numeric_mask], unit=unit, errors="coerce", utc=True
        )
    text_mask = source.notna() & ~numeric_mask
    if text_mask.any():
        output.loc[text_mask] = pd.to_datetime(
            source.loc[text_mask], format="mixed", errors="coerce", utc=True
        )
    return output


def _cik(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit():
        return None
    return text.zfill(10)


def _accession(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def build_historical_mapping(records: Any) -> pd.DataFrame:
    """Build a conservative ticker-to-CIK map from dated evidence.

    Accepted columns are ``numerai_ticker``, ``cik`` and optional
    ``valid_from``/``valid_to`` (aliases ``era_start``/``era_end``,
    ``evidence_at`` and ``filing_date``).  A ticker with one CIK is valid.  A ticker
    with multiple CIKs is valid only when dated, non-overlapping eras prove the
    change.  Same-era conflicts are explicitly marked ``ambiguous`` and are never
    used by :func:`apply_ticker_mapping`.
    """

    frame = _as_frame(records)
    if frame.empty:
        return pd.DataFrame(
            columns=["numerai_ticker", "cik", "valid_from", "valid_to", "mapping_status"]
        )
    if "numerai_ticker" not in frame and "ticker" in frame:
        frame["numerai_ticker"] = frame["ticker"]
    if "cik" not in frame:
        frame["cik"] = np.nan
    frame["numerai_ticker"] = frame["numerai_ticker"].astype("string").str.strip().str.upper()
    frame["cik"] = frame["cik"].map(_cik)
    explicit_start = _first_column(frame, ("valid_from", "era_start"))
    has_explicit_start = explicit_start.notna()
    frame["valid_from"] = _utc(explicit_start.where(has_explicit_start, _first_column(frame, ("evidence_at", "filing_date"))))
    frame["_explicit_interval_start"] = has_explicit_start
    frame["valid_to"] = _utc(_first_column(frame, ("valid_to", "era_end")))
    frame = frame.dropna(subset=["numerai_ticker"]).reset_index(drop=True)
    output: list[dict[str, Any]] = []

    for ticker, group in frame.groupby("numerai_ticker", sort=True):
        group = group.drop_duplicates(subset=["cik", "valid_from", "valid_to"])
        candidates = group[group["cik"].notna()].copy()
        if candidates.empty:
            output.append({"numerai_ticker": ticker, "cik": None, "mapping_status": "unmapped"})
            continue
        if candidates["cik"].nunique() == 1:
            row = candidates.iloc[0].to_dict()
            evidence_only = not candidates["_explicit_interval_start"].any()
            has_open_end = candidates["valid_to"].isna().any()
            evidence_end = pd.NaT if evidence_only or has_open_end else candidates["valid_to"].max()
            row.update(
                numerai_ticker=ticker,
                cik=candidates["cik"].iloc[0],
                valid_from=candidates["valid_from"].min(),
                valid_to=evidence_end,
                mapping_status="valid",
            )
            output.append(row)
            continue

        candidates = candidates.sort_values(["valid_from", "valid_to", "cik"], na_position="first")
        starts = candidates["valid_from"].tolist()
        start_counts = candidates["valid_from"].value_counts()
        # No dates means no evidence that the different IDs belong to different eras.
        if any(pd.isna(start) for start in starts):
            for _, row in candidates.iterrows():
                item = row.to_dict()
                item.update(numerai_ticker=ticker, mapping_status="ambiguous")
                output.append(item)
            continue
        for index, (_, row) in enumerate(candidates.iterrows()):
            item = row.to_dict()
            start = row["valid_from"]
            end = row["valid_to"]
            next_start = starts[index + 1] if index + 1 < len(starts) else pd.NaT
            if pd.isna(end) and not pd.isna(next_start):
                end = next_start - pd.Timedelta(nanoseconds=1)
            item.update(numerai_ticker=ticker, valid_from=start, valid_to=end)
            overlaps_next = not pd.isna(next_start) and not pd.isna(end) and end >= next_start
            previous_end = candidates.iloc[index - 1]["valid_to"] if index > 0 else pd.NaT
            # Explicit overlapping intervals are ambiguous.  Inferred intervals are
            # non-overlapping by construction, while identical starts remain conflicts.
            overlaps_previous = index > 0 and (
                start_counts.get(start, 0) > 1 or (not pd.isna(previous_end) and previous_end >= start)
            )
            item["mapping_status"] = "ambiguous" if start_counts.get(start, 0) > 1 or overlaps_next or overlaps_previous else "valid"
            output.append(item)

    result = pd.DataFrame(output)
    if result.empty:
        return result
    result = result.drop(columns=["_explicit_interval_start"], errors="ignore")
    for column in ("valid_from", "valid_to"):
        result[column] = _utc(result[column])
    return result.sort_values(["numerai_ticker", "valid_from"], na_position="first").reset_index(drop=True)


# A descriptive alias for callers that prefer the safety property in the name.
safe_historical_mapping = build_historical_mapping


def apply_ticker_mapping(signals: Any, mapping: Any) -> pd.DataFrame:
    """Attach only unique, same-era CIK mappings to Signals rows.

    Rows with no matching valid era or with an ambiguous mapping receive a null CIK
    and ``mapping_status``.  Signal columns and row order are preserved.
    """

    result = _as_frame(signals).reset_index(drop=True)
    if result.empty:
        result["cik"] = pd.Series(dtype="string")
        result["mapping_status"] = pd.Series(dtype="string")
        return result
    if "numerai_ticker" not in result:
        raise ValueError("signals must contain numerai_ticker")
    if "date" not in result:
        raise ValueError("signals must contain date")
    maps = mapping.copy() if isinstance(mapping, pd.DataFrame) else build_historical_mapping(mapping)
    if maps.empty:
        result["cik"] = pd.NA
        result["mapping_status"] = "unmapped"
        return result
    maps["numerai_ticker"] = maps["numerai_ticker"].astype("string").str.upper()
    if "mapping_status" not in maps:
        maps = build_historical_mapping(maps)
    maps["valid_from"] = _utc(_series_column(maps, "valid_from"))
    maps["valid_to"] = _utc(_series_column(maps, "valid_to"))
    maps["cik"] = _series_column(maps, "cik").map(_cik)
    signal_dates = _utc(result["date"])
    values: list[tuple[str | None, str]] = []
    # A resolved mapping is the status emitted by the SEC evidence pipeline;
    # ``valid`` remains the canonical status produced by build_historical_mapping.
    # Accept both here so callers can pass the persisted evidence table directly.
    usable_statuses = {"valid", "resolved"}
    maps["_normalized_status"] = maps["mapping_status"].astype("string").str.lower()
    mapping_groups = {
        ticker: [
            (
                status in usable_statuses,
                valid_from,
                valid_to,
                cik,
                status,
            )
            for status, valid_from, valid_to, cik in zip(
                group["_normalized_status"],
                group["valid_from"],
                group["valid_to"],
                group["cik"],
                strict=True,
            )
        ]
        for ticker, group in maps.groupby("numerai_ticker", sort=False, dropna=False)
    }
    for ticker, date in zip(result["numerai_ticker"].astype("string").str.upper(), signal_dates, strict=True):
        ticker_maps = mapping_groups.get(ticker, [])
        candidates = [
            (cik, status)
            for usable, valid_from, valid_to, cik, status in ticker_maps
            if usable
            and (pd.isna(valid_from) or (pd.notna(date) and valid_from <= date))
            and (pd.isna(valid_to) or (pd.notna(date) and valid_to >= date))
        ]
        if len(candidates) == 1:
            values.append(candidates[0])
        elif len(candidates) > 1:
            values.append((None, "ambiguous"))
        else:
            # Preserve an explicit ambiguous/unmapped status when one exists.
            status = (
                "ambiguous"
                if any(item[4] == "ambiguous" for item in ticker_maps)
                else "unmapped"
            )
            values.append((None, status))
    result["cik"] = pd.Series([value[0] for value in values], dtype="string")
    result["mapping_status"] = [value[1] for value in values]
    return result


def add_availability_columns(
    filings: Any,
    conservative_delay: pd.Timedelta | timedelta | str = DEFAULT_CONSERVATIVE_DELAY,
    *,
    use_first_seen: bool = False,
) -> pd.DataFrame:
    """Compute conservative document availability without overwriting first_seen_at.

    ``use_first_seen`` is opt-in for live replay and must only be set when the value
    records an actual runtime observation.  Historical replay defaults to a full-day
    delay after acceptance (or filing date when acceptance is unavailable).
    """

    result = _as_frame(filings)
    if result.empty:
        result["acceptance_datetime"] = pd.Series(dtype="datetime64[ns, UTC]")
        result["first_seen_at"] = pd.Series(dtype="datetime64[ns, UTC]")
        result["conservative_available_at"] = pd.Series(dtype="datetime64[ns, UTC]")
        result["available_at"] = pd.Series(dtype="datetime64[ns, UTC]")
        return result
    delay = pd.Timedelta(conservative_delay)
    result["acceptance_datetime"] = _utc(
        _first_column(result, ("acceptance_datetime", "acceptanceDateTime", "acceptance_time"))
    )
    result["filing_date"] = _utc(_first_column(result, ("filing_date", "filingDate")))
    result["first_seen_at"] = _utc(_first_column(result, ("first_seen_at", "firstSeenAt")))
    # filingDate is date-only, so use the end of that date as the unknown
    # acceptance bound before adding the conservative dissemination delay.
    fallback = result["filing_date"].dt.normalize() + pd.Timedelta(days=1)
    acceptance = result["acceptance_datetime"].fillna(fallback)
    result["conservative_available_at"] = acceptance + delay
    result["available_at"] = result["conservative_available_at"]
    if use_first_seen:
        result.loc[result["first_seen_at"].notna(), "available_at"] = result.loc[
            result["first_seen_at"].notna(), "first_seen_at"
        ]
    return result


def filter_pit_filings(
    filings: Any,
    prediction_date: Any,
    conservative_delay: pd.Timedelta | timedelta | str = DEFAULT_CONSERVATIVE_DELAY,
    *,
    use_first_seen: bool = False,
) -> pd.DataFrame:
    """Return filings available strictly before ``prediction_date``."""

    prepared = add_availability_columns(filings, conservative_delay, use_first_seen=use_first_seen)
    prediction = pd.Timestamp(prediction_date)
    if prediction.tzinfo is None:
        prediction = prediction.tz_localize("UTC")
    else:
        prediction = prediction.tz_convert("UTC")
    return prepared[prepared["available_at"].notna() & (prepared["available_at"] < prediction)].copy()


def _text_features(text: Any) -> tuple[float, float, float, float]:
    text = "" if pd.isna(text) else str(text)
    words = max(len(re.findall(r"\b\w+\b", text)), 1)
    positive = float(len(_POSITIVE.findall(text)))
    negative = float(len(_NEGATIVE.findall(text)))
    guidance = float(len(_GUIDANCE.findall(text)))
    scale = 1000.0 / words
    return positive * scale, negative * scale, guidance * scale, (positive - negative) * scale


def event_features(filings: Any) -> pd.DataFrame:
    """Create transparent 8-K Item 2.02 lexicon features and provenance."""

    frame = _as_frame(filings)
    # build_features may have applied a custom delay or live first_seen policy.
    # Preserve that already-resolved availability instead of recomputing it.
    if "available_at" not in frame:
        frame = add_availability_columns(frame)
    if frame.empty:
        return frame
    forms = frame.get("form", pd.Series("", index=frame.index)).astype("string").str.upper()
    items = frame.get("items", pd.Series("", index=frame.index)).fillna("").astype(str)
    is_earnings = forms.eq("8-K") & items.str.contains(r"(?:^|[,;\s]+)2\.02(?:[,;\s]+|$)", regex=True)
    frame = frame[is_earnings].copy()
    if frame.empty:
        return frame
    frame["sec_event_8k_item_202"] = 1.0
    text = frame.get("text", frame.get("document_text", frame.get("body", pd.Series("", index=frame.index))))
    counts = pd.DataFrame([_text_features(value) for value in text], index=frame.index, columns=["positive", "negative", "guidance", "sentiment"])
    frame["sec_event_positive_per_1k"] = counts["positive"]
    frame["sec_event_negative_per_1k"] = counts["negative"]
    frame["sec_event_guidance_per_1k"] = counts["guidance"]
    frame["sec_event_sentiment"] = counts["sentiment"]
    frame["accession_number"] = _first_column(frame, ("accession_number", "accessionNumber")).map(_accession)
    frame["source_uri"] = frame.get("source_uri", frame.get("sourceURI", pd.Series(pd.NA, index=frame.index)))
    frame["document_sha256"] = frame.get("document_sha256", frame.get("documentHash", pd.Series(pd.NA, index=frame.index)))
    frame["extraction_version"] = LEXICON_EXTRACTION_VERSION
    return frame


def extract_xbrl_facts(companyfacts: Mapping[str, Any], cik: Any = None) -> pd.DataFrame:
    """Normalize selected SEC Companyfacts concepts into auditable observations."""

    if not isinstance(companyfacts, Mapping):
        raise TypeError("companyfacts must be a mapping")
    rows: list[dict[str, Any]] = []
    facts = companyfacts.get("facts", companyfacts)
    # These fields may be supplied by the collector wrapper because Companyfacts
    # itself does not embed the archive URI or a raw-response hash.
    provenance = {
        "companyfacts_source_uri": companyfacts.get("source_uri", companyfacts.get("sourceURI")),
        "companyfacts_snapshot_sha256": companyfacts.get(
            "document_sha256", companyfacts.get("documentHash")
        ),
        "extraction_version": companyfacts.get("extraction_version"),
    }
    if not isinstance(facts, Mapping):
        return pd.DataFrame()
    for namespace, namespace_facts in facts.items():
        if not isinstance(namespace_facts, Mapping):
            continue
        for concept, payload in namespace_facts.items():
            metric = _CONCEPT_TO_METRIC.get(concept)
            if metric is None or not isinstance(payload, Mapping):
                continue
            units = payload.get("units", {})
            if not isinstance(units, Mapping):
                continue
            for unit, observations in units.items():
                if not isinstance(observations, list):
                    continue
                for observation in observations:
                    if not isinstance(observation, Mapping) or observation.get("val") is None:
                        continue
                    try:
                        value = float(observation["val"])
                    except (TypeError, ValueError):
                        continue
                    scale = observation.get("scale", 0)
                    try:
                        value *= 10 ** float(scale)
                    except (TypeError, ValueError, OverflowError):
                        pass
                    rows.append(
                        {
                            "cik": _cik(cik or companyfacts.get("cik") or companyfacts.get("cik_str")),
                            "metric": metric,
                            "concept": concept,
                            "namespace": namespace,
                            "unit": unit,
                            "value": value,
                            "start": observation.get("start"),
                            "end": observation.get("end"),
                            "filed": observation.get("filed"),
                            "form": observation.get("form"),
                            "accession_number": _accession(observation.get("accn") or observation.get("accessionNumber")),
                            "frame": observation.get("frame"),
                            **provenance,
                        }
                    )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["start"] = _utc(result["start"])
    result["end"] = _utc(result["end"])
    result["filed"] = _utc(result["filed"])
    return result.drop_duplicates(
        subset=["cik", "metric", "concept", "unit", "value", "start", "end", "filed", "accession_number"]
    ).reset_index(drop=True)


def _facts_frame(facts_by_cik: Any) -> pd.DataFrame:
    if isinstance(facts_by_cik, pd.DataFrame):
        result = facts_by_cik.copy()
    else:
        rows = []
        for key, value in (facts_by_cik or {}).items():
            if isinstance(value, pd.DataFrame):
                item = value.copy()
                if "cik" not in item:
                    item["cik"] = _cik(key)
            elif isinstance(value, Mapping) and "facts" in value:
                item = extract_xbrl_facts(value, key)
            else:
                item = _as_frame(value)
                if "cik" not in item:
                    item["cik"] = _cik(key)
            rows.append(item)
        result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if result.empty:
        return result
    result["cik"] = result["cik"].map(_cik)
    if "companyfacts_source_uri" not in result and "source_uri" in result:
        result["companyfacts_source_uri"] = result["source_uri"]
    if "companyfacts_snapshot_sha256" not in result and "document_sha256" in result:
        result["companyfacts_snapshot_sha256"] = result["document_sha256"]
    for col in ("start", "end", "filed", "available_at"):
        if col in result:
            result[col] = _utc(result[col])
    return result


def _safe_pct(current: float, previous: float) -> float:
    if not np.isfinite(current) or not np.isfinite(previous) or previous == 0:
        return math.nan
    return float(current / previous - 1.0)


def _json_scalar(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    return value


def build_features(
    signals: Any,
    filings: Any,
    facts_by_cik: Any,
    mapping: Any,
    conservative_delay: pd.Timedelta | timedelta | str = DEFAULT_CONSERVATIVE_DELAY,
    *,
    use_first_seen: bool = False,
) -> pd.DataFrame:
    """Build PIT SEC event and fundamental trajectory features for Signals rows.

    ``facts_by_cik`` can be a mapping of CIK to raw Companyfacts JSON or a normalized
    DataFrame from :func:`extract_xbrl_facts`.  The output keeps all input signal
    columns and appends feature/provenance columns.  Rows without a safe mapping
    remain in the output with null features, making coverage auditable.
    """

    result = apply_ticker_mapping(signals, mapping)
    if result.empty:
        return result
    result["_prediction_at"] = _utc(result["date"])
    prepared_filings = add_availability_columns(filings, conservative_delay, use_first_seen=use_first_seen)
    if not prepared_filings.empty:
        prepared_filings["cik"] = prepared_filings.get("cik", pd.Series(pd.NA, index=prepared_filings.index)).map(_cik)
        prepared_filings["accession_number"] = _first_column(prepared_filings, ("accession_number", "accessionNumber")).map(_accession)
        prepared_filings["source_uri"] = prepared_filings.get("source_uri", prepared_filings.get("sourceURI", pd.Series(pd.NA, index=prepared_filings.index)))
        prepared_filings["document_sha256"] = prepared_filings.get("document_sha256", prepared_filings.get("documentHash", pd.Series(pd.NA, index=prepared_filings.index)))
    event = event_features(prepared_filings) if not prepared_filings.empty else pd.DataFrame()
    # Do not turn an uncollected 8-K into a zero-information event signal.
    # Event sentiment/guidance is only valid when the filing body was locally
    # collected and carries a content hash for provenance.  Annual-only builds
    # therefore leave these columns missing until the 8-K documents are added.
    if not event.empty:
        text_values = event.get("text", event.get("document_text", event.get("body", pd.Series("", index=event.index))))
        has_text = text_values.fillna("").astype(str).str.strip().ne("")
        has_hash = event.get("document_sha256", pd.Series(pd.NA, index=event.index)).notna()
        event = event[has_text & has_hash].copy()
    facts = _facts_frame(facts_by_cik)
    if not facts.empty:
        filing_availability = (
            prepared_filings[
                ["accession_number", "available_at", "source_uri", "document_sha256"]
            ]
            .drop_duplicates("accession_number")
            .rename(
                columns={
                    "available_at": "filing_available_at",
                    "source_uri": "filing_source_uri",
                    "document_sha256": "filing_document_sha256",
                }
            )
            if not prepared_filings.empty
            else pd.DataFrame()
        )
        facts = facts.merge(filing_availability, on="accession_number", how="left") if not filing_availability.empty else facts
        facts["filed"] = _utc(_series_column(facts, "filed"))
        facts["end"] = _utc(_series_column(facts, "end"))
        facts["filing_available_at"] = _utc(_series_column(facts, "filing_available_at"))
        facts["available_at"] = facts["filing_available_at"].fillna(
            facts["filed"].dt.normalize() + pd.Timedelta(days=1) + pd.Timedelta(conservative_delay)
        )
        for column, default in (
            ("metric", pd.NA),
            ("concept", pd.NA),
            ("unit", pd.NA),
            ("value", np.nan),
            ("accession_number", pd.NA),
            ("companyfacts_source_uri", pd.NA),
            ("companyfacts_snapshot_sha256", pd.NA),
            ("filing_source_uri", pd.NA),
            ("filing_document_sha256", pd.NA),
        ):
            if column not in facts:
                facts[column] = default

    # Index once by CIK.  The previous implementation scanned the complete
    # CompanyFacts frame for every Signals row, which made a 100-company replay
    # quadratic in universe size.  Keeping each CIK sorted by availability lets
    # us slice the point-in-time prefix with a binary search while preserving the
    # strict ``available_at < prediction`` boundary.
    fact_groups: dict[str, pd.DataFrame] = {}
    if not facts.empty:
        for cik, group in facts.groupby("cik", sort=False, dropna=True):
            usable = group[group["available_at"].notna()].sort_values(
                ["available_at", "end", "filed", "accession_number"],
                na_position="last",
            )
            fact_groups[str(cik)] = usable.reset_index(drop=True)

    def facts_before(cik: str, prediction: pd.Timestamp) -> pd.DataFrame:
        group = fact_groups.get(str(cik))
        if group is None or group.empty:
            return group if group is not None else facts.iloc[0:0]
        cutoff = np.datetime64(prediction.to_datetime64())
        available_values = group["available_at"].array.asi8
        stop = int(np.searchsorted(available_values, cutoff.astype("datetime64[ns]").astype("int64"), side="left"))
        return group.iloc[:stop]

    event_groups: dict[str, pd.DataFrame] = {}
    if not event.empty and "cik" in event:
        for cik, group in event.groupby(event["cik"].map(_cik), sort=False, dropna=True):
            usable = group[group["available_at"].notna()].sort_values(
                ["available_at", "accession_number"], na_position="last"
            )
            event_groups[str(cik)] = usable.reset_index(drop=True)

    def events_before(cik: str, prediction: pd.Timestamp) -> pd.DataFrame:
        group = event_groups.get(str(cik))
        if group is None or group.empty:
            return group if group is not None else event.iloc[0:0]
        stop = int(
            np.searchsorted(
                group["available_at"].array.asi8,
                np.datetime64(prediction.to_datetime64()).astype("datetime64[ns]").astype("int64"),
                side="left",
            )
        )
        return group.iloc[:stop]

    metric_names = tuple(_CONCEPTS)
    feature_records: list[dict[str, Any]] = [{} for _ in range(len(result))]
    feature_columns: list[str] = []
    for metric in metric_names:
        feature_columns.extend(f"sec_{metric}_{suffix}" for suffix in ("value", "yoy", "qoq", "peer_rank"))
        feature_columns.extend(
            f"sec_{metric}_{field}"
            for field in (
                "source_accession", "source_uri", "source_document_sha256",
                "source_companyfacts_uri", "source_companyfacts_snapshot_sha256",
                "source_available_at", "peer_rank_source_available_at", "peer_rank_source_lineage",
            )
        )
        for suffix in ("yoy", "qoq"):
            feature_columns.extend(
                (
                    f"sec_{metric}_{suffix}_source_available_at",
                    f"sec_{metric}_{suffix}_prior_available_at",
                    *(f"sec_{metric}_{suffix}_{field}" for field in (
                        "prior_accession", "prior_source_uri", "prior_source_document_sha256",
                        "prior_companyfacts_snapshot_sha256",
                    )),
                )
            )
    feature_columns.extend(
        (
            "sec_event_8k_item_202", "sec_event_positive_per_1k", "sec_event_negative_per_1k",
            "sec_event_guidance_per_1k", "sec_event_sentiment", "sec_event_source_accession",
            "sec_event_source_uri", "sec_event_source_document_sha256", "sec_event_source_available_at",
        )
    )

    # Current fundamental values and their source records are collected first,
    # then ranked against the same-date peer cohort.
    peer_records: dict[tuple[Any, str], list[tuple[int, pd.Series]]] = {}
    snapshot_cache: dict[tuple[str, int], tuple[dict[str, Any], dict[str, pd.Series]]] = {}
    event_cache: dict[tuple[str, int], dict[str, Any]] = {}
    signal_ciks = result["cik"].tolist()
    signal_predictions = result["_prediction_at"].tolist()
    signal_dates = result["date"].tolist()
    for index, (cik, prediction, signal_date) in enumerate(
        zip(signal_ciks, signal_predictions, signal_dates, strict=True)
    ):
        # ``apply_ticker_mapping`` intentionally keeps unresolved rows with a
        # nullable CIK so coverage remains auditable.  Do not coerce ``pd.NA``
        # through a boolean check: its truth value is undefined.
        if cik is None or pd.isna(cik) or pd.isna(prediction):
            continue
        if not facts.empty:
            available = facts_before(str(cik), prediction)
            snapshot_key = (str(cik), len(available))
            snapshot = snapshot_cache.get(snapshot_key)
            if snapshot is None:
                snapshot_features: dict[str, Any] = {}
                snapshot_currents: dict[str, pd.Series] = {}
                for metric in metric_names:
                    metric_facts = available[available["metric"].eq(metric) & available["end"].notna()].copy()
                    expected_unit = "shares" if metric == "shares" else "USD"
                    if "unit" in metric_facts and metric_facts["unit"].notna().any():
                        unit_matches = metric_facts["unit"].astype("string").str.lower().eq(expected_unit.lower())
                        if unit_matches.any():
                            metric_facts = metric_facts[unit_matches]
                    concepts = _CONCEPTS[metric]
                    # CompanyFacts retains observations from legacy and current
                    # taxonomy concepts. Select the concept with the newest visible
                    # period, using the declared order only for ties.
                    latest_by_concept = metric_facts.groupby("concept", dropna=True)["end"].max()
                    latest_end = latest_by_concept.max() if not latest_by_concept.empty else pd.NaT
                    latest_concepts = set(
                        latest_by_concept[latest_by_concept.eq(latest_end)].index
                    ) if pd.notna(latest_end) else set()
                    selected_concept = next((name for name in concepts if name in latest_concepts), None)
                    if selected_concept is not None:
                        metric_facts = metric_facts[metric_facts["concept"].eq(selected_concept)]
                    candidates = metric_facts.sort_values(["end", "filed", "available_at", "accession_number"])
                    if candidates.empty:
                        continue
                    current_end = candidates["end"].max()
                    current_candidates = candidates[candidates["end"].eq(current_end)].copy()
                    if metric in _DURATION_METRICS and "start" in current_candidates:
                        duration_days = (
                            current_candidates["end"] - current_candidates["start"]
                        ).dt.total_seconds() / 86400 + 1
                        quarterly = current_candidates[duration_days.between(45, 140)]
                        if not quarterly.empty:
                            current_candidates = quarterly
                    current = current_candidates.sort_values(
                        ["filed", "available_at", "accession_number"], na_position="first"
                    ).iloc[-1]
                    current_value = float(current["value"])
                    current_end = current["end"]
                    prior_yoy = candidates[candidates["end"] <= current_end - pd.Timedelta(days=300)]
                    prior_qoq = candidates[candidates["end"] <= current_end - pd.Timedelta(days=60)]
                    if metric in _DURATION_METRICS and "start" in current and pd.notna(current.get("start")):
                        current_duration = (current_end - current["start"]).total_seconds() / 86400 + 1
                        prior_yoy = prior_yoy.copy()
                        prior_qoq = prior_qoq.copy()
                        for prior in (prior_yoy, prior_qoq):
                            if "start" in prior:
                                prior["_duration_days"] = (prior["end"] - prior["start"]).dt.total_seconds() / 86400 + 1
                        if 45 <= current_duration <= 140 and "_duration_days" in prior_yoy:
                            comparable = prior_yoy[
                                prior_yoy["_duration_days"].between(current_duration - 45, current_duration + 45)
                            ]
                            if not comparable.empty:
                                prior_yoy = comparable
                        if 45 <= current_duration <= 140 and "_duration_days" in prior_qoq:
                            prior_qoq = prior_qoq[
                                prior_qoq["_duration_days"].between(current_duration - 45, current_duration + 45)
                            ]
                        else:
                            prior_qoq = prior_qoq.iloc[0:0]
                    prior_yoy_row = prior_yoy.iloc[-1] if not prior_yoy.empty else None
                    prior_qoq_row = prior_qoq.iloc[-1] if not prior_qoq.empty else None
                    yoy = _safe_pct(current_value, float(prior_yoy_row["value"])) if prior_yoy_row is not None else math.nan
                    qoq = _safe_pct(current_value, float(prior_qoq_row["value"])) if prior_qoq_row is not None else math.nan
                    row_features = snapshot_features
                    row_features[f"sec_{metric}_value"] = current_value
                    row_features[f"sec_{metric}_yoy"] = yoy
                    row_features[f"sec_{metric}_qoq"] = qoq
                    current_uri = current.get("filing_source_uri")
                    if pd.isna(current_uri):
                        current_uri = current.get("companyfacts_source_uri")
                    lineage_values = {
                        "source_accession": current.get("accession_number"),
                        "source_uri": current_uri,
                        "source_document_sha256": current.get("filing_document_sha256"),
                        "source_companyfacts_uri": current.get("companyfacts_source_uri"),
                        "source_companyfacts_snapshot_sha256": current.get("companyfacts_snapshot_sha256"),
                    }
                    for output, value in lineage_values.items():
                        if pd.notna(value):
                            row_features[f"sec_{metric}_{output}"] = value
                    row_features[f"sec_{metric}_source_available_at"] = current.get("available_at", pd.NaT)
                    for suffix, prior in (("yoy", prior_yoy_row), ("qoq", prior_qoq_row)):
                        if prior is None:
                            continue
                        row_features[f"sec_{metric}_{suffix}_source_available_at"] = max(
                            current["available_at"], prior["available_at"]
                        )
                        prior_uri = prior.get("filing_source_uri")
                        if pd.isna(prior_uri):
                            prior_uri = prior.get("companyfacts_source_uri")
                        prior_lineage = {
                            "prior_accession": prior.get("accession_number"),
                            "prior_source_uri": prior_uri,
                            "prior_source_document_sha256": prior.get("filing_document_sha256"),
                            "prior_companyfacts_snapshot_sha256": prior.get("companyfacts_snapshot_sha256"),
                        }
                        for output, value in prior_lineage.items():
                            if pd.notna(value):
                                row_features[f"sec_{metric}_{suffix}_{output}"] = value
                        row_features[f"sec_{metric}_{suffix}_prior_available_at"] = prior.get(
                            "available_at", pd.NaT
                        )
                    snapshot_currents[metric] = current
                snapshot = (snapshot_features, snapshot_currents)
                snapshot_cache[snapshot_key] = snapshot
            snapshot_features, snapshot_currents = snapshot
            feature_records[index].update(snapshot_features)
            for metric, current in snapshot_currents.items():
                peer_records.setdefault((signal_date, metric), []).append((index, current))

        if not event.empty:
            available_events = events_before(str(cik), prediction)
            if not available_events.empty:
                cache_key = (str(cik), len(available_events))
                event_features_for_snapshot = event_cache.get(cache_key)
                if event_features_for_snapshot is None:
                    latest = available_events.iloc[-1]
                    event_features_for_snapshot = {
                        col: latest.get(col, np.nan)
                        for col in (
                            "sec_event_8k_item_202", "sec_event_positive_per_1k",
                            "sec_event_negative_per_1k", "sec_event_guidance_per_1k",
                            "sec_event_sentiment",
                        )
                    }
                    event_features_for_snapshot.update(
                        sec_event_source_accession=latest.get("accession_number", pd.NA),
                        sec_event_source_uri=latest.get("source_uri", pd.NA),
                        sec_event_source_document_sha256=latest.get("document_sha256", pd.NA),
                        sec_event_source_available_at=latest.get("available_at", pd.NaT),
                    )
                    event_cache[cache_key] = event_features_for_snapshot
                feature_records[index].update(event_features_for_snapshot)

    for (date, metric), peer_rows in peer_records.items():
        peer_rows.sort(key=lambda item: str(result.at[item[0], "numerai_ticker"]))
        values = pd.Series([float(source["value"]) for _, source in peer_rows])
        ranked = values.rank(pct=True)
        lineage = []
        for candidate_index, source in peer_rows:
            source_uri = source.get("filing_source_uri")
            if pd.isna(source_uri):
                source_uri = source.get("companyfacts_source_uri")
            lineage.append(
                {
                    "ticker": str(result.at[candidate_index, "numerai_ticker"]),
                    "accession": _json_scalar(source.get("accession_number")),
                    "available_at": _json_scalar(source.get("available_at")),
                    "source_uri": _json_scalar(source_uri),
                    "source_document_sha256": _json_scalar(source.get("filing_document_sha256")),
                    "companyfacts_snapshot_sha256": _json_scalar(
                        source.get("companyfacts_snapshot_sha256")
                    ),
                }
            )
        available_at = max(source["available_at"] for _, source in peer_rows)
        lineage_json = json.dumps(lineage, default=str, sort_keys=True, separators=(",", ":"))
        for index, source in peer_rows:
            tie_mask = values.eq(float(source["value"]))
            feature_records[index][f"sec_{metric}_peer_rank"] = float(ranked[tie_mask].mean())
            feature_records[index][f"sec_{metric}_peer_rank_source_available_at"] = available_at
            feature_records[index][f"sec_{metric}_peer_rank_source_lineage"] = lineage_json
    feature_frame = pd.DataFrame(feature_records, index=result.index, columns=feature_columns)
    return pd.concat([result.drop(columns=["_prediction_at"]), feature_frame], axis=1)


__all__ = [
    "DEFAULT_CONSERVATIVE_DELAY",
    "LEXICON_EXTRACTION_VERSION",
    "add_availability_columns",
    "apply_ticker_mapping",
    "build_features",
    "build_historical_mapping",
    "event_features",
    "extract_xbrl_facts",
    "filter_pit_filings",
    "safe_historical_mapping",
]
