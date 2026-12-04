"""Build an auditable, point-in-time SEC feature store for Numerai Signals.

This module is deliberately local-only.  It consumes metadata and documents that
have already been collected by a separate SEC client.  No command in this file
performs network I/O.  The raw metadata contract is intentionally permissive:
common SEC column names (``accessionNumber``, ``acceptanceDateTime``, and so on)
are normalized to the canonical names documented in README.md.

Examples::

    python pipeline.py manifest --raw-dir raw/sec --output raw/manifest.json
    python pipeline.py map-audit --mapping mappings/ticker_cik.parquet
    python pipeline.py build-features --metadata raw/sec/filings.jsonl \
        --signals data/signals.parquet --mapping mappings/ticker_cik.csv \
        --output features/sec_features.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from html.parser import HTMLParser
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

SCHEMA_VERSION = "sec-fundamental-v1"
EXTRACTION_VERSION = "sec-text-heuristics-v1"
MODEL_VERSION = "none"
SUPPORTED_FORMS = ("8-K", "10-Q", "10-K", "20-F", "6-K")
DEFAULT_LICENSE = "SEC EDGAR public data; verify current SEC terms before distribution"

_ALIASES: dict[str, tuple[str, ...]] = {
    "cik": ("cik", "cik_str", "cikstr", "company_cik"),
    "accession_number": ("accession_number", "accessionNumber", "accession", "accession_no"),
    "form": ("form", "formType", "form_type"),
    "filing_date": ("filing_date", "filingDate", "filed_date"),
    "acceptance_datetime": (
        "acceptance_datetime",
        "acceptanceDateTime",
        "acceptance_timestamp",
        "accepted_at",
    ),
    "first_seen_at": ("first_seen_at", "firstSeenAt", "observed_at", "retrieved_at"),
    "conservative_available_at": (
        "conservative_available_at",
        "conservativeAvailableAt",
        "available_at",
        "availableAt",
    ),
    "source_uri": ("source_uri", "sourceUri", "url", "filing_url"),
    "document_source_uri": ("document_source_uri", "documentSourceUri"),
    "document_sha256": ("document_sha256", "documentHash"),
    "document_path": ("document_path", "documentPath", "local_path", "path"),
    "items": ("items", "item", "filing_items"),
    "numerai_ticker": ("numerai_ticker", "ticker", "symbol"),
    "valid_from": ("valid_from", "validFrom", "start_date"),
    "valid_to": ("valid_to", "validTo", "end_date"),
    "status": ("status", "mapping_status", "resolution_status"),
}

_ID_COLUMNS = {
    "cik",
    "accession_number",
    "form",
    "filing_date",
    "acceptance_datetime",
    "first_seen_at",
    "conservative_available_at",
    "available_at",
    "source_uri",
    "document_path",
    "items",
    "numerai_ticker",
    "valid_from",
    "valid_to",
    "status",
    "company",
    "company_name",
}

_NUMERIC_HINTS = (
    "revenue",
    "sales",
    "income",
    "profit",
    "loss",
    "cash",
    "debt",
    "asset",
    "liabil",
    "equity",
    "margin",
    "shares",
    "share_count",
    "eps",
    "earnings",
    "ebit",
    "ebitda",
)


def _json_safe(value: Any) -> Any:
    """Convert pandas/numpy values to stable JSON-compatible primitives."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        return stamp.tz_convert("UTC").isoformat().replace("+00:00", "Z")
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return value


def canonical_json(value: Any) -> str:
    """Serialize a value with stable key ordering and separators."""
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file without loading it all in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_dataframe(frame: pd.DataFrame) -> str:
    """Hash a dataframe independently of column order and pandas metadata.

    Values are converted to canonical JSON records and sorted by their canonical
    representation.  This makes manifests stable when an input reader changes
    column order or returns rows in a different order.
    """
    columns = sorted(str(column) for column in frame.columns)
    records = []
    for row in frame.loc[:, columns].to_dict(orient="records"):
        records.append(canonical_json(row))
    payload = "\n".join(sorted(records)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        if isinstance(payload, dict):
            for key in ("data", "filings", "rows", "results"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
        return pd.DataFrame(payload)
    if suffix in {".csv", ".tsv"}:
        return pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",")
    raise ValueError(f"Unsupported table format: {path} (use CSV, JSON, JSONL, or Parquet)")


def _read_companyfacts_dir(path: str | Path | None) -> dict[str, Any]:
    """Read already-collected SEC CompanyFacts JSON files keyed by CIK.

    The collector owns network access.  This function deliberately accepts only
    local files and ignores non-JSON entries so a raw directory can also contain
    manifests or downloaded document bodies.
    """
    if path is None:
        return {}
    root = Path(path)
    if not root.is_dir():
        raise ValueError(f"companyfacts directory does not exist: {root}")
    facts: dict[str, Any] = {}
    for file in sorted(root.glob("*.json")):
        if file.name.endswith(".provenance.json"):
            continue
        with file.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        match = re.search(r"CIK?(\d{1,10})", file.stem, re.I)
        cik = match.group(1).zfill(10) if match else _cik(payload.get("cik") if isinstance(payload, Mapping) else None)
        if cik:
            if isinstance(payload, dict):
                payload.setdefault("source_uri", f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
                payload.setdefault("local_source_file", str(file))
                sidecar = file.with_suffix(file.suffix + ".provenance.json")
                if sidecar.is_file():
                    try:
                        provenance = json.loads(sidecar.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        provenance = {}
                    if isinstance(provenance, Mapping):
                        if provenance.get("source_uri"):
                            payload["source_uri"] = provenance["source_uri"]
                        if provenance.get("sha256"):
                            payload["document_sha256"] = provenance["sha256"]
                        if provenance.get("first_seen_at"):
                            payload["first_seen_at"] = provenance["first_seen_at"]
                        if provenance.get("retrieved_at"):
                            payload["retrieved_at"] = provenance["retrieved_at"]
            facts[cik] = payload
    return facts


def _read_document_text(row: pd.Series, documents_dir: str | Path | None) -> str:
    path = _document_path(row, Path(documents_dir) if documents_dir else None)
    if path is None or not path.exists() or not path.is_file():
        return ""
    text = html.unescape(path.read_bytes().decode("utf-8", errors="replace"))
    return re.sub(r"<[^>]+>", " ", text)


class _DeiTagParser(HTMLParser):
    """Extract only public DEI identity tags from inline XBRL or XML."""

    wanted = {"dei:tradingsymbol", "dei:securityexchangename", "dei:security12btitle"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._elements: list[tuple[str, str | None, list[str]]] = []
        self.values: dict[str, list[str]] = {name: [] for name in self.wanted}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        name = dict(attrs).get("name", "")
        normalized = str(name).lower()
        active = normalized if normalized in self.wanted else None
        self._elements.append((tag.lower(), active, []))

    def handle_data(self, data: str) -> None:
        for _, active, chunks in self._elements:
            if active:
                chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        normalized = tag.lower()
        for index in range(len(self._elements) - 1, -1, -1):
            if self._elements[index][0] == normalized:
                closed = self._elements[index:]
                del self._elements[index:]
                for _, active, chunks in closed:
                    if active:
                        value = "".join(chunks).strip()
                        if value:
                            self.values[active].append(value)
                break


def extract_historical_mapping_evidence(
    filing_metadata: pd.DataFrame,
    signals: pd.DataFrame,
    documents_dir: str | Path,
) -> pd.DataFrame:
    """Match contemporaneous DEI TradingSymbol evidence to the Signals universe.

    Only exact symbol matches are emitted.  Fuzzy symbol/company-name matches and
    filings without dated source evidence stay unmapped for manual resolution.
    """
    metadata = _canonical_columns(filing_metadata)
    universe = _canonical_columns(signals)
    if "numerai_ticker" not in universe:
        raise ValueError("Signals input must contain numerai_ticker")
    symbol_to_tickers: dict[str, set[str]] = {}
    figi_by_ticker: dict[str, set[str]] = {}
    for ticker in universe["numerai_ticker"].dropna().astype(str).unique():
        parts = ticker.strip().upper().split()
        if not parts:
            continue
        symbol_to_tickers.setdefault(parts[0], set()).add(ticker.strip().upper())
    if "composite_figi" in universe:
        for ticker, group in universe.groupby("numerai_ticker", dropna=True):
            values = set(group["composite_figi"].dropna().astype(str).str.strip()) - {"", "nan", "None"}
            if values:
                figi_by_ticker[str(ticker).strip().upper()] = values

    root = Path(documents_dir)
    rows: list[dict[str, Any]] = []
    for _, row in metadata.iterrows():
        document = _document_path(row, root)
        if document is None or not document.is_file():
            continue
        parser = _DeiTagParser()
        parser.feed(document.read_bytes().decode("utf-8", errors="replace"))
        symbols = {value.strip().upper() for value in parser.values["dei:tradingsymbol"] if value.strip()}
        exchanges = sorted(set(parser.values["dei:securityexchangename"]))
        titles = sorted(set(parser.values["dei:security12btitle"]))
        matched = sorted({ticker for symbol in symbols for ticker in symbol_to_tickers.get(symbol, set())})
        if not matched:
            continue
        cik = _cik(row.get("cik"))
        accession = row.get("accession_number")
        accepted = row.get("acceptance_datetime")
        if accepted is None or pd.isna(accepted):
            accepted = pd.NaT
        explicit_available = row.get("conservative_available_at")
        first_seen = row.get("first_seen_at")
        if first_seen is None or pd.isna(first_seen):
            first_seen = row.get("document_first_seen_at")
        if explicit_available is not None and not pd.isna(explicit_available):
            available = explicit_available
            availability_source = "collector_conservative"
        elif first_seen is not None and not pd.isna(first_seen):
            available = first_seen
            availability_source = "first_seen"
        elif accepted is not None and not pd.isna(accepted):
            available = pd.Timestamp(accepted) + pd.Timedelta(hours=24)
            availability_source = "acceptance_plus_24h"
        else:
            filing_date = row.get("filing_date")
            if filing_date is not None and not pd.isna(filing_date):
                # A date-only filing record has no intraday acceptance time.
                available = pd.Timestamp(filing_date).normalize() + pd.Timedelta(days=2)
                availability_source = "filing_date_plus_48h"
            else:
                available = pd.NaT
                availability_source = "missing"
        if not cik or pd.isna(available):
            continue
        source_uri = row.get("document_source_uri")
        if source_uri is None or pd.isna(source_uri) or not str(source_uri).strip():
            source_uri = row.get("source_uri")
        digest = sha256_file(document)
        declared_digest = row.get("document_sha256")
        if declared_digest is not None and not pd.isna(declared_digest) and str(declared_digest).strip():
            if str(declared_digest).strip().lower() != digest:
                raise ValueError(f"document SHA-256 mismatch for {document}")
        for ticker in matched:
            rows.append(
                {
                    "numerai_ticker": ticker,
                    "cik": cik,
                    "valid_from": available,
                    "valid_to": pd.NaT,
                    "mapping_status": "candidate" if len(matched) == 1 else "ambiguous",
                    "trading_symbols": json.dumps(sorted(symbols)),
                    "exchange_evidence": json.dumps(exchanges),
                    "security_title_evidence": json.dumps(titles),
                    "evidence_acceptance_datetime": accepted,
                    "evidence_availability_source": availability_source,
                    "evidence_accession_number": accession,
                    "evidence_source_uri": source_uri,
                    "evidence_document_sha256": digest,
                    "composite_figi_crosscheck": json.dumps(sorted(figi_by_ticker.get(ticker, set()))),
                    "evidence_type": "dei_trading_symbol",
                }
            )
    result = pd.DataFrame(rows)
    if not result.empty:
        for column in ("valid_from", "valid_to", "evidence_acceptance_datetime"):
            result[column] = pd.to_datetime(result[column], utc=True, errors="coerce")
    return result


def _canonical_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename known SEC aliases without changing unknown source columns."""
    lookup = {str(column).lower(): column for column in frame.columns}
    rename: dict[Any, str] = {}
    for canonical, aliases in _ALIASES.items():
        if canonical in frame.columns:
            continue
        for alias in aliases:
            source = lookup.get(alias.lower())
            if source is not None:
                rename[source] = canonical
                break
    return frame.rename(columns=rename).copy()


def _cik(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = re.sub(r"\D", "", text)
    return digits.zfill(10) if digits else None


def _parse_datetime(series: pd.Series) -> pd.Series:
    """Parse ISO timestamps and epoch values emitted by the collector.

    Numeric timestamps from JSONL are epoch milliseconds, but pandas interprets
    numeric input as nanoseconds unless a unit is supplied.  Unit drift would
    incorrectly mark historical SEC filings as available in 1970.
    """

    source = series.copy() if isinstance(series, pd.Series) else pd.Series(series)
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
            numeric.loc[numeric_mask], unit=unit, utc=True, errors="coerce"
        )
    text_mask = source.notna() & ~numeric_mask
    if text_mask.any():
        output.loc[text_mask] = pd.to_datetime(
            source.loc[text_mask], format="mixed", utc=True, errors="coerce"
        )
    return output


def _source_uri(cik: str | None, accession: Any, source: Any) -> str | None:
    if source is not None and not pd.isna(source) and str(source).strip():
        return str(source)
    if cik and accession and not pd.isna(accession):
        compact = str(accession).replace("-", "")
        return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{compact}/{accession}-index.htm"
    return None


def normalize_metadata(
    frame: pd.DataFrame,
    forms: Sequence[str] = SUPPORTED_FORMS,
    *,
    acceptance_delay_hours: int = 24,
) -> pd.DataFrame:
    """Normalize raw filing metadata and derive a conservative PIT timestamp."""
    frame = _canonical_columns(frame)
    if "cik" not in frame:
        raise ValueError("filing metadata must contain cik")
    frame["cik"] = frame["cik"].map(_cik)
    frame = frame[frame["cik"].notna()].copy()
    if "accession_number" not in frame:
        raise ValueError("filing metadata must contain accession_number/accessionNumber")
    frame["accession_number"] = frame["accession_number"].astype("string").str.strip()
    form_values = frame["form"] if "form" in frame else pd.Series("UNKNOWN", index=frame.index)
    frame["form"] = form_values.astype("string").str.upper().str.strip()
    allowed = {str(value).upper() for value in forms}
    if allowed:
        frame = frame[frame["form"].isin(allowed)].copy()
    frame["filing_date"] = _parse_datetime(frame.get("filing_date", pd.Series(pd.NaT, index=frame.index)))
    acceptance = _parse_datetime(
        frame.get("acceptance_datetime", pd.Series(pd.NaT, index=frame.index))
    )
    first_seen = _parse_datetime(frame.get("first_seen_at", pd.Series(pd.NaT, index=frame.index)))
    explicit_available = _parse_datetime(
        frame.get("conservative_available_at", pd.Series(pd.NaT, index=frame.index))
    )
    # Historical accessions do not include a reliable first-seen timestamp.
    # Retain a conservative one-day cushion after acceptance rather than
    # treating acceptance as instant investor availability.
    if acceptance_delay_hours < 0:
        raise ValueError("acceptance_delay_hours must be non-negative")
    conservative = explicit_available.combine_first(first_seen).combine_first(
        acceptance + pd.Timedelta(hours=acceptance_delay_hours)
    )
    frame["acceptance_datetime"] = acceptance
    frame["first_seen_at"] = first_seen
    frame["conservative_available_at"] = conservative
    frame["available_at"] = conservative
    frame["availability_source"] = np.select(
        [explicit_available.notna(), first_seen.notna(), acceptance.notna()],
        ["collector_conservative", "first_seen", f"acceptance_plus_{acceptance_delay_hours}h"],
        default="missing",
    )
    frame["source_uri"] = [
        _source_uri(cik, accession, source)
        for cik, accession, source in zip(
            frame["cik"], frame["accession_number"], frame.get("source_uri", pd.Series(index=frame.index))
        )
    ]
    if "items" not in frame:
        frame["items"] = ""
    frame["items"] = frame["items"].fillna("").astype("string")
    return frame.reset_index(drop=True)


def _slug(value: Any) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower()).strip("_")
    return text or "unnamed"


def _document_path(row: pd.Series, documents_dir: Path | None) -> Path | None:
    raw = row.get("document_path")
    if raw is None or pd.isna(raw) or not str(raw).strip():
        return None
    path = Path(str(raw))
    if not path.is_absolute() and documents_dir is not None:
        rooted = documents_dir / path
        path = rooted if rooted.exists() else path
    return path


def _document_stats(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists() or not path.is_file():
        return {}
    data = path.read_bytes()
    text = html.unescape(data.decode("utf-8", errors="replace"))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = re.findall(r"\b[\w'-]+\b", text)
    lower = text.lower()
    return {
        "sec_document_char_count": float(len(text)),
        "sec_document_word_count": float(len(words)),
        "sec_guidance_mentions": float(len(re.findall(r"\bguidance\b|\boutlook\b", lower))),
        "sec_risk_mentions": float(len(re.findall(r"\brisk\b|\buncertain(?:ty)?\b", lower))),
        "document_sha256": sha256_file(path),
    }


def filing_features(
    metadata: pd.DataFrame,
    documents_dir: str | Path | None = None,
    *,
    extraction_version: str = EXTRACTION_VERSION,
    model_version: str = MODEL_VERSION,
    model_knowledge_cutoff: str | None = None,
    license_record: str = DEFAULT_LICENSE,
) -> pd.DataFrame:
    """Create deterministic filing-level features and provenance columns."""
    docs = Path(documents_dir) if documents_dir else None
    rows: list[dict[str, Any]] = []
    for _, row in metadata.iterrows():
        form = str(row.get("form", "UNKNOWN"))
        items = str(row.get("items", ""))
        output: dict[str, Any] = {
            "cik": row["cik"],
            "accession_number": row["accession_number"],
            "form": form,
            "filing_date": row.get("filing_date"),
            "acceptance_datetime": row.get("acceptance_datetime"),
            "first_seen_at": row.get("first_seen_at"),
            "available_at": row.get("available_at"),
            "availability_source": row.get("availability_source"),
            "source_uri": row.get("source_uri"),
            "extraction_version": extraction_version,
            "model_version": model_version,
            "model_knowledge_cutoff": model_knowledge_cutoff,
            "license_record": license_record,
            "sec_event_8k": float(form == "8-K"),
            "sec_event_10q": float(form == "10-Q"),
            "sec_event_10k": float(form == "10-K"),
            "sec_event_20f": float(form == "20-F"),
            "sec_event_6k": float(form == "6-K"),
            "sec_item_2_02": float(bool(re.search(r"(?:^|[,; ]+)2\.02(?:[,; ]|$)", items))),
            "sec_is_amendment": float(form.endswith("/A") or bool(re.search(r"\bAMEND", items, re.I))),
        }
        document = _document_path(row, docs)
        output.update(_document_stats(document))
        if document is not None:
            output["document_path"] = str(document)
        for column in metadata.columns:
            if column in _ID_COLUMNS or column in output:
                continue
            name = _slug(column)
            if not any(hint in name for hint in _NUMERIC_HINTS):
                continue
            value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
            if pd.notna(value):
                output[f"sec_xbrl_{name}"] = float(value)
        rows.append(output)
    return pd.DataFrame(rows)


def _normalize_mapping(mapping: pd.DataFrame) -> pd.DataFrame:
    mapping = _canonical_columns(mapping)
    required = {"numerai_ticker", "cik"}
    missing = required - set(mapping.columns)
    if missing:
        raise ValueError(f"mapping is missing required columns: {sorted(missing)}")
    mapping = mapping.copy()
    mapping["numerai_ticker"] = mapping["numerai_ticker"].astype("string").str.strip()
    mapping["cik"] = mapping["cik"].map(_cik)
    mapping["valid_from"] = _parse_datetime(mapping.get("valid_from", pd.Series(pd.NaT, index=mapping.index)))
    mapping["valid_to"] = _parse_datetime(mapping.get("valid_to", pd.Series(pd.NaT, index=mapping.index)))
    return mapping[mapping["numerai_ticker"].notna()].copy()


def _map_signals(signals: pd.DataFrame, mapping: pd.DataFrame | None) -> pd.DataFrame:
    signals = _canonical_columns(signals).copy()
    if "date" not in signals or "numerai_ticker" not in signals:
        raise ValueError("Signals parquet must contain numerai_ticker and date")
    signals["__prediction_date"] = _parse_datetime(signals["date"])
    signals["__row_id"] = np.arange(len(signals), dtype=np.int64)
    if mapping is not None:
        mapping = _normalize_mapping(mapping)
        if "status" in mapping:
            mapping = mapping[
                mapping["status"].fillna("valid").astype(str).str.lower().isin({"valid", "resolved"})
            ].copy()
        joined = signals[["__row_id", "numerai_ticker", "__prediction_date"]].merge(
            mapping[["numerai_ticker", "cik", "valid_from", "valid_to"]],
            on="numerai_ticker",
            how="left",
        )
        valid = (joined["valid_from"].isna() | (joined["__prediction_date"] >= joined["valid_from"])) & (
            joined["valid_to"].isna() | (joined["__prediction_date"] < joined["valid_to"])
        )
        joined = joined[valid].copy()
        # A ticker with multiple CIKs valid on the same prediction date is
        # intentionally treated as ambiguous and receives no SEC features.
        counts = joined.groupby("__row_id")["cik"].nunique(dropna=True)
        joined = joined[joined["__row_id"].map(counts).fillna(0).eq(1)]
        joined = joined.drop_duplicates("__row_id", keep="first")
        signals = signals.merge(joined[["__row_id", "cik"]], on="__row_id", how="left")
    elif "cik" in signals:
        signals["cik"] = signals["cik"].map(_cik)
    else:
        signals["cik"] = pd.Series(pd.NA, index=signals.index, dtype="string")
    return signals


def pit_features(
    signals: pd.DataFrame,
    filings: pd.DataFrame,
    mapping: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join latest visible filing features to Signals rows using strict PIT time.

    A filing is eligible only when ``available_at < prediction_date``.  Equal
    timestamps are excluded deliberately, preventing same-day acceptance from
    leaking into a prediction made at that date.  Ambiguous historical ticker
    mappings are dropped by ``_map_signals``.
    """
    signals = _map_signals(signals, mapping)
    filings = _canonical_columns(filings).copy()
    if "available_at" not in filings and "conservative_available_at" in filings:
        filings["available_at"] = filings["conservative_available_at"]
    if "cik" not in filings or "available_at" not in filings:
        raise ValueError("filing features must contain cik and available_at")
    filings["cik"] = filings["cik"].map(_cik)
    filings["available_at"] = _parse_datetime(filings["available_at"])
    feature_columns = [
        column
        for column in filings.columns
        if column not in {"cik", "available_at", "filing_date"}
    ]
    # Preserve source metadata while prefixing actual features to avoid
    # collisions with user-provided Signals columns.
    rename = {
        column: (column if str(column).startswith("sec_") else f"sec_{column}")
        for column in feature_columns
    }
    candidate = signals[["__row_id", "cik", "__prediction_date"]].merge(
        filings, on="cik", how="left", suffixes=("", "_filing")
    )
    candidate = candidate[
        candidate["available_at"].notna()
        & candidate["__prediction_date"].notna()
        & (candidate["available_at"] < candidate["__prediction_date"])
    ].copy()
    if not candidate.empty:
        candidate = candidate.sort_values(["__row_id", "available_at", "accession_number"], kind="mergesort")
        candidate = candidate.drop_duplicates("__row_id", keep="last")
        candidate = candidate.rename(columns=rename)
    else:
        candidate = pd.DataFrame(columns=["__row_id", *rename.values()])
    result = signals.merge(candidate.drop(columns=["cik", "__prediction_date"], errors="ignore"), on="__row_id", how="left")
    result = result.drop(columns=["__row_id", "__prediction_date"], errors="ignore")
    # Keep a compact compatibility alias for downstream audit tools while the
    # prefixed column remains the collision-safe public feature name.
    if "sec_accession_number" in result and "accession_number" not in result:
        result["accession_number"] = result["sec_accession_number"]
    return result


def _file_record(path: Path, root: Path | None = None) -> dict[str, Any]:
    label = str(path.relative_to(root)) if root is not None else str(path)
    return {"path": label, "size": path.stat().st_size, "sha256": sha256_file(path)}


def _iter_files(path: Path) -> Iterable[Path]:
    if path.is_file():
        yield path
        return
    for child in sorted(path.rglob("*")):
        if child.is_file():
            yield child


def manifest_for_paths(
    paths: Sequence[str | Path],
    *,
    command: str,
    code_version: str,
    license_record: str,
    root: Path | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for item in paths:
        path = Path(item)
        if not path.exists():
            continue
        files.extend(_file_record(file, root) for file in _iter_files(path))
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "feature_version": SCHEMA_VERSION,
        "extraction_version": EXTRACTION_VERSION,
        "model_version": MODEL_VERSION,
        "model_knowledge_cutoff": None,
        "command": command,
        "code_version": code_version,
        "license": license_record,
        "source_files": sorted(files, key=lambda row: row["path"]),
        "duplicate_input_hashes": sorted(
            digest for digest, count in pd.Series([row["sha256"] for row in files]).value_counts().items() if count > 1
        ),
        "provenance": {
            "network_access": False,
            "point_in_time_rule": "available_at < prediction_date",
            "source": "local SEC EDGAR raw layer",
        },
    }
    if extra:
        manifest.update(dict(extra))
    return manifest


def _write_json(payload: Mapping[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")


def _write_table(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a local feature/evidence table using its filename suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        frame.to_parquet(path, index=False)
    elif suffix == ".csv":
        frame.to_csv(path, index=False)
    elif suffix in {".jsonl", ".ndjson"}:
        frame.to_json(path, orient="records", lines=True, date_format="iso")
    elif suffix == ".json":
        path.write_text(
            json.dumps(frame.to_dict(orient="records"), default=_json_safe, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
    else:
        raise ValueError("Unsupported output format: use Parquet, CSV, JSONL, or JSON")


def command_manifest(args: argparse.Namespace) -> int:
    raw_dir = Path(args.raw_dir)
    payload = manifest_for_paths(
        [raw_dir],
        command="manifest",
        code_version=args.code_version,
        license_record=args.license,
        root=raw_dir if raw_dir.is_dir() else None,
        extra={"raw_root": str(raw_dir)},
    )
    if args.output:
        _write_json(payload, args.output)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def command_map_audit(args: argparse.Namespace) -> int:
    path = Path(args.mapping)
    raw_mapping = _canonical_columns(_read_table(path))
    total_input_rows = int(len(raw_mapping))
    null_cik_rows = int(raw_mapping.get("cik", pd.Series(dtype="object")).map(_cik).isna().sum())
    mapping = _normalize_mapping(raw_mapping)
    counts = mapping.groupby("numerai_ticker")["cik"].nunique()
    ambiguous = sorted(counts[counts > 1].index.astype(str).tolist())
    status_counts = (
        mapping["status"].fillna("unspecified").astype(str).value_counts().sort_index().to_dict()
        if "status" in mapping
        else {"unspecified": int(len(mapping))}
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "map-audit",
        "code_version": args.code_version,
        "license": args.license,
        "source": _file_record(path),
        "rows": int(len(mapping)),
        "input_rows": total_input_rows,
        "unique_tickers": int(mapping["numerai_ticker"].nunique()),
        "unique_ciks": int(mapping["cik"].nunique()),
        "ambiguous_ticker_count": len(ambiguous),
        "ambiguous_tickers": ambiguous,
        "null_cik_rows": null_cik_rows,
        "unmapped_input_rows": int(total_input_rows - mapping["cik"].notna().sum()),
        "status_counts": status_counts,
        "provenance": {"historical_intervals_used": bool(mapping["valid_from"].notna().any() or mapping["valid_to"].notna().any())},
    }
    if args.output:
        _write_json(payload, args.output)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def command_extract_mappings(args: argparse.Namespace) -> int:
    """Extract exact DEI symbol evidence without accessing the network."""
    metadata_path = Path(args.metadata)
    signals_path = Path(args.signals)
    documents_dir = Path(args.documents_dir)
    if not documents_dir.is_dir():
        raise ValueError(f"documents directory does not exist: {documents_dir}")
    metadata = _read_table(metadata_path)
    signals = _read_table(signals_path)
    output = extract_historical_mapping_evidence(metadata, signals, documents_dir)
    output_path = Path(args.output)
    _write_table(output, output_path)
    manifest_path = Path(args.manifest_output) if args.manifest_output else output_path.with_suffix(".manifest.json")
    manifest = manifest_for_paths(
        [metadata_path, signals_path, documents_dir],
        command="extract-mappings",
        code_version=args.code_version,
        license_record=args.license,
        root=None,
        extra={
            "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
            "output_rows": int(len(output)),
            "output_columns": [str(column) for column in output.columns],
            "output_dataframe_sha256": hash_dataframe(output),
            "mapping_evidence": {
                "matching_rule": "exact DEI TradingSymbol to Signals symbol prefix",
                "ambiguous_matches_retained": True,
                "missing_or_undated_documents_skipped": True,
            },
        },
    )
    _write_json(manifest, manifest_path)
    print(f"Wrote {len(output)} mapping evidence rows to {output_path}")
    print(f"Wrote manifest to {manifest_path}")
    return 0


def command_build_features(args: argparse.Namespace) -> int:
    metadata_path = Path(args.metadata)
    raw = normalize_metadata(_read_table(metadata_path), acceptance_delay_hours=args.acceptance_delay_hours)
    filing_frame = filing_features(
        raw,
        args.documents_dir,
        extraction_version=args.extraction_version,
        model_version=args.model_version,
        model_knowledge_cutoff=args.model_knowledge_cutoff,
        license_record=args.license,
    )
    input_paths: list[Path] = [metadata_path]
    mapping = None
    if args.mapping:
        mapping_path = Path(args.mapping)
        mapping = _read_table(mapping_path)
        input_paths.append(mapping_path)
    if args.signals:
        signals_path = Path(args.signals)
        signals = _read_table(signals_path)
        input_paths.append(signals_path)
        if args.companyfacts_dir:
            # Use the richer PIT implementation when a local CompanyFacts layer
            # is supplied.  It retains source-level provenance for every metric.
            try:
                from .pit_features import build_features as build_pit_features
            except ImportError:
                from pit_features import build_features as build_pit_features

            pit_input = raw.copy()
            if args.documents_dir:
                pit_input["text"] = [
                    _read_document_text(row, args.documents_dir)
                    for _, row in pit_input.iterrows()
                ]
            output = build_pit_features(
                signals,
                pit_input,
                _read_companyfacts_dir(args.companyfacts_dir),
                mapping if mapping is not None else pd.DataFrame(),
                conservative_delay=pd.Timedelta(hours=args.acceptance_delay_hours),
            )
            input_paths.append(Path(args.companyfacts_dir))
        else:
            output = pit_features(signals, filing_frame, mapping)
    else:
        output = filing_frame
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(output_path, index=False)
    manifest_path = Path(args.manifest_output) if args.manifest_output else output_path.with_suffix(".manifest.json")
    manifest = manifest_for_paths(
        [*input_paths, args.documents_dir] if args.documents_dir else input_paths,
        command="build-features",
        code_version=args.code_version,
        license_record=args.license,
        root=None,
        extra={
            "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
            "output_rows": int(len(output)),
            "output_columns": [str(column) for column in output.columns],
            "output_dataframe_sha256": hash_dataframe(output),
            "input_metadata_sha256": hash_dataframe(raw),
            "feature_version": SCHEMA_VERSION,
            "extraction_version": args.extraction_version,
            "model_version": args.model_version,
            "model_knowledge_cutoff": args.model_knowledge_cutoff,
            "license_record": args.license,
            "pit": {"enabled": bool(args.signals), "rule": "available_at < prediction_date"},
            "companyfacts": {"enabled": bool(args.companyfacts_dir), "source": "local JSON only"},
            "acceptance_delay_hours": args.acceptance_delay_hours,
        },
    )
    _write_json(manifest, manifest_path)
    print(f"Wrote {len(output)} rows to {output_path}")
    print(f"Wrote manifest to {manifest_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest", help="hash all files in a local raw directory")
    manifest.add_argument("--raw-dir", required=True)
    manifest.add_argument("--output")
    manifest.add_argument("--code-version", default=SCHEMA_VERSION)
    manifest.add_argument("--license", default=DEFAULT_LICENSE)
    manifest.set_defaults(func=command_manifest)

    audit = subparsers.add_parser("map-audit", help="audit ticker-to-CIK mapping coverage and ambiguity")
    audit.add_argument("--mapping", required=True)
    audit.add_argument("--output")
    audit.add_argument("--code-version", default=SCHEMA_VERSION)
    audit.add_argument("--license", default=DEFAULT_LICENSE)
    audit.set_defaults(func=command_map_audit)

    extract = subparsers.add_parser(
        "extract-mappings",
        help="extract exact historical DEI TradingSymbol evidence from local filing documents",
    )
    extract.add_argument("--metadata", required=True, help="local filing metadata table")
    extract.add_argument("--signals", required=True, help="local Signals universe table")
    extract.add_argument("--documents-dir", required=True, help="root directory for local filing documents")
    extract.add_argument("--output", required=True, help="mapping evidence table output")
    extract.add_argument("--manifest-output", help="manifest JSON output (defaults beside the output table)")
    extract.add_argument("--code-version", default=SCHEMA_VERSION)
    extract.add_argument("--license", default=DEFAULT_LICENSE)
    extract.set_defaults(func=command_extract_mappings)

    build = subparsers.add_parser("build-features", help="build filing or Signals PIT features")
    build.add_argument("--metadata", required=True, help="local filing metadata table")
    build.add_argument("--signals", help="optional local Signals parquet/CSV/JSON table")
    build.add_argument("--mapping", help="optional historical numerai_ticker to CIK table")
    build.add_argument("--documents-dir", help="optional root for local filing documents")
    build.add_argument(
        "--companyfacts-dir",
        help="optional directory of locally collected CIK*.json CompanyFacts files; enables XBRL PIT features",
    )
    build.add_argument("--output", required=True, help="feature parquet output")
    build.add_argument("--manifest-output", help="manifest JSON output (defaults beside parquet)")
    build.add_argument("--code-version", default=SCHEMA_VERSION)
    build.add_argument("--extraction-version", default=EXTRACTION_VERSION)
    build.add_argument("--model-version", default=MODEL_VERSION)
    build.add_argument("--model-knowledge-cutoff", help="required metadata for an NLP model, if one is used")
    build.add_argument(
        "--acceptance-delay-hours",
        type=int,
        default=24,
        help="fallback delay after acceptance when first_seen/available timestamps are absent",
    )
    build.add_argument("--license", default=DEFAULT_LICENSE)
    build.set_defaults(func=command_build_features)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
