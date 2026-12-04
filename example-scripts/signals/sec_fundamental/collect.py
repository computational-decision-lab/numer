"""Collect raw SEC submissions and CompanyFacts with retrieval provenance.

Set ``SEC_USER_AGENT`` to a project name and a monitored contact email before
running this module. No mailbox is created or provisioned by the collector.
"""

from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
import os
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

from sec_client import SECClient, SEC_DATA, TARGET_FORMS


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _normalize_cik(value: Any) -> tuple[int, str]:
    digits = str(value).strip().upper().removeprefix("CIK").lstrip("0") or "0"
    if not digits.isdigit():
        raise ValueError(f"Invalid CIK: {value!r}")
    number = int(digits)
    return number, f"{number:010d}"


def _load_ciks(values: Iterable[str] | None, cik_file: str | Path | None) -> list[int]:
    candidates = list(values or [])
    if cik_file:
        candidates.extend(
            line.strip()
            for line in Path(cik_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not candidates:
        raise ValueError("Provide at least one --cik or --cik-file")
    result: list[int] = []
    seen: set[int] = set()
    for candidate in candidates:
        number, _ = _normalize_cik(candidate)
        if number not in seen:
            result.append(number)
            seen.add(number)
    return result


def _day_key(value: Any) -> str:
    return str(value or "").replace("-", "")[:8]


def _json_object(response: Any) -> dict[str, Any]:
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object from {response.url}")
    return payload


def _read_provenance(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_raw(response: Any, path: Path, *, retrieved_at: str) -> dict[str, Any]:
    """Write exact response bytes and retain first-observed time for this hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(path.suffix + ".provenance.json")
    prior = _read_provenance(sidecar)
    digest = response.sha256
    first_seen_at = prior.get("first_seen_at") if prior.get("sha256") == digest else None
    first_seen_at = first_seen_at or getattr(response, "observed_at", None) or retrieved_at
    path.write_bytes(response.content)
    provenance = {
        "source_uri": response.url,
        "sha256": digest,
        "status_code": int(response.status_code),
        "first_seen_at": first_seen_at,
        "retrieved_at": retrieved_at,
        "from_cache": bool(response.from_cache),
    }
    sidecar.write_text(json.dumps(provenance, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return provenance


def _read_prior_filing_times(path: Path) -> dict[str, str]:
    prior: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            accession = row.get("accessionNumber")
            first_seen = row.get("first_seen_at")
            if accession and first_seen:
                prior[str(accession)] = str(first_seen)
    except (OSError, ValueError, TypeError):
        return {}
    return prior


def _read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object at {path}:{line_number}")
        records.append(row)
    return records


def _filing_key(row: dict[str, Any]) -> tuple[int, str]:
    cik, _ = _normalize_cik(row["cik"])
    return cik, str(row["accessionNumber"])


def _document_path_candidates(value: Any, output_dir: str | Path) -> list[Path]:
    """Resolve paths written by old and current collector runs."""
    if value is None or not str(value).strip():
        return []
    path = Path(str(value))
    candidates = [path]
    if not path.is_absolute():
        root = Path(output_dir)
        candidates.append(root / path)
        parts = path.parts
        if "documents" in parts:
            candidates.append(root.joinpath(*parts[parts.index("documents") :]))
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            unique.append(candidate)
            seen.add(key)
    return unique


def _has_verified_document(row: dict[str, Any], output_dir: str | Path) -> bool:
    document_path_value = row.get("document_path")
    expected_digest = row.get("document_sha256")
    if not document_path_value or not expected_digest:
        return False
    for path in _document_path_candidates(document_path_value, output_dir):
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            continue
        if digest != expected_digest:
            continue
        provenance = _read_provenance(path.with_suffix(path.suffix + ".provenance.json"))
        if provenance.get("sha256") == digest:
            return True
    return False


def collect_submissions(
    client: SECClient,
    cik: int | str,
    *,
    start: str | None,
    output_dir: str | Path,
) -> Path:
    """Collect raw submissions pages and filtered filing metadata JSONL."""
    cik_number, cik_padded = _normalize_cik(cik)
    if start:
        date.fromisoformat(start)
    root = Path(output_dir) / "submissions" / f"CIK{cik_padded}"
    raw_root = root / "raw"
    primary_url = f"{SEC_DATA}/submissions/CIK{cik_padded}.json"
    primary_response = client.get(primary_url)
    primary_payload = _json_object(primary_response)
    retrieved_at = _utc_now()
    source_by_accession: dict[str, tuple[str, dict[str, Any]]] = {}

    primary_path = raw_root / f"CIK{cik_padded}.json"
    primary_provenance = _write_raw(primary_response, primary_path, retrieved_at=retrieved_at)
    recent = primary_payload.get("filings", {}).get("recent", {})
    for accession in recent.get("accessionNumber", []):
        if accession:
            source_by_accession[str(accession)] = (primary_url, primary_provenance)

    start_key = _day_key(start) if start else None
    for page in primary_payload.get("filings", {}).get("files", []):
        name = str(page.get("name", ""))
        if not name or (start_key and _day_key(page.get("filingTo")) and _day_key(page["filingTo"]) < start_key):
            continue
        safe_name = Path(name).name
        if not re.fullmatch(r"CIK\d+-submissions-\d+\.json", safe_name):
            continue
        older_url = f"{SEC_DATA}/submissions/{safe_name}"
        response = client.get(older_url)
        payload = _json_object(response)
        page_retrieved_at = _utc_now()
        older_path = raw_root / safe_name
        provenance = _write_raw(response, older_path, retrieved_at=page_retrieved_at)
        accessions = payload.get("accessionNumber", [])
        for accession in accessions:
            if accession:
                source_by_accession[str(accession)] = (older_url, provenance)

    # SECClient owns target-form and start-date filtering; the calls above warm
    # its cache while preserving the exact raw pages and their provenance.
    frame = client.fetch_submissions(cik_number, start=start, forms=TARGET_FORMS)
    output_path = root / "filings.jsonl"
    prior_first_seen = _read_prior_filing_times(output_path)
    first_seen_values: list[str | None] = []
    retrieved_values: list[str | None] = []
    source_values: list[str | None] = []
    hash_values: list[str | None] = []
    cache_values: list[bool | None] = []
    for accession in frame.get("accessionNumber", pd.Series(dtype=object)):
        key = None if pd.isna(accession) else str(accession)
        source_uri, provenance = source_by_accession.get(key, (None, {})) if key else (None, {})
        first_seen_values.append(
            prior_first_seen.get(key) or provenance.get("first_seen_at") if key else provenance.get("first_seen_at")
        )
        retrieved_values.append(provenance.get("retrieved_at"))
        source_values.append(source_uri)
        hash_values.append(provenance.get("sha256"))
        cache_values.append(provenance.get("from_cache"))

    frame["first_seen_at"] = first_seen_values
    frame["metadata_retrieved_at"] = retrieved_values
    frame["metadata_source_uri"] = source_values
    frame["source_response_sha256"] = hash_values
    frame["retrieval_from_cache"] = cache_values
    acceptance = pd.to_datetime(frame.get("acceptanceDateTime"), utc=True, errors="coerce")
    filing_date = pd.to_datetime(frame.get("filingDate"), utc=True, errors="coerce")
    fallback = filing_date.dt.normalize() + pd.Timedelta(days=2)
    frame["conservative_available_at"] = acceptance + pd.Timedelta(hours=24)
    frame["conservative_available_at"] = frame["conservative_available_at"].fillna(fallback)
    root.mkdir(parents=True, exist_ok=True)
    frame.to_json(output_path, orient="records", lines=True, force_ascii=False, date_format="iso")
    return output_path


def collect_companyfacts(client: SECClient, cik: int | str, *, output_dir: str | Path) -> Path:
    """Download one raw CompanyFacts response and write its retrieval sidecar."""
    _, cik_padded = _normalize_cik(cik)
    url = f"{SEC_DATA}/api/xbrl/companyfacts/CIK{cik_padded}.json"
    response = client.get(url)
    _json_object(response)
    path = Path(output_dir) / "companyfacts" / f"CIK{cik_padded}.json"
    _write_raw(response, path, retrieved_at=_utc_now())
    return path


class _FilingIndexParser(HTMLParser):
    """Capture SEC filing-index rows to locate an earnings-release exhibit."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[tuple[str, str]] = []
        self._in_row = False
        self._in_anchor = False
        self._href = ""
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "tr":
            self._in_row = True
            self._href = ""
            self._text = []
        elif self._in_row and tag == "a":
            self._in_anchor = True
            self._href = attributes.get("href") or ""

    def handle_data(self, data: str) -> None:
        if self._in_row:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._in_anchor = False
        elif tag == "tr" and self._in_row:
            self.rows.append((" ".join(" ".join(self._text).split()), self._href))
            self._in_row = False


def _earnings_exhibit(index_html: str) -> str | None:
    parser = _FilingIndexParser()
    parser.feed(index_html)
    for row_text, href in parser.rows:
        if href and re.search(r"\bEX-99(?:\.|\b)", row_text, flags=re.I):
            return href
    return None


def collect_filing_documents(
    client: SECClient,
    metadata_path: str | Path,
    *,
    output_dir: str | Path,
    all_target_forms: bool = False,
    primary_documents: bool = False,
    start: str | None = None,
    end: str | None = None,
    limit: int | None = None,
) -> Path:
    """Download filing source documents; default scope is 8-K Item 2.02 only."""
    start_date = date.fromisoformat(start) if start else None
    end_date = date.fromisoformat(end) if end else None
    if start_date and end_date and start_date > end_date:
        raise ValueError("--start must be on or before --end")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive integer")

    metadata_path = Path(metadata_path)
    frame = pd.read_json(metadata_path, lines=True)
    required = {"cik", "accessionNumber", "form"}
    if not required.issubset(frame.columns):
        raise ValueError(f"metadata JSONL must contain {sorted(required)}")
    if not all_target_forms:
        items = frame.get("items", pd.Series("", index=frame.index)).fillna("").astype(str)
        frame = frame[
            frame["form"].astype(str).eq("8-K")
            & items.str.contains(r"(?:^|[,; ]+)2\.02(?:[,; ]|$)", regex=True)
        ].copy()

    if start_date or end_date:
        if "filingDate" not in frame:
            raise ValueError("Date filtering requires filingDate in the metadata JSONL")
        filing_dates = pd.to_datetime(frame["filingDate"], errors="coerce").dt.date
        if start_date:
            frame = frame[filing_dates >= start_date].copy()
            filing_dates = filing_dates.loc[frame.index]
        if end_date:
            frame = frame[filing_dates <= end_date].copy()
    if "filingDate" in frame:
        frame = frame.sort_values(
            ["filingDate", "cik", "accessionNumber"], kind="mergesort", na_position="last"
        )

    documents_root = Path(output_dir) / "documents"
    result_path = Path(output_dir) / "filing_documents.jsonl"
    manifest_by_key = {_filing_key(row): row for row in _read_jsonl_records(result_path)}
    downloaded = 0
    for row in frame.to_dict(orient="records"):
        cik_number, cik_padded = _normalize_cik(row["cik"])
        accession = str(row["accessionNumber"])
        key = (cik_number, accession)
        prior = manifest_by_key.get(key)
        if prior and _has_verified_document(prior, output_dir):
            continue
        if limit is not None and downloaded >= limit:
            continue

        compact = accession.replace("-", "")
        base_uri = f"https://www.sec.gov/Archives/edgar/data/{cik_number}/{compact}"
        primary = Path(str(row.get("primaryDocument") or "")).name
        if not primary:
            continue
        document_name = primary
        if (
            not primary_documents
            and str(row.get("form", "")).upper() == "8-K"
            and str(row.get("items", "")).find("2.02") >= 0
        ):
            index_response = client.get(f"{base_uri}/{accession}-index.htm")
            exhibit = _earnings_exhibit(index_response.text)
            if exhibit:
                document_name = Path(exhibit).name
        source_uri = f"{base_uri}/{document_name}"
        response = client.get(source_uri)
        retrieved_at = _utc_now()
        path = documents_root / f"CIK{cik_padded}" / compact / document_name
        provenance = _write_raw(response, path, retrieved_at=retrieved_at)
        manifest_by_key[key] = {
            **row,
            "document_path": str(path),
            "document_source_uri": source_uri,
            "document_sha256": provenance["sha256"],
            "document_first_seen_at": provenance["first_seen_at"],
            "document_retrieved_at": retrieved_at,
        }
        downloaded += 1

    result_path.parent.mkdir(parents=True, exist_ok=True)
    output_rows = sorted(
        manifest_by_key.values(),
        key=lambda item: (
            str(item.get("filingDate") or ""),
            _filing_key(item),
        ),
    )
    temporary_path = result_path.with_suffix(result_path.suffix + ".tmp")
    try:
        pd.DataFrame(output_rows).to_json(
            temporary_path, orient="records", lines=True, force_ascii=False
        )
        os.replace(temporary_path, result_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return result_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("collect-submissions", "collect-companyfacts", "collect-documents"):
        command = commands.add_parser(name)
        command.add_argument("--cik", action="append", help="CIK; repeat to collect multiple companies")
        command.add_argument("--cik-file", help="UTF-8 file with one CIK per line")
        command.add_argument("--output-dir", required=True, help="Directory for raw SEC data and manifests")
        if name == "collect-submissions":
            command.add_argument("--start", help="Earliest filing date (YYYY-MM-DD)")
        elif name == "collect-documents":
            command.add_argument("--metadata", required=True, help="filings.jsonl from collect-submissions")
            command.add_argument("--start", help="Earliest filing date to collect (YYYY-MM-DD, inclusive)")
            command.add_argument("--end", help="Latest filing date to collect (YYYY-MM-DD, inclusive)")
            command.add_argument(
                "--limit",
                type=int,
                help="Maximum new documents to download in this run; verified existing files are skipped",
            )
            command.add_argument(
                "--all-target-forms",
                action="store_true",
                help="download primary documents for all target forms instead of only 8-K Item 2.02",
            )
            command.add_argument(
                "--primary-documents",
                action="store_true",
                help="download each filing's primary document, including 8-K primary filings rather than exhibits",
            )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        ciks = [] if args.command == "collect-documents" else _load_ciks(args.cik, args.cik_file)
        # SECClient validates that this is a descriptive User-Agent with a
        # contact email and uses a process-wide limiter capped at 8 req/s.
        client = SECClient(
            user_agent=os.environ.get("SEC_USER_AGENT"),
            cache_dir=Path(args.output_dir) / ".sec-cache",
        )
        if args.command == "collect-documents":
            output = collect_filing_documents(
                client,
                args.metadata,
                output_dir=args.output_dir,
                all_target_forms=args.all_target_forms,
                primary_documents=args.primary_documents,
                start=args.start,
                end=args.end,
                limit=args.limit,
            )
            print(output)
            return 0
        for cik in ciks:
            if args.command == "collect-submissions":
                output = collect_submissions(client, cik, start=args.start, output_dir=args.output_dir)
            elif args.command == "collect-companyfacts":
                output = collect_companyfacts(client, cik, output_dir=args.output_dir)
            else:
                output = collect_filing_documents(
                    client,
                    args.metadata,
                    output_dir=args.output_dir,
                    all_target_forms=args.all_target_forms,
                    primary_documents=args.primary_documents,
                    start=args.start,
                    end=args.end,
                    limit=args.limit,
                )
            print(output)
    except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
        print(f"SEC collection failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
