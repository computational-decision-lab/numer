"""Convert the existing SEC US101 archive into strict finite PIT intervals.

The archived cohort already contains raw filing documents, DEI evidence, and
CompanyFacts snapshots.  Its legacy mapping intentionally uses open-ended
intervals; this adapter creates a new, bounded artifact for the frozen P0
support.  It never edits the archive and never infers a date before the first
public DEI evidence.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from competition.sec_mapping_contract import validate_mapping


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "example-scripts/signals/sec_fundamental/raw/sec-expanded-us100-annual"
DEFAULT_SUPPORT = ROOT / "local_research/neutralized_followup_evidence_20261112/SEC_REQUIRED_TICKERS.csv"
DEFAULT_OUT = ROOT / "local_research/sec_data_completion_20261113"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _resolve_document(raw_root: Path, documents: pd.DataFrame, accession: str) -> tuple[Path, str]:
    rows = documents.loc[documents.accessionNumber.astype(str).eq(str(accession))]
    if len(rows) != 1:
        raise ValueError(f"expected one filing document for accession {accession}, got {len(rows)}")
    row = rows.iloc[0]
    candidate = Path(str(row.document_path))
    prefix = Path("signals/sec_fundamental/raw")
    if not candidate.is_absolute() and candidate.parts[: len(prefix.parts)] == prefix.parts:
        candidate = raw_root.parent / candidate.relative_to(prefix)
    elif not candidate.is_absolute():
        candidate = raw_root / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    expected = str(row.document_sha256)
    actual = sha256(candidate)
    if actual != expected:
        raise ValueError(f"document hash mismatch for {accession}: {candidate}")
    return candidate, actual


def build_strict_mapping(raw_root: Path, support_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    evidence_path = raw_root / "dei-annual-evidence.parquet"
    documents_path = raw_root / "filing_documents.jsonl"
    legacy_mapping_path = raw_root / "resolved-us-mapping.parquet"
    for path in (evidence_path, documents_path, legacy_mapping_path, support_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    evidence = pd.read_parquet(evidence_path)
    documents = pd.read_json(documents_path, lines=True)
    legacy = pd.read_parquet(legacy_mapping_path)
    support = pd.read_csv(support_path, dtype={"numerai_ticker": "string"})
    support["last_required_date"] = pd.to_datetime(support.last_required_date, utc=True).dt.normalize()
    required_end = dict(zip(support.numerai_ticker.astype(str), support.last_required_date + pd.Timedelta(days=1)))
    resolved = set(legacy.loc[legacy.status.astype(str).str.lower().eq("resolved"), "numerai_ticker"].astype(str))
    evidence = evidence.loc[
        evidence.numerai_ticker.astype(str).isin(resolved)
        & evidence.mapping_status.astype(str).str.lower().eq("candidate")
    ].copy()
    evidence["public_at"] = pd.to_datetime(evidence.valid_from, utc=True, errors="raise")
    evidence = evidence.sort_values(["numerai_ticker", "public_at", "evidence_accession_number"], kind="mergesort")
    records: list[dict[str, Any]] = []
    skipped_after_support = 0
    for ticker, group in evidence.groupby("numerai_ticker", sort=True):
        ticker = str(ticker)
        if ticker not in required_end:
            continue
        group = group.drop_duplicates(["numerai_ticker", "public_at", "evidence_accession_number"], keep="first")
        group = group.loc[group.public_at < required_end[ticker]].reset_index(drop=True)
        if group.empty:
            continue
        for index, row in group.iterrows():
            public_at = pd.Timestamp(row.public_at).tz_convert("UTC")
            if index + 1 < len(group):
                valid_to = pd.Timestamp(group.iloc[index + 1].public_at).tz_convert("UTC")
            else:
                valid_to = pd.Timestamp(required_end[ticker]).tz_convert("UTC")
            if valid_to <= public_at:
                raise ValueError(f"non-positive interval for {ticker} {row.evidence_accession_number}")
            document, document_sha = _resolve_document(raw_root, documents, str(row.evidence_accession_number))
            records.append(
                {
                    "mapping_id": f"{ticker}|{row.evidence_accession_number}",
                    "numerai_ticker": ticker,
                    "cik": str(row.cik),
                    "valid_from": public_at,
                    "valid_to": valid_to,
                    "public_at": public_at,
                    "source_path": str(document),
                    "source_sha256": document_sha,
                    "evidence_accession_number": str(row.evidence_accession_number),
                    "evidence_source_uri": str(row.evidence_source_uri),
                    "evidence_acceptance_datetime": pd.Timestamp(row.evidence_acceptance_datetime).tz_convert("UTC"),
                    "evidence_type": str(row.evidence_type),
                }
            )
        skipped_after_support += int((pd.to_datetime(group.public_at, utc=True) >= required_end[ticker]).sum())
    mapping = pd.DataFrame(records)
    contract_columns = ["mapping_id", "numerai_ticker", "cik", "valid_from", "valid_to", "public_at", "source_path", "source_sha256"]
    checked = validate_mapping(mapping[contract_columns], evidence_root=ROOT)
    metadata = {
        "version": "strict-sec-cohort-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(raw_root),
        "raw_source_hashes": {
            str(evidence_path): sha256(evidence_path),
            str(documents_path): sha256(documents_path),
            str(legacy_mapping_path): sha256(legacy_mapping_path),
            str(support_path): sha256(support_path),
        },
        "legacy_mapping_rows": int(len(legacy)),
        "resolved_tickers": int(len(resolved)),
        "strict_interval_rows": int(len(checked)),
        "strict_interval_tickers": int(checked.numerai_ticker.nunique()),
        "strict_interval_ciks": int(checked.cik.nunique()),
        "required_support_end_bounded": True,
        "skipped_evidence_after_ticker_support_end": skipped_after_support,
        "selection_eligible": False,
        "training_performed": False,
        "submission_performed": False,
        "note": "Intervals are valid only for the frozen P0 support dates and begin at conservative DEI public evidence. They do not establish full Classic coverage or prove a ticker was unchanged before the first evidence.",
    }
    return mapping, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--support", type=Path, default=DEFAULT_SUPPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / "STRICT_MAPPING.parquet", output / "STRICT_MAPPING.csv", output / "STRICT_MAPPING_METADATA.json"]
    if any(path.exists() for path in paths):
        raise FileExistsError("refusing to overwrite strict cohort outputs")
    mapping, metadata = build_strict_mapping(args.raw_root, args.support)
    mapping.to_parquet(paths[0], index=False)
    mapping.to_csv(paths[1], index=False)
    metadata["mapping_parquet_sha256"] = sha256(paths[0])
    metadata["mapping_csv_sha256"] = sha256(paths[1])
    _json(paths[2], metadata)
    print(json.dumps({"output_dir": str(output), **metadata}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
