"""Audit the bounded US101 SEC cohort and build an accession-level facts table.

The audit is local-only.  It never fetches filings, infers ticker identity, reads
Numerai targets, or trains a model.  A strict interval is accepted only when its
DEI evidence row, filing metadata row, source document bytes, and hash agree.
CompanyFacts observations are retained at accession level, but are eligible for
PIT use only when the accession can be joined to filing acceptance metadata.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "example-scripts/signals/sec_fundamental/raw/sec-expanded-us100-annual"
DEFAULT_FACTS = ROOT / "example-scripts/signals/sec_fundamental/raw/sec-expanded-us100/companyfacts"
DEFAULT_MAPPING = ROOT / "local_research/sec_data_completion_20261113/STRICT_MAPPING.parquet"
DEFAULT_OUTPUT = ROOT / "local_research/sec_data_completion_20261113/strict_audit"
DEFAULT_SUPPORT = ROOT / "local_research/neutralized_followup_evidence_20261112/SEC_REQUIRED_TICKERS.csv"
DEFAULT_FILINGS = (
    ROOT / "example-scripts/signals/sec_fundamental/raw/sec-expanded-us100/all-filings.jsonl",
    ROOT / "example-scripts/signals/sec_fundamental/raw/sec-expanded-us100-annual/filing_documents.jsonl",
)
DEFAULT_SUBMISSIONS_ROOT = ROOT / "example-scripts/signals/sec_fundamental/raw/sec-expanded-us100/submissions"

CONCEPTS = {
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "GrossProfit",
    "NetCashProvidedByUsedInOperatingActivities",
    "OperatingIncomeLoss",
    "ProfitLoss",
    "NetIncomeLoss",
}


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cik_text(value: Any) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit() or int(text) <= 0:
        raise ValueError(f"invalid CIK: {value!r}")
    return text.zfill(10)


def accession_text(value: Any) -> str:
    text = str(value).strip()
    if not text or text.lower() == "nan":
        raise ValueError(f"invalid accession: {value!r}")
    return text


def utc(value: Any) -> pd.Timestamp:
    parsed = pd.to_datetime(value, errors="raise", utc=True)
    return pd.Timestamp(parsed)


def first_text(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value
    return None


def _resolve_document(document_path: Any, raw_root: Path) -> Path:
    path = Path(str(document_path))
    if path.is_absolute():
        return path.resolve()
    prefix = Path("signals/sec_fundamental/raw")
    if path.parts[: len(prefix.parts)] == prefix.parts:
        return (raw_root.parent / path.relative_to(prefix)).resolve()
    return (raw_root / path).resolve()


def _load_filing_metadata(paths: tuple[Path, ...]) -> pd.DataFrame:
    """Merge local filing indexes, preferring rows with retained document bytes.

    ``all-filings.jsonl`` supplies 10-Q/10-K acceptance metadata while the
    annual document index adds byte paths and hashes for the bounded raw cohort.
    The two indexes overlap on annual filings, so accession/CIK is the stable
    deduplication key.
    """
    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_json(path, lines=True)
        frame["filing_metadata_source_path"] = str(path)
        frames.append(frame)
    filings = pd.concat(frames, ignore_index=True, sort=False)
    filings["normalized_accession"] = filings.accessionNumber.map(accession_text)
    filings["normalized_cik"] = filings.cik.map(cik_text)
    filings["_has_document"] = filings.document_path.notna() & filings.document_sha256.notna()
    filings = filings.sort_values(
        ["_has_document", "normalized_cik", "normalized_accession"],
        ascending=[False, True, True],
        kind="stable",
    ).drop_duplicates(["normalized_cik", "normalized_accession"], keep="first")
    return filings.reset_index(drop=True)


def _verified_submission_filing_metadata(root: Path) -> pd.DataFrame:
    """Read cached SEC submissions rows only when their raw response verifies.

    The normalized ``filings.jsonl`` rows point back to a response SHA-256.
    Each row is admitted only when that digest matches a local raw response with
    a valid SEC submissions provenance sidecar. This verifies acceptance
    metadata, not CompanyFacts value extraction from the filing bytes.
    """
    if not root.is_dir():
        raise FileNotFoundError(root)
    records: list[dict[str, Any]] = []
    for cik_dir in sorted(root.glob("CIK*")):
        if not cik_dir.is_dir():
            continue
        cik = cik_text(cik_dir.name.removeprefix("CIK"))
        for raw_path in sorted((cik_dir / "raw").glob("*.json")):
            sidecar_path = raw_path.with_suffix(raw_path.suffix + ".provenance.json")
            if not sidecar_path.is_file():
                continue
            try:
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                raw_digest = sha256(raw_path)
            except (OSError, ValueError, TypeError):
                continue
            source_uri = str(sidecar.get("source_uri", ""))
            if (
                sidecar.get("status_code") == 200
                and sidecar.get("sha256") == raw_digest
                and source_uri == f"https://data.sec.gov/submissions/{raw_path.name}"
            ):
                try:
                    response = json.loads(raw_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, TypeError):
                    continue
                if isinstance(response.get("accessionNumber"), list):
                    columns = response
                else:
                    columns = response.get("filings", {}).get("recent", {})
                accessions = columns.get("accessionNumber", [])
                response_rows: dict[str, dict[str, Any]] = {}
                for index, accession in enumerate(accessions):
                    response_rows[str(accession)] = {
                        name: (
                            columns[name][index]
                            if isinstance(columns.get(name), list) and index < len(columns[name])
                            else None
                        )
                        for name in ("form", "filingDate", "reportDate", "acceptanceDateTime")
                    }
                    response_rows[str(accession)]["accessionNumber"] = str(accession)
                for source_row in response_rows.values():
                    if not source_row.get("accessionNumber") or not source_row.get("form") or not source_row.get("filingDate"):
                        continue
                    try:
                        acceptance = utc(source_row.get("acceptanceDateTime"))
                    except (TypeError, ValueError, pd.errors.ParserError):
                        continue
                    raw_record = dict(source_row)
                    raw_record["cik"] = int(cik)
                    raw_record["conservative_available_at"] = (
                        acceptance + pd.Timedelta(hours=24)
                    ).isoformat().replace("+00:00", "Z")
                    raw_record["source_response_sha256"] = raw_digest
                    raw_record["metadata_source_uri"] = source_uri
                    raw_record["metadata_retrieved_at"] = sidecar.get("retrieved_at")
                    raw_record["filing_metadata_source_path"] = str(raw_path)
                    raw_record["metadata_provenance_verified"] = True
                    records.append(raw_record)
    if not records:
        return pd.DataFrame()
    verified = pd.DataFrame(records)
    key = [verified.cik.map(cik_text), verified.accessionNumber.map(accession_text)]
    verified["normalized_cik"] = key[0]
    verified["normalized_accession"] = key[1]
    metadata_columns = ["form", "filingDate", "reportDate", "acceptanceDateTime", "conservative_available_at"]
    conflicts = (
        verified.groupby(["normalized_cik", "normalized_accession"], dropna=False)[metadata_columns]
        .nunique(dropna=False)
        .gt(1)
        .any(axis=1)
    )
    conflicting_keys = set(conflicts[conflicts].index.tolist())
    if conflicting_keys:
        mask = pd.MultiIndex.from_frame(verified[["normalized_cik", "normalized_accession"]]).isin(conflicting_keys)
        verified = verified.loc[~mask].copy()
    return verified.drop_duplicates(["normalized_cik", "normalized_accession"], keep="first").reset_index(drop=True)


def load_sources(
    raw_root: Path,
    mapping_path: Path,
    support_path: Path,
    filing_paths: tuple[Path, ...] = DEFAULT_FILINGS,
    submissions_root: Path | None = DEFAULT_SUBMISSIONS_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mapping = pd.read_parquet(mapping_path)
    evidence = pd.read_parquet(raw_root / "dei-annual-evidence.parquet")
    filing_frames = [_load_filing_metadata(filing_paths)]
    if submissions_root is not None:
        submissions = _verified_submission_filing_metadata(submissions_root)
        if not submissions.empty:
            filing_frames.append(submissions)
    filings = pd.concat(filing_frames, ignore_index=True, sort=False)
    filings["normalized_accession"] = filings.accessionNumber.map(accession_text)
    filings["normalized_cik"] = filings.cik.map(cik_text)
    if "metadata_provenance_verified" in filings.columns:
        filings["metadata_provenance_verified"] = filings["metadata_provenance_verified"].eq(True)
    else:
        filings["metadata_provenance_verified"] = False
    filings["_has_document"] = filings.document_path.notna() & filings.document_sha256.notna()
    # Keep the strongest acceptance provenance while retaining document bytes
    # from an overlapping annual index row.  A raw submissions row can be more
    # trustworthy for the timestamp but carries no filing bytes; dropping one
    # or the other would either lose PIT provenance or break the byte audit.
    keys = ["normalized_cik", "normalized_accession"]
    filings = filings.sort_values(
        keys + ["metadata_provenance_verified", "_has_document"],
        ascending=[True, True, False, False],
        kind="stable",
    )
    selected = filings.drop_duplicates(keys, keep="first").copy()
    document_rows = (
        filings.loc[filings["_has_document"]]
        .drop_duplicates(keys, keep="first")
        .set_index(keys)
    )
    selected = selected.set_index(keys)
    for column in ("document_path", "document_sha256", "document_source_uri"):
        if column in document_rows.columns:
            if column in selected.columns:
                selected[column] = selected[column].fillna(document_rows[column])
            else:
                selected[column] = document_rows[column]
    filings = selected.reset_index()
    support = pd.read_csv(support_path, dtype={"numerai_ticker": "string"})
    needed = {"mapping_id", "numerai_ticker", "cik", "valid_from", "valid_to", "public_at", "source_path", "source_sha256", "evidence_accession_number"}
    missing = needed.difference(mapping.columns)
    if missing:
        raise ValueError(f"strict mapping missing columns: {sorted(missing)}")
    for frame, columns, name in (
        (evidence, {"numerai_ticker", "cik", "valid_from", "evidence_accession_number", "evidence_document_sha256"}, "DEI evidence"),
        (filings, {"cik", "accessionNumber", "acceptanceDateTime", "conservative_available_at", "document_path", "document_sha256"}, "filing metadata"),
        (support, {"numerai_ticker", "last_required_date"}, "support"),
    ):
        missing = columns.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {sorted(missing)}")
    return mapping, evidence, filings, support


def audit_mapping_rows(mapping: pd.DataFrame, evidence: pd.DataFrame, filings: pd.DataFrame, support: pd.DataFrame, raw_root: Path) -> pd.DataFrame:
    evidence = evidence.copy()
    filings = filings.copy()
    support_end = dict(zip(support.numerai_ticker.astype(str), pd.to_datetime(support.last_required_date, utc=True).dt.normalize() + pd.Timedelta(days=1)))
    evidence["normalized_accession"] = evidence.evidence_accession_number.map(accession_text)
    filings["normalized_accession"] = filings.accessionNumber.map(accession_text)
    filings["normalized_cik"] = filings.cik.map(cik_text)
    evidence["normalized_cik"] = evidence.cik.map(cik_text)
    filing_groups = {(str(row.normalized_cik), str(row.normalized_accession)): row for row in filings.itertuples(index=False)}
    evidence_groups = {(str(row.numerai_ticker), str(row.normalized_cik), str(row.normalized_accession)): row for row in evidence.itertuples(index=False)}
    rows: list[dict[str, Any]] = []
    for row in mapping.itertuples(index=False):
        ticker = str(row.numerai_ticker)
        cik = cik_text(row.cik)
        accession = accession_text(row.evidence_accession_number)
        source = Path(str(row.source_path)).resolve()
        expected_hash = str(row.source_sha256)
        evidence_row = evidence_groups.get((ticker, cik, accession))
        filing_row = filing_groups.get((cik, accession))
        document_exists = source.is_file()
        document_hash = sha256(source) if document_exists else None
        hash_ok = document_exists and document_hash == expected_hash
        evidence_hash = str(getattr(evidence_row, "evidence_document_sha256", "")) if evidence_row is not None else None
        evidence_match = evidence_row is not None and evidence_hash == expected_hash
        filing_doc = _resolve_document(getattr(filing_row, "document_path", ""), raw_root) if filing_row is not None else None
        filing_doc_exists = bool(filing_doc and filing_doc.is_file())
        filing_doc_hash = sha256(filing_doc) if filing_doc_exists else None
        filing_hash_ok = filing_doc_exists and filing_doc_hash == expected_hash and str(getattr(filing_row, "document_sha256", "")) == expected_hash
        acceptance = utc(filing_row.acceptanceDateTime) if filing_row is not None else pd.NaT
        available = utc(filing_row.conservative_available_at) if filing_row is not None else pd.NaT
        acceptance_plus_24 = acceptance + pd.Timedelta(hours=24) if pd.notna(acceptance) else pd.NaT
        evidence_public = utc(getattr(evidence_row, "valid_from")) if evidence_row is not None else pd.NaT
        public = utc(row.public_at)
        support_bound = support_end.get(ticker, pd.NaT)
        checks = {
            "mapping_document_hash_ok": hash_ok,
            "evidence_row_match": evidence_match,
            "filing_metadata_match": filing_row is not None and str(getattr(filing_row, "normalized_cik", "")) == cik,
            "filing_document_hash_ok": filing_hash_ok,
            "public_at_matches_evidence": pd.notna(evidence_public) and public == evidence_public,
            "public_at_matches_available": pd.notna(available) and public == available,
            "available_is_acceptance_plus_24h": pd.notna(acceptance_plus_24) and available == acceptance_plus_24,
            "public_before_support_end": pd.notna(support_bound) and public < support_bound,
            "interval_positive": utc(row.valid_to) > public,
        }
        status = "verified" if all(checks.values()) else "blocked:" + ",".join(key for key, value in checks.items() if not value)
        rows.append(
            {
                "mapping_id": str(row.mapping_id),
                "numerai_ticker": ticker,
                "cik": cik,
                "evidence_accession": accession,
                "valid_from": public.isoformat(),
                "valid_to": utc(row.valid_to).isoformat(),
                "source_path": str(source),
                "source_sha256": expected_hash,
                "actual_document_sha256": document_hash,
                "filing_document_path": str(filing_doc) if filing_doc else None,
                "filing_document_sha256": filing_doc_hash,
                "acceptance_datetime": acceptance.isoformat() if pd.notna(acceptance) else None,
                "available_at": available.isoformat() if pd.notna(available) else None,
                "row_status": status,
                **checks,
            }
        )
    return pd.DataFrame(rows)


def _facts_provenance(path: Path, cik: str) -> dict[str, Any]:
    status: dict[str, Any] = {"cik": cik, "path": str(path), "exists": path.is_file(), "sha256": None, "hash_ok": False, "sidecar_ok": False, "schema_ok": False, "cik_ok": False, "reason": None}
    if not path.is_file():
        status["reason"] = "missing_companyfacts"
        return status
    body = path.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    status["sha256"] = digest
    try:
        payload = json.loads(body)
        sidecar = json.loads(path.with_suffix(path.suffix + ".provenance.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        status["reason"] = f"invalid_json_or_sidecar:{type(exc).__name__}"
        return status
    status["hash_ok"] = sidecar.get("sha256") == digest
    status["sidecar_ok"] = bool(status["hash_ok"] and sidecar.get("status_code") == 200 and sidecar.get("source_uri") == f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
    status["schema_ok"] = isinstance(payload, dict) and isinstance(payload.get("facts"), dict) and isinstance(payload.get("entityName"), str)
    status["cik_ok"] = isinstance(payload, dict) and cik_text(payload.get("cik")) == cik
    if not all(status[key] for key in ("hash_ok", "sidecar_ok", "schema_ok", "cik_ok")):
        status["reason"] = "provenance_or_schema_failure"
    return status


def build_accession_facts(facts_root: Path, ciks: list[str], filings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    filings = filings.copy()
    filings["normalized_accession"] = filings.accessionNumber.map(accession_text)
    filings["normalized_cik"] = filings.cik.map(cik_text)
    filing_index = {(str(row.normalized_cik), str(row.normalized_accession)): row for row in filings.itertuples(index=False)}
    provenance_rows: list[dict[str, Any]] = []
    fact_rows: list[dict[str, Any]] = []
    for cik in sorted(set(ciks)):
        path = facts_root / f"CIK{cik}.json"
        prov = _facts_provenance(path, cik)
        provenance_rows.append(prov)
        if not (prov["schema_ok"] and prov["cik_ok"]):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        facts = payload.get("facts", {})
        for namespace, concepts in facts.items():
            if not isinstance(concepts, dict):
                continue
            for concept, definition in concepts.items():
                if concept not in CONCEPTS or not isinstance(definition, dict):
                    continue
                units = definition.get("units", {})
                if not isinstance(units, dict):
                    continue
                for unit, observations in units.items():
                    if not isinstance(observations, list):
                        continue
                    for observation in observations:
                        if not isinstance(observation, dict) or observation.get("val") is None:
                            continue
                        accession = observation.get("accn") or observation.get("accessionNumber")
                        key = (cik, str(accession)) if accession else None
                        filing = filing_index.get(key) if key else None
                        acceptance = utc(filing.acceptanceDateTime) if filing is not None else pd.NaT
                        available = utc(filing.conservative_available_at) if filing is not None else pd.NaT
                        fact_rows.append(
                            {
                                "cik": cik,
                                "namespace": namespace,
                                "concept": concept,
                                "unit": str(unit),
                                "value": observation.get("val"),
                                "start": observation.get("start"),
                                "end": observation.get("end"),
                                "filed": observation.get("filed"),
                                "form": observation.get("form"),
                                "frame": observation.get("frame"),
                                "accession": str(accession) if accession else None,
                                "filing_metadata_present": filing is not None,
                                "acceptance_datetime": acceptance.isoformat() if pd.notna(acceptance) else None,
                                "available_at": available.isoformat() if pd.notna(available) else None,
                                "filing_document_path": getattr(filing, "document_path", None) if filing is not None else None,
                                "filing_document_sha256": getattr(filing, "document_sha256", None) if filing is not None else None,
                                "filing_source_uri": first_text(
                                    getattr(filing, "document_source_uri", None),
                                    getattr(filing, "source_uri", None),
                                    getattr(filing, "metadata_source_uri", None),
                                ) if filing is not None else None,
                                "filing_metadata_source_path": getattr(filing, "filing_metadata_source_path", None) if filing is not None else None,
                                "metadata_response_sha256": getattr(filing, "source_response_sha256", None) if filing is not None else None,
                                "metadata_provenance_verified": bool(getattr(filing, "metadata_provenance_verified", False)) if filing is not None else False,
                                # No fact is certified against accession bytes
                                # by the aggregate CompanyFacts snapshot alone.
                                "version_verified": False,
                                "pit_lineage_status": "acceptance_metadata_joined" if filing is not None else "blocked_missing_filing_metadata",
                                "companyfacts_path": str(path),
                                "companyfacts_sha256": prov["sha256"],
                            }
                        )
    facts = pd.DataFrame(fact_rows)
    if not facts.empty:
        facts = facts.drop_duplicates().reset_index(drop=True)
    return pd.DataFrame(provenance_rows), facts


def audit(
    raw_root: Path = DEFAULT_RAW,
    facts_root: Path = DEFAULT_FACTS,
    mapping_path: Path = DEFAULT_MAPPING,
    support_path: Path = DEFAULT_SUPPORT,
    filing_paths: tuple[Path, ...] = DEFAULT_FILINGS,
    submissions_root: Path | None = DEFAULT_SUBMISSIONS_ROOT,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mapping, evidence, filings, support = load_sources(raw_root, mapping_path, support_path, filing_paths, submissions_root)
    mapping_audit = audit_mapping_rows(mapping, evidence, filings, support, raw_root)
    ciks = sorted(set(mapping.cik.map(cik_text)))
    facts_provenance, accession_facts = build_accession_facts(facts_root, ciks, filings)
    facts_by_accession = accession_facts.groupby(["cik", "accession"], dropna=False).agg(
        fact_rows=("concept", "size"),
        acceptance_metadata_joined=("pit_lineage_status", lambda values: bool((values == "acceptance_metadata_joined").all())),
    ).reset_index() if not accession_facts.empty else pd.DataFrame(columns=["cik", "accession", "fact_rows", "lineage_verified"])
    missing_facts = (
        accession_facts.loc[accession_facts.pit_lineage_status.eq("blocked_missing_filing_metadata")].copy()
        if not accession_facts.empty
        else pd.DataFrame()
    )
    missing_accessions = (
        missing_facts.groupby(["cik", "accession"], dropna=False)
        .agg(
            fact_rows=("concept", "size"),
            forms=("form", lambda values: ",".join(sorted(set(values.dropna().astype(str))))),
            filed_dates=("filed", lambda values: ",".join(sorted(set(values.dropna().astype(str))))),
            concepts=("concept", lambda values: ",".join(sorted(set(values.dropna().astype(str))))),
            first_period_start=("start", lambda values: min((str(value) for value in values.dropna()), default="")),
            last_period_end=("end", lambda values: max((str(value) for value in values.dropna()), default="")),
            companyfacts_sha256=("companyfacts_sha256", "first"),
        )
        .reset_index()
        if not missing_facts.empty
        else pd.DataFrame(
            columns=[
                "cik",
                "accession",
                "fact_rows",
                "forms",
                "filed_dates",
                "concepts",
                "first_period_start",
                "last_period_end",
                "companyfacts_sha256",
            ]
        )
    )
    unique_missing = missing_facts[["cik", "accession", "form"]].drop_duplicates() if not missing_facts.empty else pd.DataFrame()
    missing_by_form = {
        str(form): int(count)
        for form, count in unique_missing.groupby("form", dropna=False).size().items()
    } if not unique_missing.empty else {}
    filing_dates = pd.to_datetime(filings.get("filingDate"), errors="coerce", utc=True).dropna()
    missing_filed_dates = (
        pd.to_datetime(missing_facts.get("filed"), errors="coerce", utc=True).dropna()
        if not missing_facts.empty
        else pd.Series(dtype="datetime64[ns, UTC]")
    )
    summary = {
        "version": "strict-sec-cohort-audit-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "network_access": False,
        "labels_read": False,
        "training_performed": False,
        "submission_performed": False,
        "mapping_rows": int(len(mapping)),
        "mapping_tickers": int(mapping.numerai_ticker.nunique()),
        "mapping_ciks": int(mapping.cik.map(cik_text).nunique()),
        "mapping_rows_verified": int(mapping_audit.row_status.eq("verified").sum()),
        "mapping_rows_blocked": int((~mapping_audit.row_status.eq("verified")).sum()),
        "mapping_status_counts": mapping_audit.row_status.value_counts().to_dict(),
        "facts_ciks": int(len(facts_provenance)),
        "facts_provenance_complete": int(facts_provenance[["hash_ok", "sidecar_ok", "schema_ok", "cik_ok"]].all(axis=1).sum()) if not facts_provenance.empty else 0,
        "facts_provenance_blocked": int((~facts_provenance[["hash_ok", "sidecar_ok", "schema_ok", "cik_ok"]].all(axis=1)).sum()) if not facts_provenance.empty else 0,
        "accession_fact_rows": int(len(accession_facts)),
        "accession_fact_keys": int(len(facts_by_accession)),
        "filing_metadata_sources": [str(path) for path in filing_paths],
        "submissions_root": str(submissions_root) if submissions_root is not None else None,
        "filing_metadata_rows": int(len(filings)),
        "filing_metadata_accessions": int(filings[["normalized_cik", "normalized_accession"]].drop_duplicates().shape[0]),
        "submission_metadata_verified_accessions": int(
            filings.loc[filings["metadata_provenance_verified"], ["normalized_cik", "normalized_accession"]]
            .drop_duplicates()
            .shape[0]
        ),
        "submission_metadata_verified_source_files": int(
            filings.loc[filings["metadata_provenance_verified"], "filing_metadata_source_path"].nunique()
        ),
        "accession_keys_with_filing_metadata": int(facts_by_accession.acceptance_metadata_joined.sum()) if not facts_by_accession.empty else 0,
        "accession_keys_blocked_missing_filing_metadata": int((~facts_by_accession.acceptance_metadata_joined).sum()) if not facts_by_accession.empty else 0,
        "accession_fact_rows_version_verified": int(accession_facts.version_verified.sum()) if not accession_facts.empty else 0,
        "fact_rows_blocked_missing_filing_metadata": int(len(missing_facts)),
        "blocked_accessions_by_form": missing_by_form,
        "filing_metadata_filing_date_range": [filing_dates.min().date().isoformat(), filing_dates.max().date().isoformat()] if not filing_dates.empty else [],
        "blocked_companyfacts_filed_date_range": [missing_filed_dates.min().date().isoformat(), missing_filed_dates.max().date().isoformat()] if not missing_filed_dates.empty else [],
        "concept_counts": accession_facts.concept.value_counts().to_dict() if not accession_facts.empty else {},
        "gates": {
            "strict_mapping_evidence_complete": bool(mapping_audit.row_status.eq("verified").all()),
            "companyfacts_provenance_complete": bool(not facts_provenance.empty and facts_provenance[["hash_ok", "sidecar_ok", "schema_ok", "cik_ok"]].all(axis=1).all()),
            "all_accession_facts_have_filing_acceptance_metadata": bool(not facts_by_accession.empty and facts_by_accession.acceptance_metadata_joined.all()),
            "accession_fact_versions_verified_against_filing_bytes": bool(not accession_facts.empty and accession_facts.version_verified.all()),
            "quarterly_feature_ready": False,
            "selection_eligible": False,
        },
        "decision": "STRICT_RAW_AUDIT_COMPLETE_FEATURE_BUILD_BLOCKED",
        "blockers": [
            "CompanyFacts snapshots are point-in-time retrieval snapshots; only accession rows joined to local filing acceptance metadata can be used for PIT features.",
            "The bounded cohort begins at first DEI evidence and does not establish issuer identity before that evidence date.",
            "Quarterly revenue requires a verified fiscal calendar and standalone-quarter selection beyond this raw accession audit.",
            "The cohort is 84/101 tickers on the frozen P0 support and is not full Classic coverage or official NMMC evidence.",
        ],
    }
    summary["blocked_accessions_inventory"] = missing_accessions
    return summary, mapping_audit, facts_provenance, accession_facts


def write_outputs(summary: dict[str, Any], mapping_audit: pd.DataFrame, facts_provenance: pd.DataFrame, accession_facts: pd.DataFrame, output_dir: Path, *, overwrite: bool = False) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": output_dir / "STRICT_SEC_COHORT_AUDIT.json",
        "mapping": output_dir / "STRICT_MAPPING_ROW_AUDIT.csv",
        "facts_provenance": output_dir / "COMPANYFACTS_PROVENANCE_AUDIT.csv",
        "accession_facts": output_dir / "ACCESSION_FACTS_AUDIT.parquet",
        "missing_accessions": output_dir / "MISSING_FILING_METADATA_ACCESSIONS.csv",
        "report": output_dir / "STRICT_SEC_COHORT_AUDIT.md",
    }
    if not overwrite and any(path.exists() for path in paths.values()):
        raise FileExistsError("refusing to overwrite strict audit outputs")
    mapping_audit.to_csv(paths["mapping"], index=False)
    facts_provenance.to_csv(paths["facts_provenance"], index=False)
    accession_facts.to_parquet(paths["accession_facts"], index=False)
    summary = dict(summary)
    missing_accessions = summary.pop("blocked_accessions_inventory", pd.DataFrame())
    missing_accessions.to_csv(paths["missing_accessions"], index=False)
    summary["artifacts"] = {key: str(value) for key, value in paths.items()}
    summary["sha256"] = {
        key: sha256(value)
        for key, value in paths.items()
        if key not in {"summary", "report"} and value.is_file()
    }
    report_lines = [
        "# Strict SEC Cohort Audit · 2026-11-13",
        "",
        f"Decision: **{summary['decision']}**",
        "",
        f"Strict mapping rows: `{summary['mapping_rows']}`; verified rows: `{summary['mapping_rows_verified']}`; blocked rows: `{summary['mapping_rows_blocked']}`.",
        f"Strict mapping tickers: `{summary['mapping_tickers']}`; CIKs: `{summary['mapping_ciks']}`.",
        f"CompanyFacts CIKs: `{summary['facts_ciks']}`; provenance-complete: `{summary['facts_provenance_complete']}`.",
        f"Accession-level selected fact rows: `{summary['accession_fact_rows']}` across `{summary['accession_fact_keys']}` accession keys; filing metadata joined: `{summary['accession_keys_with_filing_metadata']}`.",
        f"Blocked without acceptance metadata: `{summary['accession_keys_blocked_missing_filing_metadata']}` accession keys / `{summary['fact_rows_blocked_missing_filing_metadata']}` selected facts.",
        f"Verified submissions metadata: `{summary.get('submission_metadata_verified_accessions', 0)}` accessions from `{summary.get('submission_metadata_verified_source_files', 0)}` raw SEC response files (SHA-256 and URL sidecars verified).",
        f"Local filing metadata filing-date range: `{summary['filing_metadata_filing_date_range']}`; blocked CompanyFacts filed-date range: `{summary['blocked_companyfacts_filed_date_range']}`.",
        "",
        "## Missing acceptance metadata by form",
        "",
        "| Form | Accession keys |",
        "|---|---:|",
    ]
    report_lines.extend(f"| `{form}` | `{count}` |" for form, count in sorted(summary["blocked_accessions_by_form"].items()))
    report_lines += [
        "",
        f"Accession-level gap inventory: `{paths['missing_accessions'].name}`. Its `filed` values are diagnostic only and must not be substituted for acceptance timestamps.",
        "",
        "## Gate status",
        "",
        "| Gate | Result |",
        "|---|---|",
    ]
    report_lines.extend(f"| `{key}` | `{value}` |" for key, value in summary["gates"].items())
    report_lines += ["", "## Blockers", ""]
    report_lines.extend(f"- {item}" for item in summary["blockers"])
    report_lines += ["", "The audit is local-only and did not read labels, train models, upload predictions, or submit Numerai.", ""]
    paths["report"].write_text("\n".join(report_lines), encoding="utf-8")
    summary["sha256"]["report"] = sha256(paths["report"])
    paths["summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return {key: str(value) for key, value in paths.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--facts-root", type=Path, default=DEFAULT_FACTS)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--support", type=Path, default=DEFAULT_SUPPORT)
    parser.add_argument("--filings", action="append", type=Path, help="Local filing metadata JSONL; repeatable. Defaults to all-filings plus annual document index.")
    parser.add_argument("--submissions-root", type=Path, default=DEFAULT_SUBMISSIONS_ROOT, help="Verified local CIK submissions cache root; pass empty string to disable.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    filing_paths = tuple(args.filings) if args.filings else DEFAULT_FILINGS
    submissions_root = args.submissions_root if str(args.submissions_root).strip() else None
    summary, mapping_audit, facts_provenance, accession_facts = audit(
        args.raw_root, args.facts_root, args.mapping, args.support, filing_paths, submissions_root
    )
    paths = write_outputs(summary, mapping_audit, facts_provenance, accession_facts, args.output_dir, overwrite=args.overwrite)
    print(json.dumps({"decision": summary["decision"], "summary": summary, "artifacts": paths}, ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
