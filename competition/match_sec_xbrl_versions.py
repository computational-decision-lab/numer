"""Match CompanyFacts rows to exact locally retained Inline-XBRL tuples.

The CompanyFacts response is an aggregate snapshot.  This adapter grants
``version_verified`` only after a row matches a tuple from the same CIK and
accession, with concept/unit/period/value, issuer and no-dimension context all
agreeing.  It never downloads data, reads labels, or changes production data.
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
DEFAULT_FACTS = ROOT / "local_research/sec_data_completion_20261113/strict_audit/ACCESSION_FACTS_AUDIT.parquet"
DEFAULT_TUPLES = ROOT / "local_research/sec_data_completion_20261113/strict_audit/XBRL_TUPLE_AUDIT.parquet"
DEFAULT_DOCUMENTS = ROOT / "local_research/sec_data_completion_20261113/strict_audit/XBRL_DOCUMENT_AUDIT.csv"
DEFAULT_OUTPUT = ROOT / "local_research/sec_data_completion_20261113/strict_audit"
CONCEPTS = frozenset({
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet", "SalesRevenueGoodsNet", "GrossProfit",
    "NetCashProvidedByUsedInOperatingActivities", "OperatingIncomeLoss",
    "ProfitLoss", "NetIncomeLoss",
})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dates(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce", utc=True).dt.strftime("%Y-%m-%d")


def match_versions(facts: pd.DataFrame, tuples: pd.DataFrame, documents: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    required_facts = {"cik", "accession", "concept", "unit", "value", "start", "end", "filing_document_path", "filing_document_sha256"}
    required_tuples = {"cik", "accession", "concept", "concept_namespace_uri", "unit", "value", "period_start", "period_end", "issuer_matches_filing_cik", "dimensions_json", "bytes_sha256", "parser_version"}
    if missing := required_facts.difference(facts.columns):
        raise ValueError(f"facts missing columns: {sorted(missing)}")
    if missing := required_tuples.difference(tuples.columns):
        raise ValueError(f"tuples missing columns: {sorted(missing)}")
    frame = facts.copy()
    frame["cik_key"] = frame.cik.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
    frame["concept_key"] = frame.concept.astype(str)
    frame["unit_key"] = frame.unit.astype(str)
    frame["start_key"] = _dates(frame.start)
    frame["end_key"] = _dates(frame.end)
    frame["value_key"] = pd.to_numeric(frame.value, errors="coerce")
    frame["exact_tuple_match"] = False
    frame["version_verification_status"] = "blocked_no_exact_tuple"
    frame["verified_tuple_parser_version"] = pd.NA
    frame["verified_tuple_context_id"] = pd.NA
    frame["verified_tuple_sha256"] = pd.NA

    if documents is not None:
        docs = documents.copy()
        for doc_frame in (frame, docs):
            doc_frame["cik_key"] = doc_frame.cik.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
            doc_frame["accession_key"] = doc_frame.accession.astype(str) if "accession" in doc_frame else doc_frame.accessionNumber.astype(str)
        status = docs.drop_duplicates(["cik_key", "accession_key"])[["cik_key", "accession_key", "parse_status"]]
        frame = frame.merge(status, on=["cik_key", "accession_key"], how="left", validate="many_to_one")
        frame["version_verification_status"] = "blocked_no_exact_tuple"
        frame.loc[frame.acceptance_datetime.isna(), "version_verification_status"] = "blocked_missing_filing_metadata"
        frame.loc[frame.filing_document_path.isna(), "version_verification_status"] = "blocked_missing_local_filing_bytes"
        frame.loc[frame.parse_status.eq("blocked_non_inline_xbrl"), "version_verification_status"] = "blocked_non_inline_xbrl"
        frame.loc[frame.parse_status.eq("blocked_missing_local_bytes"), "version_verification_status"] = "blocked_missing_local_filing_bytes"

    tx = tuples.copy()
    tx["cik_key"] = tx.cik.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
    tx["concept_key"] = tx.concept.astype(str).str.split(":").str[-1]
    tx["unit_key"] = tx.unit.astype(str).str.split(":").str[-1]
    frame["unit_key"] = frame.unit_key.str.split(":").str[-1]
    tx["start_key"] = _dates(tx.period_start)
    tx["end_key"] = _dates(tx.period_end)
    tx["value_key"] = pd.to_numeric(tx.value, errors="coerce")
    tx = tx[
        tx.concept_key.isin(CONCEPTS)
        & tx.concept_namespace_uri.astype("string").str.contains("fasb.org/us-gaap/", regex=False, na=False)
        & tx.issuer_matches_filing_cik.eq(True)
        & tx.dimensions_json.eq("[]")
        & tx.bytes_hash_ok.eq(True)
    ].copy()
    key = ["cik_key", "accession", "concept_key", "unit_key", "start_key", "end_key", "value_key"]
    tx = tx.drop_duplicates(key, keep="first")
    cols = key + ["parser_version", "context_id", "bytes_sha256"]
    joined = frame.reset_index(names="fact_row_id").merge(tx[cols], on=key, how="left", suffixes=("", "_tuple"), validate="many_to_one")
    hit = joined.parser_version.notna()
    joined.loc[hit, "exact_tuple_match"] = True
    joined.loc[hit, "version_verification_status"] = "verified_against_inline_tuple"
    joined.loc[hit, "version_verified"] = True
    joined.loc[hit, "verified_tuple_parser_version"] = joined.loc[hit, "parser_version"]
    joined.loc[hit, "verified_tuple_context_id"] = joined.loc[hit, "context_id"]
    joined.loc[hit, "verified_tuple_sha256"] = joined.loc[hit, "bytes_sha256"]
    joined["version_verified"] = joined["version_verified"].fillna(False).astype(bool)
    report = {
        "version": "sec-xbrl-version-match-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "network_access": False, "labels_read": False, "training_performed": False, "submission_performed": False,
        "fact_rows_input": int(len(frame)),
        "facts_with_local_bytes": int(frame.filing_document_path.notna().sum()),
        "facts_exact_tuple_verified": int(hit.sum()),
        "accessions_exact_tuple_verified": int(joined.loc[hit, "accession"].nunique()),
        "ciks_exact_tuple_verified": int(joined.loc[hit, "cik_key"].nunique()),
        "verified_revenue_rows": int(joined.loc[hit & joined.concept_key.isin({"Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet"})].shape[0]),
        "unverified_rows": int((~hit).sum()),
        "quarterly_feature_ready": False,
        "selection_eligible": False,
        "decision": "VERSION_MATCHED_FACTS_READY_FOR_FISCAL_AND_QUARTERLY_GATES",
        "blockers": ["matched tuples cover only local filing bytes", "fiscal calendar, standalone-quarter selection and acceptance-time PIT gates remain separate"],
    }
    out = joined.drop(columns=["fact_row_id", "parser_version", "context_id", "bytes_sha256", "parse_status"], errors="ignore")
    return out, report


def write_outputs(frame: pd.DataFrame, report: dict[str, Any], output: Path, *, overwrite: bool = False) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "facts": output / "ACCESSION_FACTS_VERSION_VERIFIED.parquet",
        "summary": output / "ACCESSION_FACTS_VERSION_MATCH.json",
        "report": output / "ACCESSION_FACTS_VERSION_MATCH.md",
    }
    if not overwrite and any(path.exists() for path in paths.values()):
        raise FileExistsError("refusing to overwrite version-match outputs")
    frame.to_parquet(paths["facts"], index=False)
    report = dict(report); report["artifacts"] = {key: str(value) for key, value in paths.items()}; report["sha256"] = {"facts": sha256(paths["facts"])}
    paths["report"].write_text("\n".join([
        "# SEC accession fact version match", "", f"Decision: **{report['decision']}**", "",
        f"Input facts: `{report['fact_rows_input']}`; exact tuple verified: `{report['facts_exact_tuple_verified']}`; unverified: `{report['unverified_rows']}`.",
        f"Verified revenue rows: `{report['verified_revenue_rows']}`; verified accessions: `{report['accessions_exact_tuple_verified']}`.", "",
        "Version verification does not by itself authorize quarterly features or production selection.", "",
    ]), encoding="utf-8")
    report["sha256"]["report"] = sha256(paths["report"])
    paths["summary"].write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {key: str(value) for key, value in paths.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--facts", type=Path, default=DEFAULT_FACTS)
    parser.add_argument("--tuples", type=Path, default=DEFAULT_TUPLES)
    parser.add_argument("--documents", type=Path, default=DEFAULT_DOCUMENTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    frame, report = match_versions(pd.read_parquet(args.facts), pd.read_parquet(args.tuples), pd.read_csv(args.documents))
    print(json.dumps({"summary": report, "artifacts": write_outputs(frame, report, args.output, overwrite=args.overwrite)}, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
