"""Audit locally versioned SEC revenue tuples for sparse quarterly shadow pairs.

This module is deliberately conservative.  It joins CompanyFacts rows only to
the exact Inline-XBRL tuple and filing bytes already audited locally.  It then
forms current/prior-year pairs from standalone-looking durations.  Because the
local corpus contains annual filings rather than a complete 10-Q history, the
result is explicitly ``shadow_only`` and can never authorize production
features or a model submission.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FACTS = ROOT / "local_research/sec_data_completion_20261113/strict_audit/ACCESSION_FACTS_VERSION_VERIFIED.parquet"
DEFAULT_TUPLES = ROOT / "local_research/sec_data_completion_20261113/strict_audit/XBRL_TUPLE_AUDIT.parquet"
DEFAULT_MAPPING = ROOT / "local_research/sec_data_completion_20261113/STRICT_MAPPING.parquet"
DEFAULT_OUTPUT = ROOT / "local_research/sec_data_completion_20261113/strict_audit"

REVENUE_CONCEPTS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
)
REVENUE_RANK = {name: index for index, name in enumerate(REVENUE_CONCEPTS)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _date(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce", utc=True).dt.normalize()


def _cik(values: pd.Series) -> pd.Series:
    return values.astype("string").str.replace(r"\.0$", "", regex=True).str.zfill(10)


def _unit(values: pd.Series) -> pd.Series:
    return values.astype("string").str.split(":").str[-1]


def _resolve_payload(path_value: Any) -> Path | None:
    if pd.isna(path_value):
        return None
    path = Path(str(path_value))
    candidates = [
        path,
        ROOT / path,
        ROOT / "example-scripts" / path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _prepare_inputs(facts: pd.DataFrame, tuples: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    required_facts = {
        "cik", "accession", "concept", "unit", "value", "start", "end",
        "form", "acceptance_datetime", "available_at", "filing_document_path",
        "filing_document_sha256", "filing_source_uri", "version_verification_status",
        "version_verified", "filing_metadata_present", "metadata_provenance_verified",
        "verified_tuple_context_id", "exact_tuple_match",
    }
    required_tuples = {
        "cik", "accession", "concept", "concept_namespace_uri", "unit", "value",
        "period_kind", "period_start", "period_end", "context_id", "dimensions_json",
        "issuer_matches_filing_cik", "bytes_hash_ok", "parse_status", "value_is_nil",
        "fact_type", "bytes_sha256",
    }
    missing_facts = required_facts.difference(facts.columns)
    missing_tuples = required_tuples.difference(tuples.columns)
    if missing_facts or missing_tuples:
        raise ValueError(f"missing facts={sorted(missing_facts)} tuples={sorted(missing_tuples)}")

    f = facts.copy()
    f["cik_key"] = _cik(f["cik"])
    f["accession_key"] = f["accession"].astype("string")
    f["concept_key"] = f["concept"].astype("string")
    f["unit_key"] = _unit(f["unit"])
    f["start_key"] = _date(f["start"])
    f["end_key"] = _date(f["end"])
    f["value_key"] = pd.to_numeric(f["value"], errors="coerce")
    f["acceptance_key"] = pd.to_datetime(f["acceptance_datetime"], errors="coerce", utc=True)
    f["available_key"] = pd.to_datetime(f["available_at"], errors="coerce", utc=True)
    f = f[
        f.version_verification_status.eq("verified_against_inline_tuple")
        & f.exact_tuple_match.eq(True)
        & f.version_verified.eq(True)
        & f.filing_metadata_present.eq(True)
        & f.metadata_provenance_verified.eq(True)
        & f.concept_key.isin(REVENUE_CONCEPTS)
        & f.unit_key.eq("USD")
        & f.start_key.notna() & f.end_key.notna()
        & f.acceptance_key.notna() & f.available_key.notna()
        & f.acceptance_key.dt.normalize().gt(f.end_key)
        & (f.available_key.sub(f.acceptance_key).dt.total_seconds() >= 86400)
        & f.filing_source_uri.notna()
        & f.filing_document_sha256.astype("string").str.fullmatch(r"[0-9a-fA-F]{64}", na=False)
        & f.value_key.notna()
    ].copy()

    t = tuples.copy()
    t["cik_key"] = _cik(t["cik"])
    t["accession_key"] = t["accession"].astype("string")
    t["concept_key"] = t["concept"].astype("string").str.split(":").str[-1]
    t["unit_key"] = _unit(t["unit"])
    t["start_key"] = _date(t["period_start"])
    t["end_key"] = _date(t["period_end"])
    t["value_key"] = pd.to_numeric(t["value"], errors="coerce")
    t = t[
        t.concept_key.isin(REVENUE_CONCEPTS)
        & t.concept_namespace_uri.astype("string").str.contains("fasb.org/us-gaap/", regex=False, na=False)
        & t.unit_key.eq("USD")
        & t.period_kind.eq("duration")
        & t.dimensions_json.eq("[]")
        & t.issuer_matches_filing_cik.eq(True)
        & t.bytes_hash_ok.eq(True)
        & t.parse_status.eq("parsed_inline_bytes_only")
        & t.fact_type.eq("nonfraction")
        & t.value_is_nil.eq(False)
        & t.start_key.notna() & t.end_key.notna() & t.value_key.notna()
    ].copy()

    key = ["cik_key", "accession_key", "concept_key", "unit_key", "start_key", "end_key", "value_key"]
    t = t.drop_duplicates(key, keep="first")
    f = f.merge(t[key + ["context_id", "bytes_sha256"]], on=key, how="inner", validate="many_to_one")
    f = f[f["verified_tuple_context_id"].astype("string").eq(f["context_id"].astype("string"))].copy()
    f["document_hash_matches_tuple"] = f["filing_document_sha256"].astype("string").str.lower().eq(f["bytes_sha256"].astype("string").str.lower())
    f = f[f.document_hash_matches_tuple].copy()
    f["period_days"] = (f.end_key - f.start_key).dt.days + 1
    f = f[f.period_days.between(77, 105)].copy()
    f["payload_path_resolved"] = f.filing_document_path.map(_resolve_payload)
    f["payload_exists"] = f.payload_path_resolved.notna()
    # Do not silently accept a path-only match. Recheck the bytes before output.
    digest_cache: dict[str, str | None] = {}

    def byte_match(row: pd.Series) -> bool:
        path = row.payload_path_resolved
        if path is None:
            return False
        key = str(path)
        if key in digest_cache:
            return digest_cache[key] == str(row.filing_document_sha256).lower()
        try:
            actual = _sha256(path)
            digest_cache[key] = actual
            return actual == str(row.filing_document_sha256).lower()
        except OSError:
            digest_cache[key] = None
            return False
    f["payload_hash_ok"] = pd.Series(
        [byte_match(row) for _, row in f.iterrows()], index=f.index, dtype=bool
    )
    f = f[f.payload_hash_ok].copy()
    f["form_is_annual"] = f.form.isin(["10-K", "10-K/A", "20-F", "20-F/A"])
    f = f[f.form_is_annual].copy()
    counts = {
        "fact_rows_input": int(len(facts)),
        "version_verified_revenue_rows": int(len(facts[(facts.get("version_verification_status") == "verified_against_inline_tuple") & facts.get("concept", pd.Series(dtype="string")).isin(REVENUE_CONCEPTS)])) if "version_verification_status" in facts else 0,
        "tuple_gated_rows": int(len(f)),
        "tuple_gated_accessions": int(f.accession_key.nunique()),
        "tuple_gated_ciks": int(f.cik_key.nunique()),
    }
    return f, counts


def _latest_visible(rows: pd.DataFrame, cutoff: pd.Timestamp | None = None) -> tuple[pd.Series | None, str | None]:
    visible = rows if cutoff is None else rows[rows.available_key.le(cutoff)]
    if visible.empty:
        return None, "no_visible_version"
    latest_time = visible.available_key.max()
    latest = visible[visible.available_key.eq(latest_time)]
    if latest.accession_key.nunique() != 1:
        return None, "ambiguous_latest_accession"
    if latest[["value_key", "start_key", "end_key", "bytes_sha256"]].drop_duplicates().shape[0] != 1:
        return None, "conflicting_latest_payload"
    return latest.sort_values(["available_key", "accession_key"], kind="stable").iloc[-1], None


def build_shadow_pairs(facts: pd.DataFrame, tuples: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows, counts = _prepare_inputs(facts, tuples)
    output_columns = [
        "decision", "shadow_only", "selection_eligible", "production_eligible", "calendar_gate",
        "cik", "concept", "unit", "feature_value", "current_value", "prior_value",
        "current_start", "current_end", "prior_start", "prior_end", "current_period_days",
        "prior_period_days", "start_gap_days", "end_gap_days", "duration_gap_days",
        "current_accession", "prior_accession", "current_acceptance_datetime", "prior_acceptance_datetime",
        "current_available_at", "prior_available_at", "current_form", "prior_form",
        "current_document_path", "prior_document_path", "current_document_sha256", "prior_document_sha256",
        "current_source_uri", "prior_source_uri", "current_metadata_provenance_verified",
        "prior_metadata_provenance_verified", "same_accession_for_current_and_prior",
        "period_basis", "fiscal_calendar_id", "entity_scope", "source_scope",
    ]
    if rows.empty:
        report = {**counts, "candidate_pairs": 0, "decision": "SHADOW_ONLY_EMPTY", "quarterly_feature_ready": False, "selection_eligible": False, "production_eligible": False}
        return pd.DataFrame(columns=output_columns), report

    # Prefer the canonical concept when a filing reports multiple revenue tags.
    rows["concept_rank"] = rows.concept_key.map(REVENUE_RANK).fillna(999)
    period_groups = ["cik_key", "concept_key", "unit_key", "start_key", "end_key"]
    visible_periods: list[pd.Series] = []
    ambiguous_periods = 0
    for _, group in rows.groupby(period_groups, sort=False, dropna=False):
        selected, error = _latest_visible(group)
        if selected is None:
            ambiguous_periods += 1
        else:
            visible_periods.append(selected)
    periods = pd.DataFrame(visible_periods)
    records: list[dict[str, Any]] = []
    ambiguous_pairs = 0
    for current in periods.itertuples(index=False):
        peers = rows[
            rows.cik_key.eq(current.cik_key)
            & rows.concept_key.eq(current.concept_key)
            & rows.unit_key.eq(current.unit_key)
            & rows.available_key.le(current.available_key)
        ].copy()
        peers = peers[
            (current.start_key - peers.start_key).dt.days.between(350, 378)
            & (current.end_key - peers.end_key).dt.days.between(350, 378)
            & (current.period_days - peers.period_days).abs().le(7)
            & peers.end_key.lt(current.end_key)
        ]
        prior_periods = []
        for _, prior_group in peers.groupby(["start_key", "end_key"], sort=False, dropna=False):
            prior_version, prior_error = _latest_visible(prior_group, cutoff=current.available_key)
            if prior_version is not None:
                prior_periods.append(prior_version)
        peers = pd.DataFrame(prior_periods)
        if len(peers) != 1:
            if len(peers) > 1:
                ambiguous_pairs += 1
            continue
        prior = peers.iloc[0]
        if not np.isfinite(float(current.value_key)) or not np.isfinite(float(prior.value_key)) or float(prior.value_key) == 0:
            continue
        records.append({
            "decision": "shadow_only", "shadow_only": True, "selection_eligible": False,
            "production_eligible": False, "calendar_gate": "blocked_unverified",
            "cik": current.cik_key, "concept": current.concept_key, "unit": current.unit_key,
            "feature_value": float(current.value_key / prior.value_key - 1),
            "current_value": float(current.value_key), "prior_value": float(prior.value_key),
            "current_start": current.start_key, "current_end": current.end_key,
            "prior_start": prior.start_key, "prior_end": prior.end_key,
            "current_period_days": int(current.period_days), "prior_period_days": int(prior.period_days),
            "start_gap_days": int((current.start_key - prior.start_key).days),
            "end_gap_days": int((current.end_key - prior.end_key).days),
            "duration_gap_days": int(abs(current.period_days - prior.period_days)),
            "current_accession": current.accession_key, "prior_accession": prior.accession_key,
            "current_acceptance_datetime": current.acceptance_key, "prior_acceptance_datetime": prior.acceptance_key,
            "current_available_at": current.available_key, "prior_available_at": prior.available_key,
            "current_form": current.form, "prior_form": prior.form,
            "current_document_path": str(current.payload_path_resolved), "prior_document_path": str(prior.payload_path_resolved),
            "current_document_sha256": current.filing_document_sha256, "prior_document_sha256": prior.filing_document_sha256,
            "current_source_uri": current.filing_source_uri, "prior_source_uri": prior.filing_source_uri,
            "current_metadata_provenance_verified": bool(current.metadata_provenance_verified),
            "prior_metadata_provenance_verified": bool(prior.metadata_provenance_verified),
            "same_accession_for_current_and_prior": bool(current.accession_key == prior.accession_key),
            "period_basis": "duration_only_unverified", "fiscal_calendar_id": "unverified",
            "entity_scope": "consolidated_no_dimensions_unverified", "source_scope": "local_annual_filings_only",
        })
    output = pd.DataFrame(records, columns=output_columns)
    if not output.empty:
        output["concept_rank"] = output.concept.map(REVENUE_RANK).fillna(999)
        output = output.sort_values(["cik", "current_start", "current_end", "concept_rank"], kind="stable")
        output = output.drop_duplicates(["cik", "current_start", "current_end"], keep="first").drop(columns="concept_rank")
    for column in output_columns:
        if column.endswith(("_start", "_end", "_datetime", "_at")):
            output[column] = pd.to_datetime(output[column], utc=True, errors="coerce")
    report = {
        **counts,
        "unique_visible_periods": int(len(periods)),
        "ambiguous_period_groups": int(ambiguous_periods),
        "ambiguous_prior_pairs": int(ambiguous_pairs),
        "candidate_pairs": int(len(output)),
        "candidate_ciks": int(output.cik.nunique()) if not output.empty else 0,
        "candidate_accessions": int(pd.concat([output.current_accession, output.prior_accession]).nunique()) if not output.empty else 0,
        "candidate_forms": output.current_form.value_counts(dropna=False).to_dict() if not output.empty else {},
        "same_accession_current_prior_pairs": int(output.same_accession_for_current_and_prior.sum()) if not output.empty else 0,
        "decision": "SHADOW_ONLY_DIAGNOSTIC_PAIRS",
        "quarterly_feature_ready": False,
        "selection_eligible": False,
        "production_eligible": False,
        "network_access": False,
        "labels_read": False,
        "training_performed": False,
        "submission_performed": False,
        "blockers": [
            "local filing corpus is annual-only; complete 10-Q PIT coverage is missing",
            "fiscal calendar has not been independently verified",
            "duration-only period classification cannot exclude annual-filing restatement semantics",
            "historical ticker/CIK coverage is not full Classic support",
            "missing acceptance metadata remains blocked for 1415 accession keys",
        ],
    }
    return output, report


def attach_historical_mapping(pairs: pd.DataFrame, mapping: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach tickers only where the verified mapping interval covers availability."""
    if pairs.empty:
        result = pairs.copy()
        result["numerai_ticker"] = pd.Series(dtype="string")
        result["mapping_status"] = pd.Series(dtype="string")
        for column in ("mapping_id", "mapping_valid_from", "mapping_valid_to", "mapping_public_at", "mapping_source_sha256", "mapping_evidence_accession", "mapping_evidence_source_uri", "mapping_evidence_acceptance_datetime"):
            result[column] = pd.Series(dtype="object")
        return result, {"pair_rows_with_mapping": 0, "mapped_tickers": 0, "unmapped_pair_rows": 0}
    required = {"cik", "numerai_ticker", "valid_from", "valid_to", "public_at", "mapping_id", "source_sha256", "evidence_accession_number", "evidence_source_uri", "evidence_acceptance_datetime"}
    if missing := required.difference(mapping.columns):
        raise ValueError(f"mapping missing columns: {sorted(missing)}")
    m = mapping.copy()
    m["cik_key"] = _cik(m.cik)
    m["valid_from_key"] = pd.to_datetime(m.valid_from, errors="coerce", utc=True)
    m["valid_to_key"] = pd.to_datetime(m.valid_to, errors="coerce", utc=True)
    m["public_at_key"] = pd.to_datetime(m.public_at, errors="coerce", utc=True)
    m["evidence_accepted_key"] = pd.to_datetime(m.evidence_acceptance_datetime, errors="coerce", utc=True)
    p = pairs.copy()
    p["_pair_id"] = range(len(p))
    p["available_key"] = pd.to_datetime(p.current_available_at, errors="coerce", utc=True)
    joined = p.merge(m, left_on="cik", right_on="cik_key", how="left", suffixes=("", "_mapping"))
    visible = (
        joined.valid_from_key.notna()
        & joined.public_at_key.notna()
        & joined.evidence_accepted_key.notna()
        & joined.mapping_id.notna()
        & joined.evidence_accession_number.notna()
        & joined.evidence_source_uri.notna()
        & joined.source_sha256.astype("string").str.fullmatch(r"[0-9a-fA-F]{64}", na=False)
        & joined.evidence_accepted_key.le(joined.public_at_key)
        & joined.valid_from_key.le(joined.available_key)
        & joined.public_at_key.le(joined.available_key)
        & (joined.valid_to_key.isna() | joined.available_key.lt(joined.valid_to_key))
    )
    mapped = joined[visible].copy()
    mapped["mapping_status"] = "verified_historical"
    mapped = mapped.rename(columns={
        "mapping_id": "mapping_id", "valid_from": "mapping_valid_from", "valid_to": "mapping_valid_to",
        "public_at": "mapping_public_at", "source_sha256": "mapping_source_sha256",
        "evidence_accession_number": "mapping_evidence_accession",
        "evidence_source_uri": "mapping_evidence_source_uri",
        "evidence_acceptance_datetime": "mapping_evidence_acceptance_datetime",
    })
    # A CIK may resolve to more than one Numerai ticker; preserve each evidenced interval.
    matched_ids = set(mapped._pair_id.tolist())
    unmapped = p[~p._pair_id.isin(matched_ids)].copy()
    unmapped["numerai_ticker"] = pd.NA
    unmapped["mapping_status"] = "unmapped_mapping_interval"
    for column in ("mapping_id", "source_sha256", "evidence_accession_number", "evidence_source_uri"):
        unmapped[column] = pd.Series(pd.NA, index=unmapped.index, dtype="string")
    for column in ("valid_from", "valid_to", "public_at", "evidence_acceptance_datetime"):
        unmapped[column] = pd.Series(pd.NaT, index=unmapped.index, dtype="datetime64[ns, UTC]")
    unmapped = unmapped.rename(columns={
        "valid_from": "mapping_valid_from", "valid_to": "mapping_valid_to",
        "public_at": "mapping_public_at", "source_sha256": "mapping_source_sha256",
        "evidence_accession_number": "mapping_evidence_accession",
        "evidence_source_uri": "mapping_evidence_source_uri",
        "evidence_acceptance_datetime": "mapping_evidence_acceptance_datetime",
    })
    mapped = pd.concat([mapped, unmapped], ignore_index=True, sort=False)
    mapped = mapped.drop(columns=["cik_key", "valid_from_key", "valid_to_key", "public_at_key", "evidence_accepted_key", "available_key"], errors="ignore")
    summary = {
        "pair_rows_with_mapping": int(mapped.loc[mapped.mapping_status.eq("verified_historical"), "_pair_id"].nunique()),
        "mapped_tickers": int(mapped.numerai_ticker.nunique()),
        "unmapped_pair_rows": int(len(unmapped)),
    }
    mapped = mapped.drop(columns=["_pair_id"], errors="ignore")
    return mapped.reset_index(drop=True), summary


def write_outputs(output: pd.DataFrame, report: dict[str, Any], output_dir: Path, *, overwrite: bool = False) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "candidates": output_dir / "QUARTERLY_REVENUE_SHADOW_CANDIDATES.parquet",
        "summary": output_dir / "QUARTERLY_REVENUE_ADMISSION.json",
        "report": output_dir / "QUARTERLY_REVENUE_ADMISSION.md",
    }
    if not overwrite and any(path.exists() for path in paths.values()):
        raise FileExistsError("refusing to overwrite quarterly admission outputs")
    output.to_parquet(paths["candidates"], index=False)
    payload = dict(report)
    payload["created_utc"] = datetime.now(timezone.utc).isoformat()
    payload["artifacts"] = {key: str(path) for key, path in paths.items()}
    payload["sha256"] = {"candidates": _sha256(paths["candidates"])}
    paths["report"].write_text("\n".join([
        "# Quarterly revenue admission audit", "",
        "Decision: **SHADOW_ONLY_DIAGNOSTIC_PAIRS**", "",
        f"Exact tuple-gated rows: `{payload.get('tuple_gated_rows', 0)}`; shadow pairs: `{payload.get('candidate_pairs', 0)}`.",
        "", "Every emitted row is explicitly `shadow_only=true`, `selection_eligible=false`, and `production_eligible=false`.",
        "The local source corpus contains annual filings only. These rows are useful for sparse diagnostics and accession lineage review; they are not a complete quarterly PIT feature and must not enter production.", "",
        "Blockers:", "- Complete 10-Q/10-QA filing bytes and acceptance metadata are missing.",
        "- Fiscal calendar and standalone-quarter semantics require independent verification.",
        "- No labels were read, no model was trained, and no submission was made.", "",
    ]) + "\n", encoding="utf-8")
    payload["sha256"]["report"] = _sha256(paths["report"])
    paths["summary"].write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return {key: str(path) for key, path in paths.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts", type=Path, default=DEFAULT_FACTS)
    parser.add_argument("--tuples", type=Path, default=DEFAULT_TUPLES)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output, report = build_shadow_pairs(pd.read_parquet(args.facts), pd.read_parquet(args.tuples))
    output, mapping_summary = attach_historical_mapping(output, pd.read_parquet(args.mapping))
    report.update(mapping_summary)
    report["input_sha256"] = {"facts": _sha256(args.facts), "tuples": _sha256(args.tuples), "mapping": _sha256(args.mapping)}
    artifacts = write_outputs(output, report, args.output, overwrite=args.overwrite)
    print(json.dumps({"summary": report, "artifacts": artifacts}, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
