"""Build a read-only plan for completing historical SEC filing evidence.

The strict SEC audit intentionally leaves old CompanyFacts rows blocked when
the corresponding submissions metadata or filing bytes are not local.  This
module does not contact SEC and does not mutate the archive.  It inspects the
frozen missing-accession list and the archived submissions ``files`` index,
then writes a deterministic request plan for a later, explicitly authorised
collector run.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import median
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MISSING = ROOT / "local_research/sec_data_completion_20261113/strict_audit/MISSING_FILING_METADATA_ACCESSIONS.csv"
DEFAULT_ARCHIVE_RAW = Path(
    os.environ.get(
        "SEC_RAW_ARCHIVE",
        ROOT / "example-scripts/signals/sec_fundamental/raw",
    )
)
DEFAULT_OUTPUT = ROOT / "local_research/sec_data_completion_20261113"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _cik(value: str) -> str:
    digits = str(value).strip().upper().removeprefix("CIK").lstrip("0") or "0"
    if not digits.isdigit():
        raise ValueError(f"invalid CIK: {value!r}")
    return digits.zfill(10)


def _candidate_primary_paths(archive_raw: Path, cik: str) -> list[Path]:
    return sorted(
        path
        for path in archive_raw.glob(f"*/submissions/CIK{cik}/raw/CIK{cik}.json")
        if path.is_file()
    )


def _cache_submission_names(archive_raw: Path) -> set[str]:
    """Index cached submission response names without reading response bodies."""
    names: set[str] = set()
    for cache_dir in archive_raw.glob("*/.sec-cache"):
        for metadata_path in cache_dir.glob("*.json"):
            try:
                metadata = _read_json(metadata_path)
            except (OSError, ValueError, TypeError):
                continue
            url = str(metadata.get("url", ""))
            if "/submissions/" not in url:
                continue
            body_path = metadata_path.with_suffix(".body")
            if body_path.is_file():
                names.add(url.rsplit("/", 1)[-1])
    return names


def _document_size_samples(archive_raw: Path) -> dict[str, list[int]]:
    """Collect actual primary-document sizes from existing local manifests."""
    samples: dict[str, list[int]] = defaultdict(list)
    base = archive_raw.parent
    for manifest_path in archive_raw.rglob("filing_documents.jsonl"):
        try:
            lines = manifest_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                form = str(row.get("form", "")).upper()
                raw = Path(str(row.get("document_path", "")))
                candidates: list[Path]
                if raw.is_absolute():
                    candidates = [raw]
                elif raw.parts[:3] == ("signals", "sec_fundamental", "raw"):
                    candidates = [archive_raw / Path(*raw.parts[3:])]
                elif raw.parts and raw.parts[0] == "raw":
                    candidates = [base / raw]
                else:
                    candidates = [archive_raw / raw]
                document = next((path for path in candidates if path.is_file()), None)
                if document is not None and form:
                    samples[form].append(document.stat().st_size)
            except (OSError, ValueError, TypeError):
                continue
    return samples


def build_plan(missing_path: Path, archive_raw: Path) -> dict[str, Any]:
    missing = _read_csv(missing_path)
    if not missing:
        raise ValueError(f"missing accession list is empty: {missing_path}")
    by_cik: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in missing:
        row["cik"] = _cik(row["cik"])
        by_cik[row["cik"]].append(row)

    cache_names = _cache_submission_names(archive_raw)
    page_rows: list[dict[str, Any]] = []
    primary_missing: list[str] = []
    for cik, rows in sorted(by_cik.items()):
        first_date = min(row["filed_dates"] for row in rows)
        last_date = max(row["filed_dates"] for row in rows)
        primary_paths = _candidate_primary_paths(archive_raw, cik)
        if not primary_paths:
            primary_missing.append(cik)
            continue
        primary = _read_json(primary_paths[0])
        files = primary.get("filings", {}).get("files", [])
        for page in files:
            filing_from = str(page.get("filingFrom") or "")
            filing_to = str(page.get("filingTo") or "")
            if not filing_from or not filing_to or filing_to < first_date or filing_from > last_date:
                continue
            name = Path(str(page.get("name") or "")).name
            if not name:
                continue
            target_rows = [
                row
                for row in rows
                if filing_from <= row["filed_dates"] <= filing_to
            ]
            raw_present = any(
                path.is_file()
                for path in archive_raw.glob(f"*/submissions/CIK{cik}/raw/{name}")
            )
            cache_present = name in cache_names
            page_rows.append(
                {
                    "cik": cik,
                    "page_name": name,
                    "filing_from": filing_from,
                    "filing_to": filing_to,
                    "target_accessions": len(target_rows),
                    "target_forms": ",".join(sorted(Counter(row["forms"] for row in target_rows))),
                    "raw_present": raw_present,
                    "cache_present": cache_present,
                    "network_required": not (raw_present or cache_present),
                }
            )

    samples = _document_size_samples(archive_raw)
    form_defaults = {
        "10-Q": samples.get("10-Q", []),
        "10-K": samples.get("10-K", []),
        "8-K": samples.get("8-K", []),
        "10-Q/A": samples.get("10-Q/A", samples.get("10-Q", [])),
        "10-K/A": samples.get("10-K/A", samples.get("10-K", [])),
    }
    estimated_bytes = 0
    estimate_rows: list[dict[str, Any]] = []
    for form, count in sorted(Counter(row["forms"] for row in missing).items()):
        values = form_defaults.get(form, [])
        sample_median = int(median(values)) if values else None
        subtotal = count * sample_median if sample_median is not None else None
        if subtotal is not None:
            estimated_bytes += subtotal
        estimate_rows.append(
            {
                "form": form,
                "missing_accessions": count,
                "sample_documents": len(values),
                "sample_median_bytes": sample_median,
                "estimated_bytes": subtotal,
            }
        )

    return {
        "version": "sec-completion-plan-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "network_access": False,
        "training_performed": False,
        "submission_performed": False,
        "missing_path": str(missing_path),
        "archive_raw": str(archive_raw),
        "missing_accessions": len(missing),
        "missing_ciks": len(by_cik),
        "missing_forms": dict(sorted(Counter(row["forms"] for row in missing).items())),
        "missing_years": dict(sorted(Counter(row["filed_dates"][:4] for row in missing).items())),
        "primary_pages_available": len(by_cik) - len(primary_missing),
        "primary_pages_missing": primary_missing,
        "old_pages_required": len(page_rows),
        "old_pages_network_required": sum(row["network_required"] for row in page_rows),
        "old_pages_local_or_cached": sum(not row["network_required"] for row in page_rows),
        "target_accessions_covered_by_page_plan": sum(row["target_accessions"] for row in page_rows),
        "filing_document_requests_upper_bound": len(missing),
        "document_size_estimates": estimate_rows,
        "estimated_document_bytes": estimated_bytes or None,
        "estimated_document_gib": round(estimated_bytes / (1024**3), 2) if estimated_bytes else None,
        "quality_gates": {
            "acceptance_datetime_required": True,
            "filing_date_is_not_acceptance_fallback": True,
            "document_sha256_required": True,
            "source_response_provenance_required": True,
            "production_or_submission_allowed": False,
        },
        "page_rows": page_rows,
    }


def write_outputs(plan: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "SEC_BACKFILL_PLAN.json"
    md_path = output_dir / "SEC_BACKFILL_PLAN.md"
    pages_path = output_dir / "SEC_BACKFILL_SUBMISSION_PAGES.csv"
    ciks_path = output_dir / "SEC_BACKFILL_CIKS.txt"
    for path in (json_path, md_path, pages_path, ciks_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing artifact: {path}")
    json_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_csv(
        pages_path,
        plan["page_rows"],
        ["cik", "page_name", "filing_from", "filing_to", "target_accessions", "target_forms", "raw_present", "cache_present", "network_required"],
    )
    ciks_path.write_text("".join(f"{cik}\n" for cik in sorted({row["cik"] for row in plan["page_rows"]} | set(plan["primary_pages_missing"]))), encoding="utf-8")
    lines = [
        "# SEC historical filing backfill plan",
        "",
        "This is a read-only plan generated from the frozen missing-accession audit and local archive.",
        "No SEC request, model training, production change, or submission was performed.",
        "",
        f"- Missing accessions: **{plan['missing_accessions']:,}** across **{plan['missing_ciks']} CIKs**.",
        f"- Forms: `{json.dumps(plan['missing_forms'], ensure_ascii=False, sort_keys=True)}`.",
        f"- Filing years: `{json.dumps(plan['missing_years'], ensure_ascii=False, sort_keys=True)}`.",
        f"- Old submissions pages needed: **{plan['old_pages_required']}**; network pages not local: **{plan['old_pages_network_required']}**.",
        f"- Filing document requests upper bound: **{plan['filing_document_requests_upper_bound']:,}**.",
        f"- Estimated primary-document storage from local medians: **{plan['estimated_document_gib']} GiB**; this is an estimate only.",
        "",
        "## Required collection contract",
        "",
        "1. Set `SEC_USER_AGENT` to a descriptive application string containing a monitored contact email.",
        "2. Run the collector into a new isolated output directory; do not overwrite the archive or strict audit artifacts.",
        "3. Preserve raw submissions bytes, response SHA-256, retrieval timestamps, and source URLs.",
        "4. Join on `(cik, accessionNumber)` and require the accession's own `acceptanceDateTime`.",
        "5. Download primary filing bytes only after metadata supplies `primaryDocument`; retain per-document hashes and provenance.",
        "6. Re-run the strict metadata, byte-hash, XBRL tuple, fiscal-calendar, and quarterly-feature gates before any research use.",
        "",
        "`SEC_BACKFILL_SUBMISSION_PAGES.csv` lists the page names and date ranges; `SEC_BACKFILL_CIKS.txt` is the CIK input list.",
        "The artifacts do not authorize production promotion or tournament submission.",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"plan": str(md_path), "json": str(json_path), "pages": str(pages_path), "ciks": str(ciks_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--missing", type=Path, default=DEFAULT_MISSING)
    parser.add_argument("--archive-raw", type=Path, default=DEFAULT_ARCHIVE_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    plan = build_plan(args.missing, args.archive_raw)
    artifacts = write_outputs(plan, args.output_dir)
    print(json.dumps({"summary": {k: v for k, v in plan.items() if k != "page_rows"}, "artifacts": artifacts}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
