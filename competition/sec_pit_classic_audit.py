"""Read-only audit of SEC PIT readiness for the Unity Classic universe.

The existing SEC implementation is a Signals-oriented feature factory.  This
module does not collect filings or access the network.  It checks whether a
Classic-wide source panel, historical ticker/CIK evidence and a PIT feature
table are actually present locally.  A missing artifact is reported as an
explicit gate failure instead of being inferred from a small Signals report.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASSIC = ROOT / "storage/datasets/v6.0/prepared/medium_development.parquet"
DEFAULT_VALIDATION = ROOT / "storage/datasets/v6.0/validation.parquet"
DEFAULT_OUTPUT = ROOT / "storage/experiments/multi_horizon_alpha_v1_20261107/sec_pit_audit_v2.json"
DEFAULT_MARKDOWN = ROOT / "storage/experiments/multi_horizon_alpha_v1_20261107/SEC_PIT_INCREMENTAL_ALPHA_V2.md"
SEC_DIR = ROOT / "example-scripts/signals/sec_fundamental"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stats(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    parquet = pq.ParquetFile(path)
    names = set(parquet.schema.names)
    columns: list[str] = []
    ticker_column = None
    if "numerai_ticker" in names:
        ticker_column = "numerai_ticker"
        columns.append(ticker_column)
    elif "id" in names:
        ticker_column = "id"
        columns.append(ticker_column)
    if "date" in names:
        columns.append("date")
    result: dict[str, Any] = {
        "path": str(path),
        "exists": True,
        "sha256": _sha256(path),
        "rows": int(parquet.metadata.num_rows),
        "columns": int(len(names)),
        "has_numerai_ticker": "numerai_ticker" in names,
        "has_id": "id" in names,
        "has_date": "date" in names,
        "has_target_jupiter_60": "target_jupiter_60" in names,
    }
    if not columns:
        return result
    frame = pd.read_parquet(path, columns=columns)
    if ticker_column == "id":
        tickers = frame[ticker_column].astype("string").str.split(":", n=1).str[-1]
    else:
        tickers = frame[ticker_column].astype("string")
    result["unique_tickers"] = int(tickers.dropna().nunique())
    if "date" in frame:
        dates = pd.to_datetime(frame["date"], utc=True, errors="coerce").dropna()
        result["unique_dates"] = int(dates.nunique())
        result["date_min"] = dates.min().isoformat() if len(dates) else None
        result["date_max"] = dates.max().isoformat() if len(dates) else None
    return result


def _artifact_candidates(search_roots: Iterable[Path]) -> list[dict[str, Any]]:
    suffixes = {".parquet", ".json", ".jsonl", ".ndjson", ".csv", ".feather"}
    terms = ("sec", "cik", "filing", "companyfacts", "mapping", "fundamental")
    excluded_parts = {".venv", "__pycache__", ".pytest_cache", "cache"}
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path in seen or not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            if any(part in excluded_parts for part in path.parts):
                continue
            if not any(term in path.name.lower() for term in terms):
                continue
            seen.add(path)
            rows.append({
                "path": str(path),
                "bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
                "suffix": path.suffix.lower(),
            })
    return sorted(rows, key=lambda row: row["path"])


def audit_sec_inputs(
    *,
    classic_path: str | Path = DEFAULT_CLASSIC,
    validation_path: str | Path = DEFAULT_VALIDATION,
    search_roots: Iterable[str | Path] = (ROOT / "storage", SEC_DIR),
) -> dict[str, Any]:
    """Return an auditable readiness result without network or model fitting."""
    classic = _stats(Path(classic_path))
    validation = _stats(Path(validation_path))
    artifacts = _artifact_candidates(Path(value) for value in search_roots)
    code_files = {
        name: (SEC_DIR / name).is_file()
        for name in ("collect.py", "pipeline.py", "pit_features.py", "expand_universe.py")
    }
    data_artifacts = [
        row for row in artifacts
        if Path(row["path"]).parent != SEC_DIR and not Path(row["path"]).name.endswith(".py")
    ]
    mapping_artifacts = [
        row for row in data_artifacts
        if any(term in Path(row["path"]).name.lower() for term in ("mapping", "cik", "ticker"))
    ]
    feature_artifacts = [
        row for row in data_artifacts
        if any(term in Path(row["path"]).name.lower() for term in ("feature", "filing", "companyfacts"))
    ]
    gates = {
        "classic_source_present": bool(classic.get("exists")),
        "classic_historical_mapping_present": bool(mapping_artifacts),
        "classic_pit_feature_table_present": bool(feature_artifacts),
        "classic_wide_sec_verified": False,
        "production_ready": False,
    }
    reasons = [
        "The local SEC implementation and tests exist, but no verified Classic-wide historical ticker/CIK evidence was found in the searched data roots.",
        "Signals SEC reports describe current-survivor cohorts and cannot establish Classic-wide coverage or incremental Jupiter-60 value.",
        "A PIT feature table is not accepted as Classic evidence without a mapping manifest, availability timestamps, lineage and full ticker/date coverage.",
    ]
    return {
        "version": "sec-pit-classic-audit-v2",
        "created_utc": _utc_now(),
        "network_access": False,
        "classic_source": classic,
        "validation_source": validation,
        "sec_pipeline_code": code_files,
        "searched_roots": [str(Path(value)) for value in search_roots],
        "local_sec_artifacts": artifacts,
        "candidate_mapping_artifacts": mapping_artifacts,
        "candidate_feature_artifacts": feature_artifacts,
        "gates": gates,
        "reasons": reasons,
        "decision": "BLOCKED_DATA_CONTRACT",
        "next_required_evidence": [
            "historical Numerai ticker/FIGI/CIK intervals with reviewed conflict handling",
            "SEC filing and CompanyFacts snapshots with conservative available_at timestamps",
            "Classic-wide coverage matrix by ticker and prediction date",
            "separate OOF validation for Revenue, Gross Profit, Cash Flow, Accrual Quality and Events",
        ],
    }


def render_markdown(audit: dict[str, Any]) -> str:
    classic = audit["classic_source"]
    validation = audit["validation_source"]
    lines = [
        "# SEC PIT Incremental Alpha v2: Classic Coverage Audit",
        "",
        f"Created UTC: `{audit['created_utc']}`  ",
        "Network access: `false`  ",
        f"Decision: **{audit['decision']}**",
        "",
        "## Finding",
        "",
        "The repository contains a tested, provenance-aware SEC PIT factory, but the local data contract does not contain a verified Classic-wide historical ticker/CIK mapping or SEC feature table. Existing SEC reports are Signals current-survivor cohorts and are not evidence for the full Unity Classic universe. No SEC model is eligible for OOF combination or production.",
        "",
        "## Searched data roots",
        "",
        *[f"- `{root}`" for root in audit.get("searched_roots", [])],
        "",
        "## Unity source coverage",
        "",
        "| Source | Exists | Rows | Unique tickers | Dates | Target |",
        "|---|---|---:|---:|---:|---|",
        f"| medium development | {classic.get('exists')} | {classic.get('rows', 'n/a')} | {classic.get('unique_tickers', 'n/a')} | {classic.get('unique_dates', 'n/a')} | {classic.get('has_target_jupiter_60', False)} |",
        f"| validation | {validation.get('exists')} | {validation.get('rows', 'n/a')} | {validation.get('unique_tickers', 'n/a')} | {validation.get('unique_dates', 'n/a')} | {validation.get('has_target_jupiter_60', False)} |",
        "",
        "## Gate status",
        "",
        "| Gate | Status |",
        "|---|---|",
    ]
    for name, value in audit["gates"].items():
        lines.append(f"| `{name}` | `{value}` |")
    lines += [
        "",
        "## Why this blocks Alpha claims",
        "",
    ]
    lines.extend(f"- {reason}" for reason in audit["reasons"])
    lines += [
        "",
        "## Required next evidence",
        "",
    ]
    lines.extend(f"- {item}" for item in audit["next_required_evidence"])
    lines += [
        "",
        "The audit is read-only. It collected no filings, made no network request, trained no model and changed no Numerai account state.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classic", type=Path, default=DEFAULT_CLASSIC)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument(
        "--search-root",
        action="append",
        type=Path,
        help="Additional read-only root to scan for SEC/CIK/filing artifacts; repeatable",
    )
    args = parser.parse_args(argv)
    search_roots = args.search_root or (ROOT / "storage", SEC_DIR)
    audit = audit_sec_inputs(
        classic_path=args.classic,
        validation_path=args.validation,
        search_roots=search_roots,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({"decision": audit["decision"], "output": str(args.output), "markdown": str(args.markdown)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
