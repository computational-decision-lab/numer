"""Build a conservative SEC issuer cohort from Numerai Signals data.

The SEC company-ticker file is a current issuer snapshot.  It is useful for
choosing CIKs to collect, but it is not historical ticker evidence.  This
module therefore emits ``candidate`` mappings only; those rows must still be
resolved with dated filing evidence by ``pipeline.py extract-mappings`` before
they can enter a PIT feature build.

Example::

    python3 expand_universe.py \
      --signals raw/current-signals/validation.parquet \
      --live-signals raw/current-signals/signals-v3.1-live.parquet \
      --company-tickers raw/sec-universe/company_tickers.json \
      --output raw/sec-universe/cohort-50-candidates.parquet \
      --cik-output raw/sec-universe/cohort-50-ciks.txt \
      --manifest-output raw/sec-universe/cohort-50-candidates.manifest.json

Use ``--fetch`` to download the official SEC snapshot.  The command requires
``SEC_USER_AGENT`` and records the response bytes and SHA-256 in the manifest.
It performs no filing collection and no Numerai upload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

try:
    from .sec_client import SECClient
except ImportError:  # pragma: no cover - direct script execution
    from sec_client import SECClient


SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
DEFAULT_COHORT_SIZE = 50
REVIEWED_TICKERS = {"AAPL US", "AMZN US", "JPM US", "MSFT US", "NVDA US"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _normalise_cik(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = re.sub(r"^CIK", "", text, flags=re.IGNORECASE).lstrip("0") or "0"
    if not digits.isdigit() or len(digits) > 10:
        return None
    return digits.zfill(10)


def _read_signals(path: str | Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if "numerai_ticker" not in frame.columns:
        raise ValueError(f"Signals input must contain numerai_ticker: {path}")
    values = frame["numerai_ticker"].dropna().astype(str).str.strip().str.upper()
    values = values[values.str.endswith(" US")]
    return values.value_counts().rename_axis("numerai_ticker").reset_index(name="validation_rows")


def _read_live(path: str | Path) -> set[str]:
    frame = pd.read_parquet(path, columns=["numerai_ticker"])
    values = frame["numerai_ticker"].dropna().astype(str).str.strip().str.upper()
    return set(values[values.str.endswith(" US")])


def load_company_tickers(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read SEC's current company_tickers JSON into canonical columns."""
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        records = list(payload.values())
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("SEC company_tickers JSON must be an object or list")
    rows: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        ticker = str(record.get("ticker", "")).strip().upper()
        cik = _normalise_cik(record.get("cik_str", record.get("cik")))
        title = str(record.get("title", "")).strip()
        if ticker and cik:
            rows.append({"sec_ticker": ticker, "cik": cik, "company_title": title})
    frame = pd.DataFrame(rows).drop_duplicates(["sec_ticker", "cik"])
    if frame.empty:
        raise ValueError("SEC company_tickers JSON yielded no valid rows")
    provenance = {
        "source_uri": SEC_COMPANY_TICKERS_URL,
        "snapshot_path": str(source),
        "snapshot_sha256": _sha256(source),
        "snapshot_bytes": int(source.stat().st_size),
        "snapshot_observed_at": None,
    }
    return frame, provenance


def fetch_company_tickers(output: str | Path, *, user_agent: str | None = None) -> dict[str, Any]:
    """Fetch and persist the official SEC company-ticker snapshot."""
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    client = SECClient(user_agent=user_agent, cache_dir=target.parent / ".sec-cache")
    response = client.get(SEC_COMPANY_TICKERS_URL)
    target.write_bytes(response.content)
    return {
        "source_uri": SEC_COMPANY_TICKERS_URL,
        "snapshot_path": str(target),
        "snapshot_sha256": hashlib.sha256(response.content).hexdigest(),
        "snapshot_bytes": len(response.content),
        "snapshot_observed_at": response.observed_at or _now(),
        "retrieval_from_cache": bool(response.from_cache),
    }


def build_candidates(
    validation_counts: pd.DataFrame,
    live_tickers: set[str],
    sec_companies: pd.DataFrame,
    *,
    cohort_size: int = DEFAULT_COHORT_SIZE,
    excluded: set[str] | None = None,
) -> pd.DataFrame:
    """Select a deterministic, frequent, currently live US cohort.

    A SEC ticker collision is retained as ``ambiguous`` and never appears in
    the CIK collection file.  The company-tickers snapshot is current-only, so
    every emitted row starts as ``candidate_current_snapshot``.
    """
    if cohort_size < 1:
        raise ValueError("cohort_size must be positive")
    excluded = {str(value).strip().upper() for value in (excluded or REVIEWED_TICKERS)}
    counts = validation_counts.copy()
    counts["numerai_ticker"] = counts["numerai_ticker"].astype(str).str.strip().str.upper()
    counts = counts[counts["numerai_ticker"].isin(live_tickers)]
    counts = counts[~counts["numerai_ticker"].isin(excluded)]
    counts["sec_ticker"] = counts["numerai_ticker"].str.split().str[0]
    joined = counts.merge(sec_companies, on="sec_ticker", how="inner", validate="many_to_many")
    cik_counts = joined.groupby("numerai_ticker")["cik"].nunique()
    joined["mapping_status"] = joined["numerai_ticker"].map(cik_counts).map(
        lambda value: "ambiguous_current_snapshot" if int(value) != 1 else "candidate_current_snapshot"
    )
    joined["mapping_basis"] = "SEC company_tickers current snapshot; dated filing evidence pending"
    joined["valid_from"] = pd.NaT
    joined["valid_to"] = pd.NaT
    joined = joined.sort_values(
        ["mapping_status", "validation_rows", "numerai_ticker", "cik"],
        ascending=[True, False, True, True],
        kind="mergesort",
    )
    # Keep all CIK variants for an ambiguous symbol for audit, but select only
    # uniquely mapped symbols for the bounded cohort size.
    valid = joined[joined["mapping_status"].eq("candidate_current_snapshot")]
    selected_tickers = valid["numerai_ticker"].drop_duplicates().head(cohort_size)
    selected = joined[joined["numerai_ticker"].isin(selected_tickers)].copy()
    return selected[
        [
            "numerai_ticker",
            "sec_ticker",
            "cik",
            "company_title",
            "validation_rows",
            "mapping_status",
            "mapping_basis",
            "valid_from",
            "valid_to",
        ]
    ].reset_index(drop=True)


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", required=True, help="validation Signals parquet")
    parser.add_argument("--live-signals", required=True, help="current live Signals parquet")
    parser.add_argument("--company-tickers", required=True, help="local SEC company_tickers.json")
    parser.add_argument("--fetch", action="store_true", help="fetch --company-tickers from SEC first")
    parser.add_argument("--cohort-size", type=int, default=DEFAULT_COHORT_SIZE)
    parser.add_argument("--output", required=True, help="candidate mapping parquet/csv/jsonl")
    parser.add_argument("--cik-output", required=True, help="one unique CIK per line")
    parser.add_argument("--manifest-output", required=True)
    parser.add_argument("--exclude", action="append", default=[], help="Numerai ticker to exclude; repeatable")
    args = parser.parse_args(argv)
    try:
        source_path = Path(args.company_tickers)
        fetch_provenance = None
        if args.fetch:
            fetch_provenance = fetch_company_tickers(source_path, user_agent=os.environ.get("SEC_USER_AGENT"))
        sec_companies, snapshot = load_company_tickers(source_path)
        counts = _read_signals(args.signals)
        live = _read_live(args.live_signals)
        candidates = build_candidates(
            counts,
            live,
            sec_companies,
            cohort_size=args.cohort_size,
            excluded=set(args.exclude) | REVIEWED_TICKERS,
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() == ".parquet":
            candidates.to_parquet(output, index=False)
        elif output.suffix.lower() == ".csv":
            candidates.to_csv(output, index=False)
        elif output.suffix.lower() in {".jsonl", ".ndjson"}:
            candidates.to_json(output, orient="records", lines=True, date_format="iso")
        else:
            raise ValueError("--output must end in .parquet, .csv, or .jsonl")
        ciks = sorted(candidates.loc[candidates["mapping_status"].eq("candidate_current_snapshot"), "cik"].unique())
        cik_path = Path(args.cik_output)
        cik_path.parent.mkdir(parents=True, exist_ok=True)
        cik_path.write_text("\n".join(ciks) + "\n", encoding="utf-8")
        manifest = {
            "command": "expand-universe",
            "created_at": _now(),
            "source_uri": SEC_COMPANY_TICKERS_URL,
            "snapshot": fetch_provenance or snapshot,
            "inputs": {
                "validation_signals": str(args.signals),
                "live_signals": str(args.live_signals),
                "validation_us_ticker_count": int(len(counts)),
                "live_us_ticker_count": int(len(live)),
            },
            "selection": {
                "cohort_size_requested": int(args.cohort_size),
                "candidate_rows": int(len(candidates)),
                "candidate_tickers": int(candidates["numerai_ticker"].nunique()),
                "unique_ciks": len(ciks),
                "excluded_tickers": sorted(set(args.exclude) | REVIEWED_TICKERS),
                "sort_rule": "validation_rows descending, then ticker and CIK ascending",
            },
            "mapping_policy": {
                "status": "candidate_current_snapshot",
                "historical_validity": "unresolved until dated DEI filing evidence is reviewed",
                "pit_safe": False,
                "next_step": "collect submissions/documents, extract-mappings, then manually resolve intervals",
            },
            "outputs": {"candidate_mapping": str(output), "cik_file": str(cik_path)},
        }
        _write_manifest(Path(args.manifest_output), manifest)
        print(f"Wrote {len(candidates)} candidate rows to {output}")
        print(f"Wrote {len(ciks)} unique CIKs to {cik_path}")
        print(f"Wrote manifest to {args.manifest_output}")
        return 0
    except (OSError, ValueError, requests.RequestException) as error:
        print(f"universe expansion failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
