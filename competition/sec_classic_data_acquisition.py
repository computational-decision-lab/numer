"""Resumable SEC acquisition and coverage audit for the frozen P0 support.

The Jupiter research support contains many non-US securities and historical
symbols.  SEC's current ticker file is useful for locating US issuers, but it is
not historical PIT evidence.  This module therefore keeps three states separate:

* ``current_symbol_candidate``: an exact current SEC symbol match;
* ``facts_downloaded``: a verified CompanyFacts snapshot for that CIK;
* ``verified_historical``: reserved for a reviewed filing/DEI interval.

The collector requires ``SEC_USER_AGENT`` with a real monitored contact email,
uses the existing rate-limited SEC client, and never changes training,
production, submissions, or frozen experiments.  It intentionally does not
promote current-symbol matches to historical mappings.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REQUIRED = ROOT / "local_research/neutralized_followup_evidence_20261112/SEC_REQUIRED_TICKERS.csv"
DEFAULT_OUT = ROOT / "local_research/sec_classic_data_acquisition_20261113"
TICKER_URL = "https://www.sec.gov/files/company_tickers_exchange.json"

# The SEC helper lives in the Signals example package and is intentionally not
# installed as a global dependency.  Keep this entry point runnable from the
# repository root without modifying the existing package.
sys.path.insert(0, str(ROOT / "example-scripts/signals"))
from sec_fundamental.sec_client import SECClient  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cik(value: Any) -> str:
    digits = str(value).strip().upper().removeprefix("CIK").lstrip("0") or "0"
    if not digits.isdigit():
        raise ValueError(f"invalid CIK: {value!r}")
    return digits.zfill(10)


def _symbol(ticker: Any) -> str:
    value = str(ticker).strip().upper()
    return value.rsplit(" ", 1)[0] if " " in value else value


def _country(ticker: Any) -> str | None:
    value = str(ticker).strip().upper()
    return value.rsplit(" ", 1)[1] if " " in value else None


def load_required(path: str | Path = DEFAULT_REQUIRED) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"numerai_ticker": "string"})
    required = {"numerai_ticker", "first_required_date", "last_required_date", "required_observations"}
    if not required.issubset(frame.columns):
        raise ValueError(f"required support is missing columns: {sorted(required - set(frame.columns))}")
    if frame.numerai_ticker.isna().any() or frame.numerai_ticker.duplicated().any():
        raise ValueError("required support tickers must be nonmissing and unique")
    result = frame.copy()
    result["symbol"] = result.numerai_ticker.map(_symbol)
    result["country"] = result.numerai_ticker.map(_country)
    return result


def parse_ticker_payload(payload: dict[str, Any]) -> pd.DataFrame:
    fields = payload.get("fields")
    rows = payload.get("data")
    if not isinstance(fields, list) or not isinstance(rows, list):
        raise ValueError("SEC ticker payload must contain list fields and data")
    frame = pd.DataFrame(rows, columns=[str(value) for value in fields])
    expected = {"cik", "name", "ticker", "exchange"}
    if not expected.issubset(frame.columns):
        raise ValueError(f"SEC ticker payload missing columns: {sorted(expected - set(frame.columns))}")
    frame = frame[["cik", "name", "ticker", "exchange"]].copy()
    frame["cik"] = frame["cik"].map(_cik)
    frame["ticker"] = frame["ticker"].astype("string").str.strip().str.upper()
    frame["exchange"] = frame["exchange"].astype("string").str.strip().str.upper()
    if frame.ticker.isna().any() or frame[["cik", "ticker"]].duplicated().any():
        raise ValueError("SEC ticker payload contains invalid or duplicate CIK/ticker rows")
    return frame.sort_values(["ticker", "cik"], kind="mergesort").reset_index(drop=True)


def build_current_candidates(required: pd.DataFrame, sec_tickers: pd.DataFrame) -> pd.DataFrame:
    """Join exact US symbols while preserving every required ticker."""
    us = sec_tickers.copy()
    us["_symbol"] = us.ticker.astype(str)
    grouped = {
        symbol: group.to_dict(orient="records")
        for symbol, group in us.groupby("_symbol", sort=False)
    }
    records: list[dict[str, Any]] = []
    for row in required.itertuples(index=False):
        candidates = grouped.get(str(row.symbol).upper(), []) if row.country == "US" else []
        if len(candidates) == 1:
            match = candidates[0]
            status = "current_symbol_candidate"
            cik = match["cik"]
        elif len(candidates) > 1:
            match = candidates[0]
            status = "current_symbol_ambiguous"
            cik = None
        else:
            match = {"cik": None, "name": None, "ticker": None, "exchange": None}
            status = "unsupported_or_no_current_match" if row.country != "US" else "no_current_match"
            cik = None
        records.append(
            {
                "numerai_ticker": str(row.numerai_ticker),
                "symbol": str(row.symbol),
                "country": row.country,
                "first_required_date": str(row.first_required_date),
                "last_required_date": str(row.last_required_date),
                "required_observations": int(row.required_observations),
                "cik": cik,
                "sec_name": match.get("name"),
                "sec_ticker": match.get("ticker"),
                "sec_exchange": match.get("exchange"),
                "mapping_status": status,
                "historical_mapping_status": "unverified",
            }
        )
    return pd.DataFrame(records).sort_values("numerai_ticker", kind="mergesort").reset_index(drop=True)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare(required_path: Path, output_dir: Path, user_agent: str | None) -> dict[str, Any]:
    """Fetch and freeze the small SEC symbol index, then build candidates."""
    client = SECClient(user_agent=user_agent, cache_dir=None)
    response = client.get(TICKER_URL)
    raw_path = output_dir / "raw" / "company_tickers_exchange.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(response.content)
    payload = response.json()
    sec_tickers = parse_ticker_payload(payload)
    required = load_required(required_path)
    candidates = build_current_candidates(required, sec_tickers)
    candidates_path = output_dir / "current_symbol_candidates.parquet"
    candidates.to_parquet(candidates_path, index=False)
    sec_index_path = output_dir / "sec_ticker_index.parquet"
    sec_tickers.to_parquet(sec_index_path, index=False)
    summary = {
        "version": "sec-classic-acquisition-v1",
        "created_utc": _utc_now(),
        "required_support": {
            "path": str(required_path),
            "sha256": _sha256(required_path),
            "tickers": int(len(required)),
            "rows": int(required.required_observations.sum()),
        },
        "sec_ticker_source": {"url": TICKER_URL, "path": str(raw_path), "sha256": _sha256(raw_path), "status_code": response.status_code},
        "candidate_rows": int(len(candidates)),
        "candidate_counts": candidates.mapping_status.value_counts(dropna=False).to_dict(),
        "candidate_ciks": int(candidates.cik.notna().sum()),
        "facts_downloaded": 0,
        "historical_mapping_verified": 0,
        "selection_eligible": False,
        "training_performed": False,
        "submission_performed": False,
        "note": "Current SEC symbols are only acquisition candidates. Historical PIT mapping remains unverified until filing/DEI evidence is reviewed.",
    }
    _write_json(output_dir / "PREPARE.json", summary)
    return summary


def collect_facts(required_path: Path, output_dir: Path, *, start: int = 0, limit: int | None = None, user_agent: str | None) -> dict[str, Any]:
    """Collect resumable CompanyFacts snapshots for exact current US candidates."""
    candidates_path = output_dir / "current_symbol_candidates.parquet"
    if not candidates_path.is_file():
        raise FileNotFoundError(f"run prepare first: {candidates_path}")
    candidates = pd.read_parquet(candidates_path)
    ciks = sorted(set(candidates.loc[candidates.mapping_status.eq("current_symbol_candidate"), "cik"].dropna().astype(str)))
    selected = ciks[start:] if limit is None else ciks[start : start + limit]
    facts_root = output_dir / "raw" / "companyfacts"
    facts_root.mkdir(parents=True, exist_ok=True)
    client = SECClient(user_agent=user_agent, cache_dir=None)
    rows: list[dict[str, Any]] = []
    for cik in selected:
        path = facts_root / f"CIK{_cik(cik)}.json"
        sidecar = path.with_suffix(path.suffix + ".provenance.json")
        if path.is_file() and sidecar.is_file():
            try:
                prior = json.loads(sidecar.read_text(encoding="utf-8"))
                if prior.get("sha256") == _sha256(path):
                    rows.append({"cik": _cik(cik), "path": str(path), "sha256": prior["sha256"], "status": "existing_verified"})
                    continue
            except (OSError, ValueError, KeyError):
                pass
        try:
            response = client.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{_cik(cik)}.json")
            path.write_bytes(response.content)
            provenance = {"source_uri": response.url, "sha256": response.sha256, "status_code": response.status_code, "retrieved_at": _utc_now(), "first_seen_at": response.observed_at}
            _write_json(sidecar, provenance)
            rows.append({"cik": _cik(cik), "path": str(path), "sha256": response.sha256, "status": "downloaded"})
        except Exception as exc:  # keep a resumable error ledger
            rows.append({"cik": _cik(cik), "path": str(path), "status": "error", "error_type": type(exc).__name__, "error": str(exc)})
    ledger = output_dir / f"companyfacts_batch_{start}_{start + len(selected)}.json"
    _write_json(ledger, {"created_utc": _utc_now(), "start": start, "requested": len(selected), "rows": rows})
    all_files = sorted(facts_root.glob("CIK*.json"))
    summary = {"created_utc": _utc_now(), "start": start, "requested": len(selected), "downloaded_or_existing": sum(row["status"] in {"downloaded", "existing_verified"} for row in rows), "errors": sum(row["status"] == "error" for row in rows), "facts_files": len(all_files), "selection_eligible": False, "historical_mapping_verified": 0, "training_performed": False, "submission_performed": False}
    _write_json(output_dir / "FACTS_PROGRESS.json", summary)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--required", type=Path, default=DEFAULT_REQUIRED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    facts = sub.add_parser("collect-facts")
    facts.add_argument("--start", type=int, default=0)
    facts.add_argument("--limit", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "prepare":
        summary = prepare(args.required, args.output_dir, os.environ.get("SEC_USER_AGENT"))
    else:
        summary = collect_facts(args.required, args.output_dir, start=args.start, limit=args.limit, user_agent=os.environ.get("SEC_USER_AGENT"))
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
