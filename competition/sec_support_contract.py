"""Build a read-only SEC data-completion contract for a fixed Numerai support.

This module deliberately does not collect data or infer historical identities.  It
audits an immutable ``id/date/era`` support, optionally validates an explicit
historical mapping through :mod:`competition.sec_mapping_contract`, and checks
whether referenced CompanyFacts/submissions files have local byte provenance.

The output is a coverage and gap contract, not a feature table and not a model
training input.  A mapping is accepted only when it contains explicit half-open
intervals and evidence files that pass the existing mapping contract.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUPPORT = (
    ROOT / "local_research/p0_slope_validation_20261112/frozen/fold0_train_keys.parquet",
    ROOT / "local_research/p0_slope_validation_20261112/frozen/fold0_validation_keys.parquet",
    ROOT / "local_research/p0_slope_validation_20261112/frozen/fold1_train_keys.parquet",
    ROOT / "local_research/p0_slope_validation_20261112/frozen/fold1_validation_keys.parquet",
)
DEFAULT_OUTPUT_DIR = ROOT / "local_research/sec_data_completion_20261113"
TICKER_RE = re.compile(r"^(?P<symbol>.+) (?P<market>[A-Z]{2})$")
CIK_RE = re.compile(r"^CIK(?P<cik>[0-9]{10})\\.json$")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_dump(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _parse_dates(values: pd.Series, name: str) -> pd.Series:
    parsed = pd.to_datetime(values, format="mixed", errors="raise", utc=True)
    if parsed.isna().any() or not parsed.eq(parsed.dt.normalize()).all():
        raise ValueError(f"{name} must contain UTC-midnight dates")
    return parsed


def _ticker_from_id(values: pd.Series) -> pd.Series:
    text = values.astype("string")
    pieces = text.str.split(":", n=1, expand=True)
    if pieces.shape[1] != 2 or pieces[0].isna().any() or pieces[1].isna().any():
        raise ValueError("support id must have the form date:ticker")
    id_dates = _parse_dates(pieces[0], "id date")
    if id_dates.empty:
        raise ValueError("support must be nonempty")
    return pieces[1].astype("string")


def load_support(paths: Iterable[str | Path]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Load and validate frozen support keys without reading labels or features."""
    frames: list[pd.DataFrame] = []
    source_rows: list[dict[str, Any]] = []
    for value in paths:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path, columns=["id", "date", "era"])
        if set(frame.columns) != {"id", "date", "era"}:
            raise ValueError(f"support columns mismatch: {path}")
        if frame.empty or frame.id.isna().any() or frame.id.duplicated().any() or frame.isna().any().any():
            raise ValueError(f"support contains duplicate/missing keys: {path}")
        dates = _parse_dates(frame["date"], "date")
        tickers = _ticker_from_id(frame["id"])
        id_dates = _parse_dates(frame.id.astype("string").str.split(":", n=1).str[0], "id date")
        if not id_dates.equals(dates):
            raise ValueError(f"id/date mismatch: {path}")
        frame = pd.DataFrame({"id": frame.id.astype("string"), "date": dates, "era": frame.era.astype("string"), "numerai_ticker": tickers})
        frame["market"] = frame["numerai_ticker"].map(lambda value: (match.group("market") if (match := TICKER_RE.match(str(value))) else "UNKNOWN"))
        frame["source_file"] = str(path)
        frames.append(frame)
        source_rows.append({"path": str(path), "sha256": sha256(path), "rows": int(len(frame)), "dates": int(frame.date.nunique()), "tickers": int(frame.numerai_ticker.nunique())})
    combined = pd.concat(frames, ignore_index=True)
    # The same key occurs in two folds in the frozen support; retain one copy
    # for coverage counts while retaining source-level counts above.
    if combined.id.duplicated().any():
        combined = combined.drop_duplicates("id", keep="first").reset_index(drop=True)
    if combined.id.duplicated().any():
        raise AssertionError("deduplication failed")
    return combined, source_rows


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() in {".csv", ".tsv"}:
        # Keep CIKs and evidence hashes as exact text.  Numeric inference would
        # strip leading zeros and make the strict mapping contract reject valid
        # evidence or, worse, silently change an identifier.
        return pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",", dtype=str, keep_default_na=False)
    raise ValueError(f"mapping must be parquet/csv/tsv: {path}")


def _normalise_cik(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit() or int(text) <= 0:
        return None
    return text.zfill(10)


def _json_object(path: Path) -> tuple[bool, str | None, dict[str, Any] | None]:
    try:
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        payload = json.loads(body)
    except (OSError, ValueError, TypeError):
        return False, None, None
    return isinstance(payload, dict), digest, payload if isinstance(payload, dict) else None


def _candidate_file(root: Path | None, cik: str, *, suffix: str = ".json") -> Path | None:
    if root is None:
        return None
    names = [f"CIK{cik}{suffix}", f"{cik}{suffix}"]
    candidates = [root / name for name in names]
    nested = root / f"CIK{cik}"
    candidates.extend(nested / name for name in names)
    for path in candidates:
        if path.is_file():
            return path
    return None


def _provenance_status(path: Path, *, expected_uri_prefix: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(path), "exists": path.is_file(), "valid_json": False, "provenance": False, "sha256": None, "reason": None}
    if not path.is_file():
        result["reason"] = "missing_file"
        return result
    valid, digest, payload = _json_object(path)
    result.update({"valid_json": valid, "sha256": digest})
    if not valid or payload is None:
        result["reason"] = "invalid_json_object"
        return result
    sidecar = path.with_suffix(path.suffix + ".provenance.json")
    try:
        provenance = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        result["reason"] = "missing_or_invalid_provenance"
        return result
    matches = provenance.get("sha256") == digest and int(provenance.get("status_code", 0)) == 200
    if expected_uri_prefix is not None:
        matches = matches and str(provenance.get("source_uri", "")).startswith(expected_uri_prefix)
    result["provenance"] = bool(matches)
    result["provenance_path"] = str(sidecar)
    result["source_uri"] = provenance.get("source_uri")
    result["first_seen_at"] = provenance.get("first_seen_at")
    if not matches:
        result["reason"] = "provenance_mismatch"
    return result


def _facts_status(root: Path | None, ciks: Iterable[str]) -> dict[str, dict[str, Any]]:
    statuses: dict[str, dict[str, Any]] = {}
    for cik in sorted(set(ciks)):
        path = _candidate_file(root, cik)
        status = {"cik": cik, "available": False, "path": None, "sha256": None, "reason": "no_companyfacts_root" if root is None else "missing_file"}
        if path is not None:
            checked = _provenance_status(path, expected_uri_prefix=f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
            valid, _, payload = _json_object(path)
            schema_valid = bool(valid and isinstance(payload, dict) and isinstance(payload.get("facts"), dict))
            status.update({"available": bool(checked["valid_json"] and checked["provenance"] and schema_valid), "path": str(path), "sha256": checked.get("sha256"), "schema_valid": schema_valid, "reason": checked.get("reason")})
            if checked["valid_json"] and checked["provenance"] and not schema_valid:
                status["reason"] = "invalid_companyfacts_schema"
        statuses[cik] = status
    return statuses


def _current_sec_candidates(path: Path | None, support_tickers: Iterable[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Match an SEC current ticker census without treating it as historical evidence."""
    columns = ["numerai_ticker", "current_sec_cik", "current_sec_title", "current_sec_candidate_status"]
    empty = pd.DataFrame(columns=columns)
    if path is None:
        return empty, {"status": "CURRENT_TICKER_CENSUS_MISSING", "path": None, "matched_tickers": 0, "unique_ciks": 0}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        return empty, {"status": "CURRENT_TICKER_CENSUS_INVALID", "path": str(path), "error": str(exc), "matched_tickers": 0, "unique_ciks": 0}
    rows = list(payload.values()) if isinstance(payload, dict) else payload if isinstance(payload, list) else []
    census = pd.DataFrame(rows)
    required = {"ticker", "cik_str"}
    if not required.issubset(census.columns):
        return empty, {"status": "CURRENT_TICKER_CENSUS_INVALID", "path": str(path), "error": "missing ticker/cik_str columns", "matched_tickers": 0, "unique_ciks": 0}
    census["ticker"] = census["ticker"].astype("string").str.strip().str.upper()
    census["cik"] = census["cik_str"].map(_normalise_cik)
    census["title"] = census.get("title", pd.Series("", index=census.index)).fillna("").astype("string")
    census = census.dropna(subset=["ticker", "cik"])
    ticker_groups = census.groupby("ticker", sort=False)["cik"].agg(lambda values: tuple(sorted(set(values))))
    support = pd.DataFrame({"numerai_ticker": sorted(set(map(str, support_tickers)))})
    support["symbol"] = support.numerai_ticker.str.replace(r" [A-Z]{2}$", "", regex=True)
    support["market"] = support.numerai_ticker.str.extract(r" ([A-Z]{2})$")[0].fillna("UNKNOWN")
    support = support.merge(census[["ticker", "cik", "title"]].drop_duplicates("ticker"), left_on="symbol", right_on="ticker", how="left")
    status: list[str] = []
    cik_values: list[str | None] = []
    titles: list[str | None] = []
    for symbol, row in support.iterrows():
        # SEC's company_tickers census is a US issuer/listing census.  Matching
        # a symbol such as ``AA GB`` to a US ``AA`` would create a false CIK.
        if row["market"] != "US":
            cik_values.append(None)
            titles.append(None)
            status.append("non_us_market_not_sec_candidate")
            continue
        candidate_ciks = ticker_groups.get(row["symbol"], ())
        if len(candidate_ciks) == 1:
            cik_values.append(candidate_ciks[0])
            title = census.loc[census.ticker.eq(row["symbol"]), "title"]
            titles.append(str(title.iloc[0]) if len(title) else None)
            status.append("current_listing_candidate_not_historical")
        elif len(candidate_ciks) > 1:
            cik_values.append(None)
            titles.append(None)
            status.append("current_listing_ambiguous")
        else:
            cik_values.append(None)
            titles.append(None)
            status.append("no_current_listing_candidate")
    support["current_sec_cik"] = pd.array(cik_values, dtype="string")
    support["current_sec_title"] = pd.array(titles, dtype="string")
    support["current_sec_candidate_status"] = status
    support = support[["numerai_ticker", "current_sec_cik", "current_sec_title", "current_sec_candidate_status"]]
    return support, {
        "status": "CURRENT_TICKER_CENSUS_LOADED_NOT_HISTORICAL_MAPPING",
        "path": str(path),
        "sha256": sha256(path),
        "census_rows": int(len(census)),
        "matched_tickers": int(support.current_sec_cik.notna().sum()),
        "ambiguous_tickers": int(support.current_sec_candidate_status.eq("current_listing_ambiguous").sum()),
        "unique_ciks": int(support.current_sec_cik.dropna().nunique()),
        "historical_mapping_eligible": False,
    }


def _mapping_coverage(support: pd.DataFrame, mapping_path: Path | None, evidence_root: Path | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    if mapping_path is None:
        result = support[["id", "date", "numerai_ticker"]].copy()
        result["mapping_status"] = "unmapped_no_mapping_artifact"
        result["cik"] = pd.NA
        return result, {"status": "MAPPING_ARTIFACT_MISSING", "path": None}
    from competition.sec_mapping_contract import apply_mapping, validate_mapping

    raw = _read_table(mapping_path)
    root = evidence_root or mapping_path.parent
    try:
        validated = validate_mapping(raw, evidence_root=root)
        mapped = apply_mapping(support[["id", "date", "numerai_ticker"]], validated, evidence_root=root)
    except (OSError, ValueError, TypeError) as exc:
        return support[["id", "date", "numerai_ticker"]].assign(mapping_status="MAPPING_ARTIFACT_INVALID", cik=pd.NA), {"status": "MAPPING_ARTIFACT_INVALID", "path": str(mapping_path), "error": str(exc), "sha256": sha256(mapping_path)}
    return mapped, {"status": "MAPPING_ARTIFACT_VALIDATED", "path": str(mapping_path), "sha256": sha256(mapping_path), "rows": int(len(validated)), "evidence_root": str(root)}


def build_contract(
    support_paths: Iterable[str | Path] = DEFAULT_SUPPORT,
    *,
    mapping_path: str | Path | None = None,
    evidence_root: str | Path | None = None,
    companyfacts_dir: str | Path | None = None,
    submissions_dir: str | Path | None = None,
    current_tickers_path: str | Path | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    support, sources = load_support(support_paths)
    current_candidates, current_meta = _current_sec_candidates(Path(current_tickers_path) if current_tickers_path else None, support.numerai_ticker)
    mapping, mapping_meta = _mapping_coverage(support, Path(mapping_path) if mapping_path else None, Path(evidence_root) if evidence_root else None)
    mapped_ciks = mapping.loc[mapping.mapping_status.eq("verified_historical"), "cik"].dropna().map(_normalise_cik).dropna().tolist()
    facts = _facts_status(Path(companyfacts_dir) if companyfacts_dir else None, mapped_ciks)
    mapping["cik"] = mapping["cik"].map(_normalise_cik)
    mapping["facts_status"] = mapping["cik"].map(lambda value: "available" if value in facts and facts[value]["available"] else ("missing" if value else "not_mapped"))
    ticker = support.groupby("numerai_ticker", sort=True).agg(first_required_date=("date", "min"), last_required_date=("date", "max"), required_observations=("id", "size"), market=("market", "first")).reset_index()
    row_mapping = (
        mapping.groupby("numerai_ticker", sort=False)
        .agg(
            mapping_status=("mapping_status", lambda values: ";".join(sorted(set(map(str, values))))),
            mapped_observations=("mapping_status", lambda values: int(pd.Series(values).eq("verified_historical").sum())),
            fact_available_observations=("facts_status", lambda values: int(pd.Series(values).eq("available").sum())),
        )
        .reset_index()
    )
    ticker = ticker.merge(row_mapping, on="numerai_ticker", how="left")
    ticker["mapping_status"] = ticker.mapping_status.fillna("unmapped_no_mapping_artifact")
    ticker["mapped_observations"] = ticker.mapped_observations.fillna(0).astype(int)
    ticker["fact_available_observations"] = ticker.fact_available_observations.fillna(0).astype(int)
    ticker = ticker.merge(current_candidates, on="numerai_ticker", how="left")
    ticker["current_sec_candidate_status"] = ticker.current_sec_candidate_status.fillna("no_current_listing_candidate")
    ticker["gap_reason"] = np.select([
        ticker.mapped_observations.eq(0),
        ticker.fact_available_observations.lt(ticker.mapped_observations),
    ], ["no_verified_historical_mapping", "companyfacts_missing_or_unverified"], default="support_ready_for_feature_contract")
    summary = {
        "contract_version": "sec-support-completion-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "network_access": False,
        "labels_read": False,
        "features_read": False,
        "model_training_performed": False,
        "submission_performed": False,
        "support": {
            "sources": sources,
            "unique_observations": int(len(support)),
            "unique_tickers": int(support.numerai_ticker.nunique()),
            "unique_dates": int(support.date.nunique()),
            "first_date": support.date.min().isoformat(),
            "last_date": support.date.max().isoformat(),
            "market_counts": {str(k): int(v) for k, v in support.market.value_counts().sort_index().items()},
        },
        "mapping": mapping_meta,
        "current_ticker_census": current_meta,
        "companyfacts": {
            "root": str(companyfacts_dir) if companyfacts_dir else None,
            "mapped_ciks": int(len(set(mapped_ciks))),
            "verified_files": int(sum(value["available"] for value in facts.values())),
            "missing_or_unverified_files": int(sum(not value["available"] for value in facts.values())),
            "files": facts,
        },
        "submissions_root": str(submissions_dir) if submissions_dir else None,
        "gates": {
            "support_contract_valid": True,
            "historical_mapping_valid": mapping_meta.get("status") == "MAPPING_ARTIFACT_VALIDATED",
            "companyfacts_provenance_complete_for_mapped_ciks": bool(facts) and all(value["available"] for value in facts.values()),
            "classic_sec_feature_training_allowed": False,
        },
        "decision": "SEC_SUPPORT_INCOMPLETE" if mapping_meta.get("status") != "MAPPING_ARTIFACT_VALIDATED" or not facts or not all(value["available"] for value in facts.values()) else "SEC_RAW_SUPPORT_READY_FEATURE_BUILD_PENDING",
        "note": "This contract inventories only the supplied frozen support. It does not claim full Classic coverage, historical semantic mapping truth, or predictive value.",
    }
    return summary, ticker


def render_markdown(summary: dict[str, Any], ticker: pd.DataFrame) -> str:
    support = summary["support"]
    mapping = summary["mapping"]
    facts = summary["companyfacts"]
    lines = [
        "# SEC 数据补齐合同 · 2026-11-13",
        "",
        f"决策：**{summary['decision']}**  ",
        "网络访问：`false`；标签/特征读取：`false`；训练/提交：`false`。",
        "",
        "## 支持范围",
        "",
        f"冻结支持包含 `{support['unique_observations']:,}` 个唯一股票日、`{support['unique_tickers']:,}` 个 ticker、`{support['unique_dates']:,}` 个日期，时间范围 `{support['first_date'][:10]}` 至 `{support['last_date'][:10]}`。这是 P0 抽样研究支持，不是完整 Classic 股票池。",
        "",
        "市场代码分布：" + ", ".join(f"`{key}` {value:,}" for key, value in support["market_counts"].items()) + ".",
        "",
        "## 数据状态",
        "",
        f"- 历史映射：`{mapping.get('status')}`。当前未把单一 CIK、当前 ticker 或代码后缀推断为历史映射。",
        f"- CompanyFacts：映射到的 CIK `{facts['mapped_ciks']}` 个，已通过原始 JSON 与 provenance 哈希校验 `{facts['verified_files']}` 个。",
        "- SEC 特征建模：阻塞。必须先有逐 ticker 的历史映射、逐 accession 原始文件、严格 `available_at < prediction_timestamp` 和完整缺失原因。",
        "",
        "## ticker 缺口摘要",
        "",
        "| 状态 | ticker 数 | 股票日数 |",
        "|---|---:|---:|",
    ]
    grouped = ticker.groupby("gap_reason", sort=True).agg(tickers=("numerai_ticker", "size"), observations=("required_observations", "sum"))
    for name, row in grouped.iterrows():
        lines.append(f"| `{name}` | {int(row.tickers):,} | {int(row.observations):,} |")
    lines += [
        "",
        "## 后续准入条件",
        "",
        "1. 提供人工审核的 `[valid_from, valid_to)` ticker/CIK 映射，保留来源文件与 SHA-256。",
        "2. 对每个映射 CIK 提供 CompanyFacts 原始快照、submissions/filing 元数据及 provenance；不能用当前文件回填历史。",
        "3. 运行季度收入同比工厂，保留未覆盖股票和缺失原因；在固定支持上预注册 Unity+coverage 与 Unity+coverage+revenue 的单一消融。",
        "4. 完成独立 OOF 和中性化增量诊断后，才能讨论 SEC 候选；本合同不批准训练或生产。",
        "",
        "本报告只审计本地输入，不发起网络请求、不读标签、不训练模型、不上传或提交 Numerai。",
    ]
    return "\n".join(lines) + "\n"


def write_contract(summary: dict[str, Any], ticker: pd.DataFrame, output_dir: str | Path, *, overwrite: bool = False) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {name: output / name for name in ("SEC_SUPPORT_CONTRACT.json", "SEC_SUPPORT_TICKER_GAPS.csv", "SEC_SUPPORT_CONTRACT.md")}
    if not overwrite:
        existing = [str(path) for path in paths.values() if path.exists()]
        if existing:
            raise FileExistsError("refusing to overwrite: " + ", ".join(existing))
    ticker.to_csv(paths["SEC_SUPPORT_TICKER_GAPS.csv"], index=False)
    summary = dict(summary)
    summary["ticker_gap_sha256"] = sha256(paths["SEC_SUPPORT_TICKER_GAPS.csv"])
    summary["artifacts"] = {key: str(path) for key, path in paths.items()}
    _json_dump(paths["SEC_SUPPORT_CONTRACT.json"], summary)
    paths["SEC_SUPPORT_CONTRACT.md"].write_text(render_markdown(summary, ticker), encoding="utf-8")
    return {key: str(path) for key, path in paths.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support", action="append", type=Path, help="Frozen support parquet; repeatable. Defaults to P0 fold key files.")
    parser.add_argument("--mapping", type=Path, help="Explicit historical mapping CSV/Parquet; no inference is performed.")
    parser.add_argument("--evidence-root", type=Path, help="Root for mapping source_path evidence.")
    parser.add_argument("--companyfacts-dir", type=Path, help="Local CIK CompanyFacts JSON directory.")
    parser.add_argument("--submissions-dir", type=Path, help="Recorded for the contract; no submissions are downloaded.")
    parser.add_argument("--current-tickers-json", type=Path, help="Optional SEC company_tickers.json snapshot; current candidates are never accepted as historical mapping.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing this script's own output files.")
    args = parser.parse_args(argv)
    summary, ticker = build_contract(args.support or DEFAULT_SUPPORT, mapping_path=args.mapping, evidence_root=args.evidence_root, companyfacts_dir=args.companyfacts_dir, submissions_dir=args.submissions_dir, current_tickers_path=args.current_tickers_json)
    paths = write_contract(summary, ticker, args.output_dir, overwrite=args.overwrite)
    print(json.dumps({"decision": summary["decision"], "artifacts": paths}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
