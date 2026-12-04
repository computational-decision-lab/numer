"""Read-only date-level audit of Numerai target maturity.

The audit reports which dates have a complete finite [0, 1] cross-section for an
explicit target. It does not infer maturity from a nominal horizon, approve a
release, or modify any data. Callers must pass the resulting cutoff explicitly
to ``competition.oof_store.write_oof_store`` after reviewing the contract.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_target_maturity(
    input_path: str | Path,
    *,
    target_col: str = "target_jupiter_60",
    date_col: str = "date",
) -> dict[str, object]:
    """Return date-level finite-label coverage and a conservative cutoff."""
    input_path = Path(input_path)
    frame = pd.read_parquet(input_path, columns=[date_col, target_col])
    if frame.empty:
        raise ValueError("target maturity input is empty")
    if frame[date_col].isna().any():
        raise ValueError("date column contains missing values")
    if frame[[date_col, target_col]].isna().all(axis=1).any():
        raise ValueError("a row cannot have both missing date and target")
    dates = pd.to_datetime(frame[date_col], format="mixed", errors="raise", utc=True)
    numeric = pd.to_numeric(frame[target_col], errors="coerce")
    values = numeric.to_numpy(dtype="float64")
    finite = np.isfinite(values)
    valid = finite & (values >= 0.0) & (values <= 1.0)
    grouped = pd.DataFrame({"date": dates, "finite": finite, "valid": valid}).groupby("date", sort=True).agg(
        rows=("finite", "size"),
        finite_targets=("finite", "sum"),
        valid_targets=("valid", "sum"),
    )
    grouped["complete"] = grouped["rows"].eq(grouped["valid_targets"])
    incomplete_dates = grouped.index[~grouped["complete"]]
    complete_dates = grouped.index[grouped["complete"]]
    first_incomplete = incomplete_dates.min() if len(incomplete_dates) else None
    latest_complete = complete_dates.max() if len(complete_dates) else None
    if first_incomplete is None:
        contiguous = latest_complete
        complete_after_incomplete = False
    else:
        before = grouped.loc[grouped.index < first_incomplete]
        contiguous = before.index.max() if len(before) and before["complete"].all() else None
        complete_after_incomplete = bool(grouped.loc[grouped.index > first_incomplete, "complete"].any())
    rows = [
        {
            "date": date.isoformat(),
            "rows": int(row.rows),
            "finite_targets": int(row.finite_targets),
            "valid_targets": int(row.valid_targets),
            "missing_or_invalid": int(row.rows - row.valid_targets),
            "complete": bool(row.complete),
        }
        for date, row in grouped.iterrows()
    ]
    return {
        "audit_version": "target-maturity-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "input": {
            "path": str(input_path),
            "sha256": sha256_file(input_path),
            "rows": int(len(frame)),
            "dates": int(len(grouped)),
            "target": target_col,
            "date_column": date_col,
        },
        "date_stats": rows,
        "summary": {
            "first_date": grouped.index.min().isoformat(),
            "last_date": grouped.index.max().isoformat(),
            "complete_dates": int(grouped["complete"].sum()),
            "incomplete_dates": int((~grouped["complete"]).sum()),
            "first_incomplete_date": first_incomplete.isoformat() if first_incomplete is not None else None,
            "latest_complete_date": latest_complete.isoformat() if latest_complete is not None else None,
            "conservative_contiguous_maturity_cutoff": contiguous.isoformat() if contiguous is not None else None,
            "complete_date_after_first_incomplete": complete_after_incomplete,
            "overall_finite_fraction": float(finite.mean()),
            "overall_valid_fraction": float(valid.mean()),
        },
        "interpretation": "diagnostic only; review the active tournament contract before using the cutoff",
    }


def render_markdown(result: dict[str, object]) -> str:
    summary = result["summary"]
    lines = [
        "# Target Maturity Audit",
        "",
        f"Input: `{result['input']['path']}`  ",
        f"Target: `{result['input']['target']}`  ",
        f"Read-only: `{result['read_only']}`  ",
        "",
        "## Summary",
        "",
        f"- Date range: `{summary['first_date']}` → `{summary['last_date']}`",
        f"- Complete dates: `{summary['complete_dates']}`; incomplete dates: `{summary['incomplete_dates']}`",
        f"- First incomplete date: `{summary['first_incomplete_date']}`",
        f"- Latest complete date: `{summary['latest_complete_date']}`",
        f"- Conservative contiguous cutoff: `{summary['conservative_contiguous_maturity_cutoff']}`",
        f"- Complete date after first incomplete: `{summary['complete_date_after_first_incomplete']}`",
        f"- Overall finite target fraction: `{summary['overall_finite_fraction']:.6f}`",
        f"- Overall target fraction in `[0, 1]`: `{summary['overall_valid_fraction']:.6f}`",
        "",
        "The cutoff is diagnostic only. It must be reviewed against the active round contract and passed explicitly to the OOF store; this audit does not authorize model selection or submission.",
        "",
        "## Date Coverage",
        "",
        "| Date | Rows | Finite targets | Valid targets | Missing/invalid | Complete |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for row in result["date_stats"]:
        lines.append(f"| {row['date']} | {row['rows']} | {row['finite_targets']} | {row['valid_targets']} | {row['missing_or_invalid']} | {row['complete']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--target", default="target_jupiter_60")
    parser.add_argument("--date-column", default="date")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args(argv)
    result = audit_target_maturity(args.input, target_col=args.target, date_col=args.date_column)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown = args.markdown or args.output.with_suffix(".md")
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "cutoff": result["summary"]["conservative_contiguous_maturity_cutoff"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
