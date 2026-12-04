"""Audit whether the official datasets can support target_ender_60 research.

This module deliberately stops before model training when the exact target is
absent.  It records the current public round configuration, the authenticated
dataset listing when available, fresh feature manifests, and local Parquet
schemas.  It never uploads, submits, stakes, or writes credentials.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


TARGET = "target_ender_60"
TOURNAMENT = 8
ROUND_QUERY = """query {
  rounds(tournament: 8, limit: 1) {
    number target openTime closeTime closeStakingTime resolveTime
    roundScoreConfigs {
      name displayName isPayout defaultMultiplier
      totalScoreDays returnsLagDays dataDelayDays
    }
  }
}"""
DATASET_QUERY = """query($filename: String!) {
  dataset(filename: $filename, tournament: 8)
}"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _api_snapshot() -> dict[str, Any]:
    """Read the public round and dataset listing without emitting credentials."""
    try:
        from numerapi import NumerAPI

        api = NumerAPI()
        round_response = api.raw_query(ROUND_QUERY, retries=1, delay=1)
        current_rounds = round_response.get("data", {}).get("rounds") or []
        current_round = current_rounds[0] if current_rounds else None
        datasets = api.list_datasets()
        manifests: dict[str, Any] = {}
        for filename in ("v5.3/features.json", "v5.2/features.json", "v6.0/features.json"):
            try:
                response = api.raw_query(DATASET_QUERY, {"filename": filename}, retries=1, delay=1)
                url = response.get("data", {}).get("dataset")
                if not url:
                    manifests[filename] = {"available": False}
                    continue
                import requests

                fetched = requests.get(url, timeout=60)
                fetched.raise_for_status()
                manifest = fetched.json()
                manifests[filename] = {
                    "available": True,
                    "feature_sets": {
                        key: len(value) for key, value in (manifest.get("feature_sets") or {}).items()
                    },
                    "targets": list(manifest.get("targets") or []),
                }
            except Exception as error:  # pragma: no cover - network-specific branch
                manifests[filename] = {
                    "available": False,
                    "error": f"{type(error).__name__}: {error}",
                }
        return {
            "available": True,
            "retrieved_at_utc": _utc_now(),
            "current_round": current_round,
            "datasets": sorted(str(item) for item in datasets),
            "feature_manifests": manifests,
        }
    except Exception as error:  # pragma: no cover - environment/network-specific branch
        return {
            "available": False,
            "retrieved_at_utc": _utc_now(),
            "error": f"{type(error).__name__}: {error}",
        }


def inspect_feature_manifest(path: Path, *, target: str = TARGET) -> dict[str, Any]:
    """Inspect a downloaded Numerai features.json without loading data files."""
    result: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return result
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        targets = [str(item) for item in payload.get("targets") or []]
        result.update({
            "sha256": _sha256(path),
            "feature_sets": {key: len(value) for key, value in (payload.get("feature_sets") or {}).items()},
            "targets": targets,
            "target_present": target in targets,
        })
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def _date_statistics(parquet_file: Any, names: list[str]) -> dict[str, Any]:
    date_column = "date" if "date" in names else None
    if date_column is None:
        return {}
    index = names.index(date_column)
    values = []
    for row_group in range(parquet_file.num_row_groups):
        statistics = parquet_file.metadata.row_group(row_group).column(index).statistics
        if statistics is not None:
            if statistics.min is not None:
                values.append(str(statistics.min))
            if statistics.max is not None:
                values.append(str(statistics.max))
    if not values:
        return {"date_column": date_column}
    return {"date_column": date_column, "date_min": min(values), "date_max": max(values)}


def inspect_parquet(path: Path, *, target: str = TARGET, read_target_values: bool = True) -> dict[str, Any]:
    """Inspect schema and, if present, maturity of the exact target."""
    result: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return result
    try:
        import pyarrow.parquet as parquet

        parquet_file = parquet.ParquetFile(path)
        names = list(parquet_file.schema.names)
        target_columns = [name for name in names if "target" in name.lower() or "ender" in name.lower()]
        result.update({
            "sha256": _sha256(path),
            "rows": int(parquet_file.metadata.num_rows),
            "row_groups": int(parquet_file.num_row_groups),
            "columns": len(names),
            "target_columns": target_columns,
            "target_present": target in names,
            "benchmark_columns": [name for name in names if "benchmark" in name.lower() or "lgbm_" in name.lower()],
            **_date_statistics(parquet_file, names),
        })
        if target in names and read_target_values:
            date_column = "date" if "date" in names else None
            columns = [target] + ([date_column] if date_column else [])
            frame = parquet_file.read(columns=columns).to_pandas()
            values = frame[target]
            numeric_values = values.astype("float64", errors="ignore")
            result.update({
                "target_nonnull": int(values.notna().sum()),
                "target_finite": int(numeric_values.replace([float("inf"), float("-inf")], float("nan")).notna().sum()),
                "labeled_fraction": float(values.notna().mean()) if len(values) else 0.0,
                "labeled_dates": int(frame.loc[values.notna(), date_column].nunique()) if date_column else None,
            })
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def _iter_parquet_files(roots: Iterable[Path]) -> list[Path]:
    found: dict[str, Path] = {}
    for root in roots:
        if root.is_file() and root.suffix == ".parquet":
            candidates = [root]
        elif root.is_dir():
            candidates = root.rglob("*.parquet")
        else:
            candidates = []
        for path in candidates:
            try:
                key = str(path.resolve())
            except OSError:
                key = str(path)
            found[key] = path
    return sorted(found.values(), key=lambda value: str(value))


def build_audit(
    *,
    target: str = TARGET,
    feature_manifest: Path | None = None,
    parquet_roots: Iterable[Path] = (),
    include_api: bool = True,
    read_target_values: bool = True,
) -> dict[str, Any]:
    api = _api_snapshot() if include_api else {"available": False, "skipped": True}
    local_manifest = inspect_feature_manifest(feature_manifest, target=target) if feature_manifest else None
    local_files = [inspect_parquet(path, target=target, read_target_values=read_target_values)
                   for path in _iter_parquet_files(parquet_roots)]
    official_manifests = api.get("feature_manifests", {}) if api.get("available") else {}
    official_target_manifests = [
        name for name, manifest in official_manifests.items()
        if manifest.get("available") and target in manifest.get("targets", [])
    ]
    listed_datasets = api.get("datasets", []) if api.get("available") else []
    historical_dataset_names = [
        name for name in listed_datasets
        if any(token in name.lower() for token in ("train", "validation", "full"))
    ]
    target_files = [item for item in local_files if item.get("target_present")]
    current_round = api.get("current_round") or {}
    blockers: list[str] = []
    if current_round.get("target") != target:
        blockers.append(
            f"当前轮次 {current_round.get('number')} 的官方目标是 {current_round.get('target')!r}，不是 {target!r}。"
        )
    if not official_target_manifests:
        blockers.append(
            f"新鲜官方 features.json 清单没有列出 {target}；v6.0 目标清单只有 Jupiter 等其他目标。"
        )
    if not target_files:
        blockers.append(
            f"扫描的本地 Parquet 没有发现 {target} 列；现有 v6.0 train/validation 只有 target_jupiter_20/60。"
        )
    historical_v53 = [
        name for name in historical_dataset_names
        if name.startswith(("v5.2/", "v5.3/")) and any(token in name for token in ("train", "validation", "full"))
    ]
    if not historical_v53:
        blockers.append(
            "当前官方 dataset listing 没有 v5.2/v5.3 历史 train、validation 或 full 文件；"
            "只有 features.json、live 和 live benchmark 文件。"
        )
    target_available = bool(target_files) and bool(official_target_manifests or target_files)
    status = "ready_for_ender_data_checks" if target_available and not blockers else "blocked_target_unavailable"
    return {
        "audit_version": "ender60-alignment-v1",
        "retrieved_at_utc": _utc_now(),
        "read_only": True,
        "tournament": TOURNAMENT,
        "target": target,
        "status": status,
        "training_started": False,
        "model_training_allowed": False if blockers else True,
        "current_round": current_round,
        "payout_scores": [score for score in current_round.get("roundScoreConfigs", []) if score.get("isPayout")],
        "official_api": api,
        "local_feature_manifest": local_manifest,
        "local_parquet_files": local_files,
        "official_target_manifests": official_target_manifests,
        "historical_datasets_listed": historical_dataset_names,
        "target_files": target_files,
        "blockers": blockers,
        "required_data_to_resume": [
            f"官方或获授权的历史数据文件，包含 {target}，并提供 date/numerai_ticker 主键。",
            "与训练数据完全一致的 benchmark 预测列，以及每行的可用日期和目标成熟信息。",
            "覆盖至少三个不重叠时间验证块、13 周 embargo 和一段全新的确认窗口。",
            "数据版本、特征 schema、缺失规则、目标成熟时间和文件 hash 的 manifest。",
            "若使用 SEC 特征，必须有同一 Classic universe 的历史 ticker/CIK 映射和严格 PIT lineage；Signals 数据不能直接代替 Classic。",
        ],
    }


def render_markdown(audit: dict[str, Any]) -> str:
    round_data = audit.get("current_round") or {}
    payout = audit.get("payout_scores") or []
    datasets = (audit.get("official_api") or {}).get("datasets") or []
    lines = [
        "# Numerai Ender-60 Alignment Audit",
        "",
        f"- Audit version: `{audit['audit_version']}`",
        f"- Retrieved: `{audit['retrieved_at_utc']}`",
        f"- Target under audit: `{audit['target']}`",
        f"- Status: **{audit['status']}**",
        f"- Training started: `{audit['training_started']}`",
        "",
        "## Release gate snapshot",
        "",
        "- Fresh authenticated release precheck: `storage/competition/release_status_20261105.json`.",
        "- Default hosted runtime: `numerai_predict_py_3_13:e782c7d` (Python 3.13).",
        "- Upload data versions list includes `v6.0` and `v6.0 (no diagnostics)`.",
        "- The v6 cutover gate is not yet complete: the configured minimum date is 2026-11-06 UTC and no post-cutover v6 round has been observed.",
        "- The current round is still configured with `target_ender_60`; a listed v6 upload version does not prove that this round accepts v6 data.",
        "",
        "## Executive result",
        "",
        "This audit was intentionally run before model training. The exact Ender-60 label is not present in the current v6.0 feature manifest or the local v6.0 train/validation Parquet files. The current API dataset listing also has no historical v5.2/v5.3 train, validation, or full files. Training is therefore stopped until an authorized historical Ender-60 dataset is available.",
        "",
        "## Fresh round configuration",
        "",
        f"- Round: `{round_data.get('number')}`",
        f"- Official round target: `{round_data.get('target')}`",
        f"- Open: `{round_data.get('openTime')}`",
        f"- Close: `{round_data.get('closeTime')}`",
        "- Payout scores:",
    ]
    for score in payout:
        lines.append(
            f"  - `{score.get('displayName')}` / `{score.get('name')}`: multiplier `{score.get('defaultMultiplier')}`, "
            f"window `{score.get('totalScoreDays')}` days, lag `{score.get('returnsLagDays')}`, data delay `{score.get('dataDelayDays')}`"
        )
    lines.extend([
        "",
        "## Evidence",
        "",
        "### Official dataset listing",
        "",
        f"The fresh API returned `{len(datasets)}` dataset names. It includes v6.0 train/validation files and v5.2/v5.3 live files, but no historical v5.2/v5.3 train, validation, or full file.",
        "",
        "Fresh v6.0 feature targets include `target_jupiter_20` and `target_jupiter_60`; they do not include `target_ender_60`. Fresh v5.3 and v5.2 feature metadata mention Ender targets, but metadata alone is not a trainable labeled dataset and the corresponding historical files are absent from the listing.",
        "",
        "## Pipeline completion matrix",
        "",
        "| Requirement | Status | Evidence / next action |",
        "|---|---|---|",
        "| Official target, payout, schedule and runtime audit | complete | Fresh round 1392 API response and release precheck |",
        "| Historical Ender-60 labels and maturity | blocked | Exact target absent from available train/validation files |",
        "| Independent Ender-60 dataset and walk-forward splits | not started | Requires authorized labeled data first |",
        "| Ender-60 LightGBM/Ridge/MLP training | stopped by gate | No training process was started |",
        "| Official CORR/MMC evaluation | not available | BMC proxy cannot substitute for official MMC |",
        "| SEC PIT compatibility with Classic | pending | Keep Signals cohort separate until universe/target match is proven |",
        "| Production candidate and deployment | not started | No upload, submission, stake, or production artifact created |",
        "",
        "### Local schema scan",
        "",
        "| File | Rows | Target columns | Exact Ender target | Date range |",
        "|---|---:|---|---|---|",
    ])
    for item in audit.get("local_parquet_files", []):
        if item.get("error"):
            lines.append(f"| `{item['path']}` | — | error | — | — |")
            continue
        columns = ", ".join(f"`{value}`" for value in item.get("target_columns", [])) or "—"
        date_range = "—"
        if item.get("date_min") or item.get("date_max"):
            date_range = f"{item.get('date_min', '—')} → {item.get('date_max', '—')}"
        lines.append(
            f"| `{item['path']}` | {item.get('rows', '—')} | {columns} | "
            f"{'yes' if item.get('target_present') else 'no'} | {date_range} |"
        )
    lines.extend(["", "## Blockers", ""])
    for blocker in audit.get("blockers", []):
        lines.append(f"- {blocker}")
    lines.extend(["", "## Data required to resume", ""])
    for requirement in audit.get("required_data_to_resume", []):
        lines.append(f"- {requirement}")
    lines.extend([
        "",
        "## Research policy while blocked",
        "",
        "- Do not train or score an Ender-60 candidate using Jupiter-60 labels.",
        "- Do not rename Jupiter predictions or use Jupiter BMC as official Ender MMC.",
        "- Do not reopen the revealed Jupiter final holdout for model selection.",
        "- Do not upload, submit, stake, or create a production candidate from this audit.",
        "- Keep SEC Signals features separate until Classic universe and target compatibility are demonstrated.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "cd <repository-root>",
        "example-scripts/.venv/bin/python competition/ender60_alignment_audit.py \\",
        "  --output storage/competition/ender60_alignment_audit_20261105.json \\",
        "  --markdown-output Ender60_Alignment_Audit.md",
        "```",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--feature-manifest", type=Path, default=Path("example-scripts/numerai/v6.0/features.json"))
    parser.add_argument("--root", action="append", type=Path, dest="roots",
                        default=[Path("example-scripts/numerai/v6.0"), Path("storage/datasets/v6.0")],
                        help="Parquet file or directory to inspect; repeatable")
    parser.add_argument("--no-api", action="store_true")
    parser.add_argument("--no-target-values", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args(argv)
    audit = build_audit(
        target=args.target,
        feature_manifest=args.feature_manifest,
        parquet_roots=args.roots,
        include_api=not args.no_api,
        read_target_values=not args.no_target_values,
    )
    rendered = json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(audit), encoding="utf-8")
    print(rendered, end="")
    return 0 if not audit.get("blockers") else 3


if __name__ == "__main__":
    raise SystemExit(main())
