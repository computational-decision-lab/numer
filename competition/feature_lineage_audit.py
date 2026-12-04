"""Audit source-to-derived lineage for the 104-week Unity rank candidate."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108"
FEATURE_MANIFEST = ROOT / "storage/datasets/v6.0/features.json"
FACTORY_PLAN = EXPERIMENT / "MULTI_DIMENSIONAL_FACTORY_PLAN.json"
RANK_TILES = EXPERIMENT / "rank_tiles/manifest.json"
RANK_DATA = EXPERIMENT / "datasets/unity350_hist_rank_104w.parquet"
RANK_MANIFEST = RANK_DATA.with_suffix(RANK_DATA.suffix + ".manifest.json")
OUTPUT_JSON = ROOT / "local_research/FEATURE_LINEAGE_REPORT_20261108.json"
OUTPUT_MD = ROOT / "local_research/FEATURE_LINEAGE_REPORT_20261108.md"


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_report(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    manifest_path = root / "storage/datasets/v6.0/features.json"
    plan_path = root / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108/MULTI_DIMENSIONAL_FACTORY_PLAN.json"
    tiles_path = root / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108/rank_tiles/manifest.json"
    coverage_path = root / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108/HORIZON_COVERAGE_AUDIT.json"
    data_path = root / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108/datasets/unity350_hist_rank_104w.parquet"
    sidecar_path = data_path.with_suffix(data_path.suffix + ".manifest.json")
    feature_manifest = _read_json(manifest_path)
    plan = _read_json(plan_path)
    tiles = _read_json(tiles_path)
    coverage = _read_json(coverage_path)
    sidecar = _read_json(sidecar_path)
    plan_audit = plan.get("audit") or {}
    plan_contract = plan.get("plan") or {}
    sample = sidecar.get("sample") or {}
    sample_coverage = coverage.get("sample") or {}
    output = sidecar.get("output") or {}
    sample_path = Path(str(sample.get("path", "")))
    if not sample_path.is_absolute():
        sample_path = root / sample_path
    output_path = Path(str(output.get("path", "")))
    if not output_path.is_absolute():
        output_path = root / output_path

    raw_features = [str(name) for name in (plan_audit.get("eligible_features") or [])]
    derived_features = [str(name) for name in (sidecar.get("rank_columns") or [])]
    expected_derived = [f"{name}__hist_rank_104w" for name in raw_features]
    declared = [str(name) for name in (feature_manifest.get("feature_sets") or {}).get("medium", []) if str(name) != "feature_country"]
    horizons = [int(value) for value in (tiles.get("horizons_weeks") or [])]
    feature_entries = [
        {
            "alpha_id": f"unity.history_rank.104w.{feature}",
            "family": "temporal",
            "source": "Numerai Unity v6.0 medium",
            "source_feature": feature,
            "derived_feature": f"{feature}__hist_rank_104w",
            "transform": "trailing 104-week own-history empirical percentile rank; mid-rank for ties",
            "lookback_weeks": 104,
            "point_in_time_rule": "current row and earlier rows for the same ticker only",
            "target": "target_jupiter_60",
            "selection_status": "research_diagnostic_only",
        }
        for feature in raw_features
    ]
    sample_hash_ok = bool(sample_path.is_file() and sha256_file(sample_path) == sample.get("sha256"))
    output_hash_ok = bool(output_path.is_file() and sha256_file(output_path) == output.get("sha256"))
    checks = {
        "feature_manifest_hash_matches_factory_plan": sha256_file(manifest_path) == (plan_audit.get("feature_manifest") or {}).get("sha256"),
        "numeric_medium_features_match_factory_scope": len(raw_features) == 350 and raw_features == declared,
        "derived_rank_features_match_source_scope": len(derived_features) == 350 and derived_features == expected_derived,
        "rank_tile_horizon_includes_104_weeks": 104 in horizons,
        "factory_is_point_in_time": plan_contract.get("point_in_time_rule") == "current row and earlier rows for same ticker only",
        "sample_sha256_matches_manifest": sample_hash_ok,
        "derived_parquet_sha256_matches_manifest": output_hash_ok,
        "row_counts_match": sample.get("rows") == output.get("rows"),
        "selection_remains_diagnostic_only": sidecar.get("selection_status") == "research_diagnostic_only",
    }
    return {
        "version": "unity-feature-lineage-audit-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "source": {
            "dataset_version": "v6.0",
            "feature_manifest": str(manifest_path.relative_to(root)),
            "feature_manifest_sha256": sha256_file(manifest_path),
            "source_sample": str(sample_path),
            "source_sample_sha256": sample.get("sha256"),
            "source_sample_hash_verified": sample_hash_ok,
            "source_rows": sample.get("rows"),
            "source_dates": sample_coverage.get("date_count"),
            "source_date_start": sample_coverage.get("date_start"),
            "source_date_end": sample_coverage.get("date_end"),
            "factory_input": (plan_audit.get("input") or {}).get("path"),
            "factory_input_sha256": (plan_audit.get("input") or {}).get("sha256"),
        },
        "transformation": {
            "families": plan_contract.get("families"),
            "horizons_weeks": horizons,
            "candidate_horizon_weeks": 104,
            "formula": "For each ticker and feature, rank the current observed value against finite values in the trailing 104-week window; ties receive the average empirical percentile.",
            "point_in_time_rule": plan_contract.get("point_in_time_rule"),
            "contract_hash": plan_contract.get("contract_hash"),
            "tile_manifest_sha256": sha256_file(tiles_path),
            "tile_count": tiles.get("tile_count"),
        },
        "derived_store": {
            "path": str(output_path),
            "sha256": output.get("sha256"),
            "hash_verified": output_hash_ok,
            "rows": output.get("rows"),
            "feature_count": len(derived_features),
            "selection_status": sidecar.get("selection_status"),
        },
        "evidence_scope": "Consumed 2003-2023 feature materialization; the corresponding 2019-2023 OOF evaluation is development evidence and is not a fresh independent test.",
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "PARTIAL",
        "selection_eligible": False,
        "production_authorized": False,
        "feature_lineage": feature_entries,
        "limitations": [
            "This report establishes source and transform lineage, not predictive value.",
            "The 104-week candidate uses a precomputed Unity history feature; the current hosted Champion interface does not run this history builder.",
            "SEC, sector/peer and market-state feature lineages are not covered by this Unity-only report.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    source = report["source"]
    derived = report["derived_store"]
    transform = report["transformation"]
    lines = [
        "# Unity Feature Lineage Report",
        "",
        f"Created UTC: `{report['created_utc']}`  ",
        f"Status: **{report['status']}**; selection eligible: `{report['selection_eligible']}`; production authorized: `{report['production_authorized']}`.",
        "",
        "## Lineage Contract",
        "",
        f"- Source: `{source['feature_manifest']}` (SHA-256 `{source['feature_manifest_sha256']}`), Unity `{source['dataset_version']}`.",
        f"- Source sample: `{source['source_sample']}`; {source['source_rows']} rows, {source['source_dates']} dates ({source['source_date_start']} to {source['source_date_end']}).",
        f"- Numeric medium scope: `{derived['feature_count']}` raw features and `{derived['feature_count']}` derived rank features.",
        f"- Transformation: {transform['formula']}",
        f"- Availability rule: `{transform['point_in_time_rule']}`.",
        f"- Derived store: `{derived['path']}` ({derived['rows']} rows; SHA-256 `{derived['sha256']}`).",
        f"- Tile contract: `{transform['tile_count']}` tiles; horizons `{transform['horizons_weeks']}` weeks; contract hash `{transform['contract_hash']}`.",
        "",
        "## Checks",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    lines.extend(f"| `{name}` | `{value}` |" for name, value in report["checks"].items())
    lines += [
        "",
        "## Scope and Limits",
        "",
        report["evidence_scope"],
        "",
        *[f"- {item}" for item in report["limitations"]],
        "",
        "The row-level mapping from each base feature to its derived feature is stored in the adjacent JSON report under `feature_lineage`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=OUTPUT_MD)
    args = parser.parse_args(argv)
    report = build_report(args.root)
    json_path = args.output_json if args.output_json.is_absolute() else args.root / args.output_json
    markdown_path = args.output_md if args.output_md.is_absolute() else args.root / args.output_md
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"status": report["status"], "features": len(report["feature_lineage"]), "json": str(json_path), "markdown": str(markdown_path)}, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
