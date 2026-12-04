"""Audit whether a safe cross-sectional Alpha family is available locally.

Unity rank features already encode a coarse cross-sectional ordering.  A useful
peer/sector Alpha additionally needs a stable group identity (sector,
industry, or a point-in-time peer map).  This read-only audit checks the v6
feature contract and refuses to call a country field a sector mapping.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
FEATURE_MANIFEST = ROOT / "storage/datasets/v6.0/features.json"
SOURCE = ROOT / "storage/datasets/v6.0/prepared/medium_development.parquet"
OUTPUT = ROOT / "storage/experiments/multi_horizon_alpha_v1_20261107/CROSS_SECTIONAL_ALPHA_AUDIT_V1.json"
MARKDOWN = ROOT / "storage/experiments/multi_horizon_alpha_v1_20261107/CROSS_SECTIONAL_ALPHA_AUDIT_V1.md"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def audit_cross_sectional_contract(
    *,
    feature_manifest: str | Path = FEATURE_MANIFEST,
    source: str | Path = SOURCE,
) -> dict[str, Any]:
    manifest_path = Path(feature_manifest)
    source_path = Path(source)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    medium = [str(value) for value in payload.get("feature_sets", {}).get("medium", [])]
    columns = set(pq.ParquetFile(source_path).schema.names)
    present = [feature for feature in medium if feature in columns]
    sector = [feature for feature in present if any(token in feature.lower() for token in ("sector", "industry", "subindustry", "peer"))]
    country = [feature for feature in present if "country" in feature.lower()]
    group_columns = {
        "sector_or_industry": sector,
        "country_only": country,
        "peer_or_relationship": [feature for feature in present if "peer" in feature.lower() or "relation" in feature.lower()],
    }
    numeric = [feature for feature in present if feature not in country]
    return {
        "version": "cross-sectional-alpha-audit-v1",
        "created_utc": _utc_now(),
        "feature_manifest": str(manifest_path),
        "source": str(source_path),
        "medium_declared": len(medium),
        "medium_present": len(present),
        "numeric_present": len(numeric),
        "group_columns": group_columns,
        "cross_sectional_rank_status": "already_coarse_ordinal" if numeric else "unavailable",
        "peer_relative_status": "BLOCKED_MISSING_POINT_IN_TIME_GROUP_MAP" if not sector else "RESEARCH_AUDIT_REQUIRED",
        "decision": "BLOCKED_DATA_CONTRACT" if not sector else "RESEARCH_ONLY",
        "reasons": [
            "The v6 medium contract exposes no sector, industry, subindustry or peer membership column in the local source schema." if not sector else "A group-like field exists but still requires a point-in-time mapping audit.",
            "feature_country is a country field and cannot be promoted to a sector or peer identity without an explicit mapping contract.",
            "Within-date percentile transformations of 0..4 Unity rank fields are monotonic re-encodings and are not treated as new independent Alpha by default.",
        ],
        "next_required_evidence": [
            "historical sector/industry membership keyed by numerai_ticker and date",
            "delisting, ticker-change and classification-change handling",
            "pre-registered sector-relative feature definitions and OOF ablation",
        ],
    }


def render_markdown(audit: dict[str, Any]) -> str:
    groups = audit["group_columns"]
    lines = [
        "# Cross-Sectional Alpha Audit v1",
        "",
        f"Created UTC: `{audit['created_utc']}`  ",
        f"Decision: **{audit['decision']}**",
        "",
        "## Finding",
        "",
        "The local Unity v6 medium contract contains 350 numeric rank features and one country field, but no explicit point-in-time sector, industry or peer membership. A within-date rank of an existing 0..4 rank is a monotonic re-encoding, so it is not accepted as independent Alpha without a separate hypothesis. Peer-relative and sector-relative experiments are therefore blocked by the data contract.",
        "",
        "## Contract inventory",
        "",
        f"- Declared medium fields: `{audit['medium_declared']}`.",
        f"- Present medium fields: `{audit['medium_present']}`.",
        f"- Present numeric fields: `{audit['numeric_present']}`.",
        f"- Sector/industry candidates: `{groups['sector_or_industry']}`.",
        f"- Country fields: `{groups['country_only']}`.",
        f"- Peer/relationship candidates: `{groups['peer_or_relationship']}`.",
        "",
        "## Decision",
        "",
    ]
    lines.extend(f"- {reason}" for reason in audit["reasons"])
    lines += [
        "",
        "No cross-sectional model was trained, uploaded or submitted. The next safe implementation is a point-in-time group-map audit; only after that should sector-relative features enter the Alpha Registry.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURE_MANIFEST)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--markdown", type=Path, default=MARKDOWN)
    args = parser.parse_args(argv)
    audit = audit_cross_sectional_contract(feature_manifest=args.features, source=args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({"decision": audit["decision"], "output": str(args.output), "markdown": str(args.markdown)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
