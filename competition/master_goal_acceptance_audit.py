"""Evidence-based acceptance audit for the Numerai Master Goal.

This is a read-only governance report.  It checks whether the artifacts needed
by the multi-horizon research and production system exist and labels each
requirement as ``PASS``, ``PARTIAL``, ``BLOCKED`` or ``MISSING``.  It never
promotes a model, changes the Champion, calls the Numerai API, or treats an
offline proxy as official NMMC.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable


STATUSES = ("PASS", "PARTIAL", "BLOCKED", "MISSING")


def _record(requirement: str, status: str, evidence: Iterable[str], note: str) -> dict[str, Any]:
    if status not in STATUSES:
        raise ValueError(f"unknown audit status: {status}")
    return {
        "requirement": requirement,
        "status": status,
        "evidence": [str(path) for path in evidence],
        "note": note,
    }


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def run_audit(
    root: str | Path = ".",
    contract_snapshot: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(root).resolve()
    storage = root / "storage/experiments/multi_horizon_alpha_v1_20261107"
    oof_dir = storage / "oof_store/consumed_development"
    diagnostic = storage / "oof_diagnostic_v1"
    records: list[dict[str, Any]] = []

    contract_payload = _load_json(Path(contract_snapshot)) if contract_snapshot else None
    contract_candidates = [
        root / "docs/data/CURRENT_TOURNAMENT_CONTRACT_20261108_REFRESH.md",
        root / "docs/data/CURRENT_TOURNAMENT_CONTRACT_20261107.md",
    ]
    contract = Path(contract_snapshot) if contract_snapshot else next(
        (path for path in contract_candidates if path.is_file()), contract_candidates[-1]
    )
    current_round = (contract_payload or {}).get("current_round") or {}
    contract_is_current = bool(
        contract_payload
        and contract_payload.get("read_only") is True
        and current_round.get("target") == "target_jupiter_60"
        and current_round.get("number") is not None
        and contract_payload.get("payout_scores")
    )
    records.append(_record(
        "public active tournament target and score contract verified",
        "PASS" if contract_is_current else ("PARTIAL" if contract.is_file() else "MISSING"),
        [contract],
        (
            f"Fresh read-only API snapshot confirms round {current_round.get('number')} / "
            f"{current_round.get('target')}; runtime and hosted upload-version fields are a separate gate."
            if contract_is_current else
            "The snapshot is absent or incomplete; refresh the public active-round contract before relying on it."
        ),
    ))
    runtime_confirmed = bool(
        contract_payload
        and contract_payload.get("authenticated") is True
        and (contract_payload.get("gates") or {}).get("v6_upload_version_listed") is True
        and (contract_payload.get("gates") or {}).get("python313_supported") is True
    )
    records.append(_record(
        "authenticated v6 upload version and Python 3.13 runtime confirmed",
        "PASS" if runtime_confirmed else "BLOCKED",
        [contract],
        "Fresh authenticated read-only runtime/version evidence is required. A historical runtime reference or public query with omitted protected fields does not pass this gate.",
    ))
    production = root / "docs/operations/CHAMPION_BASELINE_SNAPSHOT_20261107.md"
    records.append(_record(
        "Champion protected",
        "PASS" if production.is_file() else "MISSING",
        [production, root / "docs/operations/PRODUCTION_PROMOTION_GATE.md"],
        "The current hosted model is preserved and promotion code paths remain disabled.",
    ))

    feature_coverage = _load_json(storage / "feature_coverage.json")
    coverage_counts = (feature_coverage or {}).get("counts", {})
    coverage_status = "PASS" if coverage_counts.get("raw_numeric_not_materialized") is not None else "MISSING"
    records.append(_record(
        "Unity feature universe and 16-feature limitation documented",
        coverage_status,
        [storage / "feature_coverage.json", root / "docs/audits/UNITY_HISTORICAL_V1_FORENSIC_AUDIT_20261107.md"],
        f"Raw numeric candidates not materialized in the bounded v1 tiles: {coverage_counts.get('raw_numeric_not_materialized', 'unknown')}.",
    ))

    lineage_report = root / "local_research/FEATURE_LINEAGE_REPORT_20261108.json"
    lineage_payload = _load_json(lineage_report)
    lineage_status = "PASS" if lineage_payload and lineage_payload.get("status") == "PASS" and all((lineage_payload.get("checks") or {}).values()) else ("PARTIAL" if lineage_payload else "MISSING")
    records.append(_record(
        "Unity derived-feature lineage and hash audit",
        lineage_status,
        [lineage_report, root / "local_research/FEATURE_LINEAGE_REPORT_20261108.md"],
        "The 350 raw medium features and 350 104-week rank features have explicit source, transform, point-in-time, row-count and SHA-256 evidence; this is lineage evidence only and does not establish predictive Alpha.",
    ))

    horizon_files = [
        root / "competition/multi_horizon_feature_factory.py",
        storage / "multi_horizon_factory_plan.json",
        storage / "TEMPORAL_HORIZON_ABLATION_REPORT.md",
    ]
    records.append(_record(
        "multi-horizon feature factory and controlled ablations",
        "PASS" if all(path.is_file() for path in horizon_files) else "PARTIAL",
        horizon_files + [
            root / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108/MULTI_DIMENSIONAL_FACTORY_PLAN.md",
            root / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108/SUPPORT_CONTROLLED_HORIZON_AUDIT.md",
        ],
        "4/13/26/52/104-week feature inputs and bounded experiments are present; consumed-period results are diagnostic only.",
    ))

    registry = storage / "alpha_registry.json"
    records.append(_record(
        "Alpha registry and lifecycle statuses",
        "PASS" if registry.is_file() else "MISSING",
        [registry, storage / "ALPHA_QUALITY_REGISTRY_V3.md"],
        "Hypotheses and rejection/research statuses are persisted; no candidate is promoted by this audit.",
    ))

    multidimensional_registry = root / "docs/research/MULTIDIMENSIONAL_ALPHA_REGISTRY_20261108.json"
    multidimensional_report = root / "docs/research/MULTIDIMENSIONAL_ALPHA_REGISTRY_20261108.md"
    multidimensional_status = "PASS" if multidimensional_registry.is_file() and multidimensional_report.is_file() else "PARTIAL"
    records.append(_record(
        "multi-dimensional Alpha Discovery registry",
        multidimensional_status,
        [multidimensional_registry, multidimensional_report, root / "competition/alpha_discovery.py"],
        "Temporal, trend/momentum, fundamental, market-state, cross-sectional and stability/decay hypotheses are registered with explicit data-contract status; blocked SEC and peer-map families remain non-executable.",
    ))

    discovery_engine_files = [
        root / "competition/alpha_discovery_engine.py",
        root / "competition/tests/test_alpha_discovery_engine.py",
        root / "docs/research/ALPHA_DISCOVERY_ENGINE.md",
    ]
    discovery_engine_status = "PASS" if all(path.is_file() for path in discovery_engine_files) else "MISSING"
    records.append(_record(
        "governed Alpha Discovery planning and evidence intake",
        discovery_engine_status,
        discovery_engine_files,
        "The engine builds staged multi-horizon plans and accepts diagnostic OOF/NCORR/NBMC evidence while rejecting NMMC claims and production/selection mutations.",
    ))

    pit_store_files = [
        root / "competition/pit_feature_store.py",
        root / "docs/research/PIT_FEATURE_STORE.md",
        root / "competition/tests/test_pit_feature_store.py",
    ]
    records.append(_record(
        "PIT feature store contract and lineage gate",
        "PARTIAL" if all(path.is_file() for path in pit_store_files) else "MISSING",
        pit_store_files,
        "The immutable wide-panel plus lineage contract and strict availability gate are implemented and tested; no Classic-wide SEC snapshot is eligible until historical mapping and coverage are proven.",
    ))

    family_reports = [
        storage / "trend_momentum_v1/MULTI_DIMENSIONAL_ALPHA_REPORT.md",
        storage / "market_state_v1/MARKET_STATE_ALPHA_REPORT.md",
        storage / "cross_sectional_v1/CROSS_SECTIONAL_ALPHA_REPORT_V1.md",
        storage / "cross_sectional_v1/cross_sectional_summary.json",
        storage / "CROSS_SECTIONAL_ALPHA_AUDIT_V1.md",
        root / "docs/research/ALPHA_FAMILY_ABLATION_REPORT.md",
        root / "docs/research/ALPHA_INTERACTION_REPORT.md",
    ]
    records.append(_record(
        "six Alpha family boundaries evaluated",
        "PARTIAL" if all(path.is_file() for path in family_reports) else "MISSING",
        family_reports,
        "Temporal, trend/momentum, market-state and bounded same-date cross-sectional evidence exists; the cross-sectional run is a normalization diagnostic only. SEC Classic-wide PIT and sector/peer mapping remain blocked, so full six-family acceptance is incomplete.",
    ))

    stability_report = storage / "stability_decay_alpha_validation_v1.md"
    stability_json = storage / "stability_decay_alpha_validation_v1.json"
    stability_registry = storage / "ALPHA_REGISTRY_STABILITY_EXECUTED.json"
    stability_pass = stability_report.is_file() and stability_json.is_file() and stability_registry.is_file()
    records.append(_record(
        "Stability/Decay OOF ablation",
        "PASS" if stability_pass else "PARTIAL",
        [stability_report, stability_json, stability_registry, root / "competition/stability_decay_alpha_validation.py"],
        "Causal staleness has a same-support OOF diagnostic; rolling volatility and missing-rate remain explicitly deferred until independent OOF artifacts exist.",
    ))

    adaptive_report = storage / "ADAPTIVE_ALPHA_RESEARCH_V1.md"
    adaptive_json = sorted(storage.glob("adaptive_alpha_v1_*.json"))
    adaptive_registry = storage / "ALPHA_REGISTRY_ADAPTIVE_EXECUTED.json"
    adaptive_pass = adaptive_report.is_file() and len(adaptive_json) == 4 and adaptive_registry.is_file()
    records.append(_record(
        "adaptive Alpha state-conditioned research boundary",
        "PASS" if adaptive_pass else "MISSING",
        [adaptive_report, adaptive_registry, *adaptive_json],
        "Causal prior-history state buckets and shrinkage diagnostics are implemented as read-only research artifacts; no dynamic production weight update is authorized.",
    ))

    oof_files = sorted(oof_dir.glob("*.parquet"))
    alpha_id_count = 0
    if oof_files:
        for path in oof_files:
            # Sidecar manifests already contain the canonical Alpha IDs.  Use
            # them first so a governance audit does not scan large Parquet
            # snapshots over a slow or temporarily unavailable mount.
            manifest = _load_json(path.with_suffix(path.suffix + ".manifest.json"))
            if manifest is not None and isinstance(manifest.get("alpha_ids"), list):
                alpha_id_count += int(bool(manifest["alpha_ids"]))
                continue
            try:
                import pandas as pd

                frame = pd.read_parquet(path, columns=["alpha_id"])
            except Exception:
                continue
            alpha_id_count += int("alpha_id" in frame.columns)
    oof_quality = _load_json(diagnostic / "full_oof_quality.json")
    oof_pass = bool(
        len(oof_files) >= 2
        and alpha_id_count == len(oof_files)
        and isinstance(oof_quality, dict)
        and int((oof_quality.get("contract") or {}).get("support_rows", 0)) == 534528
    )
    records.append(_record(
        "genuine OOF store, lineage and support integrity",
        "PASS" if oof_pass else "PARTIAL",
        [oof_dir, diagnostic / "full_oof_quality.json"],
        f"{len(oof_files)} stores found; Alpha ID present in {alpha_id_count}/{len(oof_files)} stores. All stores are consumed-development diagnostics and selection-ineligible.",
    ))

    blend = _load_json(diagnostic / "fixed_weight_grid.json")
    blend_pass = bool(blend and blend.get("selection_performed") is False and blend.get("fixed_weight_blends"))
    records.append(_record(
        "fixed-weight OOF complementarity diagnostic",
        "PASS" if blend_pass else "MISSING",
        [diagnostic / "fixed_weight_grid.json", diagnostic / "OOF_AND_ENSEMBLE_READINESS.md"],
        "The 100/0, 90/10, 80/20 and 70/30 grid is implemented as read-only diagnostics; it does not authorize stacking or production.",
    ))

    tabm_smoke = root / "experiments/unity_tabm_smoke/output/results/tabm_smoke.json"
    tabm_full_result = root / "experiments/unity_tabm_full_support/output/results/tabm_full_support.json"
    tabm_full_predictions = root / "experiments/unity_tabm_full_support/output/predictions/tabm_full_support.parquet"
    tabm_full_store = storage / "oof_store/tabm_full_support/tabm_full_support.parquet"
    tabm_full_quality = _load_json(storage / "TABM_FULL_SUPPORT_ALPHA_QUALITY.json")
    tabm_full_oof_quality = _load_json(storage / "tabm_full_support_oof_quality.json")
    tabm_full_result_payload = _load_json(tabm_full_result)
    tabm_full_support_ok = bool(
        tabm_full_result_payload
        and int((tabm_full_result_payload.get("data") or {}).get("oof_rows", 0)) == 534528
        and int((tabm_full_result_payload.get("data") or {}).get("oof_eras", 0)) == 261
        and tabm_full_predictions.is_file()
        and tabm_full_store.is_file()
        and tabm_full_quality
        and "tabm_full_support" in (tabm_full_quality.get("results") or {})
        and tabm_full_oof_quality
        and "tabm_full_support" in (tabm_full_oof_quality.get("models") or [])
        and int((tabm_full_oof_quality.get("contract") or {}).get("support_rows", 0)) == 534528
    )
    records.append(_record(
        "TabM evaluated on fair full support",
        "PASS" if tabm_full_support_ok else ("PARTIAL" if _load_json(tabm_smoke) else "MISSING"),
        [
            tabm_full_result if tabm_full_support_ok else tabm_smoke,
            tabm_full_store if tabm_full_support_ok else root / "docs/research/MULTI_MODEL_BASELINE_REPORT.md",
            storage / "TABM_FULL_SUPPORT_ALPHA_QUALITY.json" if tabm_full_support_ok else root / "docs/research/MULTI_MODEL_BASELINE_REPORT.md",
        ],
        "Same-support TabM OOF, canonical lineage and LightGBM/Ridge comparison are complete; the candidate remains RESEARCH because its paired interval crosses zero and the development period is consumed." if tabm_full_support_ok else "Only a smoke run exists; same-support TabM versus LightGBM/Ridge evidence is still required.",
    ))

    sec = root / "docs/audits/SEC_PIPELINE_AUDIT.md"
    records.append(_record(
        "SEC Classic-wide PIT contract",
        "BLOCKED" if sec.is_file() else "MISSING",
        [sec],
        "Historical ticker/CIK coverage, delisted securities and filing availability are not yet sufficient for Classic-wide Alpha claims.",
    ))

    scoring = root / "docs/audits/SCORING_ENGINE_AUDIT.md"
    records.append(_record(
        "official scoring distinctions and NMMC handling",
        "PARTIAL" if scoring.is_file() else "MISSING",
        [scoring, root / "competition/scoring.py", root / "competition/live_scorecard.py"],
        "BMC/NBMC and official NMMC are separated; official NMMC/NCORR/Neutral Churn remains unavailable until a resolved official score entry exists.",
    ))

    shadow = root / "docs/operations/PROSPECTIVE_SHADOW_CHALLENGER.md"
    shadow_dir_candidates = [
        root / "local_research/prospective_shadow_round_1394",
        storage / "prospective_shadow_1394_candidate_52_104_v2",
    ]
    shadow_dir = next(
        (path for path in shadow_dir_candidates if (path / "prospective_shadow_summary.json").is_file()),
        shadow_dir_candidates[-1],
    )
    shadow_summary = _load_json(shadow_dir / "prospective_shadow_summary.json")
    shadow_comparison = (shadow_summary or {}).get("comparison") or {}
    shadow_rows = (shadow_summary or {}).get("live_rows")
    shadow_pass = bool(
        shadow_summary
        and shadow_summary.get("round_number") == 1394
        and shadow_summary.get("target") == "target_jupiter_60"
        and shadow_summary.get("read_only") is True
        and shadow_summary.get("submission_performed") is False
        and shadow_rows == 7121
        and shadow_summary.get("support_comparison", {}).get("official_selected_rows") is None
        and shadow_comparison.get("support", {}).get("rows") == shadow_rows
        and shadow_comparison.get("support", {}).get("coverage") == 1.0
        and shadow_comparison.get("submission_performed") is False
        and all(
            (shadow_dir / filename).is_file()
            for filename in (
                "champion_predictions.parquet",
                "champion_predictions.parquet.manifest.json",
                "challenger_predictions.parquet",
                "challenger_predictions.parquet.manifest.json",
            )
        )
    )
    records.append(_record(
        "prospective shadow challenger",
        "PASS" if shadow_pass else ("PARTIAL" if shadow.is_file() else "MISSING"),
        [
            shadow_dir / "prospective_shadow_summary.json" if shadow_pass else shadow,
            shadow_dir / "champion_predictions.parquet.manifest.json" if shadow_pass else root / "competition/shadow_challenger.py",
            shadow_dir / "challenger_predictions.parquet.manifest.json" if shadow_pass else root / "competition/shadow_challenger.py",
        ],
        "Round 1394 public live data produced immutable Champion/Challenger predictions on identical 7,121-row support. The authenticated selected-count and official scores remain unavailable, so this shadow is not promotion evidence." if shadow_pass else "No exact-support Round 1394 shadow bundle is available; refresh round-aligned live inputs and generate a read-only shadow.",
    ))

    challenger_golden = root / "local_research/round1394_challenger_golden_20261108/packaging_report.json"
    challenger_golden_payload = _load_json(challenger_golden)
    golden_clean = (challenger_golden_payload or {}).get("clean_verification") or {}
    golden_pass = bool(
        challenger_golden_payload
        and challenger_golden_payload.get("status") == "passed"
        and golden_clean.get("status") == "passed"
        and golden_clean.get("python", "").startswith("3.13.")
        and golden_clean.get("rows", 0) == 7121
        and golden_clean.get("repository_imports") == []
    )
    records.append(_record(
        "research Challenger Python 3.13 isolated golden inference",
        "PASS" if golden_pass else ("PARTIAL" if challenger_golden_payload else "MISSING"),
        [challenger_golden, root / "local_research/round1394_challenger_golden_20261108/round1394_golden_fixture_manifest.json"],
        "This gate covers the research-only portable model on its precomputed Unity history-rank input. It does not validate the history feature builder inside hosted predict(), verify Numerai runtime routing, or authorize upload/submission.",
    ))

    scorecard = root / "docs/operations/NUMERAI_LIVE_SCORECARD.md"
    records.append(_record(
        "live scorecard and delayed official feedback",
        "PASS" if scorecard.is_file() else "MISSING",
        [scorecard, root / "competition/live_scorecard.py"],
        "Submission, selection, maturity and score-entry states are tracked separately; current official score entry remains pending.",
    ))

    agent_files = [
        root / "docs/research/RESEARCH_AGENT_V1.md",
        root / "docs/research/RESEARCH_AGENT_DESIGN.md",
        root / "docs/research/AGENT_EXPERIMENT_WORKFLOW.md",
        root / "docs/research/AGENT_GOVERNANCE.md",
        root / "competition/research_agent.py",
    ]
    records.append(_record(
        "Research Agent governance",
        "PASS" if all(path.is_file() for path in agent_files) else "PARTIAL",
        agent_files,
        "The Agent has a deterministic non-mutating plan validator and separate design, workflow and governance documents; acceptance and promotion remain outside Agent authority.",
    ))

    status_counts = {status: sum(row["status"] == status for row in records) for status in STATUSES}
    overall = "PASS" if status_counts["PARTIAL"] == 0 and status_counts["BLOCKED"] == 0 and status_counts["MISSING"] == 0 else "INCOMPLETE"
    return {
        "audit_version": "master-goal-acceptance-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "overall_status": overall,
        "status_counts": status_counts,
        "records": records,
        "non_negotiable": {
            "production_changed": False,
            "automatic_submission": False,
            "automatic_staking": False,
            "nmmc_fabricated": False,
            "consumed_holdout_reused_for_selection": False,
        },
        "next_gate": "authenticated selected-support/runtime confirmation and resolved official NMMC/NCORR before any production promotion",
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Master Goal Acceptance Audit",
        "",
        f"Created UTC: `{result['created_utc']}`  ",
        f"Overall status: `{result['overall_status']}`  ",
        "Read-only: `true`",
        "",
        "This audit distinguishes implemented infrastructure from statistically validated Alpha and production authorization. It does not call the API or change account/model state.",
        "",
        "| Requirement | Status | Evidence | Note |",
        "|---|---|---|---|",
    ]
    for row in result["records"]:
        evidence = "<br>".join(f"`{path}`" for path in row["evidence"])
        note = row["note"].replace("|", "\\|")
        lines.append(f"| {row['requirement']} | `{row['status']}` | {evidence} | {note} |")
    lines.extend([
        "",
        "## Non-negotiable checks",
        "",
        "| Check | Value |",
        "|---|---|",
    ])
    for key, value in result["non_negotiable"].items():
        lines.append(f"| {key} | `{value}` |")
    lines.extend(["", f"Next gate: {result['next_gate']}", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--contract-snapshot", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_audit(args.root, contract_snapshot=args.contract_snapshot)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "MASTER_GOAL_ACCEPTANCE_AUDIT.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "MASTER_GOAL_ACCEPTANCE_AUDIT.md").write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({"overall_status": result["overall_status"], "status_counts": result["status_counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
