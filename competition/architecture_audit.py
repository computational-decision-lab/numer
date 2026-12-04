"""Audit whether the Numerai research tree supports the Unity architecture.

The audit is intentionally read-only.  It inventories code and local data,
checks the v6 schema without loading the full tables, and writes a JSON record
that can be rendered into a reviewable Markdown report.  It never contacts
Numerai or SEC, uploads a model, submits predictions, or changes account state.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = DEFAULT_ROOT / "config" / "tournament_contracts" / "unity_v6_research_20261105.yaml"
DEFAULT_OUTPUT = DEFAULT_ROOT / "storage" / "architecture" / "architecture_audit_20261106.json"
DEFAULT_ROUND_SNAPSHOT = DEFAULT_ROOT / "storage" / "architecture" / "current_tournament_contract.json"
DEFAULT_SCORECARD = DEFAULT_ROOT / "storage" / "competition" / "scorecard.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_contract(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("PyYAML is required to read tournament_contract.yaml") from exc
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("tournament contract must contain a mapping")
    return payload


def _symbol_inventory(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "functions": [], "classes": []}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = sorted({node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))})
    classes = sorted({node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)})
    return {"exists": True, "sha256": sha256(path), "functions": functions, "classes": classes}


def _path_info(root: Path, relative: str, *, hash_file: bool = False) -> dict[str, Any]:
    path = (root / relative).resolve()
    item: dict[str, Any] = {"path": relative, "exists": path.exists(), "kind": None}
    if path.is_file():
        item["kind"] = "file"
        item["bytes"] = path.stat().st_size
        if hash_file:
            item["sha256"] = sha256(path)
    elif path.is_dir():
        item["kind"] = "directory"
        item["file_count"] = sum(1 for child in path.rglob("*") if child.is_file())
    return item


def _parquet_info(root: Path, relative: str) -> dict[str, Any]:
    result = _path_info(root, relative, hash_file=True)
    path = (root / relative).resolve()
    if not path.is_file():
        return result
    try:
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        names = list(parquet.schema.names)
        result.update({
            "rows": int(parquet.metadata.num_rows),
            "columns": len(names),
            "schema": names,
            "keys_present": [name for name in ("numerai_ticker", "date", "id", "era", "data_type") if name in names],
            "targets_present": [name for name in names if name.startswith("target")],
            "benchmark_columns": [name for name in names if "benchmark" in name or name.startswith("lgbm_")],
        })
    except Exception as exc:  # pragma: no cover - optional dependency/corrupt file
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _feature_manifest(root: Path, relative: str, target: str) -> dict[str, Any]:
    item = _path_info(root, relative, hash_file=True)
    path = (root / relative).resolve()
    if not path.is_file():
        return item
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sets = payload.get("feature_sets") or {}
        targets = [str(value) for value in payload.get("targets") or []]
        item.update({
            "feature_sets": {str(key): len(value) for key, value in sets.items()},
            "targets": targets,
            "target_present": target in targets,
        })
    except Exception as exc:  # pragma: no cover
        item["error"] = f"{type(exc).__name__}: {exc}"
    return item


def _json_info(root: Path, relative: str) -> dict[str, Any]:
    """Inventory a small JSON artifact without treating it as a live claim."""
    item = _path_info(root, relative, hash_file=True)
    path = (root / relative).resolve()
    if not path.is_file():
        return item
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        item["keys"] = sorted(payload) if isinstance(payload, dict) else []
        if "current_tournament_contract" in relative:
            current = payload.get("current_round") or {}
            item["round_number"] = current.get("number")
            item["target"] = current.get("target")
            item["ready_for_release_checks"] = payload.get("ready_for_release_checks")
        if "scorecard" in relative:
            item["current_round_number"] = payload.get("current_round_number")
            item["official_score_status"] = (payload.get("summary") or {}).get("official_score_status")
            item["selected_rounds"] = (payload.get("summary") or {}).get("selected_rounds", [])
    except Exception as exc:  # pragma: no cover - corrupt optional artifact
        item["error"] = f"{type(exc).__name__}: {exc}"
    return item


def _status(exists: bool, *, partial: bool = False, blocked: bool = False) -> str:
    if blocked:
        return "blocked"
    if not exists:
        return "missing"
    return "partial" if partial else "implemented"


def _component(root: Path, name: str, status: str, evidence: Iterable[str], gap: str, next_step: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "evidence": list(evidence),
        "gap": gap,
        "next_step": next_step,
    }


def build_audit(root: Path = DEFAULT_ROOT, contract_path: Path = DEFAULT_CONTRACT) -> dict[str, Any]:
    contract = _load_contract(contract_path)
    data = contract.get("data", {})
    target = str(data.get("target", "target_jupiter_60"))
    manifest_rel = str(data.get("feature_manifest", "example-scripts/numerai/v6.0/features.json"))
    feature_manifest = _feature_manifest(root, manifest_rel, target)
    train = _parquet_info(root, "storage/datasets/v6.0/train.parquet")
    validation = _parquet_info(root, "storage/datasets/v6.0/validation.parquet")
    train_bench = _parquet_info(root, "storage/datasets/v6.0/train_benchmark_models.parquet")
    validation_bench = _parquet_info(root, "storage/datasets/v6.0/validation_benchmark_models.parquet")
    round_snapshot = _json_info(root, "storage/architecture/current_tournament_contract.json")
    scorecard_snapshot = _json_info(root, "storage/competition/scorecard.json")
    runtime_files = [
        str(data.get(key))
        for key in ("live", "live_benchmark", "validation_neutralizer", "live_neutralizer")
        if data.get(key)
    ]

    symbols = {
        relative: _symbol_inventory(root / relative)
        for relative in (
            "competition/scoring.py",
            "competition/portable_predict.py",
            "competition/package_model.py",
            "competition/select_ensemble.py",
            "competition/release_status.py",
            "competition/render_contract_snapshot.py",
            "competition/live_scorecard.py",
            "competition/shadow_challenger.py",
            "competition/run_prospective_shadow.py",
            "competition/historical_feature_factory.py",
            "competition/data_governance.py",
            "competition/target_maturity.py",
            "competition/oof_store.py",
            "competition/oof_quality.py",
            "competition/alpha_quality.py",
            "example-scripts/signals/sec_fundamental/pit_features.py",
            "example-scripts/signals/sec_fundamental/pipeline.py",
            "competition/pit_feature_store.py",
            "example-scripts/numerai/agents/code/modeling/utils/pipeline.py",
        )
    }
    def has(relative: str) -> bool:
        return (root / relative).is_file()

    sec = symbols["example-scripts/signals/sec_fundamental/pit_features.py"]
    score = symbols["competition/scoring.py"]
    portable = symbols["competition/portable_predict.py"]
    historical = symbols["competition/historical_feature_factory.py"]
    historical_evidence = [
        "competition/historical_feature_factory.py",
        "storage/architecture/unity_history_smoke.parquet",
        "config/features/unity_historical_features.yaml",
    ]
    temporal_benchmark_path = "storage/architecture/unity_history_medium_benchmark_v3_20261106.json"
    temporal_coverage_path = "storage/architecture/unity_history_temporal_coverage_v1_20261106.json"
    if _path_info(root, temporal_benchmark_path)["exists"]:
        historical_evidence.append(temporal_benchmark_path)
    if _path_info(root, temporal_coverage_path)["exists"]:
        historical_evidence.append(temporal_coverage_path)
    governance = symbols["competition/data_governance.py"]
    target_maturity = symbols["competition/target_maturity.py"]
    oof = symbols["competition/oof_store.py"]
    oof_quality = symbols["competition/oof_quality.py"]
    alpha_quality = symbols["competition/alpha_quality.py"]
    components = [
        _component(
            root, "Unity v6 data contract",
            _status(feature_manifest.get("target_present", False) and train.get("exists", False) and validation.get("exists", False), partial=not all(_path_info(root, p)["exists"] for p in runtime_files)),
            [manifest_rel, "storage/datasets/v6.0/train.parquet", "storage/datasets/v6.0/validation.parquet", "config/tournament_contract.yaml"],
            "Live and neutralizer files are not present in the local research volume; active-round API confirmation is still required.",
            "After the v6 cutover, refresh the round contract and download only the explicitly accepted live/neutralizer artifacts.",
        ),
        _component(
            root, "PIT feature factory",
            _status(sec.get("exists", False), partial=True),
            ["example-scripts/signals/sec_fundamental/pit_features.py", "example-scripts/signals/sec_fundamental/collect.py", "example-scripts/signals/sec_fundamental/pipeline.py"],
            "The implementation is provenance-aware but the current validated cohort is small and originated in Signals; full Classic-universe evidence is not complete.",
            "Add a Classic key/universe coverage audit and keep SEC feature snapshots separate from hosted inference.",
        ),
        _component(
            root, "PIT feature store contract",
            _status(has("competition/pit_feature_store.py"), partial=True),
            [
                "competition/pit_feature_store.py",
                "docs/research/PIT_FEATURE_STORE.md",
                "competition/tests/test_pit_feature_store.py",
            ],
            "The immutable wide-panel plus lineage contract and availability gate are implemented and tested, but no Classic-wide SEC snapshot has passed the mapping and coverage audit.",
            "Feed only audited SEC/Unity snapshots with complete lineage into the store; keep selection_eligible=false until Classic-wide PIT coverage is proven.",
        ),
        _component(
            root, "Unity historical feature factory",
            _status(historical.get("exists", False), partial=True),
            historical_evidence,
            "The 16-feature temporal run covers all 6,052,934 rows with verified keys; the remaining medium features and predictive value have not been established.",
            "Review output/storage behavior before extending temporal export to all 350 medium features; only evaluate Alpha using eligible frozen OOF predictions.",
        ),
        _component(
            root, "Data governance and immutable manifests",
            _status(governance.get("exists", False) and target_maturity.get("exists", False), partial=True),
            ["competition/data_governance.py", "competition/target_maturity.py", "storage/architecture/DATASET_MANIFEST_20261105.json"],
            "Schema, hash, file-level and date-level target maturity diagnostics are implemented; row-level uniqueness and active-contract approval remain separate gates.",
            "Run bounded key and target-maturity checks on every new snapshot, then review the cutoff against the active round contract before model fitting.",
        ),
        _component(
            root, "Chronological OOF and leakage controls",
            _status(has("example-scripts/numerai/agents/code/modeling/utils/pipeline.py"), partial=True),
            ["example-scripts/numerai/agents/code/modeling/utils/pipeline.py", "storage/datasets/v6.0/prepared/manifest.json", "example-scripts/numerai/agents/experiments/jupiter_competition_trees_20261104"],
            "Walk-forward, embargo and consumed-window controls exist; the OOF store now requires an explicit target-maturity cutoff for evaluation data and verifies its manifest/hash when merging.",
            "Connect the validation runner to the OOF store so every generated prediction carries fold provenance and the cutoff comes from a dated maturity audit.",
        ),
        _component(
            root, "OOF prediction store",
            _status(oof.get("exists", False) and oof_quality.get("exists", False) and alpha_quality.get("exists", False), partial=True),
            ["competition/oof_store.py", "competition/oof_quality.py", "competition/alpha_quality.py", "docs/research/OOF_PREDICTION_STORE.md", "docs/research/OOF_QUALITY_AND_DIVERSITY_REPORT.md"],
            "Validated snapshots are protected from overwrite by default; consumed-period rejection, explicit target-maturity gates, a support/contract diversity audit and read-only Alpha Quality diagnostics exist. No full model run has populated a production-scale OOF store.",
            "Populate it only with target-aligned OOF predictions whose maturity cutoff and data/schema hashes are recorded.",
        ),
        _component(
            root, "Official scoring engine",
            _status(score.get("exists", False), partial=True),
            ["competition/scoring.py", "competition/release_status.py"],
            "CORR/BMC proxy and block bootstrap are implemented; official NCORR, NMMC and post-neutralization Neutral Churn are not reproduced locally.",
            "Add versioned official score adapters only after the v6 round API exposes the exact neutralizer and score configuration.",
        ),
        _component(
            root, "Alpha combination and OOF meta ensemble",
            _status(has("competition/select_ensemble.py"), partial=True),
            ["competition/select_ensemble.py", "competition/portable_predict.py"],
            "Component selection and portable rank blending exist; OOF quality/diversity and read-only Alpha Quality diagnostics exist, while an OOF-only meta learner and incremental NMMC gate are absent.",
            "Persist component OOF predictions, run support/contract and Alpha Quality audits, then evaluate fixed weights before fitting any OOF-only meta learner.",
        ),
        _component(
            root, "Portable hosted deployment",
            _status(portable.get("exists", False) and has("competition/package_model.py"), partial=True),
            ["competition/portable_predict.py", "competition/package_model.py"],
            "Bundle and packaging checks exist, but no final v6 candidate has passed a Python 3.13 hosted-container run.",
            "Build a golden live fixture and run the selected bundle in the fixed supported runtime before any upload decision.",
        ),
        _component(
            root, "Hybrid external submission channel",
            "missing",
            ["config/tournament_contract.yaml"],
            "No authorized API submission client is implemented; this is intentionally unconfigured while research is unproven.",
            "Implement only after the user explicitly authorizes a separate model and after production gates pass.",
        ),
        _component(
            root, "Live monitoring and scorecard",
            _status(symbols["competition/live_scorecard.py"].get("exists", False), partial=True),
            ["competition/live_scorecard.py", "storage/competition/scorecard.json"],
            "A read-only scorecard snapshot and selected Jupiter round are recorded, but no official score entry has matured; rank and payout remain unavailable.",
            "Refresh the scorecard after each selected round and mark official metrics only when the API explicitly reports resolved values.",
        ),
        _component(
            root, "Prospective shadow Challenger",
            _status(symbols["competition/shadow_challenger.py"].get("exists", False), partial=True),
            ["competition/shadow_challenger.py", "competition/run_prospective_shadow.py", "docs/operations/PROSPECTIVE_SHADOW_CHALLENGER.md"],
            "The local shadow path is deterministic and non-mutating; it still requires a candidate bundle and mature live targets before any promotion decision.",
            "Generate exact-support Champion/Challenger snapshots, preserve hashes, and wait for target maturity without submitting the Challenger.",
        ),
    ]
    status_counts: dict[str, int] = {}
    for component in components:
        status_counts[component["status"]] = status_counts.get(component["status"], 0) + 1
    return {
        "audit_version": "unity-architecture-v1",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "contract": {"path": str(contract_path.relative_to(root)), "sha256": sha256(contract_path), "payload": contract},
        "data": {
            "feature_manifest": feature_manifest,
            "train": train,
            "validation": validation,
            "train_benchmark": train_bench,
            "validation_benchmark": validation_bench,
            "round_contract_snapshot": round_snapshot,
            "scorecard_snapshot": scorecard_snapshot,
            "target": target,
            "benchmark_column": data.get("benchmark_column"),
        },
        "code_symbols": symbols,
        "components": components,
        "status_counts": status_counts,
        "architecture_decision": "research_ready_but_not_production_ready",
        "release_blockers": [
            "Active v6 round, target, payout and neutralizer must be re-queried after the cutover.",
            "Official NMMC and post-neutralization Neutral Churn are not locally reproducible yet.",
            "SEC Classic-universe PIT coverage and incremental contribution are unproven.",
            "No Python 3.13 hosted-container golden prediction has passed for a final candidate.",
            "A selected Jupiter submission and read-only scorecard exist, but no official score entry has matured; rank and Top 1% probability remain unavailable.",
        ],
        "prohibited_actions": [
            "automatic_upload",
            "automatic_submission",
            "automatic_staking",
            "temporary_email_or_ip_rotation_to_bypass_limits",
        ],
    }


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# Unity v6 Quant Research & Production Architecture Audit",
        "",
        f"审计时间（UTC）：`{audit['retrieved_at_utc']}`  ",
        "范围：本地代码和已下载数据的只读检查；未上传、提交、押注、改账户或访问外部服务。",
        "",
        "## 结论",
        "",
        f"当前结论：**{audit['architecture_decision']}**。组件状态统计：`{audit['status_counts']}`。",
        "研究基础已经具备：Unity v6 数据、SEC PIT 特征工厂、时间验证代码、BMC 代理评分和可移植模型打包均存在。生产发布仍被官方 NMMC/Neutral Churn、完整 Classic PIT 覆盖、Python 3.13 golden run 和线上监控阻断。",
        "",
        "## 单一数据契约",
        "",
        f"- 目标：`{audit['data']['target']}`；benchmark：`{audit['data']['benchmark_column']}`。",
        f"- 特征清单：`{audit['data']['feature_manifest'].get('path')}`；目标存在：`{audit['data']['feature_manifest'].get('target_present')}`；feature sets：`{audit['data']['feature_manifest'].get('feature_sets')}`。",
        f"- train：{audit['data']['train'].get('rows')} 行、{audit['data']['train'].get('columns')} 列；validation：{audit['data']['validation'].get('rows')} 行、{audit['data']['validation'].get('columns')} 列。",
        f"- benchmark 文件：train `{audit['data']['train_benchmark'].get('exists')}`，validation `{audit['data']['validation_benchmark'].get('exists')}`。",
        f"- 当前 round contract snapshot：round `{audit['data']['round_contract_snapshot'].get('round_number')}`，target `{audit['data']['round_contract_snapshot'].get('target')}`，release gates ready `{audit['data']['round_contract_snapshot'].get('ready_for_release_checks')}`。",
        f"- Champion scorecard snapshot：selected rounds `{audit['data']['scorecard_snapshot'].get('selected_rounds')}`，official score status `{audit['data']['scorecard_snapshot'].get('official_score_status')}`。",
        "- payout、neutralizer、live 文件不在本地契约中硬编码为事实；发布前必须从当前轮次 API 重新读取。",
        "",
        "## 组件状态",
        "",
        "| 模块 | 状态 | 当前证据 | 主要缺口 |",
        "|---|---|---|---|",
    ]
    for component in audit["components"]:
        evidence = "; ".join(f"`{item}`" for item in component["evidence"])
        lines.append(f"| {component['name']} | **{component['status']}** | {evidence} | {component['gap']} |")
    lines += [
        "",
        "## 实施顺序",
        "",
        "1. v6 切换后重新运行 `python3 competition/release_status.py`，把当前轮次 API 结果写入新的 contract snapshot。",
        "2. 将 walk-forward 验证器接入 `(date, numerai_ticker)` OOF store，传递成熟度 cutoff、consumed-period gate 和数据/特征 hash。",
        "3. 扩展 SEC PIT 到 Classic 覆盖审计；每个特征族单独验证 NCORR/NMMC，不能把 Signals 小样本结果直接上线。",
        "4. 在官方 neutralizer/score 配置可用后补齐 NMMC、NCORR 和 post-neutralization churn adapter。",
        "5. 先验证 Unity Core hosted channel，再以独立模型验证 SEC hybrid channel；两者保持不同模型 ID 和成绩记录。",
        "6. 线上无押注纸面提交和 scorecard 累积到足够的完整 60D 评分后，再讨论任何风险配置。",
        "",
        "## 发布阻断条件",
        "",
    ]
    lines.extend(f"- {item}" for item in audit["release_blockers"])
    lines += [
        "",
        "## 不执行的动作",
        "",
        "- 不使用临时邮箱、多个 IP 或其他方式规避 SEC/Numerai 频率限制。",
        "- 不自动上传、提交、押注或修改账户。",
        "- 不把 BMC/NBMC 代理指标写成官方 NMMC。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--contract", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    contract = (args.contract or (root / "config" / "tournament_contracts" / "unity_v6_research_20261105.yaml")).resolve()
    audit = build_audit(root, contract)
    output = args.output if args.output.is_absolute() else root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    markdown = args.markdown or output.with_suffix(".md")
    if not markdown.is_absolute():
        markdown = root / markdown
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({"json": str(output), "markdown": str(markdown), "status": audit["architecture_decision"], "counts": audit["status_counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
