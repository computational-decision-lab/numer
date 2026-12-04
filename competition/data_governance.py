"""Create immutable local manifests and schema checks for Numerai data."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "config" / "tournament_contracts" / "unity_v6_research_20261105.yaml"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _date_stats(parquet_file: Any, names: list[str]) -> dict[str, str]:
    if "date" not in names:
        return {}
    index = names.index("date")
    values: list[str] = []
    for row_group in range(parquet_file.num_row_groups):
        stats = parquet_file.metadata.row_group(row_group).column(index).statistics
        if stats is not None:
            if stats.min is not None:
                values.append(str(stats.min))
            if stats.max is not None:
                values.append(str(stats.max))
    return {"date_min": min(values), "date_max": max(values)} if values else {}


def inspect_parquet(root: Path, relative: str, *, target: str, benchmark: str) -> dict[str, Any]:
    path = (root / relative).resolve()
    result: dict[str, Any] = {"path": relative, "exists": path.is_file()}
    if not path.is_file():
        return result
    try:
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        names = list(parquet.schema.names)
        result.update({
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "rows": int(parquet.metadata.num_rows),
            "row_groups": int(parquet.num_row_groups),
            "columns": len(names),
            "schema": names,
            "required_keys_present": all(name in names for name in ("numerai_ticker", "date")),
            "target_present": target in names,
            "benchmark_present": benchmark in names,
            **_date_stats(parquet, names),
        })
    except Exception as exc:  # pragma: no cover
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def build_manifest(root: Path = ROOT, contract_path: Path = CONTRACT) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required") from exc
    contract = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    data = contract["data"]
    target, benchmark = str(data["target"]), str(data["benchmark_column"])
    paths = {
        key: str(value)
        for key, value in data.items()
        if key in {"train", "validation", "train_benchmark", "validation_benchmark", "live", "live_benchmark", "validation_neutralizer", "live_neutralizer"}
        and value
    }
    datasets = {key: inspect_parquet(root, path, target=target, benchmark=benchmark) for key, path in paths.items()}
    manifest_path = Path(data["feature_manifest"])
    feature_info: dict[str, Any] = {"path": str(manifest_path), "exists": (root / manifest_path).is_file()}
    if feature_info["exists"]:
        feature_info["sha256"] = sha256(root / manifest_path)
        payload = json.loads((root / manifest_path).read_text(encoding="utf-8"))
        feature_info["feature_sets"] = {key: len(value) for key, value in (payload.get("feature_sets") or {}).items()}
        feature_info["targets"] = payload.get("targets", [])
        feature_info["target_present"] = target in feature_info["targets"]
    return {
        "manifest_version": "dataset-governance-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "contract": {"path": str(contract_path.relative_to(root)), "sha256": sha256(contract_path)},
        "dataset_version": data.get("version"),
        "target": target,
        "benchmark_column": benchmark,
        "feature_manifest": feature_info,
        "datasets": datasets,
        "checks": {
            "target_is_explicit": target == "target_jupiter_60",
            "benchmark_is_explicit": bool(benchmark),
            "live_and_neutralizer_available_locally": all(item.get("exists", False) for key, item in datasets.items() if key in {"live", "live_benchmark", "validation_neutralizer", "live_neutralizer"}),
            "no_network_access": True,
        },
        "limitations": [
            "Parquet metadata checks do not prove row-level uniqueness; run a bounded key audit before model fitting.",
            "Target maturity requires non-null date-level analysis and is not inferred from file presence.",
            "This manifest does not query the active round API.",
        ],
    }


def render_markdown(manifest: dict[str, Any]) -> str:
    lines = [
        "# Unity v6 Dataset Governance Report",
        "",
        f"Created UTC: `{manifest['created_utc']}`; read-only: `{manifest['read_only']}`.",
        "",
        f"Contract: `{manifest['contract']['path']}`; dataset `{manifest['dataset_version']}`; target `{manifest['target']}`; benchmark `{manifest['benchmark_column']}`.",
        "",
        "| Snapshot | Exists | Rows | Columns | Date range | Target | Benchmark | SHA-256 |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for name, item in manifest["datasets"].items():
        date_range = f"{item.get('date_min', '')} → {item.get('date_max', '')}"
        lines.append(f"| {name} | {item.get('exists')} | {item.get('rows', '')} | {item.get('columns', '')} | {date_range} | {item.get('target_present', '')} | {item.get('benchmark_present', '')} | `{item.get('sha256', '')}` |")
    lines += ["", "## Checks", ""]
    lines.extend(f"- `{key}`: `{value}`" for key, value in manifest["checks"].items())
    lines += ["", "## Limitations", ""]
    lines.extend(f"- {item}" for item in manifest["limitations"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--contract", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    contract = (args.contract or (root / "config/tournament_contracts/unity_v6_research_20261105.yaml")).resolve()
    manifest = build_manifest(root, contract)
    output = args.output if args.output.is_absolute() else root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    markdown = args.markdown or output.with_suffix(".md")
    if not markdown.is_absolute():
        markdown = root / markdown
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(render_markdown(manifest), encoding="utf-8")
    print(json.dumps({"json": str(output), "markdown": str(markdown), "checks": manifest["checks"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
