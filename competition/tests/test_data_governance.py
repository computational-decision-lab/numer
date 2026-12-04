import json

import pandas as pd

from competition.data_governance import build_manifest, render_markdown


def test_manifest_inspects_parquet_and_missing_runtime_files(tmp_path):
    frame = pd.DataFrame({
        "numerai_ticker": ["AAA US", "BBB US"],
        "date": ["2025-01-03", "2025-01-03"],
        "target_jupiter_60": [0.2, 0.8],
        "lgbm_jupiter_60": [0.3, 0.7],
    })
    root = tmp_path
    (root / "config/tournament_contracts").mkdir(parents=True)
    (root / "storage/datasets/v6.0").mkdir(parents=True)
    (root / "example-scripts/numerai/v6.0").mkdir(parents=True)
    frame.to_parquet(root / "storage/datasets/v6.0/train.parquet", index=False)
    frame.to_parquet(root / "storage/datasets/v6.0/validation.parquet", index=False)
    frame[["numerai_ticker", "date", "lgbm_jupiter_60"]].to_parquet(root / "storage/datasets/v6.0/train_benchmark_models.parquet", index=False)
    frame[["numerai_ticker", "date", "lgbm_jupiter_60"]].to_parquet(root / "storage/datasets/v6.0/validation_benchmark_models.parquet", index=False)
    (root / "example-scripts/numerai/v6.0/features.json").write_text(json.dumps({"feature_sets": {"all": ["f"]}, "targets": ["target_jupiter_60"]}), encoding="utf-8")
    contract = root / "config/tournament_contracts/unity_v6_research_20261105.yaml"
    contract.write_text("""
data:
  version: v6.0
  target: target_jupiter_60
  benchmark_column: lgbm_jupiter_60
  feature_manifest: example-scripts/numerai/v6.0/features.json
  train: storage/datasets/v6.0/train.parquet
  validation: storage/datasets/v6.0/validation.parquet
  train_benchmark: storage/datasets/v6.0/train_benchmark_models.parquet
  validation_benchmark: storage/datasets/v6.0/validation_benchmark_models.parquet
  live: storage/datasets/v6.0/live.parquet
  live_benchmark: storage/datasets/v6.0/live_benchmark_models.parquet
  validation_neutralizer: storage/datasets/v6.0/validation_neutralizer.parquet
  live_neutralizer: storage/datasets/v6.0/live_neutralizer.parquet
""", encoding="utf-8")
    manifest = build_manifest(root, contract)
    assert manifest["feature_manifest"]["target_present"] is True
    assert manifest["datasets"]["train"]["rows"] == 2
    assert manifest["checks"]["live_and_neutralizer_available_locally"] is False
    assert "Dataset Governance" in render_markdown(manifest)
