import json

import numpy as np
import pandas as pd

from competition.multi_horizon_universe_runner import (
    UniverseRunConfig,
    assemble_candidate_dataset,
    estimate_rank_run,
    rank_features_for_block,
    run_rank_tiles,
)
from competition.alpha_discovery import generate_multi_horizon_features


def _fixture(tmp_path):
    dates = pd.date_range("2020-01-03", periods=12, freq="7D", tz="UTC")
    rows = []
    for ticker, offset in [("AAA US", 0), ("BBB US", 1)]:
        for index, date in enumerate(dates):
            rows.append({
                "numerai_ticker": ticker,
                "date": date,
                "f": float((index + offset) % 5),
                "g": float(4 - ((index + offset) % 5)),
            })
    source = pd.DataFrame(rows)
    source_path = tmp_path / "source.parquet"
    source.to_parquet(source_path, index=False)
    sample = source.iloc[[4, 5, 6, 7, 8, 9]].copy()
    sample["id"] = "x:" + sample["numerai_ticker"]
    sample["era"] = sample["date"].dt.strftime("%Y%m%d")
    sample["target_jupiter_60"] = np.linspace(0.1, 0.9, len(sample))
    sample = sample[["id", "date", "era", "target_jupiter_60", "f", "g"]]
    sample_path = tmp_path / "sample.parquet"
    sample.to_parquet(sample_path, index=False)
    manifest_path = tmp_path / "features.json"
    manifest_path.write_text(json.dumps({"feature_sets": {"medium": ["f", "g"]}}), encoding="utf-8")
    return source_path, sample_path, manifest_path


def test_rank_features_are_causal_and_named(tmp_path):
    source_path, sample_path, manifest_path = _fixture(tmp_path)
    frame = pd.read_parquet(source_path)
    first = rank_features_for_block(frame, ["f"], [2, 4])
    changed = frame.copy()
    changed.loc[changed["date"] > frame["date"].iloc[6], "f"] = 4
    second = rank_features_for_block(changed, ["f"], [2, 4])
    cutoff = frame["date"].iloc[6]
    left = first[first["date"] <= cutoff].reset_index(drop=True)
    right = second[second["date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    assert "f__hist_rank_2w" in first.columns
    assert "f__hist_rank_4w" in first.columns


def test_rank_values_match_reference_factory():
    dates = pd.date_range("2020-01-03", periods=14, freq="7D", tz="UTC")
    frame = pd.DataFrame({
        "numerai_ticker": ["AAA US"] * len(dates),
        "date": dates,
        "f": [float(index % 5) for index in range(len(dates))],
    })
    actual = rank_features_for_block(frame, ["f"], [2, 4])
    expected = generate_multi_horizon_features(
        frame,
        ["f"],
        horizons=[2, 4],
        backend="reference",
    )
    for horizon in (2, 4):
        column = f"f__hist_rank_{horizon}w"
        np.testing.assert_allclose(actual[column], expected[column], equal_nan=True)


def test_rank_kernel_rejects_values_outside_unity_bins():
    frame = pd.DataFrame({
        "numerai_ticker": ["AAA US", "AAA US"],
        "date": pd.date_range("2020-01-03", periods=2, freq="7D", tz="UTC"),
        "f": [1.0, 1.5],
    })
    try:
        rank_features_for_block(frame, ["f"], [2])
    except ValueError as exc:
        assert "0-4 integer contract" in str(exc)
    else:
        raise AssertionError("non-Unity feature values must be rejected")


def test_rank_tiles_preserve_exact_support_and_manifest(tmp_path):
    source_path, sample_path, manifest_path = _fixture(tmp_path)
    output_dir = tmp_path / "tiles"
    config = UniverseRunConfig(
        source_parquet=str(source_path),
        sample_parquet=str(sample_path),
        feature_manifest=str(manifest_path),
        output_dir=str(output_dir),
        horizons_weeks=(2, 4),
        feature_block_size=1,
        dates_per_chunk=2,
    )
    result = run_rank_tiles(config, allow_run=True)
    assert result["status"] == "complete"
    assert len(result["tiles"]) == 2
    for tile in result["tiles"]:
        frame = pd.read_parquet(tile["path"])
        assert len(frame) == 6
        assert not frame[["numerai_ticker", "date"]].duplicated().any()
    decoded = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert decoded["target"] == "target_jupiter_60"
    assert decoded["selection_status"] == "research_only"


def test_candidate_assembly_keeps_labels_and_requested_horizons(tmp_path):
    source_path, sample_path, manifest_path = _fixture(tmp_path)
    output_dir = tmp_path / "tiles"
    config = UniverseRunConfig(
        source_parquet=str(source_path),
        sample_parquet=str(sample_path),
        feature_manifest=str(manifest_path),
        output_dir=str(output_dir),
        horizons_weeks=(2, 4),
        feature_block_size=1,
        dates_per_chunk=2,
    )
    run_rank_tiles(config, allow_run=True)
    candidate = tmp_path / "candidate.parquet"
    result = assemble_candidate_dataset(
        sample_parquet=sample_path,
        tile_dir=output_dir,
        output_parquet=candidate,
        horizons=(4,),
        dates_per_chunk=2,
        allow_run=True,
    )
    frame = pd.read_parquet(candidate)
    assert result["output"]["rows"] == 6
    assert "target_jupiter_60" in frame.columns
    assert "f__hist_rank_4w" in frame.columns
    assert "f__hist_rank_2w" not in frame.columns
    assert len(frame) == 6


def test_estimate_is_explicitly_budgeted(tmp_path):
    source_path, sample_path, manifest_path = _fixture(tmp_path)
    config = UniverseRunConfig(
        source_parquet=str(source_path),
        sample_parquet=str(sample_path),
        feature_manifest=str(manifest_path),
        output_dir=str(tmp_path / "tiles"),
        horizons_weeks=(2, 4),
        feature_block_size=1,
        dates_per_chunk=2,
    )
    payload = estimate_rank_run(config, probe_features=1, probe_dates=2, runtime_budget_hours=0.000001)
    assert payload["status"] == "BLOCKED_RESOURCE_BUDGET"
    assert payload["universe"]["feature_count"] == 2
    assert payload["budget"]["runtime_within_budget"] is False
