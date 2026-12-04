import json

import numpy as np
import pandas as pd
import pytest

from competition.alpha_discovery import (
    AlphaRegistry,
    AlphaSpec,
    audit_feature_universe,
    build_stage1_registry,
    build_multidimensional_registry,
    generate_multi_horizon_features,
    extract_multi_horizon_sample,
    render_multidimensional_report,
)
from competition.multi_horizon_alpha_validation import (
    ADJACENT_PAIRS,
    _feature_scope,
    _rank_features_frame,
    _raw_feature_scope,
    candidate_features,
    generated_columns,
)
from competition.multi_dimension_alpha_validation import (
    _mean_delta_features_frame,
    generated_columns as trend_generated_columns,
)
from competition.market_state_alpha_validation import (
    MARKET_CANDIDATES,
    STATE_FEATURES,
    compute_market_state_frame,
    candidate_features as market_candidate_features,
)


def _frame(values=(1, 2, 3, 4, 5, 6, 7, 8)):
    dates = pd.date_range("2020-01-03", periods=len(values), freq="7D", tz="UTC")
    return pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"] * len(dates),
            "date": dates,
            "f": list(values),
            "g": list(reversed(values)),
        }
    )


def test_feature_universe_audit_distinguishes_raw_and_temporal_subset(tmp_path):
    features = tmp_path / "features.json"
    source = tmp_path / "source.parquet"
    temporal = tmp_path / "temporal.json"
    features.write_text(
        json.dumps(
            {
                "feature_sets": {
                    "medium": ["f", "g", "h", "feature_country"],
                }
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"f": [1], "g": [2], "h": [3], "feature_country": ["US"]}).to_parquet(source)
    temporal.write_text(
        json.dumps({"base_features": ["f"], "chunks": [{"base_features": ["f"]}]}),
        encoding="utf-8",
    )
    result = audit_feature_universe(
        feature_manifest=features,
        input_parquet=source,
        temporal_manifest=temporal,
    )
    assert result["counts"] == {
        "declared": 4,
        "raw_present": 4,
        "raw_numeric": 3,
        "raw_missing": 0,
        "temporal_materialized": 1,
        "raw_numeric_not_materialized": 2,
        "temporal_not_in_raw": 0,
    }
    assert result["raw_numeric_not_materialized_features"] == ["g", "h"]


def test_registry_ids_are_deterministic_and_status_is_validated():
    left = build_stage1_registry(horizons=[4, 13], experiment_id="exp")
    right = build_stage1_registry(horizons=[4, 13], experiment_id="exp")
    assert [row.alpha_id for row in left.records()] == [row.alpha_id for row in right.records()]
    assert len(left.records()) == 1 + 2 * 3 + 1
    with pytest.raises(ValueError, match="unknown Alpha status"):
        AlphaSpec(
            alpha_id="bad",
            family="x",
            horizon_weeks=4,
            source="Unity",
            transform="x",
            hypothesis="x",
            feature_template="x",
            status="UNKNOWN",
        )


def test_multidimensional_registry_covers_six_families_and_blocks_missing_contracts():
    registry = build_multidimensional_registry(horizons=[4, 13], experiment_id="multi")
    records = registry.records()
    assert {record.family for record in records} == {
        "control",
        "temporal",
        "trend_momentum",
        "fundamental",
        "market_state",
        "cross_sectional",
        "stability_decay",
        "interaction",
    }
    assert all(record.selection_eligible is False for record in records)
    fundamental = [record for record in records if record.family == "fundamental"]
    assert len(fundamental) == 9
    assert {record.contract_status for record in fundamental} == {"BLOCKED_DATA_CONTRACT"}
    assert {record.data_availability for record in fundamental} == {"BLOCKED"}
    assert "revenue_growth_acceleration" in {record.transform for record in fundamental}
    assert {record.contract_status for record in records if record.family == "cross_sectional"} == {"BLOCKED_DATA_CONTRACT"}
    report = render_multidimensional_report(registry)
    assert "Multi-Dimensional Alpha Discovery Registry" in report
    assert "BLOCKED_DATA_CONTRACT" in report


def test_registry_evidence_schema_is_explicit_and_non_selecting():
    registry = build_multidimensional_registry(horizons=[4], experiment_id="evidence")
    record = registry.records()[0]
    assert record.data_availability == "UNVERIFIED"
    assert record.coverage is None
    assert record.ncorr is None
    assert record.nbmc is None
    assert record.nmmc is None
    assert record.selection_decision == "PENDING"
    registry.update_evidence(
        record.alpha_id,
        data_availability="VERIFIED",
        coverage=1.0,
        oof_results={"rows": 10, "eras": 2},
        ncorr=0.01,
        nbmc=0.001,
        confidence_intervals={"nbmc": [-0.001, 0.002]},
        time_block_stability={"positive_blocks": 2},
        model_correlation=0.8,
        incremental_contribution=0.001,
        multiple_testing_status="ADJUSTED",
        selection_decision="RETAIN_FOR_RESEARCH",
    )
    updated = registry.records()[0]
    assert updated.selection_eligible is False
    assert updated.coverage == 1.0
    assert updated.nbmc == 0.001
    with pytest.raises(ValueError, match="official NMMC evidence"):
        registry.update_evidence(record.alpha_id, nmmc=0.1, data_availability="UNVERIFIED")


def test_multi_horizon_features_have_explicit_names_and_causal_outputs():
    frame = _frame()
    result = generate_multi_horizon_features(
        frame,
        ["f"],
        horizons=[2, 4],
        backend="reference",
    )
    assert list(result["date"]) == list(frame["date"])
    expected = {
        "f__hist_rank_2w",
        "f__mean_delta_1_2w",
        "f__weeks_since_high_2w",
        "f__hist_rank_4w",
        "f__mean_delta_1_4w",
        "f__weeks_since_high_4w",
        "f__staleness_w",
    }
    assert expected.issubset(result.columns)
    changed = frame.copy()
    changed.loc[len(changed), "date"] = changed["date"].iloc[-1] + pd.Timedelta(weeks=1)
    changed.loc[len(changed) - 1, "numerai_ticker"] = "AAA US"
    changed.loc[len(changed) - 1, "f"] = 100
    left = result.set_index(["numerai_ticker", "date"])
    right = generate_multi_horizon_features(changed, ["f"], horizons=[2, 4], backend="reference")
    right = right[right["date"] <= frame["date"].iloc[-1]].set_index(["numerai_ticker", "date"])
    assert np.allclose(
        left[sorted(expected)].to_numpy(dtype=float),
        right[sorted(expected)].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_multi_horizon_rejects_duplicate_keys():
    frame = pd.concat([_frame((1, 2)), _frame((1, 2)).iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        generate_multi_horizon_features(frame, ["f"], horizons=[2], backend="reference")


def test_extract_multi_horizon_sample_preserves_sample_support_and_manifest(tmp_path):
    source = tmp_path / "source.parquet"
    sample = tmp_path / "sample.parquet"
    output = tmp_path / "features.parquet"
    source_frame = _frame((0, 1, 2, 3, 4, 3, 2, 1))
    source_frame.to_parquet(source, index=False)
    sample_frame = source_frame[["numerai_ticker", "date"]].copy()
    sample_frame["id"] = sample_frame["date"].dt.strftime("%Y-%m-%d") + ":" + sample_frame["numerai_ticker"]
    sample_frame = sample_frame[["id", "date"]]
    sample_frame.to_parquet(sample, index=False)
    manifest = extract_multi_horizon_sample(
        source_parquet=source,
        sample_parquet=sample,
        output_parquet=output,
        features=["f"],
        horizons=[2, 4],
        backend="reference",
        dates_per_chunk=3,
    )
    assert manifest["output"]["rows"] == len(sample_frame)
    actual = pd.read_parquet(output)
    assert len(actual) == len(sample_frame)
    assert {"f__hist_rank_2w", "f__hist_rank_4w", "f__staleness_w"}.issubset(actual.columns)
    assert output.with_suffix(".parquet.manifest.json").is_file()


def test_extract_multi_horizon_sample_is_chunk_boundary_invariant(tmp_path):
    """Carrying state across date blocks must match one-block evaluation."""
    source = tmp_path / "source.parquet"
    sample = tmp_path / "sample.parquet"
    chunked = tmp_path / "chunked.parquet"
    one_block = tmp_path / "one_block.parquet"
    source_frame = _frame((0, 1, 1, 2, 3, 3, 4, 5, 4, 6, 7, 7))
    source_frame.to_parquet(source, index=False)
    sample_frame = source_frame[["numerai_ticker", "date"]].copy()
    sample_frame["id"] = sample_frame["date"].dt.strftime("%Y-%m-%d") + ":" + sample_frame["numerai_ticker"]
    sample_frame = sample_frame[["id", "date"]]
    sample_frame.to_parquet(sample, index=False)
    kwargs = dict(
        source_parquet=source,
        sample_parquet=sample,
        features=["f"],
        horizons=[2, 4],
        backend="reference",
    )
    extract_multi_horizon_sample(output_parquet=chunked, dates_per_chunk=3, **kwargs)
    extract_multi_horizon_sample(output_parquet=one_block, dates_per_chunk=100, **kwargs)
    left = pd.read_parquet(chunked).sort_values(["date", "numerai_ticker"]).reset_index(drop=True)
    right = pd.read_parquet(one_block).sort_values(["date", "numerai_ticker"]).reset_index(drop=True)
    assert list(left.columns) == list(right.columns)
    assert left[["numerai_ticker", "date"]].equals(right[["numerai_ticker", "date"]])
    for column in left.columns[2:]:
        np.testing.assert_array_equal(
            left[column].to_numpy(dtype=float),
            right[column].to_numpy(dtype=float),
            err_msg=column,
        )


def test_rank_only_kernel_matches_reference_history_rank():
    frame = _frame((0, 1, 4, 2, 3, 3, 1, 0, 4, 2))
    horizons = [2, 4]
    actual = _rank_features_frame(frame, ["f", "g"], horizons)
    reference = generate_multi_horizon_features(
        frame,
        ["f", "g"],
        horizons=horizons,
        backend="reference",
    )
    actual = actual.sort_values(["date", "numerai_ticker"]).reset_index(drop=True)
    reference = reference.sort_values(["date", "numerai_ticker"]).reset_index(drop=True)
    for column in generated_columns(["f", "g"], horizons):
        np.testing.assert_array_equal(
            actual[column].to_numpy(dtype=float),
            reference[column].to_numpy(dtype=float),
            err_msg=column,
        )


def test_multi_horizon_candidates_keep_full_raw_unity_scope():
    raw = _raw_feature_scope()
    history = _feature_scope()
    mapping = candidate_features(history)
    assert len(raw) == 350
    assert len(history) == 16
    assert len(mapping["raw_control"]) == 350
    assert len(mapping["hist_rank_26w"]) == 366
    assert set(mapping["hist_rank_26w"]) == set(raw) | {
        f"{feature}__hist_rank_26w" for feature in history
    }
    assert ADJACENT_PAIRS == ((4, 13), (13, 26), (26, 52), (52, 104))
    pair = mapping["hist_rank_4w_plus_13w"]
    assert len(pair) == len(raw) + 2 * len(history)
    assert set(pair) == set(raw) | {
        f"{feature}__hist_rank_{horizon}w"
        for feature in history
        for horizon in (4, 13)
    }


def test_mean_delta_kernel_matches_reference_history_transform():
    frame = _frame((0, 1, 4, 2, 3, 3, 1, 0, 4, 2))
    horizons = [2, 4]
    actual = _mean_delta_features_frame(frame, ["f", "g"], horizons)
    reference = generate_multi_horizon_features(frame, ["f", "g"], horizons=horizons, backend="reference")
    actual = actual.sort_values(["date", "numerai_ticker"]).reset_index(drop=True)
    reference = reference.sort_values(["date", "numerai_ticker"]).reset_index(drop=True)
    for column in trend_generated_columns(["f", "g"], horizons):
        np.testing.assert_array_equal(
            actual[column].to_numpy(dtype=float),
            reference[column].to_numpy(dtype=float),
            err_msg=column,
        )


def test_market_state_features_are_date_level_and_drift_is_causal():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-03"] * 4 + ["2020-01-10"] * 4, utc=True),
            "a": [0, 1, 2, 4, 1, 1, 1, 1],
            "b": [0, 0, 4, 4, 1, 2, 3, 4],
            "c": [1, 1, 1, 1, 2, 2, 2, 2],
        }
    )
    actual = compute_market_state_frame(frame, ["a", "b", "c"], pair_count=2)
    assert list(actual.columns) == ["date", "n_rows", "feature_coverage", *STATE_FEATURES]
    assert len(actual) == 2
    assert actual["n_rows"].tolist() == [4, 4]
    assert np.isnan(actual.loc[0, "market_feature_drift"])
    assert np.isfinite(actual.loc[1, "market_feature_drift"])
    changed_future = frame.copy()
    changed_future.loc[changed_future["date"] == pd.Timestamp("2020-01-10", tz="UTC"), "a"] = 4
    changed = compute_market_state_frame(changed_future, ["a", "b", "c"], pair_count=2)
    np.testing.assert_allclose(
        actual.loc[[0], list(STATE_FEATURES)].to_numpy(dtype=float),
        changed.loc[[0], list(STATE_FEATURES)].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_market_state_candidates_keep_raw_support_and_single_families():
    mapping = market_candidate_features()
    assert set(MARKET_CANDIDATES) == {
        "market_dispersion",
        "market_breadth",
        "market_correlation",
        "market_drift",
    }
    assert len(mapping["raw_control"]) == 350
    for candidate, added in MARKET_CANDIDATES.items():
        assert mapping[candidate][:350] == mapping["raw_control"]
        assert mapping[candidate][350:] == added
