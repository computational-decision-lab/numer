import pandas as pd
import pytest

from competition.weekly_capacity_ablation import (
    _render_report,
    _attach_sampling_metadata,
    _score_arm_summaries,
    _validate_control_fit_receipt,
    select_nested_capacity_keys,
    summarize_capacity_contrast,
    validate_nested_capacity_keys,
    validate_prediction_support,
)


def _dated_keys(count=6):
    return pd.DataFrame(
        {
            "id": [f"2003-01-03:{index:02d}" for index in range(count)]
            + [f"2003-01-10:{index:02d}" for index in range(count)],
            "date": ["2003-01-03"] * count + ["2003-01-10"] * count,
        }
    )


def test_larger_capacity_sample_keeps_smaller_hash_sample_as_exact_prefix():
    keys = _dated_keys()
    small = select_nested_capacity_keys(keys, rows_per_date=2)
    large = select_nested_capacity_keys(keys, rows_per_date=4)

    validate_nested_capacity_keys(small, large, small_rows=2, large_rows=4)

    assert small.groupby("date").size().to_dict() == {
        "2003-01-03": 2,
        "2003-01-10": 2,
    }
    for _, group in large.groupby("date", sort=False):
        small_group = small.loc[small.date.eq(group.date.iloc[0])]
        assert small_group.id.tolist() == group.head(2).id.tolist()


def test_capacity_sample_rejects_any_date_below_requested_population():
    keys = _dated_keys()
    keys = keys.loc[~keys.date.eq("2003-01-10") | ~keys.id.str.endswith(":05")]

    with pytest.raises(ValueError, match="insufficient population"):
        select_nested_capacity_keys(keys, rows_per_date=6)


def test_sampling_metadata_alignment_preserves_order_and_checks_key_identity():
    universe = pd.DataFrame(
        {
            "id": ["2003-01-03:A", "2003-01-03:B", "2003-01-10:A"],
            "date": ["2003-01-03", "2003-01-03", "2003-01-10"],
            "era": [1, 1, 2],
            "numerai_ticker": ["A", "B", "A"],
            "target_jupiter_60": [0.25, 0.75, 0.5],
        }
    )
    sampled = pd.DataFrame(
        {
            "id": ["2003-01-10:A", "2003-01-03:B"],
            "date": ["2003-01-10", "2003-01-03"],
            "sampling_hash": ["hash-b", "hash-a"],
        }
    )

    aligned = _attach_sampling_metadata(universe, sampled)

    assert aligned.id.tolist() == sampled.id.tolist()
    assert aligned.era.tolist() == [2, 1]
    assert aligned.numerai_ticker.tolist() == ["A", "B"]
    assert aligned.target_jupiter_60.tolist() == [0.5, 0.75]
    assert aligned.sampling_hash.tolist() == ["hash-b", "hash-a"]

    changed_date = sampled.copy()
    changed_date.loc[0, "date"] = "2003-01-03"
    with pytest.raises(ValueError, match="date differs"):
        _attach_sampling_metadata(universe, changed_date)


def test_control_model_receipt_binds_model_and_frozen_training_recipe():
    record = {
        "status": "FITTED_CONSUMED_DIAGNOSTIC",
        "registration_sha256": "registration",
        "density": "weekly",
        "fold": 0,
        "actual_trees": 300,
        "feature_order_sha256": "features",
        "model_sha256": "model",
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
    }
    _validate_control_fit_receipt(
        record,
        model_sha256="model",
        registration_sha256="registration",
        fold=0,
        feature_order_sha256="features",
    )

    with pytest.raises(ValueError, match="control fit receipt"):
        _validate_control_fit_receipt(
            record,
            model_sha256="tampered-model",
            registration_sha256="registration",
            fold=0,
            feature_order_sha256="features",
        )


def test_nested_capacity_contract_rejects_changed_membership():
    keys = _dated_keys()
    small = select_nested_capacity_keys(keys, rows_per_date=2)
    large = select_nested_capacity_keys(keys, rows_per_date=4)
    large.loc[large.date.eq("2003-01-03"), "id"] = ["2003-01-03:04", "2003-01-03:03", "2003-01-03:02", "2003-01-03:01"]

    with pytest.raises(ValueError, match="nested prefix"):
        validate_nested_capacity_keys(small, large, small_rows=2, large_rows=4)


def test_prediction_support_requires_exact_ids_and_metadata():
    reference = pd.DataFrame(
        {
            "id": ["2019-01-04:A", "2019-01-04:B"],
            "date": ["2019-01-04", "2019-01-04"],
            "era": [836, 836],
            "cv_fold": [0, 0],
            "target_jupiter_60": [0.2, 0.8],
        }
    )
    candidate = reference.iloc[::-1].reset_index(drop=True)
    validate_prediction_support(reference, candidate)

    altered = candidate.copy()
    altered.loc[altered.id.eq("2019-01-04:A"), "target_jupiter_60"] = 0.3
    with pytest.raises(ValueError, match="target_jupiter_60"):
        validate_prediction_support(reference, altered)

    with pytest.raises(ValueError, match="exact validation IDs"):
        validate_prediction_support(reference, candidate.iloc[:1])


def test_capacity_contrast_reports_paired_primary_metric_and_fold_deltas():
    rows = []
    neutral = []
    for era in range(836, 862):
        fold = int(era >= 849)
        candidate_delta = -0.01 if fold == 0 else 0.03
        date = (pd.Timestamp("2003-01-03") + pd.Timedelta(weeks=era - 1)).strftime("%Y-%m-%d")
        for arm in ("weekly_2048", "weekly_2304"):
            shift = 0.0 if arm == "weekly_2048" else candidate_delta
            rows.append({"date": date, "era": era, "cv_fold": fold, "arm": arm,
                         "corr": 0.02 + (0.0 if arm == "weekly_2048" else shift),
                         "bmc": 0.001 + (0.0 if arm == "weekly_2048" else shift)})
            neutral.append({"date": date, "era": era, "cv_fold": fold, "arm": arm,
                            "neutral_corr": 0.02 + (0.0 if arm == "weekly_2048" else shift),
                            "neutral_bmc_proxy": 0.001 + (0.0 if arm == "weekly_2048" else shift)})

    summary = summarize_capacity_contrast(
        pd.DataFrame(rows),
        pd.DataFrame(neutral),
        bootstrap={"block_length": 3, "n_resamples": 100, "seed": 17, "confidence": 0.95},
    )

    assert summary["primary_metric"] == "neutral_bmc_proxy"
    assert summary["primary_delta"]["mean_delta"] == pytest.approx(0.01)
    assert summary["primary_delta"]["fold_deltas"] == pytest.approx({"0": -0.01, "1": 0.03})
    assert summary["primary_decision"] == "UNCONFIRMED"


def test_capacity_report_labels_public_benchmark_proxy_as_non_nmmc():
    report = _render_report(
        {
            "scores": {},
            "primary_contrast": {
                "mean_delta": 0.001,
                "interval": [-0.001, 0.002],
                "fold_deltas": {"0": -0.002, "1": 0.003},
                "year_deltas": {"2019": -0.001, "2020": 0.002},
            },
            "primary_decision": "UNCONFIRMED",
        }
    )

    assert "public-benchmark contribution proxy" in report
    assert "not official NMMC" in report
    assert "UNCONFIRMED" in report


def test_arm_score_summary_uses_corr_column_not_dataframe_method():
    raw = pd.DataFrame(
        [
            {"arm": "weekly_2048", "era": 836, "corr": 0.02, "bmc": 0.001},
            {"arm": "weekly_2304", "era": 836, "corr": 0.03, "bmc": 0.002},
        ]
    )
    neutral = pd.DataFrame(
        [
            {"arm": "weekly_2048", "neutral_bmc_proxy": 0.001},
            {"arm": "weekly_2304", "neutral_bmc_proxy": 0.002},
        ]
    )

    summary = _score_arm_summaries(raw, neutral)

    assert summary["weekly_2048"]["corr_mean"] == pytest.approx(0.02)
    assert summary["weekly_2304"]["corr_mean"] == pytest.approx(0.03)
