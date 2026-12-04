import pytest

from competition.date_density_ablation import (
    DATE_STRIDES,
    _date_for_era,
    _validate_prediction_alignment,
    _validate_prediction_frame,
    build_era_schedule,
    select_training_keys,
    training_support_manifest,
    validate_density_contract,
)
import pandas as pd


def test_schedule_is_anchored_and_contains_only_declared_stride():
    assert build_era_schedule(1, 13, 4) == [1, 5, 9, 13]
    assert build_era_schedule(1, 13, 2) == [1, 3, 5, 7, 9, 11, 13]
    assert build_era_schedule(1, 5, 1) == [1, 2, 3, 4, 5]


def test_declared_density_contract_rejects_mixed_support():
    assert DATE_STRIDES == {"every_4_weeks": 4, "every_2_weeks": 2, "weekly": 1}
    validate_density_contract(
        {"every_4_weeks": [1, 5, 9], "every_2_weeks": [1, 3, 5, 7, 9], "weekly": [1, 2, 3, 4, 5, 6, 7, 8, 9]},
        train_end=9,
    )
    with pytest.raises(ValueError, match="anchored"):
        validate_density_contract(
            {"every_4_weeks": [2, 6], "every_2_weeks": [1, 3, 5, 7, 9], "weekly": list(range(1, 10))},
            train_end=9,
        )


def test_schedule_rejects_invalid_stride_and_bounds():
    with pytest.raises(ValueError):
        build_era_schedule(1, 10, 3)
    with pytest.raises(ValueError):
        build_era_schedule(2, 10, 4)
    with pytest.raises(ValueError):
        build_era_schedule(1, 0, 1)


def test_stock_sample_is_hash_stable_under_source_row_reordering():
    universe = pd.DataFrame(
        {
            "id": ["d1:C", "d1:A", "d1:B", "d2:B", "d2:C", "d2:A"],
            "date": ["2003-01-03"] * 3 + ["2003-01-10"] * 3,
            "era": [1] * 3 + [2] * 3,
            "numerai_ticker": ["C", "A", "B", "B", "C", "A"],
            "target_jupiter_60": [0.3, 0.1, 0.2, 0.2, 0.3, 0.1],
        }
    )
    forward = select_training_keys(universe, rows_per_date=2)
    reversed_rows = select_training_keys(universe.iloc[::-1], rows_per_date=2)
    assert forward.id.tolist() == reversed_rows.id.tolist()
    assert forward.groupby("era").size().to_dict() == {1: 2, 2: 2}
    sampled_ids = set(forward.id)
    assert forward.set_index("id").target_jupiter_60.sort_index().to_dict() == {
        key: value
        for key, value in zip(universe.loc[universe.id.isin(sampled_ids), "id"],
                              universe.loc[universe.id.isin(sampled_ids), "target_jupiter_60"])
    }


def test_stock_sample_rejects_dates_below_required_population():
    universe = pd.DataFrame(
        {"id": ["d1:A"], "date": ["2003-01-03"], "era": [1],
         "numerai_ticker": ["A"], "target_jupiter_60": [0.5]}
    )
    with pytest.raises(ValueError, match="population"):
        select_training_keys(universe, rows_per_date=2)


def test_training_support_manifest_records_canonical_ids_for_exact_date_grid():
    keys = pd.DataFrame(
        {
            "id": [f"era{era}:{ticker}" for era in range(1, 5) for ticker in ("B", "A")],
            "era": [era for era in range(1, 5) for _ in range(2)],
        }
    )
    weekly = training_support_manifest(keys, [1, 2, 3, 4], rows_per_date=2)
    every_2_weeks = training_support_manifest(keys.loc[keys.era.isin([1, 3])], [1, 3], rows_per_date=2)
    reordered = training_support_manifest(keys.sample(frac=1, random_state=4), [1, 2, 3, 4], rows_per_date=2)

    assert weekly == reordered
    assert weekly["rows"] == 8
    assert weekly["dates"] == 4
    assert every_2_weeks["rows"] == 4
    assert weekly["ordered_ids_sha256"] != every_2_weeks["ordered_ids_sha256"]


@pytest.mark.parametrize(
    "keys, eras, message",
    [
        (pd.DataFrame({"id": ["1:A", "1:A"], "era": [1, 1]}), [1], "unique"),
        (pd.DataFrame({"id": ["1:A", "1:B", "1:C"], "era": [1, 1, 1]}), [1], "rows per era"),
        (pd.DataFrame({"id": ["1:A", "1:B"], "era": [1, 1]}), [1, 2], "era support"),
    ],
)
def test_training_support_manifest_rejects_support_mismatches(keys, eras, message):
    with pytest.raises(ValueError, match=message):
        training_support_manifest(keys, eras, rows_per_date=2)


def _one_era_registration():
    return {
        "validation_support": {
            "first_era": 836,
            "last_era": 836,
            "rows": 2,
            "rows_by_era": {"836": 2},
        },
        "folds": [{"fold": 0, "validation_start": 836, "validation_end": 836}],
    }


def _one_era_predictions():
    date = _date_for_era(836)
    return pd.DataFrame(
        {
            "id": [f"{date}:A", f"{date}:B"],
            "date": [date, date],
            "era": [836, 836],
            "numerai_ticker": ["A", "B"],
            "cv_fold": [0, 0],
            "target_jupiter_60": [0.2, 0.8],
            "prediction": [0.3, 0.7],
        }
    )


def test_prediction_frame_requires_exact_registered_rows_and_keys():
    registration = _one_era_registration()
    frame = _one_era_predictions()
    _validate_prediction_frame(frame, registration, expected_eras={836})

    wrong_key = frame.copy()
    wrong_key.loc[0, "id"] = "2003-01-03:A"
    with pytest.raises(ValueError, match="IDs do not match"):
        _validate_prediction_frame(wrong_key, registration, expected_eras={836})

    wrong_fold = frame.assign(cv_fold=1)
    with pytest.raises(ValueError, match="fold labels"):
        _validate_prediction_frame(wrong_fold, registration, expected_eras={836})

    missing_row = frame.iloc[:1]
    with pytest.raises(ValueError, match="exact registered"):
        _validate_prediction_frame(missing_row, registration, expected_eras={836})


def test_prediction_alignment_requires_identical_targets_by_id():
    reference = _one_era_predictions()
    candidate = reference.iloc[::-1].reset_index(drop=True)
    _validate_prediction_alignment(reference, candidate)

    candidate.loc[candidate.id.eq(reference.id.iloc[0]), "target_jupiter_60"] = 0.25
    with pytest.raises(ValueError, match="metadata differs by ID: target_jupiter_60"):
        _validate_prediction_alignment(reference, candidate)
