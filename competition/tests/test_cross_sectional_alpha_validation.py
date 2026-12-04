import numpy as np
import pandas as pd
import pytest

from competition.cross_sectional_alpha_validation import cross_sectional_rank_frame


def test_rank_is_computed_within_each_era_and_average_ties():
    frame = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e", "f"],
            "era": [1, 1, 1, 2, 2, 2],
            "feature_a": [0, 2, 2, 0, 0, 4],
            "feature_b": [4, 2, 0, 4, 2, 0],
        }
    )

    result = cross_sectional_rank_frame(frame, ["feature_a", "feature_b"])

    # Era 1 feature_a values are [0, 2, 2], so the tied 2s share rank 5/6.
    assert result["feature_a__cross_rank"].tolist() == pytest.approx(
        [1 / 3, 5 / 6, 5 / 6, 1 / 2, 1 / 2, 1.0]
    )
    # The second era is ranked independently of the first era.
    assert result["feature_b__cross_rank"].tolist() == pytest.approx(
        [1.0, 2 / 3, 1 / 3, 1.0, 2 / 3, 1 / 3]
    )
    assert result[["id", "era"]].equals(frame[["id", "era"]])


def test_future_era_changes_do_not_change_prior_rank_values():
    base = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "era": [1, 1, 1],
            "feature_a": [0.0, 1.0, 2.0],
        }
    )
    extended = pd.concat(
        [
            base,
            pd.DataFrame(
                {
                    "id": ["d", "e"],
                    "era": [2, 2],
                    "feature_a": [100.0, -100.0],
                }
            ),
        ],
        ignore_index=True,
    )

    before = cross_sectional_rank_frame(base, ["feature_a"])
    after = cross_sectional_rank_frame(extended, ["feature_a"]).iloc[: len(base)]
    np.testing.assert_allclose(
        before["feature_a__cross_rank"].to_numpy(),
        after["feature_a__cross_rank"].to_numpy(),
    )


def test_duplicate_id_era_key_is_rejected():
    frame = pd.DataFrame(
        {
            "id": ["a", "a"],
            "era": [1, 1],
            "feature_a": [0, 1],
        }
    )

    with pytest.raises(ValueError, match="duplicate id/era"):
        cross_sectional_rank_frame(frame, ["feature_a"])


def test_missing_feature_is_rejected():
    frame = pd.DataFrame({"id": ["a"], "era": [1], "feature_a": [0]})

    with pytest.raises(ValueError, match="missing"):
        cross_sectional_rank_frame(frame, ["feature_a", "feature_missing"])
