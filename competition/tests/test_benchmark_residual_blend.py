import numpy as np
import pandas as pd
import pytest
from numerai_tools.scoring import gaussian, tie_kept_rank

from competition.benchmark_residual_blend import (
    PRIMARY_WEIGHT,
    RAW,
    RESIDUAL,
    WEIGHTS,
    blend_name,
    materialize_blends,
    normalized_components,
    validate_prediction_support,
)


def _frame():
    return pd.DataFrame({
        "id": ["a", "b", "c", "d", "e", "f"],
        "date": ["2020-01-03"] * 3 + ["2020-01-10"] * 3,
        "era": [1, 1, 1, 2, 2, 2],
        "target_jupiter_60": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "cv_fold": [0] * 6,
        RAW: [0.1, 0.2, 0.2, 0.9, 0.4, 0.1],
        RESIDUAL: [0.3, 0.1, 0.2, 0.2, 0.7, 0.4],
    })


def test_normalized_components_are_rank_gaussian_within_each_era():
    frame = _frame().set_index("id")
    actual = normalized_components(frame)
    expected = gaussian(tie_kept_rank(frame.loc[frame.era.eq(1), [RAW, RESIDUAL]]))
    np.testing.assert_allclose(actual.loc[["a", "b", "c"], [RAW, RESIDUAL]], expected)
    assert not np.allclose(actual.loc[["a", "b", "c"], RAW], actual.loc[["d", "e", "f"], RAW])


def test_materialize_blends_rejects_duplicate_weights_and_preserves_grid():
    frame = _frame().set_index("id")
    result = materialize_blends(frame)
    assert [blend_name(weight) for weight in WEIGHTS] == [column for column in result.columns if column.startswith("blend_")]
    with pytest.raises(ValueError, match="unique"):
        materialize_blends(frame, [0.1, 0.1])
    assert blend_name(PRIMARY_WEIGHT) in result


def test_support_validation_rejects_metadata_change():
    frame = _frame()
    validate_prediction_support(frame, frame.copy())
    changed = frame.copy()
    changed.loc[0, "era"] = 99
    with pytest.raises(ValueError, match="supports differ"):
        validate_prediction_support(frame, changed)


def test_normalized_components_reject_nonfinite_values():
    frame = _frame().set_index("id")
    frame.loc["a", RAW] = np.nan
    with pytest.raises(ValueError, match="finite"):
        normalized_components(frame)
