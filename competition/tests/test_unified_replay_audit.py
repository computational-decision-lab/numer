import numpy as np
import pandas as pd
import pytest

from competition.unified_replay_audit import (
    align_prediction_frames,
    paired_metric_contrast,
    summarize_per_era,
    validate_support,
)


def _frame(values=(0.1, 0.2, 0.3, 0.4)):
    return pd.DataFrame(
        {
            "id": [f"d{i}:T{i}" for i in range(len(values))],
            "date": ["d0", "d0", "d1", "d1"][: len(values)],
            "era": [1, 1, 2, 2][: len(values)],
            "target_jupiter_60": [0.0, 1.0, 0.25, 0.75][: len(values)],
            "prediction": list(values),
        }
    )


def test_validate_support_rejects_duplicate_or_missing_keys():
    frame = _frame()
    validate_support(frame, "candidate")

    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_support(duplicate, "candidate")

    missing = frame.drop(index=3)
    with pytest.raises(ValueError, match="missing"):
        align_prediction_frames({"a": frame, "b": missing})


def test_alignment_is_key_based_and_preserves_reference_order():
    reference = _frame()
    shuffled = reference.sample(frac=1.0, random_state=11).rename(columns={"prediction": "other"})
    aligned = align_prediction_frames({"reference": reference, "shuffled": shuffled})
    assert aligned.id.tolist() == reference.id.tolist()
    np.testing.assert_allclose(aligned.other, reference.prediction)
    assert aligned[["id", "date", "era"]].duplicated().sum() == 0


def test_per_era_summary_and_paired_bootstrap_are_deterministic():
    frame = _frame()
    frame["baseline"] = [0.2, 0.1, 0.3, 0.2]
    scores = summarize_per_era(frame, ["prediction", "baseline"])
    assert scores.index.tolist() == [1, 2]
    assert set(scores.columns) >= {"prediction_corr", "prediction_bmc", "baseline_corr", "baseline_bmc"}
    contrast = paired_metric_contrast(scores, "prediction_bmc", "baseline_bmc", block_length=1, n_resamples=200)
    assert contrast["n_eras"] == 2
    assert contrast == paired_metric_contrast(
        scores, "prediction_bmc", "baseline_bmc", block_length=1, n_resamples=200
    )
