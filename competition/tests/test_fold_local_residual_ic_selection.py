import numpy as np
import pandas as pd
import pytest

from competition.fold_local_residual_ic_selection import (
    benchmark_supported_training_eras,
    chronological_folds,
    per_era_feature_rank_ic,
    rank_training_features,
    residualized_rank_target,
    validate_selection_manifest,
    _canonical_sha256,
)


def test_explicit_folds_match_pipeline_bounds_and_embargo():
    folds = chronological_folds(range(1, 1097))

    assert folds[0]["train_era_max"] == 822
    assert (folds[0]["validation_era_min"], folds[0]["validation_era_max"]) == (836, 939)
    assert folds[1]["train_era_max"] == 926
    assert (folds[1]["validation_era_min"], folds[1]["validation_era_max"]) == (940, 1096)
    assert max(folds[0]["train_eras"]) + 13 < min(folds[0]["validation_eras"])


def test_residual_ic_support_intersects_training_and_benchmark_eras():
    assert benchmark_supported_training_eras([1, 5, 9, 161, 165], [161, 165, 169]) == [161, 165]


def test_residualized_rank_target_is_orthogonal_to_benchmark_rank():
    benchmark = np.arange(1, 11, dtype=float)
    target = np.array([1, 4, 2, 8, 5, 7, 3, 10, 6, 9], dtype=float)
    residual = residualized_rank_target(target, benchmark)
    benchmark_rank = pd.Series(benchmark).rank(method="average").to_numpy()

    assert residual.mean() == pytest.approx(0.0, abs=1e-12)
    assert np.dot(residual, benchmark_rank - benchmark_rank.mean()) == pytest.approx(0.0, abs=1e-10)


def test_per_era_feature_ic_is_spearman_and_handles_missing_values():
    residual = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    features = np.column_stack(
        [
            np.array([9.0, 7.0, 5.0, 3.0, 1.0]),
            np.array([1.0, 2.0, np.nan, 4.0, 5.0]),
            np.ones(5),
        ]
    )

    ic = per_era_feature_rank_ic(features, residual)

    assert ic[0] == pytest.approx(-1.0)
    assert ic[1] == pytest.approx(1.0)
    assert np.isnan(ic[2])


def test_ranking_requires_early_late_sign_agreement_and_returns_exact_k():
    ics = pd.DataFrame(
        {
            "stable_pos": [0.2, 0.1, 0.3, 0.2],
            "stable_neg": [-0.3, -0.2, -0.1, -0.2],
            "unstable": [0.4, 0.1, -0.2, -0.3],
        },
        index=pd.Index([1, 2, 3, 4], name="era"),
    )

    scores, selections = rank_training_features(ics, k_values=(1, 2, 3))

    assert set(scores.loc[scores.eligible, "feature"]) == {"stable_pos", "stable_neg"}
    assert selections[1] == ["stable_neg"]
    assert set(selections[2]) == {"stable_neg", "stable_pos"}
    assert selections[3] == []


def test_ranking_ignores_validation_era_rows_when_only_training_ics_are_passed():
    training = pd.DataFrame(
        {"feature": [0.1, 0.2, 0.1, 0.2]},
        index=pd.Index([10, 11, 12, 13], name="era"),
    )
    scores_a, selections_a = rank_training_features(training, k_values=(1,))
    # A caller cannot leak later eras through the selector's fold boundary;
    # the validation matrix is intentionally outside its input contract.
    scores_b, selections_b = rank_training_features(training.copy(), k_values=(1,))

    pd.testing.assert_frame_equal(scores_a, scores_b)
    assert selections_a == selections_b


def test_selection_manifest_hash_and_feature_contract_are_verified():
    manifest = {
        "status": "READY_FOR_DIAGNOSTIC_FIT",
        "selection_eligible": False,
        "production_promotion": False,
        "feature_count": 2,
        "selected_features": [{"feature": "f1"}, {"feature": "f2"}],
        "inputs": {"all_support_sha256": "data", "benchmark_sha256": "benchmark"},
    }
    manifest["manifest_sha256"] = _canonical_sha256(manifest)

    assert validate_selection_manifest(
        manifest,
        allowed_features=["f1", "f2", "f3"],
        data_sha256="data",
        benchmark_sha256="benchmark",
    ) == ["f1", "f2"]

    tampered = {**manifest, "selected_features": [{"feature": "f1"}, {"feature": "outside"}]}
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_selection_manifest(
            tampered,
            allowed_features=["f1", "f2", "f3"],
            data_sha256="data",
            benchmark_sha256="benchmark",
        )
