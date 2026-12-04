from __future__ import annotations

import numpy as np

from competition.historical_alpha_validation import (
    centered_block_bootstrap_pvalue,
    config_for,
    experiment_paths,
    holm_adjust,
    result_stem,
)


def test_holm_adjustment_is_monotone_and_preserves_input_order():
    assert holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_centered_block_bootstrap_detects_nonzero_constant_delta_deterministically():
    values = np.full(40, 0.2)
    first = centered_block_bootstrap_pvalue(values, block_length=5, seed=9, n_resamples=999)
    second = centered_block_bootstrap_pvalue(values, block_length=5, seed=9, n_resamples=999)
    assert first == second
    assert first == 0.001


def test_ridge_config_matches_the_frozen_support_and_uses_a_separate_result_name():
    config = config_for("ridge_B_hist_rank", ["feature_a", "feature_a__hist_rank_52w"])
    assert config["model"]["type"] == "RidgeControl"
    assert config["model"]["params"] == {"alpha": 1000.0}
    assert config["data"]["feature_set"] == "B_hist_rank"
    assert config["training"]["sample_seed"] == 20261104
    assert config["training"]["cv"]["embargo"] == 13
    assert config["output"]["results_name"] == "ridge_B_hist_rank"


def test_model_family_result_stems_do_not_alias_to_the_baseline():
    assert result_stem("LightGBM", "E_staleness") == "E_staleness"
    assert result_stem("Ridge", "E_staleness") == "ridge_E_staleness"


def test_experiment_paths_keep_override_isolated_from_archived_default(tmp_path):
    output_dir, dataset = experiment_paths(tmp_path / "reproduction")
    assert output_dir == (tmp_path / "reproduction").resolve()
    assert dataset == output_dir / "historical_alpha_scale.parquet"
