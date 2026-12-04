"""Current Numerai neutralized-score formulas for offline research diagnostics.

These functions implement the formulas in numerai-tools scoring.py upstream
(neutral_correlation and neutral_contribution), which are absent from the
installed 0.4.3 package. They deliberately label benchmark contribution as a
proxy: the official MMC requires the actual Meta Model prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numerai_tools.scoring import (
    gaussian,
    neutralize,
    orthogonalize,
    pearson_correlation,
    tie_kept_rank,
)


SCORING_SOURCE = "numerai-tools upstream scoring.py: neutral_correlation / neutral_contribution"
SCORING_FORMULA = "rank -> gaussianize -> neutralize; target centered; no power transform or residual variance normalization"


def _validate_group(predictions: pd.DataFrame, target: pd.Series, neutralizers: pd.DataFrame) -> None:
    if not predictions.index.is_unique or not target.index.is_unique or not neutralizers.index.is_unique:
        raise ValueError("prediction, target, and neutralizer indices must be unique")
    if not predictions.index.equals(target.index) or not predictions.index.equals(neutralizers.index):
        raise ValueError("prediction, target, and neutralizer indices must be exactly aligned")
    if predictions.empty:
        raise ValueError("era support is empty")
    if not np.isfinite(predictions.to_numpy(dtype=float)).all():
        raise ValueError("predictions contain nonfinite values")
    if not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError("target contains nonfinite values")
    if not np.isfinite(neutralizers.to_numpy(dtype=float)).all():
        raise ValueError("neutralizers contain nonfinite values")
    if not target.between(0, 1).all():
        raise ValueError("target must be finalized and in [0, 1]")


def neutral_corr(predictions: pd.DataFrame, target: pd.Series, neutralizers: pd.DataFrame) -> pd.Series:
    """Calculate current neutral_corr for already aligned single-era inputs."""
    _validate_group(predictions, target, neutralizers)
    centered_target = target - target.mean()
    ranked_gaussian = gaussian(tie_kept_rank(predictions))
    residual = neutralize(ranked_gaussian, neutralizers)
    return residual.apply(lambda column: pearson_correlation(centered_target, column))


def neutral_contribution_proxy(
    predictions: pd.DataFrame,
    benchmark: pd.Series,
    target: pd.Series,
    neutralizers: pd.DataFrame,
) -> pd.Series:
    """Calculate neutralized contribution versus a supplied benchmark.

    This uses the neutral_contribution construction with the supplied public
    benchmark in place of the Meta Model. The result is not official NMMC.
    """
    benchmark_frame = benchmark.to_frame(name=benchmark.name or "benchmark")
    _validate_group(predictions, target, neutralizers)
    if not benchmark.index.is_unique or not predictions.index.equals(benchmark.index):
        raise ValueError("benchmark indices must exactly match prediction indices")
    if not np.isfinite(benchmark.to_numpy(dtype=float)).all():
        raise ValueError("benchmark contains nonfinite values")

    p = neutralize(gaussian(tie_kept_rank(predictions)), neutralizers).to_numpy()
    m = neutralize(gaussian(tie_kept_rank(benchmark_frame)), neutralizers).iloc[:, 0].to_numpy()
    residual_predictions = orthogonalize(p, m)

    centered_target = target * 4.0 - (target * 4.0).mean()
    contribution = centered_target.to_numpy() @ residual_predictions / len(target)
    return pd.Series(contribution, index=predictions.columns, dtype=float)


def score_era(
    predictions: pd.DataFrame,
    target: pd.Series,
    neutralizers: pd.DataFrame,
    benchmark: pd.Series,
) -> dict[str, dict[str, float]]:
    """Return neutral_corr and benchmark-neutralized contribution per column."""
    nc = neutral_corr(predictions, target, neutralizers)
    nbmc = neutral_contribution_proxy(predictions, benchmark, target, neutralizers)
    return {
        column: {"neutral_corr": float(nc[column]), "neutral_bmc_proxy": float(nbmc[column])}
        for column in predictions.columns
    }
