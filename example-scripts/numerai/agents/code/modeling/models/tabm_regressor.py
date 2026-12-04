"""Registered TabM-style candidate backed by the local Torch tabular wrapper."""
from __future__ import annotations

from .torch_tabular_regressor import TorchTabularRegressor


class TabMRegressor(TorchTabularRegressor):
    """Parameter-efficient shared-trunk multi-head tabular ensemble.

    The class deliberately reuses the tested preprocessing, deterministic
    training loop and serialization surface of ``TorchTabularRegressor``.
    ``ensemble_size`` controls the number of private heads and must be at
    least two.
    """

    def __init__(self, feature_cols=None, ensemble_size=8, **params):
        super().__init__(
            feature_cols=feature_cols,
            architecture="tabm",
            ensemble_size=ensemble_size,
            **params,
        )
