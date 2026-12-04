"""Regularized linear control with train-fold-only preprocessing."""
from __future__ import annotations

import time

import numpy as np


class RidgeControl:
    """Median-impute and standardize numeric features before Ridge regression."""

    def __init__(self, feature_cols: list[str] | None = None, alpha: float = 1000.0):
        try:
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import Ridge
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:  # pragma: no cover - dependency is in research env
            raise ImportError(
                "scikit-learn is required for RidgeControl. Install scikit-learn in the research environment."
            ) from exc

        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Ridge alpha must be a finite non-negative number")
        self.feature_cols = (
            [column for column in feature_cols if column != "feature_country"]
            if feature_cols is not None else None
        )
        if self.feature_cols is not None and not self.feature_cols:
            raise ValueError("RidgeControl requires at least one numeric feature")
        self.alpha = float(alpha)
        self.model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=self.alpha, fit_intercept=True, solver="cholesky"),
        )

    def _matrix(self, X) -> np.ndarray:
        if hasattr(X, "columns"):
            columns = self.feature_cols or list(X.columns)
            missing = [column for column in columns if column not in X.columns]
            if missing:
                raise ValueError(f"Missing RidgeControl features: {missing[:5]}")
            X = X[columns].to_numpy(dtype=np.float32, na_value=np.nan)
        else:
            X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError("RidgeControl expects a nonempty two-dimensional feature matrix")
        if np.isinf(X).any():
            raise ValueError("RidgeControl features may contain NaN but not infinity")
        return X

    def fit(self, X, y, sample_weight=None):
        matrix = self._matrix(X)
        target = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(matrix) != len(target) or len(target) < 2 or not np.isfinite(target).all():
            raise ValueError("RidgeControl requires aligned finite features and targets")
        started = time.perf_counter()
        fit_params = {} if sample_weight is None else {"ridge__sample_weight": sample_weight}
        self.model.fit(matrix, target, **fit_params)
        self.n_features_in_ = matrix.shape[1]
        self.fit_seconds_ = time.perf_counter() - started
        return self

    def predict(self, X):
        matrix = self._matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError("RidgeControl feature count differs from training")
        return self.model.predict(matrix)
