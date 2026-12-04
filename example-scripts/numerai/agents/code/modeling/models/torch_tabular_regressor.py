"""Small, deterministic CPU neural networks for numeric tabular data."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(width * 2, width), nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.layers(x)


class GatedBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.value = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = self.norm(x)
        return x + self.dropout(torch.nn.functional.silu(self.value(z)) * torch.sigmoid(self.gate(z)))


class CrossNetwork(nn.Module):
    def __init__(self, features, width, depth, dropout):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.zeros(features)) for _ in range(depth)])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(features)) for _ in range(depth)])
        self.deep = nn.Sequential(nn.Linear(features, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, width), nn.ReLU())
        self.head = nn.Linear(features + width, 1)

    def forward(self, x):
        cross = x
        for weight, bias in zip(self.weights, self.biases):
            cross = x * (cross @ weight).unsqueeze(1) + bias + cross
        return self.head(torch.cat([cross, self.deep(x)], dim=1))


class TabMNetwork(nn.Module):
    """Small shared-trunk, multi-head ensemble for tabular regression.

    This is a local, dependency-free TabM-style candidate rather than a claim
    that it reproduces an external reference implementation byte-for-byte.
    The trunk is shared by all heads and each head has a lightweight private
    projection and output layer.  Averaging heads at inference provides a
    parameter-efficient ensemble while retaining a single fit/predict API.
    """

    def __init__(self, features, width, depth, dropout, ensemble_size):
        super().__init__()
        if ensemble_size < 2:
            raise ValueError("TabM ensemble_size must be at least 2")
        shared = []
        previous = features
        for _ in range(depth):
            shared.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(dropout)])
            previous = width
        self.shared = nn.Sequential(*shared)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, width),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(width, 1),
                )
                for _ in range(ensemble_size)
            ]
        )

    def forward(self, x):
        shared = self.shared(x)
        outputs = torch.stack([head(shared) for head in self.heads], dim=1)
        return outputs.mean(dim=1)


def make_network(features, architecture, width, depth, dropout, ensemble_size=1):
    if architecture == "linear":
        return nn.Linear(features, 1)
    if architecture == "mlp":
        layers = []
        previous = features
        for _ in range(depth):
            layers.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(dropout)])
            previous = width
        return nn.Sequential(*layers, nn.Linear(previous, 1))
    if architecture in {"resnet", "gated"}:
        block = ResidualBlock if architecture == "resnet" else GatedBlock
        return nn.Sequential(
            nn.Linear(features, width), *[block(width, dropout) for _ in range(depth)],
            nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, 1),
        )
    if architecture == "cross":
        return CrossNetwork(features, width, depth, dropout)
    if architecture == "tabm":
        return TabMNetwork(features, width, depth, dropout, ensemble_size)
    raise ValueError(f"Unknown architecture: {architecture}")


class TorchTabularRegressor:
    def __init__(
        self, feature_cols=None, architecture="mlp", width=128, depth=2,
        dropout=0.1, input_dropout=0.0, learning_rate=0.001, weight_decay=0.01,
        epochs=8, batch_size=2048, random_state=1337, n_threads=4,
        ensemble_size=1,
    ):
        self.feature_cols = feature_cols
        self.architecture = architecture
        self.width = int(width)
        self.depth = int(depth)
        self.dropout = float(dropout)
        self.input_dropout = float(input_dropout)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.random_state = int(random_state)
        self.n_threads = int(n_threads)
        self.ensemble_size = int(ensemble_size)
        if self.epochs < 1 or self.batch_size < 1 or not 0 <= self.input_dropout < 1:
            raise ValueError("epochs/batch_size must be positive; input_dropout must be in [0,1)")
        if self.architecture == "tabm" and self.ensemble_size < 2:
            raise ValueError("TabM requires ensemble_size >= 2")

    def _array(self, X, fit=False):
        categorical_arrays = []
        if hasattr(X, "columns"):
            if self.feature_cols is None:
                raise ValueError("Explicit feature_cols are required for DataFrames to exclude labels and metadata")
            X = X[self.feature_cols]
            if fit:
                from pandas.api.types import is_numeric_dtype
                self.numeric_features_ = [name for name in self.feature_cols if is_numeric_dtype(X[name])]
                self.categorical_features_ = {
                    name: sorted(X[name].dropna().astype(str).unique().tolist())
                    for name in self.feature_cols if name not in self.numeric_features_
                }
            for name, categories in self.categorical_features_.items():
                mapping = {value: i + 1 for i, value in enumerate(categories)}
                indices = X[name].astype("string").map(mapping).fillna(0).to_numpy(dtype=np.int64)
                categorical_arrays.append(np.eye(len(categories) + 1, dtype=np.float32)[indices])
            X = X[self.numeric_features_]
        array = np.asarray(X, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError("Expected a two-dimensional feature matrix")
        # Numerai integer features are 0..4; midpoint imputation is fixed and
        # uses no validation statistics. Negative missing sentinels map to 2.
        array = np.where(np.isfinite(array) & (array >= 0), array, 2.0)
        array = (array - 2.0) / 2.0
        if categorical_arrays:
            array = np.concatenate([array, *categorical_arrays], axis=1)
        return np.ascontiguousarray(array, dtype=np.float32)

    def fit(self, X, y, sample_weight=None):
        started = time.perf_counter()
        torch.set_num_threads(self.n_threads)
        torch.manual_seed(self.random_state)
        torch.use_deterministic_algorithms(True)
        features = self._array(X, fit=True)
        target = np.asarray(y, dtype=np.float32).reshape(-1)
        if len(features) != len(target) or len(target) < 2 or not np.isfinite(target).all():
            raise ValueError("Training requires aligned features and finite targets")
        self.n_features_in_ = features.shape[1]
        self.model_ = make_network(
            self.n_features_in_, self.architecture, self.width, self.depth,
            self.dropout, self.ensemble_size,
        )
        self.parameter_count_ = sum(p.numel() for p in self.model_.parameters())
        x_tensor = torch.from_numpy(features)
        # Fixed scale for the standard five-level Numerai target distribution.
        y_tensor = torch.from_numpy((target - 0.5) / np.sqrt(0.05)).reshape(-1, 1)
        weights = None if sample_weight is None else torch.as_tensor(np.asarray(sample_weight), dtype=torch.float32).reshape(-1, 1)
        if weights is not None and (len(weights) != len(target) or not torch.isfinite(weights).all() or torch.any(weights < 0) or weights.sum() <= 0):
            raise ValueError("Invalid sample weights")
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        generator = torch.Generator().manual_seed(self.random_state)
        self.loss_history_ = []
        self.model_.train()
        for epoch in range(self.epochs):
            permutation = torch.randperm(len(target), generator=generator)
            total_loss = 0.0
            for indices in permutation.split(self.batch_size):
                batch_x = x_tensor[indices]
                if self.input_dropout:
                    batch_x = torch.nn.functional.dropout(batch_x, p=self.input_dropout, training=True)
                optimizer.zero_grad(set_to_none=True)
                errors = (self.model_(batch_x) - y_tensor[indices]).square()
                loss = errors.mean() if weights is None else (errors * weights[indices]).mean() / weights.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.detach()) * len(indices)
            self.loss_history_.append(total_loss / len(target))
        self.model_.eval()
        self.fit_seconds_ = time.perf_counter() - started
        print(f"  {self.architecture}: params={self.parameter_count_:,}, rows={len(target):,}, epochs={self.epochs}, loss={self.loss_history_[-1]:.6f}, fit={self.fit_seconds_:.1f}s", flush=True)
        return self

    def predict(self, X):
        if not hasattr(self, "model_"):
            raise RuntimeError("Call fit before predict")
        features = self._array(X)
        if features.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from training")
        self.model_.eval()
        with torch.inference_mode():
            chunks = [self.model_(batch).numpy().reshape(-1) for batch in torch.from_numpy(features).split(self.batch_size)]
        return (np.concatenate(chunks) * np.sqrt(0.05) + 0.5).astype(np.float32) if chunks else np.empty(0, dtype=np.float32)
