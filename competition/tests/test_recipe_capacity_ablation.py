from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from competition.recipe_capacity_ablation import LOW_PARAMS, _load_benchmark


def test_uploaded_capacity_recipe_is_explicit_and_research_separate():
    assert LOW_PARAMS["n_estimators"] == 120
    assert LOW_PARAMS["num_leaves"] == 15
    assert LOW_PARAMS["max_depth"] == 5
    assert LOW_PARAMS["max_bin"] == 63
    assert LOW_PARAMS["random_state"] == 20261104


def test_benchmark_alignment_preserves_requested_id_order():
    ids = pd.read_parquet(
        Path("local_research/production_recipe_validation_20261112/frozen/benchmark.parquet"),
        columns=["id"],
    )["id"].astype(str)
    requested = ids.iloc[[3, 0, 5]].reset_index(drop=True)
    result = _load_benchmark(requested)
    assert result["id"].tolist() == requested.tolist()


def test_benchmark_alignment_rejects_unknown_id():
    with pytest.raises(KeyError):
        _load_benchmark(pd.Series(["missing-id"], dtype="string"))
