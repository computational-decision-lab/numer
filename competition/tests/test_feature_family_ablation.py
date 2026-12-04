import json
from pathlib import Path

import pandas as pd
import pytest

from competition.feature_family_ablation import feature_group, _same_support


def test_feature_group_resolves_signals_and_non_medium():
    payload = json.loads(Path("example-scripts/numerai/v6.0/features.json").read_text())
    all_features = list(payload["feature_sets"]["all"])

    signals = feature_group("signals", all_features, payload)
    non_medium = feature_group("non_medium", all_features, payload)

    assert "feature_momentum_52w_factor" in signals
    assert "feature_country" in signals
    assert "feature_country" not in non_medium
    assert set(non_medium).isdisjoint(payload["feature_sets"]["medium"])


def test_same_support_rejects_target_or_key_mismatch():
    baseline = pd.DataFrame(
        {"id": ["a", "b"], "era": [1, 1], "target_jupiter_60": [0.1, 0.9], "prediction": [0.2, 0.8]}
    )
    candidate = baseline.copy()
    candidate.loc[1, "target_jupiter_60"] = 0.8

    with pytest.raises(ValueError, match="support/target differ"):
        _same_support(candidate, baseline)
