import numpy as np
import pandas as pd
import pytest

from competition.adaptive_alpha_research import (
    causal_state_buckets,
    run_adaptive_diagnostic,
)


def _state(values):
    return pd.DataFrame({
        "date": pd.date_range("2020-01-03", periods=len(values), freq="7D", tz="UTC"),
        "market_feature_dispersion": values,
    })


def _predictions(n_dates=8):
    dates = pd.date_range("2020-01-03", periods=n_dates, freq="7D", tz="UTC")
    rows = []
    for date_index, date in enumerate(dates):
        for ticker_index in range(4):
            target = float((ticker_index + date_index % 2) / 6)
            rows.append({
                "date": date,
                "numerai_ticker": f"T{ticker_index}",
                "target": target,
                "prediction": target + 0.02 * (ticker_index % 2),
            })
    return pd.DataFrame(rows)


def test_state_buckets_use_only_prior_history():
    state = _state([0.0, 1.0, 2.0, 3.0, 4.0])
    first = causal_state_buckets(state, "market_feature_dispersion", min_history=2)
    changed = state.copy()
    changed.loc[changed.index[-1], "market_feature_dispersion"] = 100.0
    second = causal_state_buckets(changed, "market_feature_dispersion", min_history=2)
    assert first.loc[:3, "state_bucket"].tolist() == second.loc[:3, "state_bucket"].tolist()
    assert first.loc[:1, "state_bucket"].tolist() == ["warmup", "warmup"]
    assert set(first.loc[2:, "state_bucket"]) <= {"low", "mid", "high"}


def test_state_missing_is_explicit_and_duplicate_dates_rejected():
    state = _state([0.0, np.nan, 1.0])
    result = causal_state_buckets(state, "market_feature_dispersion", min_history=1)
    assert result.loc[1, "state_bucket"] == "missing"
    duplicate = pd.concat([state, state.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="one row per date"):
        causal_state_buckets(duplicate, "market_feature_dispersion")


def test_adaptive_diagnostic_is_research_only_and_reports_buckets():
    candidate = _predictions()
    baseline = candidate.assign(prediction=candidate["prediction"] * 0.5)
    state = _state(np.linspace(0.0, 1.0, 8))
    result = run_adaptive_diagnostic(
        candidate,
        baseline,
        state,
        candidate_id="candidate_1",
        state_column="market_feature_dispersion",
        min_history=2,
        prior_strength=2,
    )
    assert result["decision"]["status"] == "RESEARCH"
    assert result["decision"]["dynamic_weight_update_performed"] is False
    assert result["official_scores"]["nmmc"] == "unavailable"
    assert result["state_buckets"]
    assert result["selection_status"] == "consumed_development_diagnostic_only"


def test_adaptive_diagnostic_rejects_support_mismatch():
    candidate = _predictions()
    baseline = candidate.assign(prediction=candidate["prediction"])
    baseline.loc[0, "numerai_ticker"] = "MISSING"
    with pytest.raises(ValueError, match="identical date/ticker support"):
        run_adaptive_diagnostic(
            candidate,
            baseline,
            _state(np.linspace(0.0, 1.0, 8)),
            candidate_id="candidate_1",
            state_column="market_feature_dispersion",
            min_history=2,
        )
