import numpy as np
import pandas as pd
import pytest

from competition.multi_horizon_trend_runner import slope_features_for_block


def _fixture():
    dates = pd.date_range("2020-01-03", periods=18, freq="7D", tz="UTC")
    rows = []
    for ticker, offset in (("AAA US", 0.0), ("BBB US", 2.0)):
        for index, date in enumerate(dates):
            value = offset + 0.2 * index + 0.03 * (index % 4)
            if ticker == "BBB US" and index in {5, 11}:
                value = np.nan
            rows.append({"numerai_ticker": ticker, "date": date, "f": value, "g": 4.0 - value})
    return pd.DataFrame(rows)


def _reference(frame, horizon, min_periods=None):
    minimum = horizon if min_periods is None else min_periods
    rows = []
    for ticker, group in frame.sort_values(["numerai_ticker", "date"]).groupby("numerai_ticker", sort=False):
        group = group.reset_index(drop=True)
        first_finite = group.loc[group["f"].notna(), "date"].iloc[0]
        for _, row in group.iterrows():
            start = row["date"] - pd.Timedelta(weeks=horizon - 1)
            window = group[(group["date"] >= start) & (group["date"] <= row["date"]) & group["f"].notna()]
            if (row["date"] - first_finite).days < (horizon - 1) * 7 or len(window) < minimum:
                value = np.nan
            else:
                x = (window["date"] - row["date"]).dt.total_seconds().to_numpy(dtype=float) / 604800.0
                value = float(np.polyfit(x, window["f"].to_numpy(dtype=float), 1)[0])
            rows.append((ticker, row["date"], value))
    return pd.DataFrame(rows, columns=["numerai_ticker", "date", "expected"])


@pytest.mark.parametrize("horizon", [4, 8, 13])
def test_slope_matches_direct_ols_with_missing_values(horizon):
    frame = _fixture()
    actual = slope_features_for_block(frame, ["f", "g"], horizon)
    reference = _reference(frame, horizon)
    joined = actual.merge(reference, on=["numerai_ticker", "date"], validate="one_to_one")
    assert np.allclose(joined[f"f__slope_{horizon}w"], joined["expected"], atol=1e-9, equal_nan=True)


def test_future_perturbation_does_not_change_prior_slopes():
    frame = _fixture()
    changed = frame.copy()
    cutoff = frame["date"].sort_values().iloc[12]
    changed.loc[changed["date"] > cutoff, "f"] = 4.0
    before = slope_features_for_block(frame, ["f"], 8)
    after = slope_features_for_block(changed, ["f"], 8)
    mask = before["date"] <= cutoff
    assert np.allclose(before.loc[mask, "f__slope_8w"], after.loc[mask, "f__slope_8w"], equal_nan=True)


def test_rejects_duplicate_ticker_date_and_invalid_window():
    frame = _fixture()
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        slope_features_for_block(duplicated, ["f"], 8)
    with pytest.raises(ValueError, match="horizon"):
        slope_features_for_block(frame, ["f"], 1)
