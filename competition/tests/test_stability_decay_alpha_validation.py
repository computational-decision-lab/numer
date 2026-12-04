import numpy as np
import pandas as pd
import pytest

from competition.stability_decay_alpha_validation import run_validation


def _predictions(n_dates: int = 12, n_tickers: int = 12) -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2022-01-07", periods=n_dates, freq="7D", tz="UTC")
    for date_index, date in enumerate(dates):
        for ticker_index in range(n_tickers):
            target = (ticker_index + (date_index % 3)) / float(n_tickers + 2)
            rows.append({
                "id": f"{date.date()} :T{ticker_index:03d}",
                "era": 800 + date_index,
                "target_jupiter_60": target,
                "prediction": target + 0.01 * np.sin(ticker_index + date_index),
            })
    return pd.DataFrame(rows)


def test_stability_validation_keeps_family_and_production_boundary(tmp_path):
    baseline = _predictions()
    candidate = baseline.assign(prediction=lambda frame: frame["prediction"] + 0.002)
    # ``id`` parsing is intentionally tested with the normal Numerai separator.
    baseline["id"] = baseline["id"].str.replace(" :", ":", regex=False)
    candidate["id"] = candidate["id"].str.replace(" :", ":", regex=False)
    periods = tmp_path / "periods.yaml"
    periods.write_text("version: test\nperiods: []\n", encoding="utf-8")

    result = run_validation(
        {"lgbm_staleness": candidate},
        baseline=baseline,
        periods_path=periods,
        block_length=4,
        bootstrap_resamples=100,
    )

    row = result["results"]["lgbm_staleness"]
    assert result["family"] == "stability_decay"
    assert row["candidate_transforms"] == ["staleness"]
    assert row["deferred_transforms"] == ["rolling_volatility", "missing_rate"]
    assert row["decision"]["status"] == "RESEARCH"
    assert row["decision"]["production_authorized"] is False
    assert result["official_scores"]["nmmc"] == "unavailable"


def test_stability_validation_rejects_support_mismatch(tmp_path):
    baseline = _predictions()
    candidate = baseline.iloc[:-1].copy()
    periods = tmp_path / "periods.yaml"
    periods.write_text("version: test\nperiods: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="identical date/ticker support"):
        run_validation(
            {"candidate": candidate},
            baseline=baseline,
            periods_path=periods,
            block_length=4,
            bootstrap_resamples=20,
        )
