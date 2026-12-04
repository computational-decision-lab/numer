import numpy as np
import pandas as pd

from competition.multi_horizon_feature_factory import (
    FeatureFactoryPlan,
    generate_family_features,
    generated_columns,
    write_feature_tiles,
)


def _frame(periods=40):
    dates = pd.date_range("2020-01-03", periods=periods, freq="7D", tz="UTC")
    rows = []
    for ticker, offset in (("AAA US", 0), ("BBB US", 1)):
        for index, date in enumerate(dates):
            rows.append(
                {
                    "numerai_ticker": ticker,
                    "date": date,
                    "f": float((index + offset) % 5),
                    "g": float((4 - index - offset) % 5),
                }
            )
    return pd.DataFrame(rows)


def test_all_implemented_families_have_deterministic_columns_and_values():
    frame = _frame()
    families = ("temporal", "trend_momentum", "stability_decay")
    result = generate_family_features(
        frame,
        ["f", "g"],
        horizons=(4, 13),
        families=families,
        backend="reference",
    )
    generated = generated_columns(["f", "g"], (4, 13), families)
    assert list(result.columns) == ["numerai_ticker", "date", "f", "g", *generated]
    assert result[generated].shape == (len(frame), len(generated))
    assert result["f__rolling_std_13w"].notna().any()
    assert result["f__slope_13w"].notna().any()
    assert result["f__acceleration_3_13w"].notna().any()
    assert result["f__reversal_3_13w"].dropna().isin([0.0, 1.0]).all()
    assert result["f__persistence_13w"].dropna().between(0.0, 1.0).all()
    assert result["f__missing_rate_13w"].dropna().between(0.0, 1.0).all()


def test_future_rows_cannot_change_any_family_output():
    frame = _frame()
    changed = frame.copy()
    cutoff = frame["date"].sort_values().iloc[25]
    changed.loc[changed["date"] > cutoff, "f"] = 4.0
    kwargs = {
        "horizons": (4, 13),
        "families": ("temporal", "trend_momentum", "stability_decay"),
        "backend": "reference",
    }
    before = generate_family_features(frame, ["f", "g"], **kwargs)
    after = generate_family_features(changed, ["f", "g"], **kwargs)
    columns = [column for column in before.columns if column.startswith("f__")]
    mask = before["date"] <= cutoff
    assert np.allclose(before.loc[mask, columns], after.loc[mask, columns], equal_nan=True)


def test_feature_tiles_match_reference_when_reassembled_by_date_block(tmp_path):
    frame = _frame()
    source = tmp_path / "source.parquet"
    output = tmp_path / "tiles"
    frame.to_parquet(source, index=False)
    plan = FeatureFactoryPlan(
        source_path=str(source),
        feature_manifest="fixture",
        feature_set="medium",
        features=("f", "g"),
        horizons_weeks=(4, 13),
        families=("temporal", "trend_momentum", "stability_decay"),
        chunk_size_features=2,
        dates_per_chunk=10,
        backend="reference",
    )
    manifest = write_feature_tiles(plan, output)
    assert manifest["status"] == "complete"
    tiles = [
        pd.read_parquet(path)
        for path in sorted((output / "features-0000").glob("dates-*.parquet"))
    ]
    actual = pd.concat(tiles, ignore_index=True).sort_values(["numerai_ticker", "date"]).reset_index(drop=True)
    expected = generate_family_features(
        frame,
        ["f", "g"],
        horizons=(4, 13),
        families=("temporal", "trend_momentum", "stability_decay"),
        backend="reference",
    )
    columns = generated_columns(["f", "g"], (4, 13), ("temporal", "trend_momentum", "stability_decay"))
    pd.testing.assert_frame_equal(actual[["numerai_ticker", "date"]], expected[["numerai_ticker", "date"]])
    assert np.allclose(actual[columns], expected[columns], equal_nan=True)
