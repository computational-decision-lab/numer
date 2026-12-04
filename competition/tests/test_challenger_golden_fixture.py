import pandas as pd
import pytest

from competition.build_challenger_golden_fixture import build_fixture, resolve_fixture_live


def test_golden_fixture_rejects_stale_live_date_before_feature_generation(tmp_path):
    live = tmp_path / "live_round1394_fixture.parquet"
    history = tmp_path / "history.parquet"
    manifest = tmp_path / "features.json"
    bundle = tmp_path / "bundle"
    snapshot = tmp_path / "snapshot.parquet"
    output = tmp_path / "output"
    bundle.mkdir()
    (bundle / "bundle.json").write_text("{}", encoding="utf-8")
    history.touch()
    manifest.write_text("{}", encoding="utf-8")
    pd.DataFrame({"date": ["2026-11-06"], "numerai_ticker": ["AAA US"]}).to_parquet(live)
    pd.DataFrame(
        {"date": ["2026-11-04"], "numerai_ticker": ["AAA US"], "prediction": [0.5]}
    ).to_parquet(snapshot)

    with pytest.raises(ValueError, match=r"live_dates=\['2026-11-06'\].*snapshot_dates=\['2026-11-04'\]"):
        build_fixture(
            live=live,
            history=history,
            feature_manifest=manifest,
            bundle=bundle,
            prediction_snapshot=snapshot,
            output_dir=output,
        )

    assert not output.exists()


def test_fixture_live_resolution_requires_round_specific_snapshot(tmp_path):
    (tmp_path / "storage/datasets/v6.0").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="round-specific live snapshot"):
        resolve_fixture_live(None, root=tmp_path)


def test_fixture_live_resolution_rejects_generic_alias(tmp_path):
    live = tmp_path / "live.parquet"
    live.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="round-specific filename"):
        resolve_fixture_live(live, root=tmp_path)
