from pathlib import Path

import pandas as pd

from competition.run_prospective_shadow import _prepare_rank_features
from competition.run_prospective_shadow import _bundle_horizons, _bundle_feature_names
from competition.run_prospective_shadow import _feature_schema_hash
from competition.run_prospective_shadow import (
    resolve_contract_path,
    resolve_live_path,
    resolve_output_path,
    validate_shadow_output_path,
    validate_round_live_path,
)

from competition.run_prospective_shadow import _prediction_frame
from competition.run_prospective_shadow import run_shadow
from competition.shadow_challenger import load_shadow_snapshot, write_shadow_snapshot
from competition.train_shadow_challenger import candidate_features, candidate_horizons


def test_feature_schema_hash_is_order_sensitive_and_canonical():
    assert _feature_schema_hash(["raw_a", "raw_b"]) == (
        "1b6b29fd6c9cbbde514a23c6234a867a48b96d4d2443b213637a486f20317c1f"
    )
    assert _feature_schema_hash(["raw_b", "raw_a"]) != _feature_schema_hash(["raw_a", "raw_b"])


def test_shadow_prediction_frame_preserves_support_and_range():
    live = pd.DataFrame({
        "date": ["2026-11-04", "2026-11-04"],
        "numerai_ticker": ["A", "B"],
    })
    result = _prediction_frame(live, [0.25, 0.75])
    assert list(result.columns) == ["date", "numerai_ticker", "prediction"]
    assert result["numerai_ticker"].tolist() == ["A", "B"]
    assert result["prediction"].between(0, 1).all()


def test_shadow_snapshot_loader_checks_content_and_expected_provenance(tmp_path):
    frame = pd.DataFrame({
        "date": ["2026-11-20", "2026-11-20"],
        "numerai_ticker": ["A", "B"],
        "prediction": [0.25, 0.75],
    })
    snapshot = tmp_path / "champion_predictions.parquet"
    expected = {
        "round_number": 1404,
        "target": "target_jupiter_60",
        "dataset_version": "v6.0",
        "model_version": "model-sha256",
        "source_data_hash": "source-sha256",
        "feature_schema_hash": "schema-sha256",
    }
    write_shadow_snapshot(
        frame,
        snapshot,
        model_id="champion",
        **expected,
    )

    loaded, manifest = load_shadow_snapshot(snapshot, **expected)

    assert loaded["numerai_ticker"].tolist() == ["A", "B"]
    assert manifest["output"]["rows"] == 2


def test_shadow_snapshot_loader_rejects_modified_prediction_file(tmp_path):
    import pytest

    frame = pd.DataFrame({
        "date": ["2026-11-20"],
        "numerai_ticker": ["A"],
        "prediction": [0.25],
    })
    snapshot = tmp_path / "champion_predictions.parquet"
    expected = {
        "round_number": 1404,
        "target": "target_jupiter_60",
        "dataset_version": "v6.0",
        "model_version": "model-sha256",
        "source_data_hash": "source-sha256",
        "feature_schema_hash": "schema-sha256",
    }
    write_shadow_snapshot(frame, snapshot, model_id="champion", **expected)
    snapshot.write_bytes(snapshot.read_bytes() + b"modified")

    with pytest.raises(ValueError, match="output SHA-256"):
        load_shadow_snapshot(snapshot, **expected)


def test_shadow_snapshot_loader_rejects_feature_schema_mismatch(tmp_path):
    import pytest

    frame = pd.DataFrame({
        "date": ["2026-11-20"],
        "numerai_ticker": ["A"],
        "prediction": [0.25],
    })
    snapshot = tmp_path / "champion_predictions.parquet"
    expected = {
        "round_number": 1404,
        "target": "target_jupiter_60",
        "dataset_version": "v6.0",
        "model_version": "model-sha256",
        "source_data_hash": "source-sha256",
        "feature_schema_hash": "schema-sha256",
    }
    write_shadow_snapshot(frame, snapshot, model_id="champion", **expected)

    with pytest.raises(ValueError, match="feature_schema_hash"):
        load_shadow_snapshot(snapshot, **{**expected, "feature_schema_hash": "other-schema"})


def test_registered_challenger_uses_bounded_temporal_block():
    features = candidate_features()
    assert len(features) == 350 + 16 * 2
    assert features[-1].endswith("__hist_rank_104w")
    assert "feature_country" not in features


def test_registered_candidates_are_predeclared_and_drive_feature_count():
    assert candidate_horizons("hist_rank_26w_plus_52w") == (26, 52)
    assert len(candidate_features("hist_rank_26w_plus_52w")) == 350 + 16 * 2


def test_unregistered_candidate_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        candidate_horizons("hist_rank_5w")


def test_full_universe_bundle_contract_is_supported():
    features = ["raw_a", "raw_b", "raw_a__hist_rank_104w", "raw_b__hist_rank_104w"]
    bundle = {"metadata": {"feature_names": features}}
    assert _bundle_feature_names(bundle) == features
    assert _bundle_horizons("unity350_hist_rank_104w", [104]) == (104,)


def test_full_universe_candidate_rejects_mismatched_horizon_metadata():
    import pytest

    with pytest.raises(ValueError):
        _bundle_horizons("unity350_hist_rank_104w", [52])


def test_history_rank_reader_excludes_rows_after_live_date(tmp_path):
    dates = pd.date_range("2026-10-14", periods=5, freq="7D", tz="UTC")
    history = pd.DataFrame({
        "numerai_ticker": ["A"] * len(dates),
        "date": dates,
        "feature_intelligence_1": [0, 1, 2, 3, 4],
    })
    path = tmp_path / "history.parquet"
    history.to_parquet(path, index=False)
    live = pd.DataFrame({
        "numerai_ticker": ["A"],
        "date": dates[[3]],
        "feature_intelligence_1": [3],
    })
    result = _prepare_rank_features(
        live,
        path,
        ["feature_intelligence_1"],
        (4,),
    )
    assert len(result) == 1
    assert result.loc[0, "feature_intelligence_1__hist_rank_4w"] == 0.875
    assert result.attrs["coverage_by_horizon"]["4"]["cell_coverage"] == 1.0


def test_default_round_resolution_prefers_round_specific_live_snapshot(tmp_path):
    architecture = tmp_path / "storage/architecture"
    datasets = tmp_path / "storage/datasets/v6.0"
    architecture.mkdir(parents=True)
    datasets.mkdir(parents=True)
    old_contract = architecture / "current_tournament_contract_20261107.json"
    new_contract = architecture / "current_tournament_contract_20261107_round1394.json"
    old_contract.write_text(
        '{"retrieved_at_utc":"2026-11-07T09:00:00Z","current_round":{"number":1393,"target":"target_jupiter_60"}}',
        encoding="utf-8",
    )
    new_contract.write_text(
        '{"retrieved_at_utc":"2026-11-07T13:35:00Z","current_round":{"number":1394,"target":"target_jupiter_60"}}',
        encoding="utf-8",
    )
    round_live = datasets / "live_round1394_20261107.parquet"
    pd.DataFrame({"date": ["2026-11-06"], "numerai_ticker": ["AAA US"]}).to_parquet(round_live)

    resolved_contract = resolve_contract_path(new_contract)
    assert resolved_contract == new_contract
    assert resolve_live_path(None, contract_path=new_contract, root=tmp_path) == round_live


def test_default_round_resolution_uses_research_runs_contract_and_live_snapshot(tmp_path):
    research_runs = tmp_path / "research-runs"
    live_dir = research_runs / "round1404_live_snapshot_20261123"
    live_dir.mkdir(parents=True)
    contract = research_runs / "round_contract_refresh_20261123_round1404.json"
    contract.write_text(
        '{"retrieved_at_utc":"2026-11-23T01:25:46Z",'
        '"current_round":{"number":1404,"target":"target_jupiter_60"}}',
        encoding="utf-8",
    )
    round_live = live_dir / "live_round1404_20261123.parquet"
    pd.DataFrame({"date": ["2026-11-20"], "numerai_ticker": ["AAA US"]}).to_parquet(round_live)

    assert resolve_contract_path(root=tmp_path) == contract
    assert resolve_live_path(None, contract_path=contract, root=tmp_path) == round_live


def test_research_runs_live_fallback_ignores_unregistered_locations(tmp_path):
    research_runs = tmp_path / "research-runs"
    research_runs.mkdir()
    contract = research_runs / "round_contract_refresh_20261123_round1404.json"
    contract.write_text(
        '{"current_round":{"number":1404,"target":"target_jupiter_60"}}',
        encoding="utf-8",
    )
    unrelated = research_runs / "old_run" / "live_round1404_unregistered.parquet"
    unrelated.parent.mkdir()
    unrelated.write_bytes(b"placeholder")

    import pytest

    with pytest.raises(FileNotFoundError, match="round-specific live snapshot"):
        resolve_live_path(None, contract_path=contract, root=tmp_path)


def test_default_round_resolution_refuses_stale_generic_live_alias(tmp_path):
    architecture = tmp_path / "storage/architecture"
    datasets = tmp_path / "storage/datasets/v6.0"
    architecture.mkdir(parents=True)
    datasets.mkdir(parents=True)
    contract = architecture / "current_tournament_contract_20261107_round1394.json"
    contract.write_text(
        '{"current_round":{"number":1394,"target":"target_jupiter_60"}}',
        encoding="utf-8",
    )
    pd.DataFrame({"date": ["2026-11-04"], "numerai_ticker": ["AAA US"]}).to_parquet(
        datasets / "live.parquet"
    )

    import pytest

    with pytest.raises(FileNotFoundError, match="round-specific live snapshot"):
        resolve_live_path(None, contract_path=contract, root=tmp_path)


def test_explicit_live_path_must_match_contract_round(tmp_path):
    architecture = tmp_path / "storage/architecture"
    datasets = tmp_path / "storage/datasets/v6.0"
    architecture.mkdir(parents=True)
    datasets.mkdir(parents=True)
    contract = architecture / "current_tournament_contract_round1404.json"
    contract.write_text(
        '{"current_round":{"number":1404,"target":"target_jupiter_60"}}',
        encoding="utf-8",
    )
    stale = datasets / "live_round1403_20261120.parquet"
    stale.write_bytes(b"placeholder")
    import pytest

    with pytest.raises(ValueError, match="does not match contract round"):
        resolve_live_path(stale, contract_path=contract, root=tmp_path)


def test_explicit_generic_live_alias_is_rejected_before_read(tmp_path):
    generic = tmp_path / "live.parquet"
    generic.write_bytes(b"placeholder")
    import pytest

    with pytest.raises(ValueError, match="round-specific filename"):
        validate_round_live_path(generic, round_number=1404)


def test_default_shadow_output_is_round_specific_and_local(tmp_path):
    output = resolve_output_path(None, round_number=1394, root=tmp_path)
    assert output == tmp_path / "local_research/prospective_shadow_round_1394"


def test_default_shadow_output_falls_back_when_archive_mount_is_full(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace

    archive = tmp_path / "local_research"
    archive.mkdir()
    research_runs = tmp_path / "research-runs"
    research_runs.mkdir()
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=0 if Path(path) == archive else 1024**3),
    )

    output = resolve_output_path(None, round_number=1404, root=tmp_path)
    assert output == research_runs / "prospective_shadow_round_1404"


def test_explicit_shadow_output_path_is_preserved_when_archive_is_full(tmp_path, monkeypatch):
    import shutil

    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: (_ for _ in ()).throw(AssertionError("unexpected disk probe")),
    )
    explicit = tmp_path / "caller-selected-output"
    assert resolve_output_path(explicit, round_number=1404, root=tmp_path) == explicit


def test_shadow_output_rejects_nonempty_directory_before_inference(tmp_path):
    output = tmp_path / "prospective_shadow_round_1404"
    output.mkdir()
    (output / "existing-artifact.json").write_text("{}", encoding="utf-8")

    import pytest

    with pytest.raises(FileExistsError, match="refusing to reuse non-empty shadow output"):
        validate_shadow_output_path(output)


def test_shadow_output_rejects_existing_file_path(tmp_path):
    output = tmp_path / "shadow-output"
    output.write_text("occupied", encoding="utf-8")

    import pytest

    with pytest.raises(FileExistsError, match="shadow output path already exists"):
        validate_shadow_output_path(output)


def test_shadow_run_rejects_reused_output_before_reading_live_data(tmp_path):
    import pytest

    contract = tmp_path / "contract_round1404.json"
    contract.write_text(
        '{"current_round":{"number":1404,"target":"target_jupiter_60"}}',
        encoding="utf-8",
    )
    live = tmp_path / "live_round1404_20261123.parquet"
    live.write_bytes(b"not a parquet file")
    output = tmp_path / "existing-shadow"
    output.mkdir()
    (output / "champion_predictions.parquet").write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="refusing to reuse non-empty shadow output"):
        run_shadow(
            live_path=live,
            contract_path=contract,
            feature_manifest=tmp_path / "missing-features.json",
            history_path=tmp_path / "missing-history.parquet",
            champion_model=tmp_path / "missing-champion.pkl",
            challenger_bundle=tmp_path / "missing-challenger",
            output_dir=output,
        )
