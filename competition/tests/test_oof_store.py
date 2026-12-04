import pandas as pd
import pytest

from competition.oof_store import merge_oof_stores, validate_oof_frame, write_oof_store


def _frame(dates=("2025-01-03", "2025-01-10"), model="core"):
    rows = []
    for date in dates:
        for ticker, prediction, target in (("AAA US", 0.2, 0.7), ("BBB US", 0.8, 0.3)):
            rows.append({
                "date": date,
                "numerai_ticker": ticker,
                "model_id": model,
                "model_version": "v1",
                "experiment_id": "exp1",
                "validation_fold": "fold1",
                "prediction": prediction,
                "target": target,
                "target_name": "target_jupiter_60",
                "dataset_version": "v6.0",
                "data_snapshot_hash": "datahash",
                "feature_schema_hash": "featurehash",
            })
    return pd.DataFrame(rows)


def test_validate_oof_canonicalizes_and_sorts():
    frame = validate_oof_frame(_frame()[::-1].reset_index(drop=True))
    assert frame.date.is_monotonic_increasing
    assert list(frame["numerai_ticker"].unique()) == ["AAA US", "BBB US"]


def test_duplicate_key_and_nonfinite_prediction_rejected():
    duplicate = pd.concat([_frame(), _frame(dates=("2025-01-03",), model="core")], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_oof_frame(duplicate)
    invalid = _frame(); invalid.loc[0, "prediction"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_oof_frame(invalid)


def test_consumed_period_gate_rejects_revealed_window(tmp_path):
    periods = tmp_path / "periods.yaml"
    periods.write_text("""
periods:
  - id: locked
    start: '2024-01-01'
    end: '2024-12-31'
    status: revealed_locked_do_not_reuse
""", encoding="utf-8")
    frame = _frame(dates=("2024-06-01",))
    with pytest.raises(ValueError, match="consumed period"):
        write_oof_store(
            frame,
            tmp_path / "oof.parquet",
            periods_path=periods,
            maturity_cutoff="2024-12-31",
        )


def test_maturity_gate_rejects_dates_after_explicit_cutoff(tmp_path):
    frame = _frame(dates=("2025-01-03", "2025-01-10"))
    with pytest.raises(ValueError, match="maturity cutoff"):
        write_oof_store(
            frame,
            tmp_path / "oof.parquet",
            maturity_cutoff="2025-01-05",
        )


def test_maturity_gate_is_recorded_in_manifest(tmp_path):
    output = tmp_path / "oof.parquet"
    manifest = write_oof_store(
        _frame(dates=("2025-01-03",)),
        output,
        maturity_cutoff="2025-01-05",
    )
    assert manifest["target_maturity_cutoff"].startswith("2025-01-05T00:00:00")


def test_governance_metadata_is_recorded(tmp_path):
    output = tmp_path / "oof.parquet"
    manifest = write_oof_store(
        _frame(dates=("2025-01-03",)),
        output,
        maturity_cutoff="2025-01-05",
        governance_status="consumed_development_2019_2023",
        selection_eligible=False,
        provenance_note="diagnostic only",
    )
    assert manifest["governance_status"] == "consumed_development_2019_2023"
    assert manifest["selection_eligible"] is False
    assert manifest["provenance_note"] == "diagnostic only"


def test_optional_alpha_id_is_canonicalized_and_manifested(tmp_path):
    output = tmp_path / "oof.parquet"
    frame = _frame(dates=("2025-01-03",)).assign(alpha_id="alpha_test")
    manifest = write_oof_store(frame, output, maturity_cutoff="2025-01-05")
    assert manifest["alpha_ids"] == ["alpha_test"]
    stored = pd.read_parquet(output)
    assert stored["alpha_id"].unique().tolist() == ["alpha_test"]


def test_write_and_merge_oof_manifests(tmp_path):
    left = tmp_path / "left.parquet"
    right = tmp_path / "right.parquet"
    write_oof_store(_frame(model="core"), left, maturity_cutoff="2025-01-10")
    write_oof_store(_frame(model="satellite"), right, maturity_cutoff="2025-01-10")
    merged = merge_oof_stores([left, right])
    assert len(merged) == 8
    assert set(merged.model_id) == {"core", "satellite"}
    assert left.with_suffix(".parquet.manifest.json").is_file()


def test_evaluation_oof_requires_explicit_maturity_cutoff(tmp_path):
    with pytest.raises(ValueError, match="explicit target maturity cutoff"):
        write_oof_store(_frame(), tmp_path / "oof.parquet")


def test_merge_checks_manifest_hash(tmp_path):
    output = tmp_path / "oof.parquet"
    write_oof_store(_frame(model="core"), output, maturity_cutoff="2025-01-10")
    with output.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="hash does not match"):
        merge_oof_stores([output])
