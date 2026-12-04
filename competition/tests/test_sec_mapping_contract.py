from pathlib import Path
import hashlib
import pandas as pd
import pytest

from competition.sec_mapping_contract import COLUMNS, apply_mapping, validate_mapping


@pytest.fixture
def evidence(tmp_path):
    path = tmp_path / "historical_filing.txt"
    path.write_text("Synthetic evidence fixture; not a real SEC filing.")
    return {"mapping_id": "m1", "numerai_ticker": "A US", "cik": "123",
            "valid_from": "2019-01-01", "valid_to": "2020-01-01", "public_at": "2019-01-02",
            "source_path": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def observations(dates, ticker="A US"):
    return pd.DataFrame({"numerai_ticker": ticker, "date": dates, "payload": range(len(dates))},
                        index=[f"row{i}" for i in range(len(dates))])


def test_explicit_half_open_and_strict_public_time(evidence, tmp_path):
    source = observations(["2018-12-31", "2019-01-02", "2019-01-03", "2020-01-01"])
    got = apply_mapping(source, pd.DataFrame([evidence]), evidence_root=tmp_path)
    assert got.index.equals(source.index)
    pd.testing.assert_frame_equal(got[source.columns], source)
    assert list(got.mapping_status) == ["unmapped_outside_interval", "unmapped_not_yet_public", "verified_historical", "unmapped_outside_interval"]
    assert got.cik.dropna().tolist() == ["0000000123"]


def test_same_cik_does_not_bridge_gap(evidence, tmp_path):
    second = {**evidence, "mapping_id": "m2", "valid_from": "2021-01-01", "valid_to": "2022-01-01"}
    result = apply_mapping(observations(["2020-05-01", "2021-05-01"]), pd.DataFrame([evidence, second]), evidence_root=tmp_path)
    assert result.mapping_status.tolist() == ["unmapped_outside_interval", "verified_historical"]


def test_ticker_reuse_and_multiple_share_classes(evidence, tmp_path):
    second = {**evidence, "mapping_id": "m2", "cik": "456", "valid_from": "2020-01-01", "valid_to": "2021-01-01"}
    share = {**evidence, "mapping_id": "m3", "numerai_ticker": "A/B US"}
    frame = pd.concat([observations(["2019-05-01", "2020-05-01"]), observations(["2019-05-01"], "A/B US")], ignore_index=True)
    got = apply_mapping(frame, pd.DataFrame([evidence, second, share]), evidence_root=tmp_path)
    assert got.cik.tolist() == ["0000000123", "0000000456", "0000000123"]


@pytest.mark.parametrize("field,value", [("valid_from", None), ("valid_to", None), ("public_at", None), ("cik", 123.0), ("cik", "0"), ("cik", "12.0"), ("source_sha256", "x"*64)])
def test_legacy_undated_or_malformed_inputs_rejected(evidence, tmp_path, field, value):
    with pytest.raises(ValueError): validate_mapping(pd.DataFrame([{**evidence, field: value}]), evidence_root=tmp_path)


def test_overlap_rejected_even_if_same_cik(evidence, tmp_path):
    overlap = {**evidence, "mapping_id": "m2", "valid_from": "2019-10-01", "valid_to": "2020-05-01"}
    with pytest.raises(ValueError, match="overlapping"):
        validate_mapping(pd.DataFrame([evidence, overlap]), evidence_root=tmp_path)


def test_source_bytes_required(evidence, tmp_path):
    Path(evidence["source_path"]).write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_mapping(pd.DataFrame([evidence]), evidence_root=tmp_path)
    with pytest.raises(ValueError, match="absent"):
        validate_mapping(pd.DataFrame([{**evidence, "source_path": "absent.txt"}]), evidence_root=tmp_path)


def test_no_mapping_preserves_entire_universe(tmp_path):
    source = observations(["2019-01-01", "2020-01-01"], "GLOBAL LN")
    got = apply_mapping(source, pd.DataFrame(columns=COLUMNS), evidence_root=tmp_path)
    assert len(got) == len(source) and got.cik.isna().all()
    assert got.mapping_status.eq("unmapped_no_evidence").all()


def test_does_not_overwrite_or_accept_duplicate_keys(evidence, tmp_path):
    for source in (observations(["2019-05-01", "2019-05-01"]), observations(["2019-05-01"]).assign(cik="123")):
        with pytest.raises(ValueError): apply_mapping(source, pd.DataFrame([evidence]), evidence_root=tmp_path)


def test_intraday_public_boundary(evidence, tmp_path):
    source = observations(["2019-01-02"]).assign(prediction_timestamp="2019-01-02T01:00:00Z")
    got = apply_mapping(source, pd.DataFrame([evidence]), evidence_root=tmp_path)
    assert got.mapping_status.iloc[0] == "verified_historical"
    with pytest.raises(ValueError, match="date differs"):
        apply_mapping(source.assign(prediction_timestamp="2019-01-03"), pd.DataFrame([evidence]), evidence_root=tmp_path)


@pytest.mark.parametrize("field", ["valid_from", "valid_to", "public_at"])
def test_numeric_timestamp_units_must_be_explicit(evidence, tmp_path, field):
    with pytest.raises(ValueError, match="numeric timestamps"):
        validate_mapping(pd.DataFrame([{**evidence, field: 1550000000000}]), evidence_root=tmp_path)


def test_no_intraday_duplicate_daily_support(evidence, tmp_path):
    with pytest.raises(ValueError, match="midnight daily key"):
        apply_mapping(observations(["2019-05-01T01:00:00Z", "2019-05-01T02:00:00Z"]), pd.DataFrame([evidence]), evidence_root=tmp_path)
    with pytest.raises(ValueError, match="numeric timestamps"):
        apply_mapping(observations([1550000000000]), pd.DataFrame([evidence]), evidence_root=tmp_path)
