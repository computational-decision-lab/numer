import hashlib
import json

import pandas as pd
import pytest

from competition.evaluate_final import validate_holdout_frame, validate_holdout_manifest


def make_locked_data(tmp_path):
    data_dir = tmp_path / "prepared"
    data_dir.mkdir()
    data_path = data_dir / "holdout.parquet"
    frame = pd.DataFrame({
        "id": ["a", "b", "c"],
        "date": ["2024-01-05", "2024-01-05", "2024-01-12"],
    })
    frame.to_parquet(data_path)
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps({
        "status": "complete",
        "data_version": "v6.0",
        "outputs": {"holdout_locked": {
            "file": data_path.name,
            "sha256": digest,
            "rows": 3,
            "dates": 2,
            "rows_by_date": {"2024-01-05": 2, "2024-01-12": 1},
        }},
    }))
    return frame, data_path, manifest_path


def test_locked_holdout_file_and_complete_date_counts_are_required(tmp_path):
    frame, data_path, manifest_path = make_locked_data(tmp_path)
    _, spec, holdout_hash, _ = validate_holdout_manifest(data_path, manifest_path)
    assert holdout_hash == spec["sha256"]
    validate_holdout_frame(frame, spec)

    with pytest.raises(ValueError, match="rows/dates"):
        validate_holdout_frame(frame.iloc[:2], spec)


def test_changed_or_alternate_holdout_file_is_rejected(tmp_path):
    _, data_path, manifest_path = make_locked_data(tmp_path)
    with pytest.raises(ValueError, match="path must match"):
        validate_holdout_manifest(data_path.parent / "elsewhere.parquet", manifest_path)

    data_path.write_bytes(data_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="file hash"):
        validate_holdout_manifest(data_path, manifest_path)
