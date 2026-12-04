"""Integrity gates for the capacity-curve diagnostic."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from competition import capacity_curve_diagnostic as diagnostic


def _keys(count, date="2020-01-03"):
    rows = [{"id": f"{date}:{i}", "date": date,
             "sampling_hash": f"{i:064x}"} for i in range(count)]
    return pd.DataFrame(rows)


def test_hash256_is_ordered_nested_prefix_of_hash1024():
    large = pd.concat([_keys(1024, "2020-01-03"), _keys(1024, "2020-01-04")], ignore_index=True)
    small = large.groupby("date", sort=False, group_keys=False).head(256).reset_index(drop=True)
    diagnostic._validate_nested(small, large)
    altered = large.copy()
    altered.loc[[0, 256], "sampling_hash"] = altered.loc[[256, 0], "sampling_hash"].to_numpy()
    with pytest.raises(ValueError, match="ordered hash1024 prefix"):
        diagnostic._validate_nested(small, altered)


def test_nested_check_rejects_wrong_daily_counts():
    with pytest.raises(ValueError, match="exactly 256"):
        diagnostic._validate_nested(_keys(255), _keys(1024))


def test_canonical_sampler_is_nested_and_parent_row_order_independent():
    full = pd.DataFrame([
        {"id": f"{date}:{i:04d}", "date": date}
        for date in ("2020-01-03", "2020-01-04")
        for i in range(2048)
    ])
    reordered = full.sample(frac=1, random_state=71)
    selections = {}
    for count in (256, 1024, 2048):
        selected = diagnostic.select_per_date_hash_keys(full, count)
        pd.testing.assert_frame_equal(
            selected, diagnostic.select_per_date_hash_keys(reordered, count)
        )
        assert selected.groupby("date").size().eq(count).all()
        selections[count] = selected

    diagnostic._validate_nested(selections[256], selections[1024])
    pd.testing.assert_frame_equal(
        selections[1024],
        selections[2048].groupby("date", sort=False).head(1024).reset_index(drop=True),
    )
    assert set(selections[2048].id) == set(full.id)


def _write_registration(output, sources):
    registration = {
        "params": dict(diagnostic.PARAMS),
        "lightgbm_version": lgb.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sources_sha256": {str(source): diagnostic.sha256_file(source) for source in sources},
        "frozen_files_sha256": {},
    }
    registration["registration_sha256"] = diagnostic.json_hash(registration)
    (output / "PREREGISTRATION.json").write_text(json.dumps(registration))
    return registration


def test_registration_rejects_parameter_or_source_drift(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("frozen source")
    registration = _write_registration(tmp_path, [source])
    assert diagnostic.load_registration(tmp_path) == registration
    source.write_text("changed source")
    with pytest.raises(ValueError, match="frozen input changed"):
        diagnostic.load_registration(tmp_path)


@pytest.mark.parametrize("resign", [False, True])
def test_registration_rejects_tampered_parameters_even_when_resigned(tmp_path, resign):
    registration = _write_registration(tmp_path, [])
    registration["params"]["max_bin"] = 63
    if resign:
        unsigned = {k: v for k, v in registration.items() if k != "registration_sha256"}
        registration["registration_sha256"] = diagnostic.json_hash(unsigned)
    (tmp_path / "PREREGISTRATION.json").write_text(json.dumps(registration))

    with pytest.raises(ValueError, match="preregistration or parameters"):
        diagnostic.load_registration(tmp_path)


def test_archived_source_requires_explicit_opt_in_and_matching_registered_hash(tmp_path, monkeypatch):
    source = tmp_path / "capacity_curve_diagnostic.py"
    source.write_text("# registered diagnostic source\n")
    monkeypatch.setattr(diagnostic, "__file__", str(source))
    registration = _write_registration(tmp_path, [source])
    digest = registration["sources_sha256"][str(source)]
    archive = tmp_path / "source_history" / f"{digest}.py"
    archive.parent.mkdir()
    archive.write_bytes(source.read_bytes())
    source.write_text("# newer live diagnostic source\n")

    with pytest.raises(ValueError, match="frozen input changed"):
        diagnostic.load_registration(tmp_path)
    assert diagnostic.load_registration(tmp_path, allow_archived_source=True) == registration

    archive.write_text("# invalid archive under the registered filename\n")
    with pytest.raises(ValueError):
        diagnostic.load_registration(tmp_path, allow_archived_source=True)


def test_archived_source_does_not_exempt_other_dependencies(tmp_path):
    source = tmp_path / "scoring.py"
    source.write_text("# registered scoring implementation\n")
    registration = _write_registration(tmp_path, [source])
    digest = registration["sources_sha256"][str(source)]
    archive = tmp_path / "source_history" / f"{digest}.py"
    archive.parent.mkdir()
    archive.write_bytes(source.read_bytes())
    source.write_text("# modified scoring implementation\n")

    with pytest.raises(ValueError, match="frozen input changed"):
        diagnostic.load_registration(tmp_path, allow_archived_source=True)


def test_failed_fold_attempt_cannot_reenter_data_loading_or_training(tmp_path, monkeypatch):
    for name in ("frozen", "models", "predictions", "results"):
        (tmp_path / name).mkdir()
    selected = diagnostic.select_per_date_hash_keys(
        pd.DataFrame({"id": ["train"], "date": ["2020-01-03"]}), 1024
    )
    selected.to_parquet(tmp_path / "frozen/fold_0_training_keys.parquet", index=False)
    pd.DataFrame({"id": ["valid"], "era": [100], diagnostic.TARGET: [0.5], "cv_fold": [0]}).to_parquet(
        tmp_path / "frozen/validation_support.parquet", index=False
    )
    registration = {
        "registration_sha256": "frozen-registration",
        "folds": [{"fold": 0, "features": ["feature_a"],
                   "training_ids_sha256": diagnostic.selected_ids_sha256(selected),
                   "train_rows": 1, "train_eras": [1], "validation_rows": 1,
                   "feature_manifest_sha256": "frozen-features"}],
    }
    monkeypatch.setattr(diagnostic, "load_registration", lambda *args, **kwargs: registration)
    calls = []

    def failing_read(ids, features):
        calls.append((ids, features))
        raise RuntimeError("deliberate data-loading failure")

    monkeypatch.setattr(diagnostic, "read_selected", failing_read)
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", lambda *args, **kwargs: pytest.fail("unexpected fit"))
    with pytest.raises(RuntimeError, match="deliberate data-loading failure"):
        diagnostic.fit_fold(tmp_path, 0)
    marker = tmp_path / "results/fit_fold0_attempt.json"
    assert marker.is_file()
    attempt = marker.read_bytes()

    with pytest.raises(FileExistsError):
        diagnostic.fit_fold(tmp_path, 0)
    assert calls == [(["train"], ["feature_a"])]
    assert marker.read_bytes() == attempt
    assert not (tmp_path / "models" / f"{diagnostic.CANDIDATE}_fold0.txt").exists()
    assert not (tmp_path / "results/fit_fold0.json").exists()


@pytest.mark.parametrize("existing", [
    f"predictions/{diagnostic.CANDIDATE}.parquet",
    "summary.json",
    f"results/{diagnostic.CANDIDATE}_per_era.csv",
    "plots/cumulative_corr_bmc.png",
    "experiment.md",
])
def test_summary_preflight_preserves_existing_outputs(tmp_path, monkeypatch, existing):
    path = tmp_path / existing
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"completed artifact must survive")
    monkeypatch.setattr(diagnostic, "load_registration", lambda *args, **kwargs: {"folds": [{"fold": 0}]})
    monkeypatch.setattr(diagnostic.pd, "read_parquet", lambda *args, **kwargs: pytest.fail("preflight read fold data"))
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", lambda *args, **kwargs: pytest.fail("unexpected fit"))
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    with pytest.raises(FileExistsError):
        diagnostic.summarize(tmp_path)

    assert {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_run_validates_completed_folds_and_only_fits_unstarted_folds(tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    (tmp_path / "results/fit_fold0.json").write_text("completed record")
    registration = {"folds": [{"fold": 0}, {"fold": 1}]}
    monkeypatch.setattr(diagnostic, "load_registration", lambda *args, **kwargs: registration)
    events = []

    def validate(output, registered, fold):
        assert output == tmp_path
        assert registered is registration
        events.append(("validated", fold["fold"]))

    def fit_subprocess(command, **kwargs):
        assert command[command.index("--output-dir") + 1] == str(tmp_path)
        assert kwargs["check"] is True
        events.append(("fit", int(command[command.index("--fold") + 1])))

    def summary(output):
        assert output == tmp_path
        events.append(("summary", None))
        return {"summary": "complete"}

    monkeypatch.setattr(diagnostic, "_validated_fold", validate)
    monkeypatch.setattr(diagnostic.subprocess, "run", fit_subprocess)
    monkeypatch.setattr(diagnostic, "summarize", summary)

    assert diagnostic.run(tmp_path) == {"summary": "complete"}
    assert events == [("validated", 0), ("fit", 1), ("summary", None)]


@pytest.mark.parametrize("started_artifact", [
    "results/fit_fold0_attempt.json",
    f"models/{diagnostic.CANDIDATE}_fold0.txt",
    f"predictions/{diagnostic.CANDIDATE}_fold0.parquet",
])
def test_run_rejects_started_incomplete_fold_before_spawning(tmp_path, monkeypatch, started_artifact):
    path = tmp_path / started_artifact
    path.parent.mkdir(parents=True)
    path.write_bytes(b"attempted fold artifact")
    monkeypatch.setattr(diagnostic, "load_registration", lambda *args, **kwargs: {"folds": [{"fold": 0}]})
    monkeypatch.setattr(diagnostic.subprocess, "run", lambda *args, **kwargs: pytest.fail("unexpected fit subprocess"))
    monkeypatch.setattr(diagnostic, "summarize", lambda *args, **kwargs: pytest.fail("incomplete experiment summarized"))

    with pytest.raises(FileExistsError):
        diagnostic.run(tmp_path)

    assert path.read_bytes() == b"attempted fold artifact"


def test_premature_summary_does_not_lock_future_completed_summary(tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(diagnostic, "load_registration", lambda *args, **kwargs: {
        "folds": [{"fold": 0}], "registration_sha256": "frozen-registration"})

    def incomplete_fold(*args):
        raise FileNotFoundError("fold has not completed")

    monkeypatch.setattr(diagnostic, "_validated_fold", incomplete_fold)
    with pytest.raises(FileNotFoundError, match="fold has not completed"):
        diagnostic.summarize(tmp_path)

    assert not (tmp_path / "results/summary_attempt.json").exists()
    assert not (tmp_path / "summary.json").exists()
