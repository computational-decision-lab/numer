"""Build and independently verify a hosted Python 3.13 Numerai model pickle.

The source bundle is safe JSON+NPZ. This is the only step that creates a pickle;
it runs only in Python 3.13 and never uploads or changes a Numerai model.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time


_CLEAN_VERIFY = r'''
import time
started = time.perf_counter()
import importlib.metadata
import json
import platform
import resource
import sys
import traceback
import cloudpickle
import numpy as np
import pandas as pd

model_path, feature_path, expected_path, atol_text, rtol_text = sys.argv[1:]
report = {
    "python": platform.python_version(),
    "executable": sys.executable,
    "isolated": bool(sys.flags.isolated),
    "cwd": __import__("os").getcwd(),
    "sys_path": list(sys.path),
    "versions": {},
}
for package in ["numpy", "pandas", "scipy", "lightgbm", "cloudpickle", "pyarrow"]:
    try:
        report["versions"][package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        report["versions"][package] = None
try:
    assert sys.version_info[:2] == (3, 13), "Clean verification requires Python 3.13"
    with open(model_path, "rb") as stream:
        predict = cloudpickle.load(stream)
    features = pd.read_parquet(feature_path)
    expected = pd.read_parquet(expected_path)
    assert list(expected.columns) == ["prediction"], "Expected parquet must contain only prediction"
    prediction_started = time.perf_counter()
    actual = predict(features, None)
    report["prediction_elapsed_seconds"] = time.perf_counter() - prediction_started
    assert isinstance(actual, pd.DataFrame), "predict must return a DataFrame"
    assert list(actual.columns) == ["prediction"], "predict output must contain only prediction"
    pd.testing.assert_index_equal(actual.index, features.index, exact=True)
    pd.testing.assert_index_equal(actual.index, expected.index, exact=True)
    assert len(features) > 0, "Representative test features must not be empty"
    actual_values = actual.prediction.to_numpy(dtype=np.float64)
    expected_values = expected.prediction.to_numpy(dtype=np.float64)
    assert np.isfinite(actual_values).all(), "Predictions must be finite"
    assert np.isfinite(expected_values).all(), "Expected predictions must be finite"
    assert ((actual_values >= 0) & (actual_values <= 1)).all(), "Predictions must lie in [0,1]"
    assert ((expected_values >= 0) & (expected_values <= 1)).all(), "Expected predictions must lie in [0,1]"
    maximum_error = float(np.max(np.abs(actual_values - expected_values)))
    report.update({"rows": len(features), "max_absolute_error": maximum_error, "index_preserved": True,
                   "atol": float(atol_text), "rtol": float(rtol_text)})
    np.testing.assert_allclose(actual_values, expected_values, atol=float(atol_text), rtol=float(rtol_text))
    forbidden = [name for name in sys.modules if name == "agents" or name.startswith("agents.")
                 or name == "competition" or name.startswith("competition.") or name == "portable_predict"]
    assert not forbidden, "Pickle imported local repository modules: " + repr(forbidden)
    report["repository_imports"] = forbidden
    report["status"] = "passed"
except Exception as error:
    report["status"] = "failed"
    report["error"] = type(error).__name__ + ": " + str(error)
    report["traceback"] = traceback.format_exc(limit=8)
finally:
    report["elapsed_seconds"] = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["peak_rss_bytes"] = int(peak if sys.platform == "darwin" else peak * 1024)
    if report["elapsed_seconds"] >= 600 or report["peak_rss_bytes"] >= 4 * 1024**3:
        report["status"] = "failed"
        report["resource_limit_exceeded"] = True
    print("PORTABLE_PACKAGING_RESULT=" + json.dumps(report, allow_nan=False))
sys.exit(0 if report["status"] == "passed" else 1)
'''


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _versions():
    result = {"python": platform.python_version(), "executable": sys.executable}
    for name in ["numpy", "pandas", "scipy", "lightgbm", "cloudpickle", "pyarrow"]:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--test-features", required=True, type=Path)
    parser.add_argument("--expected-predictions", required=True, type=Path)
    parser.add_argument("--atol", type=float, default=1e-12)
    parser.add_argument("--rtol", type=float, default=1e-12)
    args = parser.parse_args(argv)
    if sys.version_info[:2] != (3, 13):
        parser.error("Model packaging requires Python 3.13; no pickle was created")
    if args.atol < 0 or args.rtol < 0 or not all(__import__("math").isfinite(v) for v in [args.atol, args.rtol]):
        parser.error("Tolerances must be finite and nonnegative")

    import cloudpickle
    if __package__:
        from . import portable_predict
    else:
        import portable_predict

    bundle_dir = args.bundle.resolve()
    output_path = args.output.resolve()
    feature_path = args.test_features.resolve(strict=True)
    expected_path = args.expected_predictions.resolve(strict=True)
    bundle = portable_predict.load_bundle(bundle_dir)
    predictor = portable_predict.make_predict(bundle["components"], bundle["weights"])
    cloudpickle.register_pickle_by_value(portable_predict)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = output_path.parent / "packaging_report.json"
    report = {
        "status": "failed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "bundle": str(bundle_dir),
        "bundle_manifest_sha256": _hash_file(bundle_dir / "bundle.json"),
        "model_output": str(output_path),
        "test_features": str(feature_path),
        "test_features_sha256": _hash_file(feature_path),
        "expected_predictions": str(expected_path),
        "expected_predictions_sha256": _hash_file(expected_path),
        "builder_runtime": _versions(),
        "metadata_manifest": str(bundle_dir / "bundle.json"),
        "atol": args.atol,
        "rtol": args.rtol,
    }
    try:
        with tempfile.TemporaryDirectory(prefix=".package-", dir=output_path.parent) as staging:
            candidate = Path(staging) / "model.pkl"
            with candidate.open("wb") as stream:
                cloudpickle.dump(predictor, stream, protocol=5)
            environment = os.environ.copy()
            environment.pop("PYTHONPATH", None)
            environment.pop("PYTHONHOME", None)
            environment.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
            started = time.perf_counter()
            process = subprocess.run(
                [sys.executable, "-I", "-c", _CLEAN_VERIFY, str(candidate), str(feature_path),
                 str(expected_path), str(args.atol), str(args.rtol)],
                cwd="/tmp", env=environment, capture_output=True, text=True, timeout=600,
            )
            report["clean_subprocess_wall_seconds"] = time.perf_counter() - started
            result_lines = [line for line in process.stdout.splitlines() if line.startswith("PORTABLE_PACKAGING_RESULT=")]
            if not result_lines:
                raise RuntimeError("Clean verification emitted no result: " + process.stderr[-4000:])
            result = json.loads(result_lines[-1].split("=", 1)[1])
            report["clean_verification"] = result
            if process.returncode != 0 or result.get("status") != "passed":
                raise RuntimeError("Clean verification failed: " + result.get("error", "resource limit or subprocess failure"))
            report["model_sha256"] = _hash_file(candidate)
            report["model_bytes"] = candidate.stat().st_size
            candidate.replace(output_path)
            report["status"] = "passed"
    except Exception as error:
        report["error"] = type(error).__name__ + ": " + str(error)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(report_path), "model": str(output_path) if report["status"] == "passed" else None}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
