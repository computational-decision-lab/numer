# Numerai Classic Alpha Research

**English** · [简体中文](README.zh-CN.md)

This project helps quantitative researchers compare cross-sectional equity signals and helps maintainers reproduce candidate models and review their execution in live rounds. It asks which signals add reproducible predictive value beyond the public benchmark for Numerai Classic's Jupiter-60 target using information available at prediction time. The target spans 60 trading days. Validation combines chronological historical replay with snapshots of live-round predictions that can be scored after their labels mature.

## Quick start

Run the following commands from the repository root. The research environment uses Linux and Python 3.10. The Linux LightGBM wheel requires an OpenMP runtime such as `libgomp1` on Ubuntu. Hosted model packaging uses Python 3.13.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.txt
```

Create a multi-horizon research registry and validate an experiment plan. The commands write Markdown and JSON to a temporary directory. The second command reports `"valid": true` when the plan passes validation.

```bash
run_dir=$(mktemp -d)
python -m competition.alpha_discovery multidimensional-plan \
  --experiment-id local-demo --output "$run_dir/registry.json"
python -m competition.alpha_discovery_engine plan \
  --registry "$run_dir/registry.json" --experiment-id local-demo \
  --output "$run_dir/plan.json"
```

Use synthetic fixtures to check that features use only data available at prediction time, out-of-fold (OOF) records are valid, replay scoring is aligned, and shadow snapshots preserve their provenance. These tests run in a checkout without the research archives.

```bash
python -m pytest -q competition/tests/test_historical_feature_factory.py \
  competition/tests/test_oof_store.py competition/tests/test_unified_replay_audit.py \
  competition/tests/test_shadow_runner.py::test_shadow_snapshot_loader_checks_content_and_expected_provenance \
  competition/tests/test_shadow_runner.py::test_shadow_snapshot_loader_rejects_modified_prediction_file
```

## From data to predictions

```mermaid
flowchart TD
    U["Unity v6 features, labels and public benchmark"] --> D["Data contract and target maturity audit"]
    S["SEC filings, historical identifiers and release times"] --> P["Point-in-time mapping and coverage audit"]
    D --> F["Historical features by security and date"]
    F --> V["Chronological training and validation"]
    P -. candidate feature groups .-> V
    V --> O["Per-fold OOF predictions and data versions"]
    D --> E["Scoring on matched securities and dates"]
    O --> E
    E --> R["Per-era contribution, paired block bootstrap and research decisions"]
    R -. validated candidates .-> H["Live-round shadow predictions and snapshots"]
    H -. promotion criteria and approval .-> B["Model packaging and isolated inference checks"]
    B -. Hosted Model Upload .-> N["Numerai Classic"]
    N --> C["Read-only scorecard and settlement status"]
```

Independent Python modules expose the research and operations workflows as CLI commands. Pandas and NumPy handle cross-sectional and time-series operations. PyArrow reads and writes Parquet in batches. JSON manifests record the features, models, predictions and associated SHA-256 hashes. Research snapshots live on the filesystem. The quick start requires only the Python environment and checked-in source.

| Component and status | Implementation | Entry points and documentation |
| --- | --- | --- |
| Data contracts · Implemented | Aligns source panels by `numerai_ticker` and `date`, then checks feature sets, target coverage and previously used periods | [Data contract](config/tournament_contract.yaml) · [Target maturity](competition/target_maturity.py) · [Consumed periods](experiments/consumed_periods.yaml) |
| Historical features · Implemented, predictive value under study | Computes own-history ranks, 13/52-week mean differences, time since a high and signal staleness per security. Multi-horizon experiments support 4, 13, 26, 52 and 104 weeks, subject to history coverage | [Feature factory](competition/historical_feature_factory.py) · [Multi-horizon configuration](config/alpha_discovery/unity_multi_horizon_v1.yaml) |
| Training · Implemented, neural candidates experimental | Uses LightGBM as the tree baseline and Ridge as the linear control. PyTorch tabular networks and a TabM-style model are optional. Experiment configurations determine the chronological folds, embargoes and sampling | [Model factory](example-scripts/numerai/agents/code/modeling/utils/model_factory.py) · [Cross-validation](example-scripts/numerai/agents/code/modeling/utils/numerai_cv.py) |
| OOF and scoring · Offline implemented, settlement external | Stores predictions with versions, folds and provenance. Scores each era on matched `(id, date, era)` keys. The paired block bootstrap resamples adjacent eras together | [OOF store](docs/research/OOF_PREDICTION_STORE.md) · [Replay scoring](competition/unified_replay_audit.py) · [Neutralized scoring](competition/neutralized_scoring.py) |
| SEC fundamentals · Partially implemented | Audits historical ticker-to-CIK mappings, filing acceptance times, financial data versions and coverage. Mapping coverage at each prediction timestamp and incremental value across the full eligible universe remain unverified | [SEC pipeline audit](docs/audits/SEC_PIPELINE_AUDIT.md) · [Point-in-time feature contract](docs/research/PIT_FEATURE_STORE.md) |
| Shadow inference, packaging and monitoring · Implemented | Aligns incumbent and candidate predictions by security and date, saves snapshots with manifests, checks reference predictions in an isolated process, and reads submission and settlement records from Numerai | [Shadow inference](competition/run_prospective_shadow.py) · [Packaging](competition/package_model.py) · [Read-only scorecard](competition/live_scorecard.py) |

## Working with Numerai data

Full research runs use Numerai's Unity v6.0 files, with separate benchmark Parquet files for training and validation. Multi-horizon validation can use the checked-in feature manifest or a local copy specified by `NUMERAI_FEATURES_JSON`. Neutralized diagnostics also require neutralizer data that aligns exactly by date and security. Operators manage raw datasets, predictions, model weights and account snapshots locally. Use the official contract for the relevant round to confirm its target, opening time and scoring configuration. [Feature manifest](example-scripts/numerai/v6.0/features.json) · [Versioned research contract](config/tournament_contracts/unity_v6_research_20261105.yaml)

```text
.
├── competition/                          Research, scoring, shadow inference and packaging CLIs
│   └── tests/                            Main test suite
├── config/                               Data contracts, feature settings and experiment registries
├── experiments/                          Consumed periods and example training configurations
├── example-scripts/
│   ├── numerai/agents/                   Training entry point, models, evaluation and tests
│   └── signals/sec_fundamental/          SEC client, point-in-time features and validation
└── docs/                                 Design notes, research records and operations
```

Full runs also need the datasets under `storage/datasets/v6.0/` and any required archives under `local_research/` and `research-runs/`. Downloaded inputs, prepared panels and OOF or live-round predictions have separate lifecycles. Labeled OOF writes require an explicit target maturity cutoff. The key is `(date, numerai_ticker, model_id, model_version)`. Each record also carries a validation fold, experiment ID, data snapshot hash and feature schema hash. [OOF write contract](competition/oof_store.py)

Run the read-only contract audit to check data readiness. It locates the local manifest and Parquet files from the research contract and reports file presence and available date ranges.

```bash
run_dir=$(mktemp -d)
python -m competition.data_governance --root "$PWD" \
  --output "$run_dir/data-audit.json" --markdown "$run_dir/data-audit.md"
```

The full data preparer, `competition.build_full_data`, writes downloaded inputs and derived panels under `--data-dir` and checks for at least 10 GiB of free space. To run training on another machine, copy an example configuration and set the data and benchmark paths, output location and date ranges for the local environment. Run the training entry point from `example-scripts/numerai/`. [Data preparer](competition/build_full_data.py) · [Example training configuration](experiments/unity_tabm_smoke/config.json)

```bash
(cd example-scripts/numerai && python -m agents.code.modeling --help)
```

`python -m pytest -q` collects the root test suite from `competition/tests/`. Integration tests that exercise real data require local training panels and historical audit artifacts. The quick-start tests cover a source-only checkout. Neural model tests also require a separate CPU PyTorch installation that matches the environment. [Test configuration](pytest.ini)

## Research evidence

The November 23, 2026 replay matched 261 weekly eras from 2019 through 2023, with 534,528 records at 2,048 per era. The table reports means of per-era scores. BMC proxy estimates contribution relative to the public `lgbm_jupiter_60` benchmark. Official NMMC requires the Numerai Meta Model and the applicable round's official scoring inputs.

| Replay on matched samples | CORR | BMC proxy | BMC proxy, latest 200 eras |
| --- | ---: | ---: | ---: |
| Public benchmark | 0.039187 | 0.000000 | 0.000000 |
| Full-history K512 | 0.028776 | 0.007867 | 0.010899 |
| Weekly 2048 | 0.028488 | 0.004022 | 0.006437 |
| Matched-support residual candidate | 0.019342 | 0.008198 | 0.010170 |

Full-history K512 led Weekly 2048 by **+0.003845** in paired BMC proxy. The 95% interval from a 13-era block bootstrap was **[+0.001279, +0.006816]**, with the same direction in both folds. On 1,723,491 records covering the full cross-section, the difference was +0.003809. The interval for K512 versus the residual candidate crossed zero. This consumed development period supports comparisons between training recipes. Prospective lift, settled NMMC and a Top 1% rank each require corresponding live evidence. [Replay implementation](competition/unified_replay_audit.py) · [Consumed-period audit](docs/audits/CONSUMED_PERIODS_AUDIT.md)

**Known validation gap.** The replay's `validate_support` converts `id` and `date` to strings before checking for missing values. In a two-row synthetic frame, `None` passed the check when placed in either field. On November 23, the six registered input Parquet files reported zero nulls across row groups for the identifier, date and era columns they contained. Validate raw keys before converting types when introducing new prediction files. [Support validation](competition/unified_replay_audit.py)

## Shadow runs and release

1. Obtain a dated round contract and live data. Pass the round inputs, feature manifest, incumbent model identifier and candidate bundle to `competition.run_prospective_shadow`. It writes prediction Parquet files, manifests and a coverage comparison.
2. After the candidate passes promotion review, package it with `competition.package_model` under **Python 3.13**. It starts an isolated interpreter and checks prediction indices, value ranges, per-row error, runtime and memory against reference inputs and predictions. Use trusted model bundles.
3. For an upload that Numerai has already validated, `competition.activate_model_upload` checks the round, runtime, model slot and activation conditions. Activation requires the explicit `--activate` flag. The read-only scorecard uses `NUMERAI_MCP_AUTH` from the environment, a user-supplied `--model-name` and a local `--output` path. [Activation logic](competition/activate_model_upload.py) · [Promotion criteria](docs/operations/PRODUCTION_PROMOTION_GATE.md)

Establish lineage between a local candidate and a hosted submission by recording the bundle hash, prediction hash, round contract and submission identifier together. Assess prospective lift after target maturity.

## Operations, diagnostics and recovery

| Scenario | Observable evidence and recovery |
| --- | --- |
| Rerun data preparation | The preparer builds panels in a temporary directory and renames it on completion. On reruns it checks the source manifest, parameters, row counts and SHA-256 hashes. It preserves existing outputs when validation fails. Rebuild in a new directory. [Data preparer](competition/build_full_data.py) |
| SEC rate limits or transient network failures | Set `SEC_USER_AGENT` to an application name and a monitored contact email. The default request timeout is 30 seconds. The client retries on transient network errors, HTTP 429 and 5xx responses and honors `Retry-After`. Cache writes use temporary files in the same directory and atomic replacement. [SEC client](example-scripts/signals/sec_fundamental/sec_client.py) |
| Inspect inference cost | A November 19, 2026 packaging report recorded one local check of the weekly K512 model on 4,096 rows under Python 3.13.18 and LightGBM 4.7.0. Prediction took **3.37 seconds**, verification within the subprocess took **4.32 seconds**, peak RSS was **224.6 MiB**, and maximum absolute error was **0**. The packager records resource use and pass status for each check. [Packager](competition/package_model.py) |
| Recover an interrupted shadow run | Predictions and JSON manifests are written separately. Before reuse, verify that both exist and that security coverage, round, version and hashes match. Rerun incomplete snapshots in a new output directory. The scorecard distinguishes provisional and settled scores. [Snapshot checks](competition/shadow_challenger.py) · [Scorecard](competition/live_scorecard.py) |
| Work with account credentials | Offline research runs without credentials. The read-only scorecard and activation CLI read authentication from the environment. The activation gate checks the target, data version, runtime, assignment status and webhook conflicts. Store account scorecards in a restricted directory. [Activation gate](competition/model_upload_gate.py) |

The project runs as on-demand Python CLIs. Exit codes, JSON manifests, per-era scores and stdout provide the main diagnostics. The hybrid external submission channel remains a design item. End-to-end CI, a shared dependency lockfile, scheduled services, alerting and rehearsed backup and recovery remain open. Reproducing historical results requires backups of the corresponding data and model bundles alongside the source.

## Roadmap

- **Near term.** Check missing replay keys before conversion, use synthetic metadata for core tests in clean checkouts, identify integration tests that require research archives, and standardize portable data paths and dependency versions.
- **Medium term.** Track the bundle, prediction hash and selected submission by round, then evaluate prospective lift on matched securities after labels mature.
- **Long term.** Complete historical security mappings and SEC coverage audits. Use independent evidence across periods to decide which feature groups enter ensemble experiments and promotion review.

Contributions that add experiments should record the input version, training cutoff, validation folds, security coverage and paired results. [Component inventory](docs/architecture/COMPONENT_INVENTORY.md) · [Data governance](docs/data/DATA_GOVERNANCE.md) · [Research registry](docs/research/ALPHA_DISCOVERY_ENGINE.md)

This project incorporates upstream `example-scripts` code and local extensions. The upstream directory retains its MIT copyright and license notice. First-party research code has no separate root license declaration. [Upstream project](https://github.com/numerai/example-scripts) · [Upstream license](example-scripts/LICENSE.txt)
