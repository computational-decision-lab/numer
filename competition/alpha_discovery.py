"""Registry, coverage audit, and bounded feature generation for Alpha discovery.

This module is deliberately a research boundary.  It does not choose a model,
open a holdout, upload a pickle, submit predictions, or alter the live
Champion.  It records hypotheses before execution and keeps the distinction
between the complete Unity feature universe and the subset materialized by a
temporal tile experiment.

The first executable family uses causal temporal transforms already supported
by ``historical_feature_factory``.  Horizon labels are explicit in output
column names so a 4-week input lookback cannot be confused with a 60-day
official prediction target.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.historical_feature_factory import _update_staleness_for_block, transform_history


VERSION = "multi-horizon-alpha-discovery-v1"
REGISTRY_VERSION = "alpha-registry-v1"
DEFAULT_HORIZONS = (4, 13, 26, 52, 104)
DEFAULT_EXPERIMENT_ID = "unity_multi_horizon_alpha_v1_round1"
ALPHA_STATUSES = (
    "PROPOSED",
    "RESEARCH",
    "VALIDATED",
    "REJECTED",
    "SHADOW",
    "PRODUCTION",
)
ALPHA_CONTRACT_STATUSES = (
    "READY",
    "BLOCKED_DATA_CONTRACT",
    "DEFERRED",
)
ALPHA_DATA_AVAILABILITY = (
    "UNVERIFIED",
    "VERIFIED",
    "BLOCKED",
)
ALPHA_SELECTION_DECISIONS = (
    "PENDING",
    "RETAIN_FOR_RESEARCH",
    "REJECTED",
    "BLOCKED_DATA_CONTRACT",
)
ALPHA_MULTIPLE_TESTING_STATUSES = (
    "NOT_RUN",
    "PRE_REGISTERED",
    "ADJUSTED",
)
ALPHA_PRODUCTION_STATUSES = (
    "NOT_PRODUCTION",
    "SHADOW",
    "PRODUCTION",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _feature_manifest_features(path: str | Path, feature_set: str) -> list[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    values = payload.get("feature_sets", {}).get(feature_set)
    if not isinstance(values, list) or not values:
        raise ValueError(f"feature set {feature_set!r} is missing or empty in {path}")
    return [str(value) for value in values]


def _parquet_columns(path: str | Path) -> list[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("pyarrow is required for feature coverage audits") from exc
    return list(pq.ParquetFile(path).schema.names)


def _temporal_base_features(path: str | Path) -> list[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    values: list[str] = []
    for chunk in payload.get("chunks", []):
        values.extend(str(value) for value in chunk.get("base_features", []))
    if not values:
        values = [str(value) for value in payload.get("base_features", [])]
    return list(dict.fromkeys(values))


def audit_feature_universe(
    *,
    feature_manifest: str | Path,
    input_parquet: str | Path,
    temporal_manifest: str | Path | None = None,
    feature_set: str = "medium",
    excluded_features: Iterable[str] = ("feature_country",),
) -> dict[str, Any]:
    """Explain whether a feature limitation is metadata, raw schema, or tiles.

    The result distinguishes three sets:

    * declared: fields in the official feature manifest;
    * raw_numeric: declared fields present in the source parquet and not
      excluded from numeric transforms;
    * temporal_materialized: fields represented by the supplied temporal tile
      manifest.
    """
    manifest_path = Path(feature_manifest)
    input_path = Path(input_parquet)
    declared = _feature_manifest_features(manifest_path, feature_set)
    excluded = {str(value) for value in excluded_features}
    columns = set(_parquet_columns(input_path))
    raw_present = [feature for feature in declared if feature in columns]
    raw_numeric = [feature for feature in raw_present if feature not in excluded]
    raw_missing = [feature for feature in declared if feature not in columns]
    temporal_materialized: list[str] = []
    temporal_path = None
    if temporal_manifest is not None:
        temporal_path = Path(temporal_manifest)
        temporal_materialized = _temporal_base_features(temporal_path)
    temporal_set = set(temporal_materialized)
    not_materialized = [feature for feature in raw_numeric if feature not in temporal_set]
    materialized_not_raw = [feature for feature in temporal_materialized if feature not in columns]
    return {
        "version": VERSION,
        "created_utc": _utc_now(),
        "feature_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "feature_set": feature_set,
        },
        "input": {
            "path": str(input_path),
            "sha256": sha256_file(input_path),
            "schema_column_count": len(columns),
        },
        "temporal_manifest": (
            {"path": str(temporal_path), "sha256": sha256_file(temporal_path)}
            if temporal_path is not None
            else None
        ),
        "excluded_features": sorted(excluded),
        "counts": {
            "declared": len(declared),
            "raw_present": len(raw_present),
            "raw_numeric": len(raw_numeric),
            "raw_missing": len(raw_missing),
            "temporal_materialized": len(temporal_set),
            "raw_numeric_not_materialized": len(not_materialized),
            "temporal_not_in_raw": len(materialized_not_raw),
        },
        "declared_features": declared,
        "raw_present_features": raw_present,
        "raw_numeric_features": raw_numeric,
        "raw_missing_features": raw_missing,
        "temporal_materialized_features": sorted(temporal_set),
        "raw_numeric_not_materialized_features": not_materialized,
        "temporal_not_in_raw_features": materialized_not_raw,
        "interpretation": (
            "The temporal experiment is a bounded materialization subset; it is "
            "not evidence that the official feature set contains only that many fields."
        ),
    }


@dataclass(frozen=True)
class AlphaSpec:
    """Pre-registered, auditable Alpha hypothesis."""

    alpha_id: str
    family: str
    horizon_weeks: int | None
    source: str
    transform: str
    hypothesis: str
    feature_template: str
    official_target: str = "target_jupiter_60"
    experiment_id: str = DEFAULT_EXPERIMENT_ID
    status: str = "PROPOSED"
    feature_scope: str = "eligible Unity numeric features"
    notes: str = ""
    created_utc: str = ""
    contract_status: str = "READY"
    selection_eligible: bool = False
    data_availability: str = "UNVERIFIED"
    coverage: float | None = None
    model_configuration: dict[str, Any] = field(default_factory=dict)
    oof_results: dict[str, Any] = field(default_factory=dict)
    ncorr: float | None = None
    nbmc: float | None = None
    nmmc: float | None = None
    confidence_intervals: dict[str, Any] = field(default_factory=dict)
    time_block_stability: dict[str, Any] = field(default_factory=dict)
    model_correlation: float | None = None
    incremental_contribution: float | None = None
    multiple_testing_status: str = "NOT_RUN"
    selection_decision: str = "PENDING"
    rejection_reason: str = ""
    production_status: str = "NOT_PRODUCTION"

    def __post_init__(self) -> None:
        if self.status not in ALPHA_STATUSES:
            raise ValueError(f"unknown Alpha status: {self.status}")
        if self.horizon_weeks is not None and self.horizon_weeks < 1:
            raise ValueError("horizon_weeks must be positive or None")
        if self.contract_status not in ALPHA_CONTRACT_STATUSES:
            raise ValueError(f"unknown Alpha contract status: {self.contract_status}")
        if self.selection_eligible:
            raise ValueError("Alpha registry records must remain selection_eligible=false")
        if self.data_availability not in ALPHA_DATA_AVAILABILITY:
            raise ValueError(f"unknown Alpha data availability: {self.data_availability}")
        if self.coverage is not None and not 0.0 <= float(self.coverage) <= 1.0:
            raise ValueError("Alpha coverage must be between 0 and 1")
        for name, value in (
            ("ncorr", self.ncorr),
            ("nbmc", self.nbmc),
            ("nmmc", self.nmmc),
            ("model_correlation", self.model_correlation),
            ("incremental_contribution", self.incremental_contribution),
        ):
            if value is not None and not np.isfinite(float(value)):
                raise ValueError(f"Alpha {name} must be finite when supplied")
        if self.multiple_testing_status not in ALPHA_MULTIPLE_TESTING_STATUSES:
            raise ValueError(f"unknown Alpha multiple-testing status: {self.multiple_testing_status}")
        if self.selection_decision not in ALPHA_SELECTION_DECISIONS:
            raise ValueError(f"unknown Alpha selection decision: {self.selection_decision}")
        if self.production_status not in ALPHA_PRODUCTION_STATUSES:
            raise ValueError(f"unknown Alpha production status: {self.production_status}")
        if self.status == "REJECTED" and not self.rejection_reason.strip():
            raise ValueError("rejected Alpha records require a rejection_reason")
        if self.selection_decision == "REJECTED" and not self.rejection_reason.strip():
            raise ValueError("rejected Alpha selection decisions require a rejection_reason")
        if self.status == "PRODUCTION" and self.production_status != "PRODUCTION":
            raise ValueError("PRODUCTION lifecycle status requires production_status=PRODUCTION")
        if self.production_status == "PRODUCTION" and self.status != "PRODUCTION":
            raise ValueError("production_status=PRODUCTION requires PRODUCTION lifecycle status")
        if self.nmmc is not None and self.data_availability != "VERIFIED":
            raise ValueError("official NMMC evidence requires verified data availability")
        if not self.created_utc:
            object.__setattr__(self, "created_utc", _utc_now())


class AlphaRegistry:
    """Small JSON registry with deterministic identity and append-only intent."""

    def __init__(self, records: Iterable[AlphaSpec] = ()) -> None:
        self._records: dict[str, AlphaSpec] = {}
        for record in records:
            self.add(record)

    @staticmethod
    def make_id(
        *,
        family: str,
        horizon_weeks: int | None,
        source: str,
        transform: str,
        feature_template: str,
        experiment_id: str,
    ) -> str:
        payload = {
            "family": family,
            "horizon_weeks": horizon_weeks,
            "source": source,
            "transform": transform,
            "feature_template": feature_template,
            "experiment_id": experiment_id,
        }
        return "alpha_" + _canonical_hash(payload)[:16]

    def add(self, record: AlphaSpec) -> None:
        existing = self._records.get(record.alpha_id)
        if existing is not None and existing != record:
            raise ValueError(f"Alpha ID collision with different payload: {record.alpha_id}")
        self._records[record.alpha_id] = record

    def update_status(
        self,
        alpha_id: str,
        status: str,
        *,
        notes: str | None = None,
        rejection_reason: str | None = None,
    ) -> None:
        if status not in ALPHA_STATUSES:
            raise ValueError(f"unknown Alpha status: {status}")
        if status == "PRODUCTION":
            raise ValueError("production status requires the explicit promotion gate")
        current = self._records[alpha_id]
        if current.status == "PRODUCTION":
            raise ValueError("production registry records are immutable")
        resolved_rejection = current.rejection_reason if rejection_reason is None else rejection_reason
        if status == "REJECTED" and not resolved_rejection.strip():
            raise ValueError("rejected Alpha status requires a rejection_reason")
        self._records[alpha_id] = AlphaSpec(
            **{
                **asdict(current),
                "status": status,
                "notes": current.notes if notes is None else notes,
                "rejection_reason": resolved_rejection,
            }
        )

    def update_evidence(self, alpha_id: str, **evidence: Any) -> None:
        """Attach deterministic evidence without making it selection-eligible.

        Evidence is kept on the registry record so reports can join a
        hypothesis to its OOF and scoring artifacts.  This method does not
        authorize production, submission or Champion replacement; callers
        must still pass the record through the quality and promotion gates.
        """
        current = self._records[alpha_id]
        allowed = {
            "data_availability",
            "coverage",
            "model_configuration",
            "oof_results",
            "ncorr",
            "nbmc",
            "nmmc",
            "confidence_intervals",
            "time_block_stability",
            "model_correlation",
            "incremental_contribution",
            "multiple_testing_status",
            "selection_decision",
            "rejection_reason",
            "notes",
        }
        unknown = sorted(set(evidence).difference(allowed))
        if unknown:
            raise ValueError(f"unknown Alpha evidence fields: {unknown}")
        payload = asdict(current)
        payload.update(evidence)
        payload["selection_eligible"] = False
        self._records[alpha_id] = AlphaSpec(**payload)

    def records(self) -> list[AlphaSpec]:
        return sorted(self._records.values(), key=lambda row: row.alpha_id)

    def to_payload(self, *, provenance: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "registry_version": REGISTRY_VERSION,
            "created_utc": _utc_now(),
            "provenance": provenance or {},
            "status_vocabulary": list(ALPHA_STATUSES),
            "records": [asdict(record) for record in self.records()],
        }

    def write(self, path: str | Path, *, provenance: dict[str, Any] | None = None) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.to_payload(provenance=provenance), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def read(cls, path: str | Path) -> "AlphaRegistry":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("registry_version") != REGISTRY_VERSION:
            raise ValueError(f"unsupported registry version: {payload.get('registry_version')}")
        return cls(AlphaSpec(**row) for row in payload.get("records", []))


def _spec(
    *,
    family: str,
    horizon: int | None,
    source: str,
    transform: str,
    hypothesis: str,
    feature_template: str,
    experiment_id: str,
    notes: str = "",
    feature_scope: str = "eligible Unity numeric features",
    contract_status: str = "READY",
) -> AlphaSpec:
    alpha_id = AlphaRegistry.make_id(
        family=family,
        horizon_weeks=horizon,
        source=source,
        transform=transform,
        feature_template=feature_template,
        experiment_id=experiment_id,
    )
    return AlphaSpec(
        alpha_id=alpha_id,
        family=family,
        horizon_weeks=horizon,
        source=source,
        transform=transform,
        hypothesis=hypothesis,
        feature_template=feature_template,
        experiment_id=experiment_id,
        feature_scope=feature_scope,
        notes=notes,
        created_utc=_utc_now(),
        contract_status=contract_status,
        data_availability=("BLOCKED" if contract_status == "BLOCKED_DATA_CONTRACT" else "UNVERIFIED"),
    )


def build_stage1_registry(
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    experiment_id: str = DEFAULT_EXPERIMENT_ID,
) -> AlphaRegistry:
    """Create a bounded temporal/trend/stability registry.

    This is a hypothesis registry, not a Cartesian feature generator.  The
    first round contains one raw control and one hypothesis per horizon for
    each executable family.  Cross-family interactions are explicitly
    deferred until single-family evidence exists.
    """
    registry = AlphaRegistry()
    registry.add(
        _spec(
            family="control",
            horizon=None,
            source="Unity",
            transform="raw_level",
            feature_template="{feature}",
            hypothesis="Raw Unity levels establish the same-support control.",
            experiment_id=experiment_id,
            notes="Control only; never promoted on historical score alone.",
        )
    )
    for horizon in horizons:
        registry.add(
            _spec(
                family="temporal",
                horizon=horizon,
                source="Unity",
                transform="hist_rank",
                feature_template=f"{{feature}}__hist_rank_{horizon}w",
                hypothesis=(
                    f"A security's own trailing {horizon}-week percentile may contain "
                    "information beyond its current cross-sectional level."
                ),
                experiment_id=experiment_id,
            )
        )
        short = max(1, horizon // 4)
        registry.add(
            _spec(
                family="trend_momentum",
                horizon=horizon,
                source="Unity",
                transform="mean_delta",
                feature_template=f"{{feature}}__mean_delta_{short}_{horizon}w",
                hypothesis=(
                    f"The trailing {short}-week versus {horizon}-week mean difference "
                    "may capture a causal change in feature direction."
                ),
                experiment_id=experiment_id,
            )
        )
        registry.add(
            _spec(
                family="temporal",
                horizon=horizon,
                source="Unity",
                transform="weeks_since_high",
                feature_template=f"{{feature}}__weeks_since_high_{horizon}w",
                hypothesis=(
                    f"Time since the trailing {horizon}-week high may distinguish "
                    "persistent strength from a temporary reversal."
                ),
                experiment_id=experiment_id,
            )
        )
    registry.add(
        _spec(
            family="stability_decay",
            horizon=None,
            source="Unity",
            transform="staleness",
            feature_template="{feature}__staleness_w",
            hypothesis=(
                "Feature freshness may add information, but feature-value staleness "
                "must not be interpreted as proven predictive decay."
            ),
            experiment_id=experiment_id,
        )
    )
    return registry


def build_multidimensional_registry(
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    experiment_id: str = "unity_multidimensional_alpha_v1",
) -> AlphaRegistry:
    """Pre-register the bounded six-family Alpha Discovery contract.

    This registry describes hypotheses and data prerequisites; it does not
    materialize a Cartesian feature grid or imply that any row is predictive.
    Families whose point-in-time inputs are absent are retained as explicit
    ``BLOCKED_DATA_CONTRACT`` records so they cannot be mistaken for executed
    candidates.  Every record remains selection-ineligible by construction.
    """
    horizons = tuple(dict.fromkeys(int(value) for value in horizons))
    if not horizons or any(value < 1 for value in horizons):
        raise ValueError("horizons must contain positive integers")
    registry = AlphaRegistry()
    registry.add(
        _spec(
            family="control",
            horizon=None,
            source="Unity",
            transform="raw_level",
            feature_template="{feature}",
            hypothesis="Raw Unity levels establish the same-support control.",
            experiment_id=experiment_id,
            notes="Control only; never promoted on historical score alone.",
        )
    )

    temporal = (
        ("hist_rank", "own-history percentile rank", "A security's own trailing state may add information beyond its current level."),
        ("rolling_mean", "causal rolling mean", "A smoothed level may reduce observation noise at the selected input horizon."),
        ("rolling_std", "causal rolling standard deviation", "Recent feature variability may distinguish stable from unstable states."),
        ("weeks_since_high", "weeks since trailing high", "Distance from a recent high may distinguish persistence from reversal."),
        ("weeks_since_low", "weeks since trailing low", "Distance from a recent low may capture recovery or renewed weakness."),
    )
    for horizon in horizons:
        for transform, label, hypothesis in temporal:
            registry.add(
                _spec(
                    family="temporal",
                    horizon=horizon,
                    source="Unity",
                    transform=transform,
                    feature_template=f"{{feature}}__{transform}_{horizon}w",
                    hypothesis=f"{hypothesis} Horizon: {horizon} weeks.",
                    experiment_id=experiment_id,
                    notes="Causal feature factory contract; predictive status remains RESEARCH until mature OOF evidence exists.",
                )
            )

    trend = (
        ("mean_delta", "short versus long mean difference", "A change in the recent mean relative to the long mean may capture direction."),
        ("slope", "causal trend slope", "A causal slope may distinguish improving from deteriorating feature states."),
        ("acceleration", "short versus long slope difference", "A slope change may identify acceleration or deceleration."),
        ("reversal", "slope-sign reversal", "A sign change between short and long slopes may identify a reversal."),
        ("persistence", "directional persistence", "A persistent direction may be more reliable than a single observation."),
    )
    for horizon in horizons:
        short = max(1, horizon // 4)
        for transform, label, hypothesis in trend:
            registry.add(
                _spec(
                    family="trend_momentum",
                    horizon=horizon,
                    source="Unity",
                    transform=transform,
                    feature_template=f"{{feature}}__{transform}_{short}_{horizon}w" if transform in {"mean_delta", "acceleration", "reversal"} else f"{{feature}}__{transform}_{horizon}w",
                    hypothesis=f"{hypothesis} Horizon: {horizon} weeks.",
                    experiment_id=experiment_id,
                    notes="Bounded hypothesis; no unrestricted interaction search.",
                )
            )

    for transform, hypothesis in (
        ("revenue_qoq", "Quarter-over-quarter revenue change may expose a recent operating inflection."),
        ("revenue_yoy", "Year-over-year revenue growth may capture operating growth beyond current Unity fields."),
        ("revenue_growth_acceleration", "The change in revenue growth across reported periods may distinguish acceleration from deceleration."),
        ("gross_profit_yoy", "Gross-profit growth may add information beyond anonymous Unity fields."),
        ("gross_margin_change", "Gross-margin change may help distinguish high-quality growth from growth with deteriorating unit economics."),
        ("operating_cash_flow_ttm", "Trailing-twelve-month operating cash flow may measure cash support for reported growth."),
        ("free_cash_flow_ttm", "Trailing-twelve-month free cash flow may add an investment-adjusted cash-generation signal."),
        ("accrual_quality", "Accrual quality may identify divergence between reported earnings and cash generation."),
        ("earnings_guidance_change", "A point-in-time guidance change may provide event-driven information about management expectations."),
    ):
        registry.add(
            _spec(
                family="fundamental",
                horizon=None,
                source="SEC",
                transform=transform,
                feature_template=f"sec__{transform}",
                hypothesis=hypothesis,
                experiment_id=experiment_id,
                feature_scope="Classic-wide point-in-time SEC mapping required",
                contract_status="BLOCKED_DATA_CONTRACT",
                notes="Blocked until historical ticker/CIK, filing availability and delisted-security coverage are audited.",
            )
        )

    for transform, hypothesis in (
        ("dispersion", "Cross-sectional dispersion may identify environments where stock-level signals differ in reliability."),
        ("breadth", "Market breadth may condition the usefulness of cross-sectional Alpha."),
        ("correlation", "Market correlation concentration may identify crowded versus dispersed states."),
        ("drift", "Feature-mean drift may identify a changing market state."),
    ):
        registry.add(
            _spec(
                family="market_state",
                horizon=None,
                source="Unity",
                transform=f"market_{transform}",
                feature_template=f"market__{transform}",
                hypothesis=hypothesis,
                experiment_id=experiment_id,
                feature_scope="date-level Unity source panel",
                notes="State variable is a diagnostic until a fresh mature shadow period confirms conditional value.",
            )
        )

    for transform, hypothesis in (
        ("peer_rank", "Point-in-time peer-relative position may add information beyond absolute feature levels."),
        ("sector_rank", "Point-in-time sector-relative position may capture within-sector leadership."),
        ("relative_growth", "Relative growth versus a point-in-time peer group may identify improving firms."),
    ):
        registry.add(
            _spec(
                family="cross_sectional",
                horizon=None,
                source="Unity/Classification",
                transform=transform,
                feature_template=f"{{feature}}__{transform}",
                hypothesis=hypothesis,
                experiment_id=experiment_id,
                feature_scope="Point-in-time sector/peer map required",
                contract_status="BLOCKED_DATA_CONTRACT",
                notes="Current-era rank normalization is not accepted as sector/peer Alpha without a historical group map.",
            )
        )

    for transform, hypothesis in (
        ("staleness", "Feature-value freshness may contain information about signal availability."),
        ("rolling_volatility", "Feature volatility may distinguish reliable from unstable observations."),
        ("missing_rate", "Recent missingness may identify information quality differences."),
    ):
        registry.add(
            _spec(
                family="stability_decay",
                horizon=None,
                source="Unity",
                transform=transform,
                feature_template=f"{{feature}}__{transform}",
                hypothesis=hypothesis,
                experiment_id=experiment_id,
                notes="Value staleness is not itself proof that predictive power has decayed.",
            )
        )

    adjacent_pairs = tuple(zip(horizons[:-1], horizons[1:]))
    for short_horizon, long_horizon in adjacent_pairs:
        registry.add(
            _spec(
                family="interaction",
                horizon=long_horizon,
                source="Unity",
                transform="adjacent_horizon_rank_pair",
                feature_template=f"{{feature}}__hist_rank_{short_horizon}w + {{feature}}__hist_rank_{long_horizon}w",
                hypothesis=(
                    f"The difference between {short_horizon}- and {long_horizon}-week own-history state may identify short-term change against long-term context."
                ),
                experiment_id=experiment_id,
                contract_status="DEFERRED",
                notes="Test only after the relevant single-horizon candidates have been evaluated on identical OOF support.",
            )
        )
    registry.add(
        _spec(
            family="interaction",
            horizon=None,
            source="Unity/Market State",
            transform="temporal_conditioned_on_market_state",
            feature_template="{temporal_feature} x {prior_market_state}",
            hypothesis="Market state may condition the incremental usefulness of a temporal feature family.",
            experiment_id=experiment_id,
            feature_scope="Fresh mature cross-fitted temporal and market-state predictions required",
            contract_status="DEFERRED",
            notes="Do not update production weights from consumed-period bucket diagnostics.",
        )
    )
    registry.add(
        _spec(
            family="interaction",
            horizon=None,
            source="Unity/SEC",
            transform="temporal_complemented_by_fundamental",
            feature_template="{temporal_feature} + {pit_sec_feature}",
            hypothesis="PIT fundamental changes may complement anonymous Unity historical features.",
            experiment_id=experiment_id,
            feature_scope="Classic-wide PIT SEC mapping and independent OOF candidates required",
            contract_status="BLOCKED_DATA_CONTRACT",
            notes="No SEC feature enters an ensemble until ticker/CIK, filing-time and coverage contracts pass.",
        )
    )
    return registry


def _rename_transform_columns(
    transformed: pd.DataFrame,
    features: Sequence[str],
    horizon: int,
    *,
    short_window: int,
    include_staleness: bool,
) -> pd.DataFrame:
    renamed: dict[str, str] = {}
    for feature in features:
        renamed[f"{feature}__hist_rank_52w"] = f"{feature}__hist_rank_{horizon}w"
        renamed[f"{feature}__mean_delta_13_52w"] = (
            f"{feature}__mean_delta_{short_window}_{horizon}w"
        )
        renamed[f"{feature}__weeks_since_high_52w"] = (
            f"{feature}__weeks_since_high_{horizon}w"
        )
        if include_staleness:
            renamed[f"{feature}__staleness_w"] = f"{feature}__staleness_w"
    return transformed.rename(columns=renamed)


def generate_multi_horizon_features(
    frame: pd.DataFrame,
    features: Sequence[str],
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    id_col: str = "numerai_ticker",
    date_col: str = "date",
    backend: str = "auto",
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Append causal rank, trend proxy, high-distance and staleness features.

    ``transform_history`` remains the reference implementation.  Each horizon
    is evaluated against the same input frame, and columns are renamed with
    their actual horizon so downstream experiments can select one family at a
    time.  The result is sorted by ``id_col`` and ``date_col``, matching the
    existing factory contract.
    """
    features = list(features)
    horizons = list(dict.fromkeys(int(value) for value in horizons))
    if not features or len(set(features)) != len(features):
        raise ValueError("features must be nonempty and unique")
    if not horizons or any(value < 1 for value in horizons):
        raise ValueError("horizons must contain positive integers")
    missing = sorted(set([id_col, date_col, *features]).difference(frame.columns))
    if missing:
        raise ValueError(f"frame is missing columns: {missing}")
    result = frame.copy()
    result[date_col] = pd.to_datetime(result[date_col], utc=True, errors="raise")
    if result[[id_col, date_col]].duplicated().any():
        raise ValueError("frame contains duplicate id/date keys")
    result = result.sort_values([id_col, date_col], kind="mergesort").reset_index(drop=True)
    source = result[[id_col, date_col, *features]]
    for horizon in horizons:
        short_window = max(1, horizon // 4)
        effective_min_periods = horizon if min_periods is None else min(min_periods, horizon)
        transformed = transform_history(
            source,
            features,
            id_col=id_col,
            date_col=date_col,
            short_window=short_window,
            long_window=horizon,
            min_periods=effective_min_periods,
            backend=backend,
        )
        transformed = _rename_transform_columns(
            transformed,
            features,
            horizon,
            short_window=short_window,
            include_staleness=horizon == horizons[0],
        )
        generated = []
        for feature in features:
            generated.extend(
                [
                    f"{feature}__hist_rank_{horizon}w",
                    f"{feature}__mean_delta_{short_window}_{horizon}w",
                    f"{feature}__weeks_since_high_{horizon}w",
                ]
            )
        if horizon == horizons[0]:
            generated.extend(f"{feature}__staleness_w" for feature in features)
        overlap = set(generated).intersection(result.columns)
        if overlap:
            raise ValueError(f"generated columns already exist: {sorted(overlap)[:5]}")
        result = pd.concat([result, transformed[generated].reset_index(drop=True)], axis=1)
    return result


def extract_multi_horizon_sample(
    *,
    source_parquet: str | Path,
    sample_parquet: str | Path,
    output_parquet: str | Path,
    features: Sequence[str],
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    id_col: str = "numerai_ticker",
    date_col: str = "date",
    sample_id_col: str = "id",
    sample_date_col: str = "date",
    backend: str = "auto",
    dates_per_chunk: int = 52,
    history_start: str | None = None,
    history_end: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compute causal features on a full panel and retain only sample keys.

    ``sample_parquet`` may be a sparse research support (for example the
    existing every-fourth-era scale table).  The rolling windows are computed
    from ``source_parquet`` before filtering, so short horizons are not
    accidentally evaluated on sparse sample dates.  Output contains
    ``numerai_ticker``, ``date`` and all generated columns; raw labels remain
    in the immutable sample file and can be joined by the caller.
    """
    source_path = Path(source_parquet)
    sample_path = Path(sample_parquet)
    output_path = Path(output_parquet)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing output: {output_path}")
    features = list(features)
    horizons = list(dict.fromkeys(int(value) for value in horizons))
    if not features or not horizons:
        raise ValueError("features and horizons must be nonempty")
    if dates_per_chunk < 1:
        raise ValueError("dates_per_chunk must be positive")

    sample_columns = [sample_id_col, sample_date_col]
    sample = pd.read_parquet(sample_path, columns=sample_columns)
    if sample_id_col not in sample.columns or sample_date_col not in sample.columns:
        raise ValueError("sample parquet must contain id and date columns")
    sample[sample_date_col] = pd.to_datetime(sample[sample_date_col], utc=True, errors="raise")
    sample[id_col] = sample[sample_id_col].astype(str).str.split(":", n=1).str[1]
    if sample[id_col].isna().any():
        raise ValueError("unable to derive sample numerai_ticker from id")
    sample = sample.rename(columns={sample_date_col: date_col})
    if sample[[id_col, date_col]].duplicated().any():
        raise ValueError("sample parquet contains duplicate id/date keys")
    sample_lookup = {
        date: set(group[id_col].astype(str))
        for date, group in sample.groupby(date_col, sort=False)
    }
    sample_dates = pd.DatetimeIndex(sorted(sample_lookup)).tz_convert("UTC")

    source_file = pq.ParquetFile(source_path)
    source_columns = set(source_file.schema.names)
    missing = sorted(set([id_col, date_col, *features]).difference(source_columns))
    if missing:
        raise ValueError(f"source parquet is missing requested columns: {missing}")
    raw_dates = pq.read_table(source_path, columns=[date_col]).column(date_col).unique().to_pylist()
    all_dates = pd.DatetimeIndex(pd.to_datetime(raw_dates, utc=True, errors="raise")).normalize()
    all_dates = all_dates.unique().sort_values()
    max_horizon = max(horizons)
    target_start = sample_dates[0]
    target_end = sample_dates[-1]
    parsed_start = pd.Timestamp(history_start) if history_start else target_start - pd.Timedelta(weeks=max_horizon)
    parsed_end = pd.Timestamp(history_end) if history_end else target_end
    if parsed_start.tzinfo is None:
        parsed_start = parsed_start.tz_localize("UTC")
    else:
        parsed_start = parsed_start.tz_convert("UTC")
    if parsed_end.tzinfo is None:
        parsed_end = parsed_end.tz_localize("UTC")
    else:
        parsed_end = parsed_end.tz_convert("UTC")
    process_dates = all_dates[(all_dates >= parsed_start.normalize()) & (all_dates <= parsed_end.normalize())]
    if len(process_dates) == 0:
        raise ValueError("history range selects no source dates")
    output_dates = set(sample_dates).intersection(set(process_dates))
    if not output_dates:
        raise ValueError("sample dates do not overlap selected source dates")

    generated_columns: list[str] = []
    for horizon in horizons:
        short = max(1, horizon // 4)
        generated_columns.extend(
            [f"{feature}__hist_rank_{horizon}w" for feature in features]
            + [f"{feature}__mean_delta_{short}_{horizon}w" for feature in features]
            + [f"{feature}__weeks_since_high_{horizon}w" for feature in features]
        )
    generated_columns.extend(f"{feature}__staleness_w" for feature in features)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and overwrite:
        output_path.unlink()
    writer: pq.ParquetWriter | None = None
    written_rows = 0
    blocks = 0
    source_date_type = source_file.schema_arrow.field(date_col).type
    staleness_states: dict[str, dict[object, tuple[float, int, int]]] = {
        feature: {} for feature in features
    }
    for block_index, offset in enumerate(range(0, len(process_dates), dates_per_chunk)):
        block_dates = process_dates[offset : offset + dates_per_chunk]
        block_start = block_dates[0]
        block_end = block_dates[-1]
        warmup_start = block_start - pd.Timedelta(weeks=max_horizon - 1)
        frame = pd.read_parquet(
            source_path,
            columns=[id_col, date_col, *features],
            filters=[
                (date_col, ">=", _date_filter_value_for_arrow(warmup_start, source_date_type)),
                (date_col, "<", _date_filter_value_for_arrow(block_end + pd.Timedelta(days=1), source_date_type)),
            ],
        )
        if frame.empty:
            continue
        transformed = generate_multi_horizon_features(
            frame,
            features,
            horizons=horizons,
            id_col=id_col,
            date_col=date_col,
            backend=backend,
        )
        transformed_date = pd.to_datetime(transformed[date_col], utc=True)
        process_mask = (transformed_date >= block_start) & (
            transformed_date < block_end + pd.Timedelta(days=1)
        )
        # ``transform_history`` has enough warmup for rolling windows, but
        # staleness can persist longer than a block. Carry that state across
        # blocks exactly as the temporal tile writer does.
        if block_index == 0:
            for feature in features:
                _update_staleness_for_block(
                    transformed,
                    feature,
                    staleness_states[feature],
                    id_col=id_col,
                    date_col=date_col,
                )
        else:
            state_mask = process_mask
            for feature in features:
                state_frame = transformed.loc[state_mask].reset_index(drop=True)
                _update_staleness_for_block(
                    state_frame,
                    feature,
                    staleness_states[feature],
                    id_col=id_col,
                    date_col=date_col,
                )
                transformed.loc[state_mask, f"{feature}__staleness_w"] = state_frame[
                    f"{feature}__staleness_w"
                ].to_numpy()
        emit_dates = output_dates.intersection(set(block_dates))
        mask = transformed_date.isin(emit_dates)
        if mask.any():
            selected = transformed.loc[mask, [id_col, date_col, *generated_columns]].copy()
            # Filter ticker membership within date to avoid carrying the full
            # cross-section when the sample is a sparse support.
            keep = np.zeros(len(selected), dtype=bool)
            for value, positions in selected.groupby(date_col, sort=False).indices.items():
                wanted = sample_lookup.get(value, set())
                if wanted:
                    positions = np.asarray(positions, dtype=np.int64)
                    keep[positions] = selected.iloc[positions][id_col].isin(wanted).to_numpy()
            selected = selected.loc[keep].sort_values([date_col, id_col], kind="mergesort")
            table = pa.Table.from_pandas(selected, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema, compression="zstd")
            elif not table.schema.equals(writer.schema, check_metadata=False):
                raise RuntimeError("multi-horizon output schema changed between blocks")
            writer.write_table(table)
            written_rows += len(selected)
            blocks += 1
        del frame, transformed

    if writer is not None:
        writer.close()
    if writer is None or written_rows != len(sample):
        if output_path.exists():
            output_path.unlink()
        raise RuntimeError(
            f"sample coverage mismatch: wrote {written_rows} rows, expected {len(sample)}"
        )
    manifest = {
        "version": VERSION,
        "created_utc": _utc_now(),
        "source": {"path": str(source_path), "sha256": sha256_file(source_path)},
        "sample": {"path": str(sample_path), "sha256": sha256_file(sample_path)},
        "output": {"path": str(output_path), "sha256": sha256_file(output_path), "rows": written_rows},
        "features": features,
        "horizons_weeks": horizons,
        "generated_columns": generated_columns,
        "history_start": process_dates[0].date().isoformat(),
        "history_end": process_dates[-1].date().isoformat(),
        "dates_per_chunk": dates_per_chunk,
        "blocks_written": blocks,
        "backend": backend,
        "point_in_time_rule": "full source panel current row and earlier rows for same ticker before sample filtering",
        "target": "target_jupiter_60",
        "selection_status": "research_sample_only",
    }
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def _date_filter_value_for_arrow(value: pd.Timestamp, arrow_type: Any) -> object:
    """Convert a UTC timestamp to a pyarrow-compatible parquet filter value."""
    import pyarrow.types as pat

    if pat.is_string(arrow_type) or pat.is_large_string(arrow_type):
        return value.strftime("%Y-%m-%d")
    if pat.is_date32(arrow_type) or pat.is_date64(arrow_type):
        return value.date()
    if pat.is_timestamp(arrow_type):
        return value.to_pydatetime() if arrow_type.tz else value.tz_localize(None).to_pydatetime()
    raise TypeError(f"unsupported parquet date type: {arrow_type}")


def render_coverage_report(audit: dict[str, Any]) -> str:
    counts = audit["counts"]
    lines = [
        "# Unity Feature Universe Coverage Report",
        "",
        f"Created UTC: `{audit['created_utc']}`",
        "",
        "This audit separates the official feature universe, raw parquet schema, and temporal feature tiles.",
        "",
        "| Layer | Count | Interpretation |",
        "|---|---:|---|",
        f"| Declared `{audit['feature_manifest']['feature_set']}` features | {counts['declared']} | Official manifest |",
        f"| Raw fields present | {counts['raw_present']} | Columns physically present in the source parquet |",
        f"| Raw numeric candidates | {counts['raw_numeric']} | Present fields after excluded categorical fields |",
        f"| Temporal materialized base features | {counts['temporal_materialized']} | Features represented in the supplied temporal tile manifest |",
        f"| Raw numeric not materialized in tiles | {counts['raw_numeric_not_materialized']} | Remaining candidates; not a data-universe limitation |",
        "",
        "## Conclusion",
        "",
        audit["interpretation"],
        "",
        "The first temporal benchmark intentionally processed a bounded feature block. Expanding it is an engineering/data-cost decision and must be followed by causal checks and pre-registered predictive experiments.",
        "",
        "## Provenance",
        "",
        f"- Feature manifest: `{audit['feature_manifest']['path']}` (SHA-256 `{audit['feature_manifest']['sha256']}`).",
        f"- Input parquet: `{audit['input']['path']}` (SHA-256 `{audit['input']['sha256']}`).",
    ]
    if audit.get("temporal_manifest"):
        lines.append(
            f"- Temporal manifest: `{audit['temporal_manifest']['path']}` (SHA-256 `{audit['temporal_manifest']['sha256']}`)."
        )
    return "\n".join(lines) + "\n"


def render_registry_report(registry: AlphaRegistry) -> str:
    lines = [
        "# Alpha Quality Registry",
        "",
        "This registry records hypotheses before score-based selection. Status changes require an explicit experiment artifact; no record implies official NMMC.",
        "",
        "| Alpha ID | Family | Horizon | Transform | Source | Contract | Data | Coverage | NCORR | NBMC | NMMC | Decision | Status | Experiment |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in registry.records():
        horizon = "all" if row.horizon_weeks is None else str(row.horizon_weeks)
        coverage = "" if row.coverage is None else f"{row.coverage:.3f}"
        ncorr = "" if row.ncorr is None else f"{row.ncorr:.6f}"
        nbmc = "" if row.nbmc is None else f"{row.nbmc:.6f}"
        nmmc = "" if row.nmmc is None else f"{row.nmmc:.6f}"
        lines.append(
            f"| `{row.alpha_id}` | {row.family} | {horizon} | `{row.transform}` | {row.source} | `{row.contract_status}` | `{row.data_availability}` | {coverage} | {ncorr} | {nbmc} | {nmmc} | `{row.selection_decision}` | `{row.status}` | `{row.experiment_id}` |"
        )
    lines += [
        "",
        "## Governance",
        "",
        "- `PROPOSED` and `RESEARCH` candidates cannot enter production.",
        "- `VALIDATED` requires reproducible OOF evidence across chronological blocks; it is not a production authorization.",
        "- `SHADOW` records prospective predictions without automatic submission.",
        "- `PRODUCTION` requires explicit promotion approval and a passing runtime/coverage gate.",
        "- NBMC/BMC proxies remain separate from official NMMC.",
    ]
    return "\n".join(lines) + "\n"


def render_multidimensional_report(registry: AlphaRegistry) -> str:
    """Render a compact contract report grouped by Alpha family."""
    records = registry.records()
    families = sorted({record.family for record in records})
    lines = [
        "# Multi-Dimensional Alpha Discovery Registry",
        "",
        "This is a pre-registered research contract for the six Alpha families. It does not materialize an unrestricted Cartesian product and it cannot authorize upload, submission, staking or Champion replacement.",
        "",
        "| Family | Records | Contract status | Executed status | Selection eligible |",
        "|---|---:|---|---|---|",
    ]
    for family in families:
        subset = [record for record in records if record.family == family]
        contracts = sorted({record.contract_status for record in subset})
        statuses = sorted({record.status for record in subset})
        eligible = sorted({record.selection_eligible for record in subset})
        lines.append(
            f"| `{family}` | {len(subset)} | {', '.join(contracts)} | {', '.join(statuses)} | {', '.join(str(value).lower() for value in eligible)} |"
        )
    lines += [
        "",
        "## Governance",
        "",
        "- Every record is `selection_eligible=false` until a deterministic quality gate and a fresh mature shadow period pass.",
        "- `BLOCKED_DATA_CONTRACT` means the hypothesis is retained, but its required point-in-time input is absent or unverified.",
        "- `VALIDATED` remains a research status; production requires official scoring evidence and explicit approval.",
        "- BMC/NBMC is an offline benchmark proxy and is never reported as official NMMC.",
    ]
    return "\n".join(lines) + "\n"


def _parse_horizons(value: str) -> list[int]:
    horizons = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not horizons:
        raise argparse.ArgumentTypeError("horizons cannot be empty")
    if any(value < 1 for value in horizons):
        raise argparse.ArgumentTypeError("horizons must be positive")
    return list(dict.fromkeys(horizons))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="audit official/raw/temporal feature coverage")
    audit_parser.add_argument("--features", type=Path, required=True)
    audit_parser.add_argument("--input", type=Path, required=True)
    audit_parser.add_argument("--temporal-manifest", type=Path)
    audit_parser.add_argument("--feature-set", default="medium")
    audit_parser.add_argument("--output", type=Path, required=True)
    audit_parser.add_argument("--markdown", type=Path)

    plan_parser = subparsers.add_parser("plan", help="write a pre-registered stage-one Alpha registry")
    plan_parser.add_argument("--features", type=Path, required=True)
    plan_parser.add_argument("--feature-set", default="medium")
    plan_parser.add_argument("--experiment-id", default=DEFAULT_EXPERIMENT_ID)
    plan_parser.add_argument("--horizons", type=_parse_horizons, default=list(DEFAULT_HORIZONS))
    plan_parser.add_argument("--output", type=Path, required=True)
    plan_parser.add_argument("--markdown", type=Path)

    multidimensional_parser = subparsers.add_parser(
        "multidimensional-plan",
        help="write the six-family bounded Alpha Discovery registry",
    )
    multidimensional_parser.add_argument("--experiment-id", default="unity_multidimensional_alpha_v1")
    multidimensional_parser.add_argument("--horizons", type=_parse_horizons, default=list(DEFAULT_HORIZONS))
    multidimensional_parser.add_argument("--output", type=Path, required=True)
    multidimensional_parser.add_argument("--markdown", type=Path)

    smoke_parser = subparsers.add_parser("smoke", help="generate causal multi-horizon features on a fixture")
    smoke_parser.add_argument("--input", type=Path, required=True)
    smoke_parser.add_argument("--features", nargs="+", required=True)
    smoke_parser.add_argument("--horizons", type=_parse_horizons, default=list(DEFAULT_HORIZONS))
    smoke_parser.add_argument("--output", type=Path, required=True)
    smoke_parser.add_argument("--backend", choices=["auto", "reference", "binned_numba"], default="auto")

    extract_parser = subparsers.add_parser(
        "extract-sample",
        help="compute causal features from a full panel and retain sample keys",
    )
    extract_parser.add_argument("--source", type=Path, required=True)
    extract_parser.add_argument("--sample", type=Path, required=True)
    extract_parser.add_argument("--features", nargs="+", required=True)
    extract_parser.add_argument("--horizons", type=_parse_horizons, default=list(DEFAULT_HORIZONS))
    extract_parser.add_argument("--output", type=Path, required=True)
    extract_parser.add_argument("--backend", choices=["auto", "reference", "binned_numba"], default="auto")
    extract_parser.add_argument("--dates-per-chunk", type=int, default=52)
    extract_parser.add_argument("--history-start")
    extract_parser.add_argument("--history-end")
    extract_parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "audit":
        audit = audit_feature_universe(
            feature_manifest=args.features,
            input_parquet=args.input,
            temporal_manifest=args.temporal_manifest,
            feature_set=args.feature_set,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.markdown:
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text(render_coverage_report(audit), encoding="utf-8")
        print(json.dumps(audit["counts"], ensure_ascii=False))
        return 0
    if args.command == "plan":
        declared = _feature_manifest_features(args.features, args.feature_set)
        numeric = [feature for feature in declared if feature != "feature_country"]
        registry = build_stage1_registry(horizons=args.horizons, experiment_id=args.experiment_id)
        provenance = {
            "feature_manifest": str(args.features),
            "feature_manifest_sha256": sha256_file(args.features),
            "feature_set": args.feature_set,
            "declared_feature_count": len(declared),
            "numeric_feature_count": len(numeric),
            "horizons_weeks": args.horizons,
            "official_target": "target_jupiter_60",
            "selection_status": "pre_registered_only",
        }
        registry.write(args.output, provenance=provenance)
        if args.markdown:
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text(render_registry_report(registry), encoding="utf-8")
        print(json.dumps({"records": len(registry.records()), "output": str(args.output)}, ensure_ascii=False))
        return 0
    if args.command == "multidimensional-plan":
        registry = build_multidimensional_registry(
            horizons=args.horizons,
            experiment_id=args.experiment_id,
        )
        provenance = {
            "horizons_weeks": args.horizons,
            "official_target": "target_jupiter_60",
            "selection_status": "pre_registered_only",
            "selection_eligible": False,
            "scope": "six Alpha families; blocked data contracts retained explicitly",
        }
        registry.write(args.output, provenance=provenance)
        if args.markdown:
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text(render_multidimensional_report(registry), encoding="utf-8")
        print(json.dumps({"records": len(registry.records()), "output": str(args.output)}, ensure_ascii=False))
        return 0
    if args.command == "smoke":
        frame = pd.read_parquet(args.input)
        result = generate_multi_horizon_features(
            frame,
            args.features,
            horizons=args.horizons,
            backend=args.backend,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)
        print(json.dumps({"rows": len(result), "columns": len(result.columns), "output": str(args.output)}, ensure_ascii=False))
        return 0
    manifest = extract_multi_horizon_sample(
        source_parquet=args.source,
        sample_parquet=args.sample,
        output_parquet=args.output,
        features=args.features,
        horizons=args.horizons,
        backend=args.backend,
        dates_per_chunk=args.dates_per_chunk,
        history_start=args.history_start,
        history_end=args.history_end,
        overwrite=args.overwrite,
    )
    print(json.dumps({"rows": manifest["output"]["rows"], "output": str(args.output), "manifest": str(args.output) + ".manifest.json"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
