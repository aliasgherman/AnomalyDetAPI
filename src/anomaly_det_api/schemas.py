"""Pydantic schemas shared by the API and (for serialization) tests.

The request/response shapes are deliberately generic so that future detection
types (e.g. trend-change detection on timeseries) can reuse the same envelope:
a ``DetectionRequest`` carries a series + detector selection, and a
``DetectionResponse`` carries records + per-detector diagnostics.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from anomaly_det_api.core.detectors import (
    DEFAULT_MIN_AGREE,
    DEFAULT_VOTE_THRESHOLD,
    DETECTOR_NAMES,
    WARMUP_RATIO,
    KPIDetectionResult,
)
from anomaly_det_api.core.trend_change import (
    DEFAULT_MIN_SIZE,
    DEFAULT_MODEL,
    DEFAULT_PENALTY,
    SEGMENT_SIGNIFICANCE_Z,
    TrendChangeResult,
)


class DetectionRequest(BaseModel):
    """Input for one detection call.

    ``series`` is a list of {timestamp, value} records (or a flat object with
    parallel lists). Future detectors plug in via ``detector_type`` without
    changing this envelope.
    """

    series: List[Dict[str, Any]] = Field(
        ..., description="Records with 'timestamp' and 'value' keys."
    )
    kpi: Optional[str] = Field(None, description="Label for the series.")
    detector_type: Literal["seasonal_anomaly", "trend_change"] = Field(
        "seasonal_anomaly",
        description=(
            "Detection algorithm: 'seasonal_anomaly' (point anomalies) or "
            "'trend_change' (PELT changepoints on the seasonal residual)."
        ),
    )
    detectors: Optional[List[str]] = Field(
        None,
        description=(
            f"Subset of detectors to run. Valid names: {DETECTOR_NAMES}. "
            "None means all."
        ),
    )
    exclude_detectors: List[str] = Field(
        default_factory=list, description="Detectors to switch off."
    )
    direction: Literal["lower_is_better", "higher_is_better"] = Field(
        "lower_is_better",
        description=(
            "lower_is_better -> report spikes only; higher_is_better -> drops only."
        ),
    )
    vote_threshold: float = Field(DEFAULT_VOTE_THRESHOLD, ge=0.0, le=1.0)
    min_agree: int = Field(DEFAULT_MIN_AGREE, ge=1)
    warmup_ratio: float = Field(WARMUP_RATIO, ge=0.0, lt=1.0)

    # --- trend_change parameters (ignored by seasonal_anomaly) ---
    model: str = Field(
        DEFAULT_MODEL,
        description="ruptures cost model for PELT: rbf | l2 | normal | ...",
    )
    penalty: float = Field(DEFAULT_PENALTY, gt=0.0)
    min_size: int = Field(DEFAULT_MIN_SIZE, ge=2)
    significance_z: float = Field(SEGMENT_SIGNIFICANCE_Z, gt=0.0)
    remove_seasonality: bool = Field(
        True,
        description=(
            "Subtract the hour-of-day + weekend baseline before PELT. "
            "Set false for non-seasonal or already-detrended series."
        ),
    )


class AnomalyRecord(BaseModel):
    timestamp: datetime
    value: float
    baseline: float
    score: float
    vote: int
    num_detectors: int
    detectors_voted: List[str]


class DetectionResponse(BaseModel):
    """Uniform response envelope for any detector type."""

    kpi: str
    detector_type: str
    n_points: int
    n_anomalies: int
    num_active_detectors: int
    direction: str
    anomalies: List[AnomalyRecord]
    failed_detectors: Dict[str, str] = Field(
        default_factory=dict, description="Detector name -> error message."
    )
    meta: Dict[str, Any] = Field(default_factory=dict)


class ChangepointRecord(BaseModel):
    timestamp: datetime
    position: int
    segment_start: datetime
    segment_end: datetime
    mean_before: float
    mean_after: float
    delta_mean: float
    direction: Literal["up", "down", "flat"]
    significant: bool


class TrendSegmentRecord(BaseModel):
    segment: int
    start: datetime
    end: datetime
    n_points: int
    mean_value: float
    mean_residual: float
    slope: float


class TrendChangeResponse(BaseModel):
    """Response envelope for trend-change detection."""

    kpi: str
    detector_type: Literal["trend_change"] = "trend_change"
    n_points: int
    n_changepoints: int
    n_significant: int
    model: str
    penalty: float
    min_size: int
    global_mean_residual: float
    robust_sigma: float
    changepoints: List[ChangepointRecord]
    segments: List[TrendSegmentRecord]
    failed: Optional[str] = None


def result_to_response(res: KPIDetectionResult, detector_type: str = "seasonal_anomaly") -> DetectionResponse:
    """Convert a :class:`KPIDetectionResult` into the API response model."""
    anom = res.anomalous
    records = [
        AnomalyRecord(
            timestamp=pd.Timestamp(row["DATETIME_KEY"]).to_pydatetime(),
            value=float(row["value"]),
            baseline=float(row["baseline"]),
            score=float(row["score"]),
            vote=int(row["vote"]),
            num_detectors=int(row["num_detectors"]),
            detectors_voted=list(row["detectors"]),
        )
        for _, row in anom.iterrows()
    ]
    return DetectionResponse(
        kpi=res.kpi,
        detector_type=detector_type,
        n_points=len(res.index),
        n_anomalies=len(records),
        num_active_detectors=res.num_active_detectors,
        direction=res.direction,
        anomalies=records,
        failed_detectors=dict(res.failed_detectors),
    )


def trend_result_to_response(res: TrendChangeResult) -> TrendChangeResponse:
    """Convert a :class:`TrendChangeResult` into the API response model."""
    segs = res.segments()
    return TrendChangeResponse(
        kpi=res.kpi,
        n_points=len(res.index),
        n_changepoints=res.n_changepoints,
        n_significant=len(res.significant_changepoints),
        model=res.model,
        penalty=res.penalty,
        min_size=res.min_size,
        global_mean_residual=res.global_mean,
        robust_sigma=res.robust_sigma,
        changepoints=[
            ChangepointRecord(
                timestamp=pd.Timestamp(cp.timestamp).to_pydatetime(),
                position=cp.position,
                segment_start=pd.Timestamp(cp.segment_start).to_pydatetime(),
                segment_end=pd.Timestamp(cp.segment_end).to_pydatetime(),
                mean_before=cp.segment_mean_before,
                mean_after=cp.segment_mean_after,
                delta_mean=cp.delta_mean,
                direction=cp.direction,
                significant=cp.significant,
            )
            for cp in res.changepoints
        ],
        segments=[
            TrendSegmentRecord(
                segment=int(r["segment"]),
                start=pd.Timestamp(r["start"]).to_pydatetime(),
                end=pd.Timestamp(r["end"]).to_pydatetime(),
                n_points=int(r["n_points"]),
                mean_value=float(r["mean_value"]),
                mean_residual=float(r["mean_residual"]),
                slope=float(r["slope"]),
            )
            for _, r in segs.iterrows()
        ] if len(segs) else [],
        failed=res.failed,
    )