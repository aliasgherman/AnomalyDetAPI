"""Plain-function interface — the recommended way to use the library directly
(for testing, notebooks, batch jobs). The FastAPI layer is a thin wrapper over
these functions.

Typical usage::

    from anomaly_det_api.functions import detect_anomalies, detect_anomalies_from_records

    res = detect_anomalies(df, value_col="kpi", direction="lower_is_better")
    print(res.anomalous)                      # pandas DataFrame of anomalies
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from anomaly_det_api.core.detectors import (
    DEFAULT_MIN_AGREE,
    DEFAULT_VOTE_THRESHOLD,
    WARMUP_RATIO,
    KPIDetectionResult,
    default_detectors,
    detect_seasonal_anomalies,
)
from anomaly_det_api.core.trend_change import (
    DEFAULT_MIN_SIZE,
    DEFAULT_MODEL,
    DEFAULT_PENALTY,
    SEGMENT_SIGNIFICANCE_Z,
    TrendChangeResult,
    detect_trend_changes,
)


def detect_anomalies(
    df: pd.DataFrame,
    value_col: str,
    datetime_col: str = "DATETIME_KEY",
    kpi: Optional[str] = None,
    detectors: Optional[List[str]] = None,
    exclude_detectors: Optional[List[str]] = None,
    direction: str = "lower_is_better",
    vote_threshold: float = DEFAULT_VOTE_THRESHOLD,
    min_agree: int = DEFAULT_MIN_AGREE,
    warmup_ratio: float = WARMUP_RATIO,
) -> KPIDetectionResult:
    """Run the seasonal anomaly ensemble on a dataframe column.

    Parameters
    ----------
    df : DataFrame containing ``datetime_col`` and ``value_col``.
    value_col : name of the numeric KPI column.
    datetime_col : name of the datetime column (default ``DATETIME_KEY``).
    kpi : label for the series (defaults to ``value_col``).
    detectors : optional list of detector names to run (default: all seven).
    exclude_detectors : optional list of detector names to switch off.
    direction : ``lower_is_better`` -> spikes only; ``higher_is_better`` -> drops only.
    vote_threshold / min_agree / warmup_ratio : ensemble gating parameters.

    Returns
    -------
    KPIDetectionResult
        Use ``res.anomalous`` for a DataFrame of anomalies, or inspect
        ``res.scores`` / ``res.votes`` for per-detector diagnostics.
    """
    det = default_detectors(exclude=exclude_detectors or (), include=detectors)
    return detect_seasonal_anomalies(
        df=df,
        value_col=value_col,
        datetime_col=datetime_col,
        kpi=kpi,
        detectors=det,
        direction=direction,
        vote_threshold=vote_threshold,
        min_agree=min_agree,
        warmup_ratio=warmup_ratio,
    )


def detect_anomalies_from_records(
    records: List[Dict[str, Any]],
    kpi: Optional[str] = None,
    timestamp_key: str = "timestamp",
    value_key: str = "value",
    **kwargs,
) -> KPIDetectionResult:
    """Convenience wrapper taking a list of {timestamp, value} dicts.

    Accepts the same keyword arguments as :func:`detect_anomalies`.
    """
    df = pd.DataFrame(records)
    if timestamp_key not in df.columns or value_key not in df.columns:
        raise ValueError(
            f"records must contain '{timestamp_key}' and '{value_key}' keys; "
            f"got columns {list(df.columns)}"
        )
    return detect_anomalies(
        df=df,
        value_col=value_key,
        datetime_col=timestamp_key,
        kpi=kpi,
        **kwargs,
    )


def detect_anomalies_from_csv(
    path: str,
    value_col: str,
    datetime_col: str = "DATETIME_KEY",
    **kwargs,
) -> KPIDetectionResult:
    """Read a CSV and run detection on it (same kwargs as :func:`detect_anomalies`)."""
    df = pd.read_csv(path)
    return detect_anomalies(
        df=df, value_col=value_col, datetime_col=datetime_col, **kwargs
    )


def detect_trend_changes_from_df(
    df: pd.DataFrame,
    value_col: str,
    datetime_col: str = "DATETIME_KEY",
    kpi: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    penalty: float = DEFAULT_PENALTY,
    min_size: int = DEFAULT_MIN_SIZE,
    significance_z: float = SEGMENT_SIGNIFICANCE_Z,
    remove_seasonality: bool = True,
) -> TrendChangeResult:
    """Run PELT trend-change detection on a dataframe column.

    See :func:`anomaly_det_api.core.trend_change.detect_trend_changes`.
    """
    return detect_trend_changes(
        df=df,
        value_col=value_col,
        datetime_col=datetime_col,
        kpi=kpi,
        model=model,
        penalty=penalty,
        min_size=min_size,
        significance_z=significance_z,
        remove_seasonality=remove_seasonality,
    )


def detect_trend_changes_from_records(
    records: List[Dict[str, Any]],
    kpi: Optional[str] = None,
    timestamp_key: str = "timestamp",
    value_key: str = "value",
    **kwargs,
) -> TrendChangeResult:
    """Convenience wrapper taking a list of {timestamp, value} dicts."""
    df = pd.DataFrame(records)
    if timestamp_key not in df.columns or value_key not in df.columns:
        raise ValueError(
            f"records must contain '{timestamp_key}' and '{value_key}' keys; "
            f"got columns {list(df.columns)}"
        )
    return detect_trend_changes_from_df(
        df=df,
        value_col=value_key,
        datetime_col=timestamp_key,
        kpi=kpi,
        **kwargs,
    )


def run_detector(
    detector_type: str,
    records: List[Dict[str, Any]],
    **kwargs,
):
    """Dispatch entry point mirroring the API's ``/detect`` route.

    ``detector_type`` selects the algorithm; library users and API callers
    stay in sync through this function.
    """
    if detector_type == "seasonal_anomaly":
        return detect_anomalies_from_records(records, **kwargs)
    if detector_type == "trend_change":
        return detect_trend_changes_from_records(records, **kwargs)
    raise ValueError(
        f"Unknown detector_type '{detector_type}'. "
        f"Available: ['seasonal_anomaly', 'trend_change']."
    )