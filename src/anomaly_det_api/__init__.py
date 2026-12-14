"""anomaly_det_api — anomaly detection exposed as plain functions and a FastAPI service.

The package layout is designed so that detectors (e.g. trend-change detection on
timeseries) plug into the same registry, function signatures and API routes.
"""

from anomaly_det_api.core.detectors import (
    DETECTORS,
    DETECTOR_NAMES,
    KPIDetectionResult,
    default_detectors,
    detect_seasonal_anomalies,
    seasonal_baseline,
)
from anomaly_det_api.core.trend_change import (
    Changepoint,
    TrendChangeResult,
    detect_trend_changes,
)
from anomaly_det_api.schemas import (
    AnomalyRecord,
    ChangepointRecord,
    DetectionRequest,
    DetectionResponse,
    TrendChangeResponse,
    TrendSegmentRecord,
    result_to_response,
    trend_result_to_response,
)

__version__ = "0.1.0"

__all__ = [
    "DETECTORS",
    "DETECTOR_NAMES",
    "KPIDetectionResult",
    "default_detectors",
    "detect_seasonal_anomalies",
    "seasonal_baseline",
    "Changepoint",
    "TrendChangeResult",
    "detect_trend_changes",
    "AnomalyRecord",
    "ChangepointRecord",
    "DetectionRequest",
    "DetectionResponse",
    "TrendChangeResponse",
    "TrendSegmentRecord",
    "result_to_response",
    "trend_result_to_response",
]