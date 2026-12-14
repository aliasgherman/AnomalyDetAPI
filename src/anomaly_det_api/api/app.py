"""FastAPI application.

Route layout:

    GET  /health                  liveness
    GET  /detectors               list available detector types + algorithms
    POST /detect                  run a detection (body = DetectionRequest)
    POST /detect/seasonal         alias of /detect (explicit seasonal anomaly)
    POST /detect/trend_change     explicit trend-change (PELT) alias
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException

from anomaly_det_api import __version__
from anomaly_det_api.core.detectors import DETECTOR_NAMES
from anomaly_det_api.functions import run_detector
from anomaly_det_api.schemas import (
    DetectionRequest,
    DetectionResponse,
    TrendChangeResponse,
    result_to_response,
    trend_result_to_response,
)

logger = logging.getLogger(__name__)

DESCRIPTION = """
Anomaly detection service (standalone).

* **seasonal_anomaly** — 7-detector seasonal ensemble (hour-of-day baseline,
  rolling same-hour z-score, STL residual, LOF, IsolationForest,
  Holt-Winters residual, XGBoost residual) with voting, direction and warmup
  gating.
* **trend_change** — PELT changepoint detection (ruptures) on the seasonal
  residual; reports trend segments and significant mean shifts.
"""


def create_app() -> FastAPI:
    app = FastAPI(
        title="AnomalyDetAPI",
        version=__version__,
        description=DESCRIPTION,
    )

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/detectors")
    def detectors():
        """List detector types (API level) and the algorithms inside each type."""
        return {
            "detector_types": ["seasonal_anomaly", "trend_change"],
            "algorithms": {
                "seasonal_anomaly": DETECTOR_NAMES,
                "trend_change": ["pelt_on_seasonal_residual"],
            },
        }

    def _run(req: DetectionRequest):
        if req.detector_type == "trend_change":
            try:
                res = run_detector(
                    detector_type="trend_change",
                    records=req.series,
                    kpi=req.kpi,
                    model=req.model,
                    penalty=req.penalty,
                    min_size=req.min_size,
                    significance_z=req.significance_z,
                    remove_seasonality=req.remove_seasonality,
                )
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e))
            except Exception as e:
                logger.exception("Trend-change detection failed")
                raise HTTPException(
                    status_code=500, detail=f"Detection failed: {e}"
                )
            return trend_result_to_response(res)

        if req.detector_type != "seasonal_anomaly":
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported detector_type '{req.detector_type}'.",
            )
        try:
            res = run_detector(
                detector_type=req.detector_type,
                records=req.series,
                kpi=req.kpi,
                detectors=req.detectors,
                exclude_detectors=req.exclude_detectors,
                direction=req.direction,
                vote_threshold=req.vote_threshold,
                min_agree=req.min_agree,
                warmup_ratio=req.warmup_ratio,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:
            logger.exception("Detection failed")
            raise HTTPException(status_code=500, detail=f"Detection failed: {e}")
        return result_to_response(res, detector_type=req.detector_type)

    @app.post("/detect", response_model=None)
    def detect(req: DetectionRequest):
        """Run detection on a timeseries. See /detectors for available types."""
        return _run(req)

    @app.post("/detect/seasonal", response_model=DetectionResponse)
    def detect_seasonal(req: DetectionRequest):
        """Explicit alias for seasonal anomaly detection."""
        req.detector_type = "seasonal_anomaly"
        return _run(req)

    @app.post("/detect/trend_change", response_model=TrendChangeResponse)
    def detect_trend(req: DetectionRequest):
        """Explicit alias for trend-change (PELT changepoint) detection."""
        req.detector_type = "trend_change"
        return _run(req)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
