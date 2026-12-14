"""FastAPI application.

Route layout:

    GET  /health                  liveness (public)
    GET  /detectors               list available detector types + algorithms
    POST /detect                  run a detection (body = DetectionRequest)
    POST /detect/seasonal         alias of /detect (explicit seasonal anomaly)
    POST /detect/trend_change     explicit trend-change (PELT) alias
    GET  /usage/summary           usage metrics (requests, response times)
    GET  /usage/recent            most recent request events

Security & observability:

* All endpoints except ``/health`` require a bearer token
  (``Authorization: Bearer <token>``). The token is read from the
  ``ANOMALYDET_API_TOKEN`` environment variable; if unset, a random one is
  generated at startup and logged.
* Every request is logged via loguru (file + stderr) and recorded in a SQLite
  usage database with its server-side response time — see
  :mod:`anomaly_det_api.usage`.

Run locally::

    ANOMALYDET_API_TOKEN=... uv run uvicorn anomaly_det_api.api.app:app \\
        --host 127.0.0.1 --port 19192
"""
from __future__ import annotations

import secrets
import time
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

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
from anomaly_det_api.usage import UsageTracker, configure_logging

from loguru import logger

DESCRIPTION = """
Anomaly detection service (standalone).

* **seasonal_anomaly** — 7-detector seasonal ensemble (hour-of-day baseline,
  rolling same-hour z-score, STL residual, LOF, IsolationForest,
  Holt-Winters residual, XGBoost residual) with voting, direction and warmup
  gating.
* **trend_change** — PELT changepoint detection (ruptures) on the seasonal
  residual; reports trend segments and significant mean shifts.

Authentication: all endpoints except ``/health`` require
``Authorization: Bearer <token>`` (token from ``ANOMALYDET_API_TOKEN``).
"""

# Endpoints that do not require authentication.
_PUBLIC_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}

_bearer_scheme = HTTPBearer(auto_error=False)


def create_app(
    api_token: Optional[str] = None,
    usage_db: Optional[str] = None,
) -> FastAPI:
    """Build the app.

    Parameters
    ----------
    api_token : bearer token required on protected endpoints. Defaults to the
        ``ANOMALYDET_API_TOKEN`` environment variable; if unset, a random token
        is generated and logged once at startup.
    usage_db : path to the SQLite usage database (default ``usage.db``, or the
        ``ANOMALYDET_USAGE_DB`` env var).
    """
    configure_logging()

    token = api_token or None
    if not token:
        import os

        token = os.environ.get("ANOMALYDET_API_TOKEN")
    if not token:
        token = secrets.token_urlsafe(32)
        logger.warning(
            "ANOMALYDET_API_TOKEN not set — generated a random bearer token. "
            "Set the env var to a fixed value for stable access."
        )

    tracker = UsageTracker(db_path=usage_db)
    app = FastAPI(
        title="AnomalyDetAPI",
        version=__version__,
        description=DESCRIPTION,
    )
    app.state.tracker = tracker
    app.state.api_token = token

    # ------------------------------------------------------------------
    # Usage tracking middleware (runs for every request, incl. failures)
    # ------------------------------------------------------------------

    @app.middleware("http")
    async def track_usage(request: Request, call_next):
        start = time.perf_counter()
        status_code = 500
        try:
            response: Response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            authenticated = request.headers.get("authorization", "") == f"Bearer {token}"
            tracker.record(
                method=request.method,
                path=request.url.path,
                status_code=status_code,
                duration_ms=duration_ms,
                client_host=request.client.host if request.client else None,
                authenticated=authenticated or request.url.path in _PUBLIC_PATHS,
            )
            logger.info(
                "{method} {path} -> {status} in {ms:.1f} ms (client={host})",
                method=request.method,
                path=request.url.path,
                status=status_code,
                ms=duration_ms,
                host=request.client.host if request.client else "?",
            )

    # ------------------------------------------------------------------
    # Bearer-token auth dependency
    # ------------------------------------------------------------------

    async def require_token(
        creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    ):
        if creds is None or not secrets.compare_digest(creds.credentials, token):
            logger.warning("Unauthorized request (missing or invalid bearer token)")
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid bearer token. "
                       "Send 'Authorization: Bearer <token>'.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return creds

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    @app.get("/health")
    def health():
        """Liveness probe — intentionally public."""
        return {"status": "ok", "version": __version__}

    @app.get("/detectors", dependencies=[Depends(require_token)])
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

    @app.post("/detect", response_model=None, dependencies=[Depends(require_token)])
    def detect(req: DetectionRequest):
        """Run detection on a timeseries. See /detectors for available types."""
        return _run(req)

    @app.post(
        "/detect/seasonal",
        response_model=DetectionResponse,
        dependencies=[Depends(require_token)],
    )
    def detect_seasonal(req: DetectionRequest):
        """Explicit alias for seasonal anomaly detection."""
        req.detector_type = "seasonal_anomaly"
        return _run(req)

    @app.post(
        "/detect/trend_change",
        response_model=TrendChangeResponse,
        dependencies=[Depends(require_token)],
    )
    def detect_trend(req: DetectionRequest):
        """Explicit alias for trend-change (PELT changepoint) detection."""
        req.detector_type = "trend_change"
        return _run(req)

    @app.get("/usage/summary", dependencies=[Depends(require_token)])
    def usage_summary():
        """Aggregate usage metrics: request counts, error counts and average /
        max response time per endpoint."""
        return tracker.summary()

    @app.get("/usage/recent", dependencies=[Depends(require_token)])
    def usage_recent(limit: int = 50):
        """Most recent request events (newest first)."""
        return {"events": tracker.recent(limit=min(max(limit, 1), 1000))}

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=19192)