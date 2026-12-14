"""Usage tracking: loguru event logging + SQLite usage metrics.

Two pieces:

1. :func:`configure_logging` — sets up loguru with a rotating file sink
   (``logs/anomaly_det_api.log``) and stderr, replacing the stdlib root config.

2. :class:`UsageTracker` — records one row per HTTP request into a SQLite
   database (method, path, status code, response time in ms, client host,
   authenticated flag) and answers aggregate queries for usage metrics.

Configuration via environment variables:

    ANOMALYDET_USAGE_DB      SQLite file path (default: ``usage.db``)
    ANOMALYDET_LOG_FILE      loguru file sink path (default: ``logs/anomaly_det_api.log``)
"""
from __future__ import annotations

import logging  # noqa: F401  (used by the stdlib->loguru bridge in usage.py)
import os
import sqlite3
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

DEFAULT_DB_PATH = "usage.db"
DEFAULT_LOG_FILE = "logs/anomaly_det_api.log"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,                -- UTC ISO-8601 timestamp
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    duration_ms REAL NOT NULL,       -- server-side response time
    client_host TEXT,
    authenticated INTEGER NOT NULL   -- 1 = valid bearer token, 0 = missing/invalid
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests (ts);
CREATE INDEX IF NOT EXISTS idx_requests_path ON requests (path);
"""


def configure_logging(log_file: Optional[str] = None) -> None:
    """Configure loguru: rotating file sink + stderr, plus a bridge so that
    stdlib ``logging`` records (e.g. uvicorn) also flow into loguru.
    Idempotent.
    """
    if getattr(configure_logging, "_done", False):
        return
    path = Path(log_file or os.environ.get("ANOMALYDET_LOG_FILE", DEFAULT_LOG_FILE))
    path.parent.mkdir(parents=True, exist_ok=True)

    logger.remove()  # drop loguru's default stderr handler
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    )
    logger.add(
        path,
        level="DEBUG",
        rotation="10 MB",
        retention=5,
        encoding="utf-8",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}",
    )

    # Bridge stdlib logging (uvicorn, third-party libs) into loguru.
    class _InterceptHandler(logging.Handler):
        def emit(self, record: logging.LogRecord):
            try:
                level = logger.level(record.levelname).name
            except ValueError:
                level = record.levelno
            frame, depth = logging.currentframe(), 2
            while frame and frame.f_code.co_filename == logging.__file__:
                frame = frame.f_back
                depth += 1
            logger.bind(name=record.name).opt(
                depth=depth, exception=record.exc_info
            ).log(level, record.getMessage())

    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(_InterceptHandler())
    root.setLevel(logging.INFO)
    configure_logging._done = True


class UsageTracker:
    """Thread-safe SQLite-backed request/event tracker."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(
            db_path or os.environ.get("ANOMALYDET_USAGE_DB", DEFAULT_DB_PATH)
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def record(
        self,
        method: str,
        path: str,
        status_code: int,
        duration_ms: float,
        client_host: Optional[str] = None,
        authenticated: bool = True,
    ) -> None:
        """Insert one request event."""
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self._lock:
            self._conn.execute(
                "INSERT INTO requests (ts, method, path, status_code, duration_ms,"
                " client_host, authenticated) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (ts, method, path, int(status_code), float(duration_ms),
                 client_host, int(authenticated)),
            )
            self._conn.commit()

    def summary(self) -> Dict[str, Any]:
        """Aggregate usage metrics for the /usage/summary endpoint."""
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
            errors = self._conn.execute(
                "SELECT COUNT(*) FROM requests WHERE status_code >= 500"
            ).fetchone()[0]
            unauthorized = self._conn.execute(
                "SELECT COUNT(*) FROM requests WHERE status_code = 401"
            ).fetchone()[0]
            by_path = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT path, COUNT(*) AS n_requests,"
                    " ROUND(AVG(duration_ms), 2) AS avg_ms,"
                    " ROUND(MAX(duration_ms), 2) AS max_ms"
                    " FROM requests GROUP BY path ORDER BY n_requests DESC"
                ).fetchall()
            ]
            first = self._conn.execute("SELECT MIN(ts) FROM requests").fetchone()[0]
            last = self._conn.execute("SELECT MAX(ts) FROM requests").fetchone()[0]

        return {
            "total_requests": total,
            "server_errors": errors,
            "unauthorized_attempts": unauthorized,
            "first_request": first,
            "last_request": last,
            "by_endpoint": by_path,
        }

    def recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Most recent request events (newest first)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, method, path, status_code, duration_ms, client_host,"
                " authenticated FROM requests ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            {
                "ts": r[0], "method": r[1], "path": r[2], "status_code": r[3],
                "duration_ms": r[4], "client_host": r[5],
                "authenticated": bool(r[6]),
            }
            for r in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()