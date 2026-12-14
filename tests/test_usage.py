"""Unit tests for the usage tracker (SQLite metrics + loguru logging)."""
import pytest
from loguru import logger

from anomaly_det_api.usage import UsageTracker, configure_logging


@pytest.fixture
def tracker(tmp_path):
    t = UsageTracker(db_path=str(tmp_path / "usage_test.db"))
    yield t
    t.close()


def test_record_and_summary(tracker):
    tracker.record("GET", "/health", 200, 1.5, client_host="127.0.0.1")
    tracker.record("POST", "/detect", 200, 120.25, authenticated=True)
    tracker.record("GET", "/detectors", 401, 0.5, authenticated=False)

    s = tracker.summary()
    assert s["total_requests"] == 3
    assert s["unauthorized_attempts"] == 1
    assert s["server_errors"] == 0
    by_path = {row["path"]: row for row in s["by_endpoint"]}
    assert by_path["/detect"]["n_requests"] == 1
    assert by_path["/detect"]["avg_ms"] == pytest.approx(120.25)
    assert by_path["/health"]["max_ms"] == pytest.approx(1.5)


def test_recent_order(tracker):
    tracker.record("GET", "/a", 200, 1.0)
    tracker.record("GET", "/b", 200, 2.0)
    recent = tracker.recent(limit=10)
    assert [r["path"] for r in recent] == ["/b", "/a"]  # newest first


def test_recent_limit(tracker):
    for i in range(5):
        tracker.record("GET", f"/x{i}", 200, 1.0)
    assert len(tracker.recent(limit=3)) == 3


def test_persistence_across_instances(tmp_path):
    db = str(tmp_path / "persist.db")
    t1 = UsageTracker(db_path=db)
    t1.record("GET", "/health", 200, 1.0)
    t1.close()

    t2 = UsageTracker(db_path=db)
    assert t2.summary()["total_requests"] == 1
    t2.close()


def test_configure_logging_idempotent():
    configure_logging()
    configure_logging()  # must not raise or duplicate handlers
    logger.info("loguru configured")  # smoke test that logging works