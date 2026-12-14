"""Tests for the FastAPI layer (uses TestClient, no network).

The app requires a bearer token on all endpoints except /health, so these
tests create it with a fixed test token and an isolated SQLite usage DB.
"""
import pytest
from fastapi.testclient import TestClient

from anomaly_det_api.api.app import create_app
from tests.conftest import make_series

TEST_TOKEN = "test-token-123"


@pytest.fixture
def client(tmp_path):
    app = create_app(api_token=TEST_TOKEN, usage_db=str(tmp_path / "usage_test.db"))
    return TestClient(app)


@pytest.fixture
def auth():
    return {"Authorization": f"Bearer {TEST_TOKEN}"}


def test_health(client):
    r = client.get("/health")  # public, no token needed
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_detectors_requires_auth(client):
    r = client.get("/detectors")
    assert r.status_code == 401


def test_detect_rejects_wrong_token(client):
    payload = _payload()
    r = client.post(
        "/detect", json=payload, headers={"Authorization": "Bearer wrong"}
    )
    assert r.status_code == 401


def test_detectors_listing(client, auth):
    r = client.get("/detectors", headers=auth)
    assert r.status_code == 200
    body = r.json()
    assert "seasonal_anomaly" in body["detector_types"]
    assert "trend_change" in body["detector_types"]
    assert len(body["algorithms"]["seasonal_anomaly"]) == 7


def _payload(spikes=True):
    df = make_series(spike_positions=(400, 500, 600) if spikes else ())
    return {
        "series": [
            {"timestamp": ts.isoformat(), "value": float(v)}
            for ts, v in zip(df.DATETIME_KEY, df.kpi)
        ],
        "kpi": "api_test",
        "direction": "lower_is_better",
    }


def test_detect_endpoint(client, auth):
    r = client.post("/detect", json=_payload(), headers=auth)
    assert r.status_code == 200
    body = r.json()
    assert body["detector_type"] == "seasonal_anomaly"
    assert body["kpi"] == "api_test"
    assert body["n_points"] > 0
    assert isinstance(body["anomalies"], list)
    if body["anomalies"]:
        rec = body["anomalies"][0]
        assert {"timestamp", "value", "baseline", "score", "vote", "detectors_voted"} <= set(rec)


def test_detect_seasonal_alias(client, auth):
    r = client.post("/detect/seasonal", json=_payload(), headers=auth)
    assert r.status_code == 200
    assert r.json()["detector_type"] == "seasonal_anomaly"


def test_detect_with_detector_subset(client, auth):
    payload = _payload()
    payload["detectors"] = ["hour_baseline", "isolation_forest"]
    r = client.post("/detect", json=payload, headers=auth)
    assert r.status_code == 200
    assert r.json()["num_active_detectors"] <= 2


def test_detect_bad_records(client, auth):
    r = client.post("/detect", json={"series": [{"foo": 1}]}, headers=auth)
    assert r.status_code in (422, 500)  # pydantic or value error


def test_detect_trend_change_via_detect(client, auth):
    r = client.post(
        "/detect", json={**_payload(), "detector_type": "trend_change"}, headers=auth
    )
    assert r.status_code == 200
    body = r.json()
    assert body["detector_type"] == "trend_change"
    assert "changepoints" in body and "segments" in body


def test_detect_trend_change_alias(client, auth):
    r = client.post("/detect/trend_change", json=_payload(), headers=auth)
    assert r.status_code == 200
    assert r.json()["detector_type"] == "trend_change"


def test_detect_invalid_detector_type_rejected(client, auth):
    payload = _payload()
    payload["detector_type"] = "nonexistent"
    r = client.post("/detect", json=payload, headers=auth)
    assert r.status_code == 422  # rejected by pydantic Literal


def test_usage_summary_tracks_requests(client, auth):
    # Generate some traffic: one public + one authorized detect.
    client.get("/health")
    client.post("/detect", json=_payload(), headers=auth)
    client.get("/detectors")  # unauthorized -> 401

    r = client.get("/usage/summary", headers=auth)
    assert r.status_code == 200
    body = r.json()
    assert body["total_requests"] >= 3
    assert body["unauthorized_attempts"] >= 1
    paths = {row["path"]: row for row in body["by_endpoint"]}
    assert "/health" in paths
    assert "/detect" in paths
    # response times recorded
    assert all(row["avg_ms"] is not None for row in body["by_endpoint"])


def test_usage_recent(client, auth):
    client.get("/health")
    r = client.get("/usage/recent", headers=auth)
    assert r.status_code == 200
    events = r.json()["events"]
    assert len(events) >= 1
    rec = events[0]
    assert {"ts", "method", "path", "status_code", "duration_ms"} <= set(rec)