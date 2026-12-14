"""Tests for the FastAPI layer (uses TestClient, no network)."""
import pytest
from fastapi.testclient import TestClient

from anomaly_det_api.api.app import create_app
from tests.conftest import make_series


@pytest.fixture
def client():
    return TestClient(create_app())


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_detectors_listing(client):
    r = client.get("/detectors")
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


def test_detect_endpoint(client):
    r = client.post("/detect", json=_payload())
    assert r.status_code == 200
    body = r.json()
    assert body["detector_type"] == "seasonal_anomaly"
    assert body["kpi"] == "api_test"
    assert body["n_points"] > 0
    assert isinstance(body["anomalies"], list)
    if body["anomalies"]:
        rec = body["anomalies"][0]
        assert {"timestamp", "value", "baseline", "score", "vote", "detectors_voted"} <= set(rec)


def test_detect_seasonal_alias(client):
    r = client.post("/detect/seasonal", json=_payload())
    assert r.status_code == 200
    assert r.json()["detector_type"] == "seasonal_anomaly"


def test_detect_with_detector_subset(client):
    payload = _payload()
    payload["detectors"] = ["hour_baseline", "isolation_forest"]
    r = client.post("/detect", json=payload)
    assert r.status_code == 200
    assert r.json()["num_active_detectors"] <= 2


def test_detect_bad_records(client):
    r = client.post("/detect", json={"series": [{"foo": 1}]})
    assert r.status_code in (422, 500)  # pydantic or value error


def test_detect_trend_change_via_detect(client):
    r = client.post("/detect", json={**_payload(), "detector_type": "trend_change"})
    assert r.status_code == 200
    body = r.json()
    assert body["detector_type"] == "trend_change"
    assert "changepoints" in body and "segments" in body


def test_detect_trend_change_alias(client):
    r = client.post("/detect/trend_change", json=_payload())
    assert r.status_code == 200
    assert r.json()["detector_type"] == "trend_change"


def test_detect_invalid_detector_type_rejected(client):
    payload = _payload()
    payload["detector_type"] = "nonexistent"
    r = client.post("/detect", json=payload)
    assert r.status_code == 422  # rejected by pydantic Literal