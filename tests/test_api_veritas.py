"""Smoke tests for the veritas REST API.

/run requires live symex-api and simpactx-api containers, so we only test
the /health endpoint and schema validation here.  The upstream connectivity
check in /health is relaxed (upstream unreachable is expected in CI).
"""
from fastapi.testclient import TestClient

from veritas.api import app

client = TestClient(app)


def test_health_returns_service_name():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["service"] == "veritas"
    assert data["status"] == "ok"
    assert "upstream" in data
    assert "symex" in data["upstream"]
    assert "simpactx" in data["upstream"]


def test_openapi_schema_present():
    r = client.get("/openapi.json")
    assert r.status_code == 200
    paths = r.json()["paths"]
    assert "/run" in paths


def test_run_bad_payload_returns_422():
    r = client.post("/run", json={"X_train": [[1, 2]]})
    assert r.status_code == 422
