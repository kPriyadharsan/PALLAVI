"""Tests for AI worker liveness, readiness, CORS, and OpenAPI routes."""

from fastapi.testclient import TestClient

from pallavi_ai_worker.config import WorkerSettings
from pallavi_ai_worker.main import create_app


def _make_client() -> TestClient:
    settings = WorkerSettings(
        _env_file=None,
        AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080",
        AI_LAZY_LOAD_MODELS=True,
    )
    app = create_app(settings)
    return TestClient(app)


def test_health_live_returns_ok() -> None:
    client = _make_client()
    response = client.get("/api/v1/health/live")

    assert response.status_code == 200
    assert "x-request-id" in response.headers
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "pallavi-ai-worker"


def test_health_ready_reports_lazy_unloaded_models() -> None:
    client = _make_client()
    response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["lazy_load_models"] is True
    assert payload["models"] == {
        "embeddings": "lazy_unloaded",
        "reranker": "lazy_unloaded",
        "extraction": "lazy_unloaded",
    }


def test_openapi_schema_is_accessible() -> None:
    client = _make_client()
    response = client.get("/openapi.json")

    assert response.status_code == 200
    spec = response.json()
    assert spec["info"]["title"] == "PALLAVI AI Worker"
    assert "/api/v1/health/live" in spec["paths"]
    assert "/api/v1/health/ready" in spec["paths"]


def test_restrictive_cors_headers() -> None:
    client = _make_client()
    allowed = client.get(
        "/api/v1/health/live",
        headers={"Origin": "http://127.0.0.1:8080"},
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://127.0.0.1:8080"

    disallowed = client.get(
        "/api/v1/health/live",
        headers={"Origin": "https://untrusted.example.com"},
    )
    assert "access-control-allow-origin" not in disallowed.headers
