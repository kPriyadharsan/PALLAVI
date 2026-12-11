"""Tests for BGE-M3 embedding service, validation, auth, and honest health states."""

import math
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pallavi_ai_worker.config import WorkerSettings
from pallavi_ai_worker.main import create_app
from pallavi_ai_worker.schemas.embeddings import EmbedBatchRequest, EmbeddingInputItem
from pallavi_ai_worker.services.embeddings import (
    BgeM3EmbeddingService,
    EmbeddingBackend,
    MockEmbeddingBackend,
)


class _BrokenDimensionBackend(EmbeddingBackend):
    @property
    def provider_name(self) -> str:
        return "broken_mock"

    def is_loaded(self) -> bool:
        return True

    def availability_status(self) -> tuple[str, bool, str]:
        return "ready", True, "ready"

    def load(self) -> None:
        return None

    def encode_sync(
        self,
        texts: list[str],
        *,
        return_dense: bool,
        return_sparse: bool,
    ) -> tuple[list[list[float]], list[dict[int, float]]]:
        _ = texts, return_dense, return_sparse
        return [[0.1, 0.2]], [{1: math.nan}]


def test_embeddings_health_and_endpoint_when_unconfigured() -> None:
    settings = WorkerSettings(
        _env_file=None,
        AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080",
        PALLAVI_EMBEDDING_PROVIDER=None,
    )
    app = create_app(settings)
    client = TestClient(app)

    health = client.get("/api/v1/embeddings/health")
    assert health.status_code == 200
    body = health.json()
    assert body["configured"] is False
    assert body["available"] is False
    assert body["status"] == "unconfigured"
    assert body["dimension"] == 1024

    res = client.post(
        "/api/v1/embeddings",
        json={"inputs": [{"id": "m1", "text": "PALLAVI semantic memory"}]},
    )
    assert res.status_code == 503
    assert res.json()["error"]["code"] == "embedding_not_configured"


def test_configured_bge_m3_reports_not_installed_without_downloading_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)
    settings = WorkerSettings(
        _env_file=None,
        AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080",
        PALLAVI_EMBEDDING_PROVIDER="bge_m3",
        PALLAVI_EMBEDDING_DEVICE="cpu",
    )
    app = create_app(settings)
    client = TestClient(app)

    health = client.get("/api/v1/embeddings/health")
    assert health.status_code == 200
    assert health.json()["configured"] is True
    assert health.json()["available"] is False
    assert health.json()["status"] == "not_installed"

    res = client.post(
        "/api/v1/embeddings",
        json={"inputs": [{"id": "m1", "text": "test"}]},
    )
    assert res.status_code == 503
    assert res.json()["error"]["code"] == "embedding_model_unavailable"


def test_embeddings_endpoint_with_mock_backend_supports_batch_dense_sparse_and_auth() -> None:
    svc = BgeM3EmbeddingService(
        model_name="BAAI/bge-m3",
        dimension=1024,
        provider_name="mock_bge_m3",
        device="cpu",
        max_batch_size=2,
        backend=MockEmbeddingBackend(dimension=1024, loaded=True),
    )
    settings = WorkerSettings(
        _env_file=None,
        PALLAVI_ENV="production",
        AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080",
        AI_WORKER_INTERNAL_TOKEN="strong-internal-token-1234",
    )
    app = create_app(settings, embedding_service=svc)
    client = TestClient(app)

    # Requires internal token
    unauth = client.post(
        "/api/v1/embeddings",
        json={"inputs": [{"id": "m1", "text": "hello"}]},
    )
    assert unauth.status_code == 401

    headers = {"X-Internal-Service-Token": "strong-internal-token-1234"}
    health = client.get("/api/v1/embeddings/health", headers=headers)
    assert health.status_code == 200
    assert health.json()["status"] == "ready"
    assert health.json()["available"] is True

    batch_res = client.post(
        "/api/v1/embeddings",
        headers=headers,
        json={
            "inputs": [
                {"id": "m1", "text": "Rust powers PALLAVI core services."},
                {"id": "m2", "text": "Qdrant stores dense and sparse vectors."},
            ]
        },
    )
    assert batch_res.status_code == 200
    payload: dict[str, Any] = batch_res.json()
    assert payload["model"] == "BAAI/bge-m3"
    assert payload["dimension"] == 1024
    assert len(payload["embeddings"]) == 2
    for item in payload["embeddings"]:
        assert len(item["dense"]) == 1024
        assert all(math.isfinite(x) for x in item["dense"])
        assert item["sparse"] is not None
        assert len(item["sparse"]["indices"]) == len(item["sparse"]["values"])
        assert len(item["sparse"]["indices"]) > 0

    # Batch limit enforced
    too_many = client.post(
        "/api/v1/embeddings",
        headers=headers,
        json={
            "inputs": [
                {"id": "1", "text": "a"},
                {"id": "2", "text": "b"},
                {"id": "3", "text": "c"},
            ]
        },
    )
    assert too_many.status_code == 400
    assert too_many.json()["error"]["code"] == "validation_error"

    # Blank text rejected by Pydantic
    blank = client.post(
        "/api/v1/embeddings",
        headers=headers,
        json={"inputs": [{"id": "1", "text": "   "}]},
    )
    assert blank.status_code == 422


@pytest.mark.anyio
async def test_embedding_service_rejects_wrong_dimensions_and_nan() -> None:
    svc = BgeM3EmbeddingService(
        model_name="BAAI/bge-m3",
        dimension=1024,
        provider_name="broken_mock",
        backend=_BrokenDimensionBackend(),
    )
    with pytest.raises(Exception, match="expected dense dimension 1024"):
        await svc.embed_batch(
            EmbedBatchRequest(inputs=[EmbeddingInputItem(id="m1", text="valid text")])
        )
