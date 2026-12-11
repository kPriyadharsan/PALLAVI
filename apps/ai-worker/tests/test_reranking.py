"""Tests for cross-encoder reranking service, residency policy, validation, and auth."""

import asyncio
import math

import pytest
from fastapi.testclient import TestClient

from pallavi_ai_worker.config import WorkerSettings
from pallavi_ai_worker.main import create_app
from pallavi_ai_worker.schemas.embeddings import EmbedBatchRequest, EmbeddingInputItem
from pallavi_ai_worker.services.embeddings import BgeM3EmbeddingService, MockEmbeddingBackend
from pallavi_ai_worker.services.reranking import (
    BgeRerankerService,
    MockRerankerBackend,
    RerankerBackend,
)
from pallavi_ai_worker.services.residency import ModelResidencyCoordinator


class _BrokenRerankerBackend(RerankerBackend):
    @property
    def provider_name(self) -> str:
        return "broken_mock"

    def is_loaded(self) -> bool:
        return True

    def availability_status(self) -> tuple[str, bool, str]:
        return "ready", True, "ready"

    def load(self) -> None:
        return None

    def score_sync(self, query: str, texts: list[str]) -> list[float]:
        _ = query, texts
        return [math.nan]


def test_reranker_health_and_endpoint_when_unconfigured_or_disabled() -> None:
    unconf_settings = WorkerSettings(
        _env_file=None,
        AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080",
        PALLAVI_RERANKER_PROVIDER=None,
        PALLAVI_RERANKER_ENABLED=True,
    )
    client = TestClient(create_app(unconf_settings))

    health = client.get("/api/v1/reranker/health")
    assert health.status_code == 200
    body = health.json()
    assert body["configured"] is False
    assert body["available"] is False
    assert body["status"] == "unconfigured"

    res = client.post(
        "/api/v1/rerank",
        json={"query": "Rust memory", "candidates": [{"id": "m1", "text": "Rust core"}]},
    )
    assert res.status_code == 503
    assert res.json()["error"]["code"] == "reranker_not_configured"

    disabled_settings = WorkerSettings(
        _env_file=None,
        AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080",
        PALLAVI_RERANKER_PROVIDER="bge_reranker",
        PALLAVI_RERANKER_ENABLED=False,
    )
    disabled_client = TestClient(create_app(disabled_settings))
    dis_health = disabled_client.get("/api/v1/reranker/health")
    assert dis_health.status_code == 200
    assert dis_health.json()["status"] == "disabled"
    assert dis_health.json()["available"] is False


def test_reranker_reports_not_installed_and_not_downloaded_without_fetching_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)
    settings = WorkerSettings(
        _env_file=None,
        AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080",
        PALLAVI_RERANKER_PROVIDER="bge_reranker",
        PALLAVI_RERANKER_ENABLED=True,
        PALLAVI_RERANKER_DEVICE="cpu",
    )
    client = TestClient(create_app(settings))
    health = client.get("/api/v1/reranker/health")
    assert health.status_code == 200
    assert health.json()["configured"] is True
    assert health.json()["available"] is False
    assert health.json()["status"] == "not_installed"

    monkeypatch.setattr("importlib.util.find_spec", lambda _name: object())
    missing_path = WorkerSettings(
        _env_file=None,
        AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080",
        PALLAVI_RERANKER_PROVIDER="bge_reranker",
        PALLAVI_RERANKER_ENABLED=True,
        PALLAVI_RERANKER_MODEL_PATH="Z:/nonexistent/bge-reranker-v2-m3",
    )
    client_missing = TestClient(create_app(missing_path))
    assert client_missing.get("/api/v1/reranker/health").json()["status"] == "not_downloaded"


def test_reranker_endpoint_orders_candidates_enforces_limits_and_auth() -> None:
    svc = BgeRerankerService(
        model_name="BAAI/bge-reranker-v2-m3",
        provider_name="mock_bge_reranker",
        device="cpu",
        model_revision="test-rev-01",
        max_candidates=3,
        backend=MockRerankerBackend(loaded=True),
    )
    settings = WorkerSettings(
        _env_file=None,
        PALLAVI_ENV="production",
        AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080",
        AI_WORKER_INTERNAL_TOKEN="strong-internal-token-1234",
    )
    client = TestClient(create_app(settings, rerank_service=svc))

    unauth = client.post(
        "/api/v1/rerank",
        json={"query": "Rust", "candidates": [{"id": "m1", "text": "Rust"}]},
    )
    assert unauth.status_code == 401

    headers = {"x-internal-service-token": "strong-internal-token-1234"}
    ok = client.post(
        "/api/v1/rerank",
        headers=headers,
        json={
            "query": "Rust memory database",
            "candidates": [
                {"id": "m1", "text": "Mountain hiking weekend photo"},
                {"id": "m2", "text": "Rust memory database infrastructure"},
            ],
            "top_n": 2,
        },
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["model"] == "BAAI/bge-reranker-v2-m3"
    assert data["model_revision"] == "test-rev-01"
    assert data["results"][0]["id"] == "m2"
    assert data["results"][0]["score"] > data["results"][1]["score"]

    # Rejects duplicate candidate IDs cleanly
    dup = client.post(
        "/api/v1/rerank",
        headers=headers,
        json={
            "query": "Rust",
            "candidates": [
                {"id": "m1", "text": "first"},
                {"id": "m1", "text": "second"},
            ],
        },
    )
    assert dup.status_code == 422

    # Rejects candidates exceeding configured limit
    too_many = client.post(
        "/api/v1/rerank",
        headers=headers,
        json={
            "query": "Rust",
            "candidates": [{"id": f"m{i}", "text": "text"} for i in range(4)],
        },
    )
    assert too_many.status_code == 400


def test_reranker_rejects_non_finite_scores() -> None:
    svc = BgeRerankerService(
        provider_name="broken_mock",
        backend=_BrokenRerankerBackend(),
    )
    settings = WorkerSettings(_env_file=None, AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080")
    client = TestClient(create_app(settings, rerank_service=svc))

    res = client.post(
        "/api/v1/rerank",
        json={"query": "Rust", "candidates": [{"id": "m1", "text": "Rust"}]},
    )
    assert res.status_code == 502
    assert res.json()["error"]["code"] == "reranker_inference_error"


def test_single_model_residency_unloads_other_model_before_loading() -> None:
    coordinator = ModelResidencyCoordinator(policy="single")
    emb_backend = MockEmbeddingBackend(dimension=1024, loaded=False)
    rerank_backend = MockRerankerBackend(loaded=False)

    emb_svc = BgeM3EmbeddingService(
        provider_name="mock_bge_m3",
        backend=emb_backend,
        residency=coordinator,
    )
    rerank_svc = BgeRerankerService(
        provider_name="mock_bge_reranker",
        backend=rerank_backend,
        residency=coordinator,
    )

    async def exercise() -> None:
        await emb_svc.embed_batch(
            EmbedBatchRequest(inputs=[EmbeddingInputItem(id="1", text="Rust memory")])
        )
        assert emb_svc.is_loaded()
        assert not rerank_svc.is_loaded()

        from pallavi_ai_worker.schemas.reranking import RerankCandidateItem, RerankRequest

        await rerank_svc.rerank(
            RerankRequest(
                query="Rust",
                candidates=[RerankCandidateItem(id="1", text="Rust memory")],
            )
        )
        # Single-model residency unloaded BGE-M3 before activating reranker
        assert rerank_svc.is_loaded()
        assert not emb_svc.is_loaded()
        assert emb_svc.health().status == "lazy_unloaded"

    asyncio.run(exercise())
