"""Tests for AI extraction service, prompt versioning, providers, and document parsing."""

import base64
import json
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from sallavi_ai_worker.config import WorkerSettings
from sallavi_ai_worker.main import create_app
from sallavi_ai_worker.schemas import ExtractedMemoryCandidate
from sallavi_ai_worker.schemas.extraction import ExtractionDocumentPayload
from sallavi_ai_worker.services import (
    DocumentTextExtractor,
    ExtractionTimeoutError,
    InvalidExtractionResponseError,
    MemoryExtractionService,
    MockExtractionProvider,
    OpenAICompatibleExtractionProvider,
    PromptLoader,
    PromptLoadError,
    UnsupportedDocumentError,
)

REPO_PROMPTS_DIR = Path(__file__).resolve().parents[3] / "llm" / "prompts"


def _build_minimal_text_pdf(text: str) -> bytes:
    """Constructs a minimal valid single-page text PDF in pure bytes for testing."""
    stream_body = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_body)} >>\nstream\n".encode("latin-1")
            + stream_body
            + b"\nendstream\nendobj\n"
        ),
    ]
    buffer = BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buffer.tell())
        buffer.write(obj)
    xref_pos = buffer.tell()
    buffer.write(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for offset in offsets[1:]:
        buffer.write(f"{offset:010d} 00000 n \n".encode("latin-1"))
    buffer.write(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return buffer.getvalue()


def _build_blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def test_prompt_loader_loads_v1_and_rejects_missing_version() -> None:
    loader = PromptLoader(REPO_PROMPTS_DIR)
    prompt = loader.load_extraction_prompt("v1")
    assert prompt.version == "v1"
    assert "SALLAVI's memory extraction engine" in prompt.content
    assert "Do not invent facts." in prompt.content

    with pytest.raises(PromptLoadError):
        loader.load_extraction_prompt("v999")

    with pytest.raises(PromptLoadError):
        loader.load_extraction_prompt("../evil")


@pytest.mark.anyio
async def test_openai_compatible_provider_valid_extraction() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers.get("authorization") == "Bearer test-secret"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gpt-4o-mini"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "candidates": [
                                        {
                                            "content": "User builds SALLAVI in Rust.",
                                            "memory_type": "fact",
                                            "importance": 0.9,
                                            "confidence": 0.95,
                                            "entities": ["SALLAVI", "Rust"],
                                            "tags": ["project"],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAICompatibleExtractionProvider(
            provider="openai_compatible",
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            api_key="test-secret",
            http_client=client,
        )
        candidates = await provider.extract_candidates(
            text="I am building SALLAVI in Rust.",
            source_kind="manual",
            source_title="Note",
            system_prompt="Extract memories.",
        )

    assert len(candidates) == 1
    assert candidates[0].memory_type == "fact"
    assert candidates[0].entities == ["SALLAVI", "Rust"]


@pytest.mark.anyio
async def test_openai_compatible_provider_rejects_invalid_json_and_handles_timeout() -> None:
    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "not valid json {"}}]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_json_handler)) as client:
        provider = OpenAICompatibleExtractionProvider(
            provider="openai_compatible",
            base_url="https://api.example.com/v1",
            model="test-model",
            http_client=client,
        )
        with pytest.raises(InvalidExtractionResponseError):
            await provider.extract_candidates(
                text="hello", source_kind="manual", source_title=None, system_prompt="sys"
            )

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        provider = OpenAICompatibleExtractionProvider(
            provider="openai_compatible",
            base_url="https://api.example.com/v1",
            model="test-model",
            http_client=client,
        )
        with pytest.raises(ExtractionTimeoutError):
            await provider.extract_candidates(
                text="hello", source_kind="manual", source_title=None, system_prompt="sys"
            )


def test_extract_endpoint_requires_configured_provider() -> None:
    settings = WorkerSettings(
        AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080",
        SALLAVI_EXTRACTION_PROVIDER=None,
    )
    app = create_app(settings)
    client = TestClient(app)

    health_res = client.get("/api/v1/extraction/health")
    assert health_res.status_code == 200
    assert health_res.json()["configured"] is False

    extract_res = client.post(
        "/api/v1/extract",
        json={
            "source_kind": "manual",
            "source_ref": "src-1",
            "content": "User likes PostgreSQL.",
        },
    )
    assert extract_res.status_code == 503
    assert extract_res.json()["error"]["code"] == "extraction_not_configured"


def test_extract_endpoint_with_mock_provider_and_pdf_document() -> None:
    mock_provider = MockExtractionProvider(
        candidates=[
            ExtractedMemoryCandidate(
                content="SALLAVI uses Rust and PostgreSQL.",
                memory_type="fact",
                importance=0.9,
                confidence=0.95,
                entities=["SALLAVI", "Rust", "PostgreSQL"],
                tags=["architecture"],
            )
        ]
    )
    service = MemoryExtractionService(
        model_name="mock-deterministic-v1",
        provider=mock_provider,
        prompt_loader=PromptLoader(REPO_PROMPTS_DIR),
        prompt_version="v1",
    )
    settings = WorkerSettings(AI_WORKER_CORS_ALLOWED_ORIGINS="http://127.0.0.1:8080")
    app = create_app(settings, extraction_service=service)
    client = TestClient(app)

    pdf_bytes = _build_minimal_text_pdf("SALLAVI uses Rust and PostgreSQL.")
    res = client.post(
        "/api/v1/extract",
        json={
            "source_kind": "document",
            "source_ref": "doc-1",
            "source_title": "spec.pdf",
            "document": {
                "filename": "spec.pdf",
                "mime_type": "application/pdf",
                "content_base64": base64.b64encode(pdf_bytes).decode("ascii"),
            },
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["provider"] == "mock"
    assert payload["prompt_version"] == "v1"
    assert len(payload["candidates"]) == 1

    # Scanned/blank PDF without extractable text must be rejected with 415
    blank_pdf = _build_blank_pdf()
    scanned_res = client.post(
        "/api/v1/extract",
        json={
            "source_kind": "document",
            "source_ref": "doc-2",
            "document": {
                "filename": "scan.pdf",
                "mime_type": "application/pdf",
                "content_base64": base64.b64encode(blank_pdf).decode("ascii"),
            },
        },
    )
    assert scanned_res.status_code == 415
    assert scanned_res.json()["error"]["code"] == "unsupported_document"


def test_document_text_extractor_supports_markdown_and_rejects_bad_types() -> None:
    extractor = DocumentTextExtractor(max_bytes=1024)
    md_bytes = b"# Notes\nSALLAVI remembers validated facts."
    extracted = extractor.extract_text(
        ExtractionDocumentPayload(
            filename="notes.md",
            mime_type="text/markdown",
            content_base64=base64.b64encode(md_bytes).decode("ascii"),
        )
    )
    assert "SALLAVI remembers validated facts." in extracted.text
    assert len(extracted.sha256_hex) == 64

    with pytest.raises(UnsupportedDocumentError):
        extractor.extract_text(
            ExtractionDocumentPayload(
                filename="notes.md",
                mime_type="application/x-msdownload",
                content_base64=base64.b64encode(b"MZ").decode("ascii"),
            )
        )
