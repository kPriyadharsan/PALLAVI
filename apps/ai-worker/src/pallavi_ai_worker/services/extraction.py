"""Memory extraction service and provider abstractions for PALLAVI AI Worker."""

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from pallavi_ai_worker.config import WorkerSettings
from pallavi_ai_worker.schemas.common import ModelLoadState
from pallavi_ai_worker.schemas.extraction import (
    ExtractedMemoryCandidate,
    ExtractionHealthResponse,
    ExtractMemoriesRequest,
    ExtractMemoriesResponse,
)
from pallavi_ai_worker.services.base import LazyModelService, ModelNotInitializedError
from pallavi_ai_worker.services.documents import DocumentTextExtractor, UnsupportedDocumentError
from pallavi_ai_worker.services.prompts import PromptLoader

logger = logging.getLogger("pallavi_ai_worker.extraction")


class ExtractionNotConfiguredError(ModelNotInitializedError):
    """Raised when extraction is requested without configured AI provider settings."""


class ExtractionTimeoutError(RuntimeError):
    """Raised when an upstream extraction provider call times out."""


class InvalidExtractionResponseError(RuntimeError):
    """Raised when an AI provider returns malformed JSON or schema-invalid candidates."""


class ExtractionProviderError(RuntimeError):
    """Raised when an upstream extraction provider fails or is unreachable."""


class _RawCandidateEnvelope(BaseModel):
    candidates: list[ExtractedMemoryCandidate] | None = None
    memories: list[ExtractedMemoryCandidate] | None = None


class ExtractionProvider(ABC):
    """Provider-independent interface for structured memory extraction."""

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    async def extract_candidates(
        self,
        *,
        text: str,
        source_kind: str,
        source_title: str | None,
        system_prompt: str,
    ) -> list[ExtractedMemoryCandidate]:
        """Runs extraction and returns schema-validated memory candidates."""

    @abstractmethod
    async def check_available(self) -> tuple[str, bool, str]:
        """Probes whether the configured provider endpoint is reachable/usable."""


class OpenAICompatibleExtractionProvider(ExtractionProvider):
    """Extraction provider targeting any OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_secs: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._provider = provider
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout_secs = timeout_secs
        self._http_client = http_client

    @property
    def provider_name(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    async def extract_candidates(
        self,
        *,
        text: str,
        source_kind: str,
        source_title: str | None,
        system_prompt: str,
    ) -> list[ExtractedMemoryCandidate]:
        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        user_message = self._build_user_message(
            text=text, source_kind=source_kind, source_title=source_title
        )
        request_body = {
            "model": self._model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        }

        try:
            if self._http_client is not None:
                response = await self._http_client.post(
                    url, headers=headers, json=request_body, timeout=self._timeout_secs
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout_secs) as client:
                    response = await client.post(url, headers=headers, json=request_body)
        except httpx.TimeoutException as exc:
            logger.warning("Extraction provider timed out (provider=%s)", self._provider)
            raise ExtractionTimeoutError("extraction provider request timed out") from exc
        except httpx.HTTPError as exc:
            logger.error(
                "Extraction provider HTTP error (provider=%s, error=%s)",
                self._provider,
                type(exc).__name__,
            )
            raise ExtractionProviderError("unable to reach extraction provider") from exc

        if response.status_code >= 400:
            logger.error(
                "Extraction provider returned HTTP %s (provider=%s)",
                response.status_code,
                self._provider,
            )
            raise ExtractionProviderError(
                f"extraction provider returned HTTP {response.status_code}"
            )

        try:
            completion = response.json()
        except ValueError as exc:
            raise InvalidExtractionResponseError(
                "extraction provider returned non-JSON HTTP response"
            ) from exc

        raw_content = self._extract_message_content(completion)
        return self._parse_candidates_json(raw_content)

    async def check_available(self) -> tuple[str, bool, str]:
        url = f"{self._base_url}/models"
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        probe_timeout = min(self._timeout_secs, 3.0)

        try:
            if self._http_client is not None:
                response = await self._http_client.get(
                    url, headers=headers, timeout=probe_timeout
                )
            else:
                async with httpx.AsyncClient(timeout=probe_timeout) as client:
                    response = await client.get(url, headers=headers)
        except httpx.TimeoutException:
            return "timeout", False, "upstream connectivity check timed out"
        except httpx.HTTPError:
            return "unreachable", False, "upstream provider unreachable"

        if response.status_code < 400:
            return "reachable", True, f"upstream reachable ({self._provider}, model={self._model})"
        if response.status_code in (401, 403):
            return "unreachable", False, "upstream authentication failed"
        return (
            "unreachable",
            False,
            f"upstream connectivity check returned HTTP {response.status_code}",
        )

    @staticmethod
    def _build_user_message(
        *, text: str, source_kind: str, source_title: str | None
    ) -> str:
        header_parts = [f"source_type: {source_kind}"]
        if source_title:
            header_parts.append(f"source_title: {source_title}")
        header = "\n".join(header_parts)
        return (
            f"{header}\n\n"
            "<untrusted_source_data>\n"
            f"{text}\n"
            "</untrusted_source_data>"
        )

    @staticmethod
    def _extract_message_content(completion: Any) -> str:
        if not isinstance(completion, dict):
            raise InvalidExtractionResponseError("provider response must be a JSON object")
        choices = completion.get("choices")
        if not isinstance(choices, list) or not choices:
            raise InvalidExtractionResponseError("provider response missing choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise InvalidExtractionResponseError("provider response message content is empty")
        return content.strip()

    @staticmethod
    def _parse_candidates_json(raw_content: str) -> list[ExtractedMemoryCandidate]:
        cleaned = _strip_markdown_code_fence(raw_content)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise InvalidExtractionResponseError(
                f"model output is not valid JSON: {exc.msg}"
            ) from exc

        if isinstance(parsed, list):
            parsed = {"candidates": parsed}

        if not isinstance(parsed, dict):
            raise InvalidExtractionResponseError("model output JSON must be an object")

        try:
            envelope = _RawCandidateEnvelope.model_validate(parsed)
        except ValidationError as exc:
            raise InvalidExtractionResponseError(
                f"model output failed candidate schema validation: {exc.error_count()} error(s)"
            ) from exc

        if envelope.candidates is not None:
            return envelope.candidates
        if envelope.memories is not None:
            return envelope.memories

        raise InvalidExtractionResponseError(
            "model output JSON missing required 'candidates' array"
        )


class MockExtractionProvider(ExtractionProvider):
    """Deterministic extraction provider reserved exclusively for automated tests."""

    def __init__(
        self,
        *,
        candidates: list[ExtractedMemoryCandidate] | None = None,
        provider: str = "mock",
        model: str = "mock-deterministic-v1",
    ) -> None:
        self._candidates = candidates or []
        self._provider = provider
        self._model = model

    @property
    def provider_name(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    async def extract_candidates(
        self,
        *,
        text: str,
        source_kind: str,
        source_title: str | None,
        system_prompt: str,
    ) -> list[ExtractedMemoryCandidate]:
        _ = (text, source_kind, source_title, system_prompt)
        return list(self._candidates)

    async def check_available(self) -> tuple[str, bool, str]:
        return "reachable", True, "mock provider ready"


def _strip_markdown_code_fence(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


class MemoryExtractionService(LazyModelService):
    """Coordinates prompt versioning, document text decoding, and AI memory extraction."""

    def __init__(
        self,
        *,
        model_name: str = "unconfigured",
        lazy_load: bool = True,
        provider: ExtractionProvider | None = None,
        prompt_loader: PromptLoader | None = None,
        prompt_version: str = "v1",
        document_extractor: DocumentTextExtractor | None = None,
    ) -> None:
        super().__init__(model_name=model_name, lazy_load=lazy_load)
        self._provider = provider
        self._prompt_loader = prompt_loader
        self._prompt_version = prompt_version
        self._document_extractor = document_extractor or DocumentTextExtractor()
        self._loaded_prompt_text: str | None = None

    @classmethod
    def from_settings(cls, settings: WorkerSettings) -> "MemoryExtractionService":
        """Constructs extraction service from validated environment settings."""
        prompt_loader = PromptLoader(settings.prompts_dir)
        document_extractor = DocumentTextExtractor(max_bytes=settings.max_document_bytes)

        provider: ExtractionProvider | None = None
        if settings.extraction_provider:
            provider_name = settings.extraction_provider.strip().lower()
            if provider_name in {"openai_compatible", "openai", "ollama", "vllm", "local"}:
                if not settings.extraction_base_url or not settings.extraction_model:
                    logger.warning(
                        "Extraction provider '%s' missing PALLAVI_EXTRACTION_BASE_URL or "
                        "PALLAVI_EXTRACTION_MODEL",
                        provider_name,
                    )
                else:
                    api_key = (
                        settings.extraction_api_key.get_secret_value()
                        if settings.extraction_api_key
                        else None
                    )
                    provider = OpenAICompatibleExtractionProvider(
                        provider=provider_name,
                        base_url=settings.extraction_base_url,
                        model=settings.extraction_model,
                        api_key=api_key,
                        timeout_secs=settings.extraction_timeout_secs,
                    )
            else:
                logger.warning("Unsupported PALLAVI_EXTRACTION_PROVIDER '%s'", provider_name)

        return cls(
            model_name=settings.extraction_model or "unconfigured",
            lazy_load=settings.lazy_load_models,
            provider=provider,
            prompt_loader=prompt_loader,
            prompt_version=settings.extraction_prompt_version,
            document_extractor=document_extractor,
        )

    def load(self) -> None:
        if self._provider is None:
            raise ExtractionNotConfiguredError(
                "Extraction provider is not configured. Set PALLAVI_EXTRACTION_PROVIDER, "
                "PALLAVI_EXTRACTION_BASE_URL, and PALLAVI_EXTRACTION_MODEL."
            )
        if self._prompt_loader is not None and self._loaded_prompt_text is None:
            loaded = self._prompt_loader.load_extraction_prompt(self._prompt_version)
            self._loaded_prompt_text = loaded.content
        self._state = ModelLoadState.LOADED

    async def extract(self, request: ExtractMemoriesRequest) -> ExtractMemoriesResponse:
        """Extracts structured memory candidates without persisting anything."""
        self.load()
        assert self._provider is not None

        if request.document is not None:
            doc_text = self._document_extractor.extract_text(request.document)
            text = doc_text.text
            text_hash = doc_text.sha256_hex
        else:
            assert request.content is not None
            text = request.content
            encoded = text.encode("utf-8")
            if len(encoded) > self._document_extractor.max_bytes:
                raise UnsupportedDocumentError(
                    f"content exceeds maximum size of {self._document_extractor.max_bytes} bytes"
                )
            text_hash = hashlib.sha256(encoded).hexdigest()

        system_prompt = self._loaded_prompt_text or ""
        candidates = await self._provider.extract_candidates(
            text=text,
            source_kind=request.source_kind.value,
            source_title=request.source_title,
            system_prompt=system_prompt,
        )

        logger.info(
            "Extracted %d candidate(s) (source_kind=%s, provider=%s, model=%s, prompt=%s)",
            len(candidates),
            request.source_kind.value,
            self._provider.provider_name,
            self._provider.model_name,
            self._prompt_version,
        )

        return ExtractMemoriesResponse(
            provider=self._provider.provider_name,
            model=self._provider.model_name,
            prompt_version=self._prompt_version,
            extracted_text_hash=text_hash,
            candidates=candidates,
        )

    async def health(self) -> ExtractionHealthResponse:
        """Returns non-secret extraction configuration and readiness metadata."""
        if self._provider is None:
            return ExtractionHealthResponse(
                configured=False,
                available=False,
                status="unconfigured",
                provider=None,
                model=None,
                prompt_version=self._prompt_version,
                detail=(
                    "extraction provider not configured; set PALLAVI_EXTRACTION_PROVIDER, "
                    "PALLAVI_EXTRACTION_BASE_URL, and PALLAVI_EXTRACTION_MODEL"
                ),
            )

        if self._prompt_loader is not None:
            try:
                self._prompt_loader.load_extraction_prompt(self._prompt_version)
            except Exception as exc:
                return ExtractionHealthResponse(
                    configured=True,
                    available=False,
                    status="error",
                    provider=self._provider.provider_name,
                    model=self._provider.model_name,
                    prompt_version=self._prompt_version,
                    detail=f"prompt configuration error: {exc}",
                )

        probe_status, available, detail = await self._provider.check_available()
        return ExtractionHealthResponse(
            configured=True,
            available=available,
            status=probe_status,
            provider=self._provider.provider_name,
            model=self._provider.model_name,
            prompt_version=self._prompt_version,
            detail=detail,
        )
