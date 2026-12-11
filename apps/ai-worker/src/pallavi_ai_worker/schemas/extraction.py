"""Pydantic contracts for AI-driven memory extraction and document ingestion."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class ExtractionSourceKind(StrEnum):
    """Origin category of raw text undergoing memory extraction."""

    MANUAL = "manual"
    CONVERSATION = "conversation"
    DOCUMENT = "document"
    OBSERVATION = "observation"
    TOOL_OUTPUT = "tool_output"
    SYSTEM = "system"


class MemoryCandidateType(StrEnum):
    """Memory types aligned with the Rust domain crate."""

    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    PREFERENCE = "preference"
    FACT = "fact"
    WORKING = "working"


class ExtractionDocumentPayload(BaseModel):
    """Base64-encoded document payload sent from Rust for safe text extraction."""

    filename: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(min_length=1, max_length=128)
    content_base64: str = Field(min_length=1)


class ExtractMemoriesRequest(BaseModel):
    """Input payload requesting structured memory candidates from text or document content."""

    source_kind: ExtractionSourceKind
    source_ref: str = Field(min_length=1, max_length=128)
    source_title: str | None = Field(default=None, max_length=2048)
    content: str | None = Field(default=None, max_length=200_000)
    document: ExtractionDocumentPayload | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("source_ref")
    @classmethod
    def require_non_blank_ref(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("source_ref cannot be blank")
        return trimmed

    @field_validator("content")
    @classmethod
    def normalize_content(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("content cannot be blank")
        return trimmed

    @model_validator(mode="after")
    def require_content_or_document(self) -> "ExtractMemoriesRequest":
        if self.content is None and self.document is None:
            raise ValueError("either 'content' or 'document' must be provided")
        if self.content is not None and self.document is not None:
            raise ValueError("provide either 'content' or 'document', not both")
        return self


class ExtractedMemoryCandidate(BaseModel):
    """Candidate memory item proposed for validation and persistence by the Rust core."""

    content: str = Field(min_length=1, max_length=100_000)
    memory_type: MemoryCandidateType
    importance: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    entities: list[str] = Field(default_factory=list, max_length=32)
    tags: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("content")
    @classmethod
    def require_non_blank_content(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("candidate content cannot be blank")
        return trimmed

    @field_validator("entities", "tags")
    @classmethod
    def normalize_labels(cls, items: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in items:
            trimmed = item.strip()
            if not trimmed:
                continue
            key = trimmed.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(trimmed[:128])
        return cleaned


class ExtractMemoriesResponse(BaseModel):
    """Response containing extracted memory candidates and provenance metadata."""

    provider: str
    model: str
    prompt_version: str
    extracted_text_hash: str | None = None
    candidates: list[ExtractedMemoryCandidate] = Field(default_factory=list)


class ExtractionHealthResponse(BaseModel):
    """Non-secret configuration and readiness status for the extraction service."""

    configured: bool
    available: bool
    status: str
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    detail: str
