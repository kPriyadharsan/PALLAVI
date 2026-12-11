"""Pydantic contracts for future LLM-driven memory extraction."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class ExtractionSourceKind(StrEnum):
    """Origin category of raw text undergoing memory extraction."""

    CONVERSATION = "conversation"
    DOCUMENT = "document"
    OBSERVATION = "observation"
    TOOL_OUTPUT = "tool_output"


class MemoryCandidateType(StrEnum):
    """Memory types aligned with the Rust domain crate."""

    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    PREFERENCE = "preference"
    FACT = "fact"
    WORKING = "working"


class ExtractMemoriesRequest(BaseModel):
    """Input payload requesting structured memory candidates from raw content."""

    source_kind: ExtractionSourceKind
    source_ref: str = Field(min_length=1, max_length=128)
    content: str = Field(min_length=1, max_length=100_000)
    context: dict[str, Any] = Field(default_factory=dict)

    @field_validator("source_ref", "content")
    @classmethod
    def require_non_blank(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("field cannot be blank")
        return trimmed


class ExtractedMemoryCandidate(BaseModel):
    """Candidate memory item proposed for validation and persistence by the Rust core."""

    memory_type: MemoryCandidateType
    content: str = Field(min_length=1, max_length=100_000)
    importance: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractMemoriesResponse(BaseModel):
    """Response containing extracted memory candidates."""

    model: str
    candidates: list[ExtractedMemoryCandidate] = Field(default_factory=list)
