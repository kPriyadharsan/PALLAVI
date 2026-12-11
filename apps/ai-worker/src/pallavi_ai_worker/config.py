"""Environment-based configuration for the PALLAVI Python AI worker."""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_LOCAL_ENVS = {"development", "dev", "local"}
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _default_prompts_dir() -> str:
    """Resolves the repository `llm/prompts` directory relative to this module."""
    candidate = Path(__file__).resolve().parents[4] / "llm" / "prompts"
    return str(candidate)


def _default_env_files() -> tuple[str, str]:
    """Resolves `.env` from the repository root first, then current working directory."""
    repo_env = Path(__file__).resolve().parents[4] / ".env"
    return (str(repo_env), ".env")


class WorkerSettings(BaseSettings):
    """Validated runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=_default_env_files(),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # Primary PALLAVI_* names take precedence; SALLAVI_* aliases remain for migration.
    pallavi_env: str = Field(
        default="development", validation_alias=AliasChoices("PALLAVI_ENV", "SALLAVI_ENV")
    )
    host: str = Field(default="127.0.0.1", alias="AI_WORKER_HOST")
    port: int = Field(default=8090, ge=1, le=65535, alias="AI_WORKER_PORT")
    log_level: str = Field(default="INFO", alias="AI_WORKER_LOG_LEVEL")
    cors_allowed_origins: str = Field(
        default="http://127.0.0.1:8080,http://localhost:8080",
        alias="AI_WORKER_CORS_ALLOWED_ORIGINS",
    )
    internal_token: SecretStr | None = Field(default=None, alias="AI_WORKER_INTERNAL_TOKEN")

    # Milestone 03 Embedding Engine Configuration (BAAI/bge-m3)
    embedding_provider: str | None = Field(
        default=None, alias="PALLAVI_EMBEDDING_PROVIDER"
    )
    embedding_model: str = Field(
        default="BAAI/bge-m3",
        validation_alias=AliasChoices("PALLAVI_EMBEDDING_MODEL", "AI_EMBEDDING_MODEL"),
    )
    embedding_device: str = Field(default="cpu", alias="PALLAVI_EMBEDDING_DEVICE")
    embedding_model_path: str | None = Field(default=None, alias="PALLAVI_EMBEDDING_MODEL_PATH")
    embedding_batch_size: int = Field(
        default=32, ge=1, le=256, alias="PALLAVI_EMBEDDING_BATCH_SIZE"
    )
    embedding_max_length: int = Field(
        default=8192, ge=64, le=8192, alias="PALLAVI_EMBEDDING_MAX_LENGTH"
    )
    embedding_local_files_only: bool = Field(
        default=False, alias="PALLAVI_EMBEDDING_LOCAL_FILES_ONLY"
    )
    reranker_enabled: bool = Field(default=True, alias="PALLAVI_RERANKER_ENABLED")
    reranker_provider: str | None = Field(default=None, alias="PALLAVI_RERANKER_PROVIDER")
    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        validation_alias=AliasChoices("PALLAVI_RERANKER_MODEL", "AI_RERANKER_MODEL"),
    )
    reranker_device: str = Field(default="cpu", alias="PALLAVI_RERANKER_DEVICE")
    reranker_model_path: str | None = Field(default=None, alias="PALLAVI_RERANKER_MODEL_PATH")
    reranker_model_revision: str | None = Field(default=None, alias="PALLAVI_RERANKER_REVISION")
    reranker_batch_size: int = Field(
        default=1, ge=1, le=64, alias="PALLAVI_RERANKER_BATCH_SIZE"
    )
    reranker_max_length: int = Field(
        default=512, ge=64, le=8192, alias="PALLAVI_RERANKER_MAX_LENGTH"
    )
    reranker_max_candidates: int = Field(
        default=30, ge=1, le=256, alias="PALLAVI_RERANKER_MAX_CANDIDATES"
    )
    reranker_normalize: bool = Field(default=True, alias="PALLAVI_RERANKER_NORMALIZE")
    reranker_local_files_only: bool = Field(
        default=False, alias="PALLAVI_RERANKER_LOCAL_FILES_ONLY"
    )
    model_residency_policy: str = Field(default="single", alias="PALLAVI_MODEL_RESIDENCY_POLICY")
    lazy_load_models: bool = Field(default=True, alias="AI_LAZY_LOAD_MODELS")
    dense_embedding_dimension: int = Field(default=1024, ge=1, alias="QDRANT_DENSE_VECTOR_SIZE")

    # Milestone 02/02.1 Extraction Engine Configuration
    extraction_provider: str | None = Field(
        default=None,
        validation_alias=AliasChoices("PALLAVI_EXTRACTION_PROVIDER", "SALLAVI_EXTRACTION_PROVIDER"),
    )
    extraction_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("PALLAVI_EXTRACTION_BASE_URL", "SALLAVI_EXTRACTION_BASE_URL"),
    )
    extraction_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("PALLAVI_EXTRACTION_API_KEY", "SALLAVI_EXTRACTION_API_KEY"),
    )
    extraction_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "PALLAVI_EXTRACTION_MODEL", "SALLAVI_EXTRACTION_MODEL", "AI_EXTRACTION_MODEL"
        ),
    )
    extraction_timeout_secs: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
        validation_alias=AliasChoices(
            "PALLAVI_EXTRACTION_TIMEOUT_SECS", "SALLAVI_EXTRACTION_TIMEOUT_SECS"
        ),
    )
    extraction_prompt_version: str = Field(
        default="v2",
        validation_alias=AliasChoices(
            "PALLAVI_EXTRACTION_PROMPT_VERSION", "SALLAVI_EXTRACTION_PROMPT_VERSION"
        ),
    )
    prompts_dir: str = Field(
        default_factory=_default_prompts_dir,
        validation_alias=AliasChoices("PALLAVI_PROMPTS_DIR", "SALLAVI_PROMPTS_DIR"),
    )
    max_document_bytes: int = Field(
        default=2 * 1024 * 1024, ge=1, alias="INGESTION_MAX_DOCUMENT_BYTES"
    )

    def is_local_dev(self) -> bool:
        """Returns True only in local development environments."""
        return self.pallavi_env.strip().lower() in _LOCAL_ENVS

    @field_validator("cors_allowed_origins")
    @classmethod
    def reject_wildcard_cors(cls, value: str) -> str:
        origins = [item.strip() for item in value.split(",") if item.strip()]
        if not origins:
            raise ValueError("AI_WORKER_CORS_ALLOWED_ORIGINS must specify at least one origin")
        if "*" in origins:
            raise ValueError("Wildcard '*' CORS origin is disallowed")
        return ",".join(origins)

    @field_validator(
        "internal_token",
        "embedding_provider",
        "embedding_model_path",
        "reranker_provider",
        "reranker_model_path",
        "reranker_model_revision",
        "extraction_provider",
        "extraction_base_url",
        "extraction_api_key",
        "extraction_model",
        mode="before",
    )
    @classmethod
    def normalize_empty_optional(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model_residency_policy")
    @classmethod
    def validate_residency_policy(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"single", "shared"}:
            raise ValueError("PALLAVI_MODEL_RESIDENCY_POLICY must be 'single' or 'shared'")
        return normalized

    @field_validator("extraction_base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().rstrip("/")
        if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
            raise ValueError("PALLAVI_EXTRACTION_BASE_URL must start with http:// or https://")
        return cleaned

    @model_validator(mode="after")
    def enforce_internal_auth_security(self) -> "WorkerSettings":
        if not self.is_local_dev() and self.internal_token is None:
            raise ValueError(
                "AI_WORKER_INTERNAL_TOKEN is required outside local development"
            )
        if self.host.strip().lower() not in _LOOPBACK_HOSTS and self.internal_token is None:
            raise ValueError(
                "AI_WORKER_INTERNAL_TOKEN is required when binding AI worker to a non-loopback host"
            )
        return self

    def parsed_cors_origins(self) -> list[str]:
        """Returns validated allowed CORS origins as a list."""
        return [item.strip() for item in self.cors_allowed_origins.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> WorkerSettings:
    """Cached settings loader for dependency injection."""
    return WorkerSettings()
