"""Environment-based configuration for the SALLAVI Python AI worker."""

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class WorkerSettings(BaseSettings):
    """Validated runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    sallavi_env: str = Field(default="development", alias="SALLAVI_ENV")
    host: str = Field(default="127.0.0.1", alias="AI_WORKER_HOST")
    port: int = Field(default=8090, ge=1, le=65535, alias="AI_WORKER_PORT")
    log_level: str = Field(default="INFO", alias="AI_WORKER_LOG_LEVEL")
    cors_allowed_origins: str = Field(
        default="http://127.0.0.1:8080,http://localhost:8080",
        alias="AI_WORKER_CORS_ALLOWED_ORIGINS",
    )
    internal_token: SecretStr | None = Field(default=None, alias="AI_WORKER_INTERNAL_TOKEN")

    embedding_model: str = Field(default="BAAI/bge-m3", alias="AI_EMBEDDING_MODEL")
    reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3", alias="AI_RERANKER_MODEL")
    extraction_model: str = Field(default="unconfigured", alias="AI_EXTRACTION_MODEL")
    lazy_load_models: bool = Field(default=True, alias="AI_LAZY_LOAD_MODELS")
    dense_embedding_dimension: int = Field(default=1024, ge=1, alias="QDRANT_DENSE_VECTOR_SIZE")

    @field_validator("cors_allowed_origins")
    @classmethod
    def reject_wildcard_cors(cls, value: str) -> str:
        origins = [item.strip() for item in value.split(",") if item.strip()]
        if not origins:
            raise ValueError("AI_WORKER_CORS_ALLOWED_ORIGINS must specify at least one origin")
        if "*" in origins:
            raise ValueError("Wildcard '*' CORS origin is disallowed")
        return ",".join(origins)

    @field_validator("internal_token", mode="before")
    @classmethod
    def normalize_empty_token(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def parsed_cors_origins(self) -> list[str]:
        """Returns validated allowed CORS origins as a list."""
        return [item.strip() for item in self.cors_allowed_origins.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> WorkerSettings:
    """Cached settings loader for dependency injection."""
    return WorkerSettings()
