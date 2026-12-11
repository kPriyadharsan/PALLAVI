"""Cross-encoder relevance reranking service using BAAI/bge-reranker-v2-m3."""

import asyncio
import importlib.util
import logging
import math
import time
from abc import ABC, abstractmethod
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from pallavi_ai_worker.config import WorkerSettings
from pallavi_ai_worker.schemas.common import ModelLoadState
from pallavi_ai_worker.schemas.reranking import (
    RerankerHealthResponse,
    RerankRequest,
    RerankResponse,
    RerankScoredItem,
)
from pallavi_ai_worker.services.base import LazyModelService, ModelNotInitializedError
from pallavi_ai_worker.services.residency import ModelResidencyCoordinator

logger = logging.getLogger("pallavi_ai_worker.reranking")


class RerankerNotConfiguredError(ModelNotInitializedError):
    """Raised when reranking is requested without an enabled reranker configuration."""


class RerankerUnavailableError(ModelNotInitializedError):
    """Raised when BGE Reranker dependencies, weights, or sufficient RAM are unavailable."""


class RerankerValidationError(ValueError):
    """Raised when a reranking request violates configured bounds."""


class RerankerInferenceError(RuntimeError):
    """Raised when cross-encoder scoring fails or returns invalid values."""


class RerankerBackend(ABC):
    """Abstract cross-encoder backend allowing mocked offline unit tests."""

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @abstractmethod
    def is_loaded(self) -> bool: ...

    def unload(self) -> bool:
        return False

    @abstractmethod
    def availability_status(self) -> tuple[str, bool, str]:
        """Returns `(status, available, detail)` without downloading weights."""

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def score_sync(self, query: str, texts: list[str]) -> list[float]: ...


class MockRerankerBackend(RerankerBackend):
    """Deterministic lexical-overlap mock scorer for offline unit tests (never used in prod)."""

    def __init__(self, *, loaded: bool = True) -> None:
        self._loaded = loaded

    @property
    def provider_name(self) -> str:
        return "mock_bge_reranker"

    def is_loaded(self) -> bool:
        return self._loaded

    def unload(self) -> bool:
        if not self._loaded:
            return False
        self._loaded = False
        return True

    def availability_status(self) -> tuple[str, bool, str]:
        if self._loaded:
            return "ready", True, "mock reranker backend ready"
        return "lazy_unloaded", True, "mock reranker backend ready for lazy load"

    def load(self) -> None:
        self._loaded = True

    def score_sync(self, query: str, texts: list[str]) -> list[float]:
        q_terms = {w.strip(".,?!:;()[]\"'").lower() for w in query.split() if w.strip()}
        scores: list[float] = []
        for text in texts:
            doc_terms = {w.strip(".,?!:;()[]\"'").lower() for w in text.split() if w.strip()}
            if not q_terms or not doc_terms:
                scores.append(0.0)
                continue
            overlap = len(q_terms & doc_terms) / max(1, len(q_terms))
            scores.append(round(min(0.99, 0.1 + 0.85 * overlap), 6))
        return scores


class FlagEmbeddingRerankerBackend(RerankerBackend):
    """Lazy BAAI/bge-reranker-v2-m3 backend powered by FlagEmbedding + CPU/GPU PyTorch."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        model_path: str | None = None,
        device: str = "cpu",
        batch_size: int = 1,
        max_length: int = 512,
        normalize: bool = True,
        local_files_only: bool = False,
    ) -> None:
        self._model_name = model_name
        self._model_path = model_path
        self._device = device
        self._batch_size = batch_size
        self._max_length = max_length
        self._normalize = normalize
        self._local_files_only = local_files_only
        self._model: Any = None
        self._resolved_device: str = device

    @property
    def provider_name(self) -> str:
        return "bge_reranker"

    def is_loaded(self) -> bool:
        return self._model is not None

    def unload(self) -> bool:
        if self._model is None:
            return False
        self._model = None
        return True

    def _dependencies_installed(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("torch") is None:
            return False, "PyTorch ('torch') is not installed in .venv"
        if importlib.util.find_spec("FlagEmbedding") is None:
            return False, "FlagEmbedding is not installed in .venv (install .[embeddings])"
        return True, None

    def availability_status(self) -> tuple[str, bool, str]:
        if self._model is not None:
            return (
                "ready",
                True,
                f"BGE Reranker loaded ({self._model_name} on {self._resolved_device})",
            )

        installed, reason = self._dependencies_installed()
        if not installed:
            return "not_installed", False, reason or "reranker dependencies not installed"

        if self._model_path:
            target = Path(self._model_path)
            if not target.exists():
                return (
                    "not_downloaded",
                    False,
                    f"PALLAVI_RERANKER_MODEL_PATH does not exist: {self._model_path}",
                )
            return "lazy_unloaded", True, f"local BGE Reranker path ready ({self._model_path})"

        if self._local_files_only:
            hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
            slug = f"models--{self._model_name.replace('/', '--')}"
            if not (hf_cache / slug).exists():
                return (
                    "not_downloaded",
                    False,
                    f"reranker '{self._model_name}' not cached locally and downloads disabled",
                )

        return (
            "lazy_unloaded",
            True,
            f"BGE Reranker configured for lazy loading ({self._model_name})",
        )

    def load(self) -> None:
        if self._model is not None:
            return

        installed, reason = self._dependencies_installed()
        if not installed:
            raise RerankerUnavailableError(reason or "reranker dependencies not installed")

        import torch  # type: ignore[import-not-found]
        from FlagEmbedding import FlagReranker  # type: ignore[import-not-found]

        requested_device = self._device.strip().lower()
        if requested_device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        elif requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise RerankerUnavailableError(
                f"PALLAVI_RERANKER_DEVICE='{self._device}' requested CUDA, "
                "but no CUDA GPU is available"
            )
        else:
            resolved_device = requested_device

        model_source = self._model_path or self._model_name
        if self._model_path and not Path(self._model_path).exists():
            raise RerankerUnavailableError(
                f"Configured PALLAVI_RERANKER_MODEL_PATH does not exist: {self._model_path}"
            )

        use_fp16 = resolved_device.startswith("cuda")
        try:
            self._model = FlagReranker(
                model_source,
                use_fp16=use_fp16,
                devices=resolved_device,
                batch_size=self._batch_size,
                max_length=self._max_length,
                normalize=self._normalize,
            )
            self._resolved_device = resolved_device
        except MemoryError as exc:
            self._model = None
            raise RerankerUnavailableError(
                f"Insufficient RAM loading reranker '{model_source}' on '{resolved_device}': {exc}"
            ) from exc
        except Exception as exc:
            self._model = None
            raise RerankerUnavailableError(
                f"Failed loading BGE Reranker '{model_source}' on '{resolved_device}': {exc}"
            ) from exc

    def score_sync(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            self.load()
        assert self._model is not None

        pairs = [(query, text) for text in texts]
        raw_scores = self._model.compute_score(
            pairs,
            batch_size=min(self._batch_size, max(1, len(pairs))),
            max_length=self._max_length,
            normalize=self._normalize,
        )

        if isinstance(raw_scores, (int, float)):
            return [float(raw_scores)]
        if hasattr(raw_scores, "tolist"):
            converted = raw_scores.tolist()
            if isinstance(converted, (int, float)):
                return [float(converted)]
            return [float(val) for val in converted]
        return [float(val) for val in raw_scores]


def _detect_model_revision(explicit_revision: str | None, model_path: str | None) -> str | None:
    if explicit_revision:
        return explicit_revision
    if model_path:
        path = Path(model_path)
        if path.parent.name == "snapshots" and len(path.name) >= 7:
            return path.name
    return None


class BgeRerankerService(LazyModelService):
    """Lazy-initialized BGE Reranker service with RAM residency coordination."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        lazy_load: bool = True,
        *,
        enabled: bool = True,
        provider_name: str | None = None,
        device: str = "cpu",
        model_path: str | None = None,
        model_revision: str | None = None,
        batch_size: int = 1,
        max_candidates: int = 30,
        normalize: bool = True,
        backend: RerankerBackend | None = None,
        residency: ModelResidencyCoordinator | None = None,
    ) -> None:
        super().__init__(model_name=model_name, lazy_load=lazy_load)
        self.enabled = enabled
        self.provider_name = provider_name
        self.device = device
        self.model_path = model_path
        self.model_revision = _detect_model_revision(model_revision, model_path)
        self.batch_size = batch_size
        self.max_candidates = max_candidates
        self.normalize = normalize
        self._backend = backend
        self._residency = residency
        self._loading = False
        self._last_error: str | None = None
        self._lock = asyncio.Lock()
        if self._residency is not None:
            self._residency.register(self)

    def is_loaded(self) -> bool:
        return self._backend is not None and self._backend.is_loaded()

    def unload(self) -> bool:
        if self._backend is None:
            return False
        unloaded = self._backend.unload()
        if unloaded:
            self._state = ModelLoadState.LAZY_UNLOADED
        return unloaded

    @classmethod
    def from_settings(
        cls,
        settings: WorkerSettings,
        residency: ModelResidencyCoordinator | None = None,
    ) -> "BgeRerankerService":
        """Constructs the reranker service lazily from validated worker settings."""
        provider = settings.reranker_provider
        backend: RerankerBackend | None = None
        if settings.reranker_enabled and provider:
            normalized = provider.strip().lower()
            if normalized in {"bge_reranker", "bge-reranker-v2-m3", "flag_embedding", "local"}:
                backend = FlagEmbeddingRerankerBackend(
                    model_name=settings.reranker_model,
                    model_path=settings.reranker_model_path,
                    device=settings.reranker_device,
                    batch_size=settings.reranker_batch_size,
                    max_length=settings.reranker_max_length,
                    normalize=settings.reranker_normalize,
                    local_files_only=settings.reranker_local_files_only,
                )
            else:
                logger.warning("Unsupported PALLAVI_RERANKER_PROVIDER '%s'", provider)

        return cls(
            model_name=settings.reranker_model,
            lazy_load=settings.lazy_load_models,
            enabled=settings.reranker_enabled,
            provider_name=provider,
            device=settings.reranker_device,
            model_path=settings.reranker_model_path,
            model_revision=settings.reranker_model_revision,
            batch_size=settings.reranker_batch_size,
            max_candidates=settings.reranker_max_candidates,
            normalize=settings.reranker_normalize,
            backend=backend,
            residency=residency,
        )

    def load(self) -> None:
        if not self.enabled:
            raise RerankerNotConfiguredError(
                "Reranker is disabled via PALLAVI_RERANKER_ENABLED=false."
            )
        if self._backend is None:
            if not self.provider_name:
                raise RerankerNotConfiguredError(
                    "Reranker not configured. Set PALLAVI_RERANKER_PROVIDER=bge_reranker."
                )
            raise RerankerUnavailableError(
                f"Unsupported PALLAVI_RERANKER_PROVIDER '{self.provider_name}'."
            )

        self._loading = True
        try:
            self._backend.load()
            self._state = ModelLoadState.LOADED
            self._last_error = None
        except Exception as exc:
            self._state = ModelLoadState.ERROR
            self._last_error = str(exc)
            raise
        finally:
            self._loading = False

    def health(self) -> RerankerHealthResponse:
        """Reports honest reranker availability without auto-downloading weights."""
        policy = self._residency.policy if self._residency is not None else "single"
        if not self.enabled:
            return RerankerHealthResponse(
                configured=False,
                available=False,
                status="disabled",
                provider=self.provider_name,
                model=self.model_name,
                model_revision=self.model_revision,
                device=self.device,
                model_path=self.model_path,
                residency_policy=policy,
                detail="reranker disabled via PALLAVI_RERANKER_ENABLED=false",
            )
        if self._loading:
            return RerankerHealthResponse(
                configured=True,
                available=False,
                status="loading",
                provider=self.provider_name,
                model=self.model_name,
                model_revision=self.model_revision,
                device=self.device,
                model_path=self.model_path,
                residency_policy=policy,
                detail="BGE Reranker model is currently loading",
            )
        if self._backend is None:
            status = "unconfigured" if not self.provider_name else "error"
            detail = (
                "reranker provider not configured; set PALLAVI_RERANKER_PROVIDER=bge_reranker"
                if not self.provider_name
                else f"unsupported PALLAVI_RERANKER_PROVIDER '{self.provider_name}'"
            )
            return RerankerHealthResponse(
                configured=bool(self.provider_name),
                available=False,
                status=status,
                provider=self.provider_name,
                model=self.model_name,
                model_revision=self.model_revision,
                device=self.device,
                model_path=self.model_path,
                residency_policy=policy,
                detail=detail,
            )
        if self._last_error and not self._backend.is_loaded():
            return RerankerHealthResponse(
                configured=True,
                available=False,
                status="error",
                provider=self._backend.provider_name,
                model=self.model_name,
                model_revision=self.model_revision,
                device=self.device,
                model_path=self.model_path,
                residency_policy=policy,
                detail=self._last_error,
            )

        status, available, detail = self._backend.availability_status()
        return RerankerHealthResponse(
            configured=True,
            available=available,
            status=status,
            provider=self._backend.provider_name,
            model=self.model_name,
            model_revision=self.model_revision,
            device=self.device,
            model_path=self.model_path,
            residency_policy=policy,
            detail=detail,
        )

    async def rerank(self, request: RerankRequest) -> RerankResponse:
        """Scores and orders candidate texts against `request.query` using cross-encoder weights."""
        if len(request.candidates) > self.max_candidates:
            raise RerankerValidationError(
                f"candidate count {len(request.candidates)} exceeds limit {self.max_candidates}"
            )
        if not self.enabled:
            raise RerankerNotConfiguredError(
                "Reranker is disabled via PALLAVI_RERANKER_ENABLED=false."
            )

        started = time.perf_counter()
        async with self._lock:
            residency_ctx = (
                self._residency.acquire_for(self) if self._residency is not None else nullcontext()
            )
            async with residency_ctx:
                if self._backend is None or not self._backend.is_loaded():
                    await asyncio.to_thread(self.load)

                assert self._backend is not None
                texts = [item.text for item in request.candidates]
                try:
                    raw_scores = await asyncio.to_thread(
                        self._backend.score_sync,
                        request.query,
                        texts,
                    )
                except RerankerUnavailableError:
                    raise
                except MemoryError as exc:
                    raise RerankerUnavailableError(
                        f"insufficient memory during BGE Reranker inference: {exc}"
                    ) from exc
                except Exception as exc:
                    logger.exception("BGE Reranker inference failed: %s", type(exc).__name__)
                    raise RerankerInferenceError(f"reranker inference failed: {exc}") from exc

        if len(raw_scores) != len(request.candidates):
            raise RerankerInferenceError(
                f"score count mismatch: expected {len(request.candidates)}, got {len(raw_scores)}"
            )

        scored_with_index: list[tuple[int, RerankScoredItem]] = []
        for idx, (cand, raw_score) in enumerate(zip(request.candidates, raw_scores, strict=True)):
            val = float(raw_score)
            if not math.isfinite(val):
                raise RerankerInferenceError("reranker produced non-finite relevance score")
            scored_with_index.append((idx, RerankScoredItem(id=cand.id, score=val)))

        scored_with_index.sort(key=lambda pair: (-pair[1].score, pair[0]))
        ordered = [pair[1] for pair in scored_with_index[: request.top_n]]
        latency_ms = int((time.perf_counter() - started) * 1000)

        policy = self._residency.policy if self._residency is not None else "single"
        return RerankResponse(
            model=self.model_name,
            model_revision=self.model_revision,
            results=ordered,
            metadata={
                "device": self.device,
                "batch_size": self.batch_size,
                "candidates_scored": len(request.candidates),
                "truncated_to_top_n": len(ordered),
                "normalized": self.normalize,
                "latency_ms": latency_ms,
                "residency_policy": policy,
            },
        )
