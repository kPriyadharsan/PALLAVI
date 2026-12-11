"""Embedding service module for BAAI/bge-m3 dense (1024-dim) and sparse inference."""

import asyncio
import importlib.util
import logging
import math
from abc import ABC, abstractmethod
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from pallavi_ai_worker.config import WorkerSettings
from pallavi_ai_worker.schemas.common import ModelLoadState
from pallavi_ai_worker.schemas.embeddings import (
    DenseSparseEmbeddingItem,
    EmbedBatchRequest,
    EmbedBatchResponse,
    EmbeddingHealthResponse,
    SparseVectorPayload,
)
from pallavi_ai_worker.services.base import LazyModelService, ModelNotInitializedError
from pallavi_ai_worker.services.residency import ModelResidencyCoordinator

logger = logging.getLogger("pallavi_ai_worker.embeddings")


class EmbeddingNotConfiguredError(ModelNotInitializedError):
    """Raised when embedding inference is requested without a configured provider."""


class EmbeddingModelUnavailableError(ModelNotInitializedError):
    """Raised when BGE-M3 dependencies or weights are not installed/available."""


class EmbeddingValidationError(ValueError):
    """Raised when an embedding request or model output fails validation."""


class EmbeddingInferenceError(RuntimeError):
    """Raised when embedding model execution fails."""


class EmbeddingBackend(ABC):
    """Abstract inference backend allowing mocked tests without downloading weights."""

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def availability_status(self) -> tuple[str, bool, str]:
        """Returns `(status, available, detail)` without downloading weights."""

    @abstractmethod
    def load(self) -> None: ...

    def unload(self) -> bool:
        """Releases resident model weights if loaded."""
        return False

    @abstractmethod
    def encode_sync(
        self,
        texts: list[str],
        *,
        return_dense: bool,
        return_sparse: bool,
    ) -> tuple[list[list[float]], list[dict[int, float]]]: ...


class MockEmbeddingBackend(EmbeddingBackend):
    """Deterministic in-memory embedding backend for offline unit tests."""

    def __init__(self, *, dimension: int = 1024, loaded: bool = True) -> None:
        self._dimension = dimension
        self._loaded = loaded

    @property
    def provider_name(self) -> str:
        return "mock_bge_m3"

    def is_loaded(self) -> bool:
        return self._loaded

    def availability_status(self) -> tuple[str, bool, str]:
        if self._loaded:
            return "ready", True, "mock embedding backend ready"
        return "lazy_unloaded", True, "mock embedding backend ready for lazy load"

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> bool:
        if not self._loaded:
            return False
        self._loaded = False
        return True

    def encode_sync(
        self,
        texts: list[str],
        *,
        return_dense: bool,
        return_sparse: bool,
    ) -> tuple[list[list[float]], list[dict[int, float]]]:
        dense_rows: list[list[float]] = []
        sparse_rows: list[dict[int, float]] = []
        for text in texts:
            if return_dense:
                vec = [0.0] * self._dimension
                for idx, ch in enumerate(text.encode("utf-8")):
                    vec[idx % self._dimension] += (ch % 31 + 1) / 100.0
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                dense_rows.append([v / norm for v in vec])
            if return_sparse:
                weights: dict[int, float] = {}
                for word in text.lower().split():
                    token_id = abs(hash(word)) % 100_000
                    weights[token_id] = weights.get(token_id, 0.0) + 1.0
                sparse_rows.append(weights)
        return dense_rows, sparse_rows


class FlagEmbeddingBgeM3Backend(EmbeddingBackend):
    """Lazy BAAI/bge-m3 backend powered by FlagEmbedding + PyTorch."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-m3",
        model_path: str | None = None,
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 8192,
        local_files_only: bool = False,
    ) -> None:
        self._model_name = model_name
        self._model_path = model_path
        self._device = device
        self._batch_size = batch_size
        self._max_length = max_length
        self._local_files_only = local_files_only
        self._model: Any = None
        self._resolved_device: str = device

    @property
    def provider_name(self) -> str:
        return "bge_m3"

    def is_loaded(self) -> bool:
        return self._model is not None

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
                f"BGE-M3 loaded ({self._model_name} on {self._resolved_device})",
            )

        installed, reason = self._dependencies_installed()
        if not installed:
            return "not_installed", False, reason or "embedding dependencies not installed"

        if self._model_path:
            target = Path(self._model_path)
            if not target.exists():
                return (
                    "not_downloaded",
                    False,
                    f"PALLAVI_EMBEDDING_MODEL_PATH does not exist: {self._model_path}",
                )
            return "lazy_unloaded", True, f"local BGE-M3 path ready ({self._model_path})"

        if self._local_files_only:
            hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
            slug = f"models--{self._model_name.replace('/', '--')}"
            if not (hf_cache / slug).exists():
                return (
                    "not_downloaded",
                    False,
                    f"model '{self._model_name}' not cached locally and downloads disabled",
                )

        return "lazy_unloaded", True, f"BGE-M3 configured for lazy loading ({self._model_name})"

    def load(self) -> None:
        if self._model is not None:
            return

        installed, reason = self._dependencies_installed()
        if not installed:
            raise EmbeddingModelUnavailableError(reason or "embedding dependencies not installed")

        import torch  # type: ignore[import-not-found]
        from FlagEmbedding import BGEM3FlagModel  # type: ignore[import-not-found]

        requested_device = self._device.strip().lower()
        if requested_device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        elif requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise EmbeddingModelUnavailableError(
                f"PALLAVI_EMBEDDING_DEVICE='{self._device}' requested CUDA, "
                "but no CUDA GPU is available"
            )
        else:
            resolved_device = requested_device

        model_source = self._model_path or self._model_name
        if self._model_path and not Path(self._model_path).exists():
            raise EmbeddingModelUnavailableError(
                f"Configured PALLAVI_EMBEDDING_MODEL_PATH does not exist: {self._model_path}"
            )

        use_fp16 = resolved_device.startswith("cuda")
        try:
            self._model = BGEM3FlagModel(
                model_source,
                use_fp16=use_fp16,
                devices=resolved_device,
            )
            self._resolved_device = resolved_device
        except MemoryError as exc:
            self._model = None
            raise EmbeddingModelUnavailableError(
                f"Insufficient RAM loading BGE-M3 '{model_source}' on '{resolved_device}': {exc}"
            ) from exc
        except Exception as exc:
            raise EmbeddingModelUnavailableError(
                f"Failed loading BGE-M3 model '{model_source}' on '{resolved_device}': {exc}"
            ) from exc

    def unload(self) -> bool:
        if self._model is None:
            return False
        self._model = None
        return True

    def encode_sync(
        self,
        texts: list[str],
        *,
        return_dense: bool,
        return_sparse: bool,
    ) -> tuple[list[list[float]], list[dict[int, float]]]:
        if self._model is None:
            self.load()
        assert self._model is not None

        output = self._model.encode(
            texts,
            batch_size=min(self._batch_size, max(1, len(texts))),
            max_length=self._max_length,
            return_dense=return_dense,
            return_sparse=return_sparse,
            return_colbert_vecs=False,
        )

        dense_rows: list[list[float]] = []
        if return_dense:
            raw_dense = output.get("dense_vecs")
            if raw_dense is None:
                raise EmbeddingInferenceError("BGE-M3 output missing 'dense_vecs'")
            dense_rows = [
                [float(x) for x in (row.tolist() if hasattr(row, "tolist") else row)]
                for row in raw_dense
            ]

        sparse_rows: list[dict[int, float]] = []
        if return_sparse:
            raw_sparse = output.get("lexical_weights")
            if raw_sparse is None:
                raise EmbeddingInferenceError("BGE-M3 output missing 'lexical_weights'")
            for row in raw_sparse:
                converted: dict[int, float] = {}
                for raw_idx, raw_val in row.items():
                    idx = int(raw_idx)
                    val = float(raw_val)
                    if idx >= 0 and math.isfinite(val) and val != 0.0:
                        converted[idx] = val
                sparse_rows.append(converted)

        return dense_rows, sparse_rows


class BgeM3EmbeddingService(LazyModelService):
    """Lazy-initialized BGE-M3 embedding service supporting dense + sparse inference."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        dimension: int = 1024,
        lazy_load: bool = True,
        *,
        provider_name: str | None = None,
        device: str = "cpu",
        model_path: str | None = None,
        max_batch_size: int = 32,
        backend: EmbeddingBackend | None = None,
        residency: ModelResidencyCoordinator | None = None,
    ) -> None:
        super().__init__(model_name=model_name, lazy_load=lazy_load)
        self.dimension = dimension
        self.provider_name = provider_name
        self.device = device
        self.model_path = model_path
        self.max_batch_size = max_batch_size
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
    ) -> "BgeM3EmbeddingService":
        """Constructs the embedding service lazily from validated worker settings."""
        provider = settings.embedding_provider
        backend: EmbeddingBackend | None = None
        if provider:
            normalized = provider.strip().lower()
            if normalized in {"bge_m3", "bge-m3", "flag_embedding", "local"}:
                backend = FlagEmbeddingBgeM3Backend(
                    model_name=settings.embedding_model,
                    model_path=settings.embedding_model_path,
                    device=settings.embedding_device,
                    batch_size=settings.embedding_batch_size,
                    max_length=settings.embedding_max_length,
                    local_files_only=settings.embedding_local_files_only,
                )
            else:
                logger.warning("Unsupported PALLAVI_EMBEDDING_PROVIDER '%s'", provider)

        return cls(
            model_name=settings.embedding_model,
            dimension=settings.dense_embedding_dimension,
            lazy_load=settings.lazy_load_models,
            provider_name=provider,
            device=settings.embedding_device,
            model_path=settings.embedding_model_path,
            max_batch_size=settings.embedding_batch_size,
            backend=backend,
            residency=residency,
        )

    def load(self) -> None:
        if self._backend is None:
            if not self.provider_name:
                raise EmbeddingNotConfiguredError(
                    "Embedding provider is not configured. Set PALLAVI_EMBEDDING_PROVIDER=bge_m3."
                )
            raise EmbeddingModelUnavailableError(
                f"Unsupported PALLAVI_EMBEDDING_PROVIDER '{self.provider_name}'."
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

    def health(self) -> EmbeddingHealthResponse:
        """Reports honest embedding model configuration and availability without downloading."""
        if self._loading:
            return EmbeddingHealthResponse(
                configured=True,
                available=False,
                status="loading",
                provider=self.provider_name,
                model=self.model_name,
                device=self.device,
                dimension=self.dimension,
                model_path=self.model_path,
                detail="BGE-M3 model is currently loading",
            )

        if self._backend is None:
            status = "unconfigured" if not self.provider_name else "error"
            detail = (
                "embedding provider not configured; set PALLAVI_EMBEDDING_PROVIDER=bge_m3"
                if not self.provider_name
                else f"unsupported PALLAVI_EMBEDDING_PROVIDER '{self.provider_name}'"
            )
            return EmbeddingHealthResponse(
                configured=bool(self.provider_name),
                available=False,
                status=status,
                provider=self.provider_name,
                model=self.model_name,
                device=self.device,
                dimension=self.dimension,
                model_path=self.model_path,
                detail=detail,
            )

        if self._last_error and not self._backend.is_loaded():
            return EmbeddingHealthResponse(
                configured=True,
                available=False,
                status="error",
                provider=self._backend.provider_name,
                model=self.model_name,
                device=self.device,
                dimension=self.dimension,
                model_path=self.model_path,
                detail=self._last_error,
            )

        status, available, detail = self._backend.availability_status()
        return EmbeddingHealthResponse(
            configured=True,
            available=available,
            status=status,
            provider=self._backend.provider_name,
            model=self.model_name,
            device=self.device,
            dimension=self.dimension,
            model_path=self.model_path,
            detail=detail,
        )

    async def embed_batch(self, request: EmbedBatchRequest) -> EmbedBatchResponse:
        """Generates validated dense (1024-dim) and sparse embeddings for a batch of texts."""
        if len(request.inputs) > self.max_batch_size:
            raise EmbeddingValidationError(
                f"batch size {len(request.inputs)} exceeds configured limit {self.max_batch_size}"
            )

        async with self._lock:
            residency_ctx = (
                self._residency.acquire_for(self) if self._residency is not None else nullcontext()
            )
            async with residency_ctx:
                if self._backend is None or not self._backend.is_loaded():
                    await asyncio.to_thread(self.load)

                assert self._backend is not None
                texts = [item.text for item in request.inputs]

                try:
                    dense_rows, sparse_rows = await asyncio.to_thread(
                        self._backend.encode_sync,
                        texts,
                        return_dense=request.return_dense,
                        return_sparse=request.return_sparse,
                    )
                except EmbeddingModelUnavailableError:
                    raise
                except MemoryError as exc:
                    raise EmbeddingModelUnavailableError(
                        f"insufficient memory during BGE-M3 inference: {exc}"
                    ) from exc
                except Exception as exc:
                    logger.exception("BGE-M3 inference failed: %s", type(exc).__name__)
                    raise EmbeddingInferenceError(f"embedding inference failed: {exc}") from exc

        results: list[DenseSparseEmbeddingItem] = []
        for idx, item in enumerate(request.inputs):
            dense_vec: list[float] = []
            if request.return_dense:
                if idx >= len(dense_rows):
                    raise EmbeddingInferenceError("dense output length mismatch")
                dense_vec = dense_rows[idx]
                if len(dense_vec) != self.dimension:
                    raise EmbeddingInferenceError(
                        f"expected dense dimension {self.dimension}, got {len(dense_vec)}"
                    )
                if any(not math.isfinite(val) for val in dense_vec):
                    raise EmbeddingInferenceError("dense embedding contains non-finite values")

            sparse_payload: SparseVectorPayload | None = None
            if request.return_sparse:
                if idx >= len(sparse_rows):
                    raise EmbeddingInferenceError("sparse output length mismatch")
                sorted_pairs = sorted(sparse_rows[idx].items(), key=lambda pair: pair[0])
                sparse_payload = SparseVectorPayload(
                    indices=[pair[0] for pair in sorted_pairs],
                    values=[pair[1] for pair in sorted_pairs],
                )

            results.append(
                DenseSparseEmbeddingItem(
                    id=item.id,
                    dense=dense_vec,
                    sparse=sparse_payload,
                )
            )

        return EmbedBatchResponse(
            model=self.model_name,
            dimension=self.dimension,
            embeddings=results,
            representation={
                "dense": request.return_dense,
                "sparse": request.return_sparse,
                "device": self.device,
                "count": len(results),
            },
        )
