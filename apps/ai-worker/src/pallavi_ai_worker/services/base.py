"""Base abstractions enforcing lazy model initialization."""

from abc import ABC, abstractmethod

from pallavi_ai_worker.schemas.common import ModelLoadState


class ModelNotInitializedError(RuntimeError):
    """Raised when inference is invoked before a model backend is enabled."""


class LazyModelService(ABC):
    """Base contract for ML/LLM backends loaded strictly on demand."""

    def __init__(self, model_name: str, lazy_load: bool = True) -> None:
        self.model_name = model_name
        self.lazy_load = lazy_load
        self._state = ModelLoadState.LAZY_UNLOADED

    @property
    def state(self) -> ModelLoadState:
        """Current lifecycle state of the backing model."""
        return self._state

    @abstractmethod
    def load(self) -> None:
        """Loads model weights or provider client in a future milestone."""
