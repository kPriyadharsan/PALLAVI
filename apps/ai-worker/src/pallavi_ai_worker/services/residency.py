"""CPU/RAM-aware model residency coordination across heavy local ML models."""

import asyncio
import gc
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol

logger = logging.getLogger("pallavi_ai_worker.residency")


class ResidencyManagedService(Protocol):
    """Minimal lifecycle contract for residency-managed heavy neural models."""

    model_name: str

    def is_loaded(self) -> bool: ...

    def unload(self) -> bool: ...


class ModelResidencyCoordinator:
    """Coordinates serialized inference and single/shared model residency in RAM."""

    def __init__(self, policy: str = "single") -> None:
        normalized = policy.strip().lower()
        if normalized not in {"single", "shared"}:
            raise ValueError("residency policy must be 'single' or 'shared'")
        self.policy = normalized
        self._lock = asyncio.Lock()
        self._services: list[ResidencyManagedService] = []

    def register(self, service: ResidencyManagedService) -> None:
        if all(existing is not service for existing in self._services):
            self._services.append(service)

    @asynccontextmanager
    async def acquire_for(self, active_service: ResidencyManagedService) -> AsyncIterator[None]:
        """Serializes model load + inference and applies single-model residency eviction."""
        self.register(active_service)
        async with self._lock:
            if self.policy == "single":
                unloaded_any = False
                for other in self._services:
                    if other is not active_service and other.is_loaded() and other.unload():
                        unloaded_any = True
                        logger.info(
                            "Single-model residency unloaded '%s' before activating '%s'",
                            other.model_name,
                            active_service.model_name,
                        )
                if unloaded_any:
                    gc.collect()
            yield
