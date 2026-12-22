"""Embedding backend contract.

Embedding is CPU-bound. Implementations must not block the event loop: run the model
in a thread pool (or a separate process) and await the result.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from semcache.types import Vector


@runtime_checkable
class Embedder(Protocol):
    """Turns text into dense vectors.

    Implementations must return vectors of exactly ``dimensions`` length, and must
    L2-normalize when configured to, so that cosine similarity reduces to a dot product.
    """

    name: str
    dimensions: int

    async def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Embed a batch. Order of results matches order of inputs."""
        ...

    async def embed_one(self, text: str) -> Vector:
        """Embed a single string. Convenience wrapper over :meth:`embed`."""
        ...

    async def warmup(self) -> None:
        """Load weights and run a throwaway inference so the first real request is fast."""
        ...

    async def aclose(self) -> None:
        """Shut down any thread/process pool."""
        ...
