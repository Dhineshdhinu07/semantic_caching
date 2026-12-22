"""Embedder construction. The one place that knows which backends exist."""

from __future__ import annotations

from semcache.config import Settings
from semcache.embeddings.base import Embedder
from semcache.embeddings.hash import HashEmbedder
from semcache.embeddings.sentence_transformer import SentenceTransformerEmbedder
from semcache.errors import ConfigError


def build_embedder(settings: Settings) -> Embedder:
    """Build the embedder named by ``settings.embedding.backend``.

    Returns the protocol type, not a concrete class, so nothing downstream can reach
    for backend-specific behaviour and quietly become un-swappable.

    Args:
        settings: Application settings.

    Returns:
        An unloaded embedder. Weights, if any, load on first use or at ``warmup()``.

    Raises:
        ConfigError: If the backend name is not recognised.
    """
    embedding = settings.embedding
    # Widened to str deliberately: the Literal makes the fallthrough look unreachable to
    # the type checker, but settings can be built from YAML or a patched object at
    # runtime, and an unknown backend must fail loudly rather than silently.
    backend: str = embedding.backend

    if backend == "sentence_transformers":
        return SentenceTransformerEmbedder(embedding)
    if backend == "hash":
        return HashEmbedder(dimensions=embedding.dimensions, normalize=embedding.normalize)

    raise ConfigError(
        f"unknown embedding backend {backend!r}",
        backend=backend,
        supported=["sentence_transformers", "hash"],
    )
