"""Learned difficulty signal: ask the index how similar past queries actually went.

Query text alone is a weak proxy for difficulty. A short, innocent-looking question
can be the one that the small model keeps fumbling, and no regex will ever know that.
The vector index already holds the embeddings of past queries, so the cheapest
available ground truth is the *outcome* of the nearest neighbours: how often answering
something like this needed the large model or an escalation.

Coupling note
-------------
This module deliberately knows nothing about the cache package. It takes an injected
async search callable, so the cache's index, a stub, or a future Postgres-backed
history all plug in without changing routing. The two subsystems ship on different
schedules; a direct import would make that impossible.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, Protocol, runtime_checkable

from semcache.logging import get_logger
from semcache.types import ModelTier, TenantId, Vector

__all__ = [
    "DEFAULT_TIER_DIFFICULTY",
    "NeighborSearch",
    "NeighborhoodDifficultyOracle",
    "NullDifficultyOracle",
]

_log = get_logger(__name__)

DEFAULT_TIER_DIFFICULTY: Final[Mapping[ModelTier, float]] = MappingProxyType(
    {
        ModelTier.SMALL: 0.0,
        ModelTier.MEDIUM: 0.5,
        ModelTier.LARGE: 1.0,
    }
)
"""Graded rather than binary. A neighbourhood that consistently landed on the medium
tier is real evidence, and collapsing it to "not large" would throw it away."""

_TIER_KEYS: Final[tuple[str, ...]] = ("tier", "model_tier")
_ESCALATED_KEYS: Final[tuple[str, ...]] = ("escalated", "was_escalated")


@runtime_checkable
class NeighborSearch(Protocol):
    """Async k-NN lookup over past queries.

    Returns ``(metadata, similarity)`` pairs, most similar first. Metadata is whatever
    the index stored; this module reads ``tier``/``model_tier`` and ``escalated`` and
    ignores the rest, so the cache is free to evolve its record shape.
    """

    async def __call__(
        self, embedding: Vector, tenant_id: TenantId, k: int
    ) -> Sequence[tuple[Mapping[str, Any], float]]: ...


def _coerce_outcome(meta: Mapping[str, Any], tiers: Mapping[ModelTier, float]) -> float | None:
    """Difficulty of one past request, or ``None`` if the record says nothing useful."""
    for key in _ESCALATED_KEYS:
        if bool(meta.get(key)):
            # An escalation is the strongest evidence there is: a cheap model already
            # tried this neighbourhood and the answer was not good enough to serve.
            return 1.0
    for key in _TIER_KEYS:
        raw = meta.get(key)
        if raw is None:
            continue
        try:
            tier = ModelTier(str(raw))
        except ValueError:
            # Index records are external data, possibly written by an older build.
            # An unparseable tier is not evidence of anything; drop the neighbour.
            continue
        return tiers.get(tier)
    return None


class NeighborhoodDifficultyOracle:
    """Similarity-weighted difficulty of the k nearest past queries.

    Implements :class:`semcache.routing.types.DifficultyOracle`.

    Returns ``None`` -- never a fabricated number -- whenever the evidence is too thin.
    A guessed 0.5 would be indistinguishable from a measured 0.5 downstream, and the
    router would quietly start routing on noise.
    """

    def __init__(
        self,
        search_fn: NeighborSearch,
        *,
        min_neighbors: int = 3,
        min_similarity: float = 0.75,
        tier_difficulty: Mapping[ModelTier, float] | None = None,
    ) -> None:
        if min_neighbors < 1:
            raise ValueError("min_neighbors must be at least 1")
        self._search = search_fn
        self._min_neighbors = min_neighbors
        self._min_similarity = min_similarity
        self._tiers = tier_difficulty or DEFAULT_TIER_DIFFICULTY

    async def difficulty(self, embedding: Vector, *, tenant_id: TenantId, k: int) -> float | None:
        """Share of similar past requests that needed a strong model, in [0, 1].

        Each neighbour is weighted by its similarity, so a near-duplicate of the
        current query counts for more than something that merely drifted into the
        top-k.
        """
        if k < 1 or not embedding:
            return None

        neighbors = await self._search(embedding, tenant_id, k)

        weighted = 0.0
        total_weight = 0.0
        used = 0
        for meta, similarity in neighbors:
            if similarity < self._min_similarity:
                # Results come back ranked, but bail out rather than break: a stub or a
                # future backend may not guarantee ordering.
                continue
            outcome = _coerce_outcome(meta, self._tiers)
            if outcome is None:
                continue
            weight = min(1.0, max(0.0, similarity))
            weighted += weight * outcome
            total_weight += weight
            used += 1

        if used < self._min_neighbors or total_weight <= 0.0:
            return None

        difficulty = min(1.0, max(0.0, weighted / total_weight))
        _log.debug(
            "routing.neighborhood_difficulty",
            tenant_id=tenant_id,
            k=k,
            neighbors_used=used,
            difficulty=round(difficulty, 4),
        )
        return difficulty


class NullDifficultyOracle:
    """Always ``None``. The disabled-feature implementation.

    Implements :class:`semcache.routing.types.DifficultyOracle`. Used when
    ``routing.neighborhood_enabled`` is false, or before any history exists, so the
    router never needs a ``if oracle is not None`` branch on the hot path.
    """

    async def difficulty(self, embedding: Vector, *, tenant_id: TenantId, k: int) -> float | None:
        del embedding, tenant_id, k
        return None
