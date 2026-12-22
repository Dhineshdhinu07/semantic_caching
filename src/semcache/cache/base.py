"""Cache contracts: entries, lookup results and the backend protocol.

The cache is an optimization, never a dependency. Every method here is allowed to
raise :class:`semcache.errors.CacheError`, and every caller on the hot path is
required to catch it and continue uncached.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from semcache.types import CacheTier, ModelTier, TenantId, Usage, Vector, utcnow


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """A stored answer plus everything needed to decide whether reusing it is safe."""

    key: str
    tenant_id: TenantId
    query: str
    normalized_query: str
    answer: str
    model: str
    tier: ModelTier
    usage: Usage
    cost_usd: float
    created_at: datetime = field(default_factory=utcnow)
    hit_count: int = 0
    corpus_version: str = "v1"
    prompt_version: str = "v1"
    embedding: Vector | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def age_s(self) -> float:
        return (utcnow() - self.created_at).total_seconds()


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Outcome of the correctness gate that guards semantic hits.

    Similarity alone is not sufficient to reuse an answer: "orders over $500" and
    "orders over $50" are near-identical vectors with different answers. A candidate
    must also survive these deterministic checks.
    """

    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    reason: str | None = None
    """Human-readable failure reason, for logs and the dashboard. ``None`` when passed."""


@dataclass(frozen=True, slots=True)
class CacheHit:
    """A candidate that was found, and either served or rejected by the gate."""

    entry: CacheEntry
    tier: CacheTier
    similarity: float | None = None
    verification: VerificationResult | None = None

    @property
    def served(self) -> bool:
        return self.verification is None or self.verification.passed


@dataclass(frozen=True, slots=True)
class CacheLookup:
    """The full result of consulting every enabled tier."""

    hit: CacheHit | None
    latency_ms: float
    tiers_consulted: tuple[CacheTier, ...] = ()
    shadow_hit: CacheHit | None = None
    """Set in shadow mode: what *would* have been served. Recorded, not returned."""

    rejected: tuple[CacheHit, ...] = ()
    """Candidates the verification gate turned down. Feeds the false-hit metric."""

    @property
    def tier(self) -> CacheTier:
        return self.hit.tier if self.hit is not None else CacheTier.MISS


@runtime_checkable
class CacheBackend(Protocol):
    """Storage for cache entries.

    Two implementations are expected: Redis (production) and an in-memory one used by
    unit tests, so cache logic is testable without infrastructure.
    """

    name: str

    async def get_exact(self, tenant_id: TenantId, key: str) -> CacheEntry | None:
        """L1 lookup by exact key. ``None`` on miss."""
        ...

    async def search_semantic(
        self,
        tenant_id: TenantId,
        embedding: Vector,
        *,
        top_k: int,
        corpus_version: str,
    ) -> list[tuple[CacheEntry, float]]:
        """L2 ANN search. Returns ``(entry, cosine_similarity)`` sorted best-first.

        Results must be scoped to ``tenant_id`` and ``corpus_version``: cross-tenant
        leakage here is a security incident, not a cache miss.
        """
        ...

    async def put(self, entry: CacheEntry, *, ttl_s: int) -> None:
        """Store an entry under both its exact key and its vector index."""
        ...

    async def invalidate(
        self, tenant_id: TenantId, *, key: str | None = None, corpus_version: str | None = None
    ) -> int:
        """Drop entries. Returns how many were removed."""
        ...

    async def touch(self, tenant_id: TenantId, key: str) -> None:
        """Record a hit (counter, recency). Must never fail a request."""
        ...

    async def stats(self, tenant_id: TenantId | None = None) -> dict[str, Any]:
        """Entry counts and memory usage, for the dashboard."""
        ...

    async def health(self) -> bool:
        """Cheap liveness probe. Must not raise."""
        ...

    async def aclose(self) -> None: ...


@runtime_checkable
class Verifier(Protocol):
    """Deterministic gate applied to semantic candidates before they are served."""

    async def verify(
        self, query: str, candidate: CacheEntry, similarity: float
    ) -> VerificationResult: ...


@runtime_checkable
class AdmissionPolicy(Protocol):
    """Decides whether a freshly generated answer may be written to the cache."""

    def should_store(
        self, *, query: str, answer: str, tenant_id: TenantId, had_error: bool
    ) -> tuple[bool, str | None]:
        """Returns ``(allowed, reason_if_denied)``."""
        ...

    def ttl_for(self, *, query: str, answer: str) -> int:
        """Per-entry TTL in seconds. Shorter for anything that smells time-sensitive."""
        ...


def normalize_query(text: str) -> str:
    """Canonical form used for the exact-match key.

    Deliberately conservative: lowercase, collapse whitespace, strip trailing
    punctuation. We do *not* stem or drop stopwords — that would merge questions
    whose meanings differ, which is the semantic tier's job to judge, not this one's.
    """
    s = unicodedata.normalize("NFKC", text).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip("?!. \t")


def exact_key(
    tenant_id: TenantId,
    normalized: str,
    *,
    corpus_version: str,
    prompt_version: str,
) -> str:
    """Stable L1 key. Versions are in the key so a bump invalidates by construction."""
    digest = hashlib.sha256(
        f"{tenant_id}|{corpus_version}|{prompt_version}|{normalized}".encode()
    ).hexdigest()
    return f"{tenant_id}:{digest[:32]}"


__all__ = [
    "AdmissionPolicy",
    "CacheBackend",
    "CacheEntry",
    "CacheHit",
    "CacheLookup",
    "VerificationResult",
    "Verifier",
    "exact_key",
    "normalize_query",
]
