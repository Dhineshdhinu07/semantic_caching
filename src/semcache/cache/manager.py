"""The cache orchestrator: three tiers, one correctness gate, zero hard dependencies.

Lookup order is cheapest-first — L0 in-process, L1 exact hash, L2 vector search —
because each tier costs roughly an order of magnitude more than the one before it.
A tier that is disabled in configuration is skipped entirely, not consulted and
ignored.

The single non-negotiable rule in this file: **a cache failure must never fail a user
request**. Every call into the backend is wrapped; a :class:`~semcache.errors.CacheError`
turns into a miss on the read path and a silent skip on the write path, logged once at
WARNING per outage so an incident is visible without drowning the log.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from semcache.cache.base import (
    AdmissionPolicy,
    CacheBackend,
    CacheEntry,
    CacheHit,
    CacheLookup,
    Verifier,
    exact_key,
    normalize_query,
)
from semcache.cache.local import LocalLRUCache
from semcache.config import Settings
from semcache.embeddings.base import Embedder
from semcache.errors import CacheError, SemcacheError
from semcache.logging import get_logger
from semcache.types import CacheTier, ModelTier, TenantId, Usage, Vector, utcnow

logger = get_logger(__name__)


@dataclass(slots=True)
class CacheCounters:
    """Process-lifetime counters, exposed by the health and stats endpoints.

    Plain integers rather than Prometheus objects: the telemetry package owns metric
    export, and the cache should be usable (and testable) without it.
    """

    lookups: int = 0
    local_hits: int = 0
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    shadow_hits: int = 0
    verification_rejects: int = 0
    below_threshold: int = 0
    degraded_calls: int = 0
    stores: int = 0
    store_refusals: int = 0
    store_skipped: int = 0
    invalidations: int = 0
    local_ms_total: float = 0.0
    exact_ms_total: float = 0.0
    semantic_ms_total: float = 0.0

    @property
    def hits(self) -> int:
        return self.local_hits + self.exact_hits + self.semantic_hits

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0

    def snapshot(self) -> dict[str, float]:
        """Flat, JSON-safe view for the dashboard."""
        return {
            "lookups": self.lookups,
            "hits": self.hits,
            "hit_rate": round(self.hit_rate, 4),
            "local_hits": self.local_hits,
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "shadow_hits": self.shadow_hits,
            "verification_rejects": self.verification_rejects,
            "below_threshold": self.below_threshold,
            "degraded_calls": self.degraded_calls,
            "stores": self.stores,
            "store_refusals": self.store_refusals,
            "store_skipped": self.store_skipped,
            "invalidations": self.invalidations,
            "local_ms_total": round(self.local_ms_total, 3),
            "exact_ms_total": round(self.exact_ms_total, 3),
            "semantic_ms_total": round(self.semantic_ms_total, 3),
        }


@dataclass(frozen=True, slots=True)
class StoreResult:
    """Outcome of a cache write, including why it was refused.

    The refusal reason is part of the result rather than a log line only: the dashboard
    shows operators *why* a tenant's hit rate is low.
    """

    stored: bool
    entry: CacheEntry | None = None
    reason: str | None = None
    ttl_s: int | None = None
    tiers: tuple[CacheTier, ...] = field(default_factory=tuple)


class CacheManager:
    """Coordinates the local, exact and semantic tiers behind one interface."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        backend: CacheBackend,
        verifier: Verifier,
        policy: AdmissionPolicy,
        settings: Settings,
        local: LocalLRUCache | None = None,
    ) -> None:
        """
        Args:
            embedder: Produces query vectors for the semantic tier.
            backend: Durable storage (Redis in production, in-memory in tests).
            verifier: The gate every semantic candidate must survive.
            policy: Admission and TTL rules for writes.
            settings: Root settings; the ``cache`` section drives every decision here.
            local: Pre-built L0 cache. Built from settings when omitted; injectable so
                tests can drive its clock.
        """
        self._embedder = embedder
        self._backend = backend
        self._verifier = verifier
        self._policy = policy
        self._settings = settings
        cache = settings.cache
        self._local = local or LocalLRUCache(
            max_entries=cache.local_max_entries, default_ttl_s=cache.local_ttl_s
        )
        self.counters = CacheCounters()
        # One WARNING per outage, not per request: a dead Redis would otherwise emit a
        # log line for every call in the system.
        self._degraded_logged = False

    # ------------------------------------------------------------------- keys
    def key_for(
        self,
        tenant_id: TenantId,
        query: str,
        *,
        corpus_version: str | None = None,
        prompt_version: str | None = None,
    ) -> str:
        """The L1/L0 key for a query. Exposed so callers can invalidate a single entry."""
        cache = self._settings.cache
        return exact_key(
            tenant_id,
            normalize_query(query),
            corpus_version=corpus_version or cache.corpus_version,
            prompt_version=prompt_version or cache.prompt_version,
        )

    # ---------------------------------------------------------------- embedding
    async def embed_query(self, query: str) -> Vector | None:
        """Embed a query, degrading to ``None`` instead of raising.

        Exposed publicly so the API layer can embed once and hand the same vector to
        :meth:`lookup`, the router's neighbourhood lookup and :meth:`store`.
        """
        try:
            return await self._embedder.embed_one(query)
        except SemcacheError as exc:
            self._note_degraded("embed", exc)
            return None

    # ------------------------------------------------------------------ lookup
    async def lookup(
        self,
        *,
        tenant_id: TenantId,
        query: str,
        embedding: Vector | None = None,
        corpus_version: str | None = None,
        prompt_version: str | None = None,
        no_cache: bool = False,
    ) -> CacheLookup:
        """Consult every enabled tier, cheapest first, and return the first safe hit.

        Args:
            tenant_id: Scopes every tier. Never crosses tenants.
            query: The raw question, used verbatim by the verification gate.
            embedding: Pre-computed query vector, to avoid embedding twice per request.
            corpus_version: Overrides ``cache.corpus_version`` for this call.
            prompt_version: Overrides ``cache.prompt_version`` for this call.
            no_cache: Client asked to bypass the cache. Writes are still allowed.
        """
        started = time.perf_counter()
        cache = self._settings.cache
        self.counters.lookups += 1

        if not cache.enabled or no_cache:
            self.counters.misses += 1
            return CacheLookup(hit=None, latency_ms=_ms_since(started))

        corpus = corpus_version or cache.corpus_version
        key = self.key_for(tenant_id, query, corpus_version=corpus, prompt_version=prompt_version)
        tiers: list[CacheTier] = []
        rejected: list[CacheHit] = []

        # --- L0: in-process -------------------------------------------------
        if cache.local_enabled:
            tiers.append(CacheTier.LOCAL)
            tier_started = time.perf_counter()
            entry = self._local.get(key)
            self.counters.local_ms_total += _ms_since(tier_started)
            if entry is not None:
                self.counters.local_hits += 1
                # No backend.touch here on purpose: the point of L0 is to not touch
                # the network. Hit counts for L0 live in the local cache's own stats.
                return CacheLookup(
                    hit=CacheHit(entry=entry, tier=CacheTier.LOCAL),
                    latency_ms=_ms_since(started),
                    tiers_consulted=tuple(tiers),
                )

        # --- L1: exact hash --------------------------------------------------
        if cache.exact_enabled:
            tiers.append(CacheTier.EXACT)
            tier_started = time.perf_counter()
            entry = await self._get_exact(tenant_id, key)
            self.counters.exact_ms_total += _ms_since(tier_started)
            if entry is not None:
                self.counters.exact_hits += 1
                self._promote(key, entry)
                await self._touch(tenant_id, key)
                return CacheLookup(
                    hit=CacheHit(entry=entry, tier=CacheTier.EXACT),
                    latency_ms=_ms_since(started),
                    tiers_consulted=tuple(tiers),
                )

        # --- L2: vector search ----------------------------------------------
        if cache.semantic_enabled:
            tiers.append(CacheTier.SEMANTIC)
            tier_started = time.perf_counter()
            vector = embedding if embedding is not None else await self.embed_query(query)
            candidates = (
                await self._search(tenant_id, vector, top_k=cache.top_k, corpus_version=corpus)
                if vector is not None
                else []
            )

            for candidate, similarity in candidates:
                if similarity < cache.similarity_threshold:
                    # Candidates arrive best-first, so nothing further can clear it.
                    self.counters.below_threshold += 1
                    break

                verification = await self._verifier.verify(query, candidate, similarity)
                hit = CacheHit(
                    entry=candidate,
                    tier=CacheTier.SEMANTIC,
                    similarity=similarity,
                    verification=verification,
                )
                if not verification.passed:
                    self.counters.verification_rejects += 1
                    rejected.append(hit)
                    logger.info(
                        "cache.verification_rejected",
                        tenant_id=tenant_id,
                        similarity=round(similarity, 4),
                        reason=verification.reason,
                        checks=verification.checks,
                    )
                    continue

                self.counters.semantic_ms_total += _ms_since(tier_started)

                if cache.shadow_mode:
                    # Measure, do not serve. This is how false-hit rate is quantified
                    # on real traffic before the gate is trusted in enforcement mode.
                    self.counters.shadow_hits += 1
                    self.counters.misses += 1
                    logger.info(
                        "cache.shadow_hit",
                        tenant_id=tenant_id,
                        similarity=round(similarity, 4),
                        cached_query=candidate.query,
                    )
                    return CacheLookup(
                        hit=None,
                        latency_ms=_ms_since(started),
                        tiers_consulted=tuple(tiers),
                        shadow_hit=hit,
                        rejected=tuple(rejected),
                    )

                self.counters.semantic_hits += 1
                # Alias the asked question onto the neighbour's answer in L0: the gate
                # just approved this substitution, and the next identical question
                # should not pay for the vector search again.
                self._promote(key, candidate)
                await self._touch(tenant_id, candidate.key)
                return CacheLookup(
                    hit=hit,
                    latency_ms=_ms_since(started),
                    tiers_consulted=tuple(tiers),
                    rejected=tuple(rejected),
                )

            self.counters.semantic_ms_total += _ms_since(tier_started)

        self.counters.misses += 1
        return CacheLookup(
            hit=None,
            latency_ms=_ms_since(started),
            tiers_consulted=tuple(tiers),
            rejected=tuple(rejected),
        )

    # ------------------------------------------------------------------- store
    async def store(
        self,
        *,
        tenant_id: TenantId,
        query: str,
        answer: str,
        model: str,
        tier: ModelTier,
        usage: Usage,
        cost_usd: float,
        embedding: Vector | None = None,
        corpus_version: str | None = None,
        prompt_version: str | None = None,
        had_error: bool = False,
        no_store: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> StoreResult:
        """Write an answer through L1/L2 and seed L0, subject to the admission policy.

        Args:
            no_store: Hard bypass. The API layer sets it when the request or answer
                looked like it contained PII; nothing is written anywhere.
            had_error: The answer is an error surrogate. Refused unless
                ``cache.cache_errors`` is on.
        """
        cache = self._settings.cache

        if no_store:
            self.counters.store_skipped += 1
            return StoreResult(stored=False, reason="no_store requested by caller")
        if not cache.enabled:
            self.counters.store_skipped += 1
            return StoreResult(stored=False, reason="cache disabled")

        allowed, reason = self._policy.should_store(
            query=query, answer=answer, tenant_id=tenant_id, had_error=had_error
        )
        if not allowed:
            self.counters.store_refusals += 1
            logger.debug("cache.store_refused", tenant_id=tenant_id, reason=reason)
            return StoreResult(stored=False, reason=reason)

        ttl_s = self._policy.ttl_for(query=query, answer=answer)
        corpus = corpus_version or cache.corpus_version
        prompt = prompt_version or cache.prompt_version
        normalized = normalize_query(query)
        key = exact_key(tenant_id, normalized, corpus_version=corpus, prompt_version=prompt)

        vector = embedding
        if vector is None and cache.semantic_enabled:
            vector = await self.embed_query(query)

        entry = CacheEntry(
            key=key,
            tenant_id=tenant_id,
            query=query,
            normalized_query=normalized,
            answer=answer,
            model=model,
            tier=tier,
            usage=usage,
            cost_usd=cost_usd,
            created_at=utcnow(),
            corpus_version=corpus,
            prompt_version=prompt,
            embedding=vector,
            metadata=metadata or {},
        )

        written: list[CacheTier] = []
        try:
            await self._backend.put(entry, ttl_s=ttl_s)
            self._backend_ok()
            written.append(CacheTier.EXACT)
            if vector is not None and cache.semantic_enabled:
                written.append(CacheTier.SEMANTIC)
        except CacheError as exc:
            # The durable write failed; L0 below still gives this process a short-lived
            # win, and the request itself is unaffected.
            self._note_degraded("put", exc)

        if cache.local_enabled:
            self._local.put(key, entry, ttl_s=min(cache.local_ttl_s, ttl_s))
            written.append(CacheTier.LOCAL)

        if written:
            self.counters.stores += 1
            return StoreResult(stored=True, entry=entry, ttl_s=ttl_s, tiers=tuple(written))
        return StoreResult(stored=False, entry=entry, reason="all cache tiers unavailable")

    # -------------------------------------------------------------- invalidate
    async def invalidate(
        self,
        tenant_id: TenantId,
        *,
        key: str | None = None,
        corpus_version: str | None = None,
    ) -> int:
        """Drop entries by key, by corpus version, or for the whole tenant.

        Returns the number removed from the durable backend. L0 is cleared to match,
        but only in *this* process — peers keep their copies until those expire, which
        is why the local TTL is measured in seconds.
        """
        removed = 0
        try:
            removed = await self._backend.invalidate(
                tenant_id, key=key, corpus_version=corpus_version
            )
            self._backend_ok()
        except CacheError as exc:
            self._note_degraded("invalidate", exc)

        if key is not None:
            self._local.invalidate(key)
        elif corpus_version is not None:
            self._local.invalidate_corpus(tenant_id, corpus_version)
        else:
            self._local.invalidate_tenant(tenant_id)

        self.counters.invalidations += removed
        logger.info(
            "cache.invalidated",
            tenant_id=tenant_id,
            key=key,
            corpus_version=corpus_version,
            removed=removed,
        )
        return removed

    # ------------------------------------------------------------- operational
    async def health(self) -> bool:
        """Whether the durable backend is reachable. Never raises."""
        try:
            return await self._backend.health()
        except CacheError:  # pragma: no cover - health() is contractually non-raising
            return False

    async def stats(self, tenant_id: TenantId | None = None) -> dict[str, Any]:
        """Counters, local-tier stats and backend stats for the dashboard."""
        cache = self._settings.cache
        payload: dict[str, Any] = {
            "enabled": cache.enabled,
            "shadow_mode": cache.shadow_mode,
            "similarity_threshold": cache.similarity_threshold,
            "corpus_version": cache.corpus_version,
            "counters": self.counters.snapshot(),
            "local": self._local.stats(),
        }
        try:
            payload["backend"] = await self._backend.stats(tenant_id)
        except CacheError as exc:
            payload["backend"] = {"available": False, "error": str(exc)}
        return payload

    async def aclose(self) -> None:
        """Release the backend and drop the local tier.

        The embedder is *not* closed here: it is injected, shared with the router, and
        owned by the application lifespan.
        """
        self._local.clear()
        try:
            await self._backend.aclose()
        except CacheError as exc:  # pragma: no cover - shutdown path
            logger.warning("cache.close_failed", error=str(exc))

    # --------------------------------------------------------------- internals
    async def _get_exact(self, tenant_id: TenantId, key: str) -> CacheEntry | None:
        try:
            entry = await self._backend.get_exact(tenant_id, key)
        except CacheError as exc:
            self._note_degraded("get_exact", exc)
            return None
        self._backend_ok()
        return entry

    async def _search(
        self,
        tenant_id: TenantId,
        vector: Vector,
        *,
        top_k: int,
        corpus_version: str,
    ) -> list[tuple[CacheEntry, float]]:
        try:
            results = await self._backend.search_semantic(
                tenant_id, vector, top_k=top_k, corpus_version=corpus_version
            )
        except CacheError as exc:
            self._note_degraded("search_semantic", exc)
            return []
        self._backend_ok()
        return results

    async def _touch(self, tenant_id: TenantId, key: str) -> None:
        try:
            await self._backend.touch(tenant_id, key)
        except CacheError as exc:
            self._note_degraded("touch", exc)

    def _promote(self, key: str, entry: CacheEntry) -> None:
        if self._settings.cache.local_enabled:
            self._local.put(key, entry)

    def _note_degraded(self, operation: str, exc: Exception) -> None:
        """Count a degraded call and log the first one of each outage at WARNING."""
        self.counters.degraded_calls += 1
        if self._degraded_logged:
            logger.debug("cache.degraded", operation=operation, error=str(exc))
            return
        self._degraded_logged = True
        logger.warning(
            "cache.degraded",
            operation=operation,
            error=str(exc),
            detail="serving uncached; further failures logged at debug until recovery",
        )

    def _backend_ok(self) -> None:
        """Reset the once-per-outage log latch after a successful backend call."""
        if self._degraded_logged:
            logger.info("cache.recovered")
            self._degraded_logged = False


def _ms_since(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


__all__ = ["CacheCounters", "CacheManager", "StoreResult"]
