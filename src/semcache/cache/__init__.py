"""Three-tier semantic cache: L0 in-process LRU, L1 exact hash, L2 vector search.

The public surface is :class:`CacheManager`. Everything else here is a part it is
assembled from, exported so the application wiring (and tests) can swap one piece
without reaching into private modules.
"""

from __future__ import annotations

from semcache.cache.base import (
    AdmissionPolicy,
    CacheBackend,
    CacheEntry,
    CacheHit,
    CacheLookup,
    VerificationResult,
    Verifier,
    exact_key,
    normalize_query,
)
from semcache.cache.local import LocalLRUCache
from semcache.cache.manager import CacheCounters, CacheManager, StoreResult
from semcache.cache.memory import InMemoryBackend, cosine_similarity
from semcache.cache.policy import DEFAULT_VOLATILE_TTL_S, DefaultAdmissionPolicy
from semcache.cache.redis_backend import RedisBackend
from semcache.cache.verify import QueryFeatures, SemanticVerifier

__all__ = [
    "DEFAULT_VOLATILE_TTL_S",
    "AdmissionPolicy",
    "CacheBackend",
    "CacheCounters",
    "CacheEntry",
    "CacheHit",
    "CacheLookup",
    "CacheManager",
    "DefaultAdmissionPolicy",
    "InMemoryBackend",
    "LocalLRUCache",
    "QueryFeatures",
    "RedisBackend",
    "SemanticVerifier",
    "StoreResult",
    "VerificationResult",
    "Verifier",
    "cosine_similarity",
    "exact_key",
    "normalize_query",
]
