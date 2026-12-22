"""L1/L2 storage on Redis 8 with the Query Engine (RediSearch).

Layout
------
Each entry is a single hash at ``{key_prefix}:e:{tenant}:{key}`` carrying both the
payload and its embedding. One key means one write, one TTL and one delete per entry;
there is no separate vector record that can outlive its payload.

Expiry is Redis's native per-key TTL. We deliberately do *not* implement our own
eviction loop: Redis already does it correctly, and an index entry disappears with the
hash it describes.

Isolation
---------
Every KNN search is filtered by ``@tenant`` and ``@corpus`` *inside* the query, not
post-filtered in Python. Returning another tenant's answer is a data-leak incident, not
a cache miss, so the filter lives where it cannot be forgotten.

Failure policy
--------------
Nothing redis-py raises is allowed to escape this module. Every failure — connection
refused, timeout, missing module, malformed reply — is re-raised as
:class:`~semcache.errors.CacheUnavailableError` so the manager has exactly one
exception type to degrade on.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Final

from redis.asyncio import Redis
from redis.commands.search.field import NumericField, TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import RedisError, ResponseError

from semcache.cache.base import CacheEntry
from semcache.config import RedisSettings
from semcache.errors import CacheUnavailableError
from semcache.logging import get_logger
from semcache.types import ModelTier, TenantId, Usage, Vector

logger = get_logger(__name__)

REQUIRED_IMAGE: Final = "redis:8 (or redis/redis-stack-server:latest)"
"""Redis 8 ships the Query Engine in the base image; older servers need redis-stack."""

# RediSearch tag values are tokenized, so every punctuation character in a filter has
# to be backslash-escaped or the query silently matches the wrong set of documents.
_TAG_SPECIALS: Final = set(",.<>{}[]\"':;!@#$%^&*()-+=~| \t\n\r")

_SEARCH_BATCH: Final = 500
"""Page size when enumerating keys for invalidation."""

_MAX_INVALIDATE_PAGES: Final = 1_000
"""Hard stop so a pathological index can never spin this loop forever."""


def _escape_tag(value: str) -> str:
    """Escape a value for use inside a RediSearch ``@field:{...}`` filter."""
    return "".join(f"\\{ch}" if ch in _TAG_SPECIALS else ch for ch in value)


def encode_vector(vector: Vector) -> bytes:
    """Pack a vector as little-endian IEEE-754 float32.

    RediSearch stores ``TYPE FLOAT32`` blobs in little-endian order. We pack explicitly
    with ``<`` rather than relying on the host's native order so the bytes written on a
    big-endian machine would still be readable by every other node.
    """
    return struct.pack(f"<{len(vector)}f", *vector)


def decode_vector(raw: bytes) -> Vector:
    """Unpack a little-endian float32 blob back into a list of floats."""
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw[: count * 4]))


def similarity_from_distance(distance: float) -> float:
    """Convert a RediSearch COSINE *distance* into a similarity in ``[0, 1]``.

    RediSearch returns ``distance = 1 - cosine``, so it spans ``[0, 2]`` and similarity
    is ``1 - distance``. Negative cosines (genuinely opposite texts) are clamped to 0:
    the configured threshold lives in ``[0, 1]`` and the in-memory backend clamps the
    same way, so both backends score a candidate identically.
    """
    return max(0.0, min(1.0, 1.0 - distance))


class RedisBackend:
    """:class:`~semcache.cache.base.CacheBackend` on Redis 8 hashes + HNSW index."""

    name = "redis"

    def __init__(
        self,
        settings: RedisSettings,
        *,
        dimensions: int,
        client: Redis | None = None,
    ) -> None:
        """
        Args:
            settings: Connection and naming settings.
            dimensions: Embedding width. Must match the embedder; an index created at
                one width cannot serve vectors of another.
            client: Pre-built client, for tests. One is created from ``settings.url``
                on first use otherwise.
        """
        self._settings = settings
        self._dimensions = dimensions
        self._client = client
        self._index_ready = False

    # ------------------------------------------------------------- connection
    @property
    def client(self) -> Redis:
        """The redis-py client, created lazily so constructing the backend cannot fail."""
        if self._client is None:
            self._client = Redis.from_url(
                self._settings.url,
                max_connections=self._settings.max_connections,
                socket_timeout=self._settings.socket_timeout_s,
                socket_connect_timeout=self._settings.connect_timeout_s,
                health_check_interval=self._settings.health_check_interval_s,
                # Raw bytes: embeddings are binary and must not pass through a utf-8
                # decoder. Text fields are decoded explicitly below.
                decode_responses=False,
            )
        return self._client

    async def connect(self) -> None:
        """Open the connection and make sure the index exists. Call once at startup."""
        await self.ensure_index()

    async def ensure_index(self) -> None:
        """Create the vector index if it is missing. Idempotent and safe to race.

        "Index already exists" is success: two workers booting at once must not crash
        each other, and the schema is identical either way.
        """
        if self._index_ready:
            return
        schema = [
            TagField("tenant"),
            TagField("corpus"),
            NumericField("created", sortable=True),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": self._dimensions,
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        ]
        definition = IndexDefinition(  # type: ignore[no-untyped-call]
            prefix=[f"{self._settings.key_prefix}:e:"], index_type=IndexType.HASH
        )
        try:
            await self.client.ft(self._settings.index_name).create_index(
                schema, definition=definition
            )
            logger.info(
                "cache.index_created",
                index=self._settings.index_name,
                dimensions=self._dimensions,
            )
        except ResponseError as exc:
            if "already exists" in str(exc).lower():
                logger.debug("cache.index_exists", index=self._settings.index_name)
            else:
                raise self._unavailable("ensure_index", exc) from exc
        except (RedisError, OSError, TimeoutError) as exc:
            raise self._unavailable("ensure_index", exc) from exc
        self._index_ready = True

    async def aclose(self) -> None:
        """Close the connection pool. Never raises."""
        if self._client is None:
            return
        try:
            await self._client.aclose()
        except (RedisError, OSError, TimeoutError) as exc:  # pragma: no cover - shutdown path
            logger.warning("cache.close_failed", error=str(exc))
        finally:
            self._client = None
            self._index_ready = False

    # ------------------------------------------------------------------- keys
    def _entry_key(self, tenant_id: TenantId, key: str) -> str:
        return f"{self._settings.key_prefix}:e:{tenant_id}:{key}"

    # ------------------------------------------------------------------ reads
    async def get_exact(self, tenant_id: TenantId, key: str) -> CacheEntry | None:
        """L1 lookup by exact key."""
        try:
            raw = await self.client.hgetall(self._entry_key(tenant_id, key))
        except (RedisError, OSError, TimeoutError) as exc:
            raise self._unavailable("get_exact", exc) from exc
        if not raw:
            return None
        return self._decode_entry(raw)

    async def search_semantic(
        self,
        tenant_id: TenantId,
        embedding: Vector,
        *,
        top_k: int,
        corpus_version: str,
    ) -> list[tuple[CacheEntry, float]]:
        """Filtered KNN search. Results are scoped to the tenant and corpus version.

        The payloads are fetched in a second pipelined round trip rather than returned
        by ``FT.SEARCH``: the search reply is parsed as text by redis-py, which would
        corrupt the float32 embedding blob. One extra RTT buys byte-exact entries.
        """
        if len(embedding) != self._dimensions:
            raise CacheUnavailableError(
                "embedding width does not match the index",
                expected=self._dimensions,
                got=len(embedding),
            )
        await self.ensure_index()

        query = (
            Query(
                f"(@tenant:{{{_escape_tag(tenant_id)}}} "
                f"@corpus:{{{_escape_tag(corpus_version)}}})=>[KNN $k @embedding $vec AS dist]"
            )
            .return_fields("dist")
            .sort_by("dist")
            .paging(0, top_k)
            .dialect(2)
        )
        try:
            result = await self.client.ft(self._settings.index_name).search(
                query, query_params={"k": top_k, "vec": encode_vector(embedding)}
            )
            docs = list(result.docs)
            if not docs:
                return []
            async with self.client.pipeline(transaction=False) as pipe:
                for doc in docs:
                    pipe.hgetall(doc.id)
                payloads = await pipe.execute()
        except (RedisError, OSError, TimeoutError) as exc:
            raise self._unavailable("search_semantic", exc) from exc

        hits: list[tuple[CacheEntry, float]] = []
        for doc, raw in zip(docs, payloads, strict=True):
            if not raw:
                # Expired between the search and the fetch. A miss, not an error.
                continue
            entry = self._decode_entry(raw)
            if entry.tenant_id != tenant_id or entry.corpus_version != corpus_version:
                # Defence in depth: the index filter already guarantees this. If it
                # ever does not, drop the row rather than serve across a tenant.
                logger.error(
                    "cache.scope_violation",
                    expected_tenant=tenant_id,
                    got_tenant=entry.tenant_id,
                )
                continue
            hits.append((entry, similarity_from_distance(float(getattr(doc, "dist", 1.0)))))

        hits.sort(key=lambda pair: pair[1], reverse=True)
        return hits

    # ----------------------------------------------------------------- writes
    async def put(self, entry: CacheEntry, *, ttl_s: int) -> None:
        """Write the hash and set its TTL in one pipeline."""
        if ttl_s <= 0:
            return
        await self.ensure_index()
        name = self._entry_key(entry.tenant_id, entry.key)
        try:
            async with self.client.pipeline(transaction=True) as pipe:
                pipe.hset(name, mapping=self._encode_entry(entry))
                pipe.expire(name, ttl_s)
                await pipe.execute()
        except (RedisError, OSError, TimeoutError) as exc:
            raise self._unavailable("put", exc) from exc

    async def touch(self, tenant_id: TenantId, key: str) -> None:
        """Increment the hit counter. HINCRBY leaves the TTL alone, which is what we want:
        a popular entry should still expire on schedule rather than live forever."""
        try:
            await self.client.hincrby(self._entry_key(tenant_id, key), "hits", 1)
        except (RedisError, OSError, TimeoutError) as exc:
            # Deliberately swallowed: the contract says touch must never fail a request.
            logger.debug("cache.touch_failed", error=str(exc))

    async def invalidate(
        self, tenant_id: TenantId, *, key: str | None = None, corpus_version: str | None = None
    ) -> int:
        """Drop one key, one corpus version, or the tenant's whole namespace."""
        if key is not None:
            try:
                return int(await self.client.delete(self._entry_key(tenant_id, key)))
            except (RedisError, OSError, TimeoutError) as exc:
                raise self._unavailable("invalidate", exc) from exc

        await self.ensure_index()
        filter_expr = f"@tenant:{{{_escape_tag(tenant_id)}}}"
        if corpus_version is not None:
            filter_expr = f"({filter_expr} @corpus:{{{_escape_tag(corpus_version)}}})"

        removed = 0
        try:
            for _ in range(_MAX_INVALIDATE_PAGES):
                query = Query(filter_expr).no_content().paging(0, _SEARCH_BATCH).dialect(2)
                result = await self.client.ft(self._settings.index_name).search(query)
                ids = [doc.id for doc in result.docs]
                if not ids:
                    break
                removed += int(await self.client.delete(*ids))
                if len(ids) < _SEARCH_BATCH:
                    break
        except (RedisError, OSError, TimeoutError) as exc:
            raise self._unavailable("invalidate", exc) from exc
        return removed

    # ------------------------------------------------------------ operational
    async def stats(self, tenant_id: TenantId | None = None) -> dict[str, Any]:
        """Index size and memory use, for the dashboard."""
        await self.ensure_index()
        try:
            info = await self.client.ft(self._settings.index_name).info()  # type: ignore[no-untyped-call]
            memory = await self.client.info("memory")
            payload: dict[str, Any] = {
                "backend": self.name,
                "index": self._settings.index_name,
                "entries": int(_info_value(info, "num_docs", 0)),
                "used_memory_bytes": int(_info_value(memory, "used_memory", 0)),
            }
            if tenant_id is not None:
                query = (
                    Query(f"@tenant:{{{_escape_tag(tenant_id)}}}")
                    .no_content()
                    .paging(0, 0)
                    .dialect(2)
                )
                tenant_result = await self.client.ft(self._settings.index_name).search(query)
                payload["tenant_entries"] = int(tenant_result.total)
        except (RedisError, OSError, TimeoutError) as exc:
            raise self._unavailable("stats", exc) from exc
        return payload

    async def health(self) -> bool:
        """Cheap liveness probe. Returns False instead of raising, per the contract."""
        try:
            return bool(await self.client.ping())
        except (RedisError, OSError, TimeoutError) as exc:
            logger.debug("cache.health_failed", error=str(exc))
            return False

    # -------------------------------------------------------------- internals
    def _encode_entry(self, entry: CacheEntry) -> dict[Any, Any]:
        # dict[Any, Any] because redis-py types the hset mapping key as an invariant
        # union; the values written are only str/int/float/bytes.
        mapping: dict[Any, Any] = {
            "key": entry.key,
            "tenant": str(entry.tenant_id),
            "corpus": entry.corpus_version,
            "pversion": entry.prompt_version,
            "query": entry.query,
            "nquery": entry.normalized_query,
            "answer": entry.answer,
            "model": entry.model,
            "mtier": entry.tier.value,
            "in_tok": entry.usage.input_tokens,
            "out_tok": entry.usage.output_tokens,
            "cost": entry.cost_usd,
            "created": entry.created_at.timestamp(),
            "hits": entry.hit_count,
            "meta": json.dumps(entry.metadata, separators=(",", ":")),
        }
        if entry.embedding is not None:
            mapping["embedding"] = encode_vector(entry.embedding)
        return mapping

    def _decode_entry(self, raw: Mapping[Any, Any]) -> CacheEntry:
        created = float(_field(raw, "created", "0") or 0.0)
        blob = _blob(raw, "embedding")
        try:
            metadata = json.loads(_field(raw, "meta", "{}") or "{}")
        except json.JSONDecodeError:  # pragma: no cover - only on hand-edited keys
            metadata = {}
        return CacheEntry(
            key=_field(raw, "key"),
            tenant_id=TenantId(_field(raw, "tenant")),
            query=_field(raw, "query"),
            normalized_query=_field(raw, "nquery"),
            answer=_field(raw, "answer"),
            model=_field(raw, "model"),
            tier=ModelTier(_field(raw, "mtier", ModelTier.SMALL.value)),
            usage=Usage(
                input_tokens=int(_field(raw, "in_tok", "0") or 0),
                output_tokens=int(_field(raw, "out_tok", "0") or 0),
            ),
            cost_usd=float(_field(raw, "cost", "0") or 0.0),
            created_at=datetime.fromtimestamp(created, UTC),
            hit_count=int(_field(raw, "hits", "0") or 0),
            corpus_version=_field(raw, "corpus", "v1"),
            prompt_version=_field(raw, "pversion", "v1"),
            embedding=decode_vector(blob) if blob else None,
            metadata=metadata,
        )

    def _unavailable(self, op: str, exc: BaseException) -> CacheUnavailableError:
        """Translate any redis-py failure into the one error the manager degrades on."""
        text = str(exc)
        if isinstance(exc, ResponseError) and "unknown command" in text.lower():
            return CacheUnavailableError(
                "Redis is running without the Query Engine (RediSearch) module; "
                f"the semantic cache needs {REQUIRED_IMAGE}",
                operation=op,
                required_image=REQUIRED_IMAGE,
            )
        if isinstance(exc, ResponseError) and "no such index" in text.lower():
            # Someone dropped the index under us; rebuild it on the next call.
            self._index_ready = False
            return CacheUnavailableError(
                f"search index {self._settings.index_name!r} is missing",
                operation=op,
            )
        return CacheUnavailableError(f"redis {op} failed: {text}", operation=op)


def _field(raw: Mapping[Any, Any], name: str, default: str = "") -> str:
    """Read a hash field whose key and value may be ``bytes`` or ``str``."""
    value = raw.get(name.encode(), raw.get(name))
    if value is None:
        return default
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _blob(raw: Mapping[Any, Any], name: str) -> bytes | None:
    """Read a binary hash field. Returns ``None`` when absent or empty."""
    value = raw.get(name.encode(), raw.get(name))
    if isinstance(value, bytes) and value:
        return value
    return None


def _info_value(info: Any, name: str, default: int) -> Any:
    """Read a key out of an INFO/FT.INFO reply whose keys may be bytes or str."""
    if not isinstance(info, dict):  # pragma: no cover - defensive
        return default
    for key, value in info.items():
        candidate = key.decode("utf-8", "replace") if isinstance(key, bytes) else str(key)
        if candidate == name:
            return value
    return default


__all__ = [
    "REQUIRED_IMAGE",
    "RedisBackend",
    "decode_vector",
    "encode_vector",
    "similarity_from_distance",
]
