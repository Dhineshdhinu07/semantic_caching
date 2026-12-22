"""Application state and dependency wiring.

Everything the gateway needs is constructed once at startup and hung off a single
:class:`AppState`. Routes read it from ``request.app.state.semcache``; nothing
constructs a client, a model or a pool per request.

Construction order matters and is enforced here: the embedder's width decides the
Redis index width, and the provider backend decides which models are routable.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from semcache.api.auth import Authenticator, ChainResolver, DevKeyResolver, TenantResolver
from semcache.api.security import PIIDetector
from semcache.cache import (
    CacheBackend,
    CacheManager,
    DefaultAdmissionPolicy,
    InMemoryBackend,
    RedisBackend,
    SemanticVerifier,
)
from semcache.config import Settings
from semcache.embeddings import build_embedder
from semcache.errors import ConfigError
from semcache.logging import get_logger
from semcache.providers import build_provider
from semcache.routing import CostAwareRouter, NeighborhoodDifficultyOracle, NullDifficultyOracle
from semcache.routing.registry import ModelRegistry
from semcache.singleflight import SingleFlight
from semcache.storage.db import Database
from semcache.storage.repositories import (
    PostgresBudgetTracker,
    PostgresStatsRepository,
    RequestRepository,
    TenantRepository,
)
from semcache.telemetry import BatchingTelemetrySink, NullSink, TariffCostCalculator, get_metrics
from semcache.types import TenantId

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from semcache.embeddings.base import Embedder
    from semcache.providers.base import LLMProvider
    from semcache.routing.types import BudgetTracker, DifficultyOracle
    from semcache.telemetry.base import TelemetrySink
    from semcache.telemetry.metrics import Metrics
    from semcache.types import Vector

log = get_logger(__name__)


@dataclass(slots=True)
class AppState:
    """Every long-lived component, built once per process."""

    settings: Settings
    embedder: Embedder
    provider: LLMProvider
    registry: ModelRegistry
    cache: CacheManager
    router: CostAwareRouter
    costs: TariffCostCalculator
    metrics: Metrics
    sink: TelemetrySink
    authenticator: Authenticator
    pii: PIIDetector
    singleflight: SingleFlight[Any]
    database: Database | None = None
    stats: PostgresStatsRepository | None = None
    backend: CacheBackend | None = None
    _recent_latencies: list[float] = field(default_factory=list)

    # -------------------------------------------------------- latency feedback
    def observe_latency(self, ms: float) -> None:
        """Keep a small rolling window so the router's latency guard has a signal.

        Deliberately in-process and approximate: a guard that needed a Postgres query
        per request would cost more than the latency it protects.
        """
        self._recent_latencies.append(ms)
        if len(self._recent_latencies) > 256:
            del self._recent_latencies[:128]

    def recent_p95_ms(self) -> float | None:
        if len(self._recent_latencies) < 20:
            return None
        ordered = sorted(self._recent_latencies)
        return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]

    async def health_checks(self) -> dict[str, bool]:
        """Per-dependency liveness. Never raises; a probe must not become an incident."""
        provider_ok = await self.provider.health()
        cache_ok = await self.cache.health()
        db_ok = await self.database.health() if self.database else True
        embed_ok = getattr(self.embedder, "is_ready", True) is not False
        return {
            "redis": cache_ok,
            "postgres": db_ok,
            "provider": bool(provider_ok),
            "embedder": bool(embed_ok),
        }

    async def aclose(self) -> None:
        """Shut everything down in reverse dependency order, surviving partial failure."""
        for name, closer in (
            ("singleflight", self.singleflight.aclose),
            ("sink", self.sink.aclose),
            ("cache", self.cache.aclose),
            ("provider", self.provider.aclose),
            ("embedder", self.embedder.aclose),
        ):
            try:
                await closer()
            except Exception as exc:  # one failed close must not strand the rest
                log.warning("shutdown.component_failed", component=name, error=str(exc))
        if self.database is not None:
            try:
                await self.database.aclose()
            except Exception as exc:
                log.warning("shutdown.component_failed", component="database", error=str(exc))


def _build_tenant_resolver(settings: Settings, db: Database | None) -> TenantResolver:
    """Dev key first (cheap, no I/O), then Postgres.

    Settings refuse to construct with a dev key in prod, so the cheap path cannot
    leak into production by accident.
    """
    resolvers: list[TenantResolver] = []
    if settings.security.dev_api_key is not None:
        resolvers.append(DevKeyResolver(settings))
    if db is not None and db.is_enabled:
        resolvers.append(_DbTenantResolver(TenantRepository(db), settings))
    if not resolvers:
        raise ConfigError(
            "auth is enabled but no tenant source is configured: "
            "set security.dev_api_key or enable postgres"
        )
    return ChainResolver(*resolvers)


class _DbTenantResolver:
    """Looks a tenant up by API key hash, tolerating a database outage.

    A Postgres blip must not lock every tenant out, but it also must not let anyone
    in — so a failed lookup is a rejection, logged loudly, not a grant.
    """

    def __init__(self, repo: TenantRepository, settings: Settings) -> None:
        self._repo = repo
        self._default_budget = settings.routing.default_daily_budget_usd

    async def resolve(self, api_key_hash: str) -> Any:
        from semcache.api.auth import AuthContext

        try:
            row = await self._repo.get_by_api_key_hash(api_key_hash)
        except Exception as exc:
            log.error("auth.lookup_failed", error=str(exc))
            return None
        if row is None or not getattr(row, "active", True):
            return None
        return AuthContext(
            tenant_id=TenantId(str(row.id)),
            api_key_hash=api_key_hash,
            daily_budget_usd=float(getattr(row, "daily_budget_usd", self._default_budget)),
        )


async def build_app_state(settings: Settings) -> AppState:
    """Construct every component. Raises ConfigError on an unusable configuration."""
    settings = settings.calibrated()

    metrics = get_metrics(tenant_labels=False)

    embedder = build_embedder(settings)
    if settings.embedding.warmup_on_startup:
        # Pay the model load now, not on a user's first request.
        await embedder.warmup()

    provider = build_provider(settings)
    registry = ModelRegistry.from_yaml(
        settings.routing.pricing_path, provider=settings.provider.backend
    )
    costs = TariffCostCalculator(registry, metrics=metrics)

    # --- storage -------------------------------------------------------------
    database: Database | None = None
    stats: PostgresStatsRepository | None = None
    sink: TelemetrySink = NullSink()
    budget: BudgetTracker | None = None

    if settings.postgres.enabled:
        database = Database(settings.postgres)
        await database.init()
        stats = PostgresStatsRepository(database)
        budget = PostgresBudgetTracker(
            database, default_budget_usd=settings.routing.default_daily_budget_usd
        )
        if settings.telemetry.sink_enabled:
            sink = BatchingTelemetrySink(
                RequestRepository(database), settings.telemetry, metrics=metrics
            )
            await sink.start()

    # --- cache ---------------------------------------------------------------
    backend: CacheBackend
    if settings.redis.enabled:
        # The index is namespaced by the EMBEDDER, not just its width. Two backends can
        # share a width while producing completely different vector spaces, and reusing
        # one index across them yields silently meaningless similarity scores — a far
        # worse failure than a cache miss. Switching backends now simply starts a new
        # namespace, and the old entries expire on their own TTL.
        space = hashlib.sha256(f"{embedder.name}:{embedder.dimensions}".encode()).hexdigest()[:8]
        redis_settings = settings.redis.model_copy(
            update={
                "index_name": f"{settings.redis.index_name}:{space}",
                "key_prefix": f"{settings.redis.key_prefix}:{space}",
            }
        )
        log.info(
            "cache.vector_namespace",
            embedder=embedder.name,
            dimensions=embedder.dimensions,
            namespace=space,
        )
        # The index width is the embedder's, not a config guess: an index built at one
        # width cannot serve vectors of another.
        redis_backend = RedisBackend(redis_settings, dimensions=embedder.dimensions)
        try:
            # Creates the vector index. Doing it here, once, keeps the first user
            # request off the FT.CREATE path — and surfaces a misconfigured Redis at
            # startup rather than as a mysterious cache miss under load.
            await redis_backend.connect()
        except Exception as exc:
            # The cache is an optimization, never a dependency (ADR-0005): a Redis that
            # is down at boot must not stop the gateway from serving.
            log.warning("startup.redis_unavailable", error=str(exc))
        backend = redis_backend
    else:
        backend = InMemoryBackend()

    cache = CacheManager(
        embedder=embedder,
        backend=backend,
        verifier=SemanticVerifier(settings.cache),
        policy=DefaultAdmissionPolicy(settings.cache),
        settings=settings,
    )

    # --- routing -------------------------------------------------------------
    oracle: DifficultyOracle
    if settings.routing.neighborhood_enabled:

        async def search_fn(
            embedding: Vector, tenant_id: TenantId, k: int
        ) -> Sequence[tuple[Mapping[str, Any], float]]:
            """Feed the oracle from the cache's own index, tolerating a cache outage."""
            try:
                results = await backend.search_semantic(
                    tenant_id,
                    embedding,
                    top_k=k,
                    corpus_version=settings.cache.corpus_version,
                )
            except Exception:
                return []
            return [({**entry.metadata, "tier": entry.tier}, score) for entry, score in results]

        oracle = NeighborhoodDifficultyOracle(search_fn)
    else:
        oracle = NullDifficultyOracle()

    router = CostAwareRouter(
        registry,
        settings.routing,
        oracle=oracle,
        budget_tracker=budget,
    )

    authenticator = Authenticator(settings, _build_tenant_resolver(settings, database))

    log.info(
        "startup.components_ready",
        provider=settings.provider.backend,
        embedder=embedder.name,
        dimensions=embedder.dimensions,
        cache_backend=type(backend).__name__,
        routable_models=len(registry.routable()),
        similarity_threshold=settings.cache.similarity_threshold,
        shadow_mode=settings.cache.shadow_mode,
        postgres=database is not None,
    )

    return AppState(
        settings=settings,
        embedder=embedder,
        provider=provider,
        registry=registry,
        cache=cache,
        router=router,
        costs=costs,
        metrics=metrics,
        sink=sink,
        authenticator=authenticator,
        pii=PIIDetector(),
        singleflight=SingleFlight(),
        database=database,
        stats=stats,
        backend=backend,
    )
