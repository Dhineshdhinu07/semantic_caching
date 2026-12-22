"""The query pipeline.

One function's worth of control flow, kept in its own module because it is where every
subsystem meets and where the project's two claims are actually produced: an answer
served without a model call, or an answer produced by the cheapest model that could
produce it. Everything else exists to serve this path.

Latency is measured end-to-end HERE rather than taken from the provider. A provider's
reported latency covers the successful attempt only, so after a retry it understates
the wall-clock the client experienced — and the p95 on the dashboard is a claim about
the client's experience.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from semcache.api.security import preview
from semcache.cache.base import normalize_query
from semcache.errors import BadRequestError, SemcacheError
from semcache.logging import get_logger
from semcache.providers.base import CompletionRequest
from semcache.telemetry.base import RequestRecord
from semcache.types import (
    CacheTier,
    ModelTier,
    QueryRequest,
    QueryResponse,
    RequestStatus,
    RouteReason,
    Usage,
    utcnow,
)

if TYPE_CHECKING:
    from semcache.cache.base import CacheLookup
    from semcache.deps import AppState
    from semcache.routing.types import RouteDecision
    from semcache.types import Vector

log = get_logger(__name__)


@dataclass(slots=True)
class _Timings:
    started: float
    embed_ms: float = 0.0
    cache_ms: float = 0.0
    provider_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000


@dataclass(slots=True)
class _Generated:
    """What a trip to the model produced."""

    answer: str
    model: str
    tier: ModelTier
    usage: Usage
    cost_usd: float
    decision: RouteDecision
    escalated: bool
    provider_ms: float


class QueryPipeline:
    """Executes one query end to end."""

    def __init__(self, state: AppState) -> None:
        self._s = state

    async def execute(self, req: QueryRequest) -> QueryResponse:
        state = self._s
        timings = _Timings(started=time.perf_counter())
        warnings: list[str] = []

        # --- intake -------------------------------------------------------------
        # A query carrying personal data is never written to the cache: a near-duplicate
        # from another user could otherwise be served someone else's data.
        pii = state.pii.scan(req.query)
        no_store = req.no_store
        if pii.detected and state.settings.security.pii_block_caching:
            no_store = True
            warnings.append("not cached: query appeared to contain personal data")

        # A pinned model is client input. Validating it here turns a typo into a 400
        # instead of a RoutingError surfacing as a 500 and paging whoever owns 5xx.
        if req.pinned_model and not state.registry.has(req.pinned_model):
            raise BadRequestError(
                f"unknown model {req.pinned_model!r}",
                known=[m.id for m in state.registry.routable()],
            )

        normalized = normalize_query(req.query)
        query_hash = hashlib.sha256(normalized.encode()).hexdigest()

        # --- embed once, reuse everywhere ---------------------------------------
        t0 = time.perf_counter()
        embedding: Vector | None = await state.cache.embed_query(req.query)
        timings.embed_ms = (time.perf_counter() - t0) * 1000
        state.metrics.observe_embed_latency(timings.embed_ms / 1000)

        # --- cache lookup --------------------------------------------------------
        t0 = time.perf_counter()
        lookup: CacheLookup = await state.cache.lookup(
            tenant_id=req.tenant_id,
            query=req.query,
            embedding=embedding,
            no_cache=req.no_cache,
        )
        timings.cache_ms = (time.perf_counter() - t0) * 1000

        for rejected in lookup.rejected:
            state.metrics.inc_verification_reject()
            log.info(
                "cache.candidate_rejected",
                similarity=rejected.similarity,
                reason=rejected.verification.reason if rejected.verification else None,
            )
        if lookup.shadow_hit is not None:
            # Shadow mode: record what we WOULD have served, serve a miss anyway.
            log.info(
                "cache.shadow_hit",
                similarity=lookup.shadow_hit.similarity,
                query_hash=query_hash[:16],
            )

        if lookup.hit is not None:
            return self._serve_from_cache(req, lookup, timings, query_hash, warnings)

        # --- generate ------------------------------------------------------------
        coalesced = False
        try:
            flight = await state.singleflight.do(
                state.cache.key_for(req.tenant_id, req.query),
                lambda: self._generate(req, embedding),
            )
            generated = flight.value
            coalesced = flight.shared
        except SemcacheError as exc:
            await self._record(
                req,
                timings,
                query_hash,
                status=RequestStatus.ERROR,
                error_code=exc.code,
            )
            raise

        # --- store, account, return ----------------------------------------------
        timings.provider_ms = generated.provider_ms

        if not coalesced:
            # Only the flight leader writes: the followers' answers are the same object.
            await state.cache.store(
                tenant_id=req.tenant_id,
                query=req.query,
                answer=generated.answer,
                model=generated.model,
                tier=generated.tier,
                usage=generated.usage,
                cost_usd=generated.cost_usd,
                embedding=embedding,
                no_store=no_store,
                metadata={
                    "escalated": generated.escalated,
                    "route_reason": generated.decision.reason.value,
                },
            )

        baseline = state.costs.baseline_cost(
            generated.usage.input_tokens, generated.usage.output_tokens
        )
        total_ms = timings.total_ms
        state.observe_latency(total_ms)

        await self._record(
            req,
            timings,
            query_hash,
            cache_tier=CacheTier.MISS,
            model=generated.model,
            model_tier=generated.tier,
            route_reason=generated.decision.reason,
            escalated=generated.escalated,
            complexity=generated.decision.signals.score,
            usage=generated.usage,
            cost=generated.cost_usd,
            baseline=baseline,
            total_ms=total_ms,
        )

        return QueryResponse(
            request_id=req.request_id,
            answer=generated.answer,
            model=generated.model,
            tier=generated.tier,
            cache_tier=CacheTier.MISS,
            usage=generated.usage,
            cost_usd=generated.cost_usd,
            baseline_cost_usd=baseline,
            latency_ms=total_ms,
            route_reason=generated.decision.reason,
            escalated=generated.escalated,
            cache_ms=timings.cache_ms,
            embed_ms=timings.embed_ms,
            provider_ms=timings.provider_ms,
            complexity_score=generated.decision.signals.score,
            warnings=(*warnings, *(("coalesced with an in-flight request",) if coalesced else ())),
        )

    # ------------------------------------------------------------------ cache hit
    def _serve_from_cache(
        self,
        req: QueryRequest,
        lookup: CacheLookup,
        timings: _Timings,
        query_hash: str,
        warnings: list[str],
    ) -> QueryResponse:
        state = self._s
        hit = lookup.hit
        assert hit is not None
        entry = hit.entry

        # The counterfactual: what the naive policy would have paid for this answer,
        # priced from the tokens the cached entry actually consumed when generated.
        baseline = state.costs.baseline_cost(entry.usage.input_tokens, entry.usage.output_tokens)
        total_ms = timings.total_ms
        state.observe_latency(total_ms)

        state.metrics.observe_cache_lookup(hit.tier.value, hit=True)

        record = RequestRecord(
            request_id=req.request_id,
            tenant_id=req.tenant_id,
            occurred_at=utcnow(),
            query_hash=query_hash,
            query_preview=self._preview(req.query),
            cache_tier=hit.tier,
            similarity=hit.similarity,
            model=entry.model,
            model_tier=entry.tier,
            route_reason=RouteReason.FALLBACK,
            input_tokens=entry.usage.input_tokens,
            output_tokens=entry.usage.output_tokens,
            cost_usd=0.0,
            baseline_cost_usd=baseline,
            latency_ms=total_ms,
            cache_latency_ms=timings.cache_ms,
            embed_latency_ms=timings.embed_ms,
            status=RequestStatus.OK,
        )
        state.metrics.record_request(record)
        self._enqueue(record)

        return QueryResponse(
            request_id=req.request_id,
            answer=entry.answer,
            model=entry.model,
            tier=entry.tier,
            cache_tier=hit.tier,
            usage=entry.usage,
            cost_usd=0.0,
            baseline_cost_usd=baseline,
            latency_ms=total_ms,
            route_reason=RouteReason.FALLBACK,
            similarity=hit.similarity,
            cached_at=entry.created_at,
            cache_ms=timings.cache_ms,
            embed_ms=timings.embed_ms,
            warnings=tuple(warnings),
        )

    # ------------------------------------------------------------------ generate
    async def _generate(self, req: QueryRequest, embedding: Vector | None) -> _Generated:
        state = self._s
        decision = await state.router.route(
            req.query,
            tenant_id=req.tenant_id,
            context=req.context,
            pinned_model=req.pinned_model,
            embedding=embedding,
            recent_p95_ms=state.recent_p95_ms(),
        )

        started = time.perf_counter()
        response = await state.provider.complete(
            CompletionRequest(
                prompt=req.query,
                model=decision.model.id,
                system=req.system,
                context=req.context,
                max_output_tokens=min(req.max_output_tokens, decision.model.max_output_tokens),
                temperature=req.temperature,
                request_id=req.request_id,
            )
        )
        escalated = False

        # A weak cheap answer is worth one retry on a stronger model; the policy caps
        # how often this may happen so a bad day upstream cannot double the bill.
        if await state.router.should_escalate(decision, response.confidence):
            upgraded = state.router.escalate(decision)
            log.info(
                "routing.escalated",
                from_model=decision.model.id,
                to_model=upgraded.model.id,
                confidence=response.confidence,
            )
            response = await state.provider.complete(
                CompletionRequest(
                    prompt=req.query,
                    model=upgraded.model.id,
                    system=req.system,
                    context=req.context,
                    max_output_tokens=min(req.max_output_tokens, upgraded.model.max_output_tokens),
                    temperature=req.temperature,
                    request_id=req.request_id,
                )
            )
            decision = upgraded
            escalated = True
            state.metrics.inc_escalation()

        provider_ms = (time.perf_counter() - started) * 1000
        state.metrics.observe_provider_latency(decision.model.id, provider_ms / 1000)

        cost = state.costs.cost(
            decision.model.id, response.usage.input_tokens, response.usage.output_tokens
        )
        tracker = state.router.budget_tracker
        if tracker is not None:
            await tracker.record_spend(req.tenant_id, cost)

        return _Generated(
            answer=response.text,
            model=decision.model.id,
            tier=decision.model.tier,
            usage=response.usage,
            cost_usd=cost,
            decision=decision,
            escalated=escalated,
            provider_ms=provider_ms,
        )

    # ------------------------------------------------------------------ telemetry
    def _preview(self, query: str) -> str | None:
        if self._s.settings.security.redact_query_in_logs:
            return preview(query, limit=120, redact=True)
        return preview(query, limit=120, redact=False)

    async def _record(
        self,
        req: QueryRequest,
        timings: _Timings,
        query_hash: str,
        *,
        cache_tier: CacheTier = CacheTier.MISS,
        model: str = "",
        model_tier: ModelTier = ModelTier.SMALL,
        route_reason: RouteReason = RouteReason.FALLBACK,
        escalated: bool = False,
        complexity: float | None = None,
        usage: Usage | None = None,
        cost: float = 0.0,
        baseline: float = 0.0,
        total_ms: float | None = None,
        status: RequestStatus = RequestStatus.OK,
        error_code: str | None = None,
    ) -> None:
        usage = usage or Usage()
        record = RequestRecord(
            request_id=req.request_id,
            tenant_id=req.tenant_id,
            occurred_at=utcnow(),
            query_hash=query_hash,
            query_preview=self._preview(req.query),
            cache_tier=cache_tier,
            model=model,
            model_tier=model_tier,
            route_reason=route_reason,
            escalated=escalated,
            complexity_score=complexity,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=cost,
            baseline_cost_usd=baseline,
            latency_ms=total_ms if total_ms is not None else timings.total_ms,
            cache_latency_ms=timings.cache_ms,
            embed_latency_ms=timings.embed_ms,
            provider_latency_ms=timings.provider_ms,
            status=status,
            error_code=error_code,
        )
        self._s.metrics.record_request(record)
        self._enqueue(record)

    def _enqueue(self, record: RequestRecord) -> None:
        """Hand the record to the sink. Telemetry must never fail a request."""
        import asyncio

        task = asyncio.create_task(self._s.sink.record(record))
        # Keep a reference so the task is not garbage collected mid-flight, and
        # swallow anything it raises: a telemetry failure is not a request failure.
        task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
