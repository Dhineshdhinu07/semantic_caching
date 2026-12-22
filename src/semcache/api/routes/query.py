"""The query endpoint."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Response

from semcache.api.deps import AuthDep, StateDep
from semcache.api.schemas import (
    CacheBody,
    CostBody,
    QueryBody,
    QueryResponseBody,
    RoutingBody,
    TimingBody,
    UsageBody,
)
from semcache.errors import ServiceOverloadedError
from semcache.pipeline import QueryPipeline
from semcache.types import QueryRequest, RequestId, utcnow

router = APIRouter(prefix="/api/v1", tags=["query"])


@router.post(
    "/query",
    response_model=QueryResponseBody,
    summary="Answer a question, from cache when safe",
)
async def query(
    body: QueryBody, state: StateDep, auth: AuthDep, response: Response
) -> QueryResponseBody:
    request_id = RequestId(f"req_{uuid.uuid4().hex[:24]}")

    req = QueryRequest(
        request_id=request_id,
        tenant_id=auth.tenant_id,
        query=body.query,
        context=body.context,
        system=body.system,
        pinned_model=body.model,
        max_output_tokens=body.max_output_tokens,
        temperature=body.temperature,
        no_cache=body.no_cache,
        no_store=body.no_store,
        metadata=body.metadata,
    )

    try:
        result = await QueryPipeline(state).execute(req)
    except TimeoutError as exc:
        raise ServiceOverloadedError("Request timed out.") from exc

    # Headers let a client (or curl) see the decision without parsing the body.
    response.headers["X-Cache"] = result.cache_tier.value
    response.headers["X-Model"] = result.model
    response.headers["X-Cost-USD"] = f"{result.cost_usd:.8f}"
    response.headers["X-Saved-USD"] = f"{result.savings_usd:.8f}"
    if result.similarity is not None:
        response.headers["X-Similarity"] = f"{result.similarity:.4f}"

    return QueryResponseBody(
        request_id=result.request_id,
        answer=result.answer,
        cache=CacheBody(
            tier=result.cache_tier.value,
            hit=result.is_cache_hit,
            similarity=result.similarity,
            cached_at=result.cached_at,
            age_s=(
                (utcnow() - result.cached_at).total_seconds()
                if result.cached_at is not None
                else None
            ),
        ),
        routing=RoutingBody(
            model=result.model,
            tier=result.tier.value,
            reason=result.route_reason.value,
            escalated=result.escalated,
            complexity_score=result.complexity_score,
        ),
        usage=UsageBody(
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            total_tokens=result.usage.total_tokens,
        ),
        cost=CostBody(
            actual_usd=result.cost_usd,
            baseline_usd=result.baseline_cost_usd,
            saved_usd=result.savings_usd,
        ),
        timing=TimingBody(
            total_ms=result.latency_ms,
            cache_ms=result.cache_ms,
            embed_ms=result.embed_ms,
            provider_ms=result.provider_ms,
        ),
        coalesced="coalesced with an in-flight request" in result.warnings,
        warnings=list(result.warnings),
    )
