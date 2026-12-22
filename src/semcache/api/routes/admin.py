"""Administrative endpoints: cache invalidation."""

from __future__ import annotations

from fastapi import APIRouter

from semcache.api.deps import AuthDep, StateDep
from semcache.api.schemas import InvalidateBody, InvalidateResponseBody
from semcache.errors import BadRequestError
from semcache.logging import get_logger

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])

log = get_logger(__name__)


@router.post("/invalidate", response_model=InvalidateResponseBody)
async def invalidate(
    body: InvalidateBody, state: StateDep, auth: AuthDep
) -> InvalidateResponseBody:
    """Drop cache entries for the caller's tenant.

    Scoped to the authenticated tenant and never to an id from the body: an
    invalidation endpoint that accepted a tenant parameter would let any tenant
    flush another's cache.
    """
    if not any((body.key, body.corpus_version, body.all_for_tenant)):
        raise BadRequestError(
            "specify one of: key, corpus_version, all_for_tenant",
        )

    removed = await state.cache.invalidate(
        auth.tenant_id,
        key=body.key,
        corpus_version=body.corpus_version,
    )
    log.info(
        "admin.invalidated",
        removed=removed,
        key=body.key,
        corpus_version=body.corpus_version,
    )
    return InvalidateResponseBody(removed=removed)
