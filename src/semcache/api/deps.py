"""FastAPI dependencies.

Thin adapters between HTTP and the application state. No business logic lives here.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from semcache.api.auth import AuthContext
from semcache.deps import AppState


def get_state(request: Request) -> AppState:
    """The process-wide component container, built once in the lifespan."""
    state: AppState = request.app.state.semcache
    return state


async def get_auth(request: Request) -> AuthContext:
    """Authenticate the caller and cache the result on the request.

    Middleware cannot do this: it would have to run before routing and would then
    authenticate the docs and health endpoints too.
    """
    if (existing := getattr(request.state, "auth", None)) is not None:
        assert isinstance(existing, AuthContext)
        return existing

    state = get_state(request)
    header = state.settings.security.api_key_header
    ctx = await state.authenticator.authenticate(request.headers.get(header))
    request.state.auth = ctx
    return ctx


StateDep = Annotated[AppState, Depends(get_state)]
AuthDep = Annotated[AuthContext, Depends(get_auth)]
