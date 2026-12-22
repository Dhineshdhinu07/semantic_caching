"""Exception handlers.

One generic handler for every deliberate error, because each `SemcacheError` already
carries its own code and HTTP status. Routes raise; they never build error responses.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse

from semcache.errors import SemcacheError
from semcache.logging import get_logger

log = get_logger(__name__)


def _envelope(
    *, code: str, message: str, request_id: str | None, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    body: dict[str, Any] = {"code": code, "message": message}
    if request_id:
        body["request_id"] = request_id
    if details:
        body["details"] = details
    return {"error": body}


def _request_id(request: Request) -> str | None:
    value = getattr(request.state, "request_id", None)
    return str(value) if value else None


async def semcache_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, SemcacheError)
    request_id = _request_id(request)

    # 5xx is our fault and gets a stack trace; 4xx is the caller's and does not.
    # Logging a stack trace per bad request is how you lose a log budget.
    if exc.status_code >= 500:
        log.error("request.failed", code=exc.code, status=exc.status_code, exc_info=exc)
    else:
        log.info("request.rejected", code=exc.code, status=exc.status_code)

    headers: dict[str, str] = {}
    if exc.retryable and exc.status_code in {429, 503}:
        retry_after = exc.details.get("retry_after_s")
        headers["Retry-After"] = str(int(retry_after)) if retry_after else "1"

    return JSONResponse(
        status_code=exc.status_code,
        content=_envelope(
            code=exc.code, message=exc.message, request_id=request_id, details=exc.details or None
        ),
        headers=headers or None,
    )


async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    # Pydantic's raw errors can echo submitted values; strip them so a malformed
    # request body cannot push user content into logs or an error payload.
    fields = [
        {"field": ".".join(str(p) for p in err.get("loc", ())[1:]), "problem": err.get("msg", "")}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content=_envelope(
            code="validation_error",
            message="Request body failed validation.",
            request_id=_request_id(request),
            details={"fields": fields[:10]},
        ),
    )


async def http_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    codes = {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found"}
    return JSONResponse(
        status_code=exc.status_code,
        content=_envelope(
            code=codes.get(exc.status_code, "http_error"),
            message=str(exc.detail),
            request_id=_request_id(request),
        ),
        headers=getattr(exc, "headers", None),
    )


async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Last resort. The message is deliberately generic.

    An unexpected exception's text can contain connection strings, prompt fragments or
    row data. The request id is the bridge to the full trace in our logs.
    """
    log.error("request.unhandled", path=request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content=_envelope(
            code="internal_error",
            message="An unexpected error occurred.",
            request_id=_request_id(request),
        ),
    )


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(SemcacheError, semcache_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_error_handler)
    app.add_exception_handler(Exception, unhandled_error_handler)
