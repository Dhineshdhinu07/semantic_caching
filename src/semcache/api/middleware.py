"""HTTP middleware: request identity, timing, backpressure and rate limiting.

Ordering matters and is set in ``main.py``. Backpressure must run BEFORE anything
expensive, and request identity must run first of all so that every log line —
including one emitted by a rejection — carries the id.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from semcache.logging import bind_request_context, clear_request_context, get_logger

log = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:24]}"


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns a request id, binds it for logging, echoes it, and times the request.

    An inbound ``X-Request-ID`` is honoured so a trace survives across services, but it
    is length-capped and sanitised: an attacker-controlled header must not be able to
    inject newlines into our logs.
    """

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        incoming = request.headers.get(REQUEST_ID_HEADER, "")
        sanitized = "".join(c for c in incoming if c.isalnum() or c in "-_")[:64]
        request_id = sanitized or new_request_id()

        request.state.request_id = request_id
        bind_request_context(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - started) * 1000
            log.exception(
                "request.unhandled",
                path=request.url.path,
                method=request.method,
                duration_ms=round(elapsed_ms, 2),
            )
            raise
        finally:
            clear_request_context()

        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers[REQUEST_ID_HEADER] = request_id
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
        if request.url.path not in {"/healthz", "/readyz", "/metrics"}:
            log.info(
                "request.completed",
                path=request.url.path,
                method=request.method,
                status=response.status_code,
                duration_ms=round(elapsed_ms, 2),
            )
        return response


class ConcurrencyLimitMiddleware(BaseHTTPMiddleware):
    """Hard ceiling on in-flight requests.

    Without this, a slow upstream turns into unbounded memory growth and every client
    times out together. Shedding load early with a 503 keeps the healthy fraction of
    traffic healthy, which is the whole point of backpressure.
    """

    def __init__(self, app: ASGIApp, max_concurrency: int) -> None:
        super().__init__(app)
        self._sem = asyncio.Semaphore(max_concurrency)
        self._max = max_concurrency
        self._rejected = 0

    @property
    def rejected_total(self) -> int:
        return self._rejected

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path in {"/healthz", "/readyz", "/metrics"}:
            return await call_next(request)

        if self._sem.locked():
            # Do not queue: a queued request is a request that will time out anyway.
            self._rejected += 1
            log.warning("request.shed", path=request.url.path, limit=self._max)
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "code": "overloaded",
                        "message": "Server at capacity, retry shortly.",
                        "request_id": getattr(request.state, "request_id", None),
                    }
                },
                headers={"Retry-After": "1"},
            )

        async with self._sem:
            return await call_next(request)


@dataclass
class _Bucket:
    """Token bucket state for one client."""

    tokens: float
    last_refill: float
    recent: deque[float] = field(default_factory=deque)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-client token bucket.

    In-process, so with N replicas the effective limit is N x rpm. That is an accepted
    tradeoff: a Redis-backed counter would add a network hop and a new failure mode to
    every request, and this limit exists to stop accidents, not determined abuse.
    A gateway or service mesh is the right place for hard quota enforcement.
    """

    def __init__(self, app: ASGIApp, *, rpm: int, burst: int, header: str) -> None:
        super().__init__(app)
        self._rate_per_s = rpm / 60.0
        self._burst = float(burst)
        self._header = header
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()
        self._last_sweep = time.monotonic()

    def _client_key(self, request: Request) -> str:
        if key := request.headers.get(self._header):
            # Never key on the raw secret; a short digest is enough to bucket by.
            import hashlib

            return hashlib.sha256(key.encode()).hexdigest()[:24]
        client = request.client
        return client.host if client else "anonymous"

    async def _sweep(self, now: float) -> None:
        """Drop idle buckets so a long-running process does not leak memory."""
        if now - self._last_sweep < 300:
            return
        self._last_sweep = now
        stale = [k for k, b in self._buckets.items() if now - b.last_refill > 900]
        for k in stale:
            del self._buckets[k]

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path in {"/healthz", "/readyz", "/metrics"}:
            return await call_next(request)

        key = self._client_key(request)
        now = time.monotonic()

        async with self._lock:
            await self._sweep(now)
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _Bucket(tokens=self._burst, last_refill=now)
                self._buckets[key] = bucket
            else:
                elapsed = now - bucket.last_refill
                bucket.tokens = min(self._burst, bucket.tokens + elapsed * self._rate_per_s)
                bucket.last_refill = now

            if bucket.tokens < 1.0:
                retry_after = max(1, int((1.0 - bucket.tokens) / self._rate_per_s) + 1)
                allowed = False
            else:
                bucket.tokens -= 1.0
                retry_after = 0
                allowed = True

        if not allowed:
            log.warning("request.rate_limited", path=request.url.path)
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "code": "rate_limited",
                        "message": "Rate limit exceeded.",
                        "request_id": getattr(request.state, "request_id", None),
                    }
                },
                headers={"Retry-After": str(retry_after)},
            )

        return await call_next(request)
