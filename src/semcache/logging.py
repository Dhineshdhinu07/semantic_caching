"""Structured logging.

JSON in production so logs are queryable; coloured console in dev so they are readable.
A request-id is bound into a context variable by the API middleware, so every log line
emitted anywhere downstream carries it without being passed around.
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from semcache.config import TelemetrySettings

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_tenant_id: ContextVar[str | None] = ContextVar("tenant_id", default=None)

Logger = structlog.stdlib.BoundLogger


def bind_request_context(request_id: str, tenant_id: str | None = None) -> None:
    """Attach ids to the current async context. Called once by the API middleware."""
    _request_id.set(request_id)
    _tenant_id.set(tenant_id)


def clear_request_context() -> None:
    _request_id.set(None)
    _tenant_id.set(None)


def _inject_request_context(
    _logger: Any, _method: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    if (rid := _request_id.get()) is not None:
        event_dict.setdefault("request_id", rid)
    if (tid := _tenant_id.get()) is not None:
        event_dict.setdefault("tenant_id", tid)
    return event_dict


def configure_logging(settings: TelemetrySettings) -> None:
    """Install the structlog pipeline. Idempotent; safe to call from tests."""
    level = getattr(logging, settings.log_level)

    shared: list[Any] = [
        structlog.contextvars.merge_contextvars,
        _inject_request_context,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    renderer: Any = (
        structlog.processors.JSONRenderer()
        if settings.log_format == "json"
        else structlog.dev.ConsoleRenderer(colors=True)
    )

    # wrap_for_formatter (not the renderer) must terminate this chain: the stdlib
    # handler below renders. Rendering in both places prints every line twice, once
    # nested inside the other.
    structlog.configure(
        processors=[
            *shared,
            structlog.processors.format_exc_info,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Route stdlib logging (uvicorn, sqlalchemy, httpx) through the same renderer.
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, renderer],
        )
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)

    for noisy in ("uvicorn.access", "httpx", "httpcore", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))


def get_logger(name: str) -> Logger:
    """Module-level logger. Use ``get_logger(__name__)``."""
    return structlog.stdlib.get_logger(name)
