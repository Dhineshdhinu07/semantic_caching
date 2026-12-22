"""Tenant authentication.

API keys are compared by hash and in constant time. The plaintext key exists only in
the inbound header; it is never logged, never stored, and never put in an error body.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from semcache.config import Settings
from semcache.errors import AuthenticationError
from semcache.logging import get_logger
from semcache.types import TenantId

log = get_logger(__name__)

DEV_TENANT = TenantId("t_dev")
ANON_TENANT = TenantId("t_anonymous")


def hash_api_key(key: str) -> str:
    """Stable digest used for storage and lookup. Never reversible to the key."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class AuthContext:
    """The authenticated caller. Attached to request.state and passed down."""

    tenant_id: TenantId
    api_key_hash: str
    daily_budget_usd: float | None = None
    is_dev: bool = False


@runtime_checkable
class TenantResolver(Protocol):
    """Looks up a tenant by API key hash.

    Implemented over Postgres in production. Kept as a protocol so auth works (against
    the dev key alone) even when the database is disabled or unreachable.
    """

    async def resolve(self, api_key_hash: str) -> AuthContext | None: ...


class DevKeyResolver:
    """Single-tenant resolver backed by ``security.dev_api_key``.

    For local development and the keyless demo only. Settings refuse to construct with
    a dev key set when ``app.env`` is prod, so this cannot be shipped by accident.
    """

    def __init__(self, settings: Settings) -> None:
        key = settings.security.dev_api_key
        self._expected_hash = hash_api_key(key.get_secret_value()) if key else None
        self._budget = settings.routing.default_daily_budget_usd

    async def resolve(self, api_key_hash: str) -> AuthContext | None:
        if self._expected_hash is None:
            return None
        if not hmac.compare_digest(api_key_hash, self._expected_hash):
            return None
        return AuthContext(
            tenant_id=DEV_TENANT,
            api_key_hash=api_key_hash,
            daily_budget_usd=self._budget,
            is_dev=True,
        )


class ChainResolver:
    """Tries each resolver in order. First match wins."""

    def __init__(self, *resolvers: TenantResolver) -> None:
        self._resolvers = resolvers

    async def resolve(self, api_key_hash: str) -> AuthContext | None:
        for resolver in self._resolvers:
            if ctx := await resolver.resolve(api_key_hash):
                return ctx
        return None


class Authenticator:
    """Turns a raw header value into an :class:`AuthContext`, or refuses."""

    def __init__(self, settings: Settings, resolver: TenantResolver) -> None:
        self._settings = settings
        self._resolver = resolver

    @property
    def enabled(self) -> bool:
        return self._settings.security.auth_enabled

    async def authenticate(self, raw_key: str | None) -> AuthContext:
        if not self.enabled:
            return AuthContext(tenant_id=ANON_TENANT, api_key_hash="", daily_budget_usd=None)

        if not raw_key:
            raise AuthenticationError(f"Missing {self._settings.security.api_key_header} header.")

        ctx = await self._resolver.resolve(hash_api_key(raw_key))
        if ctx is None:
            # Deliberately vague: distinguishing "unknown key" from "revoked key"
            # hands an attacker a key-enumeration oracle.
            log.warning("auth.rejected")
            raise AuthenticationError("Invalid API key.")

        return ctx
