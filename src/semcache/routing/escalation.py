"""Escalation policy and the single-node budget tracker.

Escalation is the mechanism that makes cheap-first routing safe: answer on the small
model, and only pay for the big one when the cheap answer looks weak. It is also the
mechanism most likely to blow up the bill, because the thing that decides an answer is
"weak" sits upstream and can degrade without warning. A bad afternoon from the
confidence scorer must not silently double the spend, so escalation runs behind a
rate ceiling that is enforced per decision rather than reported after the fact.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Mapping
from datetime import date, datetime

from semcache.config import RoutingSettings
from semcache.logging import get_logger
from semcache.types import TenantId, utcnow

__all__ = ["EscalationPolicy", "InMemoryBudgetTracker"]

_log = get_logger(__name__)


class EscalationPolicy:
    """Decides whether a cheap answer was too weak to serve, under a hard rate ceiling.

    Two rules, both of which exist because of a specific production failure mode:

    * ``confidence is None`` never escalates. "Unknown" is not "bad": when the
      confidence scorer is unavailable, treating its silence as a failing grade would
      escalate every single request.
    * The escalation rate is capped. The decision uses the *projected* rate -- the rate
      that would result if this escalation were allowed -- so the ceiling can never be
      overshot and then corrected afterwards, which is exactly when the money is spent.

    The denominator is smoothed with ``prior_samples`` virtual non-escalations.
    Without it the first escalation in a fresh window reads as a 100% rate and jams
    the breaker shut, and a window holding one sample could trip it on noise.

    Concurrency-safe: mutation happens under a lock. Reads of :attr:`current_rate` are
    deliberately lock-free -- they touch no ``await`` point, so on a single event loop
    they always observe a consistent window, and metrics must never contend with the
    hot path.
    """

    def __init__(
        self,
        settings: RoutingSettings,
        *,
        window_s: float = 300.0,
        max_samples: int = 2_000,
        prior_samples: int = 20,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        if max_samples < 1:
            raise ValueError("max_samples must be at least 1")
        if prior_samples < 0:
            raise ValueError("prior_samples must not be negative")
        self._settings = settings
        self._window_s = window_s
        self._prior = prior_samples
        self._clock = clock
        self._lock = asyncio.Lock()
        # Bounded both by time and by count: a traffic spike must not grow this
        # unboundedly, and a quiet period must not let yesterday's rate linger.
        self._samples: deque[tuple[datetime, bool]] = deque(maxlen=max_samples)

    # ------------------------------------------------------------------ decision
    async def should_escalate(self, confidence: float | None) -> bool:
        """True if the answer should be retried on a stronger model.

        Every call counts as one escalation opportunity, so the rate below is
        escalations as a share of answers that were actually evaluated.
        """
        if not self._settings.escalation_enabled:
            return False

        async with self._lock:
            now = self._clock()
            self._prune(now)

            if confidence is None or confidence >= self._settings.escalation_confidence_threshold:
                self._samples.append((now, False))
                return False

            escalations = sum(1 for _, esc in self._samples if esc)
            projected = (escalations + 1) / (len(self._samples) + self._prior + 1)
            if projected > self._settings.max_escalation_rate:
                self._samples.append((now, False))
                _log.warning(
                    "routing.escalation_ceiling",
                    confidence=confidence,
                    current_rate=round(self._rate(), 4),
                    max_escalation_rate=self._settings.max_escalation_rate,
                )
                return False

            self._samples.append((now, True))
            return True

    # ------------------------------------------------------------------- metrics
    @property
    def current_rate(self) -> float:
        """Observed escalation rate over the window, in [0, 1]. 0.0 when empty."""
        return self._rate()

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def escalation_count(self) -> int:
        return sum(1 for _, esc in self._samples if esc)

    # -------------------------------------------------------------------- internal
    def _rate(self) -> float:
        if not self._samples:
            return 0.0
        return sum(1 for _, esc in self._samples if esc) / len(self._samples)

    def _prune(self, now: datetime) -> None:
        cutoff = now.timestamp() - self._window_s
        while self._samples and self._samples[0][0].timestamp() < cutoff:
            self._samples.popleft()


class InMemoryBudgetTracker:
    """Per-tenant daily spend, held in process memory.

    Implements :class:`semcache.routing.types.BudgetTracker`.

    **Single-node only.** Each process keeps its own counters, so with N replicas a
    tenant can spend up to N times its budget before any one of them notices. That is
    an acceptable trade for local development, tests and single-container deploys; a
    multi-replica deployment must use the Postgres-backed tracker instead.

    The window rolls at UTC midnight and is evaluated lazily on access, so no
    background task is needed and a process that was idle across midnight still reads
    a correct, empty day.
    """

    def __init__(
        self,
        *,
        default_daily_budget_usd: float,
        overrides: Mapping[TenantId, float] | None = None,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        if default_daily_budget_usd < 0:
            raise ValueError("default_daily_budget_usd must not be negative")
        self._default_budget = default_daily_budget_usd
        self._budgets: dict[TenantId, float] = dict(overrides or {})
        self._clock = clock
        self._lock = asyncio.Lock()
        self._spend: dict[TenantId, tuple[date, float]] = {}

    async def spent_today_usd(self, tenant_id: TenantId) -> float:
        async with self._lock:
            return self._spent(tenant_id)

    async def record_spend(self, tenant_id: TenantId, amount_usd: float) -> None:
        """Add to today's spend. Negative amounts are rejected: a negative cost is a
        pricing bug, and silently crediting it would mask the bug and the overspend."""
        if amount_usd < 0:
            raise ValueError("amount_usd must not be negative")
        async with self._lock:
            today = self._today()
            current = self._spent(tenant_id)
            self._spend[tenant_id] = (today, current + amount_usd)

    async def budget_usd(self, tenant_id: TenantId) -> float:
        async with self._lock:
            return self._budgets.get(tenant_id, self._default_budget)

    async def set_budget_usd(self, tenant_id: TenantId, budget_usd: float) -> None:
        """Override one tenant's daily cap. Not part of the protocol; used by the
        admin surface and by tests."""
        if budget_usd < 0:
            raise ValueError("budget_usd must not be negative")
        async with self._lock:
            self._budgets[tenant_id] = budget_usd

    # -------------------------------------------------------------------- internal
    def _today(self) -> date:
        return self._clock().date()

    def _spent(self, tenant_id: TenantId) -> float:
        entry = self._spend.get(tenant_id)
        if entry is None or entry[0] != self._today():
            return 0.0
        return entry[1]
