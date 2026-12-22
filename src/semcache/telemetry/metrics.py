"""Prometheus instrumentation.

Everything lives on a :class:`~prometheus_client.CollectorRegistry` owned by this
object, never on the process-global default registry. The global one is a singleton
keyed by metric name: two test cases, a reload under ``--reload``, or two gateway
instances in one process all end in ``Duplicated timeseries in CollectorRegistry``.
An explicit registry makes the collectors ordinary objects with ordinary lifetimes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from semcache.logging import get_logger
from semcache.types import CacheTier

if TYPE_CHECKING:
    from semcache.telemetry.base import RequestRecord

_log = get_logger(__name__)

# End-to-end latency. A cache hit lands near 1ms and a large-model miss near 5s, so
# the buckets are dense below 250ms (where cache wins have to be visible) and sparse
# above 2s (where the only question is "slow or very slow"). p95 is the headline
# number on the dashboard, so 1.5/2.5/5 exist specifically to bracket it.
REQUEST_LATENCY_BUCKETS: Final[tuple[float, ...]] = (
    0.01,
    0.025,
    0.05,
    0.075,
    0.1,
    0.15,
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.5,
    5.0,
    7.5,
    10.0,
    float("inf"),
)

# Upstream call latency: never sub-millisecond, frequently seconds.
PROVIDER_LATENCY_BUCKETS: Final[tuple[float, ...]] = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    7.5,
    10.0,
    20.0,
    float("inf"),
)

# Local sentence-transformers inference: hundreds of microseconds to tens of ms. If
# this ever reaches a second, the model is running on the event loop and the whole
# gateway is stalled — hence buckets fine enough to see that happen.
EMBED_LATENCY_BUCKETS: Final[tuple[float, ...]] = (
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    float("inf"),
)

# Numeric encoding for the circuit-breaker gauge. Prometheus has no string values, and
# three gauges with 0/1 would be three alerts to keep in sync.
CIRCUIT_STATES: Final[dict[str, int]] = {"closed": 0, "open": 1, "half_open": 2}


class Metrics:
    """All of the gateway's collectors, on one private registry.

    :param tenant_labels: adds a ``tenant_id`` label to the per-request counters.

        **Off by default, and it should stay off in production.** Prometheus creates
        one time series per label-value combination and keeps it for the retention
        period; ``tenant_id`` is unbounded and attacker-influenced (every new API key
        is a new value), so turning this on means a self-service signup flow can mint
        time series until the Prometheus server runs out of memory. This is the single
        most common way an otherwise healthy monitoring stack is taken down.

        Per-tenant numbers belong in Postgres, where
        :class:`~semcache.storage.repositories.PostgresStatsRepository` already answers
        them with a ``tenant_id`` predicate. Enable this flag only for a short-lived
        single-tenant debugging deployment, where the cardinality is known to be one.
    """

    def __init__(
        self,
        *,
        registry: CollectorRegistry | None = None,
        tenant_labels: bool = False,
    ) -> None:
        self._registry = registry if registry is not None else CollectorRegistry()
        self._tenant_labels = tenant_labels
        if tenant_labels:
            _log.warning(
                "metrics.tenant_labels_enabled",
                risk="unbounded label cardinality; do not use in production",
            )

        tenant: tuple[str, ...] = ("tenant_id",) if tenant_labels else ()

        # ------------------------------------------------------------ requests
        self.requests_total = Counter(
            "semcache_requests_total",
            "Requests served, by cache tier, model tier and outcome.",
            ("cache_tier", "model_tier", "status", *tenant),
            registry=self._registry,
        )
        self.request_latency_seconds = Histogram(
            "semcache_request_latency_seconds",
            "End-to-end request latency.",
            buckets=REQUEST_LATENCY_BUCKETS,
            registry=self._registry,
        )

        # --------------------------------------------------------------- cache
        self.cache_lookups_total = Counter(
            "semcache_cache_lookups_total",
            "Cache lookups by tier and whether they hit.",
            ("tier", "result"),
            registry=self._registry,
        )
        self.verification_rejects_total = Counter(
            "semcache_verification_rejects_total",
            "Semantic candidates above the similarity floor that the verifier refused.",
            registry=self._registry,
        )
        self.cache_entries = Gauge(
            "semcache_cache_entries",
            "Entries currently held in the semantic cache index.",
            registry=self._registry,
        )

        # ---------------------------------------------------------------- cost
        self.cost_usd_total = Counter(
            "semcache_cost_usd_total",
            "Actual spend in USD, by model.",
            ("model", *tenant),
            registry=self._registry,
        )
        self.baseline_cost_usd_total = Counter(
            "semcache_baseline_cost_usd_total",
            "Counterfactual spend in USD: no cache, baseline model.",
            registry=self._registry,
        )
        self.savings_usd_total = Counter(
            "semcache_savings_usd_total",
            "Baseline minus actual spend, in USD.",
            registry=self._registry,
        )
        self.tokens_total = Counter(
            "semcache_tokens_total",
            "Tokens billed, by direction and model.",
            ("direction", "model"),
            registry=self._registry,
        )

        # ------------------------------------------------------------- routing
        self.escalations_total = Counter(
            "semcache_escalations_total",
            "Requests retried on a stronger model after a weak cheap answer.",
            registry=self._registry,
        )

        # ------------------------------------------------------------ upstream
        self.provider_latency_seconds = Histogram(
            "semcache_provider_latency_seconds",
            "Upstream model call latency, by model.",
            ("model",),
            buckets=PROVIDER_LATENCY_BUCKETS,
            registry=self._registry,
        )
        self.embed_latency_seconds = Histogram(
            "semcache_embed_latency_seconds",
            "Local embedding inference latency.",
            buckets=EMBED_LATENCY_BUCKETS,
            registry=self._registry,
        )
        self.circuit_state = Gauge(
            "semcache_circuit_state",
            "Circuit breaker state per provider (0=closed, 1=open, 2=half_open).",
            ("provider",),
            registry=self._registry,
        )

        # ----------------------------------------------------------- telemetry
        # Self-observability. If the sink is dropping records, every other number on
        # this page is an undercount, and that has to be visible rather than inferred.
        self.telemetry_dropped_total = Counter(
            "semcache_telemetry_dropped_total",
            "Request records discarded because the sink queue was full or closed.",
            ("reason",),
            registry=self._registry,
        )
        self.telemetry_batches_total = Counter(
            "semcache_telemetry_batches_total",
            "Sink flush attempts, by outcome.",
            ("result",),
            registry=self._registry,
        )
        self.telemetry_queue_depth = Gauge(
            "semcache_telemetry_queue_depth",
            "Records waiting in the sink queue.",
            registry=self._registry,
        )
        self.cost_unknown_model_total = Counter(
            "semcache_cost_unknown_model_total",
            "Pricing lookups for a model absent from the catalogue (cost under-reported).",
            ("model",),
            registry=self._registry,
        )

    # ------------------------------------------------------------------ record
    def record_request(self, record: RequestRecord) -> None:
        """Fold one finished request into every collector it touches.

        Called from the request path, so it does no I/O and never raises: a metrics
        bug must not become a 500. Prometheus client increments are plain in-process
        arithmetic under a lock.
        """
        labels: dict[str, str] = {
            "cache_tier": str(record.cache_tier),
            "model_tier": str(record.model_tier),
            "status": str(record.status),
        }
        if self._tenant_labels:
            labels["tenant_id"] = str(record.tenant_id)
        self.requests_total.labels(**labels).inc()

        self.cache_lookups_total.labels(
            tier=str(record.cache_tier),
            result="miss" if record.cache_tier is CacheTier.MISS else "hit",
        ).inc()
        if record.verification_failed:
            self.verification_rejects_total.inc()
        if record.escalated:
            self.escalations_total.inc()

        model = record.model or "unknown"
        cost_labels: dict[str, str] = {"model": model}
        if self._tenant_labels:
            cost_labels["tenant_id"] = str(record.tenant_id)
        if record.cost_usd:
            self.cost_usd_total.labels(**cost_labels).inc(record.cost_usd)
        if record.baseline_cost_usd:
            self.baseline_cost_usd_total.inc(record.baseline_cost_usd)
        if record.savings_usd:
            self.savings_usd_total.inc(record.savings_usd)

        if record.input_tokens:
            self.tokens_total.labels(direction="input", model=model).inc(record.input_tokens)
        if record.output_tokens:
            self.tokens_total.labels(direction="output", model=model).inc(record.output_tokens)

        # Records are milliseconds; Prometheus convention is seconds. Mixing units in
        # one dashboard is how an SLO ends up 1000x wrong.
        self.request_latency_seconds.observe(record.latency_ms / 1000.0)
        if record.provider_latency_ms > 0:
            self.provider_latency_seconds.labels(model=model).observe(
                record.provider_latency_ms / 1000.0
            )
        if record.embed_latency_ms > 0:
            self.embed_latency_seconds.observe(record.embed_latency_ms / 1000.0)

    # ----------------------------------------------------------- point updates
    def observe_cache_lookup(self, tier: str, *, hit: bool) -> None:
        """Count a lookup against one tier. Call per tier consulted, not per request."""
        self.cache_lookups_total.labels(tier=tier, result="hit" if hit else "miss").inc()

    def observe_embed_latency(self, seconds: float) -> None:
        self.embed_latency_seconds.observe(seconds)

    def observe_provider_latency(self, model: str, seconds: float) -> None:
        self.provider_latency_seconds.labels(model=model or "unknown").observe(seconds)

    def set_cache_entries(self, count: int) -> None:
        self.cache_entries.set(count)

    def set_circuit_state(self, provider: str, state: str | int) -> None:
        """Publish breaker state. Unknown names are logged and ignored rather than
        guessed: a wrong 0 here reads as "healthy" and silences the alert."""
        if isinstance(state, str):
            value = CIRCUIT_STATES.get(state.lower())
            if value is None:
                _log.warning("metrics.unknown_circuit_state", provider=provider, state=state)
                return
        else:
            value = state
        self.circuit_state.labels(provider=provider).set(value)

    def set_queue_depth(self, depth: int) -> None:
        self.telemetry_queue_depth.set(depth)

    def inc_dropped(self, reason: str = "queue_full", amount: int = 1) -> None:
        self.telemetry_dropped_total.labels(reason=reason).inc(amount)

    def inc_batch(self, result: str) -> None:
        """``result`` is one of ``ok``, ``failed``, ``spilled``."""
        self.telemetry_batches_total.labels(result=result).inc()

    def inc_unknown_model(self, model_id: str) -> None:
        self.cost_unknown_model_total.labels(model=model_id or "unknown").inc()

    def inc_escalation(self) -> None:
        self.escalations_total.inc()

    def inc_verification_reject(self) -> None:
        self.verification_rejects_total.inc()

    # ------------------------------------------------------------------ expose
    @property
    def registry(self) -> CollectorRegistry:
        return self._registry

    @property
    def tenant_labels_enabled(self) -> bool:
        return self._tenant_labels

    def render(self) -> tuple[bytes, str]:
        """Exposition payload and its content type, ready for a ``/metrics`` response.

        Bytes rather than ``str``: the OpenMetrics content type declares utf-8 and the
        client already encoded it, so decoding only to re-encode is wasted work on a
        path Prometheus hits every 15 seconds.
        """
        return generate_latest(self._registry), CONTENT_TYPE_LATEST


_metrics: Metrics | None = None


def get_metrics(*, tenant_labels: bool = False) -> Metrics:
    """Process-wide :class:`Metrics`, created on first use.

    A singleton because ``/metrics`` must expose one registry, not one per request.
    Tests should construct :class:`Metrics` directly instead of calling this, so each
    test gets an isolated registry.
    """
    # One process, one exposition endpoint: the registry has to be shared.
    global _metrics
    if _metrics is None:
        _metrics = Metrics(tenant_labels=tenant_labels)
    return _metrics


def reset_metrics() -> None:
    """Drop the singleton. For tests and for a clean reload only."""
    global _metrics
    _metrics = None
