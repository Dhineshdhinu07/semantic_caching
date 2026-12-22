# ADR 0005: The cache is an optimization, never a dependency

- Status: accepted
- Date: 2026-12-23

## Context

Adding a cache in front of a working service adds a new way for that service to fail.
If a Redis outage turns into 500s, the cache has made the system **less** reliable while
making it cheaper — a bad trade that is usually discovered during the outage.

## Decision

Every cache operation is allowed to fail, and every caller on the hot path is required
to handle that failure by continuing without the cache.

- `CacheBackend` methods raise `CacheUnavailableError`; `CacheManager` catches it,
  logs once at WARNING, and returns a miss.
- A failed cache write is dropped silently; it is an optimization that did not happen.
- The same rule applies to telemetry: `TelemetrySink.record` never blocks and never
  raises. A full queue drops the oldest record and counts it rather than applying
  backpressure to a user request.
- The embedder failing disables L2 only; L0 and L1 keep serving.

This is enforced by a test that injects a backend which always raises and asserts
requests still succeed.

## Consequences

**Good.** A Redis outage degrades cost and latency, not availability. Postgres can be
down for maintenance with no user-visible effect. The gateway's availability is bounded
by the provider's, not by the sum of every dependency.

**Bad.** Failures are quiet by design, so they must be loud in metrics: degraded-mode
counters and circuit state are exported, and silent degradation is the thing the
dashboard is there to make visible.

**Explicitly not covered.** The LLM provider *is* a hard dependency. There is no
answer without a model. That is why the resilience wrapper and the circuit breaker
exist — to fail fast with a typed, retryable error instead of hanging.
