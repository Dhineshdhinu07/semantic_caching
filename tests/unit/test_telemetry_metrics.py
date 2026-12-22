"""Prometheus collectors: registration isolation, label cardinality and exposition."""

from __future__ import annotations

import pytest
from prometheus_client import CollectorRegistry

from semcache.telemetry.base import RequestRecord
from semcache.telemetry.metrics import (
    CIRCUIT_STATES,
    REQUEST_LATENCY_BUCKETS,
    Metrics,
    get_metrics,
    reset_metrics,
)
from semcache.types import (
    CacheTier,
    ModelTier,
    RequestId,
    RequestStatus,
    RouteReason,
    TenantId,
)

# Every metric the integration layer and the dashboard's Grafana panels depend on.
# If a rename slips through, this list fails before the panels go blank.
REQUIRED_METRICS = (
    "semcache_requests_total",
    "semcache_cache_lookups_total",
    "semcache_verification_rejects_total",
    "semcache_cost_usd_total",
    "semcache_baseline_cost_usd_total",
    "semcache_savings_usd_total",
    "semcache_tokens_total",
    "semcache_request_latency_seconds",
    "semcache_provider_latency_seconds",
    "semcache_embed_latency_seconds",
    "semcache_escalations_total",
    "semcache_circuit_state",
    "semcache_cache_entries",
)


def make_record(**overrides: object) -> RequestRecord:
    defaults: dict[str, object] = {
        "request_id": RequestId("req_1"),
        "tenant_id": TenantId("t_acme"),
        "cache_tier": CacheTier.SEMANTIC,
        "model": "medium-1",
        "model_tier": ModelTier.MEDIUM,
        "route_reason": RouteReason.COMPLEXITY_MEDIUM,
        "input_tokens": 100,
        "output_tokens": 50,
        "cost_usd": 0.000155,
        "baseline_cost_usd": 0.000625,
        "latency_ms": 250.0,
        "provider_latency_ms": 200.0,
        "embed_latency_ms": 5.0,
        "status": RequestStatus.OK,
    }
    defaults.update(overrides)
    return RequestRecord(**defaults)  # type: ignore[arg-type]


@pytest.fixture
def metrics() -> Metrics:
    return Metrics()


# --------------------------------------------------------------- registry isolation
def test_two_instances_do_not_collide() -> None:
    # On the global default registry the second construction raises "Duplicated
    # timeseries". That failure mode is why every instance owns its registry.
    first = Metrics()
    second = Metrics()
    first.record_request(make_record())
    assert first.registry is not second.registry
    assert (
        second.registry.get_sample_value(
            "semcache_requests_total",
            {"cache_tier": "semantic", "model_tier": "medium", "status": "ok"},
        )
        is None
    )


def test_an_explicit_registry_is_honoured() -> None:
    registry = CollectorRegistry()
    metrics = Metrics(registry=registry)
    metrics.cache_entries.set(7)
    assert registry.get_sample_value("semcache_cache_entries") == 7.0


def test_singleton_is_reusable_and_resettable() -> None:
    reset_metrics()
    try:
        assert get_metrics() is get_metrics()
        reset_metrics()
        assert get_metrics() is not None
    finally:
        reset_metrics()


# ------------------------------------------------------------------ record_request
def test_record_request_counts_by_tier_and_status(metrics: Metrics) -> None:
    metrics.record_request(make_record())
    assert (
        metrics.registry.get_sample_value(
            "semcache_requests_total",
            {"cache_tier": "semantic", "model_tier": "medium", "status": "ok"},
        )
        == 1.0
    )


def test_record_request_accumulates_money(metrics: Metrics) -> None:
    metrics.record_request(make_record())
    metrics.record_request(make_record(request_id=RequestId("req_2")))
    reg = metrics.registry
    assert reg.get_sample_value("semcache_cost_usd_total", {"model": "medium-1"}) == pytest.approx(
        0.00031
    )
    assert reg.get_sample_value("semcache_baseline_cost_usd_total") == pytest.approx(0.00125)
    assert reg.get_sample_value("semcache_savings_usd_total") == pytest.approx(0.00094)


def test_record_request_counts_tokens_by_direction(metrics: Metrics) -> None:
    metrics.record_request(make_record())
    reg = metrics.registry
    assert (
        reg.get_sample_value("semcache_tokens_total", {"direction": "input", "model": "medium-1"})
        == 100.0
    )
    assert (
        reg.get_sample_value("semcache_tokens_total", {"direction": "output", "model": "medium-1"})
        == 50.0
    )


def test_latency_is_converted_from_milliseconds_to_seconds(metrics: Metrics) -> None:
    metrics.record_request(make_record(latency_ms=250.0, provider_latency_ms=200.0))
    reg = metrics.registry
    assert reg.get_sample_value("semcache_request_latency_seconds_sum") == pytest.approx(0.25)
    assert reg.get_sample_value(
        "semcache_provider_latency_seconds_sum", {"model": "medium-1"}
    ) == pytest.approx(0.2)
    assert reg.get_sample_value("semcache_embed_latency_seconds_sum") == pytest.approx(0.005)


def test_latency_buckets_cover_the_cache_hit_to_large_model_range() -> None:
    # A cache hit near 1ms and a large-model miss near 5s must both land in a
    # meaningful bucket, or p95 on the dashboard is a step function.
    assert REQUEST_LATENCY_BUCKETS[0] <= 0.05
    assert 10.0 in REQUEST_LATENCY_BUCKETS
    assert REQUEST_LATENCY_BUCKETS[-1] == float("inf")
    assert list(REQUEST_LATENCY_BUCKETS) == sorted(REQUEST_LATENCY_BUCKETS)


def test_cache_miss_is_recorded_as_a_miss(metrics: Metrics) -> None:
    metrics.record_request(make_record(cache_tier=CacheTier.MISS))
    assert (
        metrics.registry.get_sample_value(
            "semcache_cache_lookups_total", {"tier": "miss", "result": "miss"}
        )
        == 1.0
    )


def test_verification_rejects_and_escalations_are_counted(metrics: Metrics) -> None:
    metrics.record_request(make_record(verification_failed=True, escalated=True))
    reg = metrics.registry
    assert reg.get_sample_value("semcache_verification_rejects_total") == 1.0
    assert reg.get_sample_value("semcache_escalations_total") == 1.0


def test_a_record_with_no_model_is_labelled_unknown_not_empty(metrics: Metrics) -> None:
    metrics.record_request(make_record(model="", status=RequestStatus.ERROR))
    assert (
        metrics.registry.get_sample_value(
            "semcache_tokens_total", {"direction": "input", "model": "unknown"}
        )
        == 100.0
    )


# ------------------------------------------------------------ cardinality guardrail
def test_tenant_id_is_not_a_label_by_default(metrics: Metrics) -> None:
    # The guardrail that keeps an unbounded, caller-controlled value out of
    # Prometheus. Turning this on by accident is how a monitoring stack dies.
    metrics.record_request(make_record())
    body, _ = metrics.render()
    assert b"tenant_id" not in body
    assert metrics.tenant_labels_enabled is False


def test_tenant_id_label_appears_only_when_opted_in() -> None:
    metrics = Metrics(tenant_labels=True)
    metrics.record_request(make_record())
    assert metrics.tenant_labels_enabled is True
    assert (
        metrics.registry.get_sample_value(
            "semcache_requests_total",
            {
                "cache_tier": "semantic",
                "model_tier": "medium",
                "status": "ok",
                "tenant_id": "t_acme",
            },
        )
        == 1.0
    )
    assert (
        metrics.registry.get_sample_value(
            "semcache_cost_usd_total", {"model": "medium-1", "tenant_id": "t_acme"}
        )
        is not None
    )


def test_many_tenants_produce_one_series_when_the_flag_is_off(metrics: Metrics) -> None:
    for i in range(50):
        metrics.record_request(
            make_record(request_id=RequestId(f"r{i}"), tenant_id=TenantId(f"t{i}"))
        )
    body, _ = metrics.render()
    lines = [ln for ln in body.decode().splitlines() if ln.startswith("semcache_requests_total{")]
    assert len(lines) == 1


# -------------------------------------------------------------------- point updates
def test_circuit_state_maps_names_to_numbers(metrics: Metrics) -> None:
    for name, value in CIRCUIT_STATES.items():
        metrics.set_circuit_state("gemini", name)
        assert (
            metrics.registry.get_sample_value("semcache_circuit_state", {"provider": "gemini"})
            == value
        )


def test_unknown_circuit_state_is_ignored_not_guessed(metrics: Metrics) -> None:
    # Defaulting an unknown state to 0 would read as "healthy" and silence the alert.
    metrics.set_circuit_state("gemini", "banana")
    assert (
        metrics.registry.get_sample_value("semcache_circuit_state", {"provider": "gemini"}) is None
    )


def test_cache_lookup_and_entry_helpers(metrics: Metrics) -> None:
    metrics.observe_cache_lookup("exact", hit=False)
    metrics.observe_cache_lookup("semantic", hit=True)
    metrics.set_cache_entries(1234)
    reg = metrics.registry
    assert (
        reg.get_sample_value("semcache_cache_lookups_total", {"tier": "exact", "result": "miss"})
        == 1.0
    )
    assert (
        reg.get_sample_value("semcache_cache_lookups_total", {"tier": "semantic", "result": "hit"})
        == 1.0
    )
    assert reg.get_sample_value("semcache_cache_entries") == 1234.0


def test_sink_counters_are_exposed(metrics: Metrics) -> None:
    metrics.inc_dropped("queue_full", 3)
    metrics.inc_batch("failed")
    metrics.set_queue_depth(9)
    reg = metrics.registry
    assert reg.get_sample_value("semcache_telemetry_dropped_total", {"reason": "queue_full"}) == 3.0
    assert reg.get_sample_value("semcache_telemetry_batches_total", {"result": "failed"}) == 1.0
    assert reg.get_sample_value("semcache_telemetry_queue_depth") == 9.0


# ------------------------------------------------------------------- exposition
def test_render_returns_bytes_and_the_prometheus_content_type(metrics: Metrics) -> None:
    body, content_type = metrics.render()
    assert isinstance(body, bytes)
    assert "text/plain" in content_type
    assert "version=" in content_type


def test_render_works_before_any_traffic(metrics: Metrics) -> None:
    body, _ = metrics.render()
    text = body.decode()
    # Unlabelled collectors must be present at zero so a brand-new pod does not look
    # like a scrape failure.
    assert "semcache_savings_usd_total 0.0" in text


def test_every_required_metric_name_is_exported(metrics: Metrics) -> None:
    metrics.record_request(make_record())
    metrics.set_circuit_state("gemini", "closed")
    metrics.set_cache_entries(1)
    text = metrics.render()[0].decode()
    missing = [name for name in REQUIRED_METRICS if name not in text]
    assert missing == []
