"""Cost arithmetic.

These tests guard the one number the whole project is judged on. A rounding bug here
does not crash anything — it just makes the savings headline quietly wrong, which is
why the assertions are on exact Decimals rather than ``pytest.approx``.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from semcache.routing.registry import ModelRegistry
from semcache.routing.types import ModelSpec
from semcache.telemetry.cost import TariffCostCalculator
from semcache.telemetry.metrics import Metrics
from semcache.types import ModelTier

SMALL = ModelSpec(
    id="small-1",
    provider="test",
    tier=ModelTier.SMALL,
    input_cost_per_mtok=0.10,
    output_cost_per_mtok=0.40,
)
MEDIUM = ModelSpec(
    id="medium-1",
    provider="test",
    tier=ModelTier.MEDIUM,
    input_cost_per_mtok=0.30,
    output_cost_per_mtok=2.50,
)
LARGE = ModelSpec(
    id="large-1",
    provider="test",
    tier=ModelTier.LARGE,
    input_cost_per_mtok=1.25,
    output_cost_per_mtok=10.00,
)
# Priced so that one input token costs exactly 1e-8 USD: the smallest value the
# NUMERIC(12,8) column can hold, and the hardest one to keep exact in float.
MICRO = ModelSpec(
    id="micro-1",
    provider="test",
    tier=ModelTier.SMALL,
    input_cost_per_mtok=0.01,
    output_cost_per_mtok=0.01,
)
# Half-way price, to pin the rounding rule down.
ODD = ModelSpec(
    id="odd-1",
    provider="test",
    tier=ModelTier.SMALL,
    input_cost_per_mtok=0.075,
    output_cost_per_mtok=0.0,
)


@pytest.fixture
def registry() -> ModelRegistry:
    return ModelRegistry(
        [SMALL, MEDIUM, LARGE, MICRO, ODD],
        baseline_model_id="large-1",
        active_provider="test",
    )


@pytest.fixture
def calc(registry: ModelRegistry) -> TariffCostCalculator:
    return TariffCostCalculator(registry)


# ----------------------------------------------------------------- basic pricing
def test_cost_applies_the_per_million_token_tariff(calc: TariffCostCalculator) -> None:
    # (1000 * 0.10 + 500 * 0.40) / 1e6
    assert calc.cost("small-1", 1000, 500) == 0.0003


def test_cost_splits_input_and_output_rates(calc: TariffCostCalculator) -> None:
    assert calc.cost("medium-1", 1000, 0) == 0.0003
    assert calc.cost("medium-1", 0, 1000) == 0.0025


def test_zero_tokens_cost_nothing(calc: TariffCostCalculator) -> None:
    assert calc.cost("large-1", 0, 0) == 0.0


def test_negative_token_counts_are_clamped(calc: TariffCostCalculator) -> None:
    # A provider returning a nonsense usage block must not produce a credit that
    # cancels out other requests' real spend.
    assert calc.cost("large-1", -100, -100) == 0.0
    assert calc.cost("large-1", -100, 1000) == calc.cost("large-1", 0, 1000)


# -------------------------------------------------------------- decimal precision
def test_cost_is_quantized_to_the_column_scale(calc: TariffCostCalculator) -> None:
    value = calc.cost_decimal("micro-1", 1, 0)
    assert value == Decimal("0.00000001")
    assert value.as_tuple().exponent == -8


def test_rounding_is_half_up_not_bankers(calc: TariffCostCalculator) -> None:
    # 7 tokens * 0.075/Mtok = 5.25e-7, exactly half-way at 1e-8 scale.
    # ROUND_HALF_EVEN would give 0.00000052 and lose a systematic sliver.
    assert calc.cost_decimal("odd-1", 7, 0) == Decimal("0.00000053")


def test_accumulating_many_tiny_costs_stays_exact(calc: TariffCostCalculator) -> None:
    # The float path drifts here; Decimal does not. This is the whole reason the
    # calculator does its arithmetic in Decimal and the column is NUMERIC.
    total = sum((calc.cost_decimal("micro-1", 1, 0) for _ in range(1_000_000)), Decimal(0))
    assert total == Decimal("0.01000000")


def test_price_floats_do_not_leak_binary_noise(calc: TariffCostCalculator) -> None:
    # 0.1 is not representable in binary; Decimal(0.1) would be
    # 0.1000000000000000055511151231257827. Going through str() keeps it at 0.1.
    assert calc.cost_decimal("small-1", 1_000_000, 0) == Decimal("0.10000000")


# ------------------------------------------------------------ baseline counterfactual
def test_baseline_prices_against_the_registry_baseline(calc: TariffCostCalculator) -> None:
    # (1000 * 1.25 + 500 * 10.00) / 1e6
    assert calc.baseline_cost(1000, 500) == 0.00625
    assert calc.baseline_model_id == "large-1"


def test_baseline_equals_direct_cost_of_the_baseline_model(calc: TariffCostCalculator) -> None:
    assert calc.baseline_cost(321, 654) == calc.cost("large-1", 321, 654)


def test_savings_is_baseline_minus_actual(calc: TariffCostCalculator) -> None:
    saved = calc.savings("small-1", 1000, 500)
    assert saved == pytest.approx(0.00625 - 0.0003)


def test_savings_never_goes_negative(registry: ModelRegistry) -> None:
    # Baseline is the *small* model here, so the large model costs more than the
    # counterfactual. A negative saving is not a saving.
    cheap_baseline = ModelRegistry(
        [SMALL, LARGE], baseline_model_id="small-1", active_provider="test"
    )
    calc = TariffCostCalculator(cheap_baseline)
    assert calc.savings("large-1", 1000, 500) == 0.0


def test_cache_hit_shape_is_pure_saving(calc: TariffCostCalculator) -> None:
    # On a cache hit the pipeline records cost_usd=0 (no model was called) and
    # baseline_cost_usd priced on the tokens the answer represents, so the whole
    # counterfactual becomes saving. The counterfactual must therefore depend only on
    # the token counts, never on which tier happened to serve.
    baseline = calc.baseline_cost(2000, 800)
    assert baseline == calc.cost("large-1", 2000, 800) > calc.cost("small-1", 2000, 800)
    assert max(0.0, baseline - 0.0) == baseline


# ------------------------------------------------------------------ unknown models
def test_unknown_model_returns_zero_instead_of_raising(calc: TariffCostCalculator) -> None:
    assert calc.cost("model-that-was-deleted", 1000, 500) == 0.0
    assert calc.cost_decimal("model-that-was-deleted", 1000, 500) == Decimal(0)


def test_unknown_model_is_counted_per_id(calc: TariffCostCalculator) -> None:
    calc.cost("ghost-a", 10, 10)
    calc.cost("ghost-a", 10, 10)
    calc.cost("ghost-b", 10, 10)
    assert calc.unknown_model_count == 3
    assert calc.unknown_models == {"ghost-a": 2, "ghost-b": 1}


def test_unknown_model_does_not_disturb_the_baseline(calc: TariffCostCalculator) -> None:
    calc.cost("ghost", 10, 10)
    assert calc.baseline_cost(1000, 500) == 0.00625


def test_unknown_model_increments_the_prometheus_counter(registry: ModelRegistry) -> None:
    metrics = Metrics()
    calc = TariffCostCalculator(registry, metrics=metrics)
    calc.cost("ghost", 1, 1)
    sample = metrics.registry.get_sample_value(
        "semcache_cost_unknown_model_total", {"model": "ghost"}
    )
    assert sample == 1.0


def test_known_model_does_not_touch_the_unknown_counter(registry: ModelRegistry) -> None:
    calc = TariffCostCalculator(registry)
    calc.cost("small-1", 100, 100)
    assert calc.unknown_model_count == 0
