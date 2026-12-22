"""Token usage to money, and the counterfactual that produces the savings headline."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import TYPE_CHECKING, Final

from semcache.errors import ConfigError
from semcache.logging import get_logger
from semcache.routing.registry import ModelRegistry
from semcache.routing.types import ModelSpec

if TYPE_CHECKING:
    from semcache.telemetry.metrics import Metrics

_log = get_logger(__name__)

_MILLION: Final = Decimal(1_000_000)

# Matches NUMERIC(12,8) in request_records. Quantizing here rather than letting
# Postgres round on insert means the number the API returns to the caller is the same
# number the dashboard later sums. Rounding in two places with two rules is how a
# penny goes missing.
_CENTS: Final = Decimal("0.00000001")

# 28 digits is Decimal's default and is far more than token*price needs; pinning it
# locally keeps a caller who changed the global context from changing our arithmetic.
_PRECISION: Final = 28


class TariffCostCalculator:
    """Prices a call from the model catalogue's per-million-token tariff.

    Arithmetic is done in :class:`decimal.Decimal`, not float. A single request can
    cost 0.00000375 USD; summing millions of those as IEEE-754 doubles accumulates
    error in exactly the figure this project exists to report. Floats appear only at
    the boundary, because :class:`~semcache.telemetry.base.RequestRecord`,
    ``QueryResponse`` and JSON all speak float — the values are quantized to 1e-8
    first, so the float round-trip is lossless at that scale.

    **Unknown model ids do not raise.** A model that vanished from ``pricing.yaml``
    mid-deploy would otherwise turn every request through it into a 500. Instead the
    call is logged, counted (``semcache_cost_unknown_model_total``, and
    :attr:`unknown_model_count`) and priced at 0.0. Cost under-reporting is visible on
    the dashboard and recoverable by fixing the catalogue; a failed request is not.
    """

    def __init__(self, registry: ModelRegistry, *, metrics: Metrics | None = None) -> None:
        self._registry = registry
        self._metrics = metrics
        self._unknown_models: dict[str, int] = {}

    # ------------------------------------------------------------------ pricing
    def cost(self, model_id: str, input_tokens: int, output_tokens: int) -> float:
        """USD for one call to ``model_id``. Returns 0.0 for an unknown model."""
        spec = self._lookup(model_id)
        if spec is None:
            return 0.0
        return float(self._cost_decimal(spec, input_tokens, output_tokens))

    def baseline_cost(self, input_tokens: int, output_tokens: int) -> float:
        """What these tokens would have cost under the naive policy.

        The naive policy is "no cache, always the biggest model", so the same token
        counts are priced against :meth:`ModelRegistry.baseline`. This is the
        denominator of the savings claim on the resume, so it is computed exactly and
        never approximated from an average.

        Note the deliberate asymmetry: on a cache hit the caller passes the token
        counts the *model would have produced*, so baseline is non-zero while actual
        cost is zero. That difference is the saving.
        """
        baseline = self._registry.baseline()
        return float(self._cost_decimal(baseline, input_tokens, output_tokens))

    def savings(self, model_id: str, input_tokens: int, output_tokens: int) -> float:
        """Baseline minus actual, clamped at zero.

        Clamped because a request escalated past the baseline model costs more than
        the counterfactual, and a negative "saving" is a nonsense a dashboard cannot
        render honestly.
        """
        actual = self.cost(model_id, input_tokens, output_tokens)
        return max(0.0, self.baseline_cost(input_tokens, output_tokens) - actual)

    def cost_decimal(self, model_id: str, input_tokens: int, output_tokens: int) -> Decimal:
        """Exact variant for callers that accumulate (the spend ledger). 0 if unknown."""
        spec = self._lookup(model_id)
        if spec is None:
            return Decimal(0)
        return self._cost_decimal(spec, input_tokens, output_tokens)

    # -------------------------------------------------------------------- introspection
    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @property
    def baseline_model_id(self) -> str:
        return self._registry.baseline().id

    @property
    def unknown_model_count(self) -> int:
        """Total pricing lookups that missed. Non-zero means ``pricing.yaml`` is stale."""
        return sum(self._unknown_models.values())

    @property
    def unknown_models(self) -> dict[str, int]:
        """Per-id miss counts, so the operator knows *which* model to add."""
        return dict(self._unknown_models)

    # -------------------------------------------------------------------- internals
    def _lookup(self, model_id: str) -> ModelSpec | None:
        try:
            return self._registry.get(model_id)
        except ConfigError:
            self._unknown_models[model_id] = self._unknown_models.get(model_id, 0) + 1
            _log.warning(
                "cost.unknown_model",
                model_id=model_id,
                occurrences=self._unknown_models[model_id],
                baseline=self._registry.baseline().id,
            )
            if self._metrics is not None:
                self._metrics.inc_unknown_model(model_id)
            return None

    @staticmethod
    def _cost_decimal(spec: ModelSpec, input_tokens: int, output_tokens: int) -> Decimal:
        """``(in * in_rate + out * out_rate) / 1e6``, exactly, then quantized to 1e-8.

        Prices come off a float field, so they go through ``str`` first:
        ``Decimal(0.1)`` is 0.1000000000000000055511151231257827 and would drag that
        noise through every multiplication.
        """
        with localcontext() as ctx:
            ctx.prec = _PRECISION
            in_rate = Decimal(str(spec.input_cost_per_mtok))
            out_rate = Decimal(str(spec.output_cost_per_mtok))
            total = (Decimal(max(0, input_tokens)) * in_rate) + (
                Decimal(max(0, output_tokens)) * out_rate
            )
            return (total / _MILLION).quantize(_CENTS, rounding=ROUND_HALF_UP)
