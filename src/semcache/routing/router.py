"""Cost-aware model selection.

The decision this file makes, a few hundred times a second, is the one that determines
whether a RAG product is affordable: every request routed to the large model that a
small model could have answered is roughly 25x the token cost of the one that could.

Order of operations matters and is fixed:

1. A client pin wins outright. Overriding it would make the gateway untrustworthy.
2. Complexity scoring, blended with the learned neighbourhood signal.
3. The budget guard, which may force the decision down.
4. The latency guard, which may also force it down, but never up.

Guards only ever make a request cheaper. A guard that could upgrade a model would be a
guard that can raise the bill during an incident, which is precisely backwards.
"""

from __future__ import annotations

from typing import Final

from semcache.config import RoutingSettings
from semcache.errors import BudgetExceededError, RoutingError, SemcacheError
from semcache.logging import get_logger
from semcache.routing.classifier import HeuristicComplexityClassifier, blend_neighborhood
from semcache.routing.difficulty import NullDifficultyOracle
from semcache.routing.escalation import EscalationPolicy, InMemoryBudgetTracker
from semcache.routing.registry import ModelRegistry
from semcache.routing.types import (
    BudgetTracker,
    ComplexityClassifier,
    ComplexitySignals,
    DifficultyOracle,
    ModelSpec,
    RouteDecision,
)
from semcache.types import ModelTier, RouteReason, TenantId, Vector

__all__ = ["DEFAULT_BUDGET_HARD_STOP_MULTIPLE", "CostAwareRouter"]

_log = get_logger(__name__)

DEFAULT_BUDGET_HARD_STOP_MULTIPLE: Final = 1.5
"""Spend ceiling as a multiple of the daily budget, past which routing refuses.

Between 1.0x and 1.5x the tenant is degraded to the cheapest tier but still served:
a budget overrun is usually a traffic spike, and cutting a customer off mid-incident
is worse than a few dollars of overage. Past 1.5x the degraded path itself is clearly
not converging -- a runaway client, a retry storm, a pricing error -- and continuing
to spend is no longer a judgement call anyone would make deliberately.
"""

_TIER_ORDER: Final[tuple[ModelTier, ...]] = (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE)
_TIER_RANK: Final[dict[ModelTier, int]] = {tier: i for i, tier in enumerate(_TIER_ORDER)}

_COMPLEXITY_REASONS: Final[dict[ModelTier, RouteReason]] = {
    ModelTier.SMALL: RouteReason.COMPLEXITY_LOW,
    ModelTier.MEDIUM: RouteReason.COMPLEXITY_MEDIUM,
    ModelTier.LARGE: RouteReason.COMPLEXITY_HIGH,
}


class CostAwareRouter:
    """Picks the cheapest model that can plausibly answer the question.

    Implements :class:`semcache.routing.types.Router`. Every collaborator is injected
    and has a safe default, so the gateway boots with routing working and no
    infrastructure: a null oracle (no history yet) and an in-process budget tracker.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        settings: RoutingSettings,
        *,
        classifier: ComplexityClassifier | None = None,
        oracle: DifficultyOracle | None = None,
        budget_tracker: BudgetTracker | None = None,
        escalation_policy: EscalationPolicy | None = None,
        budget_hard_stop_multiple: float = DEFAULT_BUDGET_HARD_STOP_MULTIPLE,
    ) -> None:
        if budget_hard_stop_multiple < 1.0:
            raise ValueError("budget_hard_stop_multiple must be at least 1.0")
        self._registry = registry
        self._settings = settings
        self._classifier: ComplexityClassifier = classifier or HeuristicComplexityClassifier()
        self._oracle: DifficultyOracle = oracle or NullDifficultyOracle()
        self._budget: BudgetTracker = budget_tracker or InMemoryBudgetTracker(
            default_daily_budget_usd=settings.default_daily_budget_usd
        )
        self._escalation = escalation_policy or EscalationPolicy(settings)
        self._hard_stop = budget_hard_stop_multiple
        self._default_tier = ModelTier(settings.default_tier)

    # ------------------------------------------------------------------ accessors
    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @property
    def escalation_policy(self) -> EscalationPolicy:
        return self._escalation

    @property
    def budget_tracker(self) -> BudgetTracker:
        return self._budget

    @property
    def escalation_rate(self) -> float:
        """Current escalation rate, for the dashboard's cost panel."""
        return self._escalation.current_rate

    # ---------------------------------------------------------------------- route
    async def route(
        self,
        query: str,
        *,
        tenant_id: TenantId,
        context: str | None = None,
        pinned_model: str | None = None,
        embedding: Vector | None = None,
        recent_p95_ms: float | None = None,
    ) -> RouteDecision:
        """Choose a model for one request.

        ``embedding`` and ``recent_p95_ms`` are optional extras beyond the ``Router``
        protocol: the caller already has both (it embedded the query for the cache
        lookup, and telemetry tracks p95), and re-deriving them here would mean a
        second embedding call on the hot path.
        """
        baseline = self._registry.baseline()

        if not self._settings.enabled:
            # Kill switch. Scoring is skipped entirely, not just ignored: when routing
            # is off, nothing about it should be able to fail a request.
            return self._finish(
                RouteDecision(
                    model=self._registry.cheapest(self._default_tier),
                    reason=RouteReason.ROUTING_DISABLED,
                    signals=ComplexitySignals(score=0.0),
                    baseline_model=baseline,
                ),
                tenant_id,
            )

        if pinned_model is not None:
            return self._finish(
                RouteDecision(
                    model=self._resolve_pin(pinned_model),
                    reason=RouteReason.CLIENT_PINNED,
                    signals=ComplexitySignals(score=0.0),
                    baseline_model=baseline,
                ),
                tenant_id,
            )

        signals = await self._classifier.score(query, context=context, tenant_id=tenant_id)
        base_tier = self._tier_for(signals.score)

        signals = blend_neighborhood(
            signals,
            await self._neighborhood_difficulty(embedding, tenant_id),
            self._settings.neighborhood_weight,
        )
        tier = self._tier_for(signals.score)
        reason = self._reason_for(base_tier, tier)

        guards: list[str] = []
        tier, reason = await self._apply_budget_guard(tenant_id, tier, reason, guards)
        model, reason = self._apply_latency_guard(tier, reason, recent_p95_ms, guards)

        return self._finish(
            RouteDecision(
                model=model,
                reason=reason,
                signals=signals,
                guards_applied=tuple(guards),
                baseline_model=baseline,
            ),
            tenant_id,
        )

    # ------------------------------------------------------------------ escalation
    async def should_escalate(self, decision: RouteDecision, confidence: float | None) -> bool:
        """Delegate to the escalation policy, after checking there is anywhere to go.

        Asking the policy first would spend a slot in the rate window on an escalation
        that cannot happen, which would throttle the escalations that can.
        """
        if self._registry.next_tier_up(decision.model) is None:
            return False
        return await self._escalation.should_escalate(confidence)

    def escalate(self, decision: RouteDecision) -> RouteDecision:
        """Return a new decision one tier up, preserving the original signals."""
        stronger = self._registry.next_tier_up(decision.model)
        if stronger is None:
            raise RoutingError(
                "cannot escalate: already at the strongest available tier",
                model=decision.model.id,
                tier=str(decision.model.tier),
            )
        escalated = RouteDecision(
            model=stronger,
            reason=RouteReason.ESCALATED,
            signals=decision.signals,
            guards_applied=decision.guards_applied,
            escalated_from=decision.model,
            baseline_model=decision.baseline_model or self._registry.baseline(),
        )
        _log.info(
            "routing.escalated",
            model=stronger.id,
            tier=str(stronger.tier),
            escalated_from=decision.model.id,
            score=decision.signals.score,
            reason=RouteReason.ESCALATED.value,
            escalation_rate=round(self._escalation.current_rate, 4),
        )
        return escalated

    # --------------------------------------------------------------------- guards
    async def _apply_budget_guard(
        self, tenant_id: TenantId, tier: ModelTier, reason: RouteReason, guards: list[str]
    ) -> tuple[ModelTier, RouteReason]:
        if not self._settings.budget_guard_enabled:
            return tier, reason

        budget = await self._budget.budget_usd(tenant_id)
        if budget <= 0:
            # A non-positive budget means unmetered here. Whether such a tenant may be
            # served at all is an admission decision, and it belongs to the API layer.
            return tier, reason

        spent = await self._budget.spent_today_usd(tenant_id)
        if spent >= budget * self._hard_stop:
            raise BudgetExceededError(
                "daily budget exhausted beyond the hard-stop threshold",
                tenant_id=str(tenant_id),
                spent_usd=round(spent, 6),
                budget_usd=round(budget, 6),
                hard_stop_multiple=self._hard_stop,
            )
        if spent >= budget:
            guards.append("budget_guard")
            return ModelTier.SMALL, RouteReason.BUDGET_GUARD
        return tier, reason

    def _apply_latency_guard(
        self,
        tier: ModelTier,
        reason: RouteReason,
        recent_p95_ms: float | None,
        guards: list[str],
    ) -> tuple[ModelSpec, RouteReason]:
        chosen = self._registry.cheapest(tier)
        if (
            not self._settings.latency_guard_enabled
            or recent_p95_ms is None
            or recent_p95_ms <= self._settings.latency_guard_p95_ms
        ):
            return chosen, reason

        rank = _TIER_RANK[tier]
        if rank == 0:
            return chosen, reason

        # Exactly one tier down, never straight to the bottom. A large->small drop on a
        # hard query produces an answer weak enough to escalate, which lands back on the
        # large model having paid for both -- the guard would then cost latency AND money.
        faster = self._registry.cheapest(_TIER_ORDER[rank - 1])
        if faster.avg_latency_ms >= chosen.avg_latency_ms:
            # Lower tier is not actually faster (mis-specified catalogue). Changing the
            # model would trade quality away for nothing.
            return chosen, reason

        guards.append("latency_guard")
        return faster, RouteReason.LATENCY_GUARD

    # -------------------------------------------------------------------- helpers
    async def _neighborhood_difficulty(
        self, embedding: Vector | None, tenant_id: TenantId
    ) -> float | None:
        if not self._settings.neighborhood_enabled or not embedding:
            return None
        try:
            return await self._oracle.difficulty(
                embedding, tenant_id=tenant_id, k=self._settings.neighborhood_k
            )
        except SemcacheError as exc:
            # The learned signal is an optimization sitting on top of the vector index.
            # A sick index must degrade routing to text-only scoring, never fail a
            # request that the heuristic alone could have routed perfectly well.
            _log.warning("routing.oracle_unavailable", error=str(exc), code=exc.code)
            return None

    def _resolve_pin(self, model_id: str) -> ModelSpec:
        if not self._registry.has(model_id):
            raise RoutingError(
                f"unknown pinned model {model_id!r}",
                model=model_id,
                routable=[spec.id for spec in self._registry.routable()],
            )
        spec = self._registry.get(model_id)
        if spec not in self._registry.routable():
            # Present in the catalogue but not callable on the active provider -- the
            # baseline model is the usual case. Pinning it would send a model id the
            # provider has never heard of and fail far downstream.
            raise RoutingError(
                f"pinned model {model_id!r} is not routable on the active provider",
                model=model_id,
                active_provider=self._registry.active_provider,
                routable=[s.id for s in self._registry.routable()],
            )
        return spec

    def _tier_for(self, score: float) -> ModelTier:
        if score >= self._settings.large_min_score:
            return ModelTier.LARGE
        if score <= self._settings.small_max_score:
            return ModelTier.SMALL
        return ModelTier.MEDIUM

    def _reason_for(self, base_tier: ModelTier, final_tier: ModelTier) -> RouteReason:
        if base_tier is final_tier:
            return _COMPLEXITY_REASONS[final_tier]
        # History disagreed with the text. Say so explicitly: this is the signal
        # that is hardest to explain after the fact.
        return (
            RouteReason.NEIGHBORHOOD_DIFFICULT
            if _TIER_RANK[final_tier] > _TIER_RANK[base_tier]
            else RouteReason.NEIGHBORHOOD_EASY
        )

    def _finish(self, decision: RouteDecision, tenant_id: TenantId) -> RouteDecision:
        """Single logging choke point: exactly one INFO line per decision.

        Structured fields, never a formatted blob -- the dashboard aggregates on
        ``reason`` and ``tier``, and the query text is deliberately absent because it
        may contain customer PII.
        """
        signals = decision.signals
        _log.info(
            "routing.decision",
            tenant_id=str(tenant_id),
            model=decision.model.id,
            tier=str(decision.model.tier),
            reason=decision.reason.value,
            score=signals.score,
            question_type=signals.question_type.value,
            neighborhood_difficulty=signals.neighborhood_difficulty,
            guards=list(decision.guards_applied),
            baseline_model=decision.baseline_model.id if decision.baseline_model else None,
        )
        return decision
