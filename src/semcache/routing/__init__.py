"""Cost-aware model routing.

Public surface of the subsystem: everything the API and pipeline layers need, so
callers import from ``semcache.routing`` rather than reaching into modules.
"""

from __future__ import annotations

from semcache.routing.classifier import (
    ClassifierWeights,
    HeuristicComplexityClassifier,
    blend_neighborhood,
    classify_question_type,
)
from semcache.routing.difficulty import (
    DEFAULT_TIER_DIFFICULTY,
    NeighborhoodDifficultyOracle,
    NeighborSearch,
    NullDifficultyOracle,
)
from semcache.routing.escalation import EscalationPolicy, InMemoryBudgetTracker
from semcache.routing.registry import ModelRegistry
from semcache.routing.router import DEFAULT_BUDGET_HARD_STOP_MULTIPLE, CostAwareRouter
from semcache.routing.types import (
    BudgetTracker,
    ComplexityClassifier,
    ComplexitySignals,
    DifficultyOracle,
    ModelSpec,
    RouteDecision,
    Router,
)

__all__ = [
    "DEFAULT_BUDGET_HARD_STOP_MULTIPLE",
    "DEFAULT_TIER_DIFFICULTY",
    "BudgetTracker",
    "ClassifierWeights",
    "ComplexityClassifier",
    "ComplexitySignals",
    "CostAwareRouter",
    "DifficultyOracle",
    "EscalationPolicy",
    "HeuristicComplexityClassifier",
    "InMemoryBudgetTracker",
    "ModelRegistry",
    "ModelSpec",
    "NeighborSearch",
    "NeighborhoodDifficultyOracle",
    "NullDifficultyOracle",
    "RouteDecision",
    "Router",
    "blend_neighborhood",
    "classify_question_type",
]
