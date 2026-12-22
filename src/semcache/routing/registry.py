"""Model catalogue loaded from ``config/pricing.yaml``.

Shared by routing (which model to call) and telemetry (what it cost), so it lives
in the foundation rather than inside either subsystem.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from semcache.errors import ConfigError
from semcache.routing.types import ModelSpec
from semcache.types import ModelTier

_TIER_ORDER: tuple[ModelTier, ...] = (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE)


class ModelRegistry:
    """Immutable catalogue of available models, scoped to one provider backend."""

    def __init__(
        self,
        specs: list[ModelSpec],
        *,
        baseline_model_id: str,
        active_provider: str | None = None,
    ) -> None:
        if not specs:
            raise ConfigError("model registry is empty")
        self._by_id: dict[str, ModelSpec] = {s.id: s for s in specs}
        if baseline_model_id not in self._by_id:
            raise ConfigError(
                f"baseline_model {baseline_model_id!r} is not in the catalogue",
                known=sorted(self._by_id),
            )
        self._baseline_id = baseline_model_id
        self._active_provider = active_provider

        # Routable models are the active provider's only. The baseline may be a model
        # from another provider (we still price against it) but must never be routed to.
        self._by_tier: dict[ModelTier, list[ModelSpec]] = {t: [] for t in _TIER_ORDER}
        for spec in specs:
            if spec.enabled and (active_provider is None or spec.provider == active_provider):
                self._by_tier[spec.tier].append(spec)
        for tier in _TIER_ORDER:
            self._by_tier[tier].sort(key=lambda s: s.output_cost_per_mtok)

    # ------------------------------------------------------------------ load
    @classmethod
    def from_yaml(cls, path: Path | str, *, provider: str | None = None) -> ModelRegistry:
        """Load the catalogue, optionally keeping only one provider's models.

        The baseline model is kept regardless of provider filtering: counterfactual
        accounting must stay comparable even when running against the mock backend.
        """
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"pricing file not found: {p}")
        try:
            raw: Any = yaml.safe_load(p.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"pricing file is not valid YAML: {p}", error=str(exc)) from exc

        if not isinstance(raw, dict) or "models" not in raw:
            raise ConfigError(f"pricing file must be a mapping with a 'models' key: {p}")

        baseline_id = str(raw.get("baseline_model", "")).strip()
        if not baseline_id:
            raise ConfigError(f"pricing file must declare 'baseline_model': {p}")

        specs: list[ModelSpec] = []
        for i, entry in enumerate(raw["models"]):
            if not isinstance(entry, dict):
                raise ConfigError(f"models[{i}] must be a mapping in {p}")
            try:
                spec = ModelSpec(
                    id=str(entry["id"]),
                    provider=str(entry["provider"]),
                    tier=ModelTier(str(entry["tier"])),
                    input_cost_per_mtok=float(entry["input_cost_per_mtok"]),
                    output_cost_per_mtok=float(entry["output_cost_per_mtok"]),
                    max_output_tokens=int(entry.get("max_output_tokens", 8192)),
                    context_window=int(entry.get("context_window", 1_000_000)),
                    avg_latency_ms=float(entry.get("avg_latency_ms", 1000.0)),
                    quality_score=float(entry.get("quality_score", 0.5)),
                    enabled=bool(entry.get("enabled", True)),
                )
            except (KeyError, ValueError) as exc:
                raise ConfigError(f"invalid model entry at models[{i}] in {p}: {exc}") from exc
            if provider is None or spec.provider == provider or spec.id == baseline_id:
                specs.append(spec)

        return cls(specs, baseline_model_id=baseline_id, active_provider=provider)

    # ----------------------------------------------------------------- query
    def get(self, model_id: str) -> ModelSpec:
        try:
            return self._by_id[model_id]
        except KeyError:
            raise ConfigError(f"unknown model {model_id!r}", known=sorted(self._by_id)) from None

    def has(self, model_id: str) -> bool:
        return model_id in self._by_id

    def by_tier(self, tier: ModelTier) -> list[ModelSpec]:
        """Routable models in a tier, cheapest first. Excludes other providers'."""
        return list(self._by_tier[tier])

    def cheapest(self, tier: ModelTier) -> ModelSpec:
        """Cheapest enabled model in a tier, falling back up then down if empty."""
        if candidates := self._by_tier[tier]:
            return candidates[0]
        idx = _TIER_ORDER.index(tier)
        for other in [*_TIER_ORDER[idx + 1 :], *reversed(_TIER_ORDER[:idx])]:
            if candidates := self._by_tier[other]:
                return candidates[0]
        raise ConfigError(
            f"no enabled model available for tier {tier}",
            active_provider=self._active_provider,
        )

    def next_tier_up(self, spec: ModelSpec) -> ModelSpec | None:
        """The model to escalate to, or ``None`` if already at the top."""
        idx = _TIER_ORDER.index(spec.tier)
        for tier in _TIER_ORDER[idx + 1 :]:
            if candidates := self._by_tier[tier]:
                return candidates[0]
        return None

    def baseline(self) -> ModelSpec:
        """The model the naive policy would have used for every request."""
        return self._by_id[self._baseline_id]

    def all(self) -> list[ModelSpec]:
        return list(self._by_id.values())

    def __len__(self) -> int:
        return len(self._by_id)

    @property
    def active_provider(self) -> str | None:
        return self._active_provider

    def routable(self) -> list[ModelSpec]:
        """Every model the router may actually select."""
        return [s for tier in _TIER_ORDER for s in self._by_tier[tier]]

    def __repr__(self) -> str:
        return (
            f"ModelRegistry(models={len(self._by_id)}, routable={len(self.routable())}, "
            f"baseline={self._baseline_id!r}, provider={self._active_provider!r})"
        )
