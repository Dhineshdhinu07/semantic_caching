"""Tests for the shared foundation: config, keys, registry."""

from __future__ import annotations

from pathlib import Path

import pytest

from semcache.cache.base import exact_key, normalize_query
from semcache.config import (
    AppSettings,
    CacheSettings,
    EmbeddingSettings,
    Environment,
    SecuritySettings,
    Settings,
)
from semcache.errors import ConfigError, SemcacheError
from semcache.routing.registry import ModelRegistry
from semcache.types import ModelTier, TenantId, Usage

PRICING = Path(__file__).resolve().parents[2] / "config" / "pricing.yaml"


class TestNormalization:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("  What is RAG?  ", "what is rag"),
            ("What   is\tRAG???", "what is rag"),
            ("WHAT IS RAG.", "what is rag"),
            ("What is RAG", "what is rag"),
        ],
    )
    def test_equivalent_forms_collapse(self, raw: str, expected: str) -> None:
        assert normalize_query(raw) == expected

    def test_meaning_is_preserved(self) -> None:
        # Normalization must not merge questions that differ in meaning.
        assert normalize_query("orders over $500") != normalize_query("orders over $50")
        assert normalize_query("is it supported") != normalize_query("is it not supported")


class TestExactKey:
    def test_is_stable(self, tenant: TenantId) -> None:
        a = exact_key(tenant, "what is rag", corpus_version="v1", prompt_version="v1")
        b = exact_key(tenant, "what is rag", corpus_version="v1", prompt_version="v1")
        assert a == b

    def test_is_tenant_scoped(self) -> None:
        a = exact_key(TenantId("t_a"), "q", corpus_version="v1", prompt_version="v1")
        b = exact_key(TenantId("t_b"), "q", corpus_version="v1", prompt_version="v1")
        assert a != b

    def test_corpus_bump_invalidates(self, tenant: TenantId) -> None:
        a = exact_key(tenant, "q", corpus_version="v1", prompt_version="v1")
        b = exact_key(tenant, "q", corpus_version="v2", prompt_version="v1")
        assert a != b


class TestSettings:
    def test_defaults_are_usable(self, settings: Settings) -> None:
        assert settings.app.env is Environment.TEST
        assert settings.cache.similarity_threshold == pytest.approx(0.92)

    def test_prod_rejects_dev_key(self) -> None:
        with pytest.raises(ValueError, match="dev_api_key"):
            Settings(
                app=AppSettings(env=Environment.PROD),
                security=SecuritySettings(dev_api_key="bootstrap"),  # type: ignore[arg-type]
            )

    def test_prod_rejects_debug(self) -> None:
        with pytest.raises(ValueError, match="debug"):
            Settings(app=AppSettings(env=Environment.PROD, debug=True))

    def test_env_overrides_nested(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SEMCACHE_CACHE__SIMILARITY_THRESHOLD", "0.85")
        assert Settings().cache.similarity_threshold == pytest.approx(0.85)


class TestModelRegistry:
    def test_loads_catalogue(self) -> None:
        reg = ModelRegistry.from_yaml(PRICING)
        assert len(reg) >= 6
        assert reg.baseline().id == "gemini-2.5-pro"

    def test_provider_filter_keeps_baseline(self) -> None:
        reg = ModelRegistry.from_yaml(PRICING, provider="mock")
        ids = {s.id for s in reg.all()}
        assert "mock-small" in ids
        assert "gemini-2.5-flash" not in ids
        assert reg.baseline().id == "gemini-2.5-pro"  # kept for counterfactual accounting
        # ...but another provider's model must never be routable
        assert all(s.provider == "mock" for s in reg.routable())

    def test_cheapest_per_tier(self) -> None:
        reg = ModelRegistry.from_yaml(PRICING, provider="mock")
        assert reg.cheapest(ModelTier.SMALL).id == "mock-small"
        assert reg.cheapest(ModelTier.LARGE).id == "mock-large"

    def test_escalation_path(self) -> None:
        reg = ModelRegistry.from_yaml(PRICING, provider="mock")
        small = reg.cheapest(ModelTier.SMALL)
        medium = reg.next_tier_up(small)
        assert medium is not None and medium.tier is ModelTier.MEDIUM
        large = reg.next_tier_up(medium)
        assert large is not None and large.tier is ModelTier.LARGE
        assert reg.next_tier_up(large) is None

    def test_unknown_model_raises(self) -> None:
        reg = ModelRegistry.from_yaml(PRICING)
        with pytest.raises(ConfigError):
            reg.get("gpt-nope")

    def test_missing_file_raises(self) -> None:
        with pytest.raises(ConfigError):
            ModelRegistry.from_yaml(Path("/nonexistent/pricing.yaml"))

    def test_cost_math(self) -> None:
        reg = ModelRegistry.from_yaml(PRICING)
        spec = reg.get("gemini-2.5-flash-lite")
        # 1M in @ $0.10 + 1M out @ $0.40 = $0.50
        assert spec.cost_for(Usage(1_000_000, 1_000_000)) == pytest.approx(0.50)
        assert spec.cost_for(Usage(0, 0)) == 0.0


class TestThresholdCalibration:
    """A similarity threshold belongs to an embedding space, not to the cache.

    Regression guard: with the hash backend, paraphrases top out around 0.75 cosine.
    Leaving the sentence-transformers default of 0.92 in place made the semantic tier
    silently never hit — in the keyless demo and in every unit test.
    """

    def test_hash_backend_gets_a_reachable_threshold(self) -> None:
        s = Settings(embedding=EmbeddingSettings(backend="hash")).calibrated()
        assert s.cache.similarity_threshold == pytest.approx(0.70)

    def test_sentence_transformers_keeps_the_strict_default(self) -> None:
        s = Settings(embedding=EmbeddingSettings(backend="sentence_transformers")).calibrated()
        assert s.cache.similarity_threshold == pytest.approx(0.92)

    def test_explicit_value_always_wins(self) -> None:
        s = Settings(
            embedding=EmbeddingSettings(backend="hash"),
            cache=CacheSettings(similarity_threshold=0.99),
        ).calibrated()
        assert s.cache.similarity_threshold == pytest.approx(0.99)

    def test_explicit_value_from_env_also_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SEMCACHE_EMBEDDING__BACKEND", "hash")
        monkeypatch.setenv("SEMCACHE_CACHE__SIMILARITY_THRESHOLD", "0.88")
        assert Settings().calibrated().cache.similarity_threshold == pytest.approx(0.88)

    def test_opt_out_disables_calibration(self) -> None:
        s = Settings(
            embedding=EmbeddingSettings(backend="hash"),
            cache=CacheSettings(auto_calibrate_threshold=False),
        ).calibrated()
        assert s.cache.similarity_threshold == pytest.approx(0.92)

    def test_calibration_does_not_mutate_the_original(self) -> None:
        original = Settings(embedding=EmbeddingSettings(backend="hash"))
        calibrated = original.calibrated()
        assert original.cache.similarity_threshold == pytest.approx(0.92)
        assert calibrated is not original


class TestErrors:
    def test_carries_code_and_details(self) -> None:
        err = SemcacheError("boom", tenant="t1")
        assert err.to_dict() == {
            "code": "internal_error",
            "message": "boom",
            "details": {"tenant": "t1"},
        }
