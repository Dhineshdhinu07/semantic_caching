"""Adversarial evidence that the semantic cache will not serve the wrong answer.

This file is the project's safety argument. The first table holds *near-miss* pairs:
questions a good embedding model places within a whisker of each other and whose
correct answers differ. Every one of them MUST be rejected. The second table holds
genuine paraphrases that MUST be served, because a gate that rejects everything is
not a gate, it is an outage.

If a change makes the cache cheaper by letting any pair in the first table through,
that change is a regression no matter what the hit-rate dashboard says.
"""

from __future__ import annotations

import pytest

from semcache.cache.base import CacheEntry
from semcache.cache.verify import (
    SemanticVerifier,
    extract_entities,
    extract_numbers,
    extract_relations,
    extract_temporal,
    has_negation,
    jaccard,
)
from semcache.config import CacheSettings
from semcache.types import ModelTier, TenantId, Usage

# --------------------------------------------------------------------------
# Near misses: high cosine similarity, different correct answers.
# --------------------------------------------------------------------------
NEAR_MISSES: list[tuple[str, str, str]] = [
    (
        "amount",
        "What is the refund policy for orders over $500?",
        "What is the refund policy for orders over $50?",
    ),
    (
        "direction",
        "What is the refund policy for orders over $500?",
        "What is the refund policy for orders under $500?",
    ),
    (
        "negation",
        "Is SSO supported on the Starter plan?",
        "Is SSO not supported on the Starter plan?",
    ),
    ("year", "What were the revenues in 2024?", "What were the revenues in 2025?"),
    (
        "plan-entity",
        "How do I cancel my Pro subscription?",
        "How do I cancel my Enterprise subscription?",
    ),
    (
        "country-entity",
        "How much does shipping to Canada cost?",
        "How much does shipping to Australia cost?",
    ),
    (
        "inclusive-bound",
        "Do we discount orders above 100 units?",
        "Do we discount orders of at least 100 units?",
    ),
    (
        "before-after",
        "Which deployments happened before March?",
        "Which deployments happened after March?",
    ),
    (
        "tier-entity",
        "What is the rate limit for the Basic tier?",
        "What is the rate limit for the Premium tier?",
    ),
    (
        "status-code",
        "Does the API return 429 when throttled?",
        "Does the API return 503 when throttled?",
    ),
    ("sla-year", "What was the SLA uptime in 2023?", "What was the SLA uptime in 2024?"),
    (
        "seat-threshold",
        "Is there a discount for teams of 10 or more?",
        "Is there a discount for teams of 50 or more?",
    ),
    (
        "without",
        "Can I export my data without an API key?",
        "Can I export my data with an API key?",
    ),
    ("quarter", "Show me the revenue report for Q1.", "Show me the revenue report for Q3."),
    (
        "currency",
        "What is the transaction fee in USD?",
        "What is the transaction fee in EUR?",
    ),
    (
        "magnitude",
        "Is the latency budget 200 ms per call?",
        "Is the latency budget 2000 ms per call?",
    ),
    (
        "regulation",
        "Is GDPR compliance included in the plan?",
        "Is HIPAA compliance included in the plan?",
    ),
    (
        "size-limit",
        "What is the maximum upload size, 10 MB?",
        "What is the maximum upload size, 100 MB?",
    ),
    (
        "time-direction",
        "Can I schedule a meeting after 5 pm?",
        "Can I schedule a meeting before 5 pm?",
    ),
    (
        "written-number",
        "Does the team plan include twenty seats?",
        "Does the team plan include thirty seats?",
    ),
]

# --------------------------------------------------------------------------
# Genuine paraphrases: same question, different words. These must be served.
# --------------------------------------------------------------------------
PARAPHRASES: list[tuple[str, str, str]] = [
    ("reset-password", "How do I reset my password?", "What is the process to reset my password?"),
    (
        "reordered",
        "What is the refund policy for orders over $500?",
        "For orders over $500, what is the refund policy?",
    ),
    ("export", "Can I export my data?", "Is it possible to export my data?"),
    (
        "rate-limit",
        "What is the rate limit for the Basic tier?",
        "How many requests per minute does the Basic tier allow?",
    ),
    ("sso", "Does the Pro plan include SSO?", "Is SSO part of the Pro plan?"),
    (
        "shipping",
        "How much does shipping to Canada cost?",
        "What is the shipping cost to Canada?",
    ),
    ("revenue", "What were the revenues in 2024?", "Show me the revenue figures for 2024."),
    (
        "upload",
        "What is the maximum upload size?",
        "What's the largest file size I can upload?",
    ),
    ("gdpr", "Is GDPR compliance included?", "Does the product include GDPR compliance?"),
    (
        "cancel",
        "How do I cancel my Pro subscription?",
        "What are the steps to cancel a Pro subscription?",
    ),
    (
        "spelled-number",
        "What is the fee for orders over fifty dollars?",
        "What is the fee for orders over $50?",
    ),
    (
        "bound-synonym",
        "Is there a discount for teams of no more than 10?",
        "Is there a discount for teams of at most 10?",
    ),
]


def cached(query: str) -> CacheEntry:
    """A stored entry whose only interesting property is the question it answered."""
    return CacheEntry(
        key="k",
        tenant_id=TenantId("t_a"),
        query=query,
        normalized_query=query.lower(),
        answer="the cached answer",
        model="mock-large",
        tier=ModelTier.LARGE,
        usage=Usage(input_tokens=20, output_tokens=60),
        cost_usd=0.002,
    )


@pytest.fixture
def verifier() -> SemanticVerifier:
    return SemanticVerifier(CacheSettings())


# ------------------------------------------------------------------ the gate
@pytest.mark.parametrize(
    ("asked", "stored"),
    [pytest.param(a, s, id=name) for name, a, s in NEAR_MISSES],
)
async def test_near_miss_is_rejected(verifier: SemanticVerifier, asked: str, stored: str) -> None:
    result = await verifier.verify(asked, cached(stored), similarity=0.96)

    assert not result.passed, f"false hit: {asked!r} served the answer to {stored!r}"
    assert result.reason, "a rejection must explain itself"
    assert any(passed is False for passed in result.checks.values())


@pytest.mark.parametrize(
    ("asked", "stored"),
    [pytest.param(a, s, id=name) for name, a, s in PARAPHRASES],
)
async def test_paraphrase_is_served(verifier: SemanticVerifier, asked: str, stored: str) -> None:
    result = await verifier.verify(asked, cached(stored), similarity=0.96)

    assert result.passed, f"false reject: {asked!r} vs {stored!r} -> {result.reason}"
    assert result.reason is None
    assert all(result.checks.values())


async def test_rejection_names_the_failing_dimension(verifier: SemanticVerifier) -> None:
    result = await verifier.verify(
        "What is the refund policy for orders over $500?",
        cached("What is the refund policy for orders over $50?"),
        similarity=0.941,
    )

    assert result.checks["numbers"] is False
    assert "numeric mismatch" in (result.reason or "")
    assert "0.941" in (result.reason or "")


async def test_identical_queries_pass_every_check(verifier: SemanticVerifier) -> None:
    query = "Is GDPR compliance included in the Pro plan for orders over $500 in 2024?"

    result = await verifier.verify(query, cached(query), similarity=1.0)

    assert result.passed
    assert set(result.checks) == {
        "numbers",
        "comparatives",
        "entities",
        "negation",
        "interrogative",
        "qualifiers",
        "temporal",
    }


# ------------------------------------------------------------------- toggles
async def test_disabled_check_is_not_reported_and_not_enforced() -> None:
    verifier = SemanticVerifier(CacheSettings(verify_numbers=False))

    result = await verifier.verify(
        "What is the refund policy for orders over $500?",
        cached("What is the refund policy for orders over $50?"),
        similarity=0.95,
    )

    assert "numbers" not in result.checks
    assert result.passed


async def test_comparative_check_can_be_disabled_independently() -> None:
    verifier = SemanticVerifier(CacheSettings(), verify_comparatives=False)

    result = await verifier.verify(
        "Do we ship to addresses above the Arctic Circle?",
        cached("Do we ship to addresses below the Arctic Circle?"),
        similarity=0.95,
    )

    assert "comparatives" not in result.checks
    assert result.passed


async def test_temporal_check_can_be_disabled_independently() -> None:
    asked = "Which releases shipped in 2024?"
    stored = "Which releases shipped in 2025?"
    # The year is also a number, so the numeric guard is turned off to isolate the
    # dimension under test.
    enforcing = SemanticVerifier(CacheSettings(verify_numbers=False))
    relaxed = SemanticVerifier(CacheSettings(verify_numbers=False), verify_temporal=False)

    assert not (await enforcing.verify(asked, cached(stored), 0.95)).passed

    result = await relaxed.verify(asked, cached(stored), 0.95)
    assert "temporal" not in result.checks
    assert result.passed


async def test_entity_overlap_threshold_is_honoured() -> None:
    asked = "Does Acme support Okta and Duo?"
    stored = "Does Acme support Okta?"

    strict = SemanticVerifier(CacheSettings(min_entity_overlap=0.9))
    lenient = SemanticVerifier(CacheSettings(min_entity_overlap=0.6))

    assert not (await strict.verify(asked, cached(stored), 0.95)).passed
    assert (await lenient.verify(asked, cached(stored), 0.95)).passed


async def test_negation_check_can_be_disabled(verifier: SemanticVerifier) -> None:
    relaxed = SemanticVerifier(CacheSettings(verify_negation=False))
    asked = "Is the webhook retried on failure?"
    stored = "Is the webhook not retried on failure?"

    assert not (await verifier.verify(asked, cached(stored), 0.95)).passed
    assert (await relaxed.verify(asked, cached(stored), 0.95)).passed


# -------------------------------------------------------------- extraction
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("orders over $500", ["500"]),
        ("a budget of 1,250.50 dollars", ["1250.5"]),
        ("between 10 and 20 seats", ["10", "20"]),
        ("50% of 50% is 25%", ["50", "50", "25"]),
        ("twenty seats", ["20"]),
        ("a hundred users", ["100"]),
        ("500 and 500.0 are the same number", ["500", "500"]),
        ("model all-MiniLM-L6-v2 has no quantity", []),
    ],
)
def test_number_extraction(text: str, expected: list[str]) -> None:
    assert sorted(extract_numbers(text).elements()) == sorted(expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("orders over $500", {"gt"}),
        ("orders under $500", {"lt"}),
        ("at least 10 seats", {"gte"}),
        ("no more than 10 seats", {"lte"}),
        ("deployed before March", {"before"}),
        ("deployed after March", {"after"}),
        ("a plain question", set()),
    ],
)
def test_relation_extraction(text: str, expected: set[str]) -> None:
    assert extract_relations(text) == expected


@pytest.mark.parametrize(
    ("text", "negated"),
    [
        ("Is SSO supported?", False),
        ("Is SSO not supported?", True),
        ("It isn't supported", True),
        ("Export without an API key", True),
        ("Teams of no more than 10", False),  # a bound, not a denial
        ("There is never a fee", True),
    ],
)
def test_negation_detection(text: str, negated: bool) -> None:
    assert has_negation(text) is negated


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What is the Pro plan?", {"pro"}),
        ("Does GDPR apply?", {"gdpr"}),
        ("GDPR applies here", {"gdpr"}),  # all-caps survives sentence-initial position
        ('Find the "annual report" please', {"annual report"}),
        ("How do I reset my password?", set()),
        ("Can I upgrade to Pro?", {"pro"}),  # the bare "I" is not an entity
    ],
)
def test_entity_extraction(text: str, expected: set[str]) -> None:
    assert extract_entities(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("revenue in 2024", {"2024"}),
        ("the Q3 report", {"q3"}),
        ("shipped in March", {"march"}),
        ("shipped in Mar 2024", {"march", "2024"}),
        ("released in May", {"may"}),
        ("this may fail", set()),  # lowercase "may" is a modal verb, not a month
        ("no date here", set()),
    ],
)
def test_temporal_extraction(text: str, expected: set[str]) -> None:
    assert extract_temporal(text) == expected


def test_jaccard_treats_two_empty_sets_as_a_match() -> None:
    assert jaccard(frozenset(), frozenset()) == 1.0
    assert jaccard(frozenset({"a"}), frozenset()) == 0.0
    assert jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == pytest.approx(1 / 3)
