"""Classifier tests.

The two corpus tests below are the ones that prove routing works at all: if easy
factoids do not land under ``small_max_score`` and hard analytical questions do not
land over ``large_min_score``, the gateway is not saving money -- it is just adding a
hop. Everything else in this file exists to keep those two honest.
"""

from __future__ import annotations

import pytest

from semcache.config import RoutingSettings
from semcache.routing.classifier import (
    ClassifierWeights,
    HeuristicComplexityClassifier,
    blend_neighborhood,
    classify_question_type,
)
from semcache.types import QuestionType

# Realistic support-desk / RAG traffic: one lookup, one correct answer.
EASY_QUERIES = [
    "What is the capital of France?",
    "Who is the CEO of Microsoft?",
    "When did World War II end?",
    "Define idempotency.",
    "What is the default port for PostgreSQL?",
    "How many bytes are in a kilobyte?",
    "List the HTTP methods supported by REST.",
    "Where is the Eiffel Tower located?",
    "What year did Python 3.0 release?",
    "What does the acronym SLA stand for?",
    "Who wrote the book Dune?",
    "What is the boiling point of water in Celsius?",
    "When is the next leap year?",
    "What is the maximum length of a URL?",
]

# Genuinely multi-step: no amount of retrieval makes these a lookup.
HARD_QUERIES = [
    "Compare and contrast the trade-offs between optimistic and pessimistic concurrency "
    "control in distributed databases, and explain why one would be preferred under high "
    "write contention.",
    "Analyze the second-order implications of raising interest rates on commercial real "
    "estate lending, and evaluate which sectors are most exposed.",
    "Derive the time complexity of this algorithm step by step and prove that the bound is tight.",
    "Design a multi-region architecture for our payments service. How should we handle "
    "data residency? What are the failure modes during a region outage?",
    "What are the pros and cons of microservices versus a monolith for a team of five "
    "engineers, and what would you recommend?",
    "Evaluate whether we should migrate from Postgres to a distributed SQL engine, "
    "weighing the operational burden against the scaling headroom we actually need.",
    "Why did our p99 latency regress after the cache rollout, and what is the root cause "
    "given that the hit rate went up?",
    "Critique this retrieval strategy and justify a better chunking approach for long "
    "legal contracts.",
    "Explain the trade-offs between LoRA and full fine-tuning, analyze when each is "
    "justified, and derive the memory requirements for a 7B model.",
    "Assess the architectural implications of moving authentication into a sidecar, and "
    "compare that against an in-process library.",
]


@pytest.fixture
def classifier() -> HeuristicComplexityClassifier:
    return HeuristicComplexityClassifier()


@pytest.fixture
def routing() -> RoutingSettings:
    return RoutingSettings()


# ------------------------------------------------------------------ corpus tests
@pytest.mark.parametrize("query", EASY_QUERIES)
async def test_easy_queries_route_small(
    classifier: HeuristicComplexityClassifier, routing: RoutingSettings, query: str
) -> None:
    signals = await classifier.score(query)
    assert signals.score <= routing.small_max_score, (
        f"{query!r} scored {signals.score} and would be routed above the small tier"
    )


@pytest.mark.parametrize("query", HARD_QUERIES)
async def test_hard_queries_route_large(
    classifier: HeuristicComplexityClassifier, routing: RoutingSettings, query: str
) -> None:
    signals = await classifier.score(query)
    assert signals.score >= routing.large_min_score, (
        f"{query!r} scored {signals.score} and would be routed below the large tier"
    )


async def test_corpora_are_separated_by_a_wide_margin(
    classifier: HeuristicComplexityClassifier,
) -> None:
    """A margin, not just a crossing: scores that sit on the threshold flap between
    tiers on trivial wording changes, which looks like a routing bug in production."""
    easy = [(await classifier.score(q)).score for q in EASY_QUERIES]
    hard = [(await classifier.score(q)).score for q in HARD_QUERIES]
    assert min(hard) - max(easy) > 0.40


# ---------------------------------------------------------------- question types
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What is the capital of France?", QuestionType.FACTOID),
        ("Define idempotency.", QuestionType.FACTOID),
        ("How many retries does the client make?", QuestionType.FACTOID),
        ("Why does the cache miss on paraphrased questions?", QuestionType.EXPLANATORY),
        ("How does TCP congestion control work?", QuestionType.EXPLANATORY),
        ("Compare Redis and Memcached for this workload.", QuestionType.REASONING),
        ("Evaluate the trade-offs of sharding by tenant.", QuestionType.REASONING),
        ("Summarize this quarterly report.", QuestionType.SUMMARIZATION),
        ("Write a function that parses an ISO date string.", QuestionType.CODE),
        ("Hello there", QuestionType.CONVERSATIONAL),
        ("Blue whale migration patterns", QuestionType.UNKNOWN),
    ],
)
def test_question_type_rules_are_ordered(query: str, expected: QuestionType) -> None:
    assert classify_question_type(query) is expected


async def test_question_type_is_exposed_on_signals(
    classifier: HeuristicComplexityClassifier,
) -> None:
    signals = await classifier.score("Compare Postgres and MySQL for OLTP.")
    assert signals.question_type is QuestionType.REASONING


# -------------------------------------------------------------- explainability
async def test_components_sum_to_the_score(classifier: HeuristicComplexityClassifier) -> None:
    signals = await classifier.score(
        "Compare the two designs and explain the trade-offs.", context="x" * 1200
    )
    assert signals.components
    assert sum(signals.components.values()) == pytest.approx(signals.score, abs=1e-4)


async def test_every_feature_is_reported(classifier: HeuristicComplexityClassifier) -> None:
    signals = await classifier.score("Why is this slow?")
    assert set(signals.components) == {
        "length",
        "reasoning_markers",
        "question_type",
        "entity_density",
        "multi_part",
        "context_size",
    }


async def test_markers_are_named_not_counted(classifier: HeuristicComplexityClassifier) -> None:
    signals = await classifier.score("Compare these and evaluate the trade-offs.")
    assert {"compare", "evaluate", "trade_off"} <= set(signals.reasoning_markers)


# --------------------------------------------------------------------- features
async def test_length_saturates(classifier: HeuristicComplexityClassifier) -> None:
    """A 500-word question is not ten times harder than a 50-word one."""
    short = await classifier.score(" ".join(["word"] * 50))
    long = await classifier.score(" ".join(["word"] * 500))
    assert long.components["length"] < 2.0 * short.components["length"]


async def test_multi_part_questions_raise_the_score(
    classifier: HeuristicComplexityClassifier,
) -> None:
    single = await classifier.score("How does the retry policy work?")
    multi = await classifier.score(
        "How does the retry policy work? What happens on a timeout? "
        "When is the circuit breaker opened?"
    )
    assert multi.components["multi_part"] > single.components["multi_part"]
    assert multi.score > single.score


async def test_enumerated_sub_questions_count_as_multi_part(
    classifier: HeuristicComplexityClassifier,
) -> None:
    signals = await classifier.score("Cover the following.\n1. setup\n2. rollout\n3. rollback")
    assert signals.components["multi_part"] > 0


async def test_retrieved_context_raises_the_score(
    classifier: HeuristicComplexityClassifier,
) -> None:
    without = await classifier.score("Summarize the findings.")
    with_ctx = await classifier.score("Summarize the findings.", context="lorem ipsum " * 2_000)
    assert with_ctx.score > without.score
    assert with_ctx.context_tokens > 0


async def test_entities_and_numbers_are_counted(
    classifier: HeuristicComplexityClassifier,
) -> None:
    signals = await classifier.score("Did Acme report 42 incidents in 2024?")
    assert signals.entity_count >= 3


async def test_sentence_initial_capitals_are_not_entities(
    classifier: HeuristicComplexityClassifier,
) -> None:
    signals = await classifier.score("Define idempotency.")
    assert signals.entity_count == 0


# ------------------------------------------------------------------- blending
async def test_neighborhood_blend_raises_an_easy_score(
    classifier: HeuristicComplexityClassifier,
) -> None:
    plain = await classifier.score("What is the capital of France?")
    blended = await classifier.score("What is the capital of France?", neighborhood_difficulty=1.0)
    assert blended.score > plain.score
    assert blended.neighborhood_difficulty == 1.0
    assert blended.components["neighborhood"] > 0


async def test_neighborhood_blend_lowers_a_hard_score(
    classifier: HeuristicComplexityClassifier,
) -> None:
    plain = await classifier.score(HARD_QUERIES[0])
    blended = await classifier.score(HARD_QUERIES[0], neighborhood_difficulty=0.0)
    assert blended.score < plain.score
    assert blended.components["neighborhood"] < 0


async def test_no_history_leaves_the_score_untouched(
    classifier: HeuristicComplexityClassifier,
) -> None:
    """``None`` means "no evidence", which must never be read as "easy"."""
    plain = await classifier.score("What is the capital of France?")
    blended = await classifier.score("What is the capital of France?", neighborhood_difficulty=None)
    assert blended.score == plain.score
    assert blended.neighborhood_difficulty is None
    assert "neighborhood" not in blended.components


async def test_blend_clamps_out_of_range_difficulty(
    classifier: HeuristicComplexityClassifier,
) -> None:
    signals = await classifier.score("What is the capital of France?")
    assert blend_neighborhood(signals, 7.0, 0.25).neighborhood_difficulty == 1.0
    assert blend_neighborhood(signals, -3.0, 0.25).neighborhood_difficulty == 0.0


# --------------------------------------------------------------------- weights
async def test_weights_are_tunable_without_touching_logic() -> None:
    loud = HeuristicComplexityClassifier(
        ClassifierWeights(length=0.15, reasoning_markers=2.0, question_type=0.40)
    )
    quiet = HeuristicComplexityClassifier(
        ClassifierWeights(length=0.15, reasoning_markers=0.01, question_type=0.40)
    )
    query = "Compare these two designs."
    assert (await loud.score(query)).score > (await quiet.score(query)).score


def test_degenerate_weights_are_rejected() -> None:
    with pytest.raises(ValueError, match="core weight"):
        ClassifierWeights(length=0.0, reasoning_markers=0.0, question_type=0.0, entity_density=0.0)
    with pytest.raises(ValueError, match="marker_saturation"):
        ClassifierWeights(marker_saturation=0)


async def test_score_is_bounded(classifier: HeuristicComplexityClassifier) -> None:
    extreme = await classifier.score(
        " ".join(HARD_QUERIES) + " ?" * 20, context="context " * 10_000
    )
    assert 0.0 <= extreme.score <= 1.0
    empty = await classifier.score("")
    assert 0.0 <= empty.score <= 1.0
