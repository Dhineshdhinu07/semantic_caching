"""Admission rules: what gets written, and for how long."""

from __future__ import annotations

import pytest

from semcache.cache.policy import DEFAULT_VOLATILE_TTL_S, DefaultAdmissionPolicy
from semcache.config import CacheSettings
from semcache.types import TenantId

TENANT = TenantId("t_a")
GOOD_QUERY = "What is the refund policy for enterprise orders?"
GOOD_ANSWER = "Refunds are issued within 30 days of purchase."


@pytest.fixture
def policy() -> DefaultAdmissionPolicy:
    return DefaultAdmissionPolicy(CacheSettings())


def test_ordinary_answer_is_admitted(policy: DefaultAdmissionPolicy) -> None:
    allowed, reason = policy.should_store(
        query=GOOD_QUERY, answer=GOOD_ANSWER, tenant_id=TENANT, had_error=False
    )

    assert allowed
    assert reason is None


def test_error_answers_are_refused_by_default(policy: DefaultAdmissionPolicy) -> None:
    allowed, reason = policy.should_store(
        query=GOOD_QUERY, answer="upstream timed out", tenant_id=TENANT, had_error=True
    )

    assert not allowed
    assert reason is not None
    assert "error responses" in reason


def test_error_answers_are_admitted_when_explicitly_enabled() -> None:
    policy = DefaultAdmissionPolicy(CacheSettings(cache_errors=True))

    allowed, _ = policy.should_store(
        query=GOOD_QUERY, answer="upstream timed out", tenant_id=TENANT, had_error=True
    )

    assert allowed


@pytest.mark.parametrize("answer", ["", "   ", "\n\t "])
def test_empty_answers_are_refused(policy: DefaultAdmissionPolicy, answer: str) -> None:
    allowed, reason = policy.should_store(
        query=GOOD_QUERY, answer=answer, tenant_id=TENANT, had_error=False
    )

    assert not allowed
    assert reason == "empty answer"


def test_short_queries_are_refused(policy: DefaultAdmissionPolicy) -> None:
    allowed, reason = policy.should_store(
        query="hi?", answer=GOOD_ANSWER, tenant_id=TENANT, had_error=False
    )

    assert not allowed
    assert reason is not None
    assert "min_query_chars" in reason


def test_query_length_boundary_is_inclusive() -> None:
    policy = DefaultAdmissionPolicy(CacheSettings(min_query_chars=10))

    at_limit, _ = policy.should_store(
        query="a" * 10, answer=GOOD_ANSWER, tenant_id=TENANT, had_error=False
    )
    below_limit, _ = policy.should_store(
        query="a" * 9, answer=GOOD_ANSWER, tenant_id=TENANT, had_error=False
    )

    assert at_limit
    assert not below_limit


def test_oversized_queries_are_refused() -> None:
    policy = DefaultAdmissionPolicy(CacheSettings(max_query_chars=50))

    allowed, reason = policy.should_store(
        query="a" * 51, answer=GOOD_ANSWER, tenant_id=TENANT, had_error=False
    )

    assert not allowed
    assert reason is not None
    assert "max_query_chars" in reason


def test_oversized_answers_are_refused() -> None:
    policy = DefaultAdmissionPolicy(CacheSettings(max_answer_chars=100))

    allowed, reason = policy.should_store(
        query=GOOD_QUERY, answer="a" * 101, tenant_id=TENANT, had_error=False
    )

    assert not allowed
    assert reason is not None
    assert "max_answer_chars" in reason


def test_whitespace_does_not_count_towards_query_length() -> None:
    policy = DefaultAdmissionPolicy(CacheSettings(min_query_chars=8))

    allowed, _ = policy.should_store(
        query="   hi?   ", answer=GOOD_ANSWER, tenant_id=TENANT, had_error=False
    )

    assert not allowed


# ------------------------------------------------------------------------ ttl
def test_stable_question_gets_the_full_ttl(policy: DefaultAdmissionPolicy) -> None:
    assert policy.ttl_for(query=GOOD_QUERY, answer=GOOD_ANSWER) == CacheSettings().semantic_ttl_s


@pytest.mark.parametrize(
    "query",
    [
        "What is the latest release?",
        "What did we ship today?",
        "Who is currently on call?",
        "What happened this week?",
        "What is the current price of the Pro plan?",
        "What are today's outages?",
    ],
)
def test_volatile_question_gets_the_short_ttl(policy: DefaultAdmissionPolicy, query: str) -> None:
    assert policy.is_volatile(query)
    assert policy.ttl_for(query=query, answer=GOOD_ANSWER) == DEFAULT_VOLATILE_TTL_S


def test_volatile_markers_are_word_bounded(policy: DefaultAdmissionPolicy) -> None:
    # "latest" is a marker; "latestimate" is not a word that contains a marker.
    assert not policy.is_volatile("What is the latestimate of the cost?")


def test_volatile_ttl_never_exceeds_the_configured_ttl() -> None:
    policy = DefaultAdmissionPolicy(CacheSettings(semantic_ttl_s=60))

    assert policy.ttl_for(query="What is the latest release?", answer=GOOD_ANSWER) == 60


def test_volatile_ttl_is_overridable() -> None:
    policy = DefaultAdmissionPolicy(CacheSettings(), volatile_ttl_s=30)

    assert policy.ttl_for(query="What is the latest release?", answer=GOOD_ANSWER) == 30


def test_no_markers_configured_means_nothing_is_volatile() -> None:
    policy = DefaultAdmissionPolicy(CacheSettings(volatile_markers=()))

    assert not policy.is_volatile("What is the latest release today?")
    assert (
        policy.ttl_for(query="latest today", answer=GOOD_ANSWER) == CacheSettings().semantic_ttl_s
    )
