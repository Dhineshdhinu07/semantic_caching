"""The correctness gate that stands between a vector neighbour and a served answer.

Why this file exists
--------------------
Cosine similarity measures *topical* closeness, not *answer* equivalence. These two
questions embed at roughly 0.94 similarity and have different correct answers::

    "What is the refund policy for orders over $500?"
    "What is the refund policy for orders over $50?"

Serving the first answer for the second question is a false hit. False hits are what
kill semantic caches in production: they are silent, they look like a latency win on
every dashboard, and the user receives a confidently wrong answer. A high threshold
alone does not fix it, because the pairs that matter are precisely the ones that are
nearly identical.

So the threshold is only the first filter. Every candidate that clears it must then
survive a set of cheap, deterministic, explainable checks on the *surface form* of the
two questions. The checks are intentionally asymmetric in cost: a false reject costs
one extra model call; a false accept costs the user a wrong answer. When a check is
unsure, it rejects.

Known gaps (documented, not hidden)
-----------------------------------
* Entity comparison is a set overlap, so a swap of argument order
  ("upgrade from Starter to Pro" vs "upgrade from Pro to Starter") is not caught.
* Written-out numbers are extracted token-by-token, so "twenty five" yields ``{20, 5}``
  rather than ``{25}``. Both sides are treated identically, so comparisons stay
  consistent; the multiset simply is not arithmetically faithful.
* Only explicit comparative phrases are recognised; bare superlatives ("largest",
  "cheapest") are not treated as relations, because mapping them would reject
  legitimate paraphrases far more often than it would catch a near-miss.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Final

from semcache.cache.base import CacheEntry, VerificationResult
from semcache.config import CacheSettings

# --------------------------------------------------------------------- numbers
_NUMBER_RE: Final = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
"""Digits with optional thousands separators or a decimal part.

The lookbehind keeps us out of identifiers like ``v1`` or ``L6``: a digit glued to a
word character is part of a token, not a quantity.
"""

_WORD_NUMBERS: Final[dict[str, int]] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}
_WORD_NUMBER_RE: Final = re.compile(
    r"\b(" + "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True)) + r")\b"
)

# ---------------------------------------------------------------- comparatives
_RELATIONS: Final[dict[str, str]] = {
    # Longest phrases first matters: "no more than" must win over "more than",
    # which must win over "than". The regex is built sorted by length.
    "greater than or equal to": "gte",
    "less than or equal to": "lte",
    "no more than": "lte",
    "no less than": "gte",
    "no later than": "before",
    "no earlier than": "after",
    "at least": "gte",
    "at most": "lte",
    "minimum of": "gte",
    "maximum of": "lte",
    "more than": "gt",
    "greater than": "gt",
    "larger than": "gt",
    "higher than": "gt",
    "longer than": "gt",
    "older than": "gt",
    "less than": "lt",
    "fewer than": "lt",
    "smaller than": "lt",
    "lower than": "lt",
    "shorter than": "lt",
    "younger than": "lt",
    "earlier than": "before",
    "later than": "after",
    "prior to": "before",
    "up to": "lte",
    "exceeding": "gt",
    "exceeds": "gt",
    "exceed": "gt",
    "over": "gt",
    "above": "gt",
    "under": "lt",
    "below": "lt",
    "beneath": "lt",
    "before": "before",
    "after": "after",
}
_RELATION_RE: Final = re.compile(
    r"\b(" + "|".join(re.escape(p) for p in sorted(_RELATIONS, key=len, reverse=True)) + r")\b"
)
_RELATION_LABELS: Final[dict[str, str]] = {
    "gt": "greater-than",
    "gte": "at-least",
    "lt": "less-than",
    "lte": "at-most",
    "before": "before",
    "after": "after",
}

# -------------------------------------------------------------------- negation
_NEGATION_RE: Final = re.compile(
    r"\b(?:not|never|no|none|nobody|nothing|without|cannot|neither|nor|unable|lacks?)\b|n't"
)

# -------------------------------------------------------------------- entities
_TOKEN_RE: Final = re.compile(r"[A-Za-z][A-Za-z0-9'\u2019\-]*")
_QUOTED_RE: Final = re.compile(r"\"([^\"]{1,80})\"|\u201c([^\u201d]{1,80})\u201d")
_SENTENCE_BOUNDARY: Final = frozenset(".?!:;\n")
_ENTITY_STOPWORDS: Final = frozenset({"i", "a", "an", "the", "it", "ok"})

# -------------------------------------------------------------------- temporal
_MONTHS: Final[dict[str, str]] = {
    "jan": "january",
    "january": "january",
    "feb": "february",
    "february": "february",
    "mar": "march",
    "march": "march",
    "apr": "april",
    "april": "april",
    "jun": "june",
    "june": "june",
    "jul": "july",
    "july": "july",
    "aug": "august",
    "august": "august",
    "sep": "september",
    "sept": "september",
    "september": "september",
    "oct": "october",
    "october": "october",
    "nov": "november",
    "november": "november",
    "dec": "december",
    "december": "december",
}
_MONTH_RE: Final = re.compile(
    r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\b", re.IGNORECASE
)
_MAY_RE: Final = re.compile(r"\bMay\b")
"""``May`` is matched case-sensitively: lowercase "may" is a modal verb, and treating
"this may fail" as a date reference would reject honest paraphrases all day."""

_YEAR_RE: Final = re.compile(r"\b(?:19|20)\d{2}\b")
_QUARTER_RE: Final = re.compile(r"\bQ[1-4]\b", re.IGNORECASE)


# ----------------------------------------------------------------- extraction
def extract_numbers(text: str) -> Counter[str]:
    """Every quantity in ``text`` as a canonical decimal string, as a multiset.

    Currency symbols, percent signs and units are dropped: we compare magnitudes, so
    "$50" and "50 dollars" agree, while "$50" and "$500" do not. Duplicates are kept
    (a multiset) because "between 10 and 10" is not the same question as "between 10
    and 20".
    """
    found: Counter[str] = Counter()
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(1).replace(",", "")
        try:
            value = Decimal(raw)
        except InvalidOperation:  # pragma: no cover - regex cannot produce this
            continue
        found[_canonical_number(value)] += 1
    for match in _WORD_NUMBER_RE.finditer(text.lower()):
        found[_canonical_number(Decimal(_WORD_NUMBERS[match.group(1)]))] += 1
    return found


def _canonical_number(value: Decimal) -> str:
    """``500`` and ``500.0`` must compare equal, so normalize the exponent away."""
    normalized = value.normalize()
    return format(normalized, "f")


def extract_relations(text: str) -> frozenset[str]:
    """The comparative relations asserted by ``text`` (``gt``, ``lte``, ``before``...)."""
    return frozenset(_RELATIONS[match.group(1)] for match in _RELATION_RE.finditer(text.lower()))


def has_negation(text: str) -> bool:
    """Whether ``text`` carries an explicit negation.

    Comparative phrases are stripped first: "no more than 5" is a bound, not a denial,
    and counting its "no" would reject it against the paraphrase "at most 5".
    """
    scrubbed = _RELATION_RE.sub(" ", text.lower())
    return _NEGATION_RE.search(scrubbed) is not None


def extract_entities(text: str) -> frozenset[str]:
    """Proper nouns, acronyms and quoted strings, lowercased.

    Runs on the *original* casing — that is the only signal distinguishing "Pro" the
    plan from "pro" the adjective. A capitalized word in sentence-initial position is
    skipped unless it is an all-caps acronym, because "What", "Does" and "Show" are
    grammar, not entities.
    """
    entities: set[str] = set()

    for match in _QUOTED_RE.finditer(text):
        quoted = (match.group(1) or match.group(2) or "").strip().lower()
        if quoted:
            entities.add(quoted)

    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        lowered = token.lower()
        if lowered in _ENTITY_STOPWORDS:
            continue
        if token.isupper() and len(token) >= 2:
            entities.add(lowered)
            continue
        if not token[0].isupper():
            continue
        if _at_sentence_start(text, match.start()):
            continue
        entities.add(lowered)

    return frozenset(entities)


def _at_sentence_start(text: str, index: int) -> bool:
    for ch in reversed(text[:index]):
        if ch.isspace():
            continue
        return ch in _SENTENCE_BOUNDARY
    return True


def extract_temporal(text: str) -> frozenset[str]:
    """Explicit time references: years, quarters and month names."""
    found: set[str] = set(_YEAR_RE.findall(text))
    found.update(match.group(0).lower() for match in _QUARTER_RE.finditer(text))
    found.update(_MONTHS[match.group(1).lower()] for match in _MONTH_RE.finditer(text))
    if _MAY_RE.search(text):
        found.add("may")
    return frozenset(found)


# ------------------------------------------------------------- interrogatives
_QUANTITATIVE_INTERROGATIVES: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"\bhow\s+long\b"), "duration"),
    (re.compile(r"\bhow\s+many\s+times\b"), "count"),
    (re.compile(r"\bhow\s+often\b"), "frequency"),
    (re.compile(r"\bhow\s+many\b"), "count"),
    (re.compile(r"\bhow\s+much\b"), "amount"),
    (re.compile(r"\bhow\s+far\b"), "distance"),
    (re.compile(r"\bhow\s+fast\b"), "speed"),
)
"""Interrogatives that fix the KIND of value an answer must be.

Only quantitative ones are listed. Generic forms ("what", "how do", "can I") are
deliberately absent: they are compatible with almost any phrasing, and treating them
as a signal would reject genuine paraphrases like "how do refunds work" against
"what is the refund policy".
"""


def extract_interrogative(text: str) -> frozenset[str]:
    """The quantitative answer-kinds a question demands.

    "How long are webhooks retried for?" wants a duration; "How many times are
    webhooks retried?" wants a count. Same topic, same entities, same numbers —
    different answers, and ~0.92 cosine similarity.
    """
    lowered = text.lower()
    return frozenset(
        kind for pattern, kind in _QUANTITATIVE_INTERROGATIVES if pattern.search(lowered)
    )


# ----------------------------------------------------------------- qualifiers
_QUALIFIER_CLASSES: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"\b(?:default|standard|out[- ]of[- ]the[- ]box)\b"), "default"),
    (re.compile(r"\b(?:maximum|max|highest|largest|biggest|upper[- ]bound|ceiling)\b"), "maximum"),
    (re.compile(r"\b(?:minimum|min|lowest|smallest|lower[- ]bound|floor)\b"), "minimum"),
    (re.compile(r"\b(?:average|mean|median)\b"), "average"),
    (re.compile(r"\b(?:total|overall|aggregate|combined)\b"), "total"),
)
"""Qualifiers that select a DIFFERENT value from the same field.

Synonyms collapse into one class so a paraphrase may swap "standard" for "default"
without being rejected, while "maximum" against "default" still is.
"""


def extract_qualifiers(text: str) -> frozenset[str]:
    """Which variant of a quantity the question asks for."""
    lowered = text.lower()
    return frozenset(cls for pattern, cls in _QUALIFIER_CLASSES if pattern.search(lowered))


@dataclass(frozen=True, slots=True)
class QueryFeatures:
    """The surface features the gate compares. Extracted once per query, per side."""

    numbers: Counter[str]
    relations: frozenset[str]
    entities: frozenset[str]
    negated: bool
    temporal: frozenset[str]
    interrogative: frozenset[str] = frozenset()
    qualifiers: frozenset[str] = frozenset()

    @classmethod
    def extract(cls, text: str) -> QueryFeatures:
        return cls(
            numbers=extract_numbers(text),
            relations=extract_relations(text),
            entities=extract_entities(text),
            negated=has_negation(text),
            temporal=extract_temporal(text),
            interrogative=extract_interrogative(text),
            qualifiers=extract_qualifiers(text),
        )


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    """Overlap of two sets. Two empty sets are a perfect match, not a division by zero."""
    if not left and not right:
        return 1.0
    union = left | right
    if not union:  # pragma: no cover - unreachable given the guard above
        return 1.0
    return len(left & right) / len(union)


class SemanticVerifier:
    """Deterministic gate applied to every semantic candidate before it is served.

    Each check is individually toggleable so an operator can loosen the gate one
    dimension at a time while watching the false-hit metric, instead of flipping the
    whole cache off.
    """

    def __init__(
        self,
        settings: CacheSettings,
        *,
        verify_comparatives: bool | None = None,
        verify_temporal: bool | None = None,
        verify_interrogative: bool | None = None,
        verify_qualifiers: bool | None = None,
    ) -> None:
        """
        Args:
            settings: Supplies ``verify_numbers``, ``verify_entities``,
                ``verify_negation`` and ``min_entity_overlap``.
            verify_comparatives: Override for the comparative check. ``CacheSettings``
                has no field for it yet, so it defaults to the setting if one appears
                and to ``True`` otherwise.
            verify_temporal: Same arrangement for the temporal check.
        """
        self._settings = settings
        self.check_numbers = settings.verify_numbers
        self.check_entities = settings.verify_entities
        self.check_negation = settings.verify_negation
        self.check_comparatives = (
            bool(getattr(settings, "verify_comparatives", True))
            if verify_comparatives is None
            else verify_comparatives
        )
        self.check_temporal = (
            bool(getattr(settings, "verify_temporal", True))
            if verify_temporal is None
            else verify_temporal
        )
        self.check_interrogative = (
            verify_interrogative
            if verify_interrogative is not None
            else bool(getattr(settings, "verify_interrogative", True))
        )
        self.check_qualifiers = (
            verify_qualifiers
            if verify_qualifiers is not None
            else bool(getattr(settings, "verify_qualifiers", True))
        )
        self.min_entity_overlap = settings.min_entity_overlap

    async def verify(
        self, query: str, candidate: CacheEntry, similarity: float
    ) -> VerificationResult:
        """Decide whether ``candidate``'s answer may be served for ``query``.

        Every enabled check runs even after one fails: the dashboard needs the full
        per-check breakdown to tell "one guard is noisy" from "these questions are
        genuinely different".
        """
        asked = QueryFeatures.extract(query)
        cached = QueryFeatures.extract(candidate.query)

        checks: dict[str, bool] = {}
        failures: list[str] = []

        if self.check_numbers:
            ok = asked.numbers == cached.numbers
            checks["numbers"] = ok
            if not ok:
                failures.append(
                    "numeric mismatch: query has "
                    f"{_fmt_numbers(asked.numbers)} vs cached {_fmt_numbers(cached.numbers)}"
                )

        if self.check_comparatives:
            ok = asked.relations == cached.relations
            checks["comparatives"] = ok
            if not ok:
                failures.append(
                    "comparative mismatch: query implies "
                    f"{_fmt_relations(asked.relations)} vs cached "
                    f"{_fmt_relations(cached.relations)}"
                )

        if self.check_entities:
            overlap = jaccard(asked.entities, cached.entities)
            ok = overlap >= self.min_entity_overlap
            checks["entities"] = ok
            if not ok:
                failures.append(
                    f"entity overlap {overlap:.2f} < {self.min_entity_overlap:.2f}: "
                    f"query {_fmt_set(asked.entities)} vs cached {_fmt_set(cached.entities)}"
                )

        if self.check_negation:
            ok = asked.negated == cached.negated
            checks["negation"] = ok
            if not ok:
                failures.append(
                    "negation mismatch: query is "
                    f"{'negated' if asked.negated else 'affirmative'} but cached is "
                    f"{'negated' if cached.negated else 'affirmative'}"
                )

        if self.check_interrogative:
            # Both sides must DECLARE a kind before a difference means anything.
            # "How much does shipping cost" against "What is the shipping cost" is a
            # genuine paraphrase where only one side is explicit; rejecting that
            # costs recall and catches nothing.
            ok = not (
                asked.interrogative
                and cached.interrogative
                and asked.interrogative != cached.interrogative
            )
            checks["interrogative"] = ok
            if not ok:
                failures.append(
                    "answer-kind mismatch: query asks for "
                    f"{_fmt_set(asked.interrogative) or 'unspecified'} vs cached "
                    f"{_fmt_set(cached.interrogative) or 'unspecified'}"
                )

        if self.check_qualifiers:
            # Same reasoning: only a genuine disagreement rejects. "maximum" against
            # "default" is one; "maximum" against an unqualified question is not.
            ok = not (
                asked.qualifiers and cached.qualifiers and asked.qualifiers != cached.qualifiers
            )
            checks["qualifiers"] = ok
            if not ok:
                failures.append(
                    "qualifier mismatch: query asks for "
                    f"{_fmt_set(asked.qualifiers) or 'unqualified'} vs cached "
                    f"{_fmt_set(cached.qualifiers) or 'unqualified'}"
                )

        if self.check_temporal:
            ok = asked.temporal == cached.temporal
            checks["temporal"] = ok
            if not ok:
                failures.append(
                    f"temporal mismatch: query refers to {_fmt_set(asked.temporal)} "
                    f"vs cached {_fmt_set(cached.temporal)}"
                )

        if failures:
            return VerificationResult(
                passed=False,
                checks=checks,
                reason=f"{'; '.join(failures)} (similarity {similarity:.3f})",
            )
        return VerificationResult(passed=True, checks=checks, reason=None)


def _fmt_set(values: frozenset[str]) -> str:
    return "[" + ", ".join(sorted(values)) + "]" if values else "[]"


def _fmt_numbers(values: Counter[str]) -> str:
    return "[" + ", ".join(sorted(values.elements(), key=_sort_key)) + "]" if values else "[]"


def _sort_key(value: str) -> tuple[float, str]:
    try:
        return (float(value), value)
    except ValueError:  # pragma: no cover - canonical numbers always parse
        return (0.0, value)


def _fmt_relations(values: frozenset[str]) -> str:
    return (
        "[" + ", ".join(sorted(_RELATION_LABELS.get(v, v) for v in values)) + "]"
        if values
        else "[none]"
    )


__all__ = [
    "QueryFeatures",
    "SemanticVerifier",
    "extract_entities",
    "extract_numbers",
    "extract_relations",
    "extract_temporal",
    "has_negation",
    "jaccard",
]
