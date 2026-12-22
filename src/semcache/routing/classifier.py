"""Heuristic query-complexity classifier.

The router's whole value proposition rests on this file: if the score is wrong the
gateway either burns money on a large model for trivial lookups, or ships weak answers
for genuinely hard questions. So the scorer is deliberately boring -- regexes and
arithmetic, no model to serve and no weights to deploy -- and every feature's
contribution is recorded in :attr:`ComplexitySignals.components` so that a surprising
route can be explained from a single log line.

Scoring shape
-------------
The *core* features (always meaningful: length, reasoning markers, question type,
entity density) are combined as a weighted mean. Multi-part structure and retrieved
context size are *additive bonuses* on top, because they are evidence of extra work
when present and say nothing at all when absent -- folding them into the mean would
drag every context-free question toward zero and make hard queries unroutable.

Contributions in ``components`` sum to the score before clamping to [0, 1], which is
what makes the dashboard's "why this model" panel arithmetic rather than hand-waving.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Final

from semcache.routing.types import ComplexitySignals
from semcache.types import QuestionType, TenantId

__all__ = [
    "ClassifierWeights",
    "HeuristicComplexityClassifier",
    "blend_neighborhood",
    "classify_question_type",
]

# --------------------------------------------------------------------------- lexicon

# Canonical name -> pattern. The name is what lands in ``signals.reasoning_markers``,
# so it must stay stable: dashboards group by it.
_REASONING_MARKERS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = tuple(
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in (
        ("compare", r"\bcompare[sd]?\b"),
        ("contrast", r"\bcontrast(?:s|ed|ing)?\b"),
        ("difference", r"\bdifferences?\s+between\b"),
        ("versus", r"\b(?:versus|vs)\b"),
        ("why", r"\bwhy\b"),
        ("analyze", r"\banaly[sz]e[sd]?\b|\banalysis\b"),
        ("evaluate", r"\bevaluate[sd]?\b|\bevaluation\b"),
        ("assess", r"\bassess(?:es|ed|ment)?\b"),
        ("critique", r"\bcritique\b|\bcritically\b"),
        ("justify", r"\bjustif(?:y|ies|ied|ication)\b"),
        ("trade_off", r"\btrade[- ]?offs?\b"),
        ("pros_and_cons", r"\bpros and cons\b|\badvantages and disadvantages\b"),
        ("step_by_step", r"\bstep[- ]by[- ]step\b"),
        ("derive", r"\bderive[sd]?\b|\bderivation\b"),
        ("prove", r"\bprove[sn]?\b|\bproof\b"),
        ("implications", r"\bimplications?\b|\bconsequences?\b|\bsecond[- ]order\b"),
        ("explain", r"\bexplain[sd]?\b|\bexplanation\b"),
        ("design", r"\bdesign(?:s|ed|ing)?\b"),
        ("architect", r"\barchitect(?:ure|ural|s)?\b"),
        ("recommend", r"\brecommend(?:s|ed|ation)?\b|\bwhich (?:is|would be) better\b"),
        ("strategy", r"\bstrateg(?:y|ies|ic)\b|\bbest approach\b"),
        ("root_cause", r"\broot cause\b|\bdiagnose\b|\btroubleshoot\b"),
        ("optimize", r"\boptimi[sz]e[sd]?\b|\boptimi[sz]ation\b"),
        ("weigh", r"\bweigh(?:s|ed|ing)?\b\s+(?:the|up|against)\b"),
    )
)

# Ordered: the FIRST rule that matches wins. Order encodes precedence, not frequency --
# "summarize this and explain why" is summarization work with reasoning attached, and
# "why does X happen" must not be swallowed by the much broader factoid rule below it.
_QUESTION_TYPE_RULES: Final[tuple[tuple[QuestionType, re.Pattern[str]], ...]] = tuple(
    (qtype, re.compile(pattern, re.IGNORECASE))
    for qtype, pattern in (
        (
            QuestionType.SUMMARIZATION,
            r"\bsummari[sz]e\b|\bsummar(?:y|ies)\b|\btl;?dr\b|\bkey takeaways\b"
            r"|\bin a nutshell\b|\bcondense\b|\bdigest\b",
        ),
        (
            QuestionType.CODE,
            r"```|\bstack trace\b|\bsyntax error\b|\bstack overflow\b"
            r"|\b(?:write|implement|refactor|debug|fix|optimi[sz]e)\s+(?:a|an|the|this|my|our)?"
            r"\s*(?:function|method|class|script|query|regex|test|bug|endpoint|module|snippet)\b"
            r"|\b(?:python|javascript|typescript|rust|golang|sql)\s+(?:code|snippet|function)\b",
        ),
        (
            QuestionType.REASONING,
            r"\bcompare\b|\bcontrast\b|\bdifferences?\s+between\b|\b(?:versus|vs)\b"
            r"|\btrade[- ]?offs?\b|\bpros and cons\b|\badvantages and disadvantages\b"
            r"|\banaly[sz]e\b|\banalysis\b|\bevaluate\b|\bassess\b|\bcritique\b|\bjustify\b"
            r"|\bimplications?\b|\bstep[- ]by[- ]step\b|\bderive\b|\bprove\b"
            r"|\bwhich (?:is|would be) better\b|\brecommend(?:ation)?\b|\bbest approach\b"
            r"|\broot cause\b|\bdesign(?:s|ed|ing)?\b|\barchitect(?:ure|ural)?\b",
        ),
        (
            QuestionType.EXPLANATORY,
            r"\bwhy\b|\bhow (?:does|do|did|can|could|would|should|is|are)\b|\bexplain\b"
            r"|\bwalk me through\b|\bwhat (?:causes|happens when)\b|\bdescribe how\b",
        ),
        (
            QuestionType.FACTOID,
            r"\bwhat (?:is|are|was|were|year|time|date)\b"
            r"|\bwhat does\b.{0,40}\b(?:mean|stand for)\b"
            r"|\bwho (?:is|was|are|were|wrote|invented|founded|discovered|created)\b"
            r"|\bwhen (?:did|was|is|were)\b"
            r"|\bwhere (?:is|was|are)\b|\bhow (?:many|much|old|long|far)\b"
            r"|\bdefine\b|\blist\b|\bname the\b",
        ),
        (
            QuestionType.CONVERSATIONAL,
            r"^\s*(?:hi|hello|hey|thanks|thank you|good (?:morning|afternoon|evening))\b",
        ),
    )
)

_DEFAULT_QUESTION_TYPE_SCORES: Final[Mapping[QuestionType, float]] = MappingProxyType(
    {
        QuestionType.FACTOID: 0.05,
        QuestionType.CONVERSATIONAL: 0.10,
        QuestionType.SUMMARIZATION: 0.45,
        QuestionType.CODE: 0.55,
        QuestionType.EXPLANATORY: 0.65,
        QuestionType.REASONING: 1.00,
        # An unrecognised shape is not evidence of difficulty either way; sit it just
        # below the medium band so it routes cheap unless other features push it up.
        QuestionType.UNKNOWN: 0.40,
    }
)

_WORD_RE: Final = re.compile(r"[A-Za-z0-9_'\u2019-]+")
_SENTENCE_SPLIT_RE: Final = re.compile(r"(?<=[.!?])\s+")
_PROPER_NOUN_RE: Final = re.compile(r"^(?:[A-Z][a-z'\u2019-]+|[A-Z]{2,}[a-z]*)$")
_DIGIT_RE: Final = re.compile(r"\d")
_ENUMERATION_RE: Final = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*\u2022])\s+\S")

_CHARS_PER_TOKEN: Final = 4.0
"""Context is measured by division, not tokenization: retrieved context can be tens of
thousands of characters and the feature saturates anyway, so exactness buys nothing."""


# --------------------------------------------------------------------------- weights
@dataclass(frozen=True, slots=True)
class ClassifierWeights:
    """Tunable knobs for :class:`HeuristicComplexityClassifier`.

    Frozen and separate from the scoring logic so that retuning after an eval run is a
    config change rather than a code change, and so a test can pin the exact weights a
    measured score separation was obtained with.
    """

    # --- core features, combined as a weighted mean ------------------------------
    length: float = 0.15
    reasoning_markers: float = 0.35
    question_type: float = 0.40
    entity_density: float = 0.10

    # --- additive bonuses: evidence when present, silent when absent -------------
    multi_part: float = 0.15
    context_size: float = 0.10

    # --- saturation / shaping ----------------------------------------------------
    length_half_saturation_tokens: float = 40.0
    """Token count at which the length feature reaches 0.5. A 500-word question is not
    ten times harder than a 50-word one, so length saturates rather than scaling."""

    context_half_saturation_tokens: float = 600.0
    marker_saturation: int = 2
    """Distinct markers at which the reasoning-marker feature maxes out. Two is enough:
    "compare ... and evaluate" is already unambiguously analytical work."""

    entity_density_cap: float = 0.35
    min_density_tokens: int = 10
    """Floor on the density denominator: without it a three-word question with one
    proper noun looks denser than a paragraph of named entities."""

    neighborhood: float = 0.25
    """Blend weight for the learned signal when a caller hands one to :meth:`score`.
    Mirrors ``RoutingSettings.neighborhood_weight``; the router passes its own setting
    to :func:`blend_neighborhood` directly, so this only applies to direct callers."""

    question_type_scores: Mapping[QuestionType, float] = field(
        default_factory=lambda: _DEFAULT_QUESTION_TYPE_SCORES
    )

    def __post_init__(self) -> None:
        if self.core_weight <= 0:
            raise ValueError("at least one core weight must be positive")
        if self.marker_saturation <= 0:
            raise ValueError("marker_saturation must be positive")
        if self.min_density_tokens <= 0:
            raise ValueError("min_density_tokens must be positive")
        if self.entity_density_cap <= 0:
            raise ValueError("entity_density_cap must be positive")

    @property
    def core_weight(self) -> float:
        """Denominator of the core weighted mean."""
        return self.length + self.reasoning_markers + self.question_type + self.entity_density


# --------------------------------------------------------------------------- helpers
def classify_question_type(query: str) -> QuestionType:
    """Coarse intent class from ordered regex rules; first match wins."""
    for qtype, pattern in _QUESTION_TYPE_RULES:
        if pattern.search(query):
            return qtype
    return QuestionType.UNKNOWN


def _count_tokens(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _count_entities(text: str) -> int:
    """Proper nouns, acronyms and numbers.

    Sentence-initial words are skipped: every sentence starts with a capital, so
    counting them would make "What is X?" look entity-dense.
    """
    total = 0
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        for index, word in enumerate(_WORD_RE.findall(sentence)):
            if _DIGIT_RE.search(word) or (index > 0 and _PROPER_NOUN_RE.match(word)):
                total += 1
    return total


def _count_parts(query: str) -> int:
    """How many distinct asks the query contains."""
    return max(query.count("?"), len(_ENUMERATION_RE.findall(query)), 1)


def _saturating(value: float, half: float) -> float:
    """``value / (value + half)``: 0 at zero, 0.5 at ``half``, asymptotic to 1."""
    if value <= 0:
        return 0.0
    return value / (value + half)


def blend_neighborhood(
    signals: ComplexitySignals, difficulty: float | None, weight: float
) -> ComplexitySignals:
    """Mix the learned neighbourhood signal into an already-computed score.

    Kept as a free function because both the classifier (when the caller hands it a
    difficulty) and the router (when it fetches one from the oracle itself) must blend
    identically -- two implementations would drift and produce two different scores for
    the same request.

    ``None`` difficulty returns the signals untouched: "no history" is not "easy".
    """
    if difficulty is None or weight <= 0:
        return signals
    clamped = min(1.0, max(0.0, difficulty))
    blended = (1.0 - weight) * signals.score + weight * clamped
    components = dict(signals.components)
    # Record the *delta*, signed: the panel should show that history moved the score
    # down as readily as up.
    components["neighborhood"] = round(blended - signals.score, 6)
    return replace(
        signals,
        score=round(min(1.0, max(0.0, blended)), 6),
        neighborhood_difficulty=clamped,
        components=components,
    )


# ------------------------------------------------------------------------ classifier
class HeuristicComplexityClassifier:
    """Explainable, dependency-free complexity scorer.

    Implements :class:`semcache.routing.types.ComplexityClassifier`. Pure CPU and
    sub-millisecond, so it runs inline on the hot path: a classifier that needed its
    own model call would cost more than the routing decision saves.
    """

    def __init__(self, weights: ClassifierWeights | None = None) -> None:
        self._w = weights or ClassifierWeights()

    @property
    def weights(self) -> ClassifierWeights:
        return self._w

    async def score(
        self,
        query: str,
        *,
        context: str | None = None,
        tenant_id: TenantId | None = None,
        neighborhood_difficulty: float | None = None,
    ) -> ComplexitySignals:
        """Score ``query`` in [0, 1] and explain the result.

        ``neighborhood_difficulty`` is optional and only supplied when a
        :class:`~semcache.routing.types.DifficultyOracle` had enough history; it is
        blended in at the caller's weight. ``tenant_id`` is accepted for protocol
        compatibility and per-tenant tuning later; it does not affect the score today.
        """
        del tenant_id  # part of the contract, deliberately unused for now
        w = self._w

        query_tokens = _count_tokens(query)
        context_tokens = int(len(context) / _CHARS_PER_TOKEN) if context else 0
        question_type = classify_question_type(query)
        markers = tuple(name for name, pattern in _REASONING_MARKERS if pattern.search(query))
        entity_count = _count_entities(query)
        parts = _count_parts(query)

        f_length = _saturating(float(query_tokens), w.length_half_saturation_tokens)
        f_markers = min(1.0, len(markers) / w.marker_saturation)
        f_type = w.question_type_scores.get(question_type, 0.4)
        density = entity_count / max(query_tokens, w.min_density_tokens)
        f_entity = min(1.0, density / w.entity_density_cap)
        f_context = _saturating(float(context_tokens), w.context_half_saturation_tokens)
        # Two asks is the jump that matters; beyond three the work plateaus.
        f_parts = 0.0 if parts <= 1 else 0.7 if parts == 2 else 1.0

        core = w.core_weight
        components: dict[str, float] = {
            "length": round(w.length * f_length / core, 6),
            "reasoning_markers": round(w.reasoning_markers * f_markers / core, 6),
            "question_type": round(w.question_type * f_type / core, 6),
            "entity_density": round(w.entity_density * f_entity / core, 6),
            "multi_part": round(w.multi_part * f_parts, 6),
            "context_size": round(w.context_size * f_context, 6),
        }
        raw = sum(components.values())

        signals = ComplexitySignals(
            score=round(min(1.0, max(0.0, raw)), 6),
            question_type=question_type,
            query_tokens=query_tokens,
            context_tokens=context_tokens,
            reasoning_markers=markers,
            entity_count=entity_count,
            components=components,
        )
        return blend_neighborhood(signals, neighborhood_difficulty, w.neighborhood)
