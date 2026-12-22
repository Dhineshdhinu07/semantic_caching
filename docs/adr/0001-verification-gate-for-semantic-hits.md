# ADR 0001: A verification gate guards every semantic cache hit

- Status: accepted
- Date: 2026-12-23

## Context

A semantic cache serves a stored answer when a new query is close enough to an old one
in embedding space. "Close enough" is a cosine threshold.

The problem is that embedding similarity measures topical relatedness, not answer
equivalence. These pairs score ~0.94 with a standard sentence encoder:

- "refund policy for orders over $500" / "refund policy for orders over $50"
- "is SSO supported on the free plan" / "is SSO not supported on the free plan"
- "Q3 2024 revenue" / "Q3 2025 revenue"

Each pair has different correct answers. Any threshold loose enough to catch genuine
paraphrases ("what's the refund policy" / "how do refunds work") is loose enough to
serve these wrong.

Raising the threshold does not resolve this. It trades a lower false-hit rate for a
hit rate low enough that the cache stops paying for itself — and it still does not fix
the failure, because the dangerous pairs are *more* similar than many safe ones.

## Decision

A candidate above the similarity threshold is not served until it also passes
deterministic checks comparing the new query with the cached one:

| Check | Rejects |
|---|---|
| numbers | differing numeric multisets, including currency and percentages |
| comparatives | `over` vs `under`, `at least` vs `at most`, `before` vs `after` |
| entities | low overlap of capitalised tokens, quoted strings, acronyms |
| negation | differing negation polarity, contractions included |
| time | differing explicit years, months or dates |

Each check is individually configurable and reports into `VerificationResult.checks`,
so a rejection is explainable rather than mysterious.

Additionally, **shadow mode** finds the semantic hit, records what would have been
served, and returns a miss. A deployment runs in shadow mode first, measures its real
false-hit rate, tunes the threshold, and only then enforces.

## Consequences

**Good.** The dangerous failure mode is addressed directly rather than by hoping a
threshold is tight enough. False-hit rate becomes measurable before it is risked on
users. Rejections are debuggable.

**Bad.** Hit rate drops relative to a naive threshold-only cache — some genuine
paraphrases are rejected because they mention a number differently. We accept this: a
missed hit costs one model call, a false hit costs correctness, and correctness is the
thing the resume claim depends on.

**Cost.** The checks are regex and set operations on two short strings, microseconds
against a ~3ms ANN lookup. Negligible.

## Alternatives rejected

- **Threshold tuning alone** — does not separate the dangerous pairs, as shown above.
- **A cross-encoder re-ranker** — far more accurate, but it is a second model inference
  on the cache-hit path. That reintroduces the latency and cost the cache exists to
  remove, which defeats the purpose.
- **An LLM judging equivalence** — same objection, more expensive still.
