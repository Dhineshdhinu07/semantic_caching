# ADR 0004: Routing difficulty is learned from the cache's own vector index

- Status: accepted
- Date: 2026-12-23

## Context

A cost-aware router must decide, before seeing the answer, whether a query needs an
expensive model. The usual approach scores the query text with heuristics or a small
classifier. Both are judging the question in isolation, and both have to be tuned by
hand against a corpus that may not resemble the deployment's real traffic.

Meanwhile, the gateway already maintains a vector index of every question it has
answered, and a telemetry table recording how each one actually went.

## Decision

Blend a **learned** signal into the complexity score: look up the *k* most similar past
queries in the index the cache already maintains, and compute the similarity-weighted
share that needed the large model or had to be escalated.

- The lookup rides on infrastructure already built and already paid for.
- The signal is specific to the deployment's own traffic, not to a benchmark.
- It improves on its own as the system runs.
- With insufficient history, the oracle returns `None`, never a fabricated number, and
  the router falls back to heuristics alone.

Weight is capped by `routing.neighborhood_weight` so the learned signal informs the
heuristic rather than replacing it.

## Consequences

**Good.** The differentiating idea in the system, at near-zero marginal cost. Routing
quality improves with traffic rather than staying fixed at whatever was tuned on day one.

**Bad.** A feedback loop exists: if the router sends a class of query to the small model
and never escalates, that class looks "easy" forever. Mitigated by the escalation path
(which generates the corrective signal) and bounded by the weight cap. A periodic random
exploration sample would address it fully and is noted as future work.

**Cold start.** A new deployment gets no benefit until it has history. This is correct
behaviour — the alternative is confidently routing on noise.
