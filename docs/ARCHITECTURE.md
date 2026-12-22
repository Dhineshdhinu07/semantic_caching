# Architecture

## What this is

A gateway that sits between a RAG application and an LLM provider. It does three things:

1. **Answers without calling a model** when a semantically equivalent question has been
   answered before, and it is safe to reuse that answer.
2. **Routes what it must call** to the cheapest model that can still answer correctly,
   escalating only when the cheap answer looks weak.
3. **Measures both**, per request, against a counterfactual baseline, so the savings
   claim is a measured subtraction rather than an estimate.

The whole system is organised around one number: **cost saved with answer quality held
flat**. Every component either produces that number or defends it.

## Request lifecycle

```
POST /api/v1/query
  │
  ├─ 1. Middleware
  │     request id → load shed (503 if at capacity) → rate limit → auth (hashed key)
  │
  ├─ 2. Intake
  │     validate → PII scan → normalize query → derive exact key
  │     PII found ⇒ no_store is forced on, and the query never reaches logs or telemetry
  │
  ├─ 3. Cache lookup                                          [CacheManager]
  │     L0 in-process LRU        ~50µs
  │     L1 Redis exact hash      ~1ms
  │     L2 Redis HNSW KNN        ~3ms   (embed, then ANN filtered by tenant+corpus)
  │       └─ VERIFICATION GATE: numbers, comparatives, entities, negation, time
  │          A candidate above the similarity threshold is still rejected if these
  │          deterministic checks disagree. This is what makes L2 safe.
  │     HIT  ⇒ jump to step 7
  │
  ├─ 4. Coalesce                                              [SingleFlight]
  │     identical in-flight queries share one upstream call
  │
  ├─ 5. Route                                                 [CostAwareRouter]
  │     complexity score ← query features + difficulty of the k nearest past queries
  │     score → tier → cheapest model in that tier
  │     guards: daily budget, p95 latency, client-pinned model
  │
  ├─ 6. Generate                                              [ResilientProvider]
  │     timeout → retry with full jitter → circuit breaker
  │     weak answer (low confidence) ⇒ escalate one tier, subject to a rate ceiling
  │     └─ ADMISSION POLICY decides whether the answer may be cached, and for how long
  │
  └─ 7. Account                                               [Telemetry]
        actual cost, baseline cost, latency split, route reason, cache tier
        → Prometheus (immediately) and → Postgres (batched, off the hot path)
```

Response headers carry the decision: `X-Cache`, `X-Model`, `X-Cost-USD`, `X-Similarity`.

## The three-tier cache

| Tier | Store | Lookup | Keyed on | Why it exists |
|---|---|---|---|---|
| L0 | in-process LRU | ~50µs | exact key | Hot questions, no network hop at all |
| L1 | Redis hash | ~1ms | sha256 of normalized query | Exact repeats across replicas |
| L2 | Redis HNSW | ~3ms | query embedding | Paraphrases — the actual feature |

Normalization for L1 is deliberately conservative: lowercase, collapse whitespace, strip
trailing punctuation. It does **not** stem or drop stopwords, because that would merge
questions whose meanings differ. Judging meaning is L2's job, and L2 has a gate for it.

Keys embed `tenant_id`, `corpus_version` and `prompt_version`, so a corpus reindex or a
prompt change invalidates by construction rather than by a sweep.

## Why similarity alone is not enough

> "What is the refund policy for orders over $500?"
> "What is the refund policy for orders over $50?"

These sit at roughly 0.94 cosine similarity and have different answers. Any threshold
loose enough to catch real paraphrases is loose enough to serve this wrong. A semantic
cache without a verification layer is a machine for confidently returning the wrong
answer, and it will pass a demo and fail in production.

So a candidate must clear the threshold **and** survive deterministic checks:

- **numbers** — the numeric multisets must match (`$500` ≠ `$50`)
- **comparatives** — `over` must not match `under`
- **entities** — capitalised tokens, quoted strings and acronyms must overlap
- **negation** — `is supported` must not match `is not supported`
- **time** — `in 2024` must not match `in 2025`

**Shadow mode** exists for rollout: it finds the semantic hit, records what *would* have
been served, and returns a miss anyway. You run it on real traffic, measure the false-hit
rate, tune the threshold, and only then enforce. Turning on a semantic cache without
this measurement is guesswork.

## Cost-aware routing

The classifier scores a query in `[0, 1]` from explainable features — length,
question type, reasoning markers, multi-part structure, context size, entity density —
and the score maps to a tier.

The signal that is actually ours: **neighborhood difficulty**. Before routing, ask the
same vector index the cache already maintains how the *k* most similar past queries went,
and how often the small model's answer had to be escalated. Difficulty is learned from
your own traffic, on infrastructure already paid for. When there is not enough history,
the oracle returns `None` rather than a fabricated number.

Guards sit on top:

- **Budget** — a tenant over its daily cap is forced to the cheapest tier; far over, it
  is refused rather than silently degraded.
- **Latency** — when recent p95 breaches the SLA, prefer the faster model.
- **Escalation ceiling** — escalation is capped as a share of traffic, so a bad day
  upstream cannot quietly double the bill.

## Counterfactual cost accounting

Every request records what it cost **and** what it would have cost under the naive
policy: no cache, baseline model. Savings is the difference, summed. Tariffs live in
`config/pricing.yaml`, not in code, because a stale constant silently corrupts every
figure on the dashboard, and correcting a price should not need a deploy.

Costs are computed in `Decimal` and surfaced as float only at the boundary — accumulated
float error in a money column is not acceptable in a number anyone quotes.

## Failure posture

The cache is an optimization, never a dependency.

| Dependency | On failure |
|---|---|
| Redis | Log once, serve uncached. Never a 5xx. |
| Postgres | Telemetry buffers, optionally spills to disk. Requests unaffected. |
| Provider | Timeout → retry (jittered) → circuit opens → fail fast with a typed error. |
| Embedder | L2 is skipped; L0/L1 still serve. |
| At capacity | Shed with 503 + `Retry-After` rather than queue work that will time out. |

## Multi-tenancy

Cache keys and every vector search are scoped by `tenant_id`. Cross-tenant retrieval is
treated as a security incident, not a cache miss, and is asserted in tests. Telemetry
stores the **hash** of a query, not its text, so the metrics store does not quietly
become a second copy of customer data.

## Observability

- **Prometheus** — hit ratio, cost, savings, latency histograms, route distribution,
  escalation rate, circuit state. `tenant_id` is deliberately **not** a default label;
  unbounded label cardinality is how a Prometheus falls over.
- **Postgres** — one durable row per request; the dashboard's source of truth.
- **Logs** — structured JSON, request id bound to a contextvar so every downstream line
  carries it. Query text is redacted by default.

## Component layout

```
src/semcache/
├── config.py          every knob, typed and validated; nothing reads os.environ
├── errors.py          stable error codes + HTTP status on the exception
├── types.py           the nouns every subsystem agrees on
├── singleflight.py    concurrent duplicate collapsing
├── api/               routes, middleware, auth, PII, wire schemas
├── cache/             L0/L1/L2, verification gate, admission policy, manager
├── embeddings/        local sentence-transformers + deterministic hash fallback
├── routing/           classifier, difficulty oracle, escalation, cost-aware router
├── providers/         LLM protocol, mock, Gemini, resilience wrapper
├── telemetry/         cost calculator, Prometheus metrics, batching sink
└── storage/           async engine, models, repositories
```

Each package exposes a protocol in its `base.py`; the rest of the system depends on the
protocol, never the implementation. That is what lets the cache be tested with no Redis,
routing with no provider, and the whole gateway with no API key.

## Decisions

See `docs/adr/` for the reasoning behind the choices that were not obvious.
