# semcache-gateway

**Semantic caching and cost-aware model routing for RAG services.**

A gateway that sits between a RAG application and an LLM provider. It answers as many
requests as possible without calling a model at all, routes the rest to the cheapest
model that can still answer correctly, and reports cost and latency per request against
a measured counterfactual.

This is the layer that decides whether a RAG product is affordable at scale.

```
                    ┌──────────────────────────────────────────┐
  POST /v1/query →  │  L0 memory → L1 exact → L2 vector + GATE  │ → cached answer, $0
                    └──────────────────┬───────────────────────┘
                                       │ miss
                    ┌──────────────────▼───────────────────────┐
                    │  coalesce → route by complexity → model   │ → cheapest model
                    └──────────────────┬───────────────────────┘      that can answer
                                       │
                         cost, latency, route reason → dashboard
```

## Measured results

400 requests, concurrency 16, local `all-MiniLM-L6-v2` embeddings, mock provider, cold
start (gateway restarted and Redis flushed before each run). Full method and caveats in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Configuration | Cost | Saved |
|---|---|---|
| Naive: no cache, baseline model | $0.3998 | — |
| Routing only | $0.1415 | 64.6% |
| **Routing + cache** | **$0.0460** | **88.5%** |

Routing contributes 64.6 points; caching adds a further 23.9. Cost is deterministic and
reproducible to the cent — the mock provider and the workload are both seeded.

**Cache safety: 0 false hits in 36 adversarial near-misses (precision 1.000).**

Latency is deliberately **not** headlined. Two cold runs of the same workload gave p95
383 ms and 606 ms; the spread is machine load, and the figure is dominated by the mock
provider's simulated delay. Cache hits never reach a model, which is the claim that
survives contact with a real provider.

## The hard part: similarity is not equivalence

These two questions embed at ~0.94 cosine similarity and have different correct answers:

> "What is the refund policy for orders over **$500**?"
> "What is the refund policy for orders over **$50**?"

Any threshold loose enough to catch real paraphrases is loose enough to serve this
wrong. A semantic cache without a verification layer is a machine for confidently
returning the wrong answer — and it will pass a demo, because a false hit looks like a
latency win on every dashboard.

So a candidate that clears the threshold must then survive deterministic checks:
**numbers**, **comparatives** (over vs under), **entities**, **negation**, **temporal**
(2024 vs 2025), **interrogative** (how *long* vs how *many times*) and **qualifiers**
(maximum vs default).

What the gate is worth, measured by `evals/calibrate.py`:

| Threshold | Precision with gate | Precision without | False hits |
|---|---|---|---|
| 0.90 | 0.900 | 0.500 | 1 → 9 |
| **0.92** | **1.000** | 0.455 | **0 → 6** |

At the operating threshold the gate eliminates every false hit **at zero cost to
recall**. The threshold alone cannot do this.

And before you enable it on real traffic, **shadow mode** finds the hit, records what
*would* have been served, and returns a miss anyway — so you measure your own false-hit
rate before risking it on users.

## Routing

A complexity score in [0,1] from explainable features — length, question type,
reasoning markers, multi-part structure, context size, entity density — maps to a model
tier. Easy corpus maxes at 0.128; hard corpus bottoms at 0.789, against 0.35/0.70
thresholds.

The signal that isn't off the shelf: **neighborhood difficulty**. Before routing, the
router asks the same vector index the cache already maintains how the *k* most similar
past queries actually went, and how often the cheap model's answer had to be escalated.
Difficulty is learned from your own traffic on infrastructure already paid for. With no
history it returns `None` rather than a fabricated number.

Guards sit on top: a daily budget that degrades to the cheapest tier and then refuses, a
latency guard that steps down exactly one tier, and an escalation ceiling enforced on
the *projected* rate so a bad day upstream cannot quietly double the bill.

## Quick start

No API key required — the mock provider is deterministic and runs fully offline.

```bash
make up          # redis + postgres, waits for health, creates the test database
make dev         # venv, dependencies, pre-commit hooks
make migrate     # apply database migrations
uv run uvicorn semcache.main:app --reload
```

```bash
curl -X POST localhost:8000/api/v1/query \
  -H 'X-API-Key: local-dev-key' -H 'Content-Type: application/json' \
  -d '{"query":"What is the refund policy for orders over $500?"}'
```

Ask it again and watch `X-Cache` go from `miss` to `local`. Ask a paraphrase and watch
it go to `semantic`. Ask the `$50` version and watch it correctly stay a `miss`.

Dashboard at `/dashboard`, Prometheus metrics at `/metrics`, OpenAPI at `/docs`.

The dashboard asks for a tenant API key the first time it loads (`local-dev-key` in
development). It is held in `sessionStorage` for that tab only and sent as `X-API-Key`.
For local work, `dashboard/.env.local` with `VITE_API_KEY=local-dev-key` skips the
prompt — never put a production key there, it is baked into the bundle at build time.

To use real models, set `SEMCACHE_PROVIDER__BACKEND=gemini` and
`SEMCACHE_PROVIDER__API_KEY=...`. **Verify the rates in `config/pricing.yaml` first** —
they are placeholders, and a stale tariff silently corrupts every cost figure.

## How it is built

| | |
|---|---|
| **Gateway** | Python 3.12, FastAPI, async throughout |
| **Cache** | Redis 8 core query engine (HNSW, cosine, TAG-filtered by tenant) |
| **Embeddings** | `sentence-transformers` locally, in a thread pool |
| **Telemetry** | Postgres via async SQLAlchemy, batched off the hot path |
| **Metrics** | Prometheus, on a dedicated registry |
| **Dashboard** | React 18 + TypeScript strict + Vite |

Redis 8 was chosen after verifying that `redis:8-alpine` ships the search module in
core — `FT.CREATE ... VECTOR HNSW ... COSINE` returns OK on a stock container, so no
`redis-stack` image is needed.

## Failure posture

The cache is an optimization, never a dependency.

| Dependency down | Behaviour |
|---|---|
| Redis | Serve uncached. Log once per outage, not per request. Never a 5xx. |
| Postgres | Telemetry buffers and optionally spills to disk. Requests unaffected. |
| Provider | Timeout → jittered retry → circuit opens → fail fast, typed error. |
| Embedder | L2 skipped; L0 and L1 keep serving. |
| At capacity | Shed with 503 + `Retry-After` rather than queue work that will time out. |

A test injects a backend that always raises and asserts requests still succeed.

## Tests

```bash
make check       # lint + strict mypy + 560 unit tests, no infrastructure needed
make test-all    # adds integration tests against real Redis and Postgres
uv run python evals/run.py        # cache precision/recall and routing accuracy
uv run python evals/calibrate.py  # threshold sweep with and without the gate
uv run python bench/load.py       # latency and cost table
```

575 unit tests run with no network, no Redis, no Postgres and no model download.
43 integration tests run against real Redis and Postgres. mypy runs in strict mode
across `src`, `tests`, `bench` and `evals`.

The container is verified by running it, not by building it:

```bash
docker build -t semcache-gateway .
docker run --rm -p 8000:8000 --network semcache_default \
  -e SEMCACHE_REDIS__URL=redis://redis:6379/0 \
  -e SEMCACHE_SECURITY__DEV_API_KEY=local-dev-key semcache-gateway
```

2.29 GB, non-root, healthy in ~6 seconds, embedding weights baked at build time so it
needs no network at runtime (`HF_HUB_OFFLINE=1`).

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — request lifecycle, components, failure posture
- [Benchmarks](docs/BENCHMARKS.md) — numbers, method, and what is wrong with them
- [Runbook](docs/RUNBOOK.md) — rollout sequence, invalidation, alerts, incidents
- [Build guide](docs/BUILD_GUIDE.md) — build this from an empty directory, commit by commit
- [Decision records](docs/adr/) — why similarity alone cannot gate a hit, why savings is
  a per-request counterfactual, why Redis 8, why difficulty is learned, why the cache
  must never become a dependency

## Known limitations

Stated here rather than discovered later:

- **Semantic recall is 13.9%** on a deliberately adversarial paraphrase set with
  `all-MiniLM-L6-v2`. 0.92 is the only threshold reaching zero false hits. Most savings
  come from exact repeats and routing; a stronger embedding model is the highest-value
  improvement available, and `evals/calibrate.py` exists to re-measure after a swap.
- **The counterfactual measures avoided spend, not avoided spend at equal quality.**
  Those are reported separately and never merged into one number.
- **Rate limiting and the latency guard are in-process**, so with N replicas the
  effective limit is N×. Hard quota enforcement belongs in a gateway or service mesh.
- **Pricing is unverified.** `config/pricing.yaml` ships placeholder rates.
- **No streaming.** A token-streaming endpoint would need a second provider method and
  a different caching strategy.

## Licence

MIT
