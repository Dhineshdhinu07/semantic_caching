# semcache-gateway

Semantic caching and cost-aware model routing for RAG services.

This sits between a RAG app and the LLM. It tries hard not to call the model at all. When
it has to, it picks the cheapest one that can actually answer the question, and it records
what every request cost against what it would have cost without any of this.

![Dashboard: $3.95 saved over 24 hours against a $4.66 no-cache baseline, 53.6% cache hit ratio, p95 290ms](docs/images/dashboard.png)

That shaded band is the whole product: the gap between what you spent and what you would
have spent. Figures are live from the gateway, served at `/dashboard`.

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

## What it saves

400 requests, concurrency 16, local `all-MiniLM-L6-v2` embeddings, mock provider, cold
start before every run. Method and caveats in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Setup | Cost | Saved |
|---|---|---|
| No cache, big model every time | $0.3998 | |
| Routing only | $0.1415 | 64.6% |
| Routing plus cache | $0.0460 | 88.5% |

Routing does most of the work at 64.6 points. Caching adds another 23.9. Those numbers
are reproducible to the cent, because both the workload and the mock provider are seeded.

The number I care about more: zero false hits across 36 adversarial near-misses.

I left latency out of the headline on purpose. Two identical cold runs gave p95 of 383ms
and 606ms, which tells you about my laptop rather than about the gateway, and most of it
is the mock provider's fake delay anyway. The honest version is simpler: cache hits never
touch a model.

## The part that's actually hard

These two questions sit at roughly 0.94 cosine similarity:

> What is the refund policy for orders over $500?
>
> What is the refund policy for orders over $50?

Different answers. Any threshold loose enough to catch real paraphrases will serve one of
these for the other, and it will look fine on every dashboard you have, because a wrong
answer delivered fast is indistinguishable from a right answer delivered fast.

That's why the threshold isn't the last word here. Anything that clears it then has to
survive a set of cheap deterministic checks on the two questions: numbers, comparatives
(over vs under), named entities, negation, dates, what kind of answer is being asked for
(how *long* vs how *many times*), and qualifiers (maximum vs default).

![Four curl calls against the gateway: the same question returns miss then local, a paraphrase returns semantic at 0.9694 similarity, and the $50 variant is correctly rejected by the gate](docs/images/cache-tiers.gif)

All four tiers in one sitting, and those are real response headers from a running
gateway. The last one is the one that matters: same shape of question, one number
changed, and the gate refuses to reuse the answer.

Here's what that buys, measured by `evals/calibrate.py`:

| Threshold | Precision with the gate | Without it | False hits |
|---|---|---|---|
| 0.90 | 0.900 | 0.500 | 1 → 9 |
| 0.92 | 1.000 | 0.455 | 0 → 6 |

At the threshold I ship, the gate removes every false hit and costs nothing in recall.
Tightening the threshold alone cannot do that.

Before you turn any of this on against real traffic there's shadow mode, which finds
the hit, writes down what it would have served, and then returns a miss anyway. Run it for
a day, look at what it would have done, and only then enforce.

## Routing

A query gets a complexity score between 0 and 1 from features you can read off: length,
question type, reasoning markers, how many sub-questions it has, context size, entity
density. On my tuning corpora the easy questions top out at 0.128 and the hard ones bottom
out at 0.789, against tier thresholds of 0.35 and 0.70. There's a test that keeps that gap
above 0.40 so scores can't drift onto a boundary and start flapping between tiers.

The bit I'm actually pleased with is the difficulty signal. Before routing, the
router asks the same vector index the cache already maintains how the ten most similar
past questions went, and how often the cheap model's answer had to be escalated. You get a
difficulty signal learned from your own traffic, on infrastructure you already paid for.
With no history it returns nothing rather than inventing a number.

![Latency, model mix and routing health: p50 109ms, p95 290ms, 8.5% escalation across 2,179 routed requests](docs/images/dashboard-routing.png)

Three guards sit on top of that.

A tenant past their daily budget drops to the cheapest tier, and past 1.5x of it they get
refused outright. An overrun is usually just a busy day, and cutting someone off
mid-incident is worse than eating a few dollars. Past 1.5x the degraded path clearly isn't
converging, so that's where I stop being generous.

The latency guard steps down exactly one tier, never straight to the smallest. Drop a hard
question from the big model to the small one and you get an answer weak enough to escalate,
so you end up back on the big model having paid for both. Took me a while to see that.

The escalation ceiling is checked against the projected rate, not the actual one, because
checking afterwards means the money is already gone. It carries smoothing priors too.
Without them the first escalation in a fresh window reads as 100% and jams the breaker shut
for good.

## Running it

No API key needed. The mock provider is deterministic and works offline.

```bash
make up          # redis + postgres, waits for health, creates the test database
make dev         # venv, dependencies, pre-commit hooks
make migrate
uv run uvicorn semcache.main:app --reload
```

```bash
curl -X POST localhost:8000/api/v1/query \
  -H 'X-API-Key: local-dev-key' -H 'Content-Type: application/json' \
  -d '{"query":"What is the refund policy for orders over $500?"}'
```

Ask it twice, then ask a paraphrase, then ask the `$50` version. That's the sequence in
the GIF above, and it's the whole project in four curls.

Dashboard at `/dashboard`, metrics at `/metrics`, OpenAPI at `/docs`. The dashboard asks
for a tenant key on first load and keeps it in `sessionStorage` for that tab only.

For real models, set `SEMCACHE_PROVIDER__BACKEND=gemini` and `SEMCACHE_PROVIDER__API_KEY`.
Check the rates in `config/pricing.yaml` first. They're placeholders, and a stale tariff
quietly corrupts every cost figure on the dashboard.

## How it's built

| | |
|---|---|
| Gateway | Python 3.12, FastAPI, async throughout |
| Cache | Redis 8 query engine, HNSW, cosine, filtered by tenant |
| Embeddings | sentence-transformers, locally, in a thread pool |
| Telemetry | Postgres via async SQLAlchemy, batched off the hot path |
| Metrics | Prometheus, on its own registry |
| Dashboard | React 18, TypeScript strict, Vite |

I picked Redis 8 after checking rather than assuming. `redis:8-alpine` ships the search
module in core, so `FT.CREATE ... VECTOR HNSW ... COSINE` returns OK on a stock container
and you don't need the redis-stack image.

## When things break

The cache is an optimization. It is never a dependency.

| What's down | What happens |
|---|---|
| Redis | Serves uncached. Logs once per outage, not once per request. Never a 5xx. |
| Postgres | Telemetry buffers, optionally spills to disk. Requests don't notice. |
| Provider | Timeout, jittered retry, circuit opens, fails fast with a typed error. |
| Embedder | L2 goes away. L0 and L1 keep serving. |
| At capacity | Sheds with a 503 and `Retry-After` instead of queueing work that will time out anyway. |

There's a test that injects a cache backend which always raises, and asserts requests still
succeed.

## Tests

```bash
make check       # lint, strict mypy, 575 unit tests, no infrastructure
make test-all    # adds 43 integration tests against real Redis and Postgres
uv run python evals/run.py        # cache precision and recall, routing accuracy
uv run python evals/calibrate.py  # threshold sweep, gate on and off
uv run python bench/load.py       # the cost table
```

Unit tests need no network, no Redis, no Postgres, no model download. mypy runs strict over
`src`, `tests`, `bench` and `evals`.

The container gets verified by running it, not by building it: 2.29 GB, non-root, healthy
in about six seconds, with embedding weights baked in at build time so it needs no network.

## Docs

- [Architecture](docs/ARCHITECTURE.md) covers the request lifecycle and failure behaviour
- [Benchmarks](docs/BENCHMARKS.md) has the numbers and what's wrong with them
- [Runbook](docs/RUNBOOK.md) is the rollout sequence, invalidation and alerts
- [Build guide](docs/BUILD_GUIDE.md) rebuilds the whole thing from an empty directory
- [Decision records](docs/adr/) explain the choices that weren't obvious

## What's wrong with it

Better you read this here than find it yourself in ten minutes.

Semantic recall is 13.9% on a deliberately nasty paraphrase set with MiniLM-L6-v2. The only
threshold that reaches zero false hits is 0.92, and at that height a lot of genuine
paraphrases don't clear it. Most of the saving in practice comes from exact repeats and
routing. A stronger embedding model is the obvious next move, and `calibrate.py` will
re-measure in about a minute once you swap one in.

The counterfactual measures money you didn't spend. It doesn't measure money you didn't
spend at equal quality. Those are different claims and I report them separately rather than
blending them into one friendlier number.

Rate limiting and the latency guard both live in-process, so N replicas means N times the
limit. Real quota enforcement belongs in a gateway or a service mesh, not here.

No streaming. A token-streaming endpoint would need a second provider method and a
different caching story entirely.

## Licence

MIT. See [LICENSE](LICENSE).
