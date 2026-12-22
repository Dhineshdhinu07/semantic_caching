# Build guide

How to build this project from an empty directory, in order, with a commit history that
reads like the work actually happened.

The order below is **sequential and dependency-ordered** — each phase compiles and
tests green before the next begins. Nothing is stubbed and finished later.

**Before you start, read the two rules that shape everything:**

1. *Contracts before implementations.* Phases 2–3 define protocols for every subsystem.
   Every later phase depends on the protocol, never on another implementation. This is
   what makes the cache testable with no Redis, routing testable with no provider, and
   the whole gateway runnable with no API key.
2. *Measure, never assert.* Any number that ends up in the README comes from a script in
   `evals/` or `bench/` that you can re-run. Phase 15 exists because of this rule, and it
   is where the project's most interesting bugs were found.

---

## Prerequisites

```bash
brew install uv docker git node     # or your platform's equivalent
```

You need Docker running (Redis + Postgres), Node 18+ (the dashboard), and `uv`.
Python itself is installed by `uv` — do not rely on the system Python.

---

## Phase 0 — Repository and tooling

> **Commit 1** · `chore: scaffold uv project with src layout and strict tooling config`
> **Commit 2** · `ci: add Makefile, pre-commit hooks and GitHub Actions pipeline`

```bash
mkdir semantic-caching && cd semantic-caching
git init -b main
echo "3.12" > .python-version
uv python install 3.12
```

**Pin Python 3.12, not whatever is on the machine.** `torch` and `sentence-transformers`
wheel coverage on very new Python versions is a gamble, and a reproducible interpreter
is worth more than a newer one.

Create `pyproject.toml` with a `src/` layout, hatchling, and tooling config in the same
file. The lint rules that matter are not the defaults:

```toml
[tool.ruff.lint]
select = ["E","W","F","I","N","UP","B","C4","SIM","TID","RUF",
          "ASYNC",  # await correctness
          "S",      # security (bandit)
          "DTZ",    # naive datetimes — the cause of real production bugs
          "T20",    # no stray print()
          "RET","PTH"]

[tool.mypy]
strict = true
warn_unreachable = true
files = ["src", "tests", "bench", "evals"]
```

Then the `Makefile` (`make check` must run *exactly* what CI runs, or CI becomes a
surprise), `.pre-commit-config.yaml`, and `.github/workflows/ci.yml`.

```bash
uv sync --all-extras
make check     # must be green before you commit
```

**Checkpoint:** lint, strict mypy and one smoke test all pass.

---

## Phase 1 — Configuration, errors, logging

> **Commit 3** · `feat(core): typed settings, error hierarchy and structured logging`

Three files that everything else leans on.

`src/semcache/config.py` — every knob declared and validated. Nothing anywhere else
reads `os.environ`. Nested env vars via `SEMCACHE_SECTION__FIELD`.

The part worth copying is the production guard:

```python
def model_post_init(self, __context: object) -> None:
    if self.app.env is Environment.PROD:
        if self.security.dev_api_key is not None:
            raise ValueError("security.dev_api_key must not be set when app.env=prod")
        if not self.security.auth_enabled:
            raise ValueError("security.auth_enabled must be true when app.env=prod")
```

A bootstrap key left enabled in production is an incident. Making it a *construction*
failure means it cannot be deployed, rather than being caught by a code review.

`src/semcache/errors.py` — every error carries a stable `code` and its own
`status_code`, so the API layer needs one generic handler instead of per-route
try/except.

`src/semcache/logging.py` — structlog, JSON in production. The request id lives in a
`ContextVar`, so every log line downstream carries it without being threaded through
call signatures.

> **Trap:** when stdlib logging also renders, structlog's processor chain must end in
> `ProcessorFormatter.wrap_for_formatter`, **not** a renderer. Ending it with a renderer
> prints every line twice, once nested inside the other. I shipped that bug and fixed it
> in phase 13.

---

## Phase 2 — Domain types and subsystem contracts

> **Commit 4** · `feat(core): shared domain types and subsystem contracts`

This is the most important phase, and the one that is tempting to skip.

`src/semcache/types.py` holds the nouns every subsystem agrees on: `QueryRequest`,
`QueryResponse`, `CacheTier`, `ModelTier`, `RouteReason`, `Usage`.

Note one field on `QueryResponse`:

```python
cost_usd: float
baseline_cost_usd: float   # what the naive policy would have paid
```

Carrying both, per request, is what makes "we saved 91%" a subtraction over measured
rows instead of an estimate. Decide this now; retrofitting it later means recomputing
history you no longer have.

Then one `base.py` per package, each a `Protocol`:

| File | Protocol | Says |
|---|---|---|
| `providers/base.py` | `LLMProvider` | raises only semcache errors, never raw SDK errors |
| `embeddings/base.py` | `Embedder` | must not block the event loop |
| `cache/base.py` | `CacheBackend`, `Verifier`, `AdmissionPolicy` | may raise; callers must degrade |
| `telemetry/base.py` | `TelemetrySink`, `CostCalculator` | `record()` never blocks, never raises |

`cache/base.py` also holds `normalize_query` and `exact_key`. Normalization is
deliberately conservative — lowercase, collapse whitespace, strip trailing punctuation.
It does **not** stem or drop stopwords; that would merge questions whose meanings
differ, which is the semantic tier's job to judge and the gate's job to check.

Put `tenant_id`, `corpus_version` and `prompt_version` **inside the key**. A corpus
reindex then invalidates by construction, with no sweep to run.

---

## Phase 3 — Model catalogue

> **Commit 5** · `feat(routing): model catalogue and pricing registry`

`config/pricing.yaml` holds per-million-token rates and the `baseline_model`.
**Tariffs are config, never code** — a stale constant silently corrupts every cost
figure on the dashboard, and correcting a price must not need a deploy.

`src/semcache/routing/registry.py` loads it. One subtlety that a test caught:

> The registry is **provider-scoped**. Only the active backend's models are routable,
> while the baseline model is retained for cost accounting even when it belongs to a
> different provider. Without that split, `cheapest(LARGE)` returned a Gemini model
> while running on the mock backend.

Write the test first and watch it fail; it is a two-line bug that is invisible by
inspection.

---

## Phase 4 — Coalescing, API primitives, infrastructure

> **Commit 6** · `feat(core): single-flight request coalescing`
> **Commit 7** · `feat(api): wire schemas, authentication, PII detection and middleware`
> **Commit 8** · `build: compose stack, production Dockerfile and env template`

**Single-flight** (`singleflight.py`). When a popular question arrives 200 times in the
second before its answer is cached, a naive gateway makes 200 upstream calls. The leader
runs as its own `asyncio.Task` and waiters `await asyncio.shield(task)`, so the first
client to hang up cannot tear down work the others need.

**API primitives.** Wire schemas separate from internal dataclasses. Auth compares key
*hashes* in constant time, and a rejection never distinguishes "unknown" from "revoked"
— that difference is a key-enumeration oracle.

PII detection is biased toward false positives, with one exception: card matches are
Luhn-checked, or every 16-digit order number makes order-status questions uncacheable.

Middleware order matters and is the opposite of what you write:

```python
# Starlette runs the LAST-added middleware outermost.
app.add_middleware(RateLimitMiddleware, ...)      # innermost
app.add_middleware(ConcurrencyLimitMiddleware, ...)
app.add_middleware(RequestContextMiddleware)      # outermost
```

Request identity must be outermost, or a shed request has no id to report.

**Infrastructure.** Before writing the Redis backend, *verify the assumption*:

```bash
docker run -d --name probe -p 63799:6379 redis:8-alpine
docker exec probe redis-cli MODULE LIST
docker exec probe redis-cli FT.CREATE idx:probe ON HASH PREFIX 1 p: \
  SCHEMA tenant TAG corpus TAG embedding VECTOR HNSW 6 \
  TYPE FLOAT32 DIM 4 DISTANCE_METRIC COSINE
docker rm -f probe
```

`OK` means the search module ships in core and you do not need `redis-stack`. Five
minutes here saves a rewrite.

> **Trap:** RediSearch refuses `FT.CREATE` on any database but 0. Validate the Redis
> URL in config, or you get "Cannot create index on db != 0" at runtime, which reads
> like a permissions problem.

---

## Phase 5 — Evaluation dataset (yes, before the cache)

> **Commit 10** · `test(evals): golden dataset for cache precision, recall and routing`
> **Commit 11** · `test(bench): HTTP load generator`
> **Commit 12** · `test(evals): cache-safety and routing quality runner`

Write the evaluation set **before** the thing it evaluates. It is the specification.

`evals/datasets/golden.yaml` has question groups, each with paraphrases that *should*
hit and `must_not_match` entries that *must not*. The near-misses are the point — each
is written to sit as close as possible to its canonical while having a different
correct answer:

```yaml
- id: refund-window
  canonical: "What is the refund policy for orders over $500?"
  paraphrases: ["what's the refund policy on orders above $500?", ...]
  must_not_match:
    - "What is the refund policy for orders over $50?"     # number
    - "What is the refund policy for orders under $500?"   # comparative
    - "What is the exchange policy for orders over $500?"  # topic
```

> **Trap I hit:** a `must_not_match` that is another group's canonical *should* hit that
> group's entry. Counting it as a false hit measures a flaw in your dataset. Filter
> those out in the runner.

The load generator uses a repeated head plus a unique long tail. Uniformly random
unique queries would report a 0% hit rate and prove nothing; real traffic repeats.

---

## Phase 6 — Embeddings

> **Commit 13** · `feat(embeddings): local sentence-transformers with a hash fallback`
> **Commit 14** · `fix(config): calibrate the similarity threshold to the embedding backend`

Two backends. `SentenceTransformerEmbedder` loads lazily behind a double-checked lock
and runs every encode in a thread pool — `encode()` is blocking CPU work and will stall
the event loop. **Measure** the model's real output width from a probe encode rather
than trusting `get_sentence_embedding_dimension()`; truncation and custom pooling make
those disagree, and it is the stored width that matters.

`HashEmbedder` is feature hashing over word tokens *and* character trigrams, with two
personalized blake2b digests. **Never Python's `hash()`** — it is salted per process, so
two workers produce different vectors for the same text. Write a subprocess test that
runs under two `PYTHONHASHSEED` values and asserts byte-identical output; nothing
in-process can catch that regression.

### The bug worth knowing about

Measure your embedder's actual cosine distribution before trusting a threshold:

> `HashEmbedder` puts paraphrases at ~0.75. The default threshold was 0.92. The semantic
> tier therefore **never hit** on the hash backend — which is what every unit test and
> the keyless demo run on. The headline feature was silently dead in exactly the mode
> you would demo it in.

Fix it in config, not by hand-waving:

```python
DEFAULT_BACKEND_THRESHOLDS = {"sentence_transformers": 0.92, "hash": 0.70}

def calibrated(self) -> Settings:
    if "similarity_threshold" in self.cache.model_fields_set:
        return self          # an explicit value always wins
    ...
```

A threshold is a property of the **embedding space**, not of the cache.

---

## Phase 7 — Providers

> **Commit 15** · `feat(providers): mock and Gemini backends behind a resilience wrapper`

`MockProvider` must be **deterministic, not random**: same prompt, same answer; failures
hash-bucketed so they recur; confidence straddling the escalation threshold so the
escalation policy can be tested against a real signal. Your whole test suite and your
keyless demo depend on this, so it is not a stub.

`ResilientProvider` wraps any provider: timeout, retries with **full jitter** on
retryable errors only, and a circuit breaker whose half-open state admits a *bounded*
number of probes under concurrency — otherwise a burst of 50 requests sends 50 probes at
an already-sick upstream.

`GeminiProvider` **duck-types SDK errors** rather than importing them, so the module
imports with no SDK present and survives a transport change. Two details that cost real
money if missed:

- **Thinking tokens bill at output rates.** Add `thoughts_token_count` to output tokens
  or every reasoning-model request is under-costed on your dashboard.
- **Never put `str(exc)` in an error message.** An upstream 400 can echo the request
  body, and prompt text must not reach your logs. Build messages from exception type and
  status only, and write a test for it.

---

## Phase 8 — Routing

> **Commit 16** · `feat(routing): cost-aware router with learned difficulty and escalation`

The classifier must be **explainable**: `components` sums to the score, so the
dashboard's "why this model" panel is arithmetic rather than hand-waving. Tune weights
until easy and hard corpora clear their thresholds with margin, then write a test
asserting the margin *stays* above a floor — otherwise scores drift onto a boundary and
tiers start flapping.

**Neighborhood difficulty** is the idea worth having. Ask the vector index how the *k*
nearest past queries actually went. Inject the search function rather than importing the
cache, so routing stays decoupled. Return `None` with insufficient history — never a
fabricated number.

Three judgement calls, each with a reason:

- **The latency guard steps down exactly one tier**, not to the smallest. A large→small
  drop on a hard query yields an answer weak enough to escalate, landing back on the
  large model having paid for both.
- **The budget guard degrades between 1.0× and 1.5×, then refuses.** An overrun is
  usually a traffic spike, and cutting a customer off mid-incident is worse than a few
  dollars — but past 1.5× the degraded path is clearly not converging.
- **The escalation ceiling is enforced on the *projected* rate**, with smoothing priors.
  Enforcing after the fact spends the money first; without priors the first escalation
  in a cold window reads as 100% and jams the breaker shut permanently.

---

## Phase 9 — The cache

> **Commit 18** · `feat(cache): three-tier cache behind a verification gate`

L0 in-process LRU → L1 Redis exact hash → L2 Redis HNSW vector search.

`RedisBackend` stores entries as hashes with **native per-key TTL**, so eviction is
Redis's job. Every KNN query is filtered by tenant and corpus:

```
(@tenant:{...} @corpus:{...})=>[KNN $k @embedding $vec AS dist]
```

Cross-tenant retrieval is a security incident, not a cache miss. Assert it in a test.

Every redis-py failure becomes `CacheUnavailableError`, and `CacheManager` catches it,
logs **once per outage**, and returns a miss. A dead Redis must not emit a log line per
request.

### `verify.py` — the file that justifies the project

Write the adversarial test first: near-miss pairs that must be rejected, paraphrase
pairs that must pass. Then make it green. Checks: numbers, comparatives, entities,
negation, temporal — and, after phase 15 finds them, interrogative and qualifiers.

> **The mistake I made:** my first interrogative check rejected *one-sided* features —
> where one query declares an answer-kind and the other doesn't. That broke three
> genuine paraphrases ("How much does shipping cost" vs "What is the shipping cost").
> **Reject only when both sides declare a feature and they differ.** The asymmetry is
> the whole design.

Build **shadow mode** now, not later: find the hit, record it, return a miss anyway. It
is how an operator measures their own false-hit rate before enforcing.

---

## Phase 10 — Storage and telemetry

> **Commit 19** · `feat(telemetry): cost accounting, metrics and a non-blocking sink`

Money is `Decimal` with `ROUND_HALF_UP`, `NUMERIC(12,8)` in Postgres, float only at the
API boundary. Write a test that sums a million one-nanodollar costs and asserts an exact
total. Accumulated float error in a number anyone quotes is not acceptable.

Prometheus collectors go on a **dedicated registry**, never the global default, which
double-registers under reload. And:

> **Do not put `tenant_id` in a label.** Unbounded label cardinality is how a Prometheus
> falls over. Gate it behind an explicit opt-in and write a test asserting 50 tenants
> produce exactly one series.

`BatchingTelemetrySink.record()` must never block: a full queue drops the oldest record
and counts it. Make `request_id` the primary key and `bulk_insert` an
`ON CONFLICT DO NOTHING`, so a sink retry cannot double-count spend.

```bash
uv run alembic upgrade head
```

---

## Phase 11 — Wiring it together

> **Commit 20** · `feat(api): wire the pipeline, routes and application factory`
> **Commit 21** · `build: test database, make targets and compose init`

`deps.py` builds every component once. Construction order is a dependency, not a
preference: the embedder's width decides the Redis index width, and the provider backend
decides which models are routable.

> **Trap:** namespace the vector index by **embedder identity**, not just width. Two
> backends can share 384 dimensions while producing completely different vector spaces.
> Reusing one index across them yields silently meaningless similarity scores — far
> worse than a cache miss.

`pipeline.py` is where the claims are produced. Four decisions:

1. **Measure latency end-to-end here**, not from the provider. A provider reports its
   successful attempt, so after a retry it understates what the client experienced — and
   your p95 is a claim about the client's experience.
2. **Embed once**, and reuse the vector for the cache lookup, the difficulty oracle and
   the cache write.
3. **Validate a pinned model at the API layer**, so a client typo is a 400 rather than a
   500 that pages whoever owns 5xx alerts.
4. **Telemetry is fire-and-forget** with the exception swallowed.

---

## Phase 12 — Dashboard

> **Commit 22** · `feat(dashboard): React + Vite observability SPA`

React 18 + TypeScript strict + Vite 5 (Vite 6 needs Node 20) + recharts. Every panel
owns exactly one endpoint with its own skeleton, error and retry, so one dead endpoint
cannot blank the page.

Make the API honest about gaps:

> An idle bucket has no hit ratio and no p95. Returning `0` draws a crash to zero and
> makes a quiet gateway look like a broken one. Return `null`, and type it
> `number | null`. Making that type nullable immediately surfaced four call sites that
> were silently coercing.

Demo mode must engage only when every endpoint is unreachable, and its banner must be
non-dismissable. Generated figures never render without saying they are generated.

---

## Phase 13 — End-to-end verification

Start the gateway and prove each tier by hand before trusting any dashboard:

```bash
curl -s -X POST localhost:8000/api/v1/query -H 'X-API-Key: local-dev-key' \
  -H 'Content-Type: application/json' \
  -d '{"query":"What is the refund policy for orders over $500?"}' -D - | grep -i x-cache
# miss

# same question again              → local
# "whats the refund policy on orders above $500"  → semantic
# "...for orders over $50?"         → miss   ← the gate working
```

That last line is the project. If it returns `semantic`, your gate is broken and no
benchmark number means anything.

---

## Phase 14 — Design pass

Run a design skill over the dashboard rather than hand-styling it. A dashboard is an
**app screen**, not a landing page: no hero, no fold, no word budget. Density is the
design — controls 32–40px, tables before cards, accent colour reserved for the primary
action and current state, figures in tabular numerals, and four states (loading, empty,
error, full) for every region that loads data.

---

## Phase 15 — Measure, and fix what the measurement finds

> **Commit 23** · `feat(cache): harden the verification gate, and calibrate on evidence`

This phase found more real bugs than any other. Run everything:

```bash
uv run python evals/run.py          # precision, recall, routing accuracy
uv run python evals/calibrate.py    # threshold sweep, gate on vs off
uv run python bench/load.py --requests 400 --concurrency 16
uv run python bench/load.py --requests 400 --concurrency 16 --no-cache-baseline
```

What the first honest run told me:

| Finding | Response |
|---|---|
| 64 of 73 probes returned 429 | The rate limiter was *working*. The harness needed headroom, not the limiter loosening. |
| Precision 0.919 — three false hits | Two were real gate gaps (`maximum` vs `default`, `how long` vs `how many times`). One was a dataset flaw. |
| Recall 13.9% | Real, and reported rather than buried. |

Always run the **control**. One run with the cache on, one with `--no-cache-baseline`,
and the two mechanisms separate cleanly: routing 64.6%, caching a further 26.6.

`evals/calibrate.py` sweeps thresholds offline against the real embedder with the gate
on and off. That table is the empirical case for the gate's existence: at 0.92 it
eliminates all six false hits at zero cost to recall.

---

## Phase 16 — Documentation

> **Commits 9, 17, 24** · architecture, ADRs, runbook, README

Write ADRs for decisions that were not obvious, and record **what you gave up**, not
only what you chose. The runbook leads with the rollout sequence, because the dangerous
way to ship a semantic cache is to turn it on and hope.

Put the limitations in the README. Stating that semantic recall is 13.9% is stronger
than omitting it, because anyone competent will find it in ten minutes and then doubt
every other number.

---

## Final checklist

```bash
make check                        # lint + strict types + 560 unit tests
make up && make test-all          # integration against real Redis and Postgres
uv run python evals/run.py        # precision must be 1.000
docker build -t semcache .        # multi-stage, non-root, weights baked
cd dashboard && npm run build
```

**Production-grade means:** it degrades instead of failing, it refuses to start
misconfigured, every number it reports can be reproduced by a command in the repo, and
its limitations are written down.

## What I would do differently

- **Write the eval harness before the cache.** I was lucky the order worked out; running
  it earlier would have caught the threshold/backend mismatch on day one.
- **Treat "verify the assumption" as a build step.** The five-minute Redis probe and the
  cosine-distribution measurement each prevented a rewrite.
- **Resist one shared mutable config value.** The similarity threshold looked like a
  single number and turned out to be a per-embedding-space property. Most "simple
  constants" in this project were secretly dependent on something.
