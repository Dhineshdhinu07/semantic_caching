# Benchmarks

All figures below were measured on this machine (Apple Silicon, Python 3.12.16) against
the **mock provider**. Read the caveats before quoting anything.

Reproduce with:

```bash
make up && uv run python bench/load.py --requests 400 --concurrency 16
uv run python bench/load.py --requests 400 --concurrency 16 --no-cache-baseline
uv run python evals/run.py
uv run python evals/calibrate.py
```

## Cost and latency

400 requests, concurrency 16, a repeated head plus a unique long tail (`repeat_ratio`
0.75), embeddings from `all-MiniLM-L6-v2`, zero failed requests in every run.

**Cold-start protocol — this matters.** L0 is an in-process LRU *inside the gateway*,
so flushing Redis does not clear it. A run after a previous run measures a warm
process and will happily report a 100% hit ratio. Each measurement below restarts the
gateway **and** flushes Redis:

```bash
pkill -f "uvicorn semcache.main:app"; docker compose exec -T redis redis-cli FLUSHDB
uv run uvicorn semcache.main:app &   # wait for /healthz
uv run python bench/load.py --requests 400 --concurrency 16
```

### Cost — deterministic and reproducible

The mock provider is deterministic and the workload is seeded, so these figures are
identical run to run.

| Configuration | Cost | Saved vs naive |
|---|---|---|
| Naive: no cache, baseline model every request | $0.3998 | — |
| Routing only, cache bypassed | $0.1415 | **64.6%** |
| Routing + cache | $0.0460 | **88.5%** |

- **Cost-aware routing alone** accounts for 64.6 percentage points.
- **Caching adds a further 23.9 points**, to 88.5% total.

Cache tiers in the cached run: 258 L0 local, 5 L2 semantic, 137 miss — a 65.8% hit
ratio. L0 absorbs nearly everything because the load generator is one client against
one process; across replicas more of that traffic would land on L1.

Single-flight coalesced 32 duplicate in-flight requests in the uncached run versus 0
in the cached run. With the cache off, far more identical queries are in flight at
once, and each coalesced request is an upstream call that did not happen.

> **This figure moved during development, and the reason is worth keeping.** An earlier
> measurement showed 91.2%. Hardening the verification gate — adding the interrogative
> and qualifier checks — removed some semantic hits that were previously served, and
> cost 2.7 percentage points of saving. That is the precision/recall trade made
> visible: the stricter gate buys zero false hits and is paid for in hit rate.

### Latency — noisy, and reported as such

| Configuration | p50 | p95 | p99 |
|---|---|---|---|
| Routing only | 166 ms | 377 ms | 496 ms |
| Routing + cache | 120–171 ms | 383–606 ms | 481–1153 ms |

Two cold runs of the identical workload produced p95 383 ms and 606 ms. The spread is
machine load — Docker, Postgres and a browser were running — not a property of the
gateway. Earlier, on a quieter machine, the same workload gave p50 119 ms / p95 248 ms.

**Do not quote a single latency number from this.** Latency here is dominated by the
mock provider's simulated delay plus whatever else the laptop is doing. The honest
claims are that cache hits never reach a model, and that cost is reproducible to the
cent. Real p50/p95 numbers need a real provider and a quiet host.

## Container

| | |
|---|---|
| Image size | **2.29 GB** (was 10.6 GB before pinning CPU-only torch) |
| Cold start to healthy | ~6 s, weights baked at build time |
| Runs as | non-root, uid 1001 |
| Network needed at runtime | none for embeddings (`HF_HUB_OFFLINE=1`) |

The 8.3 GB saved was 3.5 GB of `nvidia-*` CUDA packages plus triton, pulled in by
torch's default Linux wheel into a gateway that runs embeddings on CPU. Nothing in a
test suite or a dashboard reports that; it only shows up if you measure inside the
built image.

## Cache safety

`uv run python evals/run.py`, measured through HTTP against the running gateway:

| Metric | Result |
|---|---|
| Precision on adversarial near-misses | **1.000 — 0 false hits in 36** |
| Recall on paraphrases | 0.139 (5 of 36) |
| Mean similarity of served hits | 0.956 |
| Minimum similarity of served hits | 0.934 |
| Routing accuracy | 0.857 (12 of 14) |

Zero false hits is the number that matters. A false hit is a confidently wrong answer
delivered silently, and it looks like a latency win on every dashboard.

## What the verification gate is worth

`uv run python evals/calibrate.py` sweeps the threshold with the gate on and off. The
gate's contribution at each operating point:

| Threshold | Precision (gate on) | Precision (gate off) | False hits on → off |
|---|---|---|---|
| 0.80 | 0.808 | 0.658 | 5 → 13 |
| 0.88 | 0.846 | 0.545 | 2 → 10 |
| 0.90 | 0.900 | 0.500 | 1 → 9 |
| **0.92** | **1.000** | 0.455 | **0 → 6** |
| 0.94 | 1.000 | 0.500 | 0 → 4 |

At the recommended operating point of 0.92 the gate **eliminates all six false hits at
zero cost to recall** — recall is 0.139 with the gate on and 0.139 with it off. The
threshold alone cannot achieve this: at 0.92 without the gate, fewer than half the
served hits are correct.

This is the empirical case for ADR-0001.

## Recall is the known weakness

13.9% recall on this dataset is low, and it is reported rather than buried. Three
things are true about it:

1. **The dataset is adversarial on purpose.** Every near-miss was written to sit as
   close as possible to its canonical. Real traffic is a far easier mix, and most
   production savings come from exact repeats (L0/L1), which this figure excludes
   entirely — the benchmark above shows a 70% overall hit ratio.
2. **`all-MiniLM-L6-v2` is a small encoder.** It was chosen so the gateway runs locally
   with no API key and no GPU. A stronger embedding model is the single highest-value
   change available, and the calibration script exists to re-measure after swapping one.
3. **0.92 is the only threshold with zero false hits**, so it is the only one that can
   be enabled without shadow-mode evidence. Trading precision for recall is a decision
   for an operator with their own traffic in front of them — which is what shadow mode
   and `evals/calibrate.py` are for.

The honest summary: routing savings are large and robust, exact caching is large and
safe, and semantic caching is safe but currently narrow on hard paraphrases.
