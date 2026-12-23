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
0.75), embeddings from `all-MiniLM-L6-v2`, zero failed requests in both runs.

| Configuration | Cost | Saved vs naive | p50 | p95 | p99 |
|---|---|---|---|---|---|
| Naive: no cache, baseline model every request | $0.3998 | — | — | — | — |
| Routing only, cache bypassed | $0.1415 | **64.6%** | 138.6 ms | 296.8 ms | 351.1 ms |
| Routing + cache | $0.0352 | **91.2%** | 119.4 ms | 248.0 ms | 352.1 ms |

Decomposition — the two mechanisms are separable, which is the point of running the
control:

- **Cost-aware routing alone** accounts for 64.6 percentage points.
- **Caching adds a further 26.6 points**, to 91.2% total.
- **p95 latency fell 16.4%** (296.8 → 248.0 ms); p50 fell 13.9%.

Cache tier distribution in the cached run: 279 L0 local, 1 L1 exact, 120 miss — a 70%
hit ratio. L0 absorbs nearly everything because the load generator is a single client
hitting one process; across replicas more of that traffic would land on L1.

Single-flight coalesced 38 duplicate in-flight requests in the uncached run versus 1 in
the cached run. That is the mechanism working as designed: with the cache off, far more
identical queries are in flight simultaneously, and each coalesced request is an
upstream call that did not happen.

### Caveats, because these numbers are only worth their method

- **Latency is against the mock provider**, whose delay is simulated. The *relative*
  improvement is meaningful — the same gateway code path, the same workload, one
  variable changed — but absolute p50/p95 against Gemini will be dominated by real
  network and inference time.
- **Cost is real arithmetic**, not simulated: actual token counts priced through
  `config/pricing.yaml`. It is only as accurate as that file, whose rates are
  placeholders until verified against Google's current pricing page.
- The workload's repeat ratio sets the ceiling on cache savings. At 0.75 it is
  deliberately favourable; a workload of entirely unique questions would show routing
  savings only.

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
