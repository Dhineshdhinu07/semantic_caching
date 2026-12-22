# Runbook

Operational guide for running `semcache-gateway` in production.

## Rolling it out safely

Do not turn the semantic tier on and hope. The sequence that does not burn you:

1. **Deploy with `SEMCACHE_CACHE__SEMANTIC_ENABLED=false`.** Exact caching (L0/L1) is
   risk-free: identical normalized text, identical answer. Confirm cost and latency
   improve and nothing else changes.
2. **Enable shadow mode**: `SEMCACHE_CACHE__SEMANTIC_ENABLED=true` and
   `SEMCACHE_CACHE__SHADOW_MODE=true`. Semantic candidates are found and logged but
   never served. Let it run on real traffic for a day or more.
3. **Measure the false-hit rate** from the recorded shadow hits. Sample them and judge
   whether the cached answer would in fact have been correct. This is manual, and it is
   the step people skip.
4. **Tune the threshold** on that evidence, then run `uv run python evals/run.py`.
   Precision must be 1.0 on the near-miss set before you proceed.
5. **Turn shadow mode off.** Watch `semcache_verification_rejects_total` and the error
   rate for the first hour.

Rolling back is a config change, not a deploy: set `SHADOW_MODE=true` again, or
`SEMANTIC_ENABLED=false`.

## Invalidation

**After a RAG corpus reindex, bump the corpus version.** Cached answers were generated
against the old documents and are now potentially wrong.

```bash
SEMCACHE_CACHE__CORPUS_VERSION=v2
```

The version is part of the cache key, so every prior entry becomes unreachable at once
and expires on its own TTL. There is no sweep to run and no window where mixed answers
are served. Do the same with `PROMPT_VERSION` after changing the system prompt.

Targeted invalidation, when you only need one answer gone:

```bash
curl -X POST localhost:8000/api/v1/admin/invalidate \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"key": "<cache-key>"}'
```

## Alerts worth having

| Condition | Why it matters |
|---|---|
| `semcache_verification_rejects_total` rate spikes | Threshold drifted, or a new query shape is confusing the gate |
| Cache hit ratio drops sharply | Redis evicting under memory pressure, or a corpus-version bump nobody announced |
| `semcache_circuit_state` != closed | Upstream provider is failing; requests are being shed |
| Escalation rate at its ceiling | Cheap model is underperforming; cost is climbing toward baseline |
| p95 latency up with hit ratio flat | Usually the embedder or Redis, not the model |
| Spend rate vs daily budget | Budget guard will start forcing the cheap tier |

Hit ratio alone is a bad alert. A cache serving wrong answers has an excellent hit ratio.

## Common incidents

### Cost suddenly climbed

Check, in order: hit ratio (did caching stop working?), escalation rate (is the cheap
model failing?), model mix (did the budget or latency guard flip?), and whether someone
bumped `corpus_version` — a bump empties the cache by design and spend returns to
baseline until it refills. The dashboard's actual-vs-baseline chart separates these.

### Users report a wrong answer

1. Get the request id from the response's `X-Request-ID` header.
2. Find the row in `request_records`: it has the cache tier, similarity and model.
3. If `cache_tier = 'semantic'`, you have a false hit. Invalidate that key immediately,
   then re-enable shadow mode while you tune.
4. Add the query pair to `evals/datasets/golden.yaml` as a `must_not_match`, so this
   specific failure can never silently return.

### Redis is down

Nothing to do for availability — requests serve uncached, cost rises to baseline,
`semcache_cache_errors_total` climbs. Restore Redis; the cache refills itself. Do not
restart the gateway for this.

### Postgres is down

Requests are unaffected. Telemetry buffers in memory and spills to disk if
`sink_spill_path` is set. The dashboard goes stale. Records queued beyond the buffer
are dropped and counted — accepted, because telemetry must never apply backpressure to
a user request.

### Memory climbing on the gateway

The in-process LRU (`local_max_entries`) and the embedding model are the two consumers.
The model is a fixed ~90MB. If it is the LRU, lower the entry cap. Note the model is
loaded per process, so running multiple uvicorn workers in one container multiplies it —
which is why the image runs one worker and scales by replica.

## Capacity notes

- **Embedding is the hot-path CPU cost.** ~2-5ms per query on CPU for MiniLM. It runs in
  a thread pool; raise `embedding.max_workers` before adding replicas.
- **Redis memory** ≈ entries x (answer bytes + 4 x dimensions bytes + overhead). At 384
  dims that is ~1.5KB of vector per entry plus the answer text.
- **`maxmemory-policy allkeys-lru`** is set deliberately. A cache should shed entries
  under pressure, not refuse writes or run out of memory.

## Keys and secrets

The provider API key is read from `SEMCACHE_PROVIDER__API_KEY` and never logged. Tenant
API keys are stored as SHA-256 hashes; the plaintext exists only in the inbound header.
Rotating a tenant key means inserting the new hash and deleting the old row — there is
no key material to migrate.

`SEMCACHE_SECURITY__DEV_API_KEY` is refused at startup when `APP__ENV=prod`. That is a
hard constructor failure, not a warning.
