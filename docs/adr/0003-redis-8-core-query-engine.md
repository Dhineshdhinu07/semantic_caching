# ADR 0003: Redis 8 core query engine for the vector tier

- Status: accepted
- Date: 2026-12-23

## Context

The L2 tier needs filtered approximate nearest-neighbour search: find the most similar
cached query **for this tenant and this corpus version**, in a few milliseconds, with
per-entry TTL.

Candidates: Redis with the search module, Postgres with pgvector, or a dedicated vector
database (Qdrant, Weaviate, Milvus).

## Decision

Redis 8, using the query engine that ships in the core image.

This was **verified rather than assumed**: `redis:8-alpine` reports Redis 8.12.2 with
`redisearch.so` loaded by default, and

```
FT.CREATE idx ON HASH PREFIX 1 p: SCHEMA tenant TAG corpus TAG
  embedding VECTOR HNSW 6 TYPE FLOAT32 DIM 4 DISTANCE_METRIC COSINE
```

returns `OK` on a stock container. No `redis-stack` image is required.

## Consequences

**Good.**

- One datastore serves L1 and L2. The exact tier is a hash GET on the same connection.
- Native per-key TTL means eviction is Redis's job, not a sweeper we maintain.
- `allkeys-lru` with a memory cap gives the right behaviour under pressure: a cache
  should shed entries, not run out of memory.
- Tenant and corpus filters are TAG fields, so isolation is enforced inside the query.
- Sub-millisecond p50 on the exact tier, low single-digit ms on KNN at our scale.

**Bad.**

- The cache is memory-resident and therefore bounded by RAM. Acceptable: a cache is
  disposable by definition, and the admission policy keeps only what is worth keeping.
- Vector search in Redis is less featureful than a dedicated vector DB (no hybrid
  BM25+vector scoring out of the box). We do not need those features.

## Alternatives rejected

- **pgvector** — one fewer service, but it puts a latency-sensitive lookup on the same
  instance as analytical dashboard queries. Those compete, and the cache loses. TTL
  would also need a sweeper.
- **Dedicated vector DB** — a third stateful service, more operational surface, for a
  workload that is a few hundred thousand short vectors. Not justified.
