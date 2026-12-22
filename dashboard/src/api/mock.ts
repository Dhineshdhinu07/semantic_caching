import type {
  CacheTier,
  Dataset,
  Health,
  ModelStat,
  ModelTier,
  RecentRequest,
  StatsSummary,
  TimeseriesPoint,
  TopSaver,
} from './types';
import type { ResolvedRange } from '../lib/timeRange';
import { bucketWidthMs } from '../lib/timeRange';

/**
 * A believable gateway at steady state, used when VITE_DEMO=1 or when the API
 * is unreachable. Every number is derived from one generated timeseries, so the
 * hero tiles, the charts and the feed always agree with each other.
 *
 * Generation is seeded, so the shape of the data is stable across refreshes and
 * only the timestamps move. Anything rendered from here is shown behind the
 * demo-data banner, never as live measurement.
 */

/** Deterministic PRNG (mulberry32) so screenshots are reproducible. */
function makeRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface MockModel {
  model: string;
  tier: ModelTier;
  /** Mean cost of one completion in USD. */
  costPerCall: number;
  /** Mean end-to-end latency in milliseconds. */
  latencyMs: number;
  /** Share of routed (cache-missing) requests. */
  share: number;
}

const MODELS: readonly MockModel[] = [
  { model: 'gemini-2.0-flash-lite', tier: 'small', costPerCall: 0.00061, latencyMs: 430, share: 0.59 },
  { model: 'gemini-2.0-flash', tier: 'medium', costPerCall: 0.00433, latencyMs: 735, share: 0.31 },
  { model: 'gemini-1.5-pro', tier: 'large', costPerCall: 0.0281, latencyMs: 1880, share: 0.1 },
];

/**
 * Baseline = every request answered by the default model with no cache. That is
 * the honest counterfactual for "what this service would have cost before".
 */
const BASELINE_COST_PER_CALL = 0.00433;

/** Mean cost of one routed request under the current routing mix. */
const ROUTED_COST_PER_CALL = MODELS.reduce(
  (total, model) => total + model.share * model.costPerCall,
  0,
);

/** Split of cache hits across the three hit tiers. */
const HIT_TIER_SHARE: Record<Exclude<CacheTier, 'miss'>, number> = {
  local: 0.11,
  exact: 0.28,
  semantic: 0.61,
};

const MISS_ROUTE_REASONS: readonly string[] = [
  'classifier:low_complexity',
  'heuristic:short_query',
  'classifier:high_complexity',
  'policy:long_context',
  'heuristic:code_block',
  'classifier:multi_step',
];

const CACHED_QUERIES: readonly string[] = [
  'how do I rotate an API key without downtime',
  'what is the refund policy for annual plans',
  'which regions support the EU data residency add-on',
  'how long are request logs retained',
  'what is the rate limit on the free tier',
  'how do I invite a teammate to my workspace',
  'does the gateway support streaming responses',
  'what happens when my plan quota runs out',
  'how do I export usage as CSV',
  'is there a self-hosted option',
  'how do I verify a webhook signature',
  'what SLA applies to the enterprise plan',
];

function lerp(from: number, to: number, t: number): number {
  return from + (to - from) * t;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function round(value: number, digits: number): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function choose<T>(items: readonly T[], rnd: () => number): T {
  const item = items[Math.floor(rnd() * items.length)];
  if (item === undefined) throw new Error('cannot choose from an empty list');
  return item;
}

function chooseModel(rnd: () => number): MockModel {
  let roll = rnd();
  for (const model of MODELS) {
    roll -= model.share;
    if (roll <= 0) return model;
  }
  const last = MODELS[MODELS.length - 1];
  if (last === undefined) throw new Error('no models configured');
  return last;
}

function chooseCacheTier(rnd: () => number): CacheTier {
  const roll = rnd();
  if (roll < 0.07) return 'local';
  if (roll < 0.24) return 'exact';
  if (roll < 0.61) return 'semantic';
  return 'miss';
}

/**
 * Mean requests per minute for the demo gateway. ~2/min is the lowest rate at
 * which the 1h view (minute buckets) still has data in every bucket; the
 * timeseries contract has no null to say "no traffic in this bucket", so an
 * emptier dataset would have to report hit_ratio 0 and p95 0 for idle minutes.
 */
const REQUESTS_PER_MINUTE = 2.05;

interface Bucketed extends TimeseriesPoint {
  hits: number;
  misses: number;
}

/** Office-hours curve for hourly buckets, weekend dip for daily ones. */
function loadShape(range: ResolvedRange, at: Date): number {
  if (range.bucket === 'minute') return 1;
  if (range.bucket === 'day') {
    const day = at.getDay();
    return day === 0 || day === 6 ? 0.68 : 1.06;
  }
  const hourOfDay = at.getHours() + at.getMinutes() / 60;
  return 0.5 + 0.8 * Math.max(0, Math.sin((Math.PI * (hourOfDay - 5)) / 24));
}

function buildBuckets(range: ResolvedRange, seed: number): Bucketed[] {
  const rnd = makeRandom(seed);
  const step = bucketWidthMs(range.bucket);
  const start = new Date(range.since).getTime();
  const perBucket = (REQUESTS_PER_MINUTE * step) / 60_000;
  const buckets: Bucketed[] = [];

  for (let index = 0; index < range.buckets; index += 1) {
    const at = new Date(start + index * step);
    const progress = range.buckets > 1 ? index / (range.buckets - 1) : 1;
    const shape = loadShape(range, at);
    const noise = range.bucket === 'minute' ? 0.45 + 1.15 * rnd() : 0.82 + 0.36 * rnd();
    const requests = Math.max(1, Math.round(perBucket * shape * noise));

    // The cache warms over the window, which is the point of the product.
    const hitRatio = clamp(lerp(0.47, 0.68, progress) + (rnd() - 0.5) * 0.07, 0.3, 0.82);
    const hits = Math.round(requests * hitRatio);
    const misses = requests - hits;

    const costPerCall = ROUTED_COST_PER_CALL * (0.86 + 0.28 * rnd());
    const costUsd = misses * costPerCall;
    const baselineUsd = requests * BASELINE_COST_PER_CALL;

    buckets.push({
      bucket: at.toISOString(),
      requests,
      hit_ratio: round(requests > 0 ? hits / requests : 0, 4),
      cost_usd: round(costUsd, 6),
      baseline_usd: round(baselineUsd, 6),
      saved_usd: round(baselineUsd - costUsd, 6),
      p95_ms: round(420 + 1700 * (1 - hitRatio) + (rnd() - 0.5) * 160, 1),
      avg_ms: round(hitRatio * 9 + (1 - hitRatio) * (790 + (rnd() - 0.5) * 120), 1),
      hits,
      misses,
    });
  }

  return buckets;
}

function buildSummary(range: ResolvedRange, buckets: readonly Bucketed[], seed: number): StatsSummary {
  const rnd = makeRandom(seed + 17);
  const total = buckets.reduce((sum, b) => sum + b.requests, 0);
  const hits = buckets.reduce((sum, b) => sum + b.hits, 0);
  const misses = total - hits;
  const actual = buckets.reduce((sum, b) => sum + b.cost_usd, 0);
  const baseline = buckets.reduce((sum, b) => sum + b.baseline_usd, 0);
  const hitRatio = total > 0 ? hits / total : 0;

  const local = Math.round(hits * HIT_TIER_SHARE.local);
  const exact = Math.round(hits * HIT_TIER_SHARE.exact);
  const semantic = hits - local - exact;

  const verificationRejects = Math.round(semantic * 0.055);
  const routed = misses + verificationRejects;
  const small = Math.round(routed * 0.59);
  const medium = Math.round(routed * 0.31);
  const large = Math.max(0, routed - small - medium);
  const escalated = Math.round(routed * 0.085);
  const errors = Math.max(1, Math.round(total * 0.011));

  return {
    window: { since: range.since, until: range.until },
    requests: { total, ok: total - errors, error: errors },
    cache: {
      hit_ratio: round(hitRatio, 4),
      by_tier: { local, exact, semantic, miss: misses },
      verification_rejects: verificationRejects,
    },
    cost: {
      actual_usd: round(actual, 4),
      baseline_usd: round(baseline, 4),
      saved_usd: round(baseline - actual, 4),
      saved_pct: round(baseline > 0 ? ((baseline - actual) / baseline) * 100 : 0, 1),
    },
    latency_ms: {
      p50: round(hitRatio > 0.5 ? lerp(19, 9, (hitRatio - 0.5) / 0.5) : 540, 1),
      p95: round(420 + 1700 * (1 - hitRatio), 1),
      p99: round(910 + 2400 * (1 - hitRatio), 1),
      avg: round(hitRatio * 9 + (1 - hitRatio) * 815, 1),
    },
    routing: {
      escalation_rate: round(routed > 0 ? escalated / routed : 0, 4),
      by_tier: { small, medium, large },
    },
    tokens: {
      input: Math.round(routed * (330 + rnd() * 70)),
      output: Math.round(routed * (96 + rnd() * 28)),
    },
  };
}

function buildModels(summary: StatsSummary): ModelStat[] {
  const routed = Object.values(summary.routing.by_tier).reduce((sum, n) => sum + n, 0);
  const byTier = summary.routing.by_tier;
  const raw = MODELS.map((model) => {
    const requests = byTier[model.tier];
    return { model, requests, cost: requests * model.costPerCall };
  });
  const rawTotal = raw.reduce((sum, row) => sum + row.cost, 0);
  // Scale so the per-model costs add up to the headline cost exactly.
  const scale = rawTotal > 0 ? summary.cost.actual_usd / rawTotal : 0;

  return raw.map(({ model, requests, cost }) => ({
    model: model.model,
    tier: model.tier,
    requests,
    cost_usd: round(cost * scale, 4),
    avg_latency_ms: round(model.latencyMs, 1),
    share: round(routed > 0 ? requests / routed : 0, 4),
  }));
}

function cachedLatency(tier: CacheTier, rnd: () => number): number {
  if (tier === 'local') return round(2.4 + rnd() * 3.1, 1);
  if (tier === 'exact') return round(9 + rnd() * 12, 1);
  return round(27 + rnd() * 38, 1);
}

function buildRecent(limit: number, now: Date, seed: number): RecentRequest[] {
  const rnd = makeRandom(seed + 91);
  const rows: RecentRequest[] = [];
  let cursor = now.getTime();

  for (let index = 0; index < limit; index += 1) {
    cursor -= Math.round(2200 + rnd() * 16000);
    const tier = chooseCacheTier(rnd);
    const cached = tier !== 'miss';
    const model = chooseModel(rnd);
    const escalated = !cached && rnd() < 0.085;
    const effective = escalated ? (MODELS[2] ?? model) : model;
    const costUsd = cached ? 0 : round(effective.costPerCall * (0.72 + rnd() * 0.62), 6);
    const latency = cached
      ? cachedLatency(tier, rnd)
      : round(effective.latencyMs * (0.68 + rnd() * 0.75), 1);
    const failed = rnd() < 0.022;

    let similarity: number | null = null;
    if (tier === 'semantic') similarity = round(0.903 + rnd() * 0.084, 3);
    else if (tier === 'exact' || tier === 'local') similarity = 1;

    let reason: string;
    if (cached) reason = `cache:${tier}`;
    else if (escalated) reason = 'escalated:low_confidence';
    else reason = choose(MISS_ROUTE_REASONS, rnd);

    rows.push({
      request_id: `req_${Math.floor(rnd() * 0xffffffff).toString(16).padStart(8, '0')}`,
      occurred_at: new Date(cursor).toISOString(),
      cache_tier: tier,
      model: effective.model,
      tier: effective.tier,
      route_reason: reason,
      escalated,
      similarity,
      cost_usd: failed ? 0 : costUsd,
      saved_usd: failed ? 0 : round(BASELINE_COST_PER_CALL - costUsd, 6),
      latency_ms: failed ? round(latency * 0.4, 1) : latency,
      status: failed ? 'error' : 'ok',
    });
  }

  return rows;
}

function buildTopSavers(limit: number, seed: number): TopSaver[] {
  const rnd = makeRandom(seed + 233);
  return CACHED_QUERIES.slice(0, limit)
    .map((query, index) => {
      const hits = Math.max(3, Math.round((62 - index * 4) * (0.7 + rnd() * 0.6)));
      return {
        query_hash: `sha256:${Math.floor(rnd() * 0xffffffff).toString(16).padStart(8, '0')}${index}`,
        query_preview: query,
        hits,
        saved_usd: round(hits * BASELINE_COST_PER_CALL * (0.9 + rnd() * 0.25), 4),
      };
    })
    .sort((a, b) => b.saved_usd - a.saved_usd);
}

const HEALTHY: Health = {
  status: 'ok',
  checks: { redis: true, postgres: true, provider: true, embedder: true },
};

/** Stable seed per window, so switching range does not reshuffle the story. */
function seedFor(range: ResolvedRange): number {
  if (range.key === '1h') return 20_260_101;
  if (range.key === '7d') return 20_260_707;
  return 20_260_224;
}

export function buildMockDataset(range: ResolvedRange, now: Date = new Date()): Dataset {
  const seed = seedFor(range);
  const buckets = buildBuckets(range, seed);
  const summary = buildSummary(range, buckets, seed);

  return {
    summary,
    timeseries: buckets.map((b) => ({
      bucket: b.bucket,
      requests: b.requests,
      hit_ratio: b.hit_ratio,
      cost_usd: b.cost_usd,
      baseline_usd: b.baseline_usd,
      saved_usd: b.saved_usd,
      p95_ms: b.p95_ms,
      avg_ms: b.avg_ms,
    })),
    models: buildModels(summary),
    recent: buildRecent(50, now, seed),
    topSavers: buildTopSavers(10, seed),
    health: HEALTHY,
  };
}
