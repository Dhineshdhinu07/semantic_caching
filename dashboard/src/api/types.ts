/**
 * Exact mirror of the gateway's /api/v1/stats contract.
 *
 * Fields are typed as the backend declares them. Where the contract says `str`
 * (cache_tier, tier, status on the recent feed) the type stays `string` rather
 * than a narrowed union, so an unexpected value from a newer gateway build
 * renders as an unknown badge instead of lying about the data.
 */

/** Keys of the fixed cache-tier histogram. */
export type CacheTier = 'local' | 'exact' | 'semantic' | 'miss';

/** Keys of the fixed model-tier histogram. */
export type ModelTier = 'small' | 'medium' | 'large';

/** GET /api/v1/stats/summary?since=ISO&until=ISO */
export interface StatsSummary {
  window: {
    since: string;
    until: string;
  };
  requests: {
    total: number;
    ok: number;
    error: number;
  };
  cache: {
    /** 0..1 */
    hit_ratio: number;
    by_tier: Record<CacheTier, number>;
    verification_rejects: number;
  };
  cost: {
    actual_usd: number;
    baseline_usd: number;
    saved_usd: number;
    /** Percentage points, 0..100. */
    saved_pct: number;
  };
  latency_ms: {
    p50: number;
    p95: number;
    p99: number;
    avg: number;
  };
  routing: {
    /** 0..1 */
    escalation_rate: number;
    by_tier: Record<ModelTier, number>;
  };
  tokens: {
    input: number;
    output: number;
  };
}

/** GET /api/v1/stats/timeseries?bucket=hour|minute|day&since=&until= */
export interface TimeseriesPoint {
  /** ISO timestamp of the bucket start. */
  bucket: string;
  requests: number;
  /** 0..1, or null when requests === 0: render as a GAP in the line, never as zero. */
  hit_ratio: number | null;
  cost_usd: number;
  baseline_usd: number;
  saved_usd: number;
  /** null when requests === 0 — a bucket with no traffic has no latency. */
  p95_ms: number | null;
  avg_ms: number | null;
}

/** GET /api/v1/stats/models?since=&until= */
export interface ModelStat {
  model: string;
  tier: string;
  requests: number;
  cost_usd: number;
  avg_latency_ms: number;
  /** 0..1 share of routed requests. */
  share: number;
}

/** GET /api/v1/stats/recent?limit=50 */
export interface RecentRequest {
  request_id: string;
  occurred_at: string;
  cache_tier: string;
  model: string;
  tier: string;
  route_reason: string;
  escalated: boolean;
  similarity: number | null;
  cost_usd: number;
  saved_usd: number;
  latency_ms: number;
  status: string;
}

/** GET /api/v1/stats/top-savers?limit=10 */
export interface TopSaver {
  query_hash: string;
  query_preview: string | null;
  hits: number;
  saved_usd: number;
}

/** GET /api/v1/health */
export interface Health {
  status: 'ok' | 'degraded';
  checks: {
    redis: boolean;
    postgres: boolean;
    provider: boolean;
    embedder: boolean;
  };
}

/** Bucket granularity accepted by the timeseries endpoint. */
export type Bucket = 'minute' | 'hour' | 'day';

/** Everything one dashboard render needs. */
export interface Dataset {
  summary: StatsSummary;
  timeseries: TimeseriesPoint[];
  models: ModelStat[];
  recent: RecentRequest[];
  topSavers: TopSaver[];
  health: Health;
}

/** Per-panel async state, so one dead endpoint cannot blank the page. */
export type Resource<T> =
  | { status: 'loading' }
  | { status: 'ready'; data: T }
  | { status: 'error'; message: string };
