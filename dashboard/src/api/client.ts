import type {
  Health,
  ModelStat,
  RecentRequest,
  StatsSummary,
  TimeseriesPoint,
  TopSaver,
} from './types';
import type { ResolvedRange } from '../lib/timeRange';
import { getApiKey } from '../lib/apiKey';

const API_BASE = import.meta.env.VITE_API_BASE ?? '/api/v1';
const REQUEST_TIMEOUT_MS = 8000;

export type ApiErrorKind = 'network' | 'timeout' | 'http' | 'parse';

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;

  constructor(kind: ApiErrorKind, message: string, status: number | null = null) {
    super(message);
    this.name = 'ApiError';
    this.kind = kind;
    this.status = status;
  }

  /** True when the gateway looks absent rather than merely unhappy. */
  get looksUnreachable(): boolean {
    return (
      this.kind === 'network' ||
      this.kind === 'timeout' ||
      (this.status !== null && (this.status === 404 || this.status >= 500))
    );
  }
}

export function describeError(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.kind === 'timeout') return 'Request timed out.';
    if (error.status === 401) return 'Not authorised. Add an API key to continue.';
    if (error.status === 429) return 'Rate limited by the gateway. Try again shortly.';
    if (error.kind === 'network') return 'Gateway unreachable.';
    if (error.kind === 'parse') return 'Malformed response from the gateway.';
    return `Gateway returned ${error.status ?? 'an error'}.`;
  }
  if (error instanceof Error) return error.message;
  return 'Unknown error.';
}

function authHeaders(): HeadersInit {
  const headers: Record<string, string> = { Accept: 'application/json' };
  const key = getApiKey();
  // Only send the header when there is something to send: an empty X-API-Key is a
  // malformed request rather than an anonymous one.
  if (key) headers['X-API-Key'] = key;
  return headers;
}

async function getJson<T>(path: string, params: Record<string, string>, signal?: AbortSignal): Promise<T> {
  const query = new URLSearchParams(params).toString();
  const url = `${API_BASE}${path}${query ? `?${query}` : ''}`;

  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  const onOuterAbort = () => controller.abort();
  signal?.addEventListener('abort', onOuterAbort);

  let response: Response;
  try {
    response = await fetch(url, {
      signal: controller.signal,
      headers: authHeaders(),
      credentials: 'same-origin',
    });
  } catch (error) {
    if (signal?.aborted) throw error;
    const aborted = error instanceof DOMException && error.name === 'AbortError';
    throw new ApiError(aborted ? 'timeout' : 'network', describeFetchFailure(error));
  } finally {
    window.clearTimeout(timeout);
    signal?.removeEventListener('abort', onOuterAbort);
  }

  if (!response.ok) {
    throw new ApiError('http', `HTTP ${response.status} for ${path}`, response.status);
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError('parse', `Response for ${path} was not valid JSON`, response.status);
  }
}

function describeFetchFailure(error: unknown): string {
  return error instanceof Error ? error.message : 'fetch failed';
}

function windowParams(range: ResolvedRange): Record<string, string> {
  return { since: range.since, until: range.until };
}

export function fetchSummary(range: ResolvedRange, signal?: AbortSignal): Promise<StatsSummary> {
  return getJson<StatsSummary>('/stats/summary', windowParams(range), signal);
}

export function fetchTimeseries(
  range: ResolvedRange,
  signal?: AbortSignal,
): Promise<TimeseriesPoint[]> {
  return getJson<TimeseriesPoint[]>(
    '/stats/timeseries',
    { ...windowParams(range), bucket: range.bucket },
    signal,
  );
}

export function fetchModels(range: ResolvedRange, signal?: AbortSignal): Promise<ModelStat[]> {
  return getJson<ModelStat[]>('/stats/models', windowParams(range), signal);
}

/**
 * recent takes only `limit` — it is the newest N rows for all time, with no
 * window. The panel that renders it says so rather than implying otherwise.
 */
export function fetchRecent(limit = 50, signal?: AbortSignal): Promise<RecentRequest[]> {
  return getJson<RecentRequest[]>('/stats/recent', { limit: String(limit) }, signal);
}

/**
 * top-savers takes `since` but no `until`. Every range the UI offers ends at
 * now, so `since` alone expresses the selected window exactly.
 */
export function fetchTopSavers(
  range: ResolvedRange,
  limit = 10,
  signal?: AbortSignal,
): Promise<TopSaver[]> {
  return getJson<TopSaver[]>(
    '/stats/top-savers',
    { since: range.since, limit: String(limit) },
    signal,
  );
}

export function fetchHealth(signal?: AbortSignal): Promise<Health> {
  return getJson<Health>('/health', {}, signal);
}

/** True when the build was started with VITE_DEMO=1. */
export const DEMO_FORCED = import.meta.env.VITE_DEMO === '1';
