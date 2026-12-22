import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ApiError,
  DEMO_FORCED,
  describeError,
  fetchHealth,
  fetchModels,
  fetchRecent,
  fetchSummary,
  fetchTimeseries,
  fetchTopSavers,
} from '../api/client';
import { buildMockDataset } from '../api/mock';
import type {
  Dataset,
  Health,
  ModelStat,
  RecentRequest,
  Resource,
  StatsSummary,
  TimeseriesPoint,
  TopSaver,
} from '../api/types';
import type { RangeKey, ResolvedRange } from '../lib/timeRange';
import { resolveRange } from '../lib/timeRange';

export const AUTO_REFRESH_MS = 10_000;
const RECENT_LIMIT = 50;
const TOP_SAVERS_LIMIT = 10;

/** Why the page is showing generated data instead of gateway measurements. */
export type DemoReason = 'env' | 'unreachable';

export interface StatsView {
  range: ResolvedRange;
  summary: Resource<StatsSummary>;
  timeseries: Resource<TimeseriesPoint[]>;
  models: Resource<ModelStat[]>;
  recent: Resource<RecentRequest[]>;
  topSavers: Resource<TopSaver[]>;
  health: Resource<Health>;
  /** Null when every number on screen came from the gateway. */
  demo: DemoReason | null;
  updatedAt: Date | null;
  refreshing: boolean;
  refresh: () => void;
}

interface State {
  range: ResolvedRange;
  summary: Resource<StatsSummary>;
  timeseries: Resource<TimeseriesPoint[]>;
  models: Resource<ModelStat[]>;
  recent: Resource<RecentRequest[]>;
  topSavers: Resource<TopSaver[]>;
  health: Resource<Health>;
  demo: DemoReason | null;
  updatedAt: Date | null;
  refreshing: boolean;
}

const LOADING = { status: 'loading' } as const;

function initialState(rangeKey: RangeKey): State {
  return {
    range: resolveRange(rangeKey),
    summary: LOADING,
    timeseries: LOADING,
    models: LOADING,
    recent: LOADING,
    topSavers: LOADING,
    health: LOADING,
    demo: null,
    updatedAt: null,
    refreshing: true,
  };
}

function toResource<T>(result: PromiseSettledResult<T>): Resource<T> {
  if (result.status === 'fulfilled') return { status: 'ready', data: result.value };
  return { status: 'error', message: describeError(result.reason as unknown) };
}

/**
 * A single failed poll should not flash an error over a panel that already has
 * data; staleness is communicated by the "updated" line in the header instead.
 */
function merge<T>(previous: Resource<T>, next: Resource<T>): Resource<T> {
  if (next.status === 'error' && previous.status === 'ready') return previous;
  return next;
}

function fromDataset(dataset: Dataset): Omit<State, 'range' | 'demo' | 'updatedAt' | 'refreshing'> {
  return {
    summary: { status: 'ready', data: dataset.summary },
    timeseries: { status: 'ready', data: dataset.timeseries },
    models: { status: 'ready', data: dataset.models },
    recent: { status: 'ready', data: dataset.recent },
    topSavers: { status: 'ready', data: dataset.topSavers },
    health: { status: 'ready', data: dataset.health },
  };
}

function looksUnreachable(result: PromiseSettledResult<unknown>): boolean {
  return (
    result.status === 'rejected' &&
    result.reason instanceof ApiError &&
    result.reason.looksUnreachable
  );
}

/**
 * Fetches every stats endpoint for the selected window. Each endpoint owns its
 * own Resource so one dead panel cannot blank the page; only when all of them
 * fail in a way that means "no gateway there" does the view fall back to the
 * clearly-labelled demo dataset.
 */
export function useStats(rangeKey: RangeKey, autoRefresh: boolean): StatsView {
  const [state, setState] = useState<State>(() => initialState(rangeKey));
  const abortRef = useRef<AbortController | null>(null);

  const load = useCallback(
    async (mode: 'initial' | 'refresh') => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      const range = resolveRange(rangeKey);
      setState((previous) =>
        mode === 'initial'
          ? { ...initialState(rangeKey), range }
          : { ...previous, range, refreshing: true },
      );

      if (DEMO_FORCED) {
        if (controller.signal.aborted) return;
        setState((previous) => ({
          ...previous,
          ...fromDataset(buildMockDataset(range)),
          demo: 'env',
          updatedAt: new Date(),
          refreshing: false,
        }));
        return;
      }

      const { signal } = controller;
      const settled = await Promise.allSettled([
        fetchSummary(range, signal),
        fetchTimeseries(range, signal),
        fetchModels(range, signal),
        fetchRecent(RECENT_LIMIT, signal),
        fetchTopSavers(range, TOP_SAVERS_LIMIT, signal),
        fetchHealth(signal),
      ]);

      if (controller.signal.aborted) return;

      const [summary, timeseries, models, recent, topSavers, health] = settled;
      const gatewayAbsent = settled.every(looksUnreachable);

      if (gatewayAbsent) {
        setState((previous) => ({
          ...previous,
          ...fromDataset(buildMockDataset(range)),
          demo: 'unreachable',
          updatedAt: new Date(),
          refreshing: false,
        }));
        return;
      }

      setState((previous) => {
        // Leaving demo mode must drop the generated numbers, not merge with them.
        const base = previous.demo ? initialState(rangeKey) : previous;
        return {
          range,
          summary: merge(base.summary, toResource(summary)),
          timeseries: merge(base.timeseries, toResource(timeseries)),
          models: merge(base.models, toResource(models)),
          recent: merge(base.recent, toResource(recent)),
          topSavers: merge(base.topSavers, toResource(topSavers)),
          health: merge(base.health, toResource(health)),
          demo: null,
          updatedAt: new Date(),
          refreshing: false,
        };
      });
    },
    [rangeKey],
  );

  useEffect(() => {
    void load('initial');
    return () => abortRef.current?.abort();
  }, [load]);

  useEffect(() => {
    if (!autoRefresh) return;
    const timer = window.setInterval(() => {
      void load('refresh');
    }, AUTO_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [autoRefresh, load]);

  const refresh = useCallback(() => {
    void load('refresh');
  }, [load]);

  return { ...state, refresh };
}
