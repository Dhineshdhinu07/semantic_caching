import type { Resource, StatsSummary } from '../api/types';
import { formatInt, formatMs, formatRatio } from '../lib/format';
import { PanelError } from './Panel';
import { StatTile, StatTileSkeleton } from './StatTile';

interface HeroRowProps {
  summary: Resource<StatsSummary>;
  rangeLabel: string;
  onRetry: () => void;
}

/**
 * The strip under the ledger: the three figures that say what the saving cost
 * in quality. The money itself is not here — it leads the screen, in the
 * ledger — so these read as the qualification, which is what they are.
 */
export function HeroRow({ summary, rangeLabel, onRetry }: HeroRowProps) {
  if (summary.status === 'loading') {
    return (
      <section className="stats" aria-label="Headline metrics" aria-busy="true">
        <p className="visually-hidden" role="status">
          Loading headline metrics
        </p>
        <StatTileSkeleton />
        <StatTileSkeleton />
        <StatTileSkeleton />
      </section>
    );
  }

  if (summary.status === 'error') {
    return (
      <section className="stats stats--error" aria-label="Headline metrics">
        <PanelError
          message={`Headline metrics unavailable. ${summary.message}`}
          onRetry={onRetry}
        />
      </section>
    );
  }

  const { cache, latency_ms, requests } = summary.data;
  const cached = requests.total - cache.by_tier.miss;
  const errorRate = requests.total > 0 ? requests.error / requests.total : 0;

  return (
    <section className="stats" aria-label="Headline metrics">
      <StatTile
        label="cache hit ratio"
        value={formatRatio(cache.hit_ratio)}
        support={
          <>
            {formatInt(cached)} of {formatInt(requests.total)} requests answered without a model
            call, {rangeLabel}
          </>
        }
      />
      <StatTile
        label="p95 latency"
        value={formatMs(latency_ms.p95)}
        support={
          <>
            p50 {formatMs(latency_ms.p50)}, p99 {formatMs(latency_ms.p99)}, mean{' '}
            {formatMs(latency_ms.avg)}
          </>
        }
      />
      <StatTile
        tone={errorRate > 0.02 ? 'warning' : 'neutral'}
        label="requests"
        value={formatInt(requests.total)}
        support={
          <>
            {formatInt(requests.ok)} ok,{' '}
            <span className={requests.error > 0 ? 'stat__flag' : undefined}>
              {formatInt(requests.error)} failed
            </span>
            , {formatRatio(errorRate, 2)} error rate
          </>
        }
      />
    </section>
  );
}
