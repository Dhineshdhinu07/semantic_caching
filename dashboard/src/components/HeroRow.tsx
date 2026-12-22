import type { Resource, StatsSummary } from '../api/types';
import { formatInt, formatMs, formatPercent, formatRatio, formatUsd } from '../lib/format';
import { StatTile, StatTileSkeleton } from './StatTile';

interface HeroRowProps {
  summary: Resource<StatsSummary>;
  rangeLabel: string;
  onRetry: () => void;
}

/**
 * Money saved is the headline, because it is the whole claim of the product.
 * Everything else on this row exists to say what that saving cost in quality.
 */
export function HeroRow({ summary, rangeLabel, onRetry }: HeroRowProps) {
  if (summary.status === 'loading') {
    return (
      <section className="hero" aria-label="Headline metrics" aria-busy="true">
        <p className="visually-hidden" role="status">
          Loading headline metrics
        </p>
        <StatTileSkeleton lead />
        <StatTileSkeleton />
        <StatTileSkeleton />
        <StatTileSkeleton />
      </section>
    );
  }

  if (summary.status === 'error') {
    return (
      <section className="hero hero--error" aria-label="Headline metrics">
        <div className="panel-error" role="status">
          <p className="panel-error__message">
            <span className="panel-error__dot" aria-hidden="true" />
            Headline metrics unavailable. {summary.message}
          </p>
          <button type="button" className="button button--quiet" onClick={onRetry}>
            Try again
          </button>
        </div>
      </section>
    );
  }

  const { cost, cache, latency_ms, requests } = summary.data;
  const cached = requests.total - cache.by_tier.miss;
  const errorRate = requests.total > 0 ? requests.error / requests.total : 0;

  return (
    <section className="hero" aria-label="Headline metrics">
      <StatTile
        lead
        tone="positive"
        label={`Saved, ${rangeLabel}`}
        value={formatUsd(cost.saved_usd)}
        support={
          <>
            <strong className="tile__strong">{formatPercent(cost.saved_pct)} less</strong> than the
            no-cache baseline — {formatUsd(cost.actual_usd)} spent against{' '}
            {formatUsd(cost.baseline_usd)}
          </>
        }
      />
      <StatTile
        label="Cache hit ratio"
        value={formatRatio(cache.hit_ratio)}
        support={
          <>
            {formatInt(cached)} of {formatInt(requests.total)} requests answered without a model
            call
          </>
        }
      />
      <StatTile
        label="p95 latency"
        value={formatMs(latency_ms.p95)}
        support={
          <>
            p50 {formatMs(latency_ms.p50)} · p99 {formatMs(latency_ms.p99)} · mean{' '}
            {formatMs(latency_ms.avg)}
          </>
        }
      />
      <StatTile
        tone={errorRate > 0.02 ? 'warning' : 'neutral'}
        label="Requests"
        value={formatInt(requests.total)}
        support={
          <>
            {formatInt(requests.ok)} ok ·{' '}
            <span className={requests.error > 0 ? 'tile__flag' : undefined}>
              {formatInt(requests.error)} failed
            </span>{' '}
            · {formatRatio(errorRate, 2)} error rate
          </>
        }
      />
    </section>
  );
}
