import type { Resource, StatsSummary, TimeseriesPoint } from '../api/types';
import { formatPercent, formatUsd } from '../lib/format';
import type { ResolvedRange } from '../lib/timeRange';
import { CostChart } from './CostChart';
import { EmptyState, PanelError } from './Panel';
import { Skeleton } from './Skeleton';

interface CostLedgerProps {
  summary: Resource<StatsSummary>;
  timeseries: Resource<TimeseriesPoint[]>;
  range: ResolvedRange;
  onRetry: () => void;
}

/**
 * The one object this screen is known by: the money kept, and beside it the gap
 * that produced it. The figure comes from /stats/summary and the band from
 * /stats/timeseries, so each half carries its own loading, empty and error
 * state and one dead endpoint cannot take the other down with it.
 */
export function CostLedger({ summary, timeseries, range, onRetry }: CostLedgerProps) {
  return (
    <section className="ledger" aria-labelledby="ledger-title">
      <div className="ledger__figure">
        <h2 className="ledger__title" id="ledger-title">
          saved, {range.label}
        </h2>
        <LedgerFigure summary={summary} onRetry={onRetry} />
      </div>

      <div className="ledger__chart">
        {timeseries.status === 'loading' ? (
          <Skeleton kind="chart" label="Loading cost over time" />
        ) : null}
        {timeseries.status === 'error' ? (
          <PanelError message={timeseries.message} onRetry={onRetry} />
        ) : null}
        {timeseries.status === 'ready' ? (
          <CostChart points={timeseries.data} bucket={range.bucket} rangeLabel={range.label} />
        ) : null}
      </div>
    </section>
  );
}

function LedgerFigure({
  summary,
  onRetry,
}: {
  summary: Resource<StatsSummary>;
  onRetry: () => void;
}) {
  if (summary.status === 'loading') {
    return <Skeleton kind="figure" label="Loading the saving" />;
  }

  if (summary.status === 'error') {
    return <PanelError message={summary.message} onRetry={onRetry} />;
  }

  const { cost, requests } = summary.data;

  if (requests.total === 0) {
    return (
      <EmptyState
        line="No requests in this window."
        support="There is nothing to have saved yet. Widen the range, or send a request to POST /api/v1/query."
      />
    );
  }

  return (
    <>
      <p className="ledger__value">{formatUsd(cost.saved_usd)}</p>
      <p className="ledger__claim">
        {formatPercent(cost.saved_pct)} less than answering every request with the default model
        and no cache.
      </p>
      <dl className="ledger__rows">
        <div className="ledger__row">
          <dt>spent</dt>
          <dd>{formatUsd(cost.actual_usd)}</dd>
        </div>
        <div className="ledger__row">
          <dt>baseline, no cache</dt>
          <dd>{formatUsd(cost.baseline_usd)}</dd>
        </div>
      </dl>
    </>
  );
}
