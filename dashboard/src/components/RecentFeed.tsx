import type { RecentRequest } from '../api/types';
import { formatClock, formatMs, formatSimilarity, formatUsd } from '../lib/format';
import { cacheTierClass, cacheTierLabel } from '../lib/tiers';

/** Live request feed. One row per request the gateway last handled. */
export function RecentFeed({ rows }: { rows: readonly RecentRequest[] }) {
  if (rows.length === 0) {
    return <p className="empty">No requests recorded yet.</p>;
  }

  return (
    <div className="table-scroll">
      <table className="data-table">
        <caption className="visually-hidden">
          The {rows.length} most recent requests, newest first.
        </caption>
        <thead>
          <tr>
            <th scope="col">Time</th>
            <th scope="col">Cache</th>
            <th scope="col">Model</th>
            <th scope="col">Route reason</th>
            <th scope="col" className="is-numeric">
              Similarity
            </th>
            <th scope="col" className="is-numeric">
              Latency
            </th>
            <th scope="col" className="is-numeric">
              Cost
            </th>
            <th scope="col" className="is-numeric">
              Saved
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const failed = row.status !== 'ok';
            return (
              <tr key={row.request_id} className={failed ? 'data-table__row--error' : undefined}>
                <td className="is-time">
                  {formatClock(row.occurred_at)}
                  {failed ? <span className="visually-hidden"> (failed)</span> : null}
                </td>
                <td>
                  <span className={cacheTierClass(row.cache_tier)}>
                    {cacheTierLabel(row.cache_tier)}
                  </span>
                </td>
                <td className="data-table__name">{row.model}</td>
                <td className="data-table__reason">
                  {row.route_reason}
                  {row.escalated ? <span className="pill pill--escalated">escalated</span> : null}
                  {failed ? <span className="pill pill--error">{row.status}</span> : null}
                </td>
                <td className="is-numeric is-dim">{formatSimilarity(row.similarity)}</td>
                <td className="is-numeric">{formatMs(row.latency_ms)}</td>
                <td className="is-numeric">{formatUsd(row.cost_usd)}</td>
                <td className={`is-numeric ${row.saved_usd < 0 ? 'is-negative' : 'is-positive'}`}>
                  {formatUsd(row.saved_usd)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
