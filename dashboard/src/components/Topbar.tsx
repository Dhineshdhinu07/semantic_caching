import type { Health, Resource } from '../api/types';
import type { RangeKey, ResolvedRange } from '../lib/timeRange';
import { RANGE_KEYS, rangeShortLabel, rangeSpec } from '../lib/timeRange';
import { formatRelative, formatTimestamp } from '../lib/format';
import { HealthStrip } from './HealthStrip';
import { RefreshIcon } from './Icons';

interface TopbarProps {
  range: ResolvedRange;
  rangeKey: RangeKey;
  onRangeChange: (key: RangeKey) => void;
  autoRefresh: boolean;
  onAutoRefreshChange: (enabled: boolean) => void;
  onRefresh: () => void;
  refreshing: boolean;
  updatedAt: Date | null;
  health: Resource<Health>;
}

/**
 * The shell: one bar. This screen has a single destination, so there is nothing
 * for a sidebar to hold.
 */
export function Topbar({
  range,
  rangeKey,
  onRangeChange,
  autoRefresh,
  onAutoRefreshChange,
  onRefresh,
  refreshing,
  updatedAt,
  health,
}: TopbarProps) {
  return (
    <header className="topbar">
      <div className="topbar__inner">
        <div className="topbar__identity">
          <h1 className="topbar__title">semcache-gateway</h1>
          <p className="topbar__subtitle">Semantic cache and cost-aware routing</p>
        </div>

        <HealthStrip health={health} />

        <div className="topbar__controls">
          <div className="segmented" role="group" aria-label="Time range">
            {RANGE_KEYS.map((key) => (
              <button
                key={key}
                type="button"
                className="segmented__option"
                aria-pressed={key === rangeKey}
                onClick={() => onRangeChange(key)}
              >
                <span aria-hidden="true">{rangeShortLabel(key)}</span>
                <span className="visually-hidden">{rangeSpec(key).label}</span>
              </button>
            ))}
          </div>

          <label className="switch">
            <input
              type="checkbox"
              className="switch__input"
              checked={autoRefresh}
              onChange={(event) => onAutoRefreshChange(event.target.checked)}
            />
            <span className="switch__label">auto-refresh</span>
          </label>

          <button type="button" className="button" onClick={onRefresh} disabled={refreshing}>
            <RefreshIcon
              className={refreshing ? 'button__icon button__icon--spinning' : 'button__icon'}
            />
            {refreshing ? 'Refreshing' : 'Refresh'}
          </button>
        </div>
      </div>

      <p className="topbar__window">
        <span className="topbar__range">{range.label}</span>
        <span className="topbar__span">
          {formatTimestamp(range.since)} to {formatTimestamp(range.until)}
        </span>
        <span className="topbar__updated" role="status">
          updated {formatRelative(updatedAt)}
        </span>
      </p>
    </header>
  );
}
