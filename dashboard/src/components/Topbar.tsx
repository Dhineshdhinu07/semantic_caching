import { useLayoutEffect, useRef } from 'react';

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
  const barRef = useRef<HTMLElement>(null);

  // The bar is sticky and it wraps: 108px open, 381px at 320px. Publishing the
  // measured height is what lets html's scroll-padding-top keep a focused
  // control out from behind it at every width (WCAG 2.4.11).
  useLayoutEffect(() => {
    const bar = barRef.current;
    if (!bar || typeof ResizeObserver === 'undefined') return;

    const publish = () => {
      document.documentElement.style.setProperty(
        '--topbar-height',
        `${Math.ceil(bar.getBoundingClientRect().height)}px`,
      );
    };

    publish();
    const observer = new ResizeObserver(publish);
    observer.observe(bar);
    return () => {
      observer.disconnect();
      document.documentElement.style.removeProperty('--topbar-height');
    };
  }, []);

  return (
    <header className="topbar" ref={barRef}>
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

          {/* aria-disabled, not disabled: auto-refresh turns this off every ten
              seconds, and a natively disabled button that has focus hands it
              back to <body>. The handler ignores the click instead. */}
          <button
            type="button"
            className="button"
            onClick={() => {
              if (!refreshing) onRefresh();
            }}
            aria-disabled={refreshing}
          >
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
        {/* Not a live region. A ticker rewrites this every five seconds, so
            role="status" made a screen reader read "updated 10s ago", "updated
            15s ago" over whatever the listener was on, without end. It is
            ambient metadata, readable on demand like the rest of the line. */}
        <span className="topbar__updated">updated {formatRelative(updatedAt)}</span>
      </p>
    </header>
  );
}
