import type { ReactNode } from 'react';

export type Tone = 'neutral' | 'positive' | 'warning' | 'negative';

interface StatTileProps {
  label: string;
  value: string;
  support: ReactNode;
  tone?: Tone;
  /** Kept for callers that still mark one stat as the lead of its row. */
  lead?: boolean;
}

/**
 * A figure and its label, parted from its siblings by a hairline rather than
 * boxed. No icon, no tile, no trend arrow nobody measured: the figure is the
 * object, and the line beneath it says what the figure cost or bought.
 */
export function StatTile({ label, value, support, tone = 'neutral', lead = false }: StatTileProps) {
  return (
    <div className={`stat${lead ? ' stat--lead' : ''} stat--${tone}`}>
      <h3 className="stat__label">{label}</h3>
      <p className="stat__value">{value}</p>
      <p className="stat__support">{support}</p>
    </div>
  );
}

export function StatTileSkeleton({ lead = false }: { lead?: boolean }) {
  return (
    <div className={`stat stat--loading${lead ? ' stat--lead' : ''}`} aria-hidden="true">
      <span className="skeleton__bar skeleton__bar--label" />
      <span className="skeleton__bar skeleton__bar--value" />
      <span className="skeleton__bar skeleton__bar--support" />
    </div>
  );
}
