import type { ReactNode } from 'react';

export type Tone = 'neutral' | 'positive' | 'warning' | 'negative';

interface StatTileProps {
  label: string;
  value: string;
  support: ReactNode;
  tone?: Tone;
  /** The money tile carries the headline, so it gets the larger type. */
  lead?: boolean;
}

export function StatTile({ label, value, support, tone = 'neutral', lead = false }: StatTileProps) {
  return (
    <article className={`tile${lead ? ' tile--lead' : ''} tile--${tone}`}>
      <h3 className="tile__label">{label}</h3>
      <p className="tile__value">{value}</p>
      <p className="tile__support">{support}</p>
    </article>
  );
}

export function StatTileSkeleton({ lead = false }: { lead?: boolean }) {
  return (
    <article className={`tile tile--loading${lead ? ' tile--lead' : ''}`} aria-hidden="true">
      <span className="skeleton__bar skeleton__bar--label" />
      <span className="skeleton__bar skeleton__bar--value" />
      <span className="skeleton__bar skeleton__bar--support" />
    </article>
  );
}
