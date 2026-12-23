import type { ReactNode } from 'react';

export interface LegendItem {
  key: string;
  label: string;
  /** Modifier that maps to a token-driven swatch colour in the stylesheet. */
  swatch: string;
  value?: string;
}

/**
 * A series is named by a swatch beside its label, never by dyeing the label.
 */
export function ChartLegend({ items }: { items: readonly LegendItem[] }) {
  return (
    <ul className="legend">
      {items.map((item) => (
        <li key={item.key} className="legend__item">
          <span className={`legend__swatch legend__swatch--${item.swatch}`} aria-hidden="true" />
          <span className="legend__label">{item.label}</span>
          {item.value ? <span className="legend__value">{item.value}</span> : null}
        </li>
      ))}
    </ul>
  );
}

interface ChartFrameProps {
  /** Readable summary of the chart, used as both caption and image label. */
  caption: string;
  legend?: ReactNode;
  children: ReactNode;
}

/**
 * One role="img" over the whole canvas, labelled with the caption, because a
 * line of SVG paths has nothing useful to offer a screen reader one node at a
 * time. Every chart inside passes `accessibilityLayer={false}` for the same
 * reason: recharts would otherwise put tabindex="0" and role="application" on
 * the surface with no accessible name, adding a tab stop that announces nothing
 * and that this role="img" has already made presentational.
 */
export function ChartFrame({ caption, legend, children }: ChartFrameProps) {
  return (
    <figure className="chart">
      <div className="chart__canvas" role="img" aria-label={caption}>
        {children}
      </div>
      {legend}
      <figcaption className="chart__caption">{caption}</figcaption>
    </figure>
  );
}
