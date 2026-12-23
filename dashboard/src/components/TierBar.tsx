import { formatInt, formatRatio } from '../lib/format';

export interface TierSegment {
  key: string;
  label: string;
  /** Modifier that maps to a token-driven swatch colour in the stylesheet. */
  swatch: string;
  value: number;
  /** One line on what the tier means, shown under the label. */
  help?: string;
}

interface TierBarProps {
  segments: readonly TierSegment[];
  /** Spoken description of the whole bar, for the single role="img" node. */
  ariaLabel: string;
  /** Shown above the bar when the panel heading does not already name it. */
  title?: string;
}

/**
 * Parts of a whole, as one stacked horizontal bar over a table of the same
 * numbers. A pie or a donut makes four values harder to compare than four rows
 * of tabular figures do, and the bar costs nothing the rows do not already say.
 */
export function TierBar({ segments, ariaLabel, title }: TierBarProps) {
  const total = segments.reduce((sum, segment) => sum + segment.value, 0);

  return (
    <div className="split">
      {title ? <h3 className="split__title">{title}</h3> : null}
      <div className="split__bar" role="img" aria-label={ariaLabel}>
        {segments.map((segment) => (
          <span
            key={segment.key}
            className={`split__segment split__segment--${segment.swatch}`}
            style={{ flexGrow: segment.value }}
          />
        ))}
      </div>

      <ul className="split__rows">
        {segments.map((segment) => (
          <li key={segment.key} className="split__row">
            <span
              className={`legend__swatch legend__swatch--${segment.swatch}`}
              aria-hidden="true"
            />
            <span className="split__label">
              {segment.label}
              {segment.help ? <span className="split__help">{segment.help}</span> : null}
            </span>
            <span className="split__count">{formatInt(segment.value)}</span>
            <span className="split__share">
              {formatRatio(total > 0 ? segment.value / total : 0, 0)}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}
