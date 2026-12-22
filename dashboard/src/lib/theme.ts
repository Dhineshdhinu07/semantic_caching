import type { CacheTier, ModelTier } from '../api/types';

/**
 * Recharts needs literal colour strings on SVG attributes, where var() is not
 * reliably resolved. The theme still lives entirely in styles/tokens.css: this
 * module is the one bridge that reads the computed custom properties off :root
 * and hands them to the charts, so re-theming never means editing TypeScript.
 *
 * There are deliberately no hard-coded colours here. If a token is missing the
 * value degrades to `currentColor` rather than to some other palette.
 */
export interface ChartColors {
  actual: string;
  /** Area fill under the actual-spend line; alpha lives in the token. */
  actualFill: string;
  saved: string;
  /** Fill of the band between actual spend and the no-cache baseline. */
  savedFill: string;
  baseline: string;
  hit: string;
  p95: string;
  avg: string;
  grid: string;
  axis: string;
  cursor: string;
  cacheTier: Record<CacheTier, string>;
  modelTier: Record<ModelTier, string>;
}

const UNRESOLVED = 'currentColor';

let cached: ChartColors | null = null;

function read(styles: CSSStyleDeclaration | null, name: string): string {
  if (!styles) return UNRESOLVED;
  const value = styles.getPropertyValue(name).trim();
  return value.length > 0 ? value : UNRESOLVED;
}

export function chartColors(): ChartColors {
  if (cached) return cached;

  const styles =
    typeof window === 'undefined' || typeof document === 'undefined'
      ? null
      : window.getComputedStyle(document.documentElement);

  cached = {
    actual: read(styles, '--chart-actual'),
    actualFill: read(styles, '--chart-actual-fill'),
    saved: read(styles, '--chart-saved'),
    savedFill: read(styles, '--chart-saved-fill'),
    baseline: read(styles, '--chart-baseline'),
    hit: read(styles, '--chart-hit'),
    p95: read(styles, '--chart-p95'),
    avg: read(styles, '--chart-avg'),
    grid: read(styles, '--chart-grid'),
    axis: read(styles, '--chart-axis'),
    cursor: read(styles, '--chart-cursor'),
    cacheTier: {
      local: read(styles, '--tier-local'),
      exact: read(styles, '--tier-exact'),
      semantic: read(styles, '--tier-semantic'),
      miss: read(styles, '--tier-miss'),
    },
    modelTier: {
      small: read(styles, '--model-small'),
      medium: read(styles, '--model-medium'),
      large: read(styles, '--model-large'),
    },
  };
  return cached;
}
