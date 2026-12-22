import type { RangeKey } from './timeRange';
import { RANGE_KEYS } from './timeRange';

/**
 * The selected window lives in the URL, so a link to this screen carries the
 * window it was read in. Nothing else about the screen is URL state: the panels
 * are all visible at once and there is no filter or page to restore.
 */
const PARAM = 'range';

function isRangeKey(value: string | null): value is RangeKey {
  return value !== null && (RANGE_KEYS as readonly string[]).includes(value);
}

/** The range named in ?range=, or the fallback when it is absent or unknown. */
export function readRange(fallback: RangeKey): RangeKey {
  if (typeof window === 'undefined') return fallback;
  const value = new URLSearchParams(window.location.search).get(PARAM);
  return isRangeKey(value) ? value : fallback;
}

/**
 * Replaces rather than pushes: changing the window is not a navigation, and a
 * history entry per click would make Back feel broken.
 */
export function writeRange(key: RangeKey): void {
  if (typeof window === 'undefined') return;
  const url = new URL(window.location.href);
  url.searchParams.set(PARAM, key);
  window.history.replaceState(null, '', url);
}
