/**
 * Minimal typings for the props Recharts injects into a custom tooltip. We only
 * ever read the original datum, so the surface stays tiny and `any`-free.
 */
export interface TooltipDatum<T> {
  payload?: T;
}

export interface ChartTooltipProps<T> {
  active?: boolean;
  payload?: TooltipDatum<T>[];
}

export function firstDatum<T>(payload: TooltipDatum<T>[] | undefined): T | null {
  if (!payload || payload.length === 0) return null;
  const entry = payload[0];
  return entry?.payload ?? null;
}

/** Axis tick styling shared by every chart. */
export function tickStyle(fill: string): { fill: string; fontSize: number } {
  return { fill, fontSize: 11 };
}
