import type { Bucket } from '../api/types';

export type RangeKey = '1h' | '24h' | '7d';

export interface ResolvedRange {
  key: RangeKey;
  /** Inclusive lower bound, ISO-8601 UTC. */
  since: string;
  /** Exclusive upper bound, ISO-8601 UTC. */
  until: string;
  bucket: Bucket;
  /** Spoken form, used in captions and aria labels. */
  label: string;
  /** Number of buckets the window contains. */
  buckets: number;
}

interface RangeSpec {
  key: RangeKey;
  /** Text on the button. */
  short: string;
  label: string;
  bucket: Bucket;
  /** Window length in milliseconds. */
  spanMs: number;
  /** Bucket width in milliseconds. */
  stepMs: number;
}

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;

const SPECS: Record<RangeKey, RangeSpec> = {
  '1h': {
    key: '1h',
    short: '1h',
    label: 'last hour',
    bucket: 'minute',
    spanMs: HOUR,
    stepMs: MINUTE,
  },
  '24h': {
    key: '24h',
    short: '24h',
    label: 'last 24 hours',
    bucket: 'hour',
    spanMs: DAY,
    stepMs: HOUR,
  },
  '7d': {
    key: '7d',
    short: '7d',
    label: 'last 7 days',
    bucket: 'day',
    spanMs: 7 * DAY,
    stepMs: DAY,
  },
};

export const RANGE_KEYS: readonly RangeKey[] = ['1h', '24h', '7d'];

export function rangeSpec(key: RangeKey): RangeSpec {
  return SPECS[key];
}

export function rangeShortLabel(key: RangeKey): string {
  return SPECS[key].short;
}

/** Floors a timestamp to the start of its bucket so chart edges stay stable. */
export function floorTo(date: Date, stepMs: number): Date {
  return new Date(Math.floor(date.getTime() / stepMs) * stepMs);
}

export function bucketWidthMs(bucket: Bucket): number {
  if (bucket === 'minute') return MINUTE;
  if (bucket === 'day') return DAY;
  return HOUR;
}

/** Turns a range button into concrete since/until/bucket query parameters. */
export function resolveRange(key: RangeKey, now: Date = new Date()): ResolvedRange {
  const spec = SPECS[key];
  const until = floorTo(new Date(now.getTime() + spec.stepMs), spec.stepMs);
  const since = new Date(until.getTime() - spec.spanMs);
  return {
    key: spec.key,
    since: since.toISOString(),
    until: until.toISOString(),
    bucket: spec.bucket,
    label: spec.label,
    buckets: Math.round(spec.spanMs / spec.stepMs),
  };
}
