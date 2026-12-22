import type { Bucket } from '../api/types';

const EM_DASH = '\u2014';

/** Money. Four decimals under a cent, two decimals otherwise, grouped above 1k. */
export function formatUsd(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return EM_DASH;
  const abs = Math.abs(value);
  if (abs === 0) return '$0.00';
  if (abs < 0.01) return `${value < 0 ? '-' : ''}$${abs.toFixed(4)}`;
  return `${value < 0 ? '-' : ''}$${abs.toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

/**
 * Short money for axis ticks. Precision follows the magnitude, otherwise a
 * cheap gateway's axis collapses into a column of identical "$0.01" labels.
 */
export function formatUsdCompact(value: number): string {
  if (!Number.isFinite(value)) return EM_DASH;
  const abs = Math.abs(value);
  if (abs === 0) return '$0';
  if (abs >= 1000) return `$${(value / 1000).toFixed(1)}k`;
  if (abs >= 0.1) return `$${value.toFixed(2)}`;
  if (abs >= 0.01) return `$${value.toFixed(3)}`;
  return `$${value.toFixed(4)}`;
}

/** Latency, always with a unit. */
export function formatMs(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return EM_DASH;
  if (value >= 10_000) return `${(value / 1000).toFixed(1)} s`;
  if (value >= 1000) return `${(value / 1000).toFixed(2)} s`;
  if (value >= 100) return `${Math.round(value)} ms`;
  return `${value.toFixed(1)} ms`;
}

/** Short latency for axis ticks: 350 ms, 1.4 s. */
export function formatMsCompact(value: number): string {
  if (!Number.isFinite(value)) return EM_DASH;
  if (value >= 1000) return `${(value / 1000).toFixed(1)} s`;
  return `${Math.round(value)} ms`;
}

/** Whole counts with thousands separators. */
export function formatInt(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return EM_DASH;
  return Math.round(value).toLocaleString('en-US');
}

/** Compact counts for axis ticks: 940, 12.4k. */
export function formatIntCompact(value: number): string {
  if (!Number.isFinite(value)) return EM_DASH;
  const abs = Math.abs(value);
  if (abs >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (abs >= 1000) return `${(value / 1000).toFixed(1)}k`;
  return `${Math.round(value)}`;
}

/** A 0..1 ratio rendered as a percentage. */
export function formatRatio(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return EM_DASH;
  return `${(value * 100).toFixed(digits)}%`;
}

/** A value that already is a percentage (0..100). */
export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return EM_DASH;
  return `${value.toFixed(digits)}%`;
}

/** Cosine similarity, or an em dash when the request never touched the cache. */
export function formatSimilarity(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return EM_DASH;
  return value.toFixed(3);
}

const TIME_HM = new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit' });
const TIME_HMS = new Intl.DateTimeFormat(undefined, {
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
});
const DAY_SHORT = new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric' });
const DAY_TIME = new Intl.DateTimeFormat(undefined, {
  month: 'short',
  day: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
});

function parse(iso: string): Date | null {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? null : date;
}

/** Axis label for a timeseries bucket, sized to the bucket granularity. */
export function formatBucketLabel(iso: string, bucket: Bucket): string {
  const date = parse(iso);
  if (!date) return EM_DASH;
  if (bucket === 'day') return DAY_SHORT.format(date);
  return TIME_HM.format(date);
}

/** Full, human timestamp for tooltips and window captions. */
export function formatTimestamp(iso: string): string {
  const date = parse(iso);
  return date ? DAY_TIME.format(date) : EM_DASH;
}

/** Wall-clock time for the live feed. */
export function formatClock(iso: string): string {
  const date = parse(iso);
  return date ? TIME_HMS.format(date) : EM_DASH;
}

/** "just now", "14s ago", "3m ago" — for the last-updated line. */
export function formatRelative(date: Date | null, now: Date = new Date()): string {
  if (!date) return 'never';
  const seconds = Math.max(0, Math.round((now.getTime() - date.getTime()) / 1000));
  if (seconds < 5) return 'just now';
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  return `${Math.round(minutes / 60)}h ago`;
}

/** Shortens a cache key for the top-savers list. */
export function shortHash(hash: string): string {
  return hash.length > 12 ? `${hash.slice(0, 12)}\u2026` : hash;
}
