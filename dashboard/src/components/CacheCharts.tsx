import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { Bucket, StatsSummary, TimeseriesPoint } from '../api/types';
import { formatBucketLabel, formatInt, formatRatio, formatTimestamp } from '../lib/format';
import { chartColors } from '../lib/theme';
import type { ChartTooltipProps } from '../lib/chart';
import { firstDatum, tickStyle } from '../lib/chart';
import { CACHE_TIERS, cacheTierHelp, cacheTierLabel } from '../lib/tiers';
import { ChartFrame } from './ChartFrame';
import { EmptyState } from './Panel';
import { TierBar } from './TierBar';

interface HitRatioChartProps {
  points: readonly TimeseriesPoint[];
  bucket: Bucket;
  rangeLabel: string;
}

/** Hit ratio over time, in percent so the axis reads like the figure above it. */
export function HitRatioChart({ points, bucket, rangeLabel }: HitRatioChartProps) {
  const colors = chartColors();
  // null stays null: recharts renders it as a gap, which is what an idle bucket
  // is. Zero would draw a quiet gateway as a crashed one.
  const data = points.map((point) => ({
    ...point,
    hit_pct: point.hit_ratio === null ? null : point.hit_ratio * 100,
  }));

  // Weight by requests and skip idle buckets, so a quiet hour does not drag the mean.
  const requests = points.reduce((sum, point) => sum + point.requests, 0);
  const hits = points.reduce((sum, point) => sum + point.requests * (point.hit_ratio ?? 0), 0);
  const mean = requests > 0 ? hits / requests : 0;
  const last = data[data.length - 1];

  if (points.length === 0) {
    return (
      <EmptyState
        line={`No requests in the ${rangeLabel}.`}
        support="A ratio needs traffic to measure. Widen the range to look further back."
      />
    );
  }

  const caption =
    `Hit ratio averaged ${formatRatio(mean)} over the ${rangeLabel}, finishing at ` +
    `${formatRatio((last?.hit_pct ?? 0) / 100)}. A break in the line is a bucket with no traffic.`;

  return (
    <ChartFrame caption={caption}>
      <ResponsiveContainer width="100%" height={208}>
        <LineChart
          data={data}
          margin={{ top: 8, right: 8, left: 0, bottom: 0 }}
          accessibilityLayer={false}
        >
          <CartesianGrid stroke={colors.grid} vertical={false} />
          <XAxis
            dataKey="bucket"
            tickFormatter={(value: string) => formatBucketLabel(value, bucket)}
            tick={tickStyle(colors.axis)}
            stroke={colors.grid}
            minTickGap={28}
            tickMargin={10}
          />
          <YAxis
            domain={[0, 100]}
            tickFormatter={(value: number) => `${value}%`}
            tick={tickStyle(colors.axis)}
            stroke={colors.grid}
            width={44}
          />
          <Tooltip content={<HitTooltip />} cursor={{ stroke: colors.cursor, strokeWidth: 1 }} />
          <Line
            type="monotone"
            dataKey="hit_pct"
            stroke={colors.hit}
            strokeWidth={2}
            dot={false}
            isAnimationActive={false}
            name="Hit ratio"
          />
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

function HitTooltip({ active, payload }: ChartTooltipProps<TimeseriesPoint>) {
  const datum = firstDatum(payload);
  if (!active || !datum) return null;

  return (
    <div className="tooltip">
      <p className="tooltip__title">{formatTimestamp(datum.bucket)}</p>
      <dl className="tooltip__list">
        <div className="tooltip__row">
          <dt>Hit ratio</dt>
          <dd>{formatRatio(datum.hit_ratio)}</dd>
        </div>
        <div className="tooltip__row">
          <dt>Requests</dt>
          <dd>{formatInt(datum.requests)}</dd>
        </div>
      </dl>
    </div>
  );
}

/** Where each answer came from, as one stacked bar over the counts. */
export function CacheTierMix({ summary }: { summary: StatsSummary }) {
  const byTier = summary.cache.by_tier;
  const total = CACHE_TIERS.reduce((sum, tier) => sum + byTier[tier], 0);

  if (total === 0) {
    return (
      <EmptyState
        line="No cached or routed requests in this window."
        support="Each tier fills as the gateway answers. Widen the range to look further back."
      />
    );
  }

  const segments = CACHE_TIERS.map((tier) => ({
    key: tier,
    swatch: tier,
    label: cacheTierLabel(tier),
    help: cacheTierHelp(tier),
    value: byTier[tier],
  }));

  const ariaLabel =
    'Where each answer came from: ' +
    CACHE_TIERS.map(
      (tier) => `${cacheTierLabel(tier)} ${formatRatio(byTier[tier] / total, 0)}`,
    ).join(', ');

  return <TierBar segments={segments} ariaLabel={ariaLabel} />;
}
