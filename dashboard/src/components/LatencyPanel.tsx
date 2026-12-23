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
import { formatBucketLabel, formatMs, formatMsCompact, formatTimestamp } from '../lib/format';
import { chartColors } from '../lib/theme';
import type { ChartTooltipProps } from '../lib/chart';
import { firstDatum, tickStyle } from '../lib/chart';
import { ChartFrame, ChartLegend } from './ChartFrame';
import { EmptyState } from './Panel';

interface LatencyChartProps {
  points: readonly TimeseriesPoint[];
  bucket: Bucket;
  rangeLabel: string;
}

export function LatencyChart({ points, bucket, rangeLabel }: LatencyChartProps) {
  const colors = chartColors();
  const data = points.map((point) => ({ ...point }));

  // Idle buckets carry no latency at all; averaging them in as 0 would understate
  // every figure on this panel, and plotting them as 0 would invent a fast hour.
  const measured = points.filter(
    (point): point is TimeseriesPoint & { p95_ms: number; avg_ms: number } =>
      point.p95_ms !== null && point.avg_ms !== null,
  );
  const worst = measured.reduce((max, point) => Math.max(max, point.p95_ms), 0);
  const meanAvg =
    measured.length > 0
      ? measured.reduce((sum, point) => sum + point.avg_ms, 0) / measured.length
      : 0;

  if (measured.length === 0) {
    return (
      <EmptyState
        line={`No latency recorded in the ${rangeLabel}.`}
        support="Every bucket in this window is idle, and an idle bucket has no latency to report. Widen the range to look further back."
      />
    );
  }

  const caption =
    `p95 peaked at ${formatMs(worst)} over the ${rangeLabel}; the mean held around ` +
    `${formatMs(meanAvg)} because cache hits never reach a model.`;

  return (
    <ChartFrame
      caption={caption}
      legend={
        <ChartLegend
          items={[
            { key: 'p95', label: 'p95', swatch: 'p95' },
            { key: 'avg', label: 'average', swatch: 'avg' },
          ]}
        />
      }
    >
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
            tickFormatter={(value: number) => formatMsCompact(value)}
            tick={tickStyle(colors.axis)}
            stroke={colors.grid}
            width={62}
          />
          <Tooltip
            content={<LatencyTooltip />}
            cursor={{ stroke: colors.cursor, strokeWidth: 1 }}
          />
          <Line
            type="monotone"
            dataKey="avg_ms"
            stroke={colors.avg}
            strokeWidth={1.5}
            dot={false}
            isAnimationActive={false}
            name="Average"
          />
          <Line
            type="monotone"
            dataKey="p95_ms"
            stroke={colors.p95}
            strokeWidth={2}
            dot={false}
            isAnimationActive={false}
            name="p95"
          />
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

function LatencyTooltip({ active, payload }: ChartTooltipProps<TimeseriesPoint>) {
  const datum = firstDatum(payload);
  if (!active || !datum) return null;

  return (
    <div className="tooltip">
      <p className="tooltip__title">{formatTimestamp(datum.bucket)}</p>
      <dl className="tooltip__list">
        <div className="tooltip__row">
          <dt>p95</dt>
          <dd>{formatMs(datum.p95_ms)}</dd>
        </div>
        <div className="tooltip__row">
          <dt>Average</dt>
          <dd>{formatMs(datum.avg_ms)}</dd>
        </div>
      </dl>
    </div>
  );
}

/** p50 / p95 / p99 read-out that sits in the latency panel header. */
export function QuantileRow({ summary }: { summary: StatsSummary }) {
  const { p50, p95, p99, avg } = summary.latency_ms;
  const quantiles: readonly { key: string; label: string; value: number }[] = [
    { key: 'p50', label: 'p50', value: p50 },
    { key: 'p95', label: 'p95', value: p95 },
    { key: 'p99', label: 'p99', value: p99 },
    { key: 'avg', label: 'average', value: avg },
  ];

  return (
    <dl className="quantiles">
      {quantiles.map((quantile) => (
        <div key={quantile.key} className="quantiles__item">
          <dt className="quantiles__label">{quantile.label}</dt>
          <dd className="quantiles__value">{formatMs(quantile.value)}</dd>
        </div>
      ))}
    </dl>
  );
}
