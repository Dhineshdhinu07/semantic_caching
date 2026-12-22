import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { Bucket, TimeseriesPoint } from '../api/types';
import { formatBucketLabel, formatTimestamp, formatUsd, formatUsdCompact } from '../lib/format';
import { chartColors } from '../lib/theme';
import type { ChartTooltipProps } from '../lib/chart';
import { firstDatum, tickStyle } from '../lib/chart';
import { ChartFrame, ChartLegend } from './ChartFrame';

interface CostChartProps {
  points: readonly TimeseriesPoint[];
  bucket: Bucket;
  rangeLabel: string;
}

/**
 * The thesis chart. Actual spend and the savings sit in one stack, so the top
 * of the stack is exactly the baseline and the shaded upper band is exactly the
 * money the cache and the router kept.
 */
export function CostChart({ points, bucket, rangeLabel }: CostChartProps) {
  const colors = chartColors();
  const data = points.map((point) => ({ ...point }));

  const actual = points.reduce((sum, point) => sum + point.cost_usd, 0);
  const baseline = points.reduce((sum, point) => sum + point.baseline_usd, 0);
  const saved = baseline - actual;
  const savedPct = baseline > 0 ? (saved / baseline) * 100 : 0;

  const caption =
    points.length === 0
      ? `No cost recorded in the ${rangeLabel}.`
      : `Spend over the ${rangeLabel}: ${formatUsd(actual)} actual against a ${formatUsd(baseline)} ` +
        `no-cache baseline. The shaded band is ${formatUsd(saved)} kept, ${savedPct.toFixed(1)} percent.`;

  return (
    <ChartFrame
      caption={caption}
      legend={
        <ChartLegend
          items={[
            { key: 'actual', label: 'Actual spend', swatch: 'actual', value: formatUsd(actual) },
            { key: 'saved', label: 'Saved', swatch: 'saved', value: formatUsd(saved) },
            {
              key: 'baseline',
              label: 'Baseline, no cache',
              swatch: 'baseline',
              value: formatUsd(baseline),
            },
          ]}
        />
      }
    >
      <ResponsiveContainer width="100%" height={288}>
        <ComposedChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <defs>
            <linearGradient id="fill-actual" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={colors.actual} stopOpacity={0.62} />
              <stop offset="100%" stopColor={colors.actual} stopOpacity={0.16} />
            </linearGradient>
            <linearGradient id="fill-saved" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={colors.saved} stopOpacity={0.4} />
              <stop offset="100%" stopColor={colors.saved} stopOpacity={0.08} />
            </linearGradient>
          </defs>

          <CartesianGrid stroke={colors.grid} vertical={false} />
          <XAxis
            dataKey="bucket"
            tickFormatter={(value: string) => formatBucketLabel(value, bucket)}
            tick={tickStyle(colors.axis)}
            stroke={colors.grid}
            minTickGap={28}
            tickMargin={8}
          />
          <YAxis
            tickFormatter={(value: number) => formatUsdCompact(value)}
            tick={tickStyle(colors.axis)}
            stroke={colors.grid}
            width={62}
          />
          <Tooltip
            content={<CostTooltip />}
            cursor={{ stroke: colors.cursor, strokeWidth: 1 }}
          />

          <Area
            type="monotone"
            dataKey="cost_usd"
            stackId="spend"
            stroke={colors.actual}
            strokeWidth={1.75}
            fill="url(#fill-actual)"
            isAnimationActive={false}
            name="Actual spend"
          />
          <Area
            type="monotone"
            dataKey="saved_usd"
            stackId="spend"
            stroke={colors.saved}
            strokeWidth={1}
            fill="url(#fill-saved)"
            isAnimationActive={false}
            name="Saved"
          />
          <Line
            type="monotone"
            dataKey="baseline_usd"
            stroke={colors.baseline}
            strokeWidth={1.25}
            strokeDasharray="4 4"
            dot={false}
            isAnimationActive={false}
            name="Baseline"
          />
        </ComposedChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

function CostTooltip({ active, payload }: ChartTooltipProps<TimeseriesPoint>) {
  const datum = firstDatum(payload);
  if (!active || !datum) return null;

  return (
    <div className="tooltip">
      <p className="tooltip__title">{formatTimestamp(datum.bucket)}</p>
      <dl className="tooltip__list">
        <div className="tooltip__row">
          <dt>Actual spend</dt>
          <dd>{formatUsd(datum.cost_usd)}</dd>
        </div>
        <div className="tooltip__row">
          <dt>Saved</dt>
          <dd>{formatUsd(datum.saved_usd)}</dd>
        </div>
        <div className="tooltip__row">
          <dt>Baseline</dt>
          <dd>{formatUsd(datum.baseline_usd)}</dd>
        </div>
        <div className="tooltip__row">
          <dt>Requests</dt>
          <dd>{datum.requests}</dd>
        </div>
      </dl>
    </div>
  );
}
