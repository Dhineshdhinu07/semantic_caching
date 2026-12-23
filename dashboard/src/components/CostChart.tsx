import {
  Area,
  CartesianGrid,
  ComposedChart,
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
import { EmptyState } from './Panel';

interface CostChartProps {
  points: readonly TimeseriesPoint[];
  bucket: Bucket;
  rangeLabel: string;
}

/**
 * The signature. Actual spend and the savings sit in one stack, so the top edge
 * of the stack is exactly the no-cache baseline and the band between the two
 * lines is exactly the money the cache and the router kept. The measured series
 * is ink; the counterfactual and the gap it leaves are the screen's one accent,
 * because that gap is the whole argument for running this service.
 */
export function CostChart({ points, bucket, rangeLabel }: CostChartProps) {
  const colors = chartColors();
  const data = points.map((point) => ({ ...point }));

  const actual = points.reduce((sum, point) => sum + point.cost_usd, 0);
  const baseline = points.reduce((sum, point) => sum + point.baseline_usd, 0);
  const saved = baseline - actual;
  const savedPct = baseline > 0 ? (saved / baseline) * 100 : 0;

  if (points.length === 0) {
    return (
      <EmptyState
        line={`No cost recorded in the ${rangeLabel}.`}
        support="Nothing reached the gateway in this window, so there is no spend to set against a baseline. Widen the range to look further back."
      />
    );
  }

  const caption =
    `Spend over the ${rangeLabel}: ${formatUsd(actual)} actual against a ${formatUsd(baseline)} ` +
    `no-cache baseline. The shaded band is ${formatUsd(saved)} kept, ${savedPct.toFixed(1)} percent.`;

  return (
    <ChartFrame
      caption={caption}
      legend={
        <ChartLegend
          items={[
            { key: 'actual', label: 'actual spend', swatch: 'actual', value: formatUsd(actual) },
            { key: 'saved', label: 'saved', swatch: 'saved', value: formatUsd(saved) },
            {
              key: 'baseline',
              label: 'baseline, no cache',
              swatch: 'baseline',
              value: formatUsd(baseline),
            },
          ]}
        />
      }
    >
      <ResponsiveContainer width="100%" height={300} className="blueprint">
        <ComposedChart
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
            tickFormatter={(value: number) => formatUsdCompact(value)}
            tick={tickStyle(colors.axis)}
            stroke={colors.grid}
            width={62}
          />
          <Tooltip content={<CostTooltip />} cursor={{ stroke: colors.cursor, strokeWidth: 1 }} />

          <Area
            type="monotone"
            dataKey="cost_usd"
            stackId="spend"
            stroke={colors.actual}
            strokeWidth={2}
            fill={colors.actualFill}
            isAnimationActive={false}
            name="Actual spend"
          />
          <Area
            type="monotone"
            dataKey="saved_usd"
            stackId="spend"
            stroke={colors.baseline}
            strokeWidth={2}
            fill={colors.savedFill}
            isAnimationActive={false}
            name="Saved"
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
