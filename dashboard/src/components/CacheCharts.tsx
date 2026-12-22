import {
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { Bucket, CacheTier, StatsSummary, TimeseriesPoint } from '../api/types';
import { formatBucketLabel, formatInt, formatRatio, formatTimestamp } from '../lib/format';
import { chartColors } from '../lib/theme';
import type { ChartTooltipProps } from '../lib/chart';
import { firstDatum, tickStyle } from '../lib/chart';
import { CACHE_TIERS, cacheTierHelp, cacheTierLabel } from '../lib/tiers';
import { ChartFrame } from './ChartFrame';

interface HitRatioChartProps {
  points: readonly TimeseriesPoint[];
  bucket: Bucket;
  rangeLabel: string;
}

/** Hit ratio over time, in percent so the axis reads like the headline tile. */
export function HitRatioChart({ points, bucket, rangeLabel }: HitRatioChartProps) {
  const colors = chartColors();
  // null stays null: recharts renders it as a gap, which is what an idle bucket is.
  const data = points.map((point) => ({
    ...point,
    hit_pct: point.hit_ratio === null ? null : point.hit_ratio * 100,
  }));

  // Weight by requests and skip idle buckets, so a quiet hour does not drag the mean.
  const requests = points.reduce((sum, point) => sum + point.requests, 0);
  const hits = points.reduce(
    (sum, point) => sum + point.requests * (point.hit_ratio ?? 0),
    0,
  );
  const mean = requests > 0 ? hits / requests : 0;
  const last = data[data.length - 1];

  const caption =
    points.length === 0
      ? `No requests in the ${rangeLabel}.`
      : `Hit ratio averaged ${formatRatio(mean)} over the ${rangeLabel}, finishing at ` +
        `${formatRatio((last?.hit_pct ?? 0) / 100)}.`;

  return (
    <ChartFrame caption={caption}>
      <ResponsiveContainer width="100%" height={208}>
        <LineChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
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

interface TierSlice {
  tier: CacheTier;
  label: string;
  value: number;
}

/** Donut of the four cache tiers, with the counts spelled out beside it. */
export function CacheTierMix({ summary }: { summary: StatsSummary }) {
  const colors = chartColors();
  const byTier = summary.cache.by_tier;
  const total = CACHE_TIERS.reduce((sum, tier) => sum + byTier[tier], 0);

  const slices: TierSlice[] = CACHE_TIERS.map((tier) => ({
    tier,
    label: cacheTierLabel(tier),
    value: byTier[tier],
  }));

  const caption =
    total === 0
      ? 'No cached or routed requests in this window.'
      : CACHE_TIERS.map(
          (tier) => `${cacheTierLabel(tier)} ${formatRatio(byTier[tier] / total, 0)}`,
        ).join(', ') + '.';

  return (
    <div className="tier-mix">
      <ChartFrame caption={caption}>
        <ResponsiveContainer width="100%" height={176}>
          <PieChart>
            <Pie
              data={slices}
              dataKey="value"
              nameKey="label"
              innerRadius="58%"
              outerRadius="86%"
              paddingAngle={1.5}
              stroke="none"
              isAnimationActive={false}
            >
              {slices.map((slice) => (
                <Cell key={slice.tier} fill={colors.cacheTier[slice.tier]} />
              ))}
            </Pie>
            <Tooltip content={<TierTooltip total={total} />} />
          </PieChart>
        </ResponsiveContainer>
      </ChartFrame>

      <ul className="tier-list">
        {slices.map((slice) => (
          <li key={slice.tier} className="tier-list__item">
            <span className={`legend__swatch legend__swatch--${slice.tier}`} aria-hidden="true" />
            <span className="tier-list__label">
              {slice.label}
              <span className="tier-list__help">{cacheTierHelp(slice.tier)}</span>
            </span>
            <span className="tier-list__count">{formatInt(slice.value)}</span>
            <span className="tier-list__share">
              {formatRatio(total > 0 ? slice.value / total : 0, 0)}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function TierTooltip({
  active,
  payload,
  total,
}: ChartTooltipProps<TierSlice> & { total: number }) {
  const datum = firstDatum(payload);
  if (!active || !datum) return null;

  return (
    <div className="tooltip">
      <p className="tooltip__title">{datum.label}</p>
      <dl className="tooltip__list">
        <div className="tooltip__row">
          <dt>Requests</dt>
          <dd>{formatInt(datum.value)}</dd>
        </div>
        <div className="tooltip__row">
          <dt>Share</dt>
          <dd>{formatRatio(total > 0 ? datum.value / total : 0)}</dd>
        </div>
      </dl>
    </div>
  );
}
