import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { ModelStat } from '../api/types';
import { formatInt, formatIntCompact, formatMs, formatRatio, formatUsd } from '../lib/format';
import { chartColors } from '../lib/theme';
import type { ChartTooltipProps } from '../lib/chart';
import { firstDatum, tickStyle } from '../lib/chart';
import { isModelTier, modelTierClass } from '../lib/tiers';
import { ChartFrame } from './ChartFrame';
import { EmptyState } from './Panel';

export function ModelMix({ models }: { models: readonly ModelStat[] }) {
  if (models.length === 0) {
    return (
      <EmptyState
        line="No request reached a model in this window."
        support="Either the cache answered everything, or nothing came in. Widen the range to see routed traffic."
      />
    );
  }

  return <ModelMixChart models={models} />;
}

function ModelMixChart({ models }: { models: readonly ModelStat[] }) {
  const colors = chartColors();
  const data = models.map((model) => ({ ...model }));
  const totalCost = models.reduce((sum, model) => sum + model.cost_usd, 0);
  const totalRequests = models.reduce((sum, model) => sum + model.requests, 0);

  const caption =
    `${formatInt(totalRequests)} routed calls across ${models.length} models, ` +
    `${formatUsd(totalCost)} in total.`;

  const height = Math.max(176, models.length * 56);

  return (
    <div className="model-mix">
      <ChartFrame caption={caption}>
        <ResponsiveContainer width="100%" height={height}>
          <BarChart
            data={data}
            layout="vertical"
            margin={{ top: 0, right: 12, left: 0, bottom: 0 }}
            accessibilityLayer={false}
          >
            <XAxis
              type="number"
              tickFormatter={(value: number) => formatIntCompact(value)}
              tick={tickStyle(colors.axis)}
              stroke={colors.grid}
              tickMargin={8}
            />
            <YAxis
              type="category"
              dataKey="model"
              tick={tickStyle(colors.axis)}
              stroke={colors.grid}
              width={154}
            />
            <Tooltip
              content={<ModelTooltip />}
              cursor={{ fill: colors.cursor, fillOpacity: 0.12 }}
            />
            <Bar
              dataKey="requests"
              radius={[0, 2, 2, 0]}
              barSize={20}
              isAnimationActive={false}
              name="Requests"
            >
              {data.map((model) => (
                <Cell
                  key={model.model}
                  fill={isModelTier(model.tier) ? colors.modelTier[model.tier] : colors.avg}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </ChartFrame>

      {/* Focusable: the table scrolls sideways below about 700px and holds no
          control of its own, so without this the right-hand columns are
          reachable by pointer only (WCAG 2.1.1). */}
      <div
        className="table-scroll"
        tabIndex={0}
        role="region"
        aria-label="Cost and latency per model, scrollable"
      >
        <table className="data-table data-table--compact">
          <caption className="visually-hidden">Cost and latency per model</caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Tier</th>
              <th scope="col" className="is-numeric">
                Requests
              </th>
              <th scope="col" className="is-numeric">
                Share
              </th>
              <th scope="col" className="is-numeric">
                Cost
              </th>
              <th scope="col" className="is-numeric">
                Average latency
              </th>
            </tr>
          </thead>
          <tbody>
            {models.map((model) => (
              <tr key={model.model}>
                <th scope="row" className="data-table__name">
                  {model.model}
                </th>
                <td>
                  <span className={modelTierClass(model.tier)}>{model.tier}</span>
                </td>
                <td className="is-numeric">{formatInt(model.requests)}</td>
                <td className="is-numeric">{formatRatio(model.share, 0)}</td>
                <td className="is-numeric">{formatUsd(model.cost_usd)}</td>
                <td className="is-numeric">{formatMs(model.avg_latency_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ModelTooltip({ active, payload }: ChartTooltipProps<ModelStat>) {
  const datum = firstDatum(payload);
  if (!active || !datum) return null;

  return (
    <div className="tooltip">
      <p className="tooltip__title">{datum.model}</p>
      <dl className="tooltip__list">
        <div className="tooltip__row">
          <dt>Requests</dt>
          <dd>{formatInt(datum.requests)}</dd>
        </div>
        <div className="tooltip__row">
          <dt>Cost</dt>
          <dd>{formatUsd(datum.cost_usd)}</dd>
        </div>
        <div className="tooltip__row">
          <dt>Average latency</dt>
          <dd>{formatMs(datum.avg_latency_ms)}</dd>
        </div>
      </dl>
    </div>
  );
}
