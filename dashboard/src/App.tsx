import { useState } from 'react';
import { CacheTierMix, HitRatioChart } from './components/CacheCharts';
import { CostChart } from './components/CostChart';
import { DemoBanner } from './components/DemoBanner';
import { HeroRow } from './components/HeroRow';
import { LatencyChart, QuantileRow } from './components/LatencyPanel';
import { ModelMix } from './components/ModelMix';
import { Panel, ResourceSlot } from './components/Panel';
import { RecentFeed } from './components/RecentFeed';
import { RoutingHealth } from './components/RoutingHealth';
import { Topbar } from './components/Topbar';
import { TopSavers } from './components/TopSavers';
import { AUTO_REFRESH_MS, useStats } from './hooks/useStats';
import { useTicker } from './hooks/useTicker';
import type { RangeKey } from './lib/timeRange';

export default function App() {
  const [rangeKey, setRangeKey] = useState<RangeKey>('24h');
  const [autoRefresh, setAutoRefresh] = useState(true);
  const stats = useStats(rangeKey, autoRefresh);

  // Keeps the "updated 12s ago" line truthful between polls.
  useTicker(5000);

  const { range } = stats;

  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to dashboard
      </a>

      <Topbar
        range={range}
        rangeKey={rangeKey}
        onRangeChange={setRangeKey}
        autoRefresh={autoRefresh}
        onAutoRefreshChange={setAutoRefresh}
        onRefresh={stats.refresh}
        refreshing={stats.refreshing}
        updatedAt={stats.updatedAt}
        health={stats.health}
      />

      <main className="main" id="main">
        {stats.demo ? <DemoBanner reason={stats.demo} /> : null}

        <HeroRow summary={stats.summary} rangeLabel={range.label} onRetry={stats.refresh} />

        <div className="grid">
          <Panel
            id="cost"
            className="span-12"
            title="Cost over time"
            hint="Actual spend against what the same traffic would have cost with no cache."
            resource={stats.timeseries}
            onRetry={stats.refresh}
          >
            {(points) => (
              <CostChart points={points} bucket={range.bucket} rangeLabel={range.label} />
            )}
          </Panel>

          <Panel
            id="hit-ratio"
            className="span-7"
            title="Cache hit ratio over time"
            hint="Share of requests answered without calling a model."
            resource={stats.timeseries}
            onRetry={stats.refresh}
          >
            {(points) => (
              <HitRatioChart points={points} bucket={range.bucket} rangeLabel={range.label} />
            )}
          </Panel>

          <Panel
            id="cache-mix"
            className="span-5"
            title="Cache tiers"
            hint="Where each answer came from."
            resource={stats.summary}
            skeleton="split"
            onRetry={stats.refresh}
          >
            {(summary) => <CacheTierMix summary={summary} />}
          </Panel>

          <Panel
            id="latency"
            className="span-12"
            title="Latency"
            hint="p95 and mean per bucket. Cache hits never reach a model, which is what moves p50."
            resource={stats.timeseries}
            onRetry={stats.refresh}
            actions={
              <ResourceSlot resource={stats.summary}>
                {(summary) => <QuantileRow summary={summary} />}
              </ResourceSlot>
            }
          >
            {(points) => (
              <LatencyChart points={points} bucket={range.bucket} rangeLabel={range.label} />
            )}
          </Panel>

          <Panel
            id="models"
            className="span-7"
            title="Model mix"
            hint="Requests and spend per model, for the calls that reached a provider."
            resource={stats.models}
            skeleton="split"
            onRetry={stats.refresh}
          >
            {(models) => <ModelMix models={models} />}
          </Panel>

          <Panel
            id="routing"
            className="span-5"
            title="Routing health"
            hint="How often the router escalated, and how often the verifier vetoed a cache hit."
            resource={stats.summary}
            skeleton="rows"
            onRetry={stats.refresh}
          >
            {(summary) => <RoutingHealth summary={summary} />}
          </Panel>

          <Panel
            id="recent"
            className="span-8 panel--unwindowed"
            title="Latest requests"
            hint={`The newest requests the gateway handled, refreshed every ${Math.round(
              AUTO_REFRESH_MS / 1000,
            )} seconds. This panel is not filtered by the time range above.`}
            resource={stats.recent}
            skeleton="table"
            onRetry={stats.refresh}
            actions={<span className="chip chip--note">All time</span>}
          >
            {(rows) => <RecentFeed rows={rows} />}
          </Panel>

          <Panel
            id="savers"
            className="span-4"
            title="Top savers"
            hint={`The cached answers paying for themselves, ${range.label}.`}
            resource={stats.topSavers}
            skeleton="rows"
            onRetry={stats.refresh}
          >
            {(savers) => <TopSavers savers={savers} />}
          </Panel>
        </div>

        <footer className="footnote">
          <p>
            Baseline is every request answered by the default model with no cache, which is the
            cost this service replaced. Savings on a single request can be negative when the router
            escalates to a larger model.
          </p>
        </footer>
      </main>
    </div>
  );
}
