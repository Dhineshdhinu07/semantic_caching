# semcache-gateway dashboard

React 18 + TypeScript + Vite 5 single-page app that renders the gateway's cost,
cache and latency telemetry. It is built to `dashboard/dist` and served by the
FastAPI app at `/dashboard/`.

## Run it

```bash
cd dashboard
npm install
npm run dev        # http://localhost:5173/dashboard/
```

`npm run dev` proxies `/api` to `http://localhost:8000`, so the dev server talks
to a locally running gateway with no CORS configuration on the Python side. The
app is served under the `/dashboard/` path in dev as well as in production, so
open `http://localhost:5173/dashboard/`, not `/`.

| Script | What it does |
| --- | --- |
| `npm run dev` | Vite dev server with the `/api` proxy |
| `npm run build` | `tsc --noEmit` then a production build into `dist/` |
| `npm run preview` | Serves the built `dist/` locally |
| `npm run typecheck` | Types only, no emit |

## Dependencies

Runtime: `react`, `react-dom`, `recharts`. Build: `vite`, `typescript`,
`@vitejs/plugin-react`, `@types/react`, `@types/react-dom`. Nothing else — no
CSS framework, no component library, no date library, no state library.

`recharts` is pinned to the 3.x line because 2.x is marked no longer active and
receives no fixes. 3.x pulls `@reduxjs/toolkit` and `react-redux` in
transitively for its own internal state, which costs roughly 24 kB gzipped over
2.x. Nothing in this app touches them. Downgrading to `recharts@^2.15` builds
and renders identically if that trade is not worth it here.

Vite is held at 5.x deliberately: Vite 6 requires Node 20 and this machine runs
Node 18.20.8.

## Demo mode

The dashboard never shows a blank page when the gateway is down.

- `VITE_DEMO=1 npm run dev` always renders the generated dataset.
- Otherwise, if **every** stats endpoint fails in a way that means "nothing is
  listening" (network error, timeout, 404 or 5xx), the page falls back to the
  same dataset automatically.

In both cases a banner states that the figures are generated, not measured. The
banner cannot be dismissed, and generated numbers are never rendered without it.
The dataset is seeded, so the shape is stable across refreshes and screenshots;
only the timestamps move. Everything in it is derived from one generated
timeseries, so the hero tiles, the charts and the feed always agree.

## API contract

Typed in `src/api/types.ts`, fetched in `src/api/client.ts`:

```
GET /api/v1/stats/summary?since=&until=
GET /api/v1/stats/timeseries?bucket=hour|minute|day&since=&until=
GET /api/v1/stats/models?since=&until=
GET /api/v1/stats/recent?limit=50
GET /api/v1/stats/top-savers?limit=10
GET /api/v1/health
```

Each endpoint backs one panel and owns its own loading, error and retry state,
so a single failing endpoint degrades to a message in place.

Two conventions the UI assumes, because the contract does not say:

- `cache.hit_ratio` and `routing.escalation_rate` are ratios in `0..1`.
- `cost.saved_pct` is already a percentage in `0..100`.

"Baseline" throughout means **every request answered by the default model with
no cache** — the cost this service replaced. Per-request savings can therefore
be negative when the router escalates to a larger model, and the live feed shows
that honestly.

## Layout of the source

```
src/
  api/        types.ts (the contract), client.ts (fetching), mock.ts (demo data)
  components/ one file per panel, plus small shared primitives
  hooks/      useStats.ts (all six endpoints, polling, demo fallback)
  lib/        format.ts, timeRange.ts, tiers.ts, theme.ts, chart.ts
  styles/     tokens.css (the entire design language), app.css (everything else)
```

## Theming

Every colour, font, radius, spacing step and shadow is a CSS custom property
declared in `src/styles/tokens.css`. No other file contains a literal design
value. Recharts needs real colour strings on SVG attributes, so `lib/theme.ts`
reads the chart tokens off `:root` once at first paint and hands them to the
charts — re-theming still means editing `tokens.css` and nothing else.

A `[data-theme="light"]` block is already defined; setting that attribute on
`<html>` re-skins the page. Charts read their colours once, so a runtime switch
needs a reload.

## Accessibility notes

- Every panel is a landmark `section` wired to its heading.
- Every chart is a `figure` with a `figcaption` that states the finding in
  words, and the canvas carries the same text as its accessible name.
- The time range is a labelled button group using `aria-pressed`; auto-refresh
  is a real checkbox; the refresh button reports its busy state.
- Tables use `caption`, `th[scope]` and per-row status text rather than colour
  alone.
- All motion is `transform`/`opacity` only and is disabled under
  `prefers-reduced-motion: reduce`.
