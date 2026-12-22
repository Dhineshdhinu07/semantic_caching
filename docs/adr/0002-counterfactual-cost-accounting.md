# ADR 0002: Savings are measured against a per-request counterfactual

- Status: accepted
- Date: 2026-12-23

## Context

The product claim is "reduced LLM cost". A claim like that is only worth as much as the
method behind it, and the usual methods are weak:

- *"We cut cost 60%"* against a remembered invoice — confounded by traffic changes.
- *"Hit rate × average cost"* — assumes cached requests would have cost the average,
  when in practice repeated questions skew cheap or expensive.
- A before/after deploy comparison — confounded by everything else that shipped.

## Decision

Every request stores two numbers:

- `cost_usd` — what it actually cost (zero on a cache hit)
- `baseline_cost_usd` — what it would have cost under the naive policy: no cache, the
  baseline model from `config/pricing.yaml`

Savings is `sum(baseline_cost_usd - cost_usd)` over any window, sliceable by tenant,
model and time. On a cache hit, baseline cost is priced from the token counts recorded
on the cached entry, so a hit is credited with what it genuinely avoided.

Tariffs live in `config/pricing.yaml`. Money is computed in `Decimal` and exposed as
float only at the API boundary.

## Consequences

**Good.** The headline figure is a subtraction over measured rows, defensible under
questioning, and sliceable. It stays correct when traffic mix changes, because it is
computed per request rather than in aggregate.

**Bad.** It depends on the pricing file being accurate. A stale tariff silently corrupts
every figure — which is exactly why the file carries a prominent verification warning
and lives outside the code.

**Honest limitation.** The counterfactual assumes the baseline policy would have
produced an acceptable answer for every request. It measures avoided spend, not avoided
spend *at equal quality*. That second claim needs the eval suite, which is why the two
are reported separately and never merged into one number.
