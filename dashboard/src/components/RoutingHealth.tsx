import type { ModelTier, StatsSummary } from '../api/types';
import { formatInt, formatRatio } from '../lib/format';
import { MODEL_TIERS } from '../lib/tiers';
import { EmptyState } from './Panel';
import { TierBar } from './TierBar';

const TIER_COPY: Record<ModelTier, string> = {
  small: 'Small',
  medium: 'Medium',
  large: 'Large',
};

const TIER_HELP: Record<ModelTier, string> = {
  small: 'the cheapest model the classifier would accept',
  medium: 'the default model for an ordinary question',
  large: 'reserved for long or low-confidence work',
};

/**
 * Whether the router is behaving: how often it had to escalate, how often the
 * semantic verifier vetoed a candidate, and where the traffic actually landed.
 */
export function RoutingHealth({ summary }: { summary: StatsSummary }) {
  const byTier = summary.routing.by_tier;
  const routed = MODEL_TIERS.reduce((sum, tier) => sum + byTier[tier], 0);
  const semantic = summary.cache.by_tier.semantic;
  const rejects = summary.cache.verification_rejects;
  const rejectRate = semantic + rejects > 0 ? rejects / (semantic + rejects) : 0;

  if (routed === 0 && rejects === 0) {
    return (
      <EmptyState
        line="The router has not had to choose yet."
        support="Nothing in this window got past the cache, so the router never picked a tier. Widen the range to look further back."
      />
    );
  }

  const segments = MODEL_TIERS.map((tier) => ({
    key: tier,
    swatch: tier,
    label: TIER_COPY[tier],
    help: TIER_HELP[tier],
    value: byTier[tier],
  }));

  const ariaLabel =
    'Requests by model tier: ' +
    MODEL_TIERS.map((tier) => `${TIER_COPY[tier]} ${formatInt(byTier[tier])}`).join(', ');

  return (
    <div className="routing">
      <dl className="figures">
        <div className="figures__item">
          <dt className="figures__label">escalation rate</dt>
          <dd className="figures__value">{formatRatio(summary.routing.escalation_rate)}</dd>
          <dd className="figures__support">
            of {formatInt(routed)} routed requests moved up a tier
          </dd>
        </div>
        <div className="figures__item">
          <dt className="figures__label">verification rejects</dt>
          <dd className="figures__value">{formatInt(rejects)}</dd>
          <dd className="figures__support">
            {formatRatio(rejectRate)} of semantic candidates failed the check
          </dd>
        </div>
        <div className="figures__item">
          <dt className="figures__label">routed to a model</dt>
          <dd className="figures__value">{formatInt(routed)}</dd>
          <dd className="figures__support">
            {formatRatio(summary.requests.total > 0 ? routed / summary.requests.total : 0)} of all
            requests
          </dd>
        </div>
      </dl>

      <TierBar segments={segments} ariaLabel={ariaLabel} title="requests by model tier" />
    </div>
  );
}
