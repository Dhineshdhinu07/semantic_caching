import type { ModelTier, StatsSummary } from '../api/types';
import { formatInt, formatRatio } from '../lib/format';
import { MODEL_TIERS } from '../lib/tiers';
import { EscalationIcon } from './Icons';

const TIER_COPY: Record<ModelTier, string> = {
  small: 'Small',
  medium: 'Medium',
  large: 'Large',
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

  return (
    <div className="routing">
      <dl className="figures">
        <div className="figures__item">
          <dt className="figures__label">Escalation rate</dt>
          <dd className="figures__value">
            <EscalationIcon className="figures__icon" />
            {formatRatio(summary.routing.escalation_rate)}
          </dd>
          <dd className="figures__support">
            of {formatInt(routed)} routed requests moved up a tier
          </dd>
        </div>
        <div className="figures__item">
          <dt className="figures__label">Verification rejects</dt>
          <dd className="figures__value">{formatInt(rejects)}</dd>
          <dd className="figures__support">
            {formatRatio(rejectRate)} of semantic candidates failed the check
          </dd>
        </div>
        <div className="figures__item">
          <dt className="figures__label">Routed to a model</dt>
          <dd className="figures__value">{formatInt(routed)}</dd>
          <dd className="figures__support">
            {formatRatio(summary.requests.total > 0 ? routed / summary.requests.total : 0)} of all
            requests
          </dd>
        </div>
      </dl>

      <div className="meter-block">
        <p className="meter-block__title" id="routing-tier-label">
          Requests by model tier
        </p>
        <div
          className="meter"
          role="img"
          aria-label={`Requests by model tier: ${MODEL_TIERS.map(
            (tier) => `${TIER_COPY[tier]} ${formatInt(byTier[tier])}`,
          ).join(', ')}`}
        >
          {MODEL_TIERS.map((tier) => (
            <span
              key={tier}
              className={`meter__segment meter__segment--${tier}`}
              style={{ flexGrow: byTier[tier] }}
            />
          ))}
        </div>
        <ul className="meter-key">
          {MODEL_TIERS.map((tier) => (
            <li key={tier} className="meter-key__item">
              <span className={`legend__swatch legend__swatch--${tier}`} aria-hidden="true" />
              <span className="meter-key__label">{TIER_COPY[tier]}</span>
              <span className="meter-key__value">{formatInt(byTier[tier])}</span>
              <span className="meter-key__share">
                {formatRatio(routed > 0 ? byTier[tier] / routed : 0, 0)}
              </span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
