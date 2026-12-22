import type { Health, Resource } from '../api/types';

const CHECK_LABELS: Record<keyof Health['checks'], string> = {
  redis: 'redis',
  postgres: 'postgres',
  provider: 'provider',
  embedder: 'embedder',
};

const CHECK_ORDER: readonly (keyof Health['checks'])[] = [
  'redis',
  'postgres',
  'provider',
  'embedder',
];

/**
 * Dependency state from the gateway's own /health probe. Each dependency is a
 * word, not a dot: colour alone would leave the state unreadable to anyone who
 * cannot separate the two hues, and "down" is worth spelling out.
 */
export function HealthStrip({ health }: { health: Resource<Health> }) {
  if (health.status === 'loading') {
    return (
      <p className="health health--pending" role="status">
        checking dependencies
      </p>
    );
  }

  if (health.status === 'error') {
    return (
      <p className="health health--pending" role="status">
        health unknown
      </p>
    );
  }

  const { status, checks } = health.data;

  return (
    <div className="health">
      <span className={`health__status health__status--${status}`}>
        {status === 'ok' ? 'all systems ok' : 'degraded'}
      </span>
      <ul className="health__list">
        {CHECK_ORDER.map((key) => (
          <li key={key} className="health__item">
            <span className="health__name">{CHECK_LABELS[key]}</span>
            <span className={`health__state health__state--${checks[key] ? 'up' : 'down'}`}>
              {checks[key] ? 'up' : 'down'}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}
