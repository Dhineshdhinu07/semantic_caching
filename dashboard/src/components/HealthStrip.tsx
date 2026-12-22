import type { Health, Resource } from '../api/types';

const CHECK_LABELS: Record<keyof Health['checks'], string> = {
  redis: 'Redis',
  postgres: 'Postgres',
  provider: 'Model provider',
  embedder: 'Embedder',
};

const CHECK_ORDER: readonly (keyof Health['checks'])[] = ['redis', 'postgres', 'provider', 'embedder'];

/** Dependency dots for the gateway's own /health probe. */
export function HealthStrip({ health }: { health: Resource<Health> }) {
  if (health.status === 'loading') {
    return (
      <p className="health health--muted" role="status">
        Checking dependencies
      </p>
    );
  }

  if (health.status === 'error') {
    return (
      <p className="health health--muted" role="status">
        Health unknown
      </p>
    );
  }

  const { status, checks } = health.data;

  return (
    <div className="health">
      <span className={`health__status health__status--${status}`}>
        {status === 'ok' ? 'All systems ok' : 'Degraded'}
      </span>
      <ul className="health__list">
        {CHECK_ORDER.map((key) => (
          <li key={key} className="health__item">
            <span
              className={`health__dot health__dot--${checks[key] ? 'up' : 'down'}`}
              aria-hidden="true"
            />
            <span className="health__name">{CHECK_LABELS[key]}</span>
            <span className="visually-hidden">{checks[key] ? 'up' : 'down'}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
