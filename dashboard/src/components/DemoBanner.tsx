import type { DemoReason } from '../hooks/useStats';
import { AlertIcon } from './Icons';

const DETAIL: Record<DemoReason, string> = {
  env: 'The build was started with VITE_DEMO=1, so the gateway was never queried.',
  unreachable:
    'The gateway did not answer on /api/v1, so the page fell back to a generated dataset.',
};

/**
 * Non-dismissable on purpose. Generated numbers are never shown without this.
 */
export function DemoBanner({ reason }: { reason: DemoReason }) {
  return (
    <aside className="demo-banner" role="status" aria-label="Demo data notice">
      <AlertIcon className="demo-banner__icon" />
      <p className="demo-banner__text">
        <strong className="demo-banner__lead">Demo data.</strong> Every figure on this page is
        generated for illustration, not measured. {DETAIL[reason]}
      </p>
    </aside>
  );
}
