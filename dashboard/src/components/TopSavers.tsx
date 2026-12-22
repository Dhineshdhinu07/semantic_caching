import type { TopSaver } from '../api/types';
import { formatInt, formatUsd, shortHash } from '../lib/format';
import { EmptyState } from './Panel';

/** Which cached answers are actually paying for themselves. */
export function TopSavers({ savers }: { savers: readonly TopSaver[] }) {
  if (savers.length === 0) {
    return (
      <EmptyState
        line="Nothing has been served from the cache yet."
        support="An entry appears the second time a question is asked. Widen the range, or ask the same question twice."
      />
    );
  }

  const peak = savers.reduce((max, saver) => Math.max(max, saver.saved_usd), 0);

  return (
    <ol className="savers">
      {savers.map((saver) => {
        const ratio = peak > 0 ? Math.max(0.04, saver.saved_usd / peak) : 0;
        return (
          <li key={saver.query_hash} className="savers__item">
            <p className="savers__query">
              {saver.query_preview ?? (
                <span className="savers__hash">{shortHash(saver.query_hash)}</span>
              )}
            </p>
            <div className="bar" aria-hidden="true">
              <span className="bar__fill" style={{ transform: `scaleX(${ratio})` }} />
            </div>
            <p className="savers__stats">
              <span className="savers__saved">{formatUsd(saver.saved_usd)}</span>
              <span className="savers__hits">{formatInt(saver.hits)} hits</span>
            </p>
          </li>
        );
      })}
    </ol>
  );
}
