import { useEffect, useState } from 'react';

/**
 * Re-renders on an interval so relative timestamps ("12s ago") stay honest
 * without the owning component having to re-fetch anything.
 */
export function useTicker(intervalMs: number): number {
  const [tick, setTick] = useState(0);

  useEffect(() => {
    const timer = window.setInterval(() => {
      setTick((value) => value + 1);
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [intervalMs]);

  return tick;
}
