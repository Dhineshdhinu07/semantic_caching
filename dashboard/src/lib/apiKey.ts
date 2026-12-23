/**
 * Where the dashboard's API key lives.
 *
 * sessionStorage, not localStorage: the key is a credential, and it should die with
 * the tab rather than sit on disk until someone clears site data. An operator opening
 * the dashboard tomorrow types it again, which is the correct amount of friction.
 *
 * VITE_API_KEY exists for local development only, so `npm run dev` against a gateway
 * with the dev key does not need a manual step. It is baked into the bundle at build
 * time, so it must never hold a production key.
 */

const STORAGE_KEY = 'semcache.apiKey';

const BUILD_TIME_KEY: string = import.meta.env.VITE_API_KEY ?? '';

function session(): Storage | null {
  // Private browsing and some embedded webviews throw on access rather than on use.
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
}

export function getApiKey(): string {
  const stored = session()?.getItem(STORAGE_KEY);
  if (stored) return stored;
  return BUILD_TIME_KEY;
}

export function hasApiKey(): boolean {
  return getApiKey().length > 0;
}

export function setApiKey(key: string): void {
  const trimmed = key.trim();
  if (!trimmed) {
    clearApiKey();
    return;
  }
  session()?.setItem(STORAGE_KEY, trimmed);
}

export function clearApiKey(): void {
  session()?.removeItem(STORAGE_KEY);
}
