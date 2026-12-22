import type { CacheTier, ModelTier } from '../api/types';

export const CACHE_TIERS: readonly CacheTier[] = ['local', 'exact', 'semantic', 'miss'];
export const MODEL_TIERS: readonly ModelTier[] = ['small', 'medium', 'large'];

const CACHE_TIER_SET = new Set<string>(CACHE_TIERS);
const MODEL_TIER_SET = new Set<string>(MODEL_TIERS);

export function isCacheTier(value: string): value is CacheTier {
  return CACHE_TIER_SET.has(value);
}

export function isModelTier(value: string): value is ModelTier {
  return MODEL_TIER_SET.has(value);
}

/** CSS modifier for a cache-tier badge; unknown values fall back to a neutral chip. */
export function cacheTierClass(value: string): string {
  return isCacheTier(value) ? `badge badge--${value}` : 'badge badge--unknown';
}

/** CSS modifier for a model-tier chip. */
export function modelTierClass(value: string): string {
  return isModelTier(value) ? `chip chip--${value}` : 'chip chip--unknown';
}

const CACHE_TIER_LABELS: Record<CacheTier, string> = {
  local: 'Local',
  exact: 'Exact',
  semantic: 'Semantic',
  miss: 'Miss',
};

export function cacheTierLabel(value: string): string {
  return isCacheTier(value) ? CACHE_TIER_LABELS[value] : value;
}

const CACHE_TIER_HELP: Record<CacheTier, string> = {
  local: 'served from the in-process LRU',
  exact: 'exact query-hash hit in Redis',
  semantic: 'embedding neighbour above the similarity threshold',
  miss: 'no cache hit, forwarded to a model',
};

export function cacheTierHelp(value: string): string {
  return isCacheTier(value) ? CACHE_TIER_HELP[value] : 'unrecognised cache tier';
}
