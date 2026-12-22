export type SkeletonKind = 'chart' | 'table' | 'rows' | 'tiles' | 'split' | 'figure' | 'stats';

interface SkeletonProps {
  kind: SkeletonKind;
  label: string;
}

const ROW_COUNTS: Record<SkeletonKind, number> = {
  chart: 1,
  table: 7,
  rows: 5,
  tiles: 4,
  split: 2,
  figure: 3,
  stats: 3,
};

/** Placeholder shaped like what is coming, so the layout does not jump. */
export function Skeleton({ kind, label }: SkeletonProps) {
  const rows = Array.from({ length: ROW_COUNTS[kind] }, (_, index) => index);

  return (
    <div className={`skeleton skeleton--${kind}`}>
      <p className="visually-hidden" role="status">
        {label}
      </p>
      {rows.map((row) => (
        <span key={row} className="skeleton__bar" aria-hidden="true" />
      ))}
    </div>
  );
}
