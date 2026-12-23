import type { ReactNode } from 'react';
import type { Resource } from '../api/types';
import { Skeleton } from './Skeleton';
import type { SkeletonKind } from './Skeleton';

interface PanelProps<T> {
  /** Used to wire the heading to the section for assistive technology. */
  id: string;
  title: string;
  hint?: string;
  resource: Resource<T>;
  onRetry?: () => void;
  className?: string;
  skeleton?: SkeletonKind;
  actions?: ReactNode;
  children: (data: T) => ReactNode;
}

/**
 * One panel owns one endpoint. Loading and error states live here so a single
 * failing request degrades to a retryable message in place, never a blank page.
 */
export function Panel<T>({
  id,
  title,
  hint,
  resource,
  onRetry,
  className,
  skeleton = 'chart',
  actions,
  children,
}: PanelProps<T>) {
  const headingId = `${id}-title`;

  return (
    <section
      className={className ? `panel ${className}` : 'panel'}
      aria-labelledby={headingId}
      aria-busy={resource.status === 'loading'}
    >
      <header className="panel__head">
        <div className="panel__heading">
          <h2 className="panel__title" id={headingId}>
            {title}
          </h2>
          {hint ? <p className="panel__hint">{hint}</p> : null}
        </div>
        {actions ? <div className="panel__actions">{actions}</div> : null}
      </header>

      <div className="panel__body">
        {resource.status === 'loading' ? (
          <Skeleton kind={skeleton} label={`Loading ${title}`} />
        ) : null}
        {resource.status === 'error' ? (
          <PanelError message={resource.message} onRetry={onRetry} />
        ) : null}
        {resource.status === 'ready' ? children(resource.data) : null}
      </div>
    </section>
  );
}

interface PanelErrorProps {
  message: string;
  onRetry?: () => void;
}

export function PanelError({ message, onRetry }: PanelErrorProps) {
  return (
    <div className="state state--error" role="status">
      <p className="state__line">{message}</p>
      {onRetry ? (
        <button type="button" className="button button--quiet" onClick={onRetry}>
          Try again
        </button>
      ) : null}
    </div>
  );
}

interface EmptyStateProps {
  /** What is empty, in the screen's own nouns. */
  line: string;
  /** Why the region is empty, and what fills it. */
  support: string;
}

/** One recipe for every region whose endpoint answered with nothing. */
export function EmptyState({ line, support }: EmptyStateProps) {
  return (
    <div className="state state--empty">
      <p className="state__line">{line}</p>
      <p className="state__support">{support}</p>
    </div>
  );
}

interface ResourceSlotProps<T> {
  resource: Resource<T>;
  fallback?: ReactNode;
  children: (data: T) => ReactNode;
}

/** Renders a small dependent region without the full panel chrome. */
export function ResourceSlot<T>({ resource, fallback, children }: ResourceSlotProps<T>) {
  if (resource.status !== 'ready') return <>{fallback ?? null}</>;
  return <>{children(resource.data)}</>;
}
