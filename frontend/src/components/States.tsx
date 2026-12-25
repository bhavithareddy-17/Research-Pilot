import type { ReactNode } from 'react';
import { cn } from '@/lib/utils';

export function EmptyState({
  icon,
  title,
  description,
  action,
  className,
}: {
  icon?: ReactNode;
  title: string;
  description: string;
  action?: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        'flex flex-col items-center justify-center rounded-xl border border-dashed border-[var(--border)] bg-[var(--surface)]/50 px-6 py-10 text-center',
        className,
      )}
    >
      {icon && (
        <div className="mb-3 rounded-full bg-[var(--surface-muted)] p-3 text-[var(--fg-muted)]">
          {icon}
        </div>
      )}
      <h3 className="font-serif-paper text-lg font-semibold text-[var(--fg)]">{title}</h3>
      <p className="mt-1 max-w-sm text-sm text-[var(--fg-muted)]">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorBanner({
  message,
  onRetry,
  className,
}: {
  message: string;
  onRetry?: () => void;
  className?: string;
}) {
  return (
    <div
      role="alert"
      className={cn(
        'flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--contradicted-border)] bg-[var(--contradicted-bg)] px-4 py-3 text-sm text-[var(--contradicted-fg)]',
        className,
      )}
    >
      <span>{message}</span>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="cursor-pointer rounded-md border border-current px-2.5 py-1 text-xs font-medium hover:opacity-80"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function Spinner({ className }: { className?: string }) {
  return (
    <span
      role="status"
      aria-label="Loading"
      className={cn(
        'inline-block h-4 w-4 animate-spin rounded-full border-2 border-[var(--border)] border-t-[var(--accent)]',
        className,
      )}
    />
  );
}
