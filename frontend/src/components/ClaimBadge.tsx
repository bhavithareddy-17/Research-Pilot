import { AlertTriangle, CheckCircle2, HelpCircle, XCircle } from 'lucide-react';
import { cn } from '@/lib/utils';

export type ClaimLabelType = 'supported' | 'unsupported' | 'contradicted' | 'uncited';

const META: Record<
  ClaimLabelType,
  { label: string; icon: typeof CheckCircle2; style: string }
> = {
  supported: {
    label: 'Supported',
    icon: CheckCircle2,
    style:
      'bg-[var(--supported-bg)] text-[var(--supported-fg)] border-[var(--supported-border)]',
  },
  unsupported: {
    label: 'Unsupported',
    icon: AlertTriangle,
    style:
      'bg-[var(--unsupported-bg)] text-[var(--unsupported-fg)] border-[var(--unsupported-border)]',
  },
  contradicted: {
    label: 'Contradicted',
    icon: XCircle,
    style:
      'bg-[var(--contradicted-bg)] text-[var(--contradicted-fg)] border-[var(--contradicted-border)]',
  },
  uncited: {
    label: 'Uncited',
    icon: HelpCircle,
    style: 'bg-[var(--uncited-bg)] text-[var(--uncited-fg)] border-[var(--uncited-border)]',
  },
};

export function ClaimBadge({
  label,
  score,
  className,
}: {
  label: string;
  score?: number | null;
  className?: string;
}) {
  const key: ClaimLabelType =
    label === 'supported' ||
    label === 'unsupported' ||
    label === 'contradicted' ||
    label === 'uncited'
      ? label
      : 'uncited';
  const cfg = META[key];
  const Icon = cfg.icon;

  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium whitespace-nowrap',
        cfg.style,
        className,
      )}
    >
      <Icon className="h-3 w-3 shrink-0" aria-hidden="true" />
      <span>{cfg.label}</span>
      {typeof score === 'number' && (
        <span className="opacity-75">{Math.round(score * 100)}%</span>
      )}
    </span>
  );
}
