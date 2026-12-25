import { useQuery } from '@tanstack/react-query';
import { api } from '@/api/client';
import { Card } from '@/components/ui/Controls';
import { ErrorBanner, Spinner } from '@/components/States';

function ProgressMeter({ used, limit, label }: { used: number; limit: number; label: string }) {
  const pct = limit > 0 ? Math.min(100, Math.round((used / limit) * 100)) : 0;
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-[var(--fg)]">{label}</span>
        <span className="text-[var(--fg-muted)]">
          {used} / {limit}
        </span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--surface-muted)]">
        <div
          className="h-full rounded-full bg-[var(--accent)] transition-all"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

export function UsagePage() {
  const usageQuery = useQuery({
    queryKey: ['usage'],
    queryFn: api.usage,
    refetchInterval: 30_000,
  });

  if (usageQuery.isLoading) {
    return (
      <div className="flex items-center justify-center py-12 text-sm text-[var(--fg-muted)]">
        <Spinner className="mr-2" /> Loading usage…
      </div>
    );
  }
  if (usageQuery.isError || !usageQuery.data) {
    return (
      <ErrorBanner
        message="Could not load usage limits."
        onRetry={() => void usageQuery.refetch()}
      />
    );
  }

  const data = usageQuery.data;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-serif-paper text-3xl font-semibold tracking-tight">Usage</h1>
        <p className="mt-1 text-sm text-[var(--fg-muted)]">
          Daily limits for UTC date <span className="font-medium text-[var(--fg)]">{data.date_utc}</span>.
          Shared Gemini quotas protect the free-tier API key across all users.
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2">
        <Card className="p-5">
          <p className="text-xs font-medium tracking-wide text-[var(--fg-muted)] uppercase">
            Questions remaining today
          </p>
          <p className="font-serif-paper mt-2 text-4xl font-semibold">
            {data.questions_remaining}
          </p>
          <div className="mt-4">
            <ProgressMeter
              used={data.questions_used}
              limit={data.questions_limit}
              label="Personal daily question cap"
            />
          </div>
        </Card>

        <Card className="p-5">
          <p className="text-xs font-medium tracking-wide text-[var(--fg-muted)] uppercase">
            Uploads remaining today
          </p>
          <p className="font-serif-paper mt-2 text-4xl font-semibold">{data.uploads_remaining}</p>
          <div className="mt-4">
            <ProgressMeter
              used={data.uploads_used}
              limit={data.uploads_limit}
              label="Personal daily upload cap"
            />
          </div>
        </Card>
      </div>

      <div className="space-y-3">
        <h2 className="font-serif-paper text-xl font-semibold">Gemini model quotas</h2>
        <div className="grid gap-4 sm:grid-cols-2">
          {data.models.map((m) => (
            <Card key={m.model} className="space-y-4 p-5">
              <div>
                <h3 className="font-mono text-sm font-semibold">{m.model}</h3>
                <p className="mt-0.5 text-xs text-[var(--fg-muted)]">
                  Your usage today: {m.user_calls_today} calls · {m.user_tokens_today} tokens
                </p>
              </div>
              <ProgressMeter used={m.rpm_used} limit={m.rpm_limit} label="Shared RPM (minute)" />
              <ProgressMeter used={m.rpd_used} limit={m.rpd_limit} label="Shared RPD (day)" />
            </Card>
          ))}
        </div>
      </div>
    </div>
  );
}
