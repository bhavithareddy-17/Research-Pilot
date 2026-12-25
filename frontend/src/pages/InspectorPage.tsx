import { useState, type FormEvent } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Search } from 'lucide-react';
import { api, ApiError, type SearchHitDTO } from '@/api/client';
import { Button } from '@/components/ui/Button';
import { Badge, Card, Input } from '@/components/ui/Controls';
import { EmptyState, ErrorBanner, Spinner } from '@/components/States';

function StageColumn({ title, subtitle, hits }: { title: string; subtitle: string; hits: SearchHitDTO[] }) {
  return (
    <section className="flex min-w-0 flex-col rounded-xl border border-[var(--border)] bg-[var(--surface)]">
      <header className="border-b border-[var(--border)] px-3.5 py-2.5">
        <h2 className="text-sm font-semibold">{title}</h2>
        <p className="text-[11px] text-[var(--fg-muted)]">{subtitle}</p>
      </header>
      <div className="max-h-[65vh] space-y-2.5 overflow-y-auto p-3">
        {hits.length === 0 ? (
          <p className="py-6 text-center text-xs text-[var(--fg-muted)]">No results.</p>
        ) : (
          hits.map((hit, idx) => (
            <article
              key={`${hit.chunk_id}-${idx}`}
              className="rounded-lg border border-[var(--border)] bg-[var(--bg)] p-2.5 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-1">
                <span className="font-semibold text-[var(--accent)]">
                  #{idx + 1} · p.{hit.page}
                </span>
                <span className="font-mono text-[11px] text-[var(--fg-muted)]">
                  {hit.score.toFixed(4)}
                </span>
              </div>
              <p className="mt-1 truncate font-medium text-[var(--fg)]">{hit.document_title}</p>
              <div className="mt-1 flex flex-wrap gap-1">
                <Badge className="px-1.5 py-0 text-[10px] capitalize">{hit.type}</Badge>
                {hit.dense_rank && (
                  <Badge className="px-1.5 py-0 text-[10px]">D:{hit.dense_rank}</Badge>
                )}
                {hit.sparse_rank && (
                  <Badge className="px-1.5 py-0 text-[10px]">S:{hit.sparse_rank}</Badge>
                )}
              </div>
              <p className="mt-2 line-clamp-4 leading-relaxed text-[var(--fg-muted)]">
                {hit.snippet}
              </p>
            </article>
          ))
        )}
      </div>
    </section>
  );
}

export function InspectorPage() {
  const [query, setQuery] = useState('');
  const [selectedDocs, setSelectedDocs] = useState<string[]>([]);
  const [preferredType, setPreferredType] = useState<'none' | 'figure' | 'table'>('none');
  const [comparison, setComparison] = useState(false);

  const docsQuery = useQuery({
    queryKey: ['documents', ''],
    queryFn: () => api.documents.list(),
  });
  const readyDocs = (docsQuery.data?.items ?? []).filter((d) => d.status === 'ready');

  const searchMutation = useMutation({
    mutationFn: () =>
      api.search({
        query: query.trim(),
        document_ids: selectedDocs,
        preferred_type: preferredType === 'none' ? null : preferredType,
        comparison,
        top_k: 8,
      }),
  });

  const toggleDoc = (id: string) => {
    setSelectedDocs((prev) =>
      prev.includes(id) ? prev.filter((d) => d !== id) : [...prev, id],
    );
  };

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    searchMutation.mutate();
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-serif-paper text-3xl font-semibold tracking-tight">
          Retrieval inspector
        </h1>
        <p className="mt-1 text-sm text-[var(--fg-muted)]">
          Compare dense vector, sparse BM25 keyword, RRF-fused (k = 60), and reranked results side
          by side.
        </p>
      </div>

      <Card className="p-4 sm:p-5">
        <form onSubmit={onSubmit} className="space-y-4">
          <div className="flex flex-col gap-2 sm:flex-row">
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Enter a test query to inspect every retrieval stage…"
              aria-label="Search query"
              className="flex-1"
            />
            <Button type="submit" disabled={searchMutation.isPending || !query.trim()}>
              {searchMutation.isPending ? <Spinner className="h-4 w-4" /> : <Search className="h-4 w-4" />}
              Run search
            </Button>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label className="flex items-center gap-2">
              <span className="text-[var(--fg-muted)]">Favor type:</span>
              <select
                value={preferredType}
                onChange={(e) => setPreferredType(e.target.value as 'none' | 'figure' | 'table')}
                className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-xs"
              >
                <option value="none">Any</option>
                <option value="table">Table</option>
                <option value="figure">Figure</option>
              </select>
            </label>

            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={comparison}
                onChange={(e) => setComparison(e.target.checked)}
                className="accent-[var(--accent)]"
              />
              <span>Comparison balance (include every selected paper)</span>
            </label>
          </div>

          {readyDocs.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {readyDocs.map((doc) => {
                const active = selectedDocs.includes(doc.id);
                return (
                  <button
                    key={doc.id}
                    type="button"
                    onClick={() => toggleDoc(doc.id)}
                    className={`cursor-pointer rounded-full border px-2.5 py-1 text-xs transition-colors ${
                      active
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                        : 'border-[var(--border)] bg-[var(--surface-muted)] text-[var(--fg-muted)] hover:text-[var(--fg)]'
                    }`}
                  >
                    {doc.title || doc.filename}
                  </button>
                );
              })}
            </div>
          )}
        </form>
      </Card>

      {searchMutation.isError && (
        <ErrorBanner
          message={
            searchMutation.error instanceof ApiError
              ? searchMutation.error.message
              : 'Search failed.'
          }
        />
      )}

      {!searchMutation.data && !searchMutation.isPending ? (
        <EmptyState
          icon={<Search className="h-6 w-6" />}
          title="No search run yet"
          description="Enter a query above to inspect dense, keyword, fused, and reranked candidates."
        />
      ) : searchMutation.data ? (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
          <StageColumn
            title="Dense"
            subtitle="BAAI/bge-m3 semantic similarity"
            hits={searchMutation.data.dense}
          />
          <StageColumn
            title="Sparse (keyword)"
            subtitle="BM25 lexical matching"
            hits={searchMutation.data.sparse}
          />
          <StageColumn
            title="Fused (RRF k=60)"
            subtitle="Combined dense + sparse ranking"
            hits={searchMutation.data.fused}
          />
          <StageColumn
            title="Reranked"
            subtitle="Final cross-encoder top results"
            hits={searchMutation.data.reranked}
          />
        </div>
      ) : null}
    </div>
  );
}
