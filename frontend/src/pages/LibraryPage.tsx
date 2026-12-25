import { useRef, useState, type DragEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  Info,
  MessageSquareText,
  Search,
  Trash2,
  Upload,
} from 'lucide-react';
import { api, ApiError, type DocumentDTO } from '@/api/client';
import { Button } from '@/components/ui/Button';
import { Card, Input } from '@/components/ui/Controls';
import { EmptyState, ErrorBanner, Spinner } from '@/components/States';
import { formatBytes, formatDate } from '@/lib/utils';

const ACTIVE_STATUSES = new Set(['queued', 'parsing', 'describing', 'embedding']);

function StatusPill({ doc }: { doc: DocumentDTO }) {
  if (doc.status === 'ready') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-[var(--supported-border)] bg-[var(--supported-bg)] px-2 py-0.5 text-xs font-medium text-[var(--supported-fg)]">
        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
        Ready
      </span>
    );
  }
  if (doc.status === 'failed') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-[var(--contradicted-border)] bg-[var(--contradicted-bg)] px-2 py-0.5 text-xs font-medium text-[var(--contradicted-fg)]">
        <AlertCircle className="h-3 w-3" aria-hidden="true" />
        Failed
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border)] bg-[var(--surface-muted)] px-2 py-0.5 text-xs font-medium text-[var(--fg-muted)]">
      <Spinner className="h-3 w-3" />
      <span className="capitalize">{doc.status}</span>
      <span>{doc.progress}%</span>
    </span>
  );
}

export function LibraryPage() {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);

  const [search, setSearch] = useState('');
  const [dragging, setDragging] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<DocumentDTO | null>(null);

  const docsQuery = useQuery({
    queryKey: ['documents', search],
    queryFn: () => api.documents.list(search || undefined),
    refetchInterval: (query) => {
      const items = query.state.data?.items ?? [];
      return items.some((d) => ACTIVE_STATUSES.has(d.status)) ? 2500 : false;
    },
  });

  const uploadMutation = useMutation({
    mutationFn: (file: File) => api.documents.upload(file),
    onSuccess: (doc) => {
      setUploadError(null);
      setUploadNotice(
        doc.deduplicated
          ? `"${doc.filename}" is already in your library.`
          : `Uploaded "${doc.filename}". Processing has started.`,
      );
      void qc.invalidateQueries({ queryKey: ['documents'] });
      void qc.invalidateQueries({ queryKey: ['usage'] });
    },
    onError: (err) => {
      setUploadNotice(null);
      setUploadError(err instanceof ApiError ? err.message : 'Upload failed.');
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => api.documents.delete(id),
    onSuccess: () => {
      setConfirmDelete(null);
      void qc.invalidateQueries({ queryKey: ['documents'] });
      void qc.invalidateQueries({ queryKey: ['conversations'] });
    },
  });

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadError('Only .pdf files are supported.');
      return;
    }
    uploadMutation.mutate(file);
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    handleFiles(e.dataTransfer.files);
  };

  const items = docsQuery.data?.items ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-serif-paper text-3xl font-semibold tracking-tight">Library</h1>
          <p className="mt-1 text-sm text-[var(--fg-muted)]">
            Upload text-based research papers (max 25 MB, 100 pages) and track ingestion status.
          </p>
        </div>
        <div className="relative w-full sm:w-64">
          <Search
            className="pointer-events-none absolute top-2.5 left-3 h-4 w-4 text-[var(--fg-muted)]"
            aria-hidden="true"
          />
          <Input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search papers…"
            aria-label="Search papers"
            className="pl-9"
          />
        </div>
      </div>

      {/* Drag-and-drop upload card */}
      <Card
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`flex flex-col items-center justify-center border-2 border-dashed p-8 text-center transition-colors ${
          dragging
            ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
            : 'border-[var(--border)] bg-[var(--surface)]'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,application/pdf"
          className="sr-only"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = '';
          }}
        />
        <Upload className="h-8 w-8 text-[var(--accent)]" aria-hidden="true" />
        <p className="mt-3 text-sm font-medium">
          Drop a PDF here, or{' '}
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="cursor-pointer text-[var(--accent)] underline underline-offset-2"
          >
            choose a file
          </button>
        </p>
        <p className="mt-1 text-xs text-[var(--fg-muted)]">
          Scanned/image-only PDFs are rejected automatically. Duplicate files return the existing
          entry.
        </p>

        {/* Required free-tier Gemini privacy disclosure */}
        <div className="mt-4 flex max-w-xl items-start gap-2 rounded-lg border border-[var(--border)] bg-[var(--surface-muted)] px-3.5 py-2.5 text-left text-xs text-[var(--fg-muted)]">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--accent)]" aria-hidden="true" />
          <span>
            <strong className="font-medium text-[var(--fg)]">Privacy notice:</strong> This
            deployment uses a free-tier Gemini API key. Free-tier content sent for figure
            descriptions or answers may be reviewed and used by Google to improve its products. Do
            not upload confidential or unpublished sensitive material.
          </span>
        </div>

        {uploadMutation.isPending && (
          <div className="mt-4 flex items-center gap-2 text-sm text-[var(--fg-muted)]">
            <Spinner /> Uploading and validating PDF…
          </div>
        )}
      </Card>

      {uploadError && <ErrorBanner message={uploadError} />}
      {uploadNotice && (
        <div className="rounded-lg border border-[var(--supported-border)] bg-[var(--supported-bg)] px-4 py-2.5 text-sm text-[var(--supported-fg)]">
          {uploadNotice}
        </div>
      )}

      {/* Documents list */}
      {docsQuery.isLoading ? (
        <div className="flex items-center justify-center py-12 text-sm text-[var(--fg-muted)]">
          <Spinner className="mr-2" /> Loading your library…
        </div>
      ) : docsQuery.isError ? (
        <ErrorBanner
          message="Could not load documents."
          onRetry={() => void docsQuery.refetch()}
        />
      ) : items.length === 0 ? (
        <EmptyState
          icon={<FileText className="h-6 w-6" />}
          title={search ? 'No matching papers' : 'Your library is empty'}
          description={
            search
              ? 'Try clearing your search filter.'
              : 'Upload a research paper PDF above to parse, index, and start asking verified questions.'
          }
        />
      ) : (
        <div className="grid gap-3">
          {items.map((doc) => (
            <Card
              key={doc.id}
              className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between"
            >
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="font-serif-paper truncate text-base font-semibold">
                    {doc.title || doc.filename}
                  </h2>
                  <StatusPill doc={doc} />
                </div>
                <p className="mt-1 truncate text-xs text-[var(--fg-muted)]">
                  {doc.filename} · {doc.page_count} {doc.page_count === 1 ? 'page' : 'pages'} ·{' '}
                  {formatBytes(doc.file_size)} · Added {formatDate(doc.created_at)}
                </p>
                {doc.status === 'failed' && doc.error && (
                  <p className="mt-1.5 text-xs text-[var(--contradicted-fg)]">{doc.error}</p>
                )}
              </div>

              <div className="flex shrink-0 items-center gap-2">
                {doc.status === 'ready' && (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => navigate(`/workspace?doc=${doc.id}`)}
                  >
                    <MessageSquareText className="h-3.5 w-3.5" aria-hidden="true" />
                    Ask
                  </Button>
                )}
                <Button
                  variant="ghost"
                  size="icon"
                  aria-label={`Delete ${doc.filename}`}
                  onClick={() => setConfirmDelete(doc)}
                >
                  <Trash2 className="h-4 w-4 text-[var(--fg-muted)] hover:text-red-600" />
                </Button>
              </div>
            </Card>
          ))}
        </div>
      )}

      {/* Delete confirmation dialog */}
      {confirmDelete && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-doc-title"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4 backdrop-blur-[1px]"
        >
          <Card className="w-full max-w-md p-6 shadow-lg">
            <h3 id="delete-doc-title" className="font-serif-paper text-lg font-semibold">
              Delete paper?
            </h3>
            <p className="mt-2 text-sm text-[var(--fg-muted)]">
              This permanently removes <strong className="text-[var(--fg)]">{confirmDelete.filename}</strong>,
              its parsed chunks, vectors, and stored PDF file.
            </p>
            <div className="mt-5 flex justify-end gap-2">
              <Button variant="outline" onClick={() => setConfirmDelete(null)}>
                Cancel
              </Button>
              <Button
                variant="danger"
                disabled={deleteMutation.isPending}
                onClick={() => deleteMutation.mutate(confirmDelete.id)}
              >
                {deleteMutation.isPending ? 'Deleting…' : 'Delete permanently'}
              </Button>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
