import { useEffect, useState } from 'react';
import { Document, Page, pdfjs } from 'react-pdf';
import 'react-pdf/dist/Page/AnnotationLayer.css';
import 'react-pdf/dist/Page/TextLayer.css';
import { ChevronLeft, ChevronRight, FileText, ZoomIn, ZoomOut } from 'lucide-react';
import type { BBox } from '@/api/client';
import { Button } from '@/components/ui/Button';
import { ErrorBoundary } from '@/components/ErrorBoundary';
import { EmptyState, ErrorBanner, Spinner } from '@/components/States';

// Bundle PDF.js worker via Vite import.meta.url (matching react-pdf 11 / pdfjs-dist 6).
pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  'pdfjs-dist/build/pdf.worker.min.mjs',
  import.meta.url,
).toString();

const PDF_OPTIONS = { withCredentials: true };

interface PdfViewerPanelProps {
  fileUrl: string | null;
  title: string | null;
  targetPage: number;
  highlightBoxes: BBox[];
  highlightSnippet: string | null;
}

export function PdfViewerPanel({
  fileUrl,
  title,
  targetPage,
  highlightBoxes,
  highlightSnippet,
}: PdfViewerPanelProps) {
  const [numPages, setNumPages] = useState<number>(0);
  const [page, setPage] = useState<number>(targetPage || 1);
  const [scale, setScale] = useState<number>(1.0);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [pageSize, setPageSize] = useState<{ width: number; height: number } | null>(null);

  useEffect(() => {
    if (targetPage >= 1) {
      setPage(targetPage);
    }
  }, [targetPage, fileUrl]);

  useEffect(() => {
    setLoadError(null);
    setNumPages(0);
  }, [fileUrl]);

  if (!fileUrl) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <EmptyState
          icon={<FileText className="h-6 w-6" />}
          title="No paper selected"
          description="Select a ready paper on the left or click a citation chip to open the highlighted source passage."
        />
      </div>
    );
  }

  const boxesOnPage = highlightBoxes.filter((b) => b.page === page);

  return (
    <div className="flex h-full flex-col bg-[var(--surface-muted)]/60">
      {/* Toolbar */}
      <div className="flex h-11 shrink-0 items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface)] px-3">
        <span className="font-serif-paper min-w-0 truncate text-xs font-semibold">
          {title || 'Paper viewer'}
        </span>

        <div className="flex shrink-0 items-center gap-1">
          <Button
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            disabled={page <= 1}
            aria-label="Previous page"
            onClick={() => setPage((p) => Math.max(1, p - 1))}
          >
            <ChevronLeft className="h-4 w-4" />
          </Button>
          <span className="min-w-[56px] text-center text-xs tabular-nums text-[var(--fg-muted)]">
            {page} / {numPages || '—'}
          </span>
          <Button
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            disabled={numPages > 0 && page >= numPages}
            aria-label="Next page"
            onClick={() => setPage((p) => (numPages ? Math.min(numPages, p + 1) : p + 1))}
          >
            <ChevronRight className="h-4 w-4" />
          </Button>

          <span className="mx-1 h-4 w-px bg-[var(--border)]" aria-hidden="true" />

          <Button
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            aria-label="Zoom out"
            onClick={() => setScale((s) => Math.max(0.6, Number((s - 0.15).toFixed(2))))}
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </Button>
          <span className="min-w-[40px] text-center text-[11px] tabular-nums text-[var(--fg-muted)]">
            {Math.round(scale * 100)}%
          </span>
          <Button
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            aria-label="Zoom in"
            onClick={() => setScale((s) => Math.min(2.2, Number((s + 0.15).toFixed(2))))}
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>

      {/* Active citation snippet banner */}
      {highlightSnippet && boxesOnPage.length > 0 && (
        <div className="shrink-0 border-b border-[var(--border)] bg-[var(--accent-soft)] px-3 py-1.5 text-[11px] text-[var(--fg)]">
          <span className="font-semibold text-[var(--accent)]">Highlighted source (p.{page}): </span>
          <span className="line-clamp-2 text-[var(--fg-muted)]">{highlightSnippet}</span>
        </div>
      )}

      {/* Scrollable PDF canvas */}
      <div className="flex-1 overflow-auto p-4">
        {loadError ? (
          <ErrorBanner message={loadError} />
        ) : (
          <div className="mx-auto flex w-fit justify-center">
            <ErrorBoundary fallbackMessage="Could not render PDF file." resetKey={fileUrl}>
              <Document
                file={fileUrl}
                options={PDF_OPTIONS}
                onLoadSuccess={({ numPages: count }) => setNumPages(count)}
                onLoadError={() => setLoadError('Could not render PDF file.')}
                onSourceError={() => setLoadError('Could not load PDF file.')}
                loading={
                  <div className="flex items-center gap-2 py-12 text-sm text-[var(--fg-muted)]">
                    <Spinner /> Loading PDF…
                  </div>
                }
              >
                <div className="relative shadow-md">
                  <Page
                    pageNumber={page}
                    scale={scale}
                    renderTextLayer
                    renderAnnotationLayer
                    onLoadSuccess={(pdfPage) => {
                      const vp = pdfPage.getViewport({ scale: 1 });
                      setPageSize({ width: vp.width, height: vp.height });
                    }}
                  />
                  {/* Highlight overlay matching extracted bounding boxes */}
                  {boxesOnPage.map((box, idx) => {
                    const baseW = box.page_width || pageSize?.width || 595;
                    const baseH = box.page_height || pageSize?.height || 842;
                    const leftPct = (box.x0 / baseW) * 100;
                    const topPct = (box.y0 / baseH) * 100;
                    const widthPct = ((box.x1 - box.x0) / baseW) * 100;
                    const heightPct = ((box.y1 - box.y0) / baseH) * 100;
                    return (
                      <div
                        key={`${box.page}-${idx}`}
                        aria-label={`Highlighted evidence passage on page ${page}`}
                        className="pointer-events-none absolute rounded-sm border border-[var(--accent)] bg-amber-300/35 mix-blend-multiply dark:bg-teal-300/30 dark:mix-blend-screen"
                        style={{
                          left: `${Math.max(0, leftPct)}%`,
                          top: `${Math.max(0, topPct)}%`,
                          width: `${Math.max(1, widthPct)}%`,
                          height: `${Math.max(1, heightPct)}%`,
                        }}
                      />
                    );
                  })}
                </div>
              </Document>
            </ErrorBoundary>
          </div>
        )}
      </div>
    </div>
  );
}
