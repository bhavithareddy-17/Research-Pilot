import { useEffect, useRef, useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useSearchParams } from 'react-router-dom';
import {
  AlertTriangle,
  BookOpen,
  FileText,
  MessageSquarePlus,
  Send,
  Trash2,
} from 'lucide-react';
import {
  api,
  ApiError,
  streamConversationMessage,
  type BBox,
  type DocumentDTO,
  type EvidenceDTO,
  type MessageDTO,
} from '@/api/client';
import { Button } from '@/components/ui/Button';
import { Badge, Textarea } from '@/components/ui/Controls';
import { ClaimBadge } from '@/components/ClaimBadge';
import { SafeMarkdown } from '@/components/SafeMarkdown';
import { EmptyState, ErrorBanner, Spinner } from '@/components/States';
import { PdfViewerPanel } from '@/features/workspace/PdfViewerPanel';
import { useIsMobile } from '@/hooks/useIsMobile';
import { cn } from '@/lib/utils';

const PIPELINE_STAGES = [
  { id: 'analyze', label: 'Analyze' },
  { id: 'retrieve', label: 'Retrieve' },
  { id: 'answer', label: 'Answer' },
  { id: 'verify', label: 'Verify' },
  { id: 'revise', label: 'Revise' },
  { id: 'save', label: 'Save' },
];

export function WorkspacePage() {
  const qc = useQueryClient();
  const isMobile = useIsMobile(960);
  const [searchParams] = useSearchParams();
  const initialDocParam = searchParams.get('doc');

  // Resizable panel widths (desktop)
  const [leftWidth, setLeftWidth] = useState(260);
  const [rightWidth, setRightWidth] = useState(440);
  const draggingRef = useRef<'left' | 'right' | null>(null);

  // Mobile tab state
  const [mobileTab, setMobileTab] = useState<'library' | 'chat' | 'pdf'>('chat');

  // Selection state
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>(
    initialDocParam ? [initialDocParam] : [],
  );
  const [activeConvId, setActiveConvId] = useState<string | null>(null);

  // PDF viewer highlight state
  const [viewerDocId, setViewerDocId] = useState<string | null>(initialDocParam);
  const [viewerPage, setViewerPage] = useState<number>(1);
  const [viewerBoxes, setViewerBoxes] = useState<BBox[]>([]);
  const [viewerSnippet, setViewerSnippet] = useState<string | null>(null);

  // Chat / SSE state
  const [draft, setDraft] = useState('');
  const [activeStage, setActiveStage] = useState<string | null>(null);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [quotaBanner, setQuotaBanner] = useState<{
    message: string;
    retryAfter: number | null;
  } | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const chatEndRef = useRef<HTMLDivElement>(null);

  // Handle mouse drag for resizable dividers
  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!draggingRef.current) return;
      if (draggingRef.current === 'left') {
        setLeftWidth(Math.min(400, Math.max(200, e.clientX)));
      } else {
        const fromRight = window.innerWidth - e.clientX;
        setRightWidth(Math.min(720, Math.max(300, fromRight)));
      }
    };
    const onUp = () => {
      draggingRef.current = null;
      document.body.style.cursor = '';
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, []);

  const docsQuery = useQuery({
    queryKey: ['documents', ''],
    queryFn: () => api.documents.list(),
  });
  const readyDocs = (docsQuery.data?.items ?? []).filter((d) => d.status === 'ready');

  const convsQuery = useQuery({
    queryKey: ['conversations'],
    queryFn: api.conversations.list,
  });

  const activeConvQuery = useQuery({
    queryKey: ['conversation', activeConvId],
    queryFn: () => api.conversations.get(activeConvId!),
    enabled: Boolean(activeConvId),
  });

  // Select first conversation if none chosen
  useEffect(() => {
    if (!activeConvId && convsQuery.data?.items?.length && !initialDocParam) {
      setActiveConvId(convsQuery.data.items[0].id);
    }
  }, [activeConvId, convsQuery.data, initialDocParam]);

  // Sync viewer doc when a conversation loads
  useEffect(() => {
    const convDocs = activeConvQuery.data?.document_ids;
    if (convDocs && convDocs.length > 0 && !viewerDocId) {
      setViewerDocId(convDocs[0]);
      setSelectedDocIds(convDocs);
    }
  }, [activeConvQuery.data, viewerDocId]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [activeConvQuery.data?.messages?.length, activeStage]);

  const createConvMutation = useMutation({
    mutationFn: () =>
      api.conversations.create({
        title: 'New conversation',
        document_ids: selectedDocIds,
      }),
    onSuccess: (conv) => {
      setActiveConvId(conv.id);
      setQuotaBanner(null);
      setStreamError(null);
      void qc.invalidateQueries({ queryKey: ['conversations'] });
    },
  });

  const deleteConvMutation = useMutation({
    mutationFn: (id: string) => api.conversations.delete(id),
    onSuccess: (_, id) => {
      if (activeConvId === id) setActiveConvId(null);
      void qc.invalidateQueries({ queryKey: ['conversations'] });
    },
  });

  const toggleDoc = (doc: DocumentDTO) => {
    setSelectedDocIds((prev) =>
      prev.includes(doc.id) ? prev.filter((id) => id !== doc.id) : [...prev, doc.id],
    );
    if (!viewerDocId) setViewerDocId(doc.id);
  };

  const openCitation = (ev: EvidenceDTO | undefined, fallbackPage: number, boxes: BBox[], snippet: string) => {
    if (ev?.document_id) {
      setViewerDocId(ev.document_id);
    } else if (!viewerDocId && selectedDocIds[0]) {
      setViewerDocId(selectedDocIds[0]);
    }
    setViewerPage(ev?.page ?? fallbackPage);
    setViewerBoxes(boxes.length > 0 ? boxes : ev?.bboxes ?? []);
    setViewerSnippet(snippet || ev?.snippet || null);
    if (isMobile) setMobileTab('pdf');
  };

  const handleAsk = async (e: FormEvent) => {
    e.preventDefault();
    const question = draft.trim();
    if (!question || isStreaming) return;
    setStreamError(null);
    setQuotaBanner(null);
    setDraft('');

    let targetConvId = activeConvId;
    if (!targetConvId) {
      try {
        const created = await api.conversations.create({
          title: question.slice(0, 60),
          document_ids: selectedDocIds,
        });
        targetConvId = created.id;
        setActiveConvId(created.id);
        void qc.invalidateQueries({ queryKey: ['conversations'] });
      } catch (err) {
        setStreamError(err instanceof ApiError ? err.message : 'Could not start conversation.');
        return;
      }
    }

    setIsStreaming(true);
    setActiveStage('analyze');
    try {
      await streamConversationMessage(
        targetConvId,
        {
          content: question,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
        },
        (evt) => {
          if (evt.event === 'stage') {
            setActiveStage(evt.data.stage);
          } else if (evt.event === 'quota_exhausted') {
            setQuotaBanner({
              message: evt.data.message || 'Gemini free-tier quota is exhausted.',
              retryAfter: evt.data.retry_after_seconds,
            });
          } else if (evt.event === 'error') {
            setStreamError(evt.data.message);
          }
        },
      );
      await qc.invalidateQueries({ queryKey: ['conversation', targetConvId] });
      void qc.invalidateQueries({ queryKey: ['conversations'] });
      void qc.invalidateQueries({ queryKey: ['usage'] });
    } catch (err) {
      setStreamError(err instanceof ApiError ? err.message : 'Failed to stream answer.');
    } finally {
      setIsStreaming(false);
      setActiveStage(null);
    }
  };

  const viewerDoc = readyDocs.find((d) => d.id === viewerDocId) ?? null;
  const messages: MessageDTO[] = activeConvQuery.data?.messages ?? [];

  const leftPanel = (
    <aside className="flex h-full flex-col overflow-hidden bg-[var(--surface)]">
      {/* Papers selection */}
      <div className="flex items-center justify-between border-b border-[var(--border)] px-3 py-2.5">
        <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-[var(--fg-muted)]">
          <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
          Papers ({selectedDocIds.length})
        </span>
      </div>
      <div className="max-h-52 overflow-y-auto border-b border-[var(--border)] p-2">
        {readyDocs.length === 0 ? (
          <p className="px-2 py-4 text-xs text-[var(--fg-muted)]">
            No ready papers yet. Upload one in Library.
          </p>
        ) : (
          <div className="space-y-1">
            {readyDocs.map((doc) => {
              const checked = selectedDocIds.includes(doc.id);
              return (
                <div
                  key={doc.id}
                  className={cn(
                    'flex items-start gap-2 rounded-lg px-2 py-1.5 text-xs transition-colors',
                    checked ? 'bg-[var(--accent-soft)]' : 'hover:bg-[var(--surface-muted)]',
                  )}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleDoc(doc)}
                    aria-label={`Select ${doc.title || doc.filename}`}
                    className="mt-0.5 accent-[var(--accent)]"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      setViewerDocId(doc.id);
                      setViewerPage(1);
                      setViewerBoxes([]);
                      setViewerSnippet(null);
                      if (isMobile) setMobileTab('pdf');
                    }}
                    className="min-w-0 flex-1 cursor-pointer text-left"
                  >
                    <p className="truncate font-medium text-[var(--fg)]">
                      {doc.title || doc.filename}
                    </p>
                    <p className="text-[11px] text-[var(--fg-muted)]">{doc.page_count} pp.</p>
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Conversations */}
      <div className="flex items-center justify-between border-b border-[var(--border)] px-3 py-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-[var(--fg-muted)]">
          Conversations
        </span>
        <Button
          variant="ghost"
          size="icon"
          className="h-7 w-7"
          aria-label="New conversation"
          onClick={() => createConvMutation.mutate()}
        >
          <MessageSquarePlus className="h-4 w-4" />
        </Button>
      </div>
      <div className="flex-1 overflow-y-auto p-2">
        {(convsQuery.data?.items ?? []).length === 0 ? (
          <p className="px-2 py-4 text-xs text-[var(--fg-muted)]">
            Ask a question to start a conversation.
          </p>
        ) : (
          <div className="space-y-1">
            {convsQuery.data!.items.map((conv) => {
              const active = conv.id === activeConvId;
              return (
                <div
                  key={conv.id}
                  className={cn(
                    'group flex items-center gap-1 rounded-lg px-2 py-1.5 text-xs',
                    active
                      ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                      : 'text-[var(--fg)] hover:bg-[var(--surface-muted)]',
                  )}
                >
                  <button
                    type="button"
                    onClick={() => {
                      setActiveConvId(conv.id);
                      setQuotaBanner(null);
                      if (isMobile) setMobileTab('chat');
                    }}
                    className="min-w-0 flex-1 cursor-pointer truncate text-left font-medium"
                  >
                    {conv.title}
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete conversation ${conv.title}`}
                    onClick={() => deleteConvMutation.mutate(conv.id)}
                    className="cursor-pointer opacity-60 hover:text-red-600 hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </aside>
  );

  const chatPanel = (
    <section className="flex h-full min-w-0 flex-col bg-[var(--bg)]">
      <div className="flex-1 space-y-4 overflow-y-auto px-4 py-5">
        {quotaBanner && (
          <div
            role="status"
            className="flex items-start gap-2.5 rounded-xl border border-[var(--unsupported-border)] bg-[var(--unsupported-bg)] p-3.5 text-sm text-[var(--unsupported-fg)]"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <div>
              <p className="font-medium">{quotaBanner.message}</p>
              {quotaBanner.retryAfter && (
                <p className="mt-0.5 text-xs opacity-90">
                  Retrieved passages are shown below. Suggested retry in ~{quotaBanner.retryAfter}s.
                </p>
              )}
            </div>
          </div>
        )}

        {messages.length === 0 && !isStreaming ? (
          <EmptyState
            icon={<FileText className="h-6 w-6" />}
            title="Ask about your papers"
            description="Select one or more ready papers and ask a question. Every claim is checked against its cited passage."
            className="my-12"
          />
        ) : (
          messages.map((msg) => {
            if (msg.role === 'user') {
              return (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-[var(--surface-muted)] px-4 py-2.5 text-sm text-[var(--fg)]">
                    {msg.content}
                  </div>
                </div>
              );
            }

            const evidenceByNum = new Map<number, EvidenceDTO>();
            msg.evidence.forEach((ev) => evidenceByNum.set(ev.citation_num, ev));

            return (
              <article
                key={msg.id}
                className="space-y-3 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4"
              >
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  {msg.question_type && (
                    <Badge className="capitalize">{msg.question_type}</Badge>
                  )}
                  {typeof msg.confidence === 'number' && (
                    <Badge>Confidence {Math.round(msg.confidence * 100)}%</Badge>
                  )}
                  {msg.revised && <Badge>Revised once</Badge>}
                  {msg.quota_exhausted && (
                    <Badge className="border-[var(--unsupported-border)] bg-[var(--unsupported-bg)] text-[var(--unsupported-fg)]">
                      Quota exhausted
                    </Badge>
                  )}
                </div>

                <SafeMarkdown content={msg.content} />

                {/* Verified claims & clickable citation chips */}
                {msg.claims.length > 0 && (
                  <div className="space-y-2 border-t border-[var(--border)] pt-3">
                    <p className="text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-muted)]">
                      Claim verification
                    </p>
                    <ul className="space-y-2">
                      {msg.claims.map((claim) => (
                        <li
                          key={claim.id}
                          className="rounded-lg border border-[var(--border)] bg-[var(--bg)] p-2.5 text-xs"
                        >
                          <div className="flex flex-wrap items-start justify-between gap-2">
                            <p className="flex-1 leading-relaxed text-[var(--fg)]">{claim.text}</p>
                            <ClaimBadge label={claim.label} score={claim.score} />
                          </div>
                          {claim.citations.length > 0 && (
                            <div className="mt-2 flex flex-wrap gap-1.5">
                              {claim.citations.map((cit) => {
                                const ev = evidenceByNum.get(cit.citation_num);
                                return (
                                  <button
                                    key={`${claim.id}-${cit.citation_num}`}
                                    type="button"
                                    onClick={() =>
                                      openCitation(ev, cit.page, cit.bboxes, cit.snippet)
                                    }
                                    className="cursor-pointer rounded-md border border-[var(--accent)]/30 bg-[var(--accent-soft)] px-2 py-0.5 text-[11px] font-medium text-[var(--accent)] transition-colors hover:border-[var(--accent)]"
                                  >
                                    [{cit.citation_num}] p.{cit.page}
                                    {ev?.section ? ` · ${ev.section.slice(0, 24)}` : ''}
                                  </button>
                                );
                              })}
                            </div>
                          )}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Retrieved passages shown prominently on quota exhaustion */}
                {msg.quota_exhausted && msg.evidence.length > 0 && (
                  <div className="space-y-2 border-t border-[var(--border)] pt-3">
                    <p className="text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-muted)]">
                      Retrieved passages
                    </p>
                    {msg.evidence.map((ev) => (
                      <button
                        key={ev.chunk_id}
                        type="button"
                        onClick={() => openCitation(ev, ev.page, ev.bboxes, ev.snippet)}
                        className="block w-full cursor-pointer rounded-lg border border-[var(--border)] bg-[var(--bg)] p-2.5 text-left text-xs hover:border-[var(--accent)]"
                      >
                        <span className="font-semibold text-[var(--accent)]">
                          [{ev.citation_num}] {ev.document_title} · p.{ev.page}
                        </span>
                        <p className="mt-1 line-clamp-3 text-[var(--fg-muted)]">{ev.snippet}</p>
                      </button>
                    ))}
                  </div>
                )}
              </article>
            );
          })
        )}

        {/* Live pipeline stage indicator */}
        {isStreaming && (
          <div
            role="status"
            aria-live="polite"
            className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4"
          >
            <div className="flex items-center gap-2 text-xs font-medium text-[var(--fg-muted)]">
              <Spinner className="h-3.5 w-3.5" />
              <span>Running verification pipeline…</span>
            </div>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {PIPELINE_STAGES.map((stage) => {
                const isCurrent = activeStage === stage.id;
                const currentIdx = PIPELINE_STAGES.findIndex((s) => s.id === activeStage);
                const stageIdx = PIPELINE_STAGES.findIndex((s) => s.id === stage.id);
                const isDone = currentIdx > stageIdx;
                return (
                  <span
                    key={stage.id}
                    className={cn(
                      'rounded-full border px-2.5 py-0.5 text-[11px] font-medium',
                      isCurrent
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                        : isDone
                          ? 'border-[var(--supported-border)] bg-[var(--supported-bg)] text-[var(--supported-fg)]'
                          : 'border-[var(--border)] text-[var(--fg-muted)] opacity-60',
                    )}
                  >
                    {stage.label}
                  </span>
                );
              })}
            </div>
          </div>
        )}

        {streamError && <ErrorBanner message={streamError} />}
        <div ref={chatEndRef} />
      </div>

      {/* Composer */}
      <form
        onSubmit={handleAsk}
        className="shrink-0 border-t border-[var(--border)] bg-[var(--surface)] p-3"
      >
        <div className="flex items-end gap-2">
          <Textarea
            rows={2}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                void handleAsk(e);
              }
            }}
            placeholder="Ask a question about the selected papers…"
            aria-label="Ask a question"
            className="resize-none"
          />
          <Button type="submit" size="icon" className="h-10 w-10 shrink-0" disabled={isStreaming || !draft.trim()} aria-label="Send question">
            <Send className="h-4 w-4" />
          </Button>
        </div>
      </form>
    </section>
  );

  const pdfPanel = (
    <div className="h-full min-w-0">
      <PdfViewerPanel
        fileUrl={viewerDoc ? api.documents.fileUrl(viewerDoc.id) : null}
        title={viewerDoc ? viewerDoc.title || viewerDoc.filename : null}
        targetPage={viewerPage}
        highlightBoxes={viewerBoxes}
        highlightSnippet={viewerSnippet}
      />
    </div>
  );

  if (isMobile) {
    return (
      <div className="flex h-full flex-col">
        <div
          role="tablist"
          aria-label="Workspace panels"
          className="flex shrink-0 border-b border-[var(--border)] bg-[var(--surface)]"
        >
          {(['library', 'chat', 'pdf'] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              role="tab"
              aria-selected={mobileTab === tab}
              onClick={() => setMobileTab(tab)}
              className={cn(
                'flex-1 cursor-pointer border-b-2 py-2.5 text-xs font-medium capitalize',
                mobileTab === tab
                  ? 'border-[var(--accent)] text-[var(--accent)]'
                  : 'border-transparent text-[var(--fg-muted)]',
              )}
            >
              {tab === 'pdf' ? 'PDF' : tab}
            </button>
          ))}
        </div>
        <div className="min-h-0 flex-1">
          {mobileTab === 'library' && leftPanel}
          {mobileTab === 'chat' && chatPanel}
          {mobileTab === 'pdf' && pdfPanel}
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full w-full overflow-hidden">
      <div style={{ width: leftWidth }} className="h-full shrink-0 border-r border-[var(--border)]">
        {leftPanel}
      </div>

      {/* Left resize handle */}
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize papers panel"
        onMouseDown={() => {
          draggingRef.current = 'left';
          document.body.style.cursor = 'col-resize';
        }}
        className="w-1 shrink-0 cursor-col-resize bg-transparent transition-colors hover:bg-[var(--accent)]/40"
      />

      <div className="h-full min-w-[280px] flex-1">{chatPanel}</div>

      {/* Right resize handle */}
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize PDF panel"
        onMouseDown={() => {
          draggingRef.current = 'right';
          document.body.style.cursor = 'col-resize';
        }}
        className="w-1 shrink-0 cursor-col-resize bg-transparent transition-colors hover:bg-[var(--accent)]/40"
      />

      <div style={{ width: rightWidth }} className="h-full shrink-0 border-l border-[var(--border)]">
        {pdfPanel}
      </div>
    </div>
  );
}
