import { readCookie } from '@/lib/utils';

export const CSRF_COOKIE = 'rp_csrf';
export const CSRF_HEADER = 'X-CSRF-Token';

let memoryCsrfToken: string | null = null;

export function setCsrfToken(token: string | null): void {
  memoryCsrfToken = token;
}

export function getCsrfToken(): string | null {
  return readCookie(CSRF_COOKIE) ?? memoryCsrfToken;
}

export class ApiError extends Error {
  code: string;
  status: number;
  requestId?: string;

  constructor(code: string, message: string, status: number, requestId?: string) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
    this.status = status;
    this.requestId = requestId;
  }
}

export interface ApiErrorEnvelope {
  error?: {
    code?: string;
    message?: string;
    request_id?: string;
    details?: {
      issues?: Array<{ loc?: string; msg?: string; type?: string }>;
    };
  };
}

export interface UserDTO {
  id: string;
  email: string;
  role: string;
  created_at: string;
}

export interface AuthDTO {
  user: UserDTO;
  csrf_token: string;
}

export interface DocumentDTO {
  id: string;
  filename: string;
  sha256: string;
  title: string | null;
  page_count: number;
  file_size: number;
  status: 'queued' | 'parsing' | 'describing' | 'embedding' | 'ready' | 'failed' | string;
  progress: number;
  error: string | null;
  created_at: string;
  updated_at: string;
  deduplicated?: boolean;
}

export interface DocumentListDTO {
  items: DocumentDTO[];
  total: number;
}

export interface BBox {
  page: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  page_width?: number;
  page_height?: number;
}

export interface EvidenceDTO {
  citation_num: number;
  chunk_id: string;
  document_id: string;
  document_title: string;
  type: string;
  page: number;
  section: string | null;
  snippet: string;
  bboxes: BBox[];
  score: number;
}

export interface CitationDTO {
  citation_num: number;
  chunk_id: string | null;
  page: number;
  snippet: string;
  bboxes: BBox[];
}

export interface ClaimDTO {
  id: string;
  claim_index: number;
  text: string;
  label: string;
  score: number | null;
  citations: CitationDTO[];
}

export interface MessageDTO {
  id: string;
  role: 'user' | 'assistant' | string;
  content: string;
  question_type: string | null;
  confidence: number | null;
  revised: boolean;
  quota_exhausted: boolean;
  evidence: EvidenceDTO[];
  latency_ms: number | null;
  created_at: string;
  claims: ClaimDTO[];
}

export interface ConversationSummaryDTO {
  id: string;
  title: string;
  document_ids: string[];
  created_at: string;
  updated_at: string;
}

export interface ConversationDetailDTO extends ConversationSummaryDTO {
  messages: MessageDTO[];
}

export interface ConversationListDTO {
  items: ConversationSummaryDTO[];
  total: number;
}

export interface SearchHitDTO {
  chunk_id: string;
  parent_id: string | null;
  document_id: string;
  document_title: string;
  type: string;
  page: number;
  section: string | null;
  snippet: string;
  parent_text: string;
  bboxes: BBox[];
  score: number;
  dense_rank: number | null;
  sparse_rank: number | null;
}

export interface SearchResponseDTO {
  query: string;
  dense: SearchHitDTO[];
  sparse: SearchHitDTO[];
  fused: SearchHitDTO[];
  reranked: SearchHitDTO[];
}

export interface ModelQuotaDTO {
  model: string;
  rpm_used: number;
  rpm_limit: number;
  rpd_used: number;
  rpd_limit: number;
  user_calls_today: number;
  user_tokens_today: number;
}

export interface UsageDTO {
  date_utc: string;
  questions_used: number;
  questions_limit: number;
  questions_remaining: number;
  uploads_used: number;
  uploads_limit: number;
  uploads_remaining: number;
  models: ModelQuotaDTO[];
}

async function parseError(resp: Response): Promise<ApiError> {
  try {
    const body = (await resp.json()) as ApiErrorEnvelope;
    let message = body.error?.message ?? `Request failed (${resp.status})`;
    const issues = body.error?.details?.issues;
    if (body.error?.code === 'validation_error' && Array.isArray(issues) && issues.length > 0) {
      const details = issues
        .map((i) => {
          const field = (i.loc ?? '').replace(/^body\./, '');
          return field ? `${field}: ${i.msg ?? 'invalid'}` : (i.msg ?? 'Invalid value');
        })
        .join(' · ');
      message = details || message;
    }
    return new ApiError(
      body.error?.code ?? `http_${resp.status}`,
      message,
      resp.status,
      body.error?.request_id,
    );
  } catch {
    return new ApiError(`http_${resp.status}`, `Request failed (${resp.status})`, resp.status);
  }
}

export async function apiFetch<T>(
  path: string,
  init: RequestInit = {},
  options: { skipRefresh?: boolean } = {},
): Promise<T> {
  const method = (init.method ?? 'GET').toUpperCase();
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  if (['POST', 'PUT', 'PATCH', 'DELETE'].includes(method)) {
    const csrf = getCsrfToken();
    if (csrf) headers.set(CSRF_HEADER, csrf);
  }

  const resp = await fetch(`/api/v1${path}`, {
    ...init,
    method,
    headers,
    credentials: 'include',
  });

  if (resp.status === 401 && !options.skipRefresh && !path.startsWith('/auth/')) {
    const refreshed = await tryRefreshSession();
    if (refreshed) {
      return apiFetch<T>(path, init, { skipRefresh: true });
    }
  }

  if (!resp.ok) {
    throw await parseError(resp);
  }
  if (resp.status === 204) {
    return undefined as T;
  }
  return (await resp.json()) as T;
}

async function tryRefreshSession(): Promise<boolean> {
  try {
    const csrf = getCsrfToken();
    const headers = new Headers();
    if (csrf) headers.set(CSRF_HEADER, csrf);
    const resp = await fetch('/api/v1/auth/refresh', {
      method: 'POST',
      headers,
      credentials: 'include',
    });
    if (!resp.ok) return false;
    const data = (await resp.json()) as AuthDTO;
    setCsrfToken(data.csrf_token);
    return true;
  } catch {
    return false;
  }
}

export const api = {
  auth: {
    me: () => apiFetch<UserDTO>('/auth/me', {}, { skipRefresh: true }),
    register: (payload: { email: string; password: string; invite_code: string }) =>
      apiFetch<AuthDTO>(
        '/auth/register',
        { method: 'POST', body: JSON.stringify(payload) },
        { skipRefresh: true },
      ),
    login: (payload: { email: string; password: string }) =>
      apiFetch<AuthDTO>(
        '/auth/login',
        { method: 'POST', body: JSON.stringify(payload) },
        { skipRefresh: true },
      ),
    logout: () => apiFetch<{ status: string }>('/auth/logout', { method: 'POST' }),
  },
  documents: {
    list: (q?: string) =>
      apiFetch<DocumentListDTO>(q ? `/documents?q=${encodeURIComponent(q)}` : '/documents'),
    get: (id: string) => apiFetch<DocumentDTO>(`/documents/${id}`),
    upload: (file: File) => {
      const form = new FormData();
      form.append('file', file);
      return apiFetch<DocumentDTO>('/documents', { method: 'POST', body: form });
    },
    delete: (id: string) => apiFetch<void>(`/documents/${id}`, { method: 'DELETE' }),
    fileUrl: (id: string) => `/api/v1/documents/${id}/file`,
  },
  conversations: {
    list: () => apiFetch<ConversationListDTO>('/conversations'),
    get: (id: string) => apiFetch<ConversationDetailDTO>(`/conversations/${id}`),
    create: (payload: { title: string; document_ids: string[] }) =>
      apiFetch<ConversationSummaryDTO>('/conversations', {
        method: 'POST',
        body: JSON.stringify(payload),
      }),
    delete: (id: string) => apiFetch<void>(`/conversations/${id}`, { method: 'DELETE' }),
  },
  search: (payload: {
    query: string;
    document_ids: string[];
    preferred_type?: 'text' | 'table' | 'figure' | null;
    comparison?: boolean;
    top_k?: number;
  }) => apiFetch<SearchResponseDTO>('/search', { method: 'POST', body: JSON.stringify(payload) }),
  usage: () => apiFetch<UsageDTO>('/usage'),
};

export type SSEEvent =
  | { event: 'stage'; data: { stage: string; [key: string]: unknown } }
  | { event: 'answer'; data: MessageDTO }
  | {
      event: 'quota_exhausted';
      data: { message: string | null; retry_after_seconds: number | null; answer: MessageDTO };
    }
  | { event: 'done'; data: { message_id: string | null; gemini_calls: number; revised: boolean } }
  | { event: 'error'; data: { code: string; message: string } };

/** Parse an SSE stream from POST /conversations/{id}/messages. */
export async function streamConversationMessage(
  conversationId: string,
  payload: { content: string; document_ids?: string[] },
  onEvent: (evt: SSEEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const headers = new Headers({ 'Content-Type': 'application/json' });
  const csrf = getCsrfToken();
  if (csrf) headers.set(CSRF_HEADER, csrf);

  const resp = await fetch(`/api/v1/conversations/${conversationId}/messages`, {
    method: 'POST',
    headers,
    credentials: 'include',
    body: JSON.stringify(payload),
    signal,
  });

  if (!resp.ok) {
    throw await parseError(resp);
  }
  if (!resp.body) {
    throw new ApiError('stream_unavailable', 'Streaming response unavailable.', 500);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIndex = buffer.indexOf('\n\n');
    while (sepIndex !== -1) {
      const rawBlock = buffer.slice(0, sepIndex).trim();
      buffer = buffer.slice(sepIndex + 2);
      sepIndex = buffer.indexOf('\n\n');

      if (!rawBlock) continue;
      let eventName = '';
      let dataStr = '';
      for (const line of rawBlock.split(/\r?\n/)) {
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataStr += line.slice(5).trim();
        }
      }
      if (!eventName || !dataStr) continue;
      try {
        const parsed = JSON.parse(dataStr);
        onEvent({ event: eventName, data: parsed } as SSEEvent);
      } catch {
        // Ignore malformed SSE chunk
      }
    }
  }
}
