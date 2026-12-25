import { expect, test } from '@playwright/test';

const DOC_ID = '11111111-1111-1111-1111-111111111111';
const CONV_ID = '22222222-2222-2222-2222-222222222222';
const MSG_ID = '33333333-3333-3333-3333-333333333333';

const MOCK_DOC = {
  id: DOC_ID,
  filename: 'hybrid_retrieval.pdf',
  sha256: 'a'.repeat(64),
  title: 'Hybrid Retrieval for Scientific QA',
  page_count: 8,
  file_size: 420_000,
  status: 'ready',
  progress: 100,
  error: null,
  created_at: '2026-12-25T10:00:00Z',
  updated_at: '2026-12-25T10:01:00Z',
  deduplicated: false,
};

const MOCK_EVIDENCE = [
  {
    citation_num: 1,
    chunk_id: '44444444-4444-4444-4444-444444444444',
    document_id: DOC_ID,
    document_title: 'Hybrid Retrieval for Scientific QA',
    type: 'text',
    page: 4,
    section: 'Experiments',
    snippet: 'RRF (k=60) improved Recall@5 from 0.71 to 0.89 over dense-only search.',
    bboxes: [{ page: 4, x0: 72, y0: 120, x1: 500, y1: 180, page_width: 595, page_height: 842 }],
    score: 0.94,
  },
];

const MOCK_ANSWER_MSG = {
  id: MSG_ID,
  role: 'assistant',
  content: 'RRF (k = 60) raised Recall@5 from 0.71 to 0.89 [1].',
  question_type: 'general',
  confidence: 1.0,
  revised: false,
  quota_exhausted: false,
  evidence: MOCK_EVIDENCE,
  latency_ms: 420,
  created_at: '2026-12-25T10:05:00Z',
  claims: [
    {
      id: '55555555-5555-5555-5555-555555555555',
      claim_index: 0,
      text: 'RRF (k = 60) raised Recall@5 from 0.71 to 0.89.',
      label: 'supported',
      score: 0.93,
      citations: [
        {
          citation_num: 1,
          chunk_id: MOCK_EVIDENCE[0].chunk_id,
          page: 4,
          snippet: MOCK_EVIDENCE[0].snippet,
          bboxes: MOCK_EVIDENCE[0].bboxes,
        },
      ],
    },
  ],
};

test('end-to-end flow: register -> library -> workspace SSE -> cite -> inspector -> usage -> delete', async ({
  page,
}) => {
  let authed = false;
  let docs = [MOCK_DOC];
  let messages: unknown[] = [];

  await page.route('**/api/v1/**', async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname;
    const method = req.method();

    if (path === '/api/v1/auth/me') {
      if (!authed) {
        return route.fulfill({
          status: 401,
          contentType: 'application/json',
          body: JSON.stringify({ error: { code: 'not_authenticated', message: 'Login required' } }),
        });
      }
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          id: '99999999-9999-9999-9999-999999999999',
          email: 'researcher@example.com',
          role: 'user',
          created_at: '2026-12-25T09:00:00Z',
        }),
      });
    }

    if (path === '/api/v1/auth/register' && method === 'POST') {
      authed = true;
      return route.fulfill({
        status: 201,
        contentType: 'application/json',
        body: JSON.stringify({
          user: {
            id: '99999999-9999-9999-9999-999999999999',
            email: 'researcher@example.com',
            role: 'user',
            created_at: '2026-12-25T09:00:00Z',
          },
          csrf_token: 'mock-csrf-token',
        }),
      });
    }

    if (path === '/api/v1/documents' && method === 'GET') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ items: docs, total: docs.length }),
      });
    }

    if (path === `/api/v1/documents/${DOC_ID}` && method === 'DELETE') {
      docs = [];
      return route.fulfill({ status: 204 });
    }

    if (path === `/api/v1/documents/${DOC_ID}/file`) {
      return route.fulfill({
        status: 200,
        contentType: 'application/pdf',
        body: Buffer.from('%PDF-1.4\n%%EOF'),
      });
    }

    if (path === '/api/v1/conversations' && method === 'POST') {
      return route.fulfill({
        status: 201,
        contentType: 'application/json',
        body: JSON.stringify({
          id: CONV_ID,
          title: 'How did RRF perform?',
          document_ids: [DOC_ID],
          created_at: '2026-12-25T10:02:00Z',
          updated_at: '2026-12-25T10:02:00Z',
        }),
      });
    }

    if (path === '/api/v1/conversations' && method === 'GET') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          items: [
            {
              id: CONV_ID,
              title: 'RRF Recall Analysis',
              document_ids: [DOC_ID],
              created_at: '2026-12-25T10:02:00Z',
              updated_at: '2026-12-25T10:02:00Z',
            },
          ],
          total: 1,
        }),
      });
    }

    if (path === `/api/v1/conversations/${CONV_ID}` && method === 'GET') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          id: CONV_ID,
          title: 'RRF Recall Analysis',
          document_ids: [DOC_ID],
          created_at: '2026-12-25T10:02:00Z',
          updated_at: '2026-12-25T10:02:00Z',
          messages,
        }),
      });
    }

    if (path === `/api/v1/conversations/${CONV_ID}/messages` && method === 'POST') {
      messages = [
        {
          id: 'u1',
          role: 'user',
          content: 'How did RRF perform?',
          question_type: null,
          confidence: null,
          revised: false,
          quota_exhausted: false,
          evidence: [],
          latency_ms: null,
          created_at: '2026-12-25T10:04:59Z',
          claims: [],
        },
        MOCK_ANSWER_MSG,
      ];
      const sseBody = [
        'event: stage\ndata: {"stage":"analyze","question_type":"general"}\n\n',
        'event: stage\ndata: {"stage":"retrieve","evidence_count":1}\n\n',
        `event: answer\ndata: ${JSON.stringify(MOCK_ANSWER_MSG)}\n\n`,
        `event: done\ndata: {"message_id":"${MSG_ID}","gemini_calls":1,"revised":false}\n\n`,
      ].join('');
      return route.fulfill({
        status: 200,
        contentType: 'text/event-stream',
        body: sseBody,
      });
    }

    if (path === '/api/v1/search' && method === 'POST') {
      const hit = {
        ...MOCK_EVIDENCE[0],
        parent_id: null,
        parent_text: MOCK_EVIDENCE[0].snippet,
        dense_rank: 1,
        sparse_rank: 1,
      };
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          query: 'RRF',
          dense: [hit],
          sparse: [hit],
          fused: [hit],
          reranked: [hit],
        }),
      });
    }

    if (path === '/api/v1/usage' && method === 'GET') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          date_utc: '2026-12-25',
          questions_used: 1,
          questions_limit: 10,
          questions_remaining: 9,
          uploads_used: 1,
          uploads_limit: 5,
          uploads_remaining: 4,
          models: [
            {
              model: 'gemini-3.8-flash',
              rpm_used: 1,
              rpm_limit: 5,
              rpd_used: 1,
              rpd_limit: 20,
              user_calls_today: 1,
              user_tokens_today: 120,
            },
          ],
        }),
      });
    }

    return route.fulfill({ status: 404, body: '{}' });
  });

  // 1. Register with invite code
  await page.goto('/');
  await page.getByRole('tab', { name: /Create account/i }).click();
  await page.getByLabel(/Email/i).fill('researcher@example.com');
  await page.getByLabel(/Password/i).fill('StrongPassword123!');
  await page.getByLabel(/Invite code/i).fill('rp_demo_invite');
  await page.getByRole('button', { name: /Create account/i }).click();

  // 2. Library page shows privacy notice and paper
  await expect(page.getByRole('heading', { name: 'Library' })).toBeVisible();
  await expect(page.getByText(/free-tier Gemini API key/i)).toBeVisible();
  await expect(page.getByText('Hybrid Retrieval for Scientific QA')).toBeVisible();

  // 3. Open Workspace, ask question, verify claim badge & citation chip
  await page.getByRole('button', { name: 'Ask' }).click();
  await expect(page).toHaveURL(/\/workspace/);
  await page.getByLabel('Ask a question').fill('How did RRF perform?');
  await page.getByRole('button', { name: 'Send question' }).click();
  await expect(page.getByText('Supported')).toBeVisible();
  await page.getByRole('button', { name: /\[1\] p\.4/i }).click();
  await expect(page.getByText('4 /')).toBeVisible();

  // 4. Retrieval Inspector shows all 4 stage columns
  await page.getByRole('link', { name: 'Inspector' }).click();
  await page.getByLabel('Search query').fill('RRF');
  await page.getByRole('button', { name: /Run search/i }).click();
  await expect(page.getByRole('heading', { name: 'Dense' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Sparse (keyword)' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Fused (RRF k=60)' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Reranked' })).toBeVisible();

  // 5. Usage page shows remaining limits
  await page.getByRole('link', { name: 'Usage' }).click();
  await expect(page.getByText('gemini-3.8-flash')).toBeVisible();
  await expect(page.getByText('9', { exact: true })).toBeVisible();

  // 6. Delete paper with confirmation dialog
  await page.getByRole('link', { name: 'Library' }).click();
  await page.getByRole('button', { name: /Delete hybrid_retrieval\.pdf/i }).click();
  await page.getByRole('button', { name: /Delete permanently/i }).click();
  await expect(page.getByText('Your library is empty')).toBeVisible();
});

test('quota exhaustion shows retrieved passages and retry hint', async ({ page }) => {
  await page.route('**/api/v1/**', async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname;
    const method = req.method();

    if (path === '/api/v1/auth/me') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          id: '99999999-9999-9999-9999-999999999999',
          email: 'researcher@example.com',
          role: 'user',
          created_at: '2026-12-25T09:00:00Z',
        }),
      });
    }
    if (path === '/api/v1/documents') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ items: [MOCK_DOC], total: 1 }),
      });
    }
    if (path === `/api/v1/documents/${DOC_ID}/file`) {
      return route.fulfill({
        status: 200,
        contentType: 'application/pdf',
        body: Buffer.from('%PDF-1.4\n%%EOF'),
      });
    }
    if (path === '/api/v1/conversations' && method === 'POST') {
      return route.fulfill({
        status: 201,
        contentType: 'application/json',
        body: JSON.stringify({
          id: CONV_ID,
          title: 'How did RRF perform?',
          document_ids: [DOC_ID],
          created_at: '2026-12-25T10:02:00Z',
          updated_at: '2026-12-25T10:02:00Z',
        }),
      });
    }

    if (path === '/api/v1/conversations' && method === 'GET') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          items: [
            {
              id: CONV_ID,
              title: 'Quota check',
              document_ids: [DOC_ID],
              created_at: '2026-12-25T10:02:00Z',
              updated_at: '2026-12-25T10:02:00Z',
            },
          ],
          total: 1,
        }),
      });
    }
    if (path === `/api/v1/conversations/${CONV_ID}` && method === 'GET') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          id: CONV_ID,
          title: 'Quota check',
          document_ids: [DOC_ID],
          created_at: '2026-12-25T10:02:00Z',
          updated_at: '2026-12-25T10:02:00Z',
          messages: [
            {
              ...MOCK_ANSWER_MSG,
              content: 'Gemini free-tier day quota for gemini-3.8-flash is exhausted.',
              confidence: null,
              quota_exhausted: true,
              claims: [],
            },
          ],
        }),
      });
    }
    return route.fulfill({ status: 404, body: '{}' });
  });

  await page.goto('/workspace');
  await expect(page.getByText('Quota exhausted')).toBeVisible();
  await expect(page.getByText('Retrieved passages')).toBeVisible();
  await expect(page.getByText(/RRF \(k=60\) improved Recall@5/i)).toBeVisible();
});
