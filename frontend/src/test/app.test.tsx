import { describe, expect, it, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { ClaimBadge } from '@/components/ClaimBadge';
import { SafeMarkdown } from '@/components/SafeMarkdown';
import { LandingAuthPage } from '@/pages/LandingAuthPage';
import { LibraryPage } from '@/pages/LibraryPage';
import { AuthProvider } from '@/features/auth/AuthContext';

vi.mock('@/api/client', async () => {
  const actual = await vi.importActual<typeof import('@/api/client')>('@/api/client');
  return {
    ...actual,
    api: {
      ...actual.api,
      auth: {
        ...actual.api.auth,
        me: vi.fn().mockRejectedValue(new Error('unauth')),
      },
      documents: {
        ...actual.api.documents,
        list: vi.fn().mockResolvedValue({ items: [], total: 0 }),
      },
    },
  };
});

describe('ClaimBadge', () => {
  it('renders accessible text labels and scores for all four claim states', () => {
    const { rerender } = render(<ClaimBadge label="supported" score={0.92} />);
    expect(screen.getByText('Supported')).toBeInTheDocument();
    expect(screen.getByText('92%')).toBeInTheDocument();

    rerender(<ClaimBadge label="unsupported" score={0.31} />);
    expect(screen.getByText('Unsupported')).toBeInTheDocument();

    rerender(<ClaimBadge label="contradicted" score={0.84} />);
    expect(screen.getByText('Contradicted')).toBeInTheDocument();

    rerender(<ClaimBadge label="uncited" score={null} />);
    expect(screen.getByText('Uncited')).toBeInTheDocument();
  });
});

describe('SafeMarkdown', () => {
  it('sanitizes script tags, inline event handlers, and blocks javascript: URLs', () => {
    const { container } = render(
      <SafeMarkdown
        content={
          'Hello **world** <script>alert(1)</script> <img src="x" onerror="alert(2)" /> [bad](javascript:alert(1))'
        }
      />,
    );
    expect(container.querySelector('script')).toBeNull();
    expect(container.querySelector('img')).toBeNull();
    const link = container.querySelector('a');
    expect(link?.getAttribute('href') ?? '').toBe('');
    expect(screen.getByText('world')).toBeInTheDocument();
  });
});

describe('LandingAuthPage', () => {
  it('switches to invite-code registration mode', async () => {
    render(
      <MemoryRouter>
        <AuthProvider>
          <LandingAuthPage />
        </AuthProvider>
      </MemoryRouter>,
    );
    expect(
      screen.getByRole('heading', { name: /Ask questions across research papers/i }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole('tab', { name: /Create account/i }));
    expect(await screen.findByLabelText(/Invite code/i)).toBeInTheDocument();
  });
});

describe('LibraryPage', () => {
  it('displays the required Google free-tier privacy notice and empty state', async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter>
          <LibraryPage />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    expect(screen.getByText(/free-tier Gemini API key/i)).toBeInTheDocument();
    expect(await screen.findByText(/Your library is empty/i)).toBeInTheDocument();
  });
});
