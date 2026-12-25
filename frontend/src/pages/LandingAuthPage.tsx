import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { CheckCircle2, FileText, Moon, Sun } from 'lucide-react';
import { ApiError } from '@/api/client';
import { useAuth } from '@/features/auth/AuthContext';
import { useTheme } from '@/hooks/useTheme';
import { Button } from '@/components/ui/Button';
import { Card, Input } from '@/components/ui/Controls';
import { ClaimBadge } from '@/components/ClaimBadge';
import { ErrorBanner } from '@/components/States';

export function LandingAuthPage() {
  const { login, register } = useAuth();
  const { theme, toggle } = useTheme();
  const navigate = useNavigate();

  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [inviteCode, setInviteCode] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (mode === 'register' && password.length < 10) {
      setError('Password must be at least 10 characters long.');
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      if (mode === 'login') {
        await login(email, password);
      } else {
        await register(email, password, inviteCode);
      }
      navigate('/library');
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Authentication failed. Please try again.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-[var(--bg)] text-[var(--fg)]">
      <header className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6">
        <div className="flex items-center gap-2.5">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[var(--accent)] text-sm font-bold text-[var(--accent-fg)]">
            R
          </span>
          <span className="font-serif-paper text-xl font-semibold">ResearchPilot</span>
        </div>
        <Button
          variant="ghost"
          size="icon"
          onClick={toggle}
          aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
        >
          {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </Button>
      </header>

      <main className="mx-auto grid max-w-6xl grid-cols-1 items-start gap-12 px-4 py-10 sm:px-6 lg:grid-cols-12 lg:py-16">
        {/* Left: Calm editorial explanation + product preview */}
        <section className="lg:col-span-7">
          <p className="text-xs font-medium tracking-wider text-[var(--accent)] uppercase">
            Evidence-first paper reading
          </p>
          <h1 className="font-serif-paper mt-3 text-4xl leading-tight font-semibold tracking-tight sm:text-5xl">
            Ask questions across research papers. Verify every claim.
          </h1>
          <p className="mt-4 max-w-xl text-base leading-relaxed text-[var(--fg-muted)]">
            Upload text-based PDFs, query one or several at once with hybrid retrieval, and check
            every sentence against its cited passage using local NLI verification. Click any
            citation to jump straight to the highlighted spot in the PDF.
          </p>

          {/* Static preview card */}
          <Card className="mt-8 overflow-hidden p-5">
            <div className="flex items-center justify-between border-b border-[var(--border)] pb-3">
              <div className="flex items-center gap-2 text-xs text-[var(--fg-muted)]">
                <FileText className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" />
                <span className="font-serif-paper text-sm font-medium text-[var(--fg)]">
                  Hybrid Retrieval for Scientific QA.pdf
                </span>
              </div>
              <span className="rounded-full bg-[var(--supported-bg)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--supported-fg)]">
                Confidence 100%
              </span>
            </div>

            <div className="mt-4 space-y-3 text-sm">
              <div className="rounded-lg bg-[var(--surface-muted)] px-3.5 py-2.5 text-[var(--fg)]">
                How does Reciprocal Rank Fusion compare with dense-only search?
              </div>

              <div className="space-y-2 rounded-lg border border-[var(--border)] p-3.5">
                <p className="leading-relaxed">
                  Combining dense vectors and BM25 sparse scores with RRF (k = 60) raised Recall@5
                  from 0.71 to 0.89 on the evaluated benchmark table.
                </p>
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <ClaimBadge label="supported" score={0.93} />
                  <span className="inline-flex items-center gap-1 rounded-md border border-[var(--border)] bg-[var(--accent-soft)] px-2 py-0.5 text-xs font-medium text-[var(--accent)]">
                    [1] p. 4 · Table 1
                  </span>
                </div>
              </div>
            </div>

            <div className="mt-4 flex flex-wrap gap-4 border-t border-[var(--border)] pt-3 text-xs text-[var(--fg-muted)]">
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-[var(--accent)]" aria-hidden="true" />
                Click-to-source highlights
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-[var(--accent)]" aria-hidden="true" />
                Per-user isolated library
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-[var(--accent)]" aria-hidden="true" />
                Local NLI claim checks
              </span>
            </div>
          </Card>
        </section>

        {/* Right: Auth card */}
        <section className="lg:col-span-5">
          <Card className="p-6 sm:p-7">
            <div className="flex gap-1 rounded-lg bg-[var(--surface-muted)] p-1" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={mode === 'login'}
                onClick={() => {
                  setMode('login');
                  setError(null);
                }}
                className={`flex-1 cursor-pointer rounded-md py-1.5 text-sm font-medium transition-colors ${
                  mode === 'login'
                    ? 'bg-[var(--surface)] text-[var(--fg)] shadow-xs'
                    : 'text-[var(--fg-muted)] hover:text-[var(--fg)]'
                }`}
              >
                Sign in
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === 'register'}
                onClick={() => {
                  setMode('register');
                  setError(null);
                }}
                className={`flex-1 cursor-pointer rounded-md py-1.5 text-sm font-medium transition-colors ${
                  mode === 'register'
                    ? 'bg-[var(--surface)] text-[var(--fg)] shadow-xs'
                    : 'text-[var(--fg-muted)] hover:text-[var(--fg)]'
                }`}
              >
                Create account
              </button>
            </div>

            <form onSubmit={onSubmit} className="mt-5 space-y-4">
              <div>
                <label htmlFor="auth-email" className="mb-1.5 block text-sm font-medium">
                  Email
                </label>
                <Input
                  id="auth-email"
                  type="email"
                  autoComplete="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="you@university.edu"
                />
              </div>

              <div>
                <label htmlFor="auth-password" className="mb-1.5 block text-sm font-medium">
                  Password
                </label>
                <Input
                  id="auth-password"
                  type="password"
                  autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                  required
                  minLength={mode === 'register' ? 10 : 1}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={mode === 'register' ? 'At least 10 characters' : 'Your password'}
                />
                {mode === 'register' && (
                  <p className="mt-1 text-xs text-[var(--fg-muted)]">
                    Use at least 10 characters.
                  </p>
                )}
              </div>

              {mode === 'register' && (
                <div>
                  <label htmlFor="auth-invite" className="mb-1.5 block text-sm font-medium">
                    Invite code
                  </label>
                  <Input
                    id="auth-invite"
                    type="text"
                    required
                    value={inviteCode}
                    onChange={(e) => setInviteCode(e.target.value)}
                    placeholder="rp_..."
                  />
                  <p className="mt-1 text-xs text-[var(--fg-muted)]">
                    Registration requires an invite code because a single free-tier Gemini quota is
                    shared across users.
                  </p>
                </div>
              )}

              {error && <ErrorBanner message={error} />}

              <Button type="submit" className="w-full" size="lg" disabled={submitting}>
                {submitting
                  ? 'Please wait…'
                  : mode === 'login'
                    ? 'Sign in'
                    : 'Create account'}
              </Button>
            </form>
          </Card>
        </section>
      </main>
    </div>
  );
}
