import { Navigate, Route, Routes } from 'react-router-dom';
import type { ReactNode } from 'react';
import { useAuth } from '@/features/auth/AuthContext';
import { AppShell } from '@/components/AppShell';
import { ErrorBoundary } from '@/components/ErrorBoundary';
import { Spinner } from '@/components/States';
import { LandingAuthPage } from '@/pages/LandingAuthPage';
import { LibraryPage } from '@/pages/LibraryPage';
import { WorkspacePage } from '@/pages/WorkspacePage';
import { InspectorPage } from '@/pages/InspectorPage';
import { UsagePage } from '@/pages/UsagePage';

function RequireAuth({ children, fullBleed = false }: { children: ReactNode; fullBleed?: boolean }) {
  const { user, loading } = useAuth();
  if (loading) {
    return (
      <div className="flex h-screen items-center justify-center bg-[var(--bg)] text-sm text-[var(--fg-muted)]">
        <Spinner className="mr-2" /> Loading ResearchPilot…
      </div>
    );
  }
  if (!user) return <Navigate to="/" replace />;
  return (
    <AppShell fullBleed={fullBleed}>
      <ErrorBoundary>{children}</ErrorBoundary>
    </AppShell>
  );
}

export function App() {
  const { user, loading } = useAuth();

  return (
    <Routes>
      <Route
        path="/"
        element={
          loading ? (
            <div className="flex h-screen items-center justify-center bg-[var(--bg)] text-sm text-[var(--fg-muted)]">
              <Spinner className="mr-2" /> Loading…
            </div>
          ) : user ? (
            <Navigate to="/library" replace />
          ) : (
            <LandingAuthPage />
          )
        }
      />
      <Route
        path="/library"
        element={
          <RequireAuth>
            <LibraryPage />
          </RequireAuth>
        }
      />
      <Route
        path="/workspace"
        element={
          <RequireAuth fullBleed>
            <WorkspacePage />
          </RequireAuth>
        }
      />
      <Route
        path="/inspector"
        element={
          <RequireAuth>
            <InspectorPage />
          </RequireAuth>
        }
      />
      <Route
        path="/usage"
        element={
          <RequireAuth>
            <UsagePage />
          </RequireAuth>
        }
      />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
