import { Link, NavLink, useNavigate } from 'react-router-dom';
import {
  BookOpen,
  Gauge,
  LogOut,
  MessageSquareText,
  Moon,
  Search,
  Sun,
} from 'lucide-react';
import type { ReactNode } from 'react';
import { useAuth } from '@/features/auth/AuthContext';
import { useTheme } from '@/hooks/useTheme';
import { Button } from '@/components/ui/Button';
import { cn } from '@/lib/utils';

const NAV_ITEMS = [
  { to: '/library', label: 'Library', icon: BookOpen },
  { to: '/workspace', label: 'Workspace', icon: MessageSquareText },
  { to: '/inspector', label: 'Inspector', icon: Search },
  { to: '/usage', label: 'Usage', icon: Gauge },
];

export function AppShell({
  children,
  fullBleed = false,
}: {
  children: ReactNode;
  fullBleed?: boolean;
}) {
  const { user, logout } = useAuth();
  const { theme, toggle } = useTheme();
  const navigate = useNavigate();

  const handleLogout = async () => {
    await logout();
    navigate('/');
  };

  return (
    <div className="flex h-full min-h-screen flex-col bg-[var(--bg)] text-[var(--fg)]">
      <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--surface)]/95 px-4 backdrop-blur">
        <div className="flex items-center gap-6">
          <Link to="/library" className="flex items-center gap-2 font-semibold tracking-tight">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-[var(--accent)] text-xs font-bold text-[var(--accent-fg)]">
              R
            </span>
            <span className="font-serif-paper text-lg">ResearchPilot</span>
          </Link>

          <nav aria-label="Primary" className="hidden items-center gap-1 sm:flex">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  cn(
                    'flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors',
                    isActive
                      ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                      : 'text-[var(--fg-muted)] hover:bg-[var(--surface-muted)] hover:text-[var(--fg)]',
                  )
                }
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>
        </div>

        <div className="flex items-center gap-2">
          <span className="hidden max-w-[180px] truncate text-xs text-[var(--fg-muted)] md:inline">
            {user?.email}
          </span>
          <Button
            variant="ghost"
            size="icon"
            onClick={toggle}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
          >
            {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>
          <Button variant="outline" size="sm" onClick={handleLogout}>
            <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">Sign out</span>
          </Button>
        </div>
      </header>

      {/* Mobile bottom nav */}
      <nav
        aria-label="Mobile navigation"
        className="flex shrink-0 items-center justify-around border-b border-[var(--border)] bg-[var(--surface)] px-2 py-1 sm:hidden"
      >
        {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              cn(
                'flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium',
                isActive ? 'bg-[var(--accent-soft)] text-[var(--accent)]' : 'text-[var(--fg-muted)]',
              )
            }
          >
            <Icon className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>

      <main className={cn('flex-1', fullBleed ? 'min-h-0 overflow-hidden' : 'overflow-y-auto')}>
        {fullBleed ? (
          children
        ) : (
          <div className="mx-auto w-full max-w-6xl px-4 py-8 sm:px-6">{children}</div>
        )}
      </main>
    </div>
  );
}
