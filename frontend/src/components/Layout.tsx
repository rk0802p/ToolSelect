import { useState } from 'react';
import type { ReactNode } from 'react';
import {
  Activity,
  BarChart3,
  BookOpen,
  Compass,
  Database,
  Gauge,
  History,
  KeyRound,
  Menu,
  RefreshCw,
  ShieldCheck,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useBackend } from '../context/BackendContext';

export type NavRoute =
  | 'workbench'
  | 'catalog'
  | 'evaluation'
  | 'sandbox'
  | 'history'
  | 'operations'
  | 'status';

interface NavItem {
  id: NavRoute;
  label: string;
  description: string;
  icon: typeof Compass;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'workbench', label: 'Workbench', description: 'Route, extract, validate & execute', icon: Compass },
  { id: 'catalog', label: 'Tool Catalog', description: '30 tools & schemas', icon: BookOpen },
  { id: 'evaluation', label: 'Model Evaluation', description: 'Frozen Phase 14–15 metrics', icon: BarChart3 },
  { id: 'sandbox', label: 'Sandbox', description: 'Synthetic domain records', icon: Database },
  { id: 'history', label: 'Execution History', description: 'Tenant audit log', icon: History },
  { id: 'operations', label: 'Operations', description: 'Metrics, drift, feedback & models', icon: Gauge },
  { id: 'status', label: 'System & Auth', description: 'Health, metadata & session', icon: Activity },
];

export function Layout({
  activeRoute,
  onNavigate,
  children,
}: {
  activeRoute: NavRoute;
  onNavigate: (route: NavRoute) => void;
  children: ReactNode;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { online, readiness, meta, loading, refresh } = useBackend();
  const { token, claims, isExpired } = useAuth();

  const handleNav = (route: NavRoute) => {
    onNavigate(route);
    setMobileOpen(false);
  };

  const currentNav = NAV_ITEMS.find((n) => n.id === activeRoute) ?? NAV_ITEMS[0];

  const sidebarContent = (
    <div className="flex h-full flex-col bg-[#FFFFFF] border-r border-[#E2E6EC]">
      <div className="flex h-14 items-center justify-between px-4 border-b border-[#E2E6EC]">
        <button
          type="button"
          onClick={() => handleNav('workbench')}
          className="flex items-center gap-2.5 text-left cursor-pointer"
        >
          <span className="flex h-7 w-7 items-center justify-center rounded-md bg-[#0F4C5C] text-white font-mono text-xs font-semibold tracking-tight">
            TS
          </span>
          <div className="leading-tight">
            <div className="text-[13.5px] font-semibold text-[#111827] tracking-tight">ToolSelect</div>
            <div className="text-[10.5px] text-[#6B7280] font-medium">ML Routing Workbench</div>
          </div>
        </button>
        <button
          type="button"
          onClick={() => setMobileOpen(false)}
          className="lg:hidden rounded p-1 text-[#4B5563] hover:bg-[#F3F4F6]"
          aria-label="Close navigation menu"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-2.5 py-3 space-y-0.5" aria-label="Primary navigation">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeRoute === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => handleNav(item.id)}
              aria-current={active ? 'page' : undefined}
              className={`w-full flex items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-[13px] transition-colors cursor-pointer ${
                active
                  ? 'bg-[#EBF4F6] text-[#0F4C5C] font-semibold'
                  : 'text-[#374151] hover:bg-[#F3F4F6] hover:text-[#111827] font-medium'
              }`}
            >
              <Icon
                className={`h-4 w-4 shrink-0 ${active ? 'text-[#0F4C5C]' : 'text-[#6B7280]'}`}
                strokeWidth={active ? 2.1 : 1.8}
              />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="border-t border-[#E2E6EC] p-3 space-y-2 bg-[#F9FAFB]">
        <div className="flex items-start gap-2 rounded-md border border-[#E2E6EC] bg-white px-2.5 py-2">
          <ShieldCheck className="h-3.5 w-3.5 text-[#0F4C5C] shrink-0 mt-0.5" />
          <div className="text-[11px] leading-snug text-[#4B5563]">
            <div className="font-semibold text-[#111827]">Synthetic Sandbox Only</div>
            <div>Execution is isolated to local SQLite demo data.</div>
          </div>
        </div>
        {meta && (
          <div className="px-1 text-[10.5px] font-mono text-[#6B7280] space-y-0.5">
            <div className="truncate">catalog: {meta.catalog_version ?? '—'} ({meta.tool_count})</div>
            <div className="truncate">runtime: {meta.active_runtime}</div>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="flex h-screen overflow-hidden bg-[#F5F6F8]">
      {/* Desktop sidebar */}
      <aside className="hidden lg:block w-56 shrink-0">{sidebarContent}</aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-[#111827]/30"
            onClick={() => setMobileOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-64 max-w-[85vw] h-full">{sidebarContent}</aside>
        </div>
      )}

      {/* Main content */}
      <div className="flex flex-1 flex-col min-w-0 overflow-hidden">
        <header className="flex h-14 shrink-0 items-center justify-between gap-3 bg-[#FFFFFF] border-b border-[#E2E6EC] px-4 lg:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden rounded-md p-1.5 text-[#374151] hover:bg-[#F3F4F6]"
              aria-label="Open navigation menu"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="min-w-0">
              <h1 className="text-[15px] font-semibold text-[#111827] tracking-tight truncate">
                {currentNav.label}
              </h1>
              <p className="hidden sm:block text-[11.5px] text-[#6B7280] truncate">
                {currentNav.description}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => handleNav('status')}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11.5px] font-medium cursor-pointer transition-colors ${
                token && !isExpired
                  ? 'border-[#C5DFE5] bg-[#EBF4F6] text-[#0F4C5C] hover:bg-[#DCECEF]'
                  : 'border-[#E2E6EC] bg-[#FFFFFF] text-[#4B5563] hover:bg-[#F9FAFB]'
              }`}
              title="Manage authentication session"
            >
              <KeyRound className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">
                {token && !isExpired
                  ? claims?.role
                    ? `${claims.role}`
                    : 'Authenticated'
                  : isExpired
                    ? 'Token expired'
                    : 'Sign in'}
              </span>
            </button>

            <div
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11.5px] font-medium ${
                online && readiness?.ready
                  ? 'border-[#A7F3D0] bg-[#ECFDF5] text-[#065F46]'
                  : loading
                    ? 'border-[#E2E6EC] bg-[#F9FAFB] text-[#4B5563]'
                    : 'border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]'
              }`}
              role="status"
              aria-live="polite"
              aria-label={
                loading
                  ? 'Checking API'
                  : online && readiness?.ready
                    ? 'API Ready'
                    : online
                      ? 'API Degraded'
                      : 'API Offline'
              }
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  online && readiness?.ready
                    ? 'bg-[#0F766E]'
                    : loading
                      ? 'bg-[#9CA3AF]'
                      : 'bg-[#B91C1C]'
                }`}
              />
              <span className="hidden sm:inline">
                {loading
                  ? 'Checking API'
                  : online && readiness?.ready
                    ? 'API Ready'
                    : online
                      ? 'API Degraded'
                      : 'API Offline'}
              </span>
            </div>

            <button
              type="button"
              onClick={() => void refresh()}
              className="rounded-md border border-[#E2E6EC] bg-white p-1.5 text-[#4B5563] hover:bg-[#F3F4F6] hover:text-[#111827] cursor-pointer"
              title="Refresh backend status"
              aria-label="Refresh backend status"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </header>

        <main className="flex-1 overflow-y-auto px-4 py-5 lg:px-6 lg:py-6">
          <div className="mx-auto max-w-[1360px] animate-fade-in">{children}</div>
        </main>
      </div>
    </div>
  );
}
