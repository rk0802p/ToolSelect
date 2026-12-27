import { useCallback, useEffect, useMemo, useState } from 'react';
import { AlertTriangle, KeyRound, RefreshCw, RotateCcw, Search } from 'lucide-react';
import { ApiClientError, toolselectApi } from '../api/client';
import { StatusPill } from '../components/StatusPill';
import { useAuth } from '../context/AuthContext';
import { useBackend } from '../context/BackendContext';

const ENTITY_GROUPS: Array<{ domain: string; types: string[] }> = [
  { domain: 'Commerce', types: ['orders', 'inventory', 'refunds', 'customers'] },
  { domain: 'Finance', types: ['invoices', 'payments', 'disputes'] },
  { domain: 'Communication', types: ['messages', 'drafts', 'notifications'] },
  { domain: 'Documents', types: ['documents'] },
  { domain: 'Projects', types: ['projects', 'tasks'] },
  { domain: 'Support', types: ['tickets'] },
  { domain: 'Tenancy', types: ['actors', 'sandboxes'] },
];

export function SandboxPage({ onGoToAuth }: { onGoToAuth: () => void }) {
  const { token, claims, isExpired, clearToken } = useAuth();
  const { meta } = useBackend();

  const [entityType, setEntityType] = useState('orders');
  const [limit, setLimit] = useState(25);
  const [filterText, setFilterText] = useState('');
  const [sandboxId, setSandboxId] = useState<string | null>(null);
  const [rows, setRows] = useState<Array<Record<string, unknown>>>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [showResetModal, setShowResetModal] = useState(false);
  const [resetConfirmText, setResetConfirmText] = useState('');
  const [resetStatus, setResetStatus] = useState<string | null>(null);

  const fetchEntities = useCallback(async () => {
    if (!token || isExpired) return;
    setLoading(true);
    setError(null);
    try {
      const resp = await toolselectApi.listSandboxEntities({ entity_type: entityType, limit }, token);
      setSandboxId(resp.sandbox_id);
      setRows(resp.entities.items);
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 401) {
        clearToken('Session token rejected by the server (HTTP 401).');
      }
      setRows([]);
      setError(err instanceof Error ? err.message : 'Failed to load sandbox entities.');
    } finally {
      setLoading(false);
    }
  }, [entityType, limit, token, isExpired, clearToken]);

  useEffect(() => {
    void fetchEntities();
  }, [fetchEntities]);

  const columns = useMemo(() => {
    if (rows.length === 0) return [];
    return Object.keys(rows[0]);
  }, [rows]);

  const filteredRows = useMemo(() => {
    const q = filterText.trim().toLowerCase();
    if (!q) return rows;
    return rows.filter((r) => JSON.stringify(r).toLowerCase().includes(q));
  }, [rows, filterText]);

  const canReset = Boolean(meta?.admin_endpoints_enabled && claims?.role === 'admin');

  const handleReset = async () => {
    if (!token || resetConfirmText !== 'RESET') return;
    setResetStatus(null);
    try {
      const resp = await toolselectApi.resetSandbox({ confirm_reset: true, seed: true }, token);
      setResetStatus(`Reset complete (schema v${resp.schema_version}, integrity OK: ${resp.integrity_ok}).`);
      setShowResetModal(false);
      setResetConfirmText('');
      await fetchEntities();
    } catch (err) {
      setResetStatus(err instanceof Error ? err.message : 'Reset failed.');
    }
  };

  if (!token || isExpired) {
    return (
      <div className="panel p-8 text-center space-y-3 max-w-lg mx-auto mt-8">
        <KeyRound className="h-7 w-7 text-[#0F4C5C] mx-auto" />
        <h2 className="text-[15px] font-semibold text-[#111827]">Authentication Required</h2>
        <p className="text-[13px] text-[#4B5563]">
          Sandbox entities are tenant-isolated and protected by server-side bearer authentication.
          Sign in with a valid token to inspect synthetic business records.
        </p>
        <button
          type="button"
          onClick={onGoToAuth}
          className="inline-flex items-center gap-1.5 rounded-md bg-[#0F4C5C] px-4 py-2 text-[12.5px] font-semibold text-white hover:bg-[#0B3A46] cursor-pointer"
        >
          Go to System &amp; Auth
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <StatusPill tone="brand">Synthetic SQLite Data</StatusPill>
          {sandboxId && (
            <span className="font-mono text-[12px] text-[#4B5563]">tenant: {sandboxId}</span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void fetchEntities()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-md border border-[#CBD2DC] bg-white px-3 py-1.5 text-[12px] font-medium text-[#111827] hover:bg-[#F3F4F6] cursor-pointer"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          {canReset && (
            <button
              type="button"
              onClick={() => setShowResetModal(true)}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#FECACA] bg-[#FEF2F2] px-3 py-1.5 text-[12px] font-medium text-[#991B1B] hover:bg-[#FEE2E2] cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Sandbox
            </button>
          )}
        </div>
      </div>

      {resetStatus && (
        <div className="rounded-md border border-[#A7F3D0] bg-[#ECFDF5] px-3.5 py-2 text-[12px] text-[#065F46]">
          {resetStatus}
        </div>
      )}

      {/* Entity selector tabs grouped by domain */}
      <div className="panel p-3.5 space-y-2.5">
        <div className="flex flex-wrap gap-x-4 gap-y-2">
          {ENTITY_GROUPS.map((group) => (
            <div key={group.domain} className="flex items-center gap-1.5 flex-wrap">
              <span className="text-[10.5px] font-semibold uppercase tracking-wide text-[#6B7280]">
                {group.domain}:
              </span>
              {group.types.map((t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setEntityType(t)}
                  className={`rounded px-2 py-0.5 text-[11.5px] font-mono cursor-pointer transition-colors ${
                    entityType === t
                      ? 'bg-[#0F4C5C] text-white font-semibold'
                      : 'bg-[#F3F4F6] text-[#374151] hover:bg-[#E5E7EB]'
                  }`}
                >
                  {t}
                </button>
              ))}
            </div>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-3 pt-2 border-t border-[#E2E6EC]">
          <div className="relative flex-1 min-w-[200px]">
            <Search className="h-3.5 w-3.5 text-[#9CA3AF] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="search"
              value={filterText}
              onChange={(e) => setFilterText(e.target.value)}
              placeholder={`Search loaded ${entityType} rows...`}
              aria-label="Filter sandbox entities"
              className="w-full rounded-md border border-[#CBD2DC] bg-white pl-8 pr-3 py-1.5 text-[12px] text-[#111827]"
            />
          </div>
          <select
            aria-label="Row limit"
            value={limit}
            onChange={(e) => setLimit(Number(e.target.value))}
            className="rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] text-[#111827]"
          >
            {[10, 25, 50, 100].map((n) => (
              <option key={n} value={n}>
                Limit {n}
              </option>
            ))}
          </select>
          <span className="mono-num text-[11.5px] text-[#6B7280]">{filteredRows.length} rows</span>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 text-[12.5px] text-[#991B1B]">
          {error}
        </div>
      )}

      {/* Data table */}
      <div className="panel overflow-hidden">
        <div className="overflow-x-auto">
          {loading ? (
            <div className="p-8 text-center text-[12.5px] text-[#6B7280]">Loading {entityType}…</div>
          ) : filteredRows.length === 0 ? (
            <div className="p-8 text-center text-[12.5px] text-[#6B7280]">
              No {entityType} records found in this sandbox.
            </div>
          ) : (
            <table className="w-full text-left border-collapse text-[12px]">
              <thead>
                <tr className="border-b border-[#E2E6EC] bg-[#F9FAFB] text-[10.5px] font-semibold uppercase tracking-wide text-[#6B7280]">
                  {columns.map((col) => (
                    <th key={col} className="px-3.5 py-2.5 whitespace-nowrap">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E6EC]">
                {filteredRows.map((row, idx) => (
                  <tr key={idx} className="hover:bg-[#F9FAFB]">
                    {columns.map((col) => {
                      const val = row[col];
                      const display =
                        val === null || val === undefined
                          ? '—'
                          : typeof val === 'object'
                            ? JSON.stringify(val)
                            : String(val);
                      return (
                        <td
                          key={col}
                          className="px-3.5 py-2 font-mono text-[11.5px] text-[#1F2937] max-w-[260px] truncate"
                          title={display}
                        >
                          {display}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {/* Admin reset confirmation modal */}
      {showResetModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#111827]/40 p-4">
          <div className="panel max-w-md w-full p-5 space-y-3" role="dialog" aria-modal="true">
            <div className="flex items-center gap-2 text-[#991B1B] font-semibold text-[14px]">
              <AlertTriangle className="h-4.5 w-4.5" />
              Confirm Synthetic Sandbox Reset
            </div>
            <p className="text-[12.5px] text-[#4B5563]">
              This drops and re-seeds the local SQLite synthetic sandbox database. Type{' '}
              <code className="font-mono font-semibold text-[#111827]">RESET</code> to proceed.
            </p>
            <input
              type="text"
              value={resetConfirmText}
              onChange={(e) => setResetConfirmText(e.target.value)}
              placeholder="Type RESET"
              className="w-full rounded-md border border-[#CBD2DC] px-3 py-1.5 text-[12.5px] font-mono"
            />
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => {
                  setShowResetModal(false);
                  setResetConfirmText('');
                }}
                className="rounded-md border border-[#CBD2DC] bg-white px-3 py-1.5 text-[12px] font-medium text-[#374151] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={resetConfirmText !== 'RESET'}
                onClick={() => void handleReset()}
                className="rounded-md bg-[#B91C1C] px-3 py-1.5 text-[12px] font-semibold text-white disabled:opacity-40 cursor-pointer"
              >
                Reset &amp; Re-seed
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
