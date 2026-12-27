import { useCallback, useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, KeyRound, RefreshCw, Search } from 'lucide-react';
import { ApiClientError, toolselectApi } from '../api/client';
import type { AuditRecord } from '../api/types';
import { JsonInspector } from '../components/JsonInspector';
import { StatusPill, toneForExecutionStatus } from '../components/StatusPill';
import { useAuth } from '../context/AuthContext';

const STATUS_OPTIONS = [
  '',
  'success',
  'dry_run_preview',
  'confirmation_required',
  'permission_denied',
  'validation_failure',
  'confirmation_expired',
  'confirmation_invalid',
  'resource_not_found',
  'resource_conflict',
  'business_rule_violation',
  'abstained',
  'needs_arguments',
];

export function HistoryPage({ onGoToAuth }: { onGoToAuth: () => void }) {
  const { token, isExpired, clearToken } = useAuth();
  const [toolFilter, setToolFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [corrLookup, setCorrLookup] = useState('');
  const [offset, setOffset] = useState(0);
  const limit = 25;

  const [sandboxId, setSandboxId] = useState<string | null>(null);
  const [records, setRecords] = useState<AuditRecord[]>([]);
  const [selected, setSelected] = useState<AuditRecord | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAudit = useCallback(async () => {
    if (!token || isExpired) return;
    setLoading(true);
    setError(null);
    try {
      const resp = corrLookup.trim()
        ? await toolselectApi.getExecutionResultByCorrelation(corrLookup.trim(), token)
        : await toolselectApi.listAudit(
            {
              tool_id: toolFilter.trim() || undefined,
              execution_status: statusFilter || undefined,
              offset,
              limit,
            },
            token,
          );
      setSandboxId(resp.sandbox_id);
      setRecords(resp.records);
      setSelected((prev) =>
        prev && resp.records.some((r) => r.audit_id === prev.audit_id) ? prev : resp.records[0] ?? null,
      );
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 401) {
        clearToken('Session token rejected by the server (HTTP 401).');
      }
      setRecords([]);
      setSelected(null);
      setError(err instanceof Error ? err.message : 'Failed to load audit records.');
    } finally {
      setLoading(false);
    }
  }, [token, isExpired, corrLookup, toolFilter, statusFilter, offset, clearToken]);

  useEffect(() => {
    void loadAudit();
  }, [loadAudit]);

  if (!token || isExpired) {
    return (
      <div className="panel p-8 text-center space-y-3 max-w-lg mx-auto mt-8">
        <KeyRound className="h-7 w-7 text-[#0F4C5C] mx-auto" />
        <h2 className="text-[15px] font-semibold text-[#111827]">Authentication Required</h2>
        <p className="text-[13px] text-[#4B5563]">
          Execution audit logs are strictly scoped to your authenticated actor and sandbox tenant.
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
      <div className="panel p-3.5 flex flex-wrap items-center gap-2.5">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="h-3.5 w-3.5 text-[#9CA3AF] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="search"
            value={corrLookup}
            onChange={(e) => {
              setCorrLookup(e.target.value);
              setOffset(0);
            }}
            placeholder="Lookup by correlation ID..."
            aria-label="Lookup by correlation ID"
            className="w-full rounded-md border border-[#CBD2DC] bg-white pl-8 pr-3 py-1.5 text-[12px] font-mono text-[#111827]"
          />
        </div>
        <input
          type="text"
          value={toolFilter}
          onChange={(e) => {
            setToolFilter(e.target.value);
            setOffset(0);
          }}
          placeholder="Filter tool_id"
          aria-label="Filter by tool_id"
          className="w-44 rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] font-mono text-[#111827]"
        />
        <select
          aria-label="Filter by execution status"
          value={statusFilter}
          onChange={(e) => {
            setStatusFilter(e.target.value);
            setOffset(0);
          }}
          className="rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] text-[#111827]"
        >
          {STATUS_OPTIONS.map((s) => (
            <option key={s || 'all'} value={s}>
              {s || 'All statuses'}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={() => void loadAudit()}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-md border border-[#CBD2DC] bg-white px-3 py-1.5 text-[12px] font-medium text-[#111827] hover:bg-[#F3F4F6] cursor-pointer"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {sandboxId && (
        <div className="flex items-center justify-between text-[11.5px] text-[#6B7280] px-1">
          <span>
            Showing redacted audit records for tenant <code className="font-mono">{sandboxId}</code>
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={offset === 0}
              onClick={() => setOffset((o) => Math.max(0, o - limit))}
              className="rounded border border-[#E2E6EC] bg-white p-1 disabled:opacity-40 cursor-pointer"
              aria-label="Previous page"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <span className="mono-num">offset {offset}</span>
            <button
              type="button"
              disabled={records.length < limit}
              onClick={() => setOffset((o) => o + limit)}
              className="rounded border border-[#E2E6EC] bg-white p-1 disabled:opacity-40 cursor-pointer"
              aria-label="Next page"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {error && (
        <div className="rounded-md border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 text-[12.5px] text-[#991B1B]">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <div className="xl:col-span-8 panel overflow-hidden">
          <div className="overflow-x-auto">
            {loading ? (
              <div className="p-8 text-center text-[12.5px] text-[#6B7280]">Loading audit log…</div>
            ) : records.length === 0 ? (
              <div className="p-8 text-center text-[12.5px] text-[#6B7280]">
                No audit records match the current filters. Execute a tool or dry run from the
                Workbench to generate entries.
              </div>
            ) : (
              <table className="w-full text-left border-collapse text-[12px]">
                <thead>
                  <tr className="border-b border-[#E2E6EC] bg-[#F9FAFB] text-[10.5px] font-semibold uppercase tracking-wide text-[#6B7280]">
                    <th className="px-3.5 py-2.5">Status</th>
                    <th className="px-3 py-2.5">Tool</th>
                    <th className="px-3 py-2.5">Actor</th>
                    <th className="px-3 py-2.5">Auth</th>
                    <th className="px-3 py-2.5">Confirm</th>
                    <th className="px-3 py-2.5 text-right">Latency</th>
                    <th className="px-3.5 py-2.5">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E6EC]">
                  {records.map((r) => {
                    const active = selected?.audit_id === r.audit_id;
                    return (
                      <tr
                        key={r.audit_id}
                        onClick={() => setSelected(r)}
                        className={`cursor-pointer transition-colors ${
                          active ? 'bg-[#EBF4F6]' : 'hover:bg-[#F9FAFB]'
                        }`}
                      >
                        <td className="px-3.5 py-2 whitespace-nowrap">
                          <StatusPill tone={toneForExecutionStatus(r.execution_status)}>
                            {r.execution_status}
                          </StatusPill>
                        </td>
                        <td className="px-3 py-2 font-mono text-[11.5px] text-[#111827] whitespace-nowrap">
                          {r.tool_id ?? '—'}
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px] text-[#4B5563] whitespace-nowrap">
                          {r.actor_id}
                        </td>
                        <td className="px-3 py-2 text-[11px] text-[#4B5563] whitespace-nowrap">
                          {r.permission_decision}
                        </td>
                        <td className="px-3 py-2 text-[11px] text-[#4B5563] whitespace-nowrap">
                          {r.confirmation_status}
                        </td>
                        <td className="px-3 py-2 text-right mono-num text-[11px] text-[#4B5563] whitespace-nowrap">
                          {r.duration_ms.toFixed(1)} ms
                        </td>
                        <td className="px-3.5 py-2 font-mono text-[10.5px] text-[#6B7280] whitespace-nowrap">
                          {r.created_at.slice(0, 19).replace('T', ' ')}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        </div>

        <div className="xl:col-span-4 space-y-3">
          {selected ? (
            <>
              <div className="panel p-4 space-y-2.5 text-[12px]">
                <div className="flex items-center justify-between">
                  <h3 className="font-semibold text-[#111827]">Audit Record Detail</h3>
                  <StatusPill tone={toneForExecutionStatus(selected.execution_status)}>
                    {selected.execution_status}
                  </StatusPill>
                </div>
                <dl className="space-y-1.5 text-[11.5px]">
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#6B7280]">Correlation ID</dt>
                    <dd className="font-mono text-[#111827] truncate">{selected.correlation_id}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#6B7280]">Dry run</dt>
                    <dd className="font-mono text-[#111827]">{String(selected.dry_run)}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#6B7280]">Idempotent replay</dt>
                    <dd className="font-mono text-[#111827]">{String(selected.idempotent_replay)}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#6B7280]">Affected count</dt>
                    <dd className="mono-num text-[#111827]">{selected.affected_count}</dd>
                  </div>
                  {selected.error_code && (
                    <div className="flex justify-between gap-2">
                      <dt className="text-[#6B7280]">Error code</dt>
                      <dd className="font-mono text-[#991B1B]">{selected.error_code}</dd>
                    </div>
                  )}
                </dl>
                <div className="border-t border-[#E2E6EC] pt-2">
                  <div className="text-[10.5px] font-semibold uppercase tracking-wide text-[#6B7280] mb-1">
                    Redacted Arguments
                  </div>
                  <pre className="rounded border border-[#E2E6EC] bg-[#F9FAFB] p-2 font-mono text-[11px] overflow-auto max-h-48">
                    {JSON.stringify(selected.redacted_arguments, null, 2)}
                  </pre>
                </div>
              </div>
              <JsonInspector title="Full Audit Record JSON" data={selected} />
            </>
          ) : (
            <div className="panel p-6 text-center text-[12px] text-[#6B7280]">
              Select an audit entry to inspect details.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
