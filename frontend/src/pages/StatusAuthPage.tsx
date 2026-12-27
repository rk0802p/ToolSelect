import { useState } from 'react';
import { CheckCircle2, KeyRound, LogOut, PlugZap, RefreshCw, Shield, XCircle } from 'lucide-react';
import { getApiBaseUrl } from '../api/client';
import { StatusPill } from '../components/StatusPill';
import { useAuth } from '../context/AuthContext';
import { useBackend } from '../context/BackendContext';

export function StatusAuthPage() {
  const { readiness, meta, loading, error, online, refresh } = useBackend();
  const { token, claims, isExpired, sessionNotice, setToken, clearToken } = useAuth();
  const [tokenInput, setTokenInput] = useState('');

  const handleSignIn = (e: React.FormEvent) => {
    e.preventDefault();
    if (!tokenInput.trim()) return;
    setToken(tokenInput);
    setTokenInput('');
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
      {/* Left: Auth session */}
      <section className="lg:col-span-5 panel p-4 space-y-4">
        <div className="flex items-center gap-2">
          <KeyRound className="h-4 w-4 text-[#0F4C5C]" />
          <h2 className="text-[14px] font-semibold text-[#111827]">Authentication Session</h2>
        </div>

        <p className="text-[12px] text-[#4B5563] leading-relaxed">
          Provide a server-issued bearer token (<code className="font-mono">ts1.*</code> HMAC token
          or registered static token) to unlock authenticated sandbox execution, entity inspection,
          and audit history. Tokens are kept strictly in browser{' '}
          <code className="font-mono">sessionStorage</code> and never embedded in the frontend
          bundle. The backend enforces all roles and permissions.
        </p>

        {sessionNotice && (
          <div className="rounded-md border border-[#FDE68A] bg-[#FFFBEB] px-3 py-2 text-[12px] text-[#92400E]">
            {sessionNotice}
          </div>
        )}

        {token ? (
          <div className="panel-subtle p-3.5 space-y-2.5 text-[12px]">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-[#111827]">Active Bearer Token</span>
              <StatusPill tone={isExpired ? 'danger' : 'ok'}>
                {isExpired ? 'Expired' : 'Present (server-verified on call)'}
              </StatusPill>
            </div>
            {claims && !claims.isStatic ? (
              <dl className="space-y-1 text-[11.5px] font-mono text-[#374151]">
                <div className="flex justify-between gap-2">
                  <dt className="text-[#6B7280] font-sans">Actor hint (unverified):</dt>
                  <dd>{claims.sub ?? '—'}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#6B7280] font-sans">Role hint:</dt>
                  <dd>{claims.role ?? '—'}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#6B7280] font-sans">Sandbox hint:</dt>
                  <dd>{claims.sandbox_id ?? '—'}</dd>
                </div>
                {claims.exp && (
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#6B7280] font-sans">Expires:</dt>
                    <dd>{new Date(claims.exp * 1000).toLocaleString()}</dd>
                  </div>
                )}
              </dl>
            ) : (
              <p className="text-[11.5px] text-[#6B7280]">
                Opaque static bearer token stored for this tab session.
              </p>
            )}
            <button
              type="button"
              onClick={() => clearToken('Signed out. Session token cleared from browser storage.')}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#FECACA] bg-[#FEF2F2] px-3 py-1.5 text-[12px] font-medium text-[#991B1B] hover:bg-[#FEE2E2] cursor-pointer"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign out &amp; clear token
            </button>
          </div>
        ) : (
          <form onSubmit={handleSignIn} className="space-y-2.5">
            <label htmlFor="bearer-token-input" className="block text-[11.5px] font-medium text-[#374151]">
              Bearer Token
            </label>
            <input
              id="bearer-token-input"
              type="password"
              value={tokenInput}
              onChange={(e) => setTokenInput(e.target.value)}
              placeholder="Paste ts1... or static bearer token"
              autoComplete="off"
              className="w-full rounded-md border border-[#CBD2DC] bg-white px-3 py-1.5 text-[12.5px] font-mono text-[#111827]"
            />
            <button
              type="submit"
              disabled={!tokenInput.trim()}
              className="w-full rounded-md bg-[#0F4C5C] px-3.5 py-2 text-[12.5px] font-semibold text-white hover:bg-[#0B3A46] disabled:opacity-50 cursor-pointer"
            >
              Save Token for Session
            </button>
          </form>
        )}

        <div className="border-t border-[#E2E6EC] pt-3 text-[11.5px] text-[#6B7280] flex items-start gap-2">
          <Shield className="h-3.5 w-3.5 shrink-0 mt-0.5 text-[#0F4C5C]" />
          <span>
            Inference (<code className="font-mono">/inference/*</code>) and Catalog (
            <code className="font-mono">/catalog/*</code>) endpoints work without authentication and
            never mutate sandbox state.
          </span>
        </div>
      </section>

      {/* Right: Backend health & metadata */}
      <section className="lg:col-span-7 space-y-4">
        <div className="panel p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-[14px] font-semibold text-[#111827]">Service Health &amp; Readiness</h2>
            <button
              type="button"
              onClick={() => void refresh()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1 text-[11.5px] font-medium text-[#111827] hover:bg-[#F3F4F6] cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              Refresh
            </button>
          </div>

          <div className="text-[12px] text-[#4B5563]">
            Backend target:{' '}
            <code className="font-mono bg-[#F3F4F6] px-1.5 py-0.5 rounded text-[#111827]">
              {getApiBaseUrl() || '(Vite dev proxy → http://127.0.0.1:8000)'}
            </code>
          </div>

          {error && (
            <div className="rounded-md border border-[#FECACA] bg-[#FEF2F2] px-3 py-2 text-[12px] text-[#991B1B]">
              {error}
            </div>
          )}

          {readiness && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {Object.entries(readiness.components).map(([name, comp]) => {
                const ok = comp.status === 'loaded' || comp.status === 'skipped';
                return (
                  <div
                    key={name}
                    className="panel-subtle px-3 py-2 flex items-center justify-between gap-2 text-[12px]"
                  >
                    <div className="flex items-center gap-1.5 min-w-0">
                      {ok ? (
                        <CheckCircle2 className="h-3.5 w-3.5 text-[#0F766E] shrink-0" />
                      ) : (
                        <XCircle className="h-3.5 w-3.5 text-[#B91C1C] shrink-0" />
                      )}
                      <span className="font-mono text-[11.5px] text-[#111827] truncate">{name}</span>
                    </div>
                    <StatusPill tone={comp.status === 'loaded' ? 'ok' : comp.status === 'skipped' ? 'neutral' : 'danger'}>
                      {comp.status}
                    </StatusPill>
                  </div>
                );
              })}
            </div>
          )}

          {!online && !loading && (
            <p className="text-[12px] text-[#6B7280]">
              Backend service is currently offline or unreachable.
            </p>
          )}
        </div>

        {meta && (
          <div className="panel p-4 space-y-3">
            <h2 className="text-[14px] font-semibold text-[#111827]">Active Runtime Metadata</h2>
            <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-2 text-[12px]">
              <div>
                <dt className="text-[#6B7280] text-[11px]">Active Model</dt>
                <dd className="font-mono font-medium text-[#111827]">{meta.active_model_version ?? '—'}</dd>
              </div>
              <div>
                <dt className="text-[#6B7280] text-[11px]">Policy Version</dt>
                <dd className="font-mono font-medium text-[#111827]">{meta.active_policy_version ?? '—'}</dd>
              </div>
              <div>
                <dt className="text-[#6B7280] text-[11px]">Inference Runtime</dt>
                <dd className="font-mono font-medium text-[#111827]">{meta.active_runtime}</dd>
              </div>
              <div>
                <dt className="text-[#6B7280] text-[11px]">OOD Feature Mode</dt>
                <dd className="font-mono font-medium text-[#111827]">{meta.ood_mode ?? '—'}</dd>
              </div>
              <div>
                <dt className="text-[#6B7280] text-[11px]">Extraction Method</dt>
                <dd className="font-mono font-medium text-[#111827]">{meta.extraction_method}</dd>
              </div>
              <div>
                <dt className="text-[#6B7280] text-[11px]">Embeddings Loaded</dt>
                <dd className="font-mono font-medium text-[#111827]">
                  {meta.embeddings_loaded ? 'true' : 'false (pruned)'}
                </dd>
              </div>
              <div>
                <dt className="text-[#6B7280] text-[11px]">Sandbox Schema Version</dt>
                <dd className="font-mono font-medium text-[#111827]">v{meta.sandbox_schema_version ?? '—'}</dd>
              </div>
              <div>
                <dt className="text-[#6B7280] text-[11px]">Startup Time</dt>
                <dd className="mono-num font-medium text-[#111827]">
                  {meta.startup_ms !== null ? `${meta.startup_ms.toFixed(1)} ms` : '—'}
                </dd>
              </div>
            </dl>
            <div className="border-t border-[#E2E6EC] pt-2.5 text-[11.5px]">
              <span className="text-[#6B7280]">Supported RBAC roles ({meta.supported_roles.length}):</span>{' '}
              <span className="font-mono text-[#374151]">{meta.supported_roles.join(', ')}</span>
            </div>
          </div>
        )}

        {meta?.mcp_integration && (
          <div className="panel p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <PlugZap className="h-4 w-4 text-[#0F4C5C]" />
                <h2 className="text-[14px] font-semibold text-[#111827]">
                  MCP Integration (Optional)
                </h2>
              </div>
              <StatusPill tone={meta.mcp_integration.sdk_installed ? 'ok' : 'neutral'}>
                {meta.mcp_integration.sdk_installed ? 'SDK Installed' : 'Not Installed'}
              </StatusPill>
            </div>
            <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-2 text-[12px]">
              <div>
                <dt className="text-[#6B7280] text-[11px]">Supported Transport</dt>
                <dd className="font-mono font-medium text-[#111827]">
                  {meta.mcp_integration.transport} (local on-demand)
                </dd>
              </div>
              <div>
                <dt className="text-[#6B7280] text-[11px]">Remote Listener</dt>
                <dd className="font-mono font-medium text-[#111827]">
                  {meta.mcp_integration.remote_listener_active ? 'active' : 'disabled'}
                </dd>
              </div>
              <div>
                <dt className="text-[#6B7280] text-[11px]">Catalog Tools Discoverable</dt>
                <dd className="mono-num font-medium text-[#111827]">
                  {meta.mcp_integration.discoverable_catalog_tools} (v
                  {meta.mcp_integration.catalog_version ?? '—'})
                </dd>
              </div>
              <div>
                <dt className="text-[#6B7280] text-[11px]">Admin Tools Exposed</dt>
                <dd className="font-mono font-medium text-[#111827]">
                  {meta.mcp_integration.admin_tools_exposed ? 'true' : 'false (least privilege)'}
                </dd>
              </div>
            </dl>
            <p className="text-[11.5px] text-[#4B5563] leading-relaxed">
              {meta.mcp_integration.connection_note}
            </p>
            <div className="panel-subtle p-2.5 text-[11px] font-mono text-[#374151] overflow-x-auto">
              <div className="text-[#6B7280] font-sans mb-1">
                Example MCP client config (no embedded credentials):
              </div>
              <pre>{`{
  "mcpServers": {
    "toolselect": {
      "command": "uv",
      "args": ["run", "--extra", "mcp", "toolselect", "mcp-serve"]
    }
  }
}`}</pre>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
