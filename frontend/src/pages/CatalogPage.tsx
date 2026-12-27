import { useEffect, useMemo, useState } from 'react';
import { ArrowUpRight, Lock, Search } from 'lucide-react';
import { toolselectApi } from '../api/client';
import type { ToolDetail, ToolMetaResponse, ToolSummary } from '../api/types';
import { JsonInspector } from '../components/JsonInspector';
import { StatusPill, toneForRisk } from '../components/StatusPill';
import { useBackend } from '../context/BackendContext';

export function CatalogPage({
  onUseToolInWorkbench,
}: {
  onUseToolInWorkbench: (samplePrompt: string) => void;
}) {
  const { tools, online } = useBackend();
  const [catalogMeta, setCatalogMeta] = useState<ToolMetaResponse | null>(null);
  const [query, setQuery] = useState('');
  const [domainFilter, setDomainFilter] = useState('all');
  const [riskFilter, setRiskFilter] = useState('all');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<ToolDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  useEffect(() => {
    if (!online) return;
    void toolselectApi
      .getCatalogMeta()
      .then(setCatalogMeta)
      .catch(() => setCatalogMeta(null));
  }, [online]);

  const domains = useMemo(
    () => Array.from(new Set(tools.map((t) => t.domain))).sort(),
    [tools],
  );
  const risks = useMemo(
    () => Array.from(new Set(tools.map((t) => t.risk_level))).sort(),
    [tools],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return tools.filter((t: ToolSummary) => {
      if (domainFilter !== 'all' && t.domain !== domainFilter) return false;
      if (riskFilter !== 'all' && t.risk_level !== riskFilter) return false;
      if (q) {
        const hay = `${t.tool_id} ${t.domain} ${t.summary} ${t.required_permissions.join(' ')}`.toLowerCase();
        return hay.includes(q);
      }
      return true;
    });
  }, [tools, query, domainFilter, riskFilter]);

  useEffect(() => {
    if (!selectedId && filtered.length > 0) {
      setSelectedId(filtered[0].tool_id);
    }
  }, [filtered, selectedId]);

  useEffect(() => {
    if (!selectedId || !online) return;
    let cancelled = false;
    setDetailLoading(true);
    setDetailError(null);
    void toolselectApi
      .getToolDetail(selectedId)
      .then((resp) => {
        if (!cancelled) setDetail(resp.tool);
      })
      .catch((err) => {
        if (!cancelled) {
          setDetail(null);
          setDetailError(err instanceof Error ? err.message : 'Failed to load tool schema.');
        }
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId, online]);

  const requiredSet = new Set(detail?.input_schema?.required ?? []);
  const properties = detail?.input_schema?.properties ?? {};
  const anyOf = detail?.input_schema?.any_of ?? detail?.input_schema?.anyOf ?? [];

  return (
    <div className="space-y-4">
      {/* Compact catalog stats */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="panel px-3.5 py-2.5">
          <div className="text-[10.5px] font-medium text-[#6B7280] uppercase tracking-wider">Catalog</div>
          <div className="mono-num text-[17px] font-semibold text-[#111827] mt-0.5">
            {catalogMeta?.catalog_version ?? '—'}
          </div>
        </div>
        <div className="panel px-3.5 py-2.5">
          <div className="text-[10.5px] font-medium text-[#6B7280] uppercase tracking-wider">Registered Tools</div>
          <div className="mono-num text-[17px] font-semibold text-[#111827] mt-0.5">
            {catalogMeta?.tool_count ?? tools.length}
          </div>
        </div>
        <div className="panel px-3.5 py-2.5">
          <div className="text-[10.5px] font-medium text-[#6B7280] uppercase tracking-wider">Domains</div>
          <div className="mono-num text-[17px] font-semibold text-[#111827] mt-0.5">
            {catalogMeta ? Object.keys(catalogMeta.domains).length : domains.length}
          </div>
        </div>
        <div className="panel px-3.5 py-2.5">
          <div className="text-[10.5px] font-medium text-[#6B7280] uppercase tracking-wider">Sandbox Executable</div>
          <div className="mono-num text-[17px] font-semibold text-[#0F766E] mt-0.5">
            {catalogMeta?.executable_count ?? tools.filter((t) => t.executable_in_sandbox).length}
          </div>
        </div>
      </div>

      {/* Filters */}
      <div className="panel p-3.5 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="h-3.5 w-3.5 text-[#9CA3AF] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by tool ID, description, or permission..."
            aria-label="Filter catalog tools"
            className="w-full rounded-md border border-[#CBD2DC] bg-white pl-8 pr-3 py-1.5 text-[12.5px] text-[#111827]"
          />
        </div>
        <select
          aria-label="Filter by domain"
          value={domainFilter}
          onChange={(e) => setDomainFilter(e.target.value)}
          className="rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12.5px] text-[#111827]"
        >
          <option value="all">All domains</option>
          {domains.map((d) => (
            <option key={d} value={d}>
              {d}
            </option>
          ))}
        </select>
        <select
          aria-label="Filter by risk level"
          value={riskFilter}
          onChange={(e) => setRiskFilter(e.target.value)}
          className="rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12.5px] text-[#111827]"
        >
          <option value="all">All risk levels</option>
          {risks.map((r) => (
            <option key={r} value={r}>
              {r}
            </option>
          ))}
        </select>
        <span className="text-[11.5px] text-[#6B7280] mono-num">
          {filtered.length} / {tools.length} tools
        </span>
      </div>

      {/* Master-detail layout */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <div className="lg:col-span-5 panel overflow-hidden">
          <div className="max-h-[640px] overflow-y-auto divide-y divide-[#E2E6EC]">
            {filtered.length === 0 ? (
              <div className="p-6 text-center text-[12.5px] text-[#6B7280]">
                {online ? 'No tools match your filters.' : 'Backend offline — catalog unavailable.'}
              </div>
            ) : (
              filtered.map((t) => {
                const active = selectedId === t.tool_id;
                return (
                  <button
                    key={t.tool_id}
                    type="button"
                    onClick={() => setSelectedId(t.tool_id)}
                    className={`w-full text-left px-3.5 py-2.5 transition-colors cursor-pointer ${
                      active ? 'bg-[#EBF4F6]' : 'bg-white hover:bg-[#F9FAFB]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`font-mono text-[12.5px] font-semibold truncate ${
                          active ? 'text-[#0F4C5C]' : 'text-[#111827]'
                        }`}
                      >
                        {t.tool_id}
                      </span>
                      <StatusPill tone={toneForRisk(t.risk_level)}>{t.risk_level}</StatusPill>
                    </div>
                    <p className="mt-0.5 text-[11.5px] text-[#4B5563] line-clamp-2">{t.summary}</p>
                    <div className="mt-1.5 flex items-center gap-2 text-[10.5px] text-[#6B7280]">
                      <span>{t.domain}</span>
                      <span>·</span>
                      <span>confirm: {t.confirmation_policy}</span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </div>

        <div className="lg:col-span-7 space-y-4">
          {detailLoading ? (
            <div className="panel p-8 text-center text-[12.5px] text-[#6B7280]">
              Loading tool schema…
            </div>
          ) : detailError ? (
            <div className="panel p-6 text-[12.5px] text-[#991B1B] bg-[#FEF2F2] border-[#FECACA]">
              {detailError}
            </div>
          ) : detail ? (
            <>
              <div className="panel p-4 space-y-3">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <h2 className="font-mono text-[15px] font-semibold text-[#111827]">
                        {detail.tool_id}
                      </h2>
                      <StatusPill tone={toneForRisk(detail.risk_level)}>{detail.risk_level}</StatusPill>
                      <StatusPill tone="brand">{detail.domain}</StatusPill>
                    </div>
                    <p className="mt-1.5 text-[13px] text-[#374151] leading-relaxed">
                      {detail.description}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      const prompt =
                        detail.examples && detail.examples.length > 0
                          ? detail.examples[0]
                          : `Use ${detail.tool_id.replace(/_/g, ' ')}`;
                      onUseToolInWorkbench(prompt);
                    }}
                    className="inline-flex items-center gap-1.5 rounded-md bg-[#0F4C5C] px-3 py-1.5 text-[12px] font-semibold text-white hover:bg-[#0B3A46] cursor-pointer shrink-0"
                  >
                    Try in Workbench
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-[12px] border-t border-[#E2E6EC] pt-3">
                  <div>
                    <span className="text-[#6B7280]">Confirmation policy:</span>{' '}
                    <span className="font-mono font-medium text-[#111827]">
                      {detail.confirmation_policy}
                    </span>
                  </div>
                  <div>
                    <span className="text-[#6B7280]">Sandbox handler:</span>{' '}
                    <span className="font-medium text-[#065F46]">
                      {detail.executable_in_sandbox ? 'Approved & active' : 'Non-executable'}
                    </span>
                  </div>
                  <div className="sm:col-span-2 flex items-start gap-1.5">
                    <Lock className="h-3.5 w-3.5 text-[#6B7280] mt-0.5 shrink-0" />
                    <div>
                      <span className="text-[#6B7280]">Required permissions:</span>{' '}
                      {detail.required_permissions.length > 0 ? (
                        detail.required_permissions.map((perm) => (
                          <code
                            key={perm}
                            className="mr-1.5 font-mono text-[11px] bg-[#F3F4F6] px-1.5 py-0.5 rounded text-[#111827]"
                          >
                            {perm}
                          </code>
                        ))
                      ) : (
                        <span className="text-[#6B7280]">None</span>
                      )}
                    </div>
                  </div>
                </div>

                {detail.confusable_with && detail.confusable_with.length > 0 && (
                  <div className="border-t border-[#E2E6EC] pt-2.5 text-[12px]">
                    <span className="text-[#6B7280] font-medium">Confusable with:</span>{' '}
                    {detail.confusable_with.map((cid) => (
                      <button
                        key={cid}
                        type="button"
                        onClick={() => setSelectedId(cid)}
                        className="mr-1.5 font-mono text-[11.5px] text-[#0F4C5C] hover:underline cursor-pointer"
                      >
                        {cid}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              {/* Input Schema Table */}
              <div className="panel overflow-hidden">
                <div className="px-4 py-2.5 bg-[#F9FAFB] border-b border-[#E2E6EC] flex items-center justify-between">
                  <h3 className="text-[12.5px] font-semibold text-[#111827]">Input Schema</h3>
                  <span className="text-[11px] text-[#6B7280] mono-num">
                    {Object.keys(properties).length} fields
                  </span>
                </div>
                {anyOf.length > 0 && (
                  <div className="border-b border-[#E2E6EC] bg-[#EFF6FF] px-4 py-2 text-[11.5px] text-[#1E40AF]">
                    <span className="font-semibold">Conditional (anyOf):</span>{' '}
                    {anyOf
                      .map((g) => (g.required ? `[${g.required.join(' + ')}]` : JSON.stringify(g)))
                      .join(' OR ')}
                  </div>
                )}
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-[12px]">
                    <thead>
                      <tr className="border-b border-[#E2E6EC] bg-[#F9FAFB] text-[10.5px] font-semibold uppercase tracking-wide text-[#6B7280]">
                        <th className="px-4 py-2">Argument</th>
                        <th className="px-3 py-2">Type</th>
                        <th className="px-3 py-2">Constraints</th>
                        <th className="px-4 py-2">Description</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E6EC]">
                      {Object.entries(properties).map(([name, prop]) => (
                        <tr key={name}>
                          <td className="px-4 py-2 align-top">
                            <span className="font-mono font-medium text-[#111827]">{name}</span>
                            {requiredSet.has(name) && (
                              <StatusPill tone="danger" className="ml-1.5">
                                req
                              </StatusPill>
                            )}
                          </td>
                          <td className="px-3 py-2 align-top font-mono text-[11px] text-[#4B5563]">
                            {Array.isArray(prop.type) ? prop.type.join(' | ') : prop.type ?? 'any'}
                          </td>
                          <td className="px-3 py-2 align-top text-[11px] text-[#4B5563]">
                            {prop.enum ? (
                              <div className="flex flex-wrap gap-1">
                                {prop.enum.map((v) => (
                                  <code
                                    key={String(v)}
                                    className="font-mono text-[10.5px] bg-[#F3F4F6] px-1 rounded"
                                  >
                                    {String(v)}
                                  </code>
                                ))}
                              </div>
                            ) : (
                              <span className="text-[#9CA3AF]">—</span>
                            )}
                          </td>
                          <td className="px-4 py-2 align-top text-[#4B5563]">
                            {prop.description ?? '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <JsonInspector title="Raw Tool Schema JSON" data={detail} />
            </>
          ) : (
            <div className="panel p-8 text-center text-[12.5px] text-[#6B7280]">
              Select a tool from the catalog to inspect its schema.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
