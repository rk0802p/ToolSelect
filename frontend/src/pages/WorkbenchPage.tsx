import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  KeyRound,
  Play,
  RotateCcw,
  Search,
  Send,
  ShieldAlert,
  ShieldCheck,
  Square,
  StopCircle,
} from 'lucide-react';
import { ApiClientError, toolselectApi } from '../api/client';
import type {
  ExecutionPlan,
  ExecutionResult,
  ProposeResponse,
  RetrieveResponse,
  ToolRequirementsResponse,
  ValidationResult,
} from '../api/types';
import { ArgumentEditor } from '../components/ArgumentEditor';
import { FeedbackStrip } from '../components/FeedbackStrip';
import { JsonInspector } from '../components/JsonInspector';
import { PipelineStrip, type PipelineStage } from '../components/PipelineStrip';
import { StatusPill, toneForDecision, toneForExecutionStatus } from '../components/StatusPill';
import { useAuth } from '../context/AuthContext';
import { useBackend } from '../context/BackendContext';

// Original synthetic demonstration prompts (never sealed test or challenge records)
const EXAMPLE_REQUESTS = [
  { label: 'Read: Invoice search', text: 'Find overdue invoices for Acme Corp in USD' },
  { label: 'Read: Order status', text: 'Check the status of order ORD-1001' },
  { label: 'Read: Ticket lookup', text: 'Show open billing support tickets with high priority' },
  { label: 'Mutation: Create task', text: 'Create a high priority task in project PRJ-101 to review Q4 docs' },
  { label: 'Clarify: Missing order ID', text: 'Cancel my order right now' },
  { label: 'Abstain: Unsupported OOD', text: 'Book a flight from Seattle to Tokyo for next Tuesday' },
];

export function WorkbenchPage({
  initialToolPrompt,
  onGoToAuth,
}: {
  initialToolPrompt: string | null;
  onGoToAuth: () => void;
}) {
  const { meta, online } = useBackend();
  const { token, isExpired, clearToken } = useAuth();

  const [requestText, setRequestText] = useState(
    initialToolPrompt ?? 'Find overdue invoices for Acme Corp in USD',
  );
  const [topK, setTopK] = useState(5);
  const [retrieveMethod, setRetrieveMethod] = useState('tfidf_wordchar');
  const [referenceDatetime, setReferenceDatetime] = useState('');
  const [compareRetrieval, setCompareRetrieval] = useState(false);

  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [proposalResp, setProposalResp] = useState<ProposeResponse | null>(null);
  const [retrievalResp, setRetrievalResp] = useState<RetrieveResponse | null>(null);
  const [requirements, setRequirements] = useState<ToolRequirementsResponse | null>(null);

  const [editedArgs, setEditedArgs] = useState<Record<string, unknown>>({});
  const [userEditedFields, setUserEditedFields] = useState<Set<string>>(new Set());
  const [validation, setValidation] = useState<ValidationResult | null>(null);
  const [validating, setValidating] = useState(false);

  const [plan, setPlan] = useState<ExecutionPlan | null>(null);
  const [execResult, setExecResult] = useState<ExecutionResult | null>(null);
  const [execHttpStatus, setExecHttpStatus] = useState<number | null>(null);
  const [execLoading, setExecLoading] = useState(false);
  const [execError, setExecError] = useState<string | null>(null);
  const [idempotencyKey, setIdempotencyKey] = useState('');
  const [planInvalidated, setPlanInvalidated] = useState(false);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (initialToolPrompt) {
      setRequestText(initialToolPrompt);
    }
  }, [initialToolPrompt]);

  const invalidatePendingPlan = () => {
    if (plan || execResult?.confirmation_request) {
      setPlan(null);
      setPlanInvalidated(true);
      setExecResult((prev) =>
        prev?.confirmation_request ? { ...prev, confirmation_request: null } : prev,
      );
    }
  };

  const handleAnalyze = async () => {
    const trimmed = requestText.trim();
    if (!trimmed) {
      setAnalyzeError('Enter a natural-language request to analyze.');
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setAnalyzing(true);
    setAnalyzeError(null);
    setProposalResp(null);
    setRetrievalResp(null);
    setRequirements(null);
    setValidation(null);
    setPlan(null);
    setExecResult(null);
    setExecHttpStatus(null);
    setExecError(null);
    setPlanInvalidated(false);
    setUserEditedFields(new Set());
    setEditedArgs({});

    try {
      const proposePromise = toolselectApi.propose(
        {
          text: trimmed,
          top_k: topK,
          reference_datetime: referenceDatetime.trim() || null,
        },
        controller.signal,
      );
      const retrievePromise =
        compareRetrieval && meta?.retrieval_available
          ? toolselectApi.retrieve(
              { query: trimmed, method: retrieveMethod, top_k: topK },
              controller.signal,
            )
          : Promise.resolve(null);

      const [prop, ret] = await Promise.all([proposePromise, retrievePromise]);
      setProposalResp(prop);
      setRetrievalResp(ret);

      const extractedArgs = prop.proposal.extraction?.normalized_arguments ?? {};
      setEditedArgs({ ...extractedArgs });
      setValidation(prop.proposal.extraction?.validation ?? null);

      if (prop.proposal.selected_tool) {
        try {
          const req = await toolselectApi.getToolRequirements(
            prop.proposal.selected_tool,
            controller.signal,
          );
          setRequirements(req);
        } catch {
          // non-fatal if tool requirements lookup fails
        }
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setAnalyzeError('Request cancelled.');
      } else {
        setAnalyzeError(err instanceof Error ? err.message : 'Inference request failed.');
      }
    } finally {
      setAnalyzing(false);
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
  };

  const handleClear = () => {
    abortRef.current?.abort();
    setRequestText('');
    setProposalResp(null);
    setRetrievalResp(null);
    setRequirements(null);
    setEditedArgs({});
    setUserEditedFields(new Set());
    setValidation(null);
    setPlan(null);
    setExecResult(null);
    setExecHttpStatus(null);
    setExecError(null);
    setAnalyzeError(null);
    setPlanInvalidated(false);
    setIdempotencyKey('');
  };

  const handleChangeArg = (field: string, value: unknown) => {
    setEditedArgs((prev) => ({ ...prev, [field]: value }));
    setUserEditedFields((prev) => {
      const next = new Set(prev);
      next.add(field);
      return next;
    });
    invalidatePendingPlan();
  };

  const handleRemoveArg = (field: string) => {
    setEditedArgs((prev) => {
      const next = { ...prev };
      delete next[field];
      return next;
    });
    setUserEditedFields((prev) => {
      const next = new Set(prev);
      next.add(field);
      return next;
    });
    invalidatePendingPlan();
  };

  const handleRevalidate = async () => {
    const toolId = proposalResp?.proposal.selected_tool;
    if (!toolId) return;
    setValidating(true);
    setExecError(null);
    try {
      const resp = await toolselectApi.validateArgs({
        tool_id: toolId,
        arguments: editedArgs,
      });
      setValidation(resp.validation);
    } catch (err) {
      setExecError(err instanceof Error ? err.message : 'Argument validation failed.');
    } finally {
      setValidating(false);
    }
  };

  const requireActiveToken = (): string | null => {
    if (!token || isExpired) {
      if (isExpired) {
        clearToken('Your session token has expired. Sign in again to execute sandbox operations.');
      }
      setExecError('Authentication required. Provide a bearer token in System & Auth first.');
      return null;
    }
    return token;
  };

  const handleAuthFailure = (err: unknown) => {
    if (err instanceof ApiClientError && err.status === 401) {
      clearToken('Your bearer token was rejected by the server (HTTP 401).');
    }
    setExecError(err instanceof Error ? err.message : 'Execution request failed.');
  };

  const handleCreatePlan = async () => {
    const toolId = proposalResp?.proposal.selected_tool;
    const activeToken = requireActiveToken();
    if (!toolId || !activeToken) return;
    setExecLoading(true);
    setExecError(null);
    setPlanInvalidated(false);
    try {
      const resp = await toolselectApi.createPlan(
        { tool_id: toolId, arguments: editedArgs },
        activeToken,
      );
      setPlan(resp.plan);
    } catch (err) {
      handleAuthFailure(err);
    } finally {
      setExecLoading(false);
    }
  };

  const handleDryRun = async () => {
    const toolId = proposalResp?.proposal.selected_tool;
    const activeToken = requireActiveToken();
    if (!toolId || !activeToken) return;
    setExecLoading(true);
    setExecError(null);
    try {
      const { httpStatus, payload } = await toolselectApi.dryRun(
        { tool_id: toolId, arguments: editedArgs },
        activeToken,
      );
      setExecHttpStatus(httpStatus);
      setExecResult(payload.result);
    } catch (err) {
      handleAuthFailure(err);
    } finally {
      setExecLoading(false);
    }
  };

  const handleExecute = async () => {
    const toolId = proposalResp?.proposal.selected_tool;
    const activeToken = requireActiveToken();
    if (!toolId || !activeToken) return;
    setExecLoading(true);
    setExecError(null);
    setPlanInvalidated(false);
    try {
      const key = idempotencyKey.trim() || `ui_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      if (!idempotencyKey.trim()) setIdempotencyKey(key);
      const { httpStatus, payload } = await toolselectApi.execute(
        {
          tool_id: toolId,
          arguments: editedArgs,
          dry_run: false,
          idempotency_key: key,
        },
        activeToken,
      );
      setExecHttpStatus(httpStatus);
      setExecResult(payload.result);
    } catch (err) {
      handleAuthFailure(err);
    } finally {
      setExecLoading(false);
    }
  };

  const handleConfirmExecute = async () => {
    const toolId = proposalResp?.proposal.selected_tool;
    const conf = execResult?.confirmation_request;
    const activeToken = requireActiveToken();
    if (!toolId || !conf || !activeToken) return;
    setExecLoading(true);
    setExecError(null);
    try {
      const { httpStatus, payload } = await toolselectApi.confirmAndExecute(
        {
          confirmation_id: conf.confirmation_id,
          tool_id: toolId,
          arguments: editedArgs,
          idempotency_key: idempotencyKey.trim() || null,
        },
        activeToken,
      );
      setExecHttpStatus(httpStatus);
      setExecResult(payload.result);
    } catch (err) {
      handleAuthFailure(err);
    } finally {
      setExecLoading(false);
    }
  };

  // Compute honest 8-stage pipeline state from actual backend outputs
  const stages = useMemo<PipelineStage[]>(() => {
    const p = proposalResp?.proposal;
    if (!p) {
      return [
        { id: 'select', label: 'Tool Selection', state: 'pending', detail: 'Awaiting request' },
        { id: 'retrieve', label: 'Retrieval', state: 'pending', detail: 'Optional compare' },
        { id: 'calibrate', label: 'Calibration', state: 'pending', detail: 'Pending' },
        { id: 'ood', label: 'OOD / Policy', state: 'pending', detail: 'Pending' },
        { id: 'extract', label: 'Extraction', state: 'pending', detail: 'Pending' },
        { id: 'validate', label: 'Validation', state: 'pending', detail: 'Pending' },
        { id: 'auth', label: 'Authorization', state: 'pending', detail: 'Pending' },
        { id: 'execute', label: 'Execution', state: 'pending', detail: 'Never auto-run' },
      ];
    }

    const routed = p.selected_tool !== null;
    const activeVal = validation ?? p.extraction?.validation ?? null;

    return [
      {
        id: 'select',
        label: 'Tool Selection',
        state: routed ? 'completed' : 'warning',
        detail: routed ? p.selected_tool! : p.decision_type,
      },
      {
        id: 'retrieve',
        label: 'Retrieval',
        state: retrievalResp ? 'completed' : 'skipped',
        detail: retrievalResp ? `${retrievalResp.method} (${retrievalResp.latency_ms.toFixed(1)} ms)` : 'Not invoked',
      },
      {
        id: 'calibrate',
        label: 'Calibration',
        state: p.calibrated_confidence !== null ? 'completed' : 'skipped',
        detail:
          p.calibrated_confidence !== null
            ? `p = ${(p.calibrated_confidence * 100).toFixed(1)}%`
            : 'N/A',
      },
      {
        id: 'ood',
        label: 'OOD / Policy',
        state:
          p.decision_type === 'route'
            ? 'completed'
            : p.decision_type === 'needs_arguments' || p.decision_type === 'clarify'
              ? 'warning'
              : 'blocked',
        detail: p.routing_reason_code,
      },
      {
        id: 'extract',
        label: 'Extraction',
        state: p.extraction_performed
          ? p.extraction?.status === 'complete'
            ? 'completed'
            : 'warning'
          : 'skipped',
        detail: p.extraction_performed
          ? p.extraction?.status ?? 'done'
          : 'Skipped (policy)',
      },
      {
        id: 'validate',
        label: 'Validation',
        state: activeVal
          ? activeVal.is_execution_ready
            ? 'completed'
            : 'warning'
          : 'skipped',
        detail: activeVal
          ? activeVal.is_execution_ready
            ? 'Execution-ready'
            : `${activeVal.missing_required.length} missing`
          : 'Skipped',
      },
      {
        id: 'auth',
        label: 'Authorization',
        state: plan
          ? plan.auth.allowed
            ? plan.confirmation_required
              ? 'warning'
              : 'completed'
            : 'blocked'
          : execResult
            ? execResult.permission_decision === 'allowed'
              ? 'completed'
              : 'blocked'
            : 'pending',
        detail: plan
          ? plan.auth.allowed
            ? plan.confirmation_required
              ? 'Confirm req.'
              : 'Allowed'
            : 'Denied'
          : execResult
            ? execResult.permission_decision
            : 'Not checked',
      },
      {
        id: 'execute',
        label: 'Execution',
        state: execResult
          ? execResult.status === 'success'
            ? 'completed'
            : execResult.status === 'dry_run_preview' || execResult.status === 'confirmation_required'
              ? 'warning'
              : 'blocked'
          : 'pending',
        detail: execResult ? execResult.status : 'Manual only',
      },
    ];
  }, [proposalResp, retrievalResp, validation, plan, execResult]);

  const proposal = proposalResp?.proposal ?? null;
  const activeValidation = validation ?? proposal?.extraction?.validation ?? null;

  return (
    <div className="space-y-4">
      {/* Offline banner */}
      {!online && (
        <div className="flex items-start gap-2.5 rounded-md border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 text-[12.5px] text-[#991B1B]">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold">FastAPI backend unreachable</div>
            <div>
              Start the local API server on port 8000 (or configure{' '}
              <code className="font-mono text-[11.5px]">VITE_API_BASE_URL</code>) to run live
              inference and sandbox operations.
            </div>
          </div>
        </div>
      )}

      {/* Request Composer */}
      <section className="panel p-4 space-y-3" aria-label="Natural-language request input">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label htmlFor="nl-request" className="text-[12.5px] font-semibold text-[#111827]">
            Natural-Language Request
          </label>
          <div className="flex flex-wrap gap-1.5">
            {EXAMPLE_REQUESTS.map((ex) => (
              <button
                key={ex.label}
                type="button"
                onClick={() => setRequestText(ex.text)}
                className="rounded border border-[#E2E6EC] bg-[#F9FAFB] px-2 py-0.5 text-[11px] font-medium text-[#374151] hover:border-[#0F4C5C] hover:text-[#0F4C5C] cursor-pointer transition-colors"
              >
                {ex.label}
              </button>
            ))}
          </div>
        </div>

        <textarea
          id="nl-request"
          rows={2}
          value={requestText}
          onChange={(e) => setRequestText(e.target.value)}
          onKeyDown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
              e.preventDefault();
              void handleAnalyze();
            }
          }}
          placeholder="Describe the enterprise action you want to route..."
          className="w-full rounded-md border border-[#CBD2DC] bg-white px-3 py-2 text-[13.5px] text-[#111827] placeholder:text-[#9CA3AF] resize-y"
        />

        <div className="flex flex-wrap items-end justify-between gap-3 pt-1">
          <div className="flex flex-wrap items-end gap-3">
            <div>
              <label htmlFor="top-k-select" className="block text-[10.5px] font-medium text-[#6B7280] mb-1">
                Top-K
              </label>
              <select
                id="top-k-select"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] text-[#111827]"
              >
                {[3, 5, 10, 15].map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="ref-dt-input" className="block text-[10.5px] font-medium text-[#6B7280] mb-1">
                Reference Time (optional ISO-8601)
              </label>
              <input
                id="ref-dt-input"
                type="text"
                value={referenceDatetime}
                onChange={(e) => setReferenceDatetime(e.target.value)}
                placeholder="2026-12-27T12:00:00Z"
                className="w-52 rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] font-mono text-[#111827]"
              />
            </div>

            <label className="inline-flex items-center gap-1.5 text-[12px] text-[#374151] pb-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={compareRetrieval}
                disabled={!meta?.retrieval_available}
                onChange={(e) => setCompareRetrieval(e.target.checked)}
                className="rounded border-[#CBD2DC]"
              />
              Compare retrieval
            </label>

            {compareRetrieval && (
              <div>
                <label htmlFor="ret-method" className="block text-[10.5px] font-medium text-[#6B7280] mb-1">
                  Retriever
                </label>
                <select
                  id="ret-method"
                  value={retrieveMethod}
                  onChange={(e) => setRetrieveMethod(e.target.value)}
                  className="rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] text-[#111827]"
                >
                  <option value="tfidf_wordchar">tfidf_wordchar</option>
                  <option value="bm25">bm25</option>
                  <option value="hybrid_rrf">hybrid_rrf</option>
                </select>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleClear}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#CBD2DC] bg-white px-3 py-1.5 text-[12.5px] font-medium text-[#374151] hover:bg-[#F3F4F6] cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Clear
            </button>

            {analyzing ? (
              <button
                type="button"
                onClick={handleCancel}
                className="inline-flex items-center gap-1.5 rounded-md border border-[#FECACA] bg-[#FEF2F2] px-3.5 py-1.5 text-[12.5px] font-semibold text-[#991B1B] hover:bg-[#FEE2E2] cursor-pointer"
              >
                <Square className="h-3.5 w-3.5" />
                Cancel
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void handleAnalyze()}
                className="inline-flex items-center gap-1.5 rounded-md bg-[#0F4C5C] px-4 py-1.5 text-[12.5px] font-semibold text-white hover:bg-[#0B3A46] cursor-pointer"
              >
                <Search className="h-3.5 w-3.5" />
                Analyze Request
              </button>
            )}
          </div>
        </div>

        {analyzeError && (
          <div className="rounded-md border border-[#FECACA] bg-[#FEF2F2] px-3 py-2 text-[12px] text-[#991B1B]">
            {analyzeError}
          </div>
        )}
      </section>

      {/* Pipeline visualization */}
      <PipelineStrip stages={stages} />

      {/* Proposal results */}
      {proposalResp && proposal && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          {/* Left: Routing summary + Candidates */}
          <div className="xl:col-span-5 space-y-4">
            <div className="panel p-4 space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-[#6B7280]">
                    Routing Decision
                  </div>
                  <div className="mt-1 flex items-center gap-2 flex-wrap">
                    <StatusPill tone={toneForDecision(proposal.decision_type)}>
                      {proposal.decision_type}
                    </StatusPill>
                    <span className="font-mono text-[13.5px] font-semibold text-[#111827]">
                      {proposal.selected_tool ?? 'No tool selected'}
                    </span>
                  </div>
                </div>
                <div className="text-right font-mono text-[11px] text-[#6B7280]">
                  <div>{proposalResp.latency_ms.toFixed(2)} ms</div>
                  <div className="text-[10px]">{proposalResp.correlation_id}</div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5 text-[12px]">
                <div className="panel-subtle px-3 py-2">
                  <div className="text-[10.5px] text-[#6B7280]">Calibrated confidence</div>
                  <div className="mono-num text-[15px] font-semibold text-[#111827]">
                    {proposal.calibrated_confidence !== null
                      ? `${(proposal.calibrated_confidence * 100).toFixed(2)}%`
                      : '—'}
                  </div>
                </div>
                <div className="panel-subtle px-3 py-2">
                  <div className="text-[10.5px] text-[#6B7280]">Proposal status</div>
                  <div className="font-mono text-[12px] font-semibold text-[#111827] truncate">
                    {proposal.proposal_status}
                  </div>
                </div>
              </div>

              <div className="text-[12px] leading-relaxed text-[#374151] border-t border-[#E2E6EC] pt-2.5">
                <div>
                  <span className="font-semibold text-[#111827]">Reason:</span>{' '}
                  <code className="font-mono text-[11.5px] bg-[#F3F4F6] px-1 py-0.5 rounded">
                    {proposal.routing_reason_code}
                  </code>
                </div>
                <p className="mt-1 text-[#4B5563]">{proposal.routing_reason_detail}</p>
                <div className="mt-2 flex flex-wrap gap-3 text-[11px] font-mono text-[#6B7280]">
                  <span>model: {proposalResp.model_version}</span>
                  <span>policy: {proposalResp.policy_version}</span>
                  <span>exec_auth: {String(proposal.execution_authorized)}</span>
                </div>
              </div>
            </div>

            {/* Candidate tool ranking */}
            <div className="panel p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-[12.5px] font-semibold text-[#111827]">
                  Candidate Tool Ranking
                </h3>
                <span className="text-[10.5px] text-[#6B7280]">Calibrated prob. (closed-set)</span>
              </div>
              {proposal.candidate_tools.length === 0 ? (
                <p className="text-[12px] text-[#6B7280]">No candidate tools returned.</p>
              ) : (
                <ul className="space-y-2">
                  {proposal.candidate_tools.map((cand, idx) => {
                    const prob =
                      typeof cand.calibrated_prob === 'number'
                        ? cand.calibrated_prob
                        : typeof cand.calibrated_probability === 'number'
                          ? cand.calibrated_probability
                          : typeof cand.probability === 'number'
                            ? cand.probability
                            : typeof cand.score === 'number'
                              ? cand.score
                              : 0;
                    const pct = Math.max(0, Math.min(100, prob * 100));
                    const isSelected = cand.tool_id === proposal.selected_tool;
                    return (
                      <li key={`${cand.tool_id}-${idx}`} className="space-y-1">
                        <div className="flex items-center justify-between gap-2 text-[12px]">
                          <span
                            className={`font-mono truncate ${
                              isSelected ? 'font-semibold text-[#0F4C5C]' : 'text-[#374151]'
                            }`}
                          >
                            {idx + 1}. {cand.tool_id}
                          </span>
                          <span className="mono-num text-[11.5px] text-[#4B5563]">
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-[#F0F2F5] overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all ${
                              isSelected ? 'bg-[#0F4C5C]' : 'bg-[#94A3B8]'
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>

            {/* Optional retrieval comparison */}
            {retrievalResp && (
              <div className="panel p-4 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-[12.5px] font-semibold text-[#111827]">
                    Retrieval Comparison ({retrievalResp.method})
                  </h3>
                  <span className="mono-num text-[10.5px] text-[#6B7280]">
                    {retrievalResp.latency_ms.toFixed(2)} ms · similarity ≠ prob.
                  </span>
                </div>
                <ul className="space-y-1.5 text-[12px]">
                  {retrievalResp.candidates.map((c) => (
                    <li key={c.tool_id} className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[#374151] truncate">
                        {c.rank}. {c.tool_id}
                      </span>
                      <span className="mono-num text-[11.5px] text-[#6B7280]">
                        {c.score.toFixed(4)}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* Right: Arguments + Execution */}
          <div className="xl:col-span-7 space-y-4">
            {proposal.selected_tool && proposal.extraction_performed ? (
              <ArgumentEditor
                requirements={requirements}
                extraction={proposal.extraction}
                editedArgs={editedArgs}
                userEditedFields={userEditedFields}
                validation={activeValidation}
                validating={validating}
                onChangeArg={handleChangeArg}
                onRemoveArg={handleRemoveArg}
                onRevalidate={() => void handleRevalidate()}
              />
            ) : (
              <div className="panel p-4 flex items-start gap-3 bg-[#F9FAFB]">
                <StopCircle className="h-4.5 w-4.5 text-[#6B7280] shrink-0 mt-0.5" />
                <div className="text-[12.5px] text-[#374151]">
                  <div className="font-semibold text-[#111827]">
                    Argument extraction intentionally skipped
                  </div>
                  <p className="mt-0.5 text-[#4B5563]">
                    The routing policy returned <code className="font-mono">{proposal.decision_type}</code>{' '}
                    ({proposal.routing_reason_code}). ToolSelect never extracts arguments for
                    abstained, ambiguous, or multi-intent requests to avoid fabricating plausible tool
                    calls.
                  </p>
                </div>
              </div>
            )}

            {/* Execution & Confirmation Panel */}
            {proposal.selected_tool && (
              <div className="panel overflow-hidden">
                <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-[#E2E6EC] bg-[#F9FAFB]">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 text-[#0F4C5C]" />
                    <h3 className="text-[13px] font-semibold text-[#111827]">
                      Synthetic Sandbox Execution
                    </h3>
                    <StatusPill tone="brand">Local SQLite only</StatusPill>
                  </div>
                  {!token && (
                    <button
                      type="button"
                      onClick={onGoToAuth}
                      className="inline-flex items-center gap-1 text-[11.5px] font-medium text-[#0F4C5C] hover:underline cursor-pointer"
                    >
                      <KeyRound className="h-3.5 w-3.5" /> Sign in to execute
                    </button>
                  )}
                </div>

                <div className="p-4 space-y-3">
                  {planInvalidated && (
                    <div className="flex items-start gap-2 rounded-md border border-[#FDE68A] bg-[#FFFBEB] px-3 py-2 text-[12px] text-[#92400E]">
                      <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                      <div>
                        Arguments were modified after the previous plan/confirmation was prepared.
                        That confirmation has been invalidated — create a fresh execution plan.
                      </div>
                    </div>
                  )}

                  <div className="flex flex-wrap items-end gap-2.5">
                    <div className="flex-1 min-w-[180px]">
                      <label htmlFor="idem-key" className="block text-[10.5px] font-medium text-[#6B7280] mb-1">
                        Idempotency Key (optional; auto-generated on Execute)
                      </label>
                      <input
                        id="idem-key"
                        type="text"
                        value={idempotencyKey}
                        onChange={(e) => setIdempotencyKey(e.target.value)}
                        placeholder="auto-generated if blank"
                        className="w-full rounded-md border border-[#CBD2DC] bg-white px-2.5 py-1.5 text-[12px] font-mono text-[#111827]"
                      />
                    </div>

                    <button
                      type="button"
                      onClick={() => void handleCreatePlan()}
                      disabled={execLoading}
                      className="inline-flex items-center gap-1.5 rounded-md border border-[#CBD2DC] bg-white px-3 py-1.5 text-[12px] font-medium text-[#111827] hover:bg-[#F3F4F6] disabled:opacity-50 cursor-pointer"
                    >
                      Plan &amp; Auth Check
                    </button>

                    <button
                      type="button"
                      onClick={() => void handleDryRun()}
                      disabled={execLoading}
                      className="inline-flex items-center gap-1.5 rounded-md border border-[#BFDBFE] bg-[#EFF6FF] px-3 py-1.5 text-[12px] font-medium text-[#1E40AF] hover:bg-[#DBEAFE] disabled:opacity-50 cursor-pointer"
                    >
                      <Play className="h-3.5 w-3.5" />
                      Dry-Run Preview
                    </button>

                    <button
                      type="button"
                      onClick={() => void handleExecute()}
                      disabled={execLoading}
                      className="inline-flex items-center gap-1.5 rounded-md bg-[#0F4C5C] px-3.5 py-1.5 text-[12px] font-semibold text-white hover:bg-[#0B3A46] disabled:opacity-50 cursor-pointer"
                    >
                      <Send className="h-3.5 w-3.5" />
                      Execute
                    </button>
                  </div>

                  {execError && (
                    <div className="rounded-md border border-[#FECACA] bg-[#FEF2F2] px-3 py-2 text-[12px] text-[#991B1B]">
                      {execError}
                    </div>
                  )}

                  {/* Plan display */}
                  {plan && (
                    <div className="panel-subtle p-3 space-y-2 text-[12px]">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-[#111827]">Execution Plan</span>
                        <div className="flex items-center gap-1.5">
                          <StatusPill tone={plan.auth.allowed ? 'ok' : 'danger'}>
                            {plan.auth.allowed ? 'Authorized' : 'Denied'}
                          </StatusPill>
                          {plan.confirmation_required && (
                            <StatusPill tone="warn">Confirmation required</StatusPill>
                          )}
                        </div>
                      </div>
                      <div className="text-[#4B5563]">
                        <div>
                          <span className="font-medium text-[#111827]">Actor:</span>{' '}
                          <span className="font-mono">{plan.actor_id}</span> ({plan.sandbox_id})
                        </div>
                        <div>
                          <span className="font-medium text-[#111827]">Auth reason:</span>{' '}
                          {plan.auth.reason}
                        </div>
                        {plan.expected_side_effects.length > 0 && (
                          <div>
                            <span className="font-medium text-[#111827]">Expected side effects:</span>{' '}
                            {plan.expected_side_effects.join(', ')}
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  {/* Confirmation prompt */}
                  {execResult?.confirmation_request && (
                    <div className="rounded-md border border-[#FDE68A] bg-[#FFFBEB] p-3.5 space-y-2.5 text-[12px]">
                      <div className="flex items-center gap-2 font-semibold text-[#92400E]">
                        <ShieldAlert className="h-4 w-4" />
                        Explicit Confirmation Required
                      </div>
                      <p className="text-[#78350F]">{execResult.confirmation_request.summary}</p>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 font-mono text-[11px] text-[#78350F]">
                        <div>tool: {execResult.confirmation_request.tool_id}</div>
                        <div>expires: {execResult.confirmation_request.expires_at}</div>
                        <div className="truncate">
                          id: {execResult.confirmation_request.confirmation_id}
                        </div>
                        <div className="truncate">
                          hash: {execResult.confirmation_request.payload_hash.slice(0, 16)}…
                        </div>
                      </div>
                      <pre className="rounded border border-[#FCD34D] bg-white/80 p-2 font-mono text-[11px] text-[#1F2937] overflow-x-auto">
                        {JSON.stringify(execResult.confirmation_request.redacted_arguments, null, 2)}
                      </pre>
                      <button
                        type="button"
                        onClick={() => void handleConfirmExecute()}
                        disabled={execLoading}
                        className="inline-flex items-center gap-1.5 rounded-md bg-[#B45309] px-3.5 py-1.5 text-[12px] font-semibold text-white hover:bg-[#92400E] cursor-pointer"
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Confirm &amp; Execute Action
                        <ArrowRight className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  )}

                  {/* Execution Result */}
                  {execResult && (
                    <div className="panel-subtle p-3.5 space-y-2 text-[12px]">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <StatusPill tone={toneForExecutionStatus(execResult.status)}>
                            {execResult.status}
                          </StatusPill>
                          {execHttpStatus && (
                            <span className="font-mono text-[11px] text-[#6B7280]">
                              HTTP {execHttpStatus}
                            </span>
                          )}
                          {execResult.idempotent_replay && (
                            <StatusPill tone="info">Idempotent replay</StatusPill>
                          )}
                        </div>
                        <span className="mono-num text-[11px] text-[#6B7280]">
                          {execResult.duration_ms.toFixed(2)} ms · affected {execResult.affected_count}
                        </span>
                      </div>
                      <p className="text-[#374151]">{execResult.message}</p>
                      {Object.keys(execResult.data).length > 0 && (
                        <pre className="rounded border border-[#E2E6EC] bg-white p-2.5 font-mono text-[11px] text-[#1F2937] overflow-auto max-h-56">
                          {JSON.stringify(execResult.data, null, 2)}
                        </pre>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}

            <FeedbackStrip
              correlationId={proposalResp.correlation_id}
              requestExcerpt={proposalResp.proposal.request_text}
              predictedToolId={proposalResp.proposal.selected_tool}
            />

            <JsonInspector title="Raw Structured Proposal JSON" data={proposalResp} />
          </div>
        </div>
      )}
    </div>
  );
}
