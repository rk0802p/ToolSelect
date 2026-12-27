import { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Download,
  GitBranch,
  KeyRound,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
} from 'lucide-react';
import { ApiClientError, toolselectApi } from '../api/client';
import type {
  DriftResponse,
  FeedbackItem,
  ModelBundleItem,
  ModelLifecycleEvent,
  MonitoringSummary,
  RequestTraceItem,
} from '../api/types';
import { useAuth } from '../context/AuthContext';
import { useBackend } from '../context/BackendContext';

type OpsTab = 'monitoring' | 'drift' | 'feedback' | 'models';

function statusBadgeClasses(status: string): string {
  switch (status) {
    case 'ok':
    case 'compatible':
    case 'active':
    case 'accepted_correction':
      return 'border-[#A7F3D0] bg-[#ECFDF5] text-[#065F46]';
    case 'warn':
    case 'under_review':
    case 'validated':
      return 'border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]';
    case 'alert':
    case 'incompatible':
    case 'rejected':
      return 'border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]';
    default:
      return 'border-[#E2E6EC] bg-[#F9FAFB] text-[#4B5563]';
  }
}

export function OperationsPage({ onGoToAuth }: { onGoToAuth: () => void }) {
  const { token, claims, isExpired } = useAuth();
  const { refresh: refreshBackend } = useBackend();
  const isAuthed = Boolean(token && !isExpired);
  const isAdmin = claims?.role === 'admin';

  const [tab, setTab] = useState<OpsTab>('monitoring');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [actionMsg, setActionMsg] = useState<string | null>(null);

  const [summary, setSummary] = useState<MonitoringSummary | null>(null);
  const [traces, setTraces] = useState<RequestTraceItem[]>([]);
  const [drift, setDrift] = useState<DriftResponse['drift'] | null>(null);
  const [feedbackItems, setFeedbackItems] = useState<FeedbackItem[]>([]);
  const [feedbackFilter, setFeedbackFilter] = useState('');
  const [bundles, setBundles] = useState<ModelBundleItem[]>([]);
  const [events, setEvents] = useState<ModelLifecycleEvent[]>([]);
  const [activeBundleId, setActiveBundleId] = useState<string | null>(null);
  const [rollbackTargetId, setRollbackTargetId] = useState<string | null>(null);
  const [showRollbackConfirm, setShowRollbackConfirm] = useState(false);
  const [rollbackReason, setRollbackReason] = useState('Restore previous compatible model bundle');
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const loadTab = useCallback(async () => {
    if (!token || isExpired) return;
    setLoading(true);
    setError(null);
    try {
      if (tab === 'monitoring') {
        const res = await toolselectApi.getMonitoringSummary(token);
        setSummary(res.monitoring);
        if (isAdmin) {
          const tr = await toolselectApi.getMonitoringTraces(token, 30);
          setTraces(tr.traces);
        } else {
          setTraces([]);
        }
      } else if (tab === 'drift') {
        const res = await toolselectApi.getMonitoringDrift(token);
        setDrift(res.drift);
      } else if (tab === 'feedback') {
        const res = await toolselectApi.listFeedback(
          { review_state: feedbackFilter || undefined, limit: 50 },
          token,
        );
        setFeedbackItems(res.items);
      } else if (tab === 'models') {
        const [mRes, eRes] = await Promise.all([
          toolselectApi.listModels(token),
          toolselectApi.listModelEvents(token, 30),
        ]);
        setBundles(mRes.bundles);
        setActiveBundleId(mRes.active_bundle_id);
        setRollbackTargetId(mRes.rollback_target_bundle_id);
        setEvents(eRes.events);
      }
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`${err.message} (${err.errorCode})`);
      } else {
        setError('Failed to load operational telemetry.');
      }
    } finally {
      setLoading(false);
    }
  }, [token, isExpired, tab, isAdmin, feedbackFilter]);

  useEffect(() => {
    void loadTab();
  }, [loadTab]);

  if (!isAuthed) {
    return (
      <div className="rounded-lg border border-[#E2E6EC] bg-white p-8 text-center space-y-3">
        <KeyRound className="h-7 w-7 text-[#0F4C5C] mx-auto" />
        <h2 className="text-[15px] font-semibold text-[#111827]">Authentication required</h2>
        <p className="text-[13px] text-[#6B7280] max-w-md mx-auto">
          Operational metrics, drift checks, reviewed feedback, and model lifecycle controls
          require a valid bearer session token. Administrative mutations require the{' '}
          <code className="font-mono text-[12px] text-[#111827]">admin</code> role.
        </p>
        <button
          type="button"
          onClick={onGoToAuth}
          className="inline-flex items-center gap-1.5 rounded-md bg-[#0F4C5C] px-3.5 py-2 text-[12.5px] font-semibold text-white hover:bg-[#0B3A46] cursor-pointer"
        >
          Go to System &amp; Auth
        </button>
      </div>
    );
  }

  const handleReviewFeedback = async (feedbackId: string, toState: string) => {
    if (!token) return;
    setBusyAction(feedbackId);
    setActionMsg(null);
    setError(null);
    try {
      await toolselectApi.reviewFeedback(
        feedbackId,
        { to_state: toState, review_notes: `Reviewed via Operations UI (${toState})` },
        token,
      );
      setActionMsg(`Feedback ${feedbackId} moved to ${toState}.`);
      await loadTab();
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : 'Review update failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleExportFeedback = async () => {
    if (!token) return;
    setBusyAction('export');
    setActionMsg(null);
    setError(null);
    try {
      const res = await toolselectApi.exportFeedbackCandidate({}, token);
      const exp = res.export;
      setActionMsg(
        `Exported ${String(exp.exported_count ?? 0)} accepted correction(s) to candidate ${String(exp.candidate_version ?? '')}.`,
      );
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : 'Export failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleValidateBundle = async (bundleId: string) => {
    if (!token) return;
    setBusyAction(`val:${bundleId}`);
    setActionMsg(null);
    setError(null);
    try {
      const res = await toolselectApi.validateModelBundle(bundleId, token);
      setActionMsg(`Bundle ${bundleId}: ${res.bundle.compatibility_status}.`);
      await loadTab();
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : 'Validation failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleActivateBundle = async (bundleId: string) => {
    if (!token) return;
    setBusyAction(`act:${bundleId}`);
    setActionMsg(null);
    setError(null);
    try {
      const res = await toolselectApi.activateModelBundle(
        bundleId,
        'Promoted via Operations UI',
        token,
      );
      setActionMsg(
        `Activated ${res.bundle.model_version} in ${res.activation_ms.toFixed(1)} ms.`,
      );
      await Promise.all([loadTab(), refreshBackend()]);
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : 'Activation failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleRollback = async () => {
    if (!token) return;
    setBusyAction('rollback');
    setActionMsg(null);
    setError(null);
    try {
      const res = await toolselectApi.rollbackModelBundle(
        {
          confirm_rollback: true,
          target_bundle_id: rollbackTargetId,
          reason: rollbackReason,
        },
        token,
      );
      setShowRollbackConfirm(false);
      setActionMsg(
        `Rolled back to ${res.bundle.model_version} in ${res.rollback_ms.toFixed(1)} ms.`,
      );
      await Promise.all([loadTab(), refreshBackend()]);
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : 'Rollback failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const tabs: Array<{ id: OpsTab; label: string }> = [
    { id: 'monitoring', label: 'Live Metrics' },
    { id: 'drift', label: 'Drift Checks' },
    { id: 'feedback', label: 'Feedback Queue' },
    { id: 'models', label: 'Model Registry' },
  ];

  return (
    <div className="space-y-5">
      {/* Sub-navigation bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E6EC] pb-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => {
                setTab(t.id);
                setActionMsg(null);
                setError(null);
              }}
              className={`rounded-md px-3 py-1.5 text-[12.5px] font-medium transition-colors cursor-pointer ${
                tab === t.id
                  ? 'bg-[#0F4C5C] text-white'
                  : 'bg-white border border-[#E2E6EC] text-[#374151] hover:bg-[#F3F4F6]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={() => void loadTab()}
          className="inline-flex items-center gap-1.5 rounded-md border border-[#E2E6EC] bg-white px-2.5 py-1.5 text-[12px] font-medium text-[#374151] hover:bg-[#F3F4F6] cursor-pointer"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {/* Honest observability disclaimer */}
      <div className="flex items-start gap-2.5 rounded-md border border-[#C5DFE5] bg-[#EBF4F6] px-3.5 py-2.5 text-[12px] text-[#0F4C5C]">
        <ShieldCheck className="h-4 w-4 shrink-0 mt-0.5" />
        <div>
          <span className="font-semibold">Live Operational Data vs. Frozen Research Metrics:</span>{' '}
          Counters and latencies below reflect live in-process API traffic since server startup.
          Live model accuracy is <strong>not</strong> available without verified ground-truth
          labels; frozen Phase 15 evaluation metrics remain under <em>Model Evaluation</em>.
        </div>
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-md border border-[#FECACA] bg-[#FEF2F2] px-3.5 py-2.5 text-[12.5px] text-[#991B1B]">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {actionMsg && (
        <div className="flex items-start gap-2 rounded-md border border-[#A7F3D0] bg-[#ECFDF5] px-3.5 py-2.5 text-[12.5px] text-[#065F46]">
          <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{actionMsg}</span>
        </div>
      )}

      {/* ---------------- LIVE METRICS TAB ---------------- */}
      {tab === 'monitoring' && summary && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="rounded-lg border border-[#E2E6EC] bg-white p-4">
              <div className="text-[11px] font-medium uppercase tracking-wide text-[#6B7280]">
                HTTP Requests
              </div>
              <div className="mt-1 text-[22px] font-semibold text-[#111827] font-mono">
                {summary.http.total_requests}
              </div>
              <div className="mt-0.5 text-[11.5px] text-[#6B7280]">
                error rate: {(summary.http.error_rate * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-lg border border-[#E2E6EC] bg-white p-4">
              <div className="text-[11px] font-medium uppercase tracking-wide text-[#6B7280]">
                Inference Calls
              </div>
              <div className="mt-1 text-[22px] font-semibold text-[#111827] font-mono">
                {summary.inference.total_inferences}
              </div>
              <div className="mt-0.5 text-[11.5px] text-[#6B7280]">
                abstain: {(summary.inference.abstention_rate * 100).toFixed(1)}% · clarify:{' '}
                {(summary.inference.clarification_rate * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-lg border border-[#E2E6EC] bg-white p-4">
              <div className="text-[11px] font-medium uppercase tracking-wide text-[#6B7280]">
                HTTP p50 / p95
              </div>
              <div className="mt-1 text-[22px] font-semibold text-[#111827] font-mono">
                {summary.http.latency.p50_ms.toFixed(1)}
                <span className="text-[14px] text-[#6B7280]">
                  {' '}
                  / {summary.http.latency.p95_ms.toFixed(1)} ms
                </span>
              </div>
              <div className="mt-0.5 text-[11.5px] text-[#6B7280]">
                p99: {summary.http.latency.p99_ms.toFixed(1)} ms
              </div>
            </div>
            <div className="rounded-lg border border-[#E2E6EC] bg-white p-4">
              <div className="text-[11px] font-medium uppercase tracking-wide text-[#6B7280]">
                Feedback Queue
              </div>
              <div className="mt-1 text-[22px] font-semibold text-[#111827] font-mono">
                {summary.feedback_queue.total}
              </div>
              <div className="mt-0.5 text-[11.5px] text-[#6B7280]">
                active bundle: {summary.active_model_version ?? '—'}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* Tool distribution */}
            <div className="rounded-lg border border-[#E2E6EC] bg-white p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-[13.5px] font-semibold text-[#111827]">
                  Predicted Tool Distribution (Live)
                </h2>
                <span className="text-[11px] font-mono text-[#6B7280]">
                  {summary.inference.tool_distribution.length} active
                </span>
              </div>
              {summary.inference.tool_distribution.length === 0 ? (
                <p className="text-[12.5px] text-[#6B7280] py-4 text-center">
                  No live inference calls recorded yet. Run a request in the Workbench to populate
                  distributions.
                </p>
              ) : (
                <div className="space-y-2">
                  {summary.inference.tool_distribution.slice(0, 8).map((item) => {
                    const max = summary.inference.tool_distribution[0]?.count || 1;
                    return (
                      <div key={item.tool_id} className="space-y-1">
                        <div className="flex justify-between text-[11.5px]">
                          <span className="font-mono text-[#111827] truncate">{item.tool_id}</span>
                          <span className="font-mono text-[#4B5563]">{item.count}</span>
                        </div>
                        <div className="h-1.5 rounded-full bg-[#F3F4F6] overflow-hidden">
                          <div
                            className="h-full rounded-full bg-[#0F4C5C]"
                            style={{ width: `${Math.max(4, (item.count / max) * 100)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Stage latencies */}
            <div className="rounded-lg border border-[#E2E6EC] bg-white p-4 space-y-3">
              <h2 className="text-[13.5px] font-semibold text-[#111827]">
                Pipeline Stage Latency (ms)
              </h2>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-[12px]">
                  <thead className="border-b border-[#E2E6EC] text-[11px] uppercase tracking-wide text-[#6B7280]">
                    <tr>
                      <th className="py-1.5 pr-3">Stage</th>
                      <th className="py-1.5 pr-3 text-right">Count</th>
                      <th className="py-1.5 pr-3 text-right">p50</th>
                      <th className="py-1.5 text-right">p95</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F3F4F6] font-mono">
                    {Object.entries(summary.stage_latency_ms)
                      .filter(([, s]) => s.count > 0)
                      .map(([stage, s]) => (
                        <tr key={stage}>
                          <td className="py-1.5 pr-3 text-[#111827]">{stage}</td>
                          <td className="py-1.5 pr-3 text-right text-[#4B5563]">{s.count}</td>
                          <td className="py-1.5 pr-3 text-right text-[#111827]">
                            {s.p50_ms.toFixed(2)}
                          </td>
                          <td className="py-1.5 text-right text-[#111827]">
                            {s.p95_ms.toFixed(2)}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
                {Object.values(summary.stage_latency_ms).every((s) => s.count === 0) && (
                  <p className="text-[12.5px] text-[#6B7280] py-4 text-center">
                    No stage timings recorded yet.
                  </p>
                )}
              </div>
            </div>
          </div>

          {/* Recent traces (admin only) */}
          {isAdmin && (
            <div className="rounded-lg border border-[#E2E6EC] bg-white p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-[13.5px] font-semibold text-[#111827]">
                  Recent Sanitized Request Traces
                </h2>
                <span className="text-[11px] text-[#6B7280]">
                  No raw prompts, tokens, or unredacted arguments stored
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-[11.5px]">
                  <thead className="border-b border-[#E2E6EC] text-[10.5px] uppercase tracking-wide text-[#6B7280]">
                    <tr>
                      <th className="py-1.5 pr-3">Correlation ID</th>
                      <th className="py-1.5 pr-3">Route</th>
                      <th className="py-1.5 pr-3">Status</th>
                      <th className="py-1.5 pr-3">Outcome</th>
                      <th className="py-1.5 text-right">Duration</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F3F4F6] font-mono">
                    {traces.slice(0, 12).map((tr) => (
                      <tr key={`${tr.correlation_id}-${tr.timestamp_utc}`}>
                        <td className="py-1.5 pr-3 text-[#0F4C5C]">{tr.correlation_id}</td>
                        <td className="py-1.5 pr-3 text-[#111827]">
                          {tr.method} {tr.route_group}
                        </td>
                        <td className="py-1.5 pr-3 text-[#374151]">{tr.status_code}</td>
                        <td className="py-1.5 pr-3 text-[#6B7280]">{tr.outcome ?? '—'}</td>
                        <td className="py-1.5 text-right text-[#111827]">
                          {tr.duration_ms.toFixed(2)} ms
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ---------------- DRIFT TAB ---------------- */}
      {tab === 'drift' && drift && (
        <div className="space-y-4">
          <div className="rounded-lg border border-[#E2E6EC] bg-white p-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="text-[11px] uppercase tracking-wide text-[#6B7280] font-medium">
                Overall Drift Status
              </div>
              <div className="mt-1 flex items-center gap-2">
                <span
                  className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[11.5px] font-semibold font-mono ${statusBadgeClasses(drift.overall_status)}`}
                >
                  {drift.overall_status}
                </span>
                <span className="text-[12px] text-[#4B5563]">
                  ref: <code className="font-mono">{drift.reference_source}</code> · min samples:{' '}
                  <code className="font-mono">{drift.min_samples}</code>
                </span>
              </div>
            </div>
          </div>

          <div className="rounded-lg border border-[#E2E6EC] bg-white overflow-x-auto">
            <table className="w-full text-left text-[12px]">
              <thead className="bg-[#F9FAFB] border-b border-[#E2E6EC] text-[11px] uppercase tracking-wide text-[#6B7280]">
                <tr>
                  <th className="px-4 py-2.5">Signal</th>
                  <th className="px-4 py-2.5">Method</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5 text-right">Samples</th>
                  <th className="px-4 py-2.5 text-right">Score</th>
                  <th className="px-4 py-2.5">Detail</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F3F4F6]">
                {drift.checks.map((c) => (
                  <tr key={c.metric}>
                    <td className="px-4 py-2.5 font-mono text-[#111827]">{c.metric}</td>
                    <td className="px-4 py-2.5 text-[#4B5563]">{c.method}</td>
                    <td className="px-4 py-2.5">
                      <span
                        className={`inline-flex rounded border px-1.5 py-0.5 text-[11px] font-mono font-medium ${statusBadgeClasses(c.status)}`}
                      >
                        {c.status}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-[#4B5563]">
                      {c.n_current} / {c.min_samples}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-[#111827]">
                      {c.score !== null ? c.score.toFixed(4) : '—'}
                    </td>
                    <td className="px-4 py-2.5 text-[#6B7280] text-[11.5px]">{c.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-[11.5px] text-[#6B7280]">{drift.note}</p>
        </div>
      )}

      {/* ---------------- FEEDBACK QUEUE TAB ---------------- */}
      {tab === 'feedback' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <select
              value={feedbackFilter}
              onChange={(e) => setFeedbackFilter(e.target.value)}
              className="rounded-md border border-[#E2E6EC] bg-white px-2.5 py-1.5 text-[12.5px] text-[#111827]"
              aria-label="Filter feedback by review state"
            >
              <option value="">All review states</option>
              <option value="submitted">submitted</option>
              <option value="under_review">under_review</option>
              <option value="accepted_correction">accepted_correction</option>
              <option value="rejected">rejected</option>
              <option value="unresolved">unresolved</option>
            </select>

            {isAdmin && (
              <button
                type="button"
                disabled={busyAction === 'export'}
                onClick={() => void handleExportFeedback()}
                className="inline-flex items-center gap-1.5 rounded-md border border-[#C5DFE5] bg-[#EBF4F6] px-3 py-1.5 text-[12px] font-semibold text-[#0F4C5C] hover:bg-[#DCECEF] disabled:opacity-50 cursor-pointer"
              >
                <Download className="h-3.5 w-3.5" />
                Export Candidate JSONL
              </button>
            )}
          </div>

          <div className="rounded-lg border border-[#E2E6EC] bg-white overflow-x-auto">
            {feedbackItems.length === 0 ? (
              <p className="p-8 text-center text-[13px] text-[#6B7280]">
                No feedback records match this filter. Submit feedback directly from any
                Workbench analysis result.
              </p>
            ) : (
              <table className="w-full text-left text-[12px]">
                <thead className="bg-[#F9FAFB] border-b border-[#E2E6EC] text-[11px] uppercase tracking-wide text-[#6B7280]">
                  <tr>
                    <th className="px-4 py-2.5">Type &amp; Excerpt</th>
                    <th className="px-4 py-2.5">Predicted / Expected</th>
                    <th className="px-4 py-2.5">Source</th>
                    <th className="px-4 py-2.5">State</th>
                    {isAdmin && <th className="px-4 py-2.5 text-right">Review Actions</th>}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F3F4F6]">
                  {feedbackItems.map((fb) => (
                    <tr key={fb.feedback_id}>
                      <td className="px-4 py-2.5 max-w-[300px]">
                        <div className="font-mono text-[11px] text-[#0F4C5C]">
                          {fb.feedback_type}
                        </div>
                        <div className="text-[#111827] truncate">{fb.request_excerpt_redacted}</div>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-[#374151]">
                        <div>pred: {fb.predicted_tool_id ?? '—'}</div>
                        <div>exp: {fb.expected_tool_id ?? '—'}</div>
                      </td>
                      <td className="px-4 py-2.5 text-[11px] text-[#6B7280]">
                        <div>{fb.source_kind}</div>
                        <div>human verified: {fb.is_human_verified ? 'yes' : 'no'}</div>
                      </td>
                      <td className="px-4 py-2.5">
                        <span
                          className={`inline-flex rounded border px-1.5 py-0.5 text-[11px] font-mono font-medium ${statusBadgeClasses(fb.review_state)}`}
                        >
                          {fb.review_state}
                        </span>
                      </td>
                      {isAdmin && (
                        <td className="px-4 py-2.5 text-right space-x-1.5 whitespace-nowrap">
                          {fb.review_state === 'submitted' && (
                            <>
                              <button
                                type="button"
                                disabled={busyAction === fb.feedback_id}
                                onClick={() =>
                                  void handleReviewFeedback(fb.feedback_id, 'accepted_correction')
                                }
                                className="rounded border border-[#A7F3D0] bg-[#ECFDF5] px-2 py-0.5 text-[11px] font-medium text-[#065F46] cursor-pointer"
                              >
                                Accept
                              </button>
                              <button
                                type="button"
                                disabled={busyAction === fb.feedback_id}
                                onClick={() => void handleReviewFeedback(fb.feedback_id, 'rejected')}
                                className="rounded border border-[#FECACA] bg-[#FEF2F2] px-2 py-0.5 text-[11px] font-medium text-[#991B1B] cursor-pointer"
                              >
                                Reject
                              </button>
                            </>
                          )}
                          {fb.review_state !== 'under_review' && fb.review_state !== 'submitted' && (
                            <button
                              type="button"
                              disabled={busyAction === fb.feedback_id}
                              onClick={() =>
                                void handleReviewFeedback(fb.feedback_id, 'under_review')
                              }
                              className="rounded border border-[#E2E6EC] bg-white px-2 py-0.5 text-[11px] font-medium text-[#374151] cursor-pointer"
                            >
                              Reopen
                            </button>
                          )}
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}

      {/* ---------------- MODEL REGISTRY TAB ---------------- */}
      {tab === 'models' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#E2E6EC] bg-white p-4">
            <div className="space-y-0.5">
              <div className="text-[11px] uppercase tracking-wide text-[#6B7280] font-medium">
                Active Serving Bundle
              </div>
              <div className="flex items-center gap-2">
                <GitBranch className="h-4 w-4 text-[#0F4C5C]" />
                <span className="font-mono text-[13px] font-semibold text-[#111827]">
                  {activeBundleId ?? '—'}
                </span>
              </div>
            </div>

            {isAdmin && rollbackTargetId && (
              <button
                type="button"
                onClick={() => setShowRollbackConfirm(true)}
                className="inline-flex items-center gap-1.5 rounded-md border border-[#FDE68A] bg-[#FFFBEB] px-3 py-1.5 text-[12px] font-semibold text-[#92400E] hover:bg-[#FEF3C7] cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Rollback to Previous Bundle
              </button>
            )}
          </div>

          {showRollbackConfirm && (
            <div className="rounded-lg border border-[#FDE68A] bg-[#FFFBEB] p-4 space-y-3">
              <div className="flex items-start gap-2 text-[12.5px] text-[#92400E]">
                <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                <div>
                  Confirm rollback to{' '}
                  <code className="font-mono font-semibold">{rollbackTargetId}</code>? Concurrent
                  inference requests will switch atomically after checksum verification.
                </div>
              </div>
              <input
                type="text"
                value={rollbackReason}
                onChange={(e) => setRollbackReason(e.target.value)}
                className="w-full rounded-md border border-[#FCD34D] bg-white px-2.5 py-1.5 text-[12px] text-[#111827]"
                placeholder="Rollback reason"
              />
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={busyAction === 'rollback'}
                  onClick={() => void handleRollback()}
                  className="rounded-md bg-[#92400E] px-3 py-1.5 text-[12px] font-semibold text-white hover:bg-[#78350F] cursor-pointer"
                >
                  Confirm Rollback
                </button>
                <button
                  type="button"
                  onClick={() => setShowRollbackConfirm(false)}
                  className="rounded-md border border-[#E2E6EC] bg-white px-3 py-1.5 text-[12px] font-medium text-[#374151] cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}

          <div className="rounded-lg border border-[#E2E6EC] bg-white overflow-x-auto">
            <table className="w-full text-left text-[12px]">
              <thead className="bg-[#F9FAFB] border-b border-[#E2E6EC] text-[11px] uppercase tracking-wide text-[#6B7280]">
                <tr>
                  <th className="px-4 py-2.5">Bundle</th>
                  <th className="px-4 py-2.5">Runtime / OOD</th>
                  <th className="px-4 py-2.5">Compatibility</th>
                  <th className="px-4 py-2.5">State</th>
                  {isAdmin && <th className="px-4 py-2.5 text-right">Lifecycle</th>}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F3F4F6]">
                {bundles.map((b) => (
                  <tr key={b.bundle_id}>
                    <td className="px-4 py-2.5">
                      <div className="font-mono text-[12px] font-semibold text-[#111827]">
                        {b.model_version}
                      </div>
                      <div className="font-mono text-[10.5px] text-[#6B7280]">{b.bundle_id}</div>
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[11px] text-[#4B5563]">
                      <div>{b.runtime_name}</div>
                      <div>{b.ood_signal}</div>
                    </td>
                    <td className="px-4 py-2.5">
                      <span
                        className={`inline-flex rounded border px-1.5 py-0.5 text-[11px] font-mono ${statusBadgeClasses(b.compatibility_status)}`}
                      >
                        {b.compatibility_status}
                      </span>
                    </td>
                    <td className="px-4 py-2.5">
                      <span
                        className={`inline-flex rounded border px-1.5 py-0.5 text-[11px] font-mono font-medium ${statusBadgeClasses(b.lifecycle_state)}`}
                      >
                        {b.lifecycle_state}
                      </span>
                    </td>
                    {isAdmin && (
                      <td className="px-4 py-2.5 text-right space-x-1.5 whitespace-nowrap">
                        <button
                          type="button"
                          disabled={busyAction === `val:${b.bundle_id}`}
                          onClick={() => void handleValidateBundle(b.bundle_id)}
                          className="rounded border border-[#E2E6EC] bg-white px-2 py-1 text-[11px] font-medium text-[#374151] hover:bg-[#F3F4F6] cursor-pointer"
                        >
                          Verify
                        </button>
                        {!b.is_active && b.compatibility_status === 'compatible' && (
                          <button
                            type="button"
                            disabled={busyAction === `act:${b.bundle_id}`}
                            onClick={() => void handleActivateBundle(b.bundle_id)}
                            className="rounded bg-[#0F4C5C] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#0B3A46] cursor-pointer"
                          >
                            Activate
                          </button>
                        )}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-lg border border-[#E2E6EC] bg-white p-4 space-y-2">
            <h3 className="text-[13px] font-semibold text-[#111827]">Lifecycle Event History</h3>
            <div className="space-y-1.5 text-[11.5px] font-mono">
              {events.slice(0, 10).map((ev) => (
                <div
                  key={ev.event_id}
                  className="flex flex-wrap items-center justify-between gap-2 border-b border-[#F3F4F6] pb-1.5"
                >
                  <div>
                    <span className="font-semibold text-[#0F4C5C]">{ev.event_type}</span>{' '}
                    <span className="text-[#111827]">{ev.bundle_id}</span>{' '}
                    <span className="text-[#6B7280]">
                      ({ev.from_state ?? 'none'} → {ev.to_state})
                    </span>
                  </div>
                  <div className="text-[#6B7280]">
                    by {ev.actor_id}
                    {ev.duration_ms !== null ? ` · ${ev.duration_ms.toFixed(1)} ms` : ''}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
