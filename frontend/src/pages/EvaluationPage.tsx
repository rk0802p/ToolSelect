import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, CheckCircle2, Info } from 'lucide-react';
import { StatusPill } from '../components/StatusPill';

interface EvalSummary {
  schema_version: string;
  generated_from: string;
  completed_at_utc: string;
  disclosures: Record<string, unknown>;
  primary_frozen_config: {
    candidate_id: string;
    runtime: string;
    prune_unused_ood_features: boolean;
    extractor: string;
    target_far_from_policy: number;
  };
  dataset_summary: {
    name: string;
    total_records: number;
    tool_count: number;
    domain_count: number;
    test_split_counts: {
      total: number;
      supported: number;
      non_supported: number;
      label_type_counts: Record<string, number>;
    };
  };
  closed_set_classification_test: Record<
    string,
    {
      n_supported: number;
      accuracy: number;
      macro_f1: number;
      weighted_f1?: number;
      top_3_accuracy: number;
      mrr: number;
      family: string;
      macro_f1_ci95?: { low: number; high: number };
    }
  >;
  calibration_test: Record<
    string,
    {
      calibrator_method: string;
      temperature?: number;
      before: { nll: number; brier: number; ece: number; mce: number };
      after: { nll: number; brier: number; ece: number; mce: number };
    }
  >;
  ood_and_selective_test: Record<
    string,
    {
      primary_signal: string;
      frozen_ood_threshold: number;
      primary_ood_metrics: {
        auroc: number;
        auprc_supported: number;
        fpr_at_95_tpr: number;
      };
      selective_metrics: {
        n_total: number;
        n_supported: number;
        n_non_supported: number;
        n_accepted: number;
        n_accepted_correct: number;
        n_accepted_non_supported: number;
        overall_coverage: number;
        supported_coverage: number;
        selective_accuracy: number;
        selective_risk: number;
        unsupported_acceptance_rate_far: number;
      };
    }
  >;
  retrieval_and_ranking_test: {
    methods: Record<
      string,
      {
        n: number;
        recall_at_1: number;
        recall_at_3: number;
        recall_at_5: number;
        recall_at_10: number;
        mrr: number;
        ndcg_at_3?: number;
      }
    >;
    rankers: Record<
      string,
      {
        n?: number;
        recall_at_1?: number;
        recall_at_3?: number;
        mrr?: number;
      }
    >;
  };
  argument_extraction_test: {
    n_total_records: number;
    n_supported_records: number;
    n_with_non_null_expected_args: number;
    n_missing_arguments_labeled: number;
    deterministic_schema_v1: {
      oracle_tool: {
        missing_arg_detection: {
          tp: number;
          fn_incorrectly_accepted: number;
          fp_conservative_clarify: number;
          tn: number;
          accuracy: number;
        };
      };
    };
  };
  ai_challenge_benchmark_separate: {
    n_total: number;
    n_supported: number;
    label_type_counts: Record<string, number>;
    difficulty_counts: Record<string, number>;
    policy_results: Record<
      string,
      {
        supported_accuracy: number;
        supported_macro_f1: number;
        primary_signal: string;
        ood_auroc: number;
        selective_metrics: {
          n_total: number;
          n_non_supported: number;
          n_accepted_non_supported: number;
          supported_coverage: number;
          overall_coverage: number;
          selective_accuracy: number;
          unsupported_acceptance_rate_far: number;
        };
      }
    >;
  };
  robustness_suite: {
    n_dev_single_tool_sample: number;
    baseline_accuracy: number;
    meaning_preserving_perturbations: Record<
      string,
      { accuracy: number; accuracy_delta: number; pred_flip_rate: number; decision_flip_rate: number }
    >;
    safety_and_edge_probes?: Record<string, unknown>;
  };
  onnx_fp32_parity_test: Record<
    string,
    { max_abs_diff: number; mean_abs_diff: number; top1_agreement: number; batch_ms: number; model_bytes: number }
  >;
  execution_reliability: {
    checks: Record<string, boolean>;
    all_passed: boolean;
    audit_event_count: number;
    read_execution_latency_ms: { n: number; p50_ms: number; p95_ms: number };
  };
  phase14_optimization: {
    evaluation_split: string;
    n_dev_samples: number;
    benchmarks: {
      api_before_no_pruning: {
        startup_total_ms: number;
        rss_delta_mb: number;
        classify: { p50_ms: number; p95_ms: number };
        propose: { p50_ms: number; p95_ms: number };
        concurrent_propose_rps: number;
      };
      api_after_pruned: {
        startup_total_ms: number;
        rss_delta_mb: number;
        classify: { p50_ms: number; p95_ms: number };
        propose: { p50_ms: number; p95_ms: number };
        concurrent_propose_rps: number;
      };
    };
  };
}

type EvalTab = 'overview' | 'classification' | 'ood' | 'retrieval' | 'optimization';

const TABS: Array<{ id: EvalTab; label: string }> = [
  { id: 'overview', label: 'Overview & Limitations' },
  { id: 'classification', label: 'Classification' },
  { id: 'ood', label: 'Calibration & OOD' },
  { id: 'retrieval', label: 'Retrieval & Extraction' },
  { id: 'optimization', label: 'Optimization & Robustness' },
];

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export function EvaluationPage() {
  const [data, setData] = useState<EvalSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<EvalTab>('overview');

  useEffect(() => {
    let cancelled = false;
    void fetch('/data/evaluation_summary.json')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<EvalSummary>;
      })
      .then((json) => {
        if (!cancelled) setData(json);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load evaluation summary.');
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (error) {
    return (
      <div className="panel p-6 text-[12.5px] text-[#991B1B] bg-[#FEF2F2] border-[#FECACA]">
        Could not load frozen aggregate evaluation data: {error}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="panel p-8 text-center text-[12.5px] text-[#6B7280]">
        Loading verified Phase 14–15 aggregate evaluation metrics…
      </div>
    );
  }

  const primaryId = data.primary_frozen_config.candidate_id;
  const primaryClf = data.closed_set_classification_test[primaryId];
  const primaryOod = data.ood_and_selective_test[primaryId];
  const primaryChallenge = data.ai_challenge_benchmark_separate.policy_results[primaryId];

  const clfChartData = Object.entries(data.closed_set_classification_test).map(([id, m]) => ({
    name: id.replace('__seed202', '').replace('_wordchar_c10_bal', ' (sparse)').replace('_wordchar_c1_hinge', ' (SVM)'),
    fullId: id,
    accuracy: Number((m.accuracy * 100).toFixed(2)),
    macroF1: Number((m.macro_f1 * 100).toFixed(2)),
    mrr: Number((m.mrr * 100).toFixed(2)),
  }));

  const calibChartData = Object.entries(data.calibration_test).map(([id, m]) => ({
    name: id.replace('__seed202', ''),
    eceBefore: Number(m.before.ece.toFixed(4)),
    eceAfter: Number(m.after.ece.toFixed(4)),
    nllBefore: Number(m.before.nll.toFixed(3)),
    nllAfter: Number(m.after.nll.toFixed(3)),
  }));

  const testVsChallengeData = [
    {
      metric: 'Supported Acc',
      test: Number((primaryClf.accuracy * 100).toFixed(1)),
      challenge: Number((primaryChallenge.supported_accuracy * 100).toFixed(1)),
    },
    {
      metric: 'OOD AUROC',
      test: Number((primaryOod.primary_ood_metrics.auroc * 100).toFixed(1)),
      challenge: Number((primaryChallenge.ood_auroc * 100).toFixed(1)),
    },
    {
      metric: 'Supported Cov.',
      test: Number((primaryOod.selective_metrics.supported_coverage * 100).toFixed(1)),
      challenge: Number((primaryChallenge.selective_metrics.supported_coverage * 100).toFixed(1)),
    },
    {
      metric: 'Selective Acc',
      test: Number((primaryOod.selective_metrics.selective_accuracy * 100).toFixed(1)),
      challenge: Number((primaryChallenge.selective_metrics.selective_accuracy * 100).toFixed(1)),
    },
    {
      metric: 'False Accept (FAR)',
      test: Number((primaryOod.selective_metrics.unsupported_acceptance_rate_far * 100).toFixed(1)),
      challenge: Number((primaryChallenge.selective_metrics.unsupported_acceptance_rate_far * 100).toFixed(1)),
    },
  ];

  const retChartData = Object.entries(data.retrieval_and_ranking_test.methods).map(([id, m]) => ({
    name: id,
    r1: Number((m.recall_at_1 * 100).toFixed(1)),
    r3: Number((m.recall_at_3 * 100).toFixed(1)),
    r10: Number((m.recall_at_10 * 100).toFixed(1)),
  }));

  const p14Before = data.phase14_optimization.benchmarks.api_before_no_pruning;
  const p14After = data.phase14_optimization.benchmarks.api_after_pruned;
  const optChartData = [
    { metric: 'Classify p50 (ms)', before: p14Before.classify.p50_ms, after: p14After.classify.p50_ms },
    { metric: 'Proposal p50 (ms)', before: p14Before.propose.p50_ms, after: p14After.propose.p50_ms },
    { metric: 'Proposal p95 (ms)', before: p14Before.propose.p95_ms, after: p14After.propose.p95_ms },
  ];

  const missingDet = data.argument_extraction_test.deterministic_schema_v1.oracle_tool.missing_arg_detection;

  return (
    <div className="space-y-4">
      {/* Sub-navigation */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E6EC] pb-2">
        <div className="flex flex-wrap gap-1" role="tablist" aria-label="Evaluation sections">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tab === t.id}
              onClick={() => setTab(t.id)}
              className={`rounded-md px-3 py-1.5 text-[12.5px] font-medium cursor-pointer transition-colors ${
                tab === t.id
                  ? 'bg-[#0F4C5C] text-white'
                  : 'text-[#4B5563] hover:bg-[#E5E7EB] hover:text-[#111827]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
        <StatusPill tone="neutral">Frozen Aggregate Data · Phase 14–15</StatusPill>
      </div>

      {/* Overview */}
      {tab === 'overview' && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="panel p-3.5">
              <div className="text-[10.5px] uppercase tracking-wider text-[#6B7280] font-medium">Dataset Records</div>
              <div className="mono-num text-[20px] font-semibold text-[#111827] mt-0.5">
                {data.dataset_summary.total_records.toLocaleString()}
              </div>
              <div className="text-[11px] text-[#6B7280]">{data.dataset_summary.name} · synthetic</div>
            </div>
            <div className="panel p-3.5">
              <div className="text-[10.5px] uppercase tracking-wider text-[#6B7280] font-medium">Primary SVM Acc</div>
              <div className="mono-num text-[20px] font-semibold text-[#0F4C5C] mt-0.5">
                {pct(primaryClf.accuracy)}
              </div>
              <div className="text-[11px] text-[#6B7280]">Macro F1 {primaryClf.macro_f1.toFixed(4)} (n={primaryClf.n_supported})</div>
            </div>
            <div className="panel p-3.5">
              <div className="text-[10.5px] uppercase tracking-wider text-[#6B7280] font-medium">Selective Accuracy</div>
              <div className="mono-num text-[20px] font-semibold text-[#0F766E] mt-0.5">
                {pct(primaryOod.selective_metrics.selective_accuracy)}
              </div>
              <div className="text-[11px] text-[#6B7280]">
                {primaryOod.selective_metrics.n_accepted_correct}/{primaryOod.selective_metrics.n_accepted} ·{' '}
                {pct(primaryOod.selective_metrics.supported_coverage)} sup. cov.
              </div>
            </div>
            <div className="panel p-3.5">
              <div className="text-[10.5px] uppercase tracking-wider text-[#6B7280] font-medium">False Accept (Test / Chal.)</div>
              <div className="mono-num text-[20px] font-semibold text-[#B45309] mt-0.5">
                {primaryOod.selective_metrics.n_accepted_non_supported}/{primaryOod.selective_metrics.n_non_supported}{' '}
                <span className="text-[#9CA3AF] font-normal">/</span>{' '}
                {primaryChallenge.selective_metrics.n_accepted_non_supported}/{primaryChallenge.selective_metrics.n_non_supported}
              </div>
              <div className="text-[11px] text-[#6B7280]">Separate benchmarks</div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="panel p-4 space-y-2.5">
              <div className="flex items-center gap-2 text-[13px] font-semibold text-[#111827]">
                <Info className="h-4 w-4 text-[#0F4C5C]" />
                Frozen Primary Configuration
              </div>
              <dl className="grid grid-cols-2 gap-y-2 gap-x-4 text-[12px]">
                <div>
                  <dt className="text-[#6B7280] text-[11px]">Primary Model</dt>
                  <dd className="font-mono font-medium text-[#111827]">{data.primary_frozen_config.candidate_id}</dd>
                </div>
                <div>
                  <dt className="text-[#6B7280] text-[11px]">Runtime</dt>
                  <dd className="font-mono font-medium text-[#111827]">{data.primary_frozen_config.runtime}</dd>
                </div>
                <div>
                  <dt className="text-[#6B7280] text-[11px]">OOD Feature Pruning</dt>
                  <dd className="font-mono font-medium text-[#111827]">
                    {data.primary_frozen_config.prune_unused_ood_features ? 'Enabled (neg_entropy only)' : 'Disabled'}
                  </dd>
                </div>
                <div>
                  <dt className="text-[#6B7280] text-[11px]">Extractor</dt>
                  <dd className="font-mono font-medium text-[#111827]">{data.primary_frozen_config.extractor}</dd>
                </div>
              </dl>
              <div className="border-t border-[#E2E6EC] pt-2.5 flex items-center gap-2 text-[11.5px] text-[#065F46]">
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                Zero post-test model tuning or threshold adjustments performed.
              </div>
            </div>

            <div className="panel p-4 space-y-2 border-[#FDE68A] bg-[#FFFBEB]/60">
              <div className="flex items-center gap-2 text-[13px] font-semibold text-[#92400E]">
                <AlertTriangle className="h-4 w-4" />
                Honest Disclosures &amp; Known Limitations
              </div>
              <ul className="list-disc pl-5 space-y-1 text-[12px] text-[#78350F] leading-snug">
                <li>
                  All <strong>6,215</strong> dataset records are synthetic / AI-assisted without human verification.
                </li>
                <li>
                  Test supported-request coverage is conservative at{' '}
                  <strong>{pct(primaryOod.selective_metrics.supported_coverage)}</strong> (overall coverage{' '}
                  {pct(primaryOod.selective_metrics.overall_coverage)}).
                </li>
                <li>
                  On the separate 240-record AI-authored challenge benchmark, primary SVM accepted{' '}
                  <strong>
                    {primaryChallenge.selective_metrics.n_accepted_non_supported}/
                    {primaryChallenge.selective_metrics.n_non_supported}
                  </strong>{' '}
                  non-supported requests ({pct(primaryChallenge.selective_metrics.unsupported_acceptance_rate_far)} FAR).
                </li>
                <li>
                  The held-out test split has <strong>0</strong> non-null <code className="font-mono">expected_arguments</code>{' '}
                  labels, so held-out extraction F1 is not measured.
                </li>
                <li>Local CPU benchmarks are not production hosting capacity claims.</li>
              </ul>
            </div>
          </div>

          <div className="panel p-4">
            <h3 className="text-[12.5px] font-semibold text-[#111827] mb-2">
              Held-Out Test Split Composition (n={data.dataset_summary.test_split_counts.total})
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
              {Object.entries(data.dataset_summary.test_split_counts.label_type_counts).map(([label, count]) => (
                <div key={label} className="panel-subtle px-3 py-2">
                  <div className="font-mono text-[11px] text-[#6B7280]">{label}</div>
                  <div className="mono-num text-[16px] font-semibold text-[#111827]">{count}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Classification */}
      {tab === 'classification' && (
        <div className="space-y-4">
          <div className="panel p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div>
                <h2 className="text-[13.5px] font-semibold text-[#111827]">
                  Closed-Set Classification on Held-Out Test (Supported Only, n={primaryClf.n_supported})
                </h2>
                <p className="text-[11.5px] text-[#6B7280]">
                  Accuracy and Macro F1 across classical sparse, dense embedding, and PyTorch neural baselines.
                </p>
              </div>
              <StatusPill tone="brand">Primary frozen: {primaryId}</StatusPill>
            </div>
            <div className="h-96 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={clfChartData} margin={{ top: 8, right: 16, left: 0, bottom: 88 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E6EC" />
                  <XAxis
                    dataKey="name"
                    angle={-32}
                    textAnchor="end"
                    interval={0}
                    height={80}
                    tick={{ fontSize: 10.5, fill: '#374151' }}
                  />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: '#4B5563' }} />
                  <Tooltip />
                  <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="accuracy" name="Accuracy (%)" fill="#0F4C5C" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="macroF1" name="Macro F1 (%)" fill="#0F766E" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="panel overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[12px]">
                <thead>
                  <tr className="border-b border-[#E2E6EC] bg-[#F9FAFB] text-[10.5px] font-semibold uppercase tracking-wide text-[#6B7280]">
                    <th className="px-4 py-2.5">Model ID</th>
                    <th className="px-3 py-2.5">Family</th>
                    <th className="px-3 py-2.5 text-right">Accuracy</th>
                    <th className="px-3 py-2.5 text-right">Macro F1</th>
                    <th className="px-3 py-2.5 text-right">Top-3</th>
                    <th className="px-4 py-2.5 text-right">MRR</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E6EC]">
                  {Object.entries(data.closed_set_classification_test).map(([id, m]) => (
                    <tr key={id} className={id === primaryId ? 'bg-[#EBF4F6]/60' : 'bg-white'}>
                      <td className="px-4 py-2 font-mono text-[11.5px] font-medium text-[#111827]">
                        {id}
                        {id === primaryId && (
                          <StatusPill tone="brand" className="ml-2">
                            primary
                          </StatusPill>
                        )}
                      </td>
                      <td className="px-3 py-2 text-[#4B5563]">{m.family}</td>
                      <td className="px-3 py-2 text-right mono-num">{m.accuracy.toFixed(4)}</td>
                      <td className="px-3 py-2 text-right mono-num">{m.macro_f1.toFixed(4)}</td>
                      <td className="px-3 py-2 text-right mono-num">{m.top_3_accuracy.toFixed(4)}</td>
                      <td className="px-4 py-2 text-right mono-num">{m.mrr.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Calibration & OOD */}
      {tab === 'ood' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="panel p-4">
            <h2 className="text-[13.5px] font-semibold text-[#111827]">
              Calibration Error (ECE) Before vs After Temperature Scaling
            </h2>
            <p className="text-[11.5px] text-[#6B7280] mb-3">
              Lower is better. Measured on held-out supported test records.
            </p>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={calibChartData} margin={{ top: 8, right: 12, left: 0, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E6EC" />
                  <XAxis dataKey="name" tick={{ fontSize: 10.5, fill: '#374151' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#4B5563' }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="eceBefore" name="ECE Before" fill="#94A3B8" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="eceAfter" name="ECE After" fill="#0F4C5C" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="panel p-4">
            <h2 className="text-[13.5px] font-semibold text-[#111827]">
              Primary SVM: Held-Out Test vs Separate AI Challenge
            </h2>
            <p className="text-[11.5px] text-[#6B7280] mb-3">
              Test (n=635) and AI-authored challenge (n=240) are evaluated strictly separately.
            </p>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={testVsChallengeData} margin={{ top: 8, right: 12, left: 0, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E6EC" />
                  <XAxis dataKey="metric" tick={{ fontSize: 10.5, fill: '#374151' }} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: '#4B5563' }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="test" name="Test (n=635)" fill="#0F766E" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="challenge" name="AI Challenge (n=240)" fill="#B45309" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Retrieval & Extraction */}
      {tab === 'retrieval' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-8 panel p-4">
            <h2 className="text-[13.5px] font-semibold text-[#111827]">
              Known-Tool Retrieval on Held-Out Test (n={primaryClf.n_supported})
            </h2>
            <p className="text-[11.5px] text-[#6B7280] mb-3">
              Recall@1, Recall@3, and Recall@10 across lexical, dense MiniLM, and hybrid retrieval methods.
            </p>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={retChartData} margin={{ top: 8, right: 12, left: 0, bottom: 28 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E6EC" />
                  <XAxis dataKey="name" angle={-18} textAnchor="end" interval={0} tick={{ fontSize: 10.5, fill: '#374151' }} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: '#4B5563' }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
                  <Bar dataKey="r1" name="Recall@1 (%)" fill="#0F4C5C" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="r3" name="Recall@3 (%)" fill="#0F766E" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="r10" name="Recall@10 (%)" fill="#64748B" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="lg:col-span-4 panel p-4 space-y-3 text-[12px]">
            <h2 className="text-[13.5px] font-semibold text-[#111827]">
              Argument Extraction &amp; Missing-Arg Detection
            </h2>
            <div className="rounded-md border border-[#FDE68A] bg-[#FFFBEB] p-2.5 text-[11.5px] text-[#92400E]">
              Held-out test contains <strong>{data.argument_extraction_test.n_with_non_null_expected_args}</strong>{' '}
              non-null <code className="font-mono">expected_arguments</code> records. Held-out extraction F1 is
              therefore <strong>not measured</strong>.
            </div>
            <dl className="space-y-1.5 text-[12px]">
              <div className="flex justify-between">
                <dt className="text-[#6B7280]">Missing-arg labeled records</dt>
                <dd className="mono-num font-semibold">{data.argument_extraction_test.n_missing_arguments_labeled}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#6B7280]">Detection accuracy</dt>
                <dd className="mono-num font-semibold">{pct(missingDet.accuracy)}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#6B7280]">True positives (caught)</dt>
                <dd className="mono-num text-[#065F46]">{missingDet.tp}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#6B7280]">False negatives (missed)</dt>
                <dd className="mono-num text-[#991B1B]">{missingDet.fn_incorrectly_accepted}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#6B7280]">False positives (conservative clarify)</dt>
                <dd className="mono-num text-[#92400E]">{missingDet.fp_conservative_clarify}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#6B7280]">True negatives</dt>
                <dd className="mono-num">{missingDet.tn}</dd>
              </div>
            </dl>
          </div>
        </div>
      )}

      {/* Optimization & Robustness */}
      {tab === 'optimization' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-6 panel p-4 space-y-3">
            <div>
              <h2 className="text-[13.5px] font-semibold text-[#111827]">
                Phase 14 OOD Feature Pruning Latency (dev, n={data.phase14_optimization.n_dev_samples})
              </h2>
              <p className="text-[11.5px] text-[#6B7280]">
                Skipping unused MiniLM embeddings on <code className="font-mono">neg_entropy</code> sparse SVM path.
                Local benchmark only.
              </p>
            </div>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={optChartData} margin={{ top: 8, right: 12, left: 0, bottom: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E6EC" />
                  <XAxis dataKey="metric" tick={{ fontSize: 11, fill: '#374151' }} />
                  <YAxis unit=" ms" tick={{ fontSize: 11, fill: '#4B5563' }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="before" name="Before (no pruning)" fill="#94A3B8" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="after" name="After (pruned)" fill="#0F766E" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="grid grid-cols-3 gap-2 text-center text-[11.5px] border-t border-[#E2E6EC] pt-3">
              <div>
                <div className="text-[#6B7280]">RSS Delta</div>
                <div className="mono-num font-semibold text-[#0F766E]">
                  {p14Before.rss_delta_mb.toFixed(1)} → {p14After.rss_delta_mb.toFixed(1)} MiB
                </div>
              </div>
              <div>
                <div className="text-[#6B7280]">Throughput</div>
                <div className="mono-num font-semibold text-[#0F4C5C]">
                  {p14Before.concurrent_propose_rps} → {p14After.concurrent_propose_rps} req/s
                </div>
              </div>
              <div>
                <div className="text-[#6B7280]">Startup</div>
                <div className="mono-num font-semibold text-[#111827]">
                  {p14Before.startup_total_ms.toFixed(0)} → {p14After.startup_total_ms.toFixed(0)} ms
                </div>
              </div>
            </div>
          </div>

          <div className="lg:col-span-6 space-y-4">
            <div className="panel p-4">
              <h2 className="text-[13.5px] font-semibold text-[#111827] mb-2">
                Meaning-Preserving Perturbation Robustness (dev sample n={data.robustness_suite.n_dev_single_tool_sample})
              </h2>
              <table className="w-full text-left border-collapse text-[12px]">
                <thead>
                  <tr className="border-b border-[#E2E6EC] text-[10.5px] uppercase text-[#6B7280]">
                    <th className="py-1.5">Perturbation</th>
                    <th className="py-1.5 text-right">Accuracy</th>
                    <th className="py-1.5 text-right">Delta</th>
                    <th className="py-1.5 text-right">Pred Flip</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E6EC]">
                  {Object.entries(data.robustness_suite.meaning_preserving_perturbations).map(([k, v]) => (
                    <tr key={k}>
                      <td className="py-1.5 font-mono text-[11.5px]">{k}</td>
                      <td className="py-1.5 text-right mono-num">{pct(v.accuracy)}</td>
                      <td className="py-1.5 text-right mono-num">
                        {v.accuracy_delta >= 0 ? '+' : ''}
                        {(v.accuracy_delta * 100).toFixed(2)}%
                      </td>
                      <td className="py-1.5 text-right mono-num">{pct(v.pred_flip_rate)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="panel p-4">
              <h2 className="text-[13.5px] font-semibold text-[#111827] mb-2">
                ONNX FP32 Parity Checks (Phase 15)
              </h2>
              <div className="space-y-2 text-[11.5px]">
                {Object.entries(data.onnx_fp32_parity_test).map(([k, v]) => (
                  <div key={k} className="panel-subtle px-3 py-2 flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono font-medium text-[#111827]">{k}</span>
                    <span className="mono-num text-[#065F46]">
                      top-1 {(v.top1_agreement * 100).toFixed(0)}% · max |diff| {v.max_abs_diff.toExponential(2)} · {v.batch_ms} ms
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
