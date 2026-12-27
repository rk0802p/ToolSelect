import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';

const mockReadiness = {
  ready: true,
  app_version: '0.1.0',
  api_version: 'v1',
  catalog_version: '2.0.0',
  catalog_hash: 'abc123',
  components: {
    catalog: { status: 'loaded', detail: null },
    classifier: { status: 'loaded', detail: null },
    sandbox_db: { status: 'loaded', detail: null },
  },
};

const mockMeta = {
  app_version: '0.1.0',
  api_version: 'v1',
  catalog_id: 'toolselect_catalog',
  catalog_version: '2.0.0',
  catalog_hash: 'abc123',
  tool_count: 2,
  active_model_version: 'svm_wordchar_c1_hinge',
  active_policy_version: 'phase9_v1',
  active_runtime: 'native_sklearn',
  ood_mode: 'uncertainty_only_sparse',
  requires_embeddings: false,
  embeddings_loaded: false,
  retrieval_available: true,
  extraction_method: 'deterministic_schema_v1',
  sandbox_schema_version: 1,
  admin_endpoints_enabled: false,
  supported_roles: ['admin', 'viewer'],
  startup_ms: 420.5,
};

const mockTools = {
  api_version: 'v1',
  catalog_version: '2.0.0',
  total: 2,
  offset: 0,
  limit: 100,
  tools: [
    {
      tool_id: 'finance_search_invoices',
      domain: 'finance',
      summary: 'Search invoices by status, customer, and currency.',
      risk_level: 'low',
      confirmation_policy: 'never',
      required_permissions: ['finance:invoices:read'],
      availability: 'available',
      executable_in_sandbox: true,
    },
    {
      tool_id: 'commerce_cancel_order',
      domain: 'commerce',
      summary: 'Cancel an existing order in the sandbox.',
      risk_level: 'high',
      confirmation_policy: 'always',
      required_permissions: ['commerce:orders:cancel'],
      availability: 'available',
      executable_in_sandbox: true,
    },
  ],
};

const mockRequirements = {
  api_version: 'v1',
  tool_id: 'commerce_cancel_order',
  domain: 'commerce',
  risk_level: 'high',
  confirmation_policy: 'always',
  required_permissions: ['commerce:orders:cancel'],
  required_arguments: ['order_id'],
  optional_arguments: ['reason'],
  conditional_requirements: [],
  argument_schema: {
    type: 'object',
    properties: {
      order_id: { type: 'string', description: 'Order identifier' },
      reason: { type: 'string', description: 'Cancellation reason' },
    },
    required: ['order_id'],
  },
  executable_in_sandbox: true,
};

const mockCancelDetail = {
  api_version: 'v1',
  tool: {
    tool_id: 'commerce_cancel_order',
    domain: 'commerce',
    description: 'Cancel an existing order in the sandbox.',
    risk_level: 'high',
    confirmation_policy: 'always',
    required_permissions: ['commerce:orders:cancel'],
    availability: 'available',
    input_schema: mockRequirements.argument_schema,
    executable_in_sandbox: true,
  },
};

const mockEvalSummary = {
  schema_version: '1.0.0',
  generated_from: 'test',
  completed_at_utc: '2026-12-27T00:00:00Z',
  disclosures: {},
  primary_frozen_config: {
    candidate_id: 'svm_wordchar_c1_hinge',
    runtime: 'native_sklearn',
    prune_unused_ood_features: true,
    extractor: 'deterministic_schema_v1',
    target_far_from_policy: 0.1,
  },
  dataset_summary: {
    name: 'dataset-v1.3-draft',
    total_records: 6215,
    tool_count: 30,
    domain_count: 6,
    test_split_counts: {
      total: 635,
      supported: 483,
      non_supported: 152,
      label_type_counts: { single_tool: 425, unsupported: 64 },
    },
  },
  closed_set_classification_test: {
    svm_wordchar_c1_hinge: {
      n_supported: 483,
      accuracy: 0.9151,
      macro_f1: 0.8935,
      top_3_accuracy: 1.0,
      mrr: 0.9527,
      family: 'classical_sparse',
    },
  },
  calibration_test: {
    svm_wordchar_c1_hinge: {
      calibrator_method: 'temperature_scaling',
      before: { nll: 2.19, brier: 0.8, ece: 0.79, mce: 0.81 },
      after: { nll: 0.34, brier: 0.13, ece: 0.049, mce: 0.69 },
    },
  },
  ood_and_selective_test: {
    svm_wordchar_c1_hinge: {
      primary_signal: 'neg_entropy',
      frozen_ood_threshold: -0.005,
      primary_ood_metrics: { auroc: 0.892, auprc_supported: 0.965, fpr_at_95_tpr: 0.513 },
      selective_metrics: {
        n_total: 635,
        n_supported: 483,
        n_non_supported: 152,
        n_accepted: 208,
        n_accepted_correct: 208,
        n_accepted_non_supported: 0,
        overall_coverage: 0.3276,
        supported_coverage: 0.4306,
        selective_accuracy: 1.0,
        selective_risk: 0.0,
        unsupported_acceptance_rate_far: 0.0,
      },
    },
  },
  retrieval_and_ranking_test: {
    methods: {
      tfidf_wordchar: { n: 483, recall_at_1: 0.8, recall_at_3: 0.95, recall_at_5: 0.97, recall_at_10: 0.99, mrr: 0.88 },
    },
    rankers: {},
  },
  argument_extraction_test: {
    n_total_records: 635,
    n_supported_records: 483,
    n_with_non_null_expected_args: 0,
    n_missing_arguments_labeled: 58,
    deterministic_schema_v1: {
      oracle_tool: {
        missing_arg_detection: { tp: 52, fn_incorrectly_accepted: 6, fp_conservative_clarify: 113, tn: 312, accuracy: 0.7536 },
      },
    },
  },
  ai_challenge_benchmark_separate: {
    n_total: 240,
    n_supported: 158,
    label_type_counts: { single_tool: 126 },
    difficulty_counts: { standard: 131 },
    policy_results: {
      svm_wordchar_c1_hinge: {
        supported_accuracy: 0.9367,
        supported_macro_f1: 0.9353,
        primary_signal: 'neg_entropy',
        ood_auroc: 0.834,
        selective_metrics: {
          n_total: 240,
          n_non_supported: 82,
          n_accepted_non_supported: 10,
          supported_coverage: 0.5886,
          overall_coverage: 0.4292,
          selective_accuracy: 0.8932,
          unsupported_acceptance_rate_far: 0.122,
        },
      },
    },
  },
  robustness_suite: {
    n_dev_single_tool_sample: 150,
    baseline_accuracy: 0.72,
    meaning_preserving_perturbations: {
      uppercase: { accuracy: 0.72, accuracy_delta: 0.0, pred_flip_rate: 0.0, decision_flip_rate: 0.0 },
    },
  },
  onnx_fp32_parity_test: {
    dense_lr_c10_bal_onnx_fp32: { max_abs_diff: 7.7e-7, mean_abs_diff: 9e-9, top1_agreement: 1.0, batch_ms: 0.8, model_bytes: 46419 },
  },
  execution_reliability: {
    checks: { authorized_read_ok: true },
    all_passed: true,
    audit_event_count: 10,
    read_execution_latency_ms: { n: 30, p50_ms: 8.8, p95_ms: 16.2 },
  },
  phase14_optimization: {
    evaluation_split: 'dev',
    n_dev_samples: 616,
    benchmarks: {
      api_before_no_pruning: { startup_total_ms: 1055, rss_delta_mb: 128.5, classify: { p50_ms: 41.4, p95_ms: 45.5 }, propose: { p50_ms: 43.1, p95_ms: 46.7 }, concurrent_propose_rps: 24.1 },
      api_after_pruned: { startup_total_ms: 603, rss_delta_mb: 32.5, classify: { p50_ms: 4.9, p95_ms: 7.0 }, propose: { p50_ms: 5.3, p95_ms: 6.4 }, concurrent_propose_rps: 207.9 },
    },
  },
};

function makeResponse(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('ToolSelect Workbench App', () => {
  beforeEach(() => {
    sessionStorage.clear();
    vi.restoreAllMocks();
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url.endsWith('/health/ready')) return makeResponse(mockReadiness);
      if (url.endsWith('/api/v1/meta')) return makeResponse(mockMeta);
      if (url.includes('/api/v1/catalog/tools/commerce_cancel_order/requirements')) return makeResponse(mockRequirements);
      if (url.includes('/api/v1/catalog/tools/finance_search_invoices/requirements')) return makeResponse(mockRequirements);
      if (url.includes('/api/v1/catalog/tools/commerce_cancel_order')) return makeResponse(mockCancelDetail);
      if (url.includes('/api/v1/catalog/tools/finance_search_invoices')) return makeResponse(mockCancelDetail);
      if (url.includes('/api/v1/catalog/meta')) {
        return makeResponse({
          api_version: 'v1',
          catalog_id: 'toolselect_catalog',
          catalog_version: '2.0.0',
          catalog_hash: 'abc123',
          tool_count: 2,
          executable_count: 2,
          domains: { finance: 1, commerce: 1 },
          risk_levels: { low: 1, high: 1 },
        });
      }
      if (url.includes('/api/v1/catalog/tools')) return makeResponse(mockTools);
      if (url.endsWith('/api/v1/inference/propose')) {
        return makeResponse({
          api_version: 'v1',
          correlation_id: 'req_test_1',
          model_version: 'svm_wordchar_c1_hinge',
          policy_version: 'phase9_v1',
          latency_ms: 5.2,
          execution_authorized: false,
          proposal: {
            request_text: 'Cancel order ORD-1001',
            decision_type: 'route',
            selected_tool: 'commerce_cancel_order',
            calibrated_confidence: 0.96,
            routing_reason_code: 'accepted_above_threshold',
            routing_reason_detail: 'Accepted by frozen sparse SVM policy.',
            candidate_tools: [
              { tool_id: 'commerce_cancel_order', calibrated_prob: 0.96 },
              { tool_id: 'finance_search_invoices', calibrated_prob: 0.04 },
            ],
            extraction_performed: true,
            extraction: {
              tool_id: 'commerce_cancel_order',
              extraction_method: 'deterministic_schema_v1',
              status: 'complete',
              raw_arguments: { order_id: 'ORD-1001' },
              normalized_arguments: { order_id: 'ORD-1001' },
              evidence: [
                {
                  field_name: 'order_id',
                  source_text: 'ORD-1001',
                  char_start: 13,
                  char_end: 21,
                  original_value: 'ORD-1001',
                  normalized_value: 'ORD-1001',
                  method: 'regex_id',
                  confidence: 0.99,
                  uncertainty_note: null,
                },
              ],
              missing_fields: [],
              missing_any_of: [],
              conflicts: [],
              unresolved_relative_dates: [],
              unsupported_mentions: [],
              clarification_questions: [],
              validation: {
                tool_id: 'commerce_cancel_order',
                is_valid: true,
                is_execution_ready: true,
                missing_required: [],
                missing_any_of: [],
                unknown_fields: [],
                issues: [],
                execution_authorized: false,
                note: 'Schema valid.',
              },
              execution_authorized: false,
            },
            proposal_status: 'ready_for_auth',
            clarification_questions: [],
            execution_ready_proposal: true,
            execution_authorized: false,
            is_dynamic_catalog_tool: false,
          },
        });
      }
      if (url.endsWith('/api/v1/execution/execute')) {
        return makeResponse(
          {
            api_version: 'v1',
            result: {
              status: 'confirmation_required',
              correlation_id: 'req_exec_1',
              tool_id: 'commerce_cancel_order',
              sandbox_id: 'sandbox_acme',
              actor_id: 'actor_admin',
              catalog_version: '2.0.0',
              policy_version: '1.0.0',
              dry_run: false,
              idempotency_key: 'k1',
              idempotent_replay: false,
              message: 'Explicit confirmation required for high-risk mutation.',
              data: {},
              affected_count: 0,
              affected_entities: [],
              side_effects: ['Cancel order ORD-1001'],
              validation_issues: [],
              permission_decision: 'allowed',
              confirmation_status: 'required',
              confirmation_request: {
                confirmation_id: 'conf_abc',
                tool_id: 'commerce_cancel_order',
                payload_hash: 'deadbeef1234567890',
                actor_id: 'actor_admin',
                sandbox_id: 'sandbox_acme',
                catalog_version: '2.0.0',
                policy_version: '1.0.0',
                binding_digest: 'digest123',
                status: 'pending',
                created_at: '2026-12-27T00:00:00Z',
                expires_at: '2026-12-27T00:05:00Z',
                summary: 'Confirm cancelling order ORD-1001',
                redacted_arguments: { order_id: 'ORD-1001' },
              },
              error_code: null,
              duration_ms: 4.1,
              timestamp: '2026-12-27T00:00:00Z',
              execution_authorized: false,
            },
          },
          202,
        );
      }
      if (url.endsWith('/data/evaluation_summary.json')) {
        return makeResponse(mockEvalSummary);
      }
      return makeResponse({ error_code: 'not_found', message: 'Not found' }, 404);
    });
  });

  it('analyzes a request, renders extracted evidence, and invalidates confirmation on arg edit', async () => {
    const user = userEvent.setup();
    sessionStorage.setItem('toolselect_session_token', 'test-static-token');
    render(<App />);

    await waitFor(() => expect(screen.getByText('API Ready')).toBeInTheDocument());

    await user.click(screen.getByRole('button', { name: /Analyze Request/i }));
    await waitFor(() =>
      expect(screen.getAllByText('accepted_above_threshold').length).toBeGreaterThan(0),
    );
    expect(screen.getByText('Extracted')).toBeInTheDocument();

    // Execute triggers confirmation required (202)
    await user.click(screen.getByRole('button', { name: /^Execute$/i }));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /Confirm & Execute Action/i })).toBeInTheDocument(),
    );

    // Editing an argument marks it User-edited AND invalidates the pending confirmation
    const orderInput = screen.getByLabelText('Argument order_id');
    await user.clear(orderInput);
    await user.type(orderInput, 'ORD-9999');

    expect(screen.getByText('User-edited')).toBeInTheDocument();
    expect(
      screen.getByText(/confirmation has been invalidated/i),
    ).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Confirm & Execute Action/i })).not.toBeInTheDocument();
  });

  it('skips argument extraction when policy abstains', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.endsWith('/health/ready')) return makeResponse(mockReadiness);
      if (url.endsWith('/api/v1/meta')) return makeResponse(mockMeta);
      if (url.includes('/api/v1/catalog/tools')) return makeResponse(mockTools);
      if (url.endsWith('/api/v1/inference/propose')) {
        return makeResponse({
          api_version: 'v1',
          correlation_id: 'req_ood',
          model_version: 'svm_wordchar_c1_hinge',
          policy_version: 'phase9_v1',
          latency_ms: 4.1,
          execution_authorized: false,
          proposal: {
            request_text: 'Book a flight',
            decision_type: 'abstain',
            selected_tool: null,
            calibrated_confidence: 0.21,
            routing_reason_code: 'ood_below_threshold',
            routing_reason_detail: 'Below frozen OOD threshold.',
            candidate_tools: [],
            extraction_performed: false,
            extraction: null,
            proposal_status: 'routing_abstain',
            clarification_questions: [],
            execution_ready_proposal: false,
            execution_authorized: false,
            is_dynamic_catalog_tool: false,
          },
        });
      }
      return makeResponse({}, 404);
    });

    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole('button', { name: /Analyze Request/i }));
    await waitFor(() =>
      expect(screen.getByText(/Argument extraction intentionally skipped/i)).toBeInTheDocument(),
    );
  });

  it('filters catalog tools and loads model evaluation dashboard', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole('button', { name: /Tool Catalog/i }));
    await waitFor(() => expect(screen.getByText('finance_search_invoices')).toBeInTheDocument());

    await user.type(screen.getByLabelText('Filter catalog tools'), 'cancel');
    expect(screen.queryByText('finance_search_invoices')).not.toBeInTheDocument();
    expect(screen.getAllByText('commerce_cancel_order').length).toBeGreaterThan(0);

    await user.click(screen.getByRole('button', { name: /Model Evaluation/i }));
    await waitFor(() => expect(screen.getAllByText('6,215').length).toBeGreaterThan(0), {
      timeout: 5000,
    });
    expect(screen.getByText(/Honest Disclosures/i)).toBeInTheDocument();
  });

  it('gates Sandbox and History behind authentication', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole('button', { name: /Sandbox/i }));
    expect(screen.getByText('Authentication Required')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Execution History/i }));
    expect(screen.getByText('Authentication Required')).toBeInTheDocument();
  });

  it('gates Operations behind auth and renders monitoring, drift, and model registry when signed in', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole('button', { name: /Operations/i }));
    expect(screen.getByText('Authentication required')).toBeInTheDocument();

    // Inject a synthetic unsigned admin JWT payload purely for UI unit test decoding
    const payload = btoa(
      JSON.stringify({
        sub: 'test_admin',
        role: 'admin',
        sandbox_id: 'sandbox_acme',
        exp: Math.floor(Date.now() / 1000) + 3600,
      }),
    );
    sessionStorage.setItem('toolselect_session_token', `ts1.${payload}.testsig`);

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url.endsWith('/health/ready')) return makeResponse(mockReadiness);
      if (url.endsWith('/api/v1/meta')) return makeResponse(mockMeta);
      if (url.includes('/api/v1/catalog/tools')) return makeResponse(mockTools);
      if (url.endsWith('/api/v1/monitoring/summary')) {
        return makeResponse({
          api_version: 'v1',
          monitoring: {
            started_at_utc: '2026-12-27T12:00:00Z',
            uptime_seconds: 12.5,
            active_bundle_id: 'svm_wordchar_c1_hinge__94925463',
            active_model_version: 'svm_wordchar_c1_hinge+temperature_scaling',
            active_policy_version: 'phase9_v1_94925463',
            live_accuracy_available: false,
            accuracy_disclaimer: 'Observable metrics only.',
            http: {
              total_requests: 14,
              total_errors: 0,
              error_rate: 0,
              latency: { count: 14, sum_ms: 70, mean_ms: 5, p50_ms: 4.5, p95_ms: 9.2, p99_ms: 11, max_ms: 11 },
              by_route: {},
              errors_by_class: {},
            },
            inference: {
              total_inferences: 6,
              accepted_count: 4,
              abstention_count: 2,
              clarification_count: 0,
              abstention_rate: 0.333,
              clarification_rate: 0,
              validation_failures: 0,
              validation_failure_rate: 0,
              outcomes: { accepted_above_threshold: 4, ood_below_threshold: 2 },
              tool_distribution: [{ tool_id: 'finance.search_invoices', count: 4 }],
              domain_distribution: [{ domain: 'finance', count: 4 }],
              model_policy_usage: [],
              confidence_summary: { count: 6, mean: 0.9, p50: 0.92, p10: 0.7, p90: 0.99 },
              ood_score_summary: { count: 0, mean: null, p50: null, p10: null, p90: null },
            },
            execution: {
              total_executions: 0,
              success_or_preview_count: 0,
              success_rate: 0,
              permission_denials: 0,
              permission_denial_rate: 0,
              by_status: {},
              confirmation_events: {},
            },
            stage_latency_ms: {
              classification: { count: 6, sum_ms: 30, mean_ms: 5, p50_ms: 4.8, p95_ms: 7.5, p99_ms: 8, max_ms: 8 },
            },
            feedback_queue: { total: 1, by_state: { submitted: 1 } },
          },
        });
      }
      if (url.includes('/api/v1/monitoring/traces')) {
        return makeResponse({ api_version: 'v1', traces: [] });
      }
      if (url.endsWith('/api/v1/monitoring/drift')) {
        return makeResponse({
          api_version: 'v1',
          drift: {
            overall_status: 'insufficient_data',
            reference_source: 'policy_split_reference:svm_wordchar_c1_hinge',
            min_samples: 30,
            checks: [
              {
                metric: 'max_calibrated_prob',
                method: 'psi',
                status: 'insufficient_data',
                n_current: 6,
                min_samples: 30,
                score: null,
                warn_threshold: 0.1,
                alert_threshold: 0.25,
                detail: 'Requires at least 30 samples.',
              },
            ],
            note: 'Reference from dev/policy metadata.',
          },
        });
      }
      if (url.endsWith('/api/v1/models')) {
        return makeResponse({
          api_version: 'v1',
          active_bundle_id: 'svm_wordchar_c1_hinge__94925463',
          active_model_version: 'svm_wordchar_c1_hinge+temperature_scaling',
          active_policy_version: 'phase9_v1_94925463',
          rollback_target_bundle_id: 'lr_wordchar_c10_bal__203bc5d4',
          bundles: [
            {
              bundle_id: 'svm_wordchar_c1_hinge__94925463',
              model_version: 'svm_wordchar_c1_hinge+temperature_scaling',
              candidate_id: 'svm_wordchar_c1_hinge',
              model_kind: 'classical_sklearn',
              calibrator_method: 'temperature_scaling',
              dataset_version: 'dataset-v1.3-draft',
              dataset_hash: 'h1',
              catalog_version: '2.0.0',
              catalog_hash: 'c1',
              policy_artifact_path: 'artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json',
              policy_sha256: 'sha1',
              runtime_name: 'native_sklearn',
              ood_signal: 'neg_entropy',
              ood_mode: 'uncertainty_only_sparse',
              requires_embeddings: false,
              evaluation_summary: {},
              compatibility_status: 'compatible',
              compatibility_detail: 'ok',
              lifecycle_state: 'active',
              is_active: true,
              created_at_utc: '2026-12-27T12:00:00Z',
              updated_at_utc: '2026-12-27T12:00:00Z',
            },
          ],
        });
      }
      if (url.includes('/api/v1/models/events')) {
        return makeResponse({ api_version: 'v1', events: [] });
      }
      return makeResponse({}, 404);
    });

    cleanup();
    render(<App />);
    await user.click(screen.getByRole('button', { name: /Operations/i }));
    await waitFor(() => expect(screen.getByText('HTTP Requests')).toBeInTheDocument());
    expect(screen.getByText('finance.search_invoices')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Drift Checks/i }));
    await waitFor(() => expect(screen.getAllByText('insufficient_data').length).toBeGreaterThan(0));

    await user.click(screen.getByRole('button', { name: /Model Registry/i }));
    await waitFor(() => expect(screen.getByText(/Rollback to Previous Bundle/i)).toBeInTheDocument());
    await user.click(screen.getByRole('button', { name: /Rollback to Previous Bundle/i }));
    expect(screen.getByRole('button', { name: /Confirm Rollback/i })).toBeInTheDocument();
  });
});
