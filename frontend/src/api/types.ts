export type DecisionType =
  | 'route'
  | 'clarify'
  | 'abstain'
  | 'needs_arguments'
  | 'multi_intent_defer'
  | 'no_tool';

export type ExecutionStatus =
  | 'success'
  | 'dry_run_preview'
  | 'validation_failure'
  | 'permission_denied'
  | 'confirmation_required'
  | 'confirmation_expired'
  | 'confirmation_invalid'
  | 'resource_not_found'
  | 'resource_conflict'
  | 'business_rule_violation'
  | 'unsupported_execution'
  | 'abstained'
  | 'needs_arguments'
  | 'internal_error';

export type ArgumentStatus =
  | 'complete'
  | 'missing_required'
  | 'invalid_values'
  | 'conflicting_values'
  | 'ambiguous_reference'
  | 'unsupported_operation';

export interface LivenessResponse {
  status: string;
  app_version: string;
  api_version: string;
}

export interface ComponentStatus {
  status: string;
  detail: string | null;
}

export interface ReadinessResponse {
  ready: boolean;
  app_version: string;
  api_version: string;
  catalog_version: string | null;
  catalog_hash: string | null;
  components: Record<string, ComponentStatus>;
}

export interface McpIntegrationMetadata {
  sdk_installed: boolean;
  enabled: boolean;
  transport: string;
  remote_listener_active: boolean;
  least_privilege_default: boolean;
  allow_sandbox_execution: boolean;
  catalog_version: string | null;
  discoverable_catalog_tools: number;
  meta_tools: string[];
  admin_tools_exposed: boolean;
  connection_note: string;
}

export interface ServiceMetaResponse {
  app_version: string;
  api_version: string;
  catalog_id: string | null;
  catalog_version: string | null;
  catalog_hash: string | null;
  tool_count: number;
  active_model_version: string | null;
  active_policy_version: string | null;
  active_runtime: string;
  ood_mode: string | null;
  requires_embeddings: boolean;
  embeddings_loaded: boolean;
  mcp_integration?: McpIntegrationMetadata | null;
  retrieval_available: boolean;
  extraction_method: string;
  sandbox_schema_version: number | null;
  admin_endpoints_enabled: boolean;
  supported_roles: string[];
  startup_ms: number | null;
}

export interface ToolSummary {
  tool_id: string;
  domain: string;
  summary: string;
  risk_level: string;
  confirmation_policy: string;
  required_permissions: string[];
  availability: string;
  executable_in_sandbox: boolean;
}

export interface ToolListResponse {
  api_version: string;
  catalog_version: string;
  total: number;
  offset: number;
  limit: number;
  tools: ToolSummary[];
}

export interface ToolMetaResponse {
  api_version: string;
  catalog_id: string;
  catalog_version: string;
  catalog_hash: string;
  tool_count: number;
  executable_count: number;
  domains: Record<string, number>;
  risk_levels: Record<string, number>;
}

export interface SchemaProperty {
  type?: string | string[];
  description?: string;
  enum?: Array<string | number | boolean>;
  minimum?: number;
  maximum?: number;
  min_length?: number;
  max_length?: number;
  pattern?: string;
  items?: SchemaProperty;
  properties?: Record<string, SchemaProperty>;
  required?: string[];
  default?: unknown;
  [key: string]: unknown;
}

export interface ToolInputSchema {
  type?: string;
  properties: Record<string, SchemaProperty>;
  required: string[];
  any_of?: Array<{ required?: string[] } & Record<string, unknown>>;
  anyOf?: Array<{ required?: string[] } & Record<string, unknown>>;
  additional_properties?: boolean;
  [key: string]: unknown;
}

export interface ToolDetail {
  tool_id: string;
  domain: string;
  description: string;
  risk_level: string;
  confirmation_policy: string;
  required_permissions: string[];
  availability: string;
  input_schema: ToolInputSchema;
  executable_in_sandbox: boolean;
  aliases?: string[];
  examples?: string[];
  confusable_with?: string[];
  [key: string]: unknown;
}

export interface ToolDetailResponse {
  api_version: string;
  tool: ToolDetail;
}

export interface ToolRequirementsResponse {
  api_version: string;
  tool_id: string;
  domain: string;
  risk_level: string;
  confirmation_policy: string;
  required_permissions: string[];
  required_arguments: string[];
  optional_arguments: string[];
  conditional_requirements: Array<Record<string, unknown>>;
  argument_schema: ToolInputSchema;
  executable_in_sandbox: boolean;
}

export interface CandidateTool {
  tool_id: string;
  calibrated_prob?: number;
  probability?: number;
  calibrated_probability?: number;
  score?: number;
  raw_score?: number;
  rank?: number;
  [key: string]: unknown;
}

export interface FieldEvidence {
  field_name: string;
  source_text: string;
  char_start: number | null;
  char_end: number | null;
  original_value: unknown;
  normalized_value: unknown;
  method: string;
  confidence: number;
  uncertainty_note: string | null;
}

export interface ConflictDetail {
  field_name: string;
  values: unknown[];
  reason: string;
}

export interface UnsupportedMention {
  kind: string;
  mention: string;
  reason: string;
}

export interface ValidationIssue {
  path: string;
  code: string;
  message: string;
  severity: string;
}

export interface ValidationResult {
  tool_id: string;
  is_valid: boolean;
  is_execution_ready: boolean;
  missing_required: string[];
  missing_any_of: string[][];
  unknown_fields: string[];
  issues: ValidationIssue[];
  execution_authorized: boolean;
  note: string;
}

export interface ExtractionResult {
  tool_id: string;
  extraction_method: string;
  status: ArgumentStatus;
  raw_arguments: Record<string, unknown>;
  normalized_arguments: Record<string, unknown>;
  evidence: FieldEvidence[];
  missing_fields: string[];
  missing_any_of: string[][];
  conflicts: ConflictDetail[];
  unresolved_relative_dates: string[];
  unsupported_mentions: UnsupportedMention[];
  clarification_questions: string[];
  validation: ValidationResult;
  execution_authorized: boolean;
}

export interface ToolProposal {
  request_text: string;
  decision_type: DecisionType;
  selected_tool: string | null;
  calibrated_confidence: number | null;
  routing_reason_code: string;
  routing_reason_detail: string;
  candidate_tools: CandidateTool[];
  extraction_performed: boolean;
  extraction: ExtractionResult | null;
  proposal_status: string;
  clarification_questions: string[];
  execution_ready_proposal: boolean;
  execution_authorized: boolean;
  is_dynamic_catalog_tool: boolean;
}

export interface ProposeResponse {
  api_version: string;
  correlation_id: string;
  proposal: ToolProposal;
  model_version: string;
  policy_version: string;
  latency_ms: number;
  execution_authorized: boolean;
}

export interface RetrieveCandidate {
  rank: number;
  tool_id: string;
  score: number;
  domain: string | null;
  summary: string | null;
  score_type: string;
}

export interface RetrieveResponse {
  api_version: string;
  correlation_id: string;
  method: string;
  catalog_version: string;
  candidates: RetrieveCandidate[];
  latency_ms: number;
  execution_authorized: boolean;
}

export interface ValidateArgsResponse {
  api_version: string;
  correlation_id: string;
  tool_id: string;
  validation: ValidationResult;
  execution_authorized: boolean;
}

export interface AuthDecision {
  allowed: boolean;
  status: ExecutionStatus;
  reason_code: string;
  reason: string;
  required_permissions: string[];
  missing_permissions: string[];
  confirmation_required: boolean;
  risk_level: string | null;
  policy_version: string;
}

export interface ExecutionPlan {
  correlation_id: string;
  tool_id: string;
  sandbox_id: string;
  actor_id: string;
  catalog_version: string;
  policy_version: string;
  validated_arguments: Record<string, unknown>;
  payload_hash: string;
  validation_valid: boolean;
  validation_issues: Array<Record<string, unknown>>;
  auth: AuthDecision;
  expected_affected_entities: string[];
  expected_side_effects: string[];
  confirmation_required: boolean;
  eligible_for_execution: boolean;
  execution_authorized: boolean;
}

export interface ConfirmationRequest {
  confirmation_id: string;
  tool_id: string;
  payload_hash: string;
  actor_id: string;
  sandbox_id: string;
  catalog_version: string;
  policy_version: string;
  binding_digest: string;
  status: string;
  created_at: string;
  expires_at: string;
  summary: string;
  redacted_arguments: Record<string, unknown>;
}

export interface ExecutionResult {
  status: ExecutionStatus;
  correlation_id: string;
  tool_id: string | null;
  sandbox_id: string;
  actor_id: string;
  catalog_version: string;
  policy_version: string;
  dry_run: boolean;
  idempotency_key: string | null;
  idempotent_replay: boolean;
  message: string;
  data: Record<string, unknown>;
  affected_count: number;
  affected_entities: string[];
  side_effects: string[];
  validation_issues: Array<Record<string, unknown>>;
  permission_decision: string;
  confirmation_status: string;
  confirmation_request: ConfirmationRequest | null;
  error_code: string | null;
  duration_ms: number;
  timestamp: string;
  execution_authorized: boolean;
}

export interface PlanApiResponse {
  api_version: string;
  plan: ExecutionPlan;
}

export interface ExecuteApiResponse {
  api_version: string;
  result: ExecutionResult;
}

export interface AuditRecord {
  audit_id: string;
  correlation_id: string;
  sandbox_id: string;
  actor_id: string;
  tool_id: string | null;
  dry_run: boolean;
  idempotency_key: string | null;
  idempotent_replay: boolean;
  redacted_arguments: Record<string, unknown>;
  payload_hash: string | null;
  permission_decision: string;
  confirmation_status: string;
  execution_status: string;
  error_code: string | null;
  affected_count: number;
  affected_entities: string[];
  duration_ms: number;
  created_at: string;
}

export interface AuditListResponse {
  api_version: string;
  sandbox_id: string;
  total_returned: number;
  offset: number;
  limit: number;
  records: AuditRecord[];
}

export interface SandboxEntitiesResponse {
  api_version: string;
  sandbox_id: string;
  entities: {
    entity_type: string;
    count: number;
    items: Array<Record<string, unknown>>;
  };
}

export interface SandboxAdminResponse {
  api_version: string;
  status: string;
  schema_version: number;
  integrity_ok: boolean;
}

export interface ApiErrorEnvelope {
  api_version?: string;
  error_code: string;
  message: string;
  correlation_id?: string;
  details?: Record<string, unknown> | null;
}

// ---------------------------------------------------------------------------
// Phase 17 — Monitoring, Drift, Reviewed Feedback & Model Registry
// ---------------------------------------------------------------------------
export interface LatencyStats {
  count: number;
  sum_ms: number;
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  max_ms: number;
}

export interface MonitoringSummary {
  started_at_utc: string;
  uptime_seconds: number;
  active_bundle_id: string | null;
  active_model_version: string | null;
  active_policy_version: string | null;
  live_accuracy_available: boolean;
  accuracy_disclaimer: string;
  http: {
    total_requests: number;
    total_errors: number;
    error_rate: number;
    latency: LatencyStats;
    by_route: Record<string, LatencyStats>;
    errors_by_class: Record<string, number>;
  };
  inference: {
    total_inferences: number;
    accepted_count: number;
    abstention_count: number;
    clarification_count: number;
    abstention_rate: number;
    clarification_rate: number;
    validation_failures: number;
    validation_failure_rate: number;
    outcomes: Record<string, number>;
    tool_distribution: Array<{ tool_id: string; count: number }>;
    domain_distribution: Array<{ domain: string; count: number }>;
    model_policy_usage: Array<{ model_version: string; policy_version: string; count: number }>;
    confidence_summary: { count: number; mean: number | null; p50: number | null; p10: number | null; p90: number | null };
    ood_score_summary: { count: number; mean: number | null; p50: number | null; p10: number | null; p90: number | null };
  };
  execution: {
    total_executions: number;
    success_or_preview_count: number;
    success_rate: number;
    permission_denials: number;
    permission_denial_rate: number;
    by_status: Record<string, number>;
    confirmation_events: Record<string, number>;
  };
  stage_latency_ms: Record<string, LatencyStats>;
  feedback_queue: { total: number; by_state: Record<string, number> };
}

export interface MonitoringSummaryResponse {
  api_version: string;
  monitoring: MonitoringSummary;
}

export interface RequestTraceItem {
  correlation_id: string;
  timestamp_utc: string;
  method: string;
  route_group: string;
  status_code: number;
  duration_ms: number;
  model_version: string | null;
  policy_version: string | null;
  outcome: string | null;
  error_class: string | null;
  stage_timings_ms: Record<string, number>;
}

export interface MonitoringTracesResponse {
  api_version: string;
  traces: RequestTraceItem[];
}

export interface DriftCheckItem {
  metric: string;
  method: string;
  status: 'insufficient_data' | 'ok' | 'warn' | 'alert';
  n_current: number;
  min_samples: number;
  score: number | null;
  warn_threshold: number;
  alert_threshold: number;
  detail: string;
}

export interface DriftResponse {
  api_version: string;
  drift: {
    overall_status: 'insufficient_data' | 'ok' | 'warn' | 'alert';
    reference_source: string;
    min_samples: number;
    checks: DriftCheckItem[];
    note: string;
  };
}

export interface FeedbackItem {
  feedback_id: string;
  sandbox_id: string;
  actor_id: string;
  correlation_id: string | null;
  feedback_type: string;
  source_kind: string;
  request_excerpt_redacted: string;
  request_fingerprint: string;
  predicted_tool_id: string | null;
  expected_tool_id: string | null;
  notes_redacted: string | null;
  model_version: string | null;
  policy_version: string | null;
  catalog_version: string | null;
  review_state: string;
  reviewer_id: string | null;
  review_notes_redacted: string | null;
  is_human_verified: boolean;
  created_at_utc: string;
  updated_at_utc: string;
}

export interface FeedbackListResponse {
  api_version: string;
  sandbox_id: string;
  total_returned: number;
  items: FeedbackItem[];
}

export interface ModelBundleItem {
  bundle_id: string;
  model_version: string;
  candidate_id: string;
  model_kind: string;
  calibrator_method: string;
  dataset_version: string;
  dataset_hash: string;
  catalog_version: string;
  catalog_hash: string;
  policy_artifact_path: string;
  policy_sha256: string;
  runtime_name: string;
  ood_signal: string;
  ood_mode: string;
  requires_embeddings: boolean;
  evaluation_summary: Record<string, unknown>;
  compatibility_status: string;
  compatibility_detail: string | null;
  lifecycle_state: string;
  is_active: boolean;
  created_at_utc: string;
  updated_at_utc: string;
}

export interface ModelListResponse {
  api_version: string;
  active_bundle_id: string | null;
  active_model_version: string | null;
  active_policy_version: string | null;
  rollback_target_bundle_id: string | null;
  bundles: ModelBundleItem[];
}

export interface ModelLifecycleEvent {
  event_id: string;
  bundle_id: string;
  event_type: string;
  from_state: string | null;
  to_state: string;
  actor_id: string;
  reason: string | null;
  duration_ms: number | null;
  created_at_utc: string;
}

export interface ModelEventsResponse {
  api_version: string;
  events: ModelLifecycleEvent[];
}
