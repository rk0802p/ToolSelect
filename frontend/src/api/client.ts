import type {
  ApiErrorEnvelope,
  AuditListResponse,
  DriftResponse,
  ExecuteApiResponse,
  FeedbackItem,
  FeedbackListResponse,
  LivenessResponse,
  ModelBundleItem,
  ModelEventsResponse,
  ModelListResponse,
  MonitoringSummaryResponse,
  MonitoringTracesResponse,
  PlanApiResponse,
  ProposeResponse,
  ReadinessResponse,
  RetrieveResponse,
  SandboxAdminResponse,
  SandboxEntitiesResponse,
  ServiceMetaResponse,
  ToolDetailResponse,
  ToolListResponse,
  ToolMetaResponse,
  ToolRequirementsResponse,
  ValidateArgsResponse,
} from './types';

export class ApiClientError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly correlationId?: string;
  readonly details?: Record<string, unknown> | null;

  constructor(
    status: number,
    errorCode: string,
    message: string,
    correlationId?: string,
    details?: Record<string, unknown> | null,
  ) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.errorCode = errorCode;
    this.correlationId = correlationId;
    this.details = details;
  }
}

export interface ExecutionHttpResult {
  httpStatus: number;
  payload: ExecuteApiResponse;
}

const DEFAULT_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '';

export function getApiBaseUrl(): string {
  return DEFAULT_BASE_URL.replace(/\/+$/, '');
}

async function requestJson<T>(
  path: string,
  options: {
    method?: 'GET' | 'POST';
    body?: unknown;
    token?: string | null;
    signal?: AbortSignal;
    allowStatuses?: number[];
  } = {},
): Promise<{ status: number; data: T }> {
  const url = `${getApiBaseUrl()}${path}`;
  const headers: Record<string, string> = {};
  if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }
  if (options.token) {
    headers['Authorization'] = `Bearer ${options.token}`;
  }

  let response: Response;
  try {
    response = await fetch(url, {
      method: options.method ?? 'GET',
      headers,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
      signal: options.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiClientError(
      0,
      'network_error',
      'Could not reach the ToolSelect FastAPI backend. Ensure it is running and reachable.',
    );
  }

  const text = await response.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }

  const allowed = options.allowStatuses?.includes(response.status) ?? false;
  if (!response.ok && !allowed) {
    const env = (parsed ?? {}) as Partial<ApiErrorEnvelope> & {
      result?: { message?: string; error_code?: string; correlation_id?: string };
    };
    if (env.result && env.result.message) {
      throw new ApiClientError(
        response.status,
        env.result.error_code ?? 'execution_error',
        env.result.message,
        env.result.correlation_id,
      );
    }
    throw new ApiClientError(
      response.status,
      env.error_code ?? `http_${response.status}`,
      env.message ?? `Request failed with HTTP ${response.status}.`,
      env.correlation_id,
      env.details ?? null,
    );
  }

  return { status: response.status, data: parsed as T };
}

export const toolselectApi = {
  getLiveness: (signal?: AbortSignal) =>
    requestJson<LivenessResponse>('/health/live', { signal }).then((r) => r.data),

  getReadiness: (signal?: AbortSignal) =>
    requestJson<ReadinessResponse>('/health/ready', {
      signal,
      allowStatuses: [503],
    }).then((r) => r.data),

  getMeta: (signal?: AbortSignal) =>
    requestJson<ServiceMetaResponse>('/api/v1/meta', { signal }).then((r) => r.data),

  getCatalogMeta: (signal?: AbortSignal) =>
    requestJson<ToolMetaResponse>('/api/v1/catalog/meta', { signal }).then((r) => r.data),

  listTools: (
    params: {
      domain?: string;
      risk_level?: string;
      confirmation_policy?: string;
      offset?: number;
      limit?: number;
    } = {},
    signal?: AbortSignal,
  ) => {
    const qs = new URLSearchParams();
    if (params.domain) qs.set('domain', params.domain);
    if (params.risk_level) qs.set('risk_level', params.risk_level);
    if (params.confirmation_policy) qs.set('confirmation_policy', params.confirmation_policy);
    if (params.offset !== undefined) qs.set('offset', String(params.offset));
    if (params.limit !== undefined) qs.set('limit', String(params.limit));
    const query = qs.toString();
    return requestJson<ToolListResponse>(`/api/v1/catalog/tools${query ? `?${query}` : ''}`, {
      signal,
    }).then((r) => r.data);
  },

  getToolDetail: (toolId: string, signal?: AbortSignal) =>
    requestJson<ToolDetailResponse>(`/api/v1/catalog/tools/${encodeURIComponent(toolId)}`, {
      signal,
    }).then((r) => r.data),

  getToolRequirements: (toolId: string, signal?: AbortSignal) =>
    requestJson<ToolRequirementsResponse>(
      `/api/v1/catalog/tools/${encodeURIComponent(toolId)}/requirements`,
      { signal },
    ).then((r) => r.data),

  propose: (
    body: { text: string; top_k?: number; reference_datetime?: string | null },
    signal?: AbortSignal,
  ) =>
    requestJson<ProposeResponse>('/api/v1/inference/propose', {
      method: 'POST',
      body,
      signal,
    }).then((r) => r.data),

  retrieve: (
    body: { query: string; method?: string; top_k?: number },
    signal?: AbortSignal,
  ) =>
    requestJson<RetrieveResponse>('/api/v1/inference/retrieve', {
      method: 'POST',
      body,
      signal,
    }).then((r) => r.data),

  validateArgs: (
    body: { tool_id: string; arguments: Record<string, unknown> },
    signal?: AbortSignal,
  ) =>
    requestJson<ValidateArgsResponse>('/api/v1/inference/validate', {
      method: 'POST',
      body,
      signal,
    }).then((r) => r.data),

  createPlan: (
    body: { tool_id: string; arguments: Record<string, unknown> },
    token: string,
    signal?: AbortSignal,
  ) =>
    requestJson<PlanApiResponse>('/api/v1/execution/plan', {
      method: 'POST',
      body,
      token,
      signal,
    }).then((r) => r.data),

  dryRun: (
    body: { tool_id: string; arguments: Record<string, unknown> },
    token: string,
    signal?: AbortSignal,
  ): Promise<ExecutionHttpResult> =>
    requestJson<ExecuteApiResponse>('/api/v1/execution/dry-run', {
      method: 'POST',
      body,
      token,
      signal,
      allowStatuses: [200, 202, 403, 404, 409, 422],
    }).then((r) => ({ httpStatus: r.status, payload: r.data })),

  execute: (
    body: {
      tool_id: string;
      arguments: Record<string, unknown>;
      dry_run?: boolean;
      confirmation_id?: string | null;
      idempotency_key?: string | null;
    },
    token: string,
    signal?: AbortSignal,
  ): Promise<ExecutionHttpResult> =>
    requestJson<ExecuteApiResponse>('/api/v1/execution/execute', {
      method: 'POST',
      body,
      token,
      signal,
      allowStatuses: [200, 202, 403, 404, 409, 422],
    }).then((r) => ({ httpStatus: r.status, payload: r.data })),

  confirmAndExecute: (
    body: {
      confirmation_id: string;
      tool_id: string;
      arguments: Record<string, unknown>;
      idempotency_key?: string | null;
    },
    token: string,
    signal?: AbortSignal,
  ): Promise<ExecutionHttpResult> =>
    requestJson<ExecuteApiResponse>('/api/v1/execution/confirm', {
      method: 'POST',
      body,
      token,
      signal,
      allowStatuses: [200, 202, 403, 404, 409, 422],
    }).then((r) => ({ httpStatus: r.status, payload: r.data })),

  listAudit: (
    params: {
      tool_id?: string;
      execution_status?: string;
      offset?: number;
      limit?: number;
    },
    token: string,
    signal?: AbortSignal,
  ) => {
    const qs = new URLSearchParams();
    if (params.tool_id) qs.set('tool_id', params.tool_id);
    if (params.execution_status) qs.set('execution_status', params.execution_status);
    if (params.offset !== undefined) qs.set('offset', String(params.offset));
    if (params.limit !== undefined) qs.set('limit', String(params.limit));
    const query = qs.toString();
    return requestJson<AuditListResponse>(`/api/v1/execution/audit${query ? `?${query}` : ''}`, {
      token,
      signal,
    }).then((r) => r.data);
  },

  getExecutionResultByCorrelation: (
    correlationId: string,
    token: string,
    signal?: AbortSignal,
  ) =>
    requestJson<AuditListResponse>(
      `/api/v1/execution/results/${encodeURIComponent(correlationId)}`,
      { token, signal },
    ).then((r) => r.data),

  listSandboxEntities: (
    params: { entity_type: string; limit?: number },
    token: string,
    signal?: AbortSignal,
  ) => {
    const qs = new URLSearchParams({
      entity_type: params.entity_type,
      limit: String(params.limit ?? 25),
    });
    return requestJson<SandboxEntitiesResponse>(`/api/v1/sandbox/entities?${qs.toString()}`, {
      token,
      signal,
    }).then((r) => r.data);
  },

  resetSandbox: (body: { confirm_reset: boolean; seed: boolean }, token: string) =>
    requestJson<SandboxAdminResponse>('/api/v1/sandbox/admin/reset', {
      method: 'POST',
      body,
      token,
    }).then((r) => r.data),

  getMonitoringSummary: (token: string, signal?: AbortSignal) =>
    requestJson<MonitoringSummaryResponse>('/api/v1/monitoring/summary', { token, signal }).then(
      (r) => r.data,
    ),

  getMonitoringTraces: (token: string, limit = 40, signal?: AbortSignal) =>
    requestJson<MonitoringTracesResponse>(`/api/v1/monitoring/traces?limit=${limit}`, {
      token,
      signal,
    }).then((r) => r.data),

  getMonitoringDrift: (token: string, signal?: AbortSignal) =>
    requestJson<DriftResponse>('/api/v1/monitoring/drift', { token, signal }).then((r) => r.data),

  submitFeedback: (
    body: {
      feedback_type: string;
      request_excerpt: string;
      correlation_id?: string | null;
      predicted_tool_id?: string | null;
      expected_tool_id?: string | null;
      notes?: string | null;
      source_kind?: string;
    },
    token: string,
  ) =>
    requestJson<{ api_version: string; feedback: FeedbackItem }>('/api/v1/feedback', {
      method: 'POST',
      body,
      token,
    }).then((r) => r.data),

  listFeedback: (
    params: { review_state?: string; limit?: number },
    token: string,
    signal?: AbortSignal,
  ) => {
    const qs = new URLSearchParams();
    if (params.review_state) qs.set('review_state', params.review_state);
    if (params.limit !== undefined) qs.set('limit', String(params.limit));
    const query = qs.toString();
    return requestJson<FeedbackListResponse>(`/api/v1/feedback${query ? `?${query}` : ''}`, {
      token,
      signal,
    }).then((r) => r.data);
  },

  reviewFeedback: (
    feedbackId: string,
    body: { to_state: string; review_notes?: string | null },
    token: string,
  ) =>
    requestJson<{ api_version: string; feedback: FeedbackItem }>(
      `/api/v1/feedback/${encodeURIComponent(feedbackId)}/review`,
      { method: 'POST', body, token },
    ).then((r) => r.data),

  exportFeedbackCandidate: (body: { candidate_version?: string | null }, token: string) =>
    requestJson<{ api_version: string; export: Record<string, unknown> }>(
      '/api/v1/feedback/export',
      { method: 'POST', body, token },
    ).then((r) => r.data),

  listModels: (token: string, signal?: AbortSignal) =>
    requestJson<ModelListResponse>('/api/v1/models', { token, signal }).then((r) => r.data),

  listModelEvents: (token: string, limit = 30, signal?: AbortSignal) =>
    requestJson<ModelEventsResponse>(`/api/v1/models/events?limit=${limit}`, {
      token,
      signal,
    }).then((r) => r.data),

  validateModelBundle: (bundleId: string, token: string) =>
    requestJson<{ api_version: string; bundle: ModelBundleItem }>(
      `/api/v1/models/${encodeURIComponent(bundleId)}/validate`,
      { method: 'POST', token },
    ).then((r) => r.data),

  activateModelBundle: (bundleId: string, reason: string, token: string) =>
    requestJson<{ api_version: string; bundle: ModelBundleItem; activation_ms: number }>(
      `/api/v1/models/${encodeURIComponent(bundleId)}/activate`,
      { method: 'POST', body: { reason }, token },
    ).then((r) => r.data),

  rollbackModelBundle: (
    body: { confirm_rollback: boolean; target_bundle_id?: string | null; reason?: string },
    token: string,
  ) =>
    requestJson<{ api_version: string; bundle: ModelBundleItem; rollback_ms: number }>(
      '/api/v1/models/rollback',
      { method: 'POST', body, token },
    ).then((r) => r.data),
};
