"""Lightweight structured observability, metrics, and request tracing (Phase 17).

Design goals:
- Zero heavy external infrastructure dependencies (pure stdlib, Prometheus text format).
- Bounded label cardinality to prevent memory growth from arbitrary inputs or tool IDs.
- Strict privacy redaction: never records raw user prompts, bearer tokens,
  confirmation secrets, or unredacted tool arguments.
- Honest ML observability: clearly distinguishes observable score/outcome distributions
  from verified ground-truth accuracy (``live_accuracy_available=False``).
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Final

LATENCY_BUCKETS_MS: Final[tuple[float, ...]] = (
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
)

PIPELINE_STAGES: Final[frozenset[str]] = frozenset(
    {
        "request_processing",
        "classification",
        "semantic_retrieval",
        "confidence_calibration",
        "ood_detection",
        "abstention",
        "argument_extraction",
        "schema_validation",
        "authorization",
        "confirmation",
        "sandbox_execution",
    }
)

_MAX_RESERVOIR = 2000
_MAX_TRACES = 500
_MAX_DYNAMIC_LABELS = 64

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BEARER_RE = re.compile(r"(?i)\b(?:bearer\s+)?ts1\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
_SECRET_KV_RE = re.compile(
    r"(?i)(token|secret|password|api[_-]?key|authorization|confirmation[_-]?id)"
    r"(\s*[:=]\s*['\"]?)([^\s'\",;}]+)"
)
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")


def redact_text(raw: str, *, max_chars: int = 240) -> str:
    """Redact common credential/PII patterns and bound excerpt length."""
    cleaned = _BEARER_RE.sub("[REDACTED_TOKEN]", raw)
    cleaned = _SECRET_KV_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _CARD_RE.sub("[REDACTED_NUMBER]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3] + "..."
    return cleaned


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 4)
    idx = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(sorted_values[lo], 4)
    frac = idx - lo
    return round(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac, 4)


class LatencyHistogram:
    """Fixed-bucket histogram with bounded recent sample buffer for percentiles."""

    def __init__(self, buckets_ms: tuple[float, ...] = LATENCY_BUCKETS_MS) -> None:
        self.buckets_ms = buckets_ms
        self._bucket_counts: list[int] = [0] * (len(buckets_ms) + 1)  # last is +Inf
        self.count: int = 0
        self.sum_ms: float = 0.0
        self._recent: deque[float] = deque(maxlen=_MAX_RESERVOIR)

    def observe(self, value_ms: float) -> None:
        val = max(0.0, float(value_ms))
        self.count += 1
        self.sum_ms += val
        self._recent.append(val)
        for i, upper in enumerate(self.buckets_ms):
            if val <= upper:
                self._bucket_counts[i] += 1
                return
        self._bucket_counts[-1] += 1

    def snapshot(self) -> dict[str, Any]:
        vals = sorted(self._recent)
        return {
            "count": self.count,
            "sum_ms": round(self.sum_ms, 4),
            "mean_ms": round(self.sum_ms / self.count, 4) if self.count else 0.0,
            "p50_ms": _percentile(vals, 50.0),
            "p95_ms": _percentile(vals, 95.0),
            "p99_ms": _percentile(vals, 99.0),
            "max_ms": round(vals[-1], 4) if vals else 0.0,
        }

    def cumulative_buckets(self) -> list[tuple[str, int]]:
        running = 0
        out: list[tuple[str, int]] = []
        for i, upper in enumerate(self.buckets_ms):
            running += self._bucket_counts[i]
            out.append((str(upper), running))
        running += self._bucket_counts[-1]
        out.append(("+Inf", running))
        return out


@dataclass
class RequestTrace:
    """Bounded sanitized trace record for one HTTP request."""

    correlation_id: str
    timestamp_utc: str
    method: str
    route_group: str
    status_code: int
    duration_ms: float
    model_version: str | None = None
    policy_version: str | None = None
    outcome: str | None = None
    error_class: str | None = None
    stage_timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "correlation_id": self.correlation_id,
            "timestamp_utc": self.timestamp_utc,
            "method": self.method,
            "route_group": self.route_group,
            "status_code": self.status_code,
            "duration_ms": round(self.duration_ms, 4),
            "model_version": self.model_version,
            "policy_version": self.policy_version,
            "outcome": self.outcome,
            "error_class": self.error_class,
            "stage_timings_ms": {k: round(v, 4) for k, v in self.stage_timings_ms.items()},
        }


def normalize_route_group(path: str) -> str:
    """Collapse dynamic path parameters into bounded route-group labels."""
    if path.startswith("/health/"):
        return path
    if path == "/api/v1/meta":
        return "/api/v1/meta"
    if path.startswith("/api/v1/catalog/tools/") and path.endswith("/requirements"):
        return "/api/v1/catalog/tools/{tool_id}/requirements"
    if path.startswith("/api/v1/catalog/tools/"):
        return "/api/v1/catalog/tools/{tool_id}"
    if path.startswith("/api/v1/execution/results/"):
        return "/api/v1/execution/results/{correlation_id}"
    if path.startswith("/api/v1/feedback/") and path.endswith("/review"):
        return "/api/v1/feedback/{feedback_id}/review"
    if path.startswith("/api/v1/models/") and path.endswith("/activate"):
        return "/api/v1/models/{bundle_id}/activate"
    if path.startswith("/api/v1/models/") and path.endswith("/validate"):
        return "/api/v1/models/{bundle_id}/validate"
    if path.startswith("/api/v1/"):
        parts = path.split("/")
        return "/".join(parts[:5]) if len(parts) > 5 else path
    return "other"


class TelemetryCollector:
    """Thread-safe in-memory telemetry collector with strict cardinality bounds."""

    def __init__(self, *, allowed_tools: frozenset[str] | None = None) -> None:
        self._lock = threading.RLock()
        self.started_at_utc = datetime.now(UTC).isoformat()
        self._start_monotonic = time.monotonic()
        self.allowed_tools: frozenset[str] = allowed_tools or frozenset()

        # HTTP counters & histograms
        self._http_requests: Counter[tuple[str, str, str]] = Counter()
        self._http_errors: Counter[str] = Counter()
        self._http_latency_by_route: dict[str, LatencyHistogram] = {}
        self._http_latency_all = LatencyHistogram()

        # Pipeline stage histograms
        self._stage_latency: dict[str, LatencyHistogram] = {
            stage: LatencyHistogram() for stage in sorted(PIPELINE_STAGES)
        }

        # ML & execution outcome counters
        self._routing_outcomes: Counter[str] = Counter()
        self._execution_outcomes: Counter[str] = Counter()
        self._tool_selections: Counter[str] = Counter()
        self._domain_selections: Counter[str] = Counter()
        self._model_policy_usage: Counter[tuple[str, str]] = Counter()
        self._validation_failures: int = 0
        self._permission_denials: int = 0
        self._confirmation_events: Counter[str] = Counter()
        self._clarification_count: int = 0
        self._abstention_count: int = 0
        self._accepted_count: int = 0
        self._total_inferences: int = 0

        # Observable score reservoirs for drift monitoring (bounded)
        self._confidence_scores: deque[float] = deque(maxlen=_MAX_RESERVOIR)
        self._ood_scores: deque[float] = deque(maxlen=_MAX_RESERVOIR)
        self._predicted_tools_window: deque[str] = deque(maxlen=_MAX_RESERVOIR)
        self._outcomes_window: deque[str] = deque(maxlen=_MAX_RESERVOIR)

        # Bounded sanitized request traces
        self._traces: deque[RequestTrace] = deque(maxlen=_MAX_TRACES)

        # MCP channel counters & latency (Phase 18)
        self._mcp_calls: Counter[tuple[str, str]] = Counter()
        self._mcp_errors: Counter[str] = Counter()
        self._mcp_latency = LatencyHistogram()
        self._mcp_permission_denials: int = 0
        self._mcp_confirmations_required: int = 0

    def set_allowed_tools(self, tool_ids: frozenset[str]) -> None:
        with self._lock:
            self.allowed_tools = tool_ids

    def _bound_tool_label(self, tool_id: str | None) -> str:
        if not tool_id:
            return "none"
        if self.allowed_tools and tool_id in self.allowed_tools:
            return tool_id
        if len(self._tool_selections) < _MAX_DYNAMIC_LABELS:
            return tool_id
        return "other"

    def _bound_label(self, value: str | None, *, fallback: str = "unknown") -> str:
        if not value:
            return fallback
        cleaned = str(value).strip()[:80]
        return cleaned or fallback

    def record_http_request(
        self,
        *,
        correlation_id: str,
        method: str,
        path: str,
        status_code: int,
        duration_ms: float,
        model_version: str | None = None,
        policy_version: str | None = None,
        outcome: str | None = None,
        error_class: str | None = None,
        stage_timings_ms: dict[str, float] | None = None,
    ) -> None:
        route_group = normalize_route_group(path)
        status_class = f"{status_code // 100}xx"
        with self._lock:
            self._http_requests[(method.upper(), route_group, status_class)] += 1
            self._http_latency_all.observe(duration_ms)
            hist = self._http_latency_by_route.get(route_group)
            if hist is None:
                if len(self._http_latency_by_route) < _MAX_DYNAMIC_LABELS:
                    hist = LatencyHistogram()
                    self._http_latency_by_route[route_group] = hist
                else:
                    hist = self._http_latency_by_route.setdefault("other", LatencyHistogram())
            hist.observe(duration_ms)

            if status_code >= 400:
                err_key = self._bound_label(error_class or f"http_{status_code}")
                if len(self._http_errors) < _MAX_DYNAMIC_LABELS or err_key in self._http_errors:
                    self._http_errors[err_key] += 1
                else:
                    self._http_errors["other"] += 1

            self._traces.append(
                RequestTrace(
                    correlation_id=correlation_id,
                    timestamp_utc=datetime.now(UTC).isoformat(),
                    method=method.upper(),
                    route_group=route_group,
                    status_code=int(status_code),
                    duration_ms=float(duration_ms),
                    model_version=model_version,
                    policy_version=policy_version,
                    outcome=outcome,
                    error_class=error_class,
                    stage_timings_ms={
                        k: v for k, v in (stage_timings_ms or {}).items() if k in PIPELINE_STAGES
                    },
                )
            )

    def record_stage_latency(self, stage: str, duration_ms: float) -> None:
        if stage not in PIPELINE_STAGES:
            return
        with self._lock:
            self._stage_latency[stage].observe(duration_ms)

    def record_mcp_call(
        self,
        *,
        tool_name: str,
        duration_ms: float,
        outcome: str,
        error_class: str | None = None,
        permission_denied: bool = False,
        confirmation_required: bool = False,
    ) -> None:
        """Record bounded-cardinality MCP tool-call telemetry (Phase 18)."""
        bound_tool = self._bound_label(tool_name)
        bound_outcome = self._bound_label(outcome)
        with self._lock:
            key = (bound_tool, bound_outcome)
            if len(self._mcp_calls) < _MAX_DYNAMIC_LABELS or key in self._mcp_calls:
                self._mcp_calls[key] += 1
            else:
                self._mcp_calls[("other", bound_outcome)] += 1
            self._mcp_latency.observe(duration_ms)
            if error_class:
                err_key = self._bound_label(error_class)
                if len(self._mcp_errors) < _MAX_DYNAMIC_LABELS or err_key in self._mcp_errors:
                    self._mcp_errors[err_key] += 1
                else:
                    self._mcp_errors["other"] += 1
            if permission_denied:
                self._mcp_permission_denials += 1
            if confirmation_required:
                self._mcp_confirmations_required += 1

    def record_inference_outcome(
        self,
        *,
        outcome: str,
        selected_tool: str | None,
        max_calibrated_prob: float | None,
        ood_score: float | None,
        model_version: str | None,
        policy_version: str | None,
        validation_failed: bool = False,
        clarification_requested: bool = False,
        abstained: bool = False,
    ) -> None:
        bounded_outcome = self._bound_label(outcome)
        bounded_tool = self._bound_tool_label(selected_tool)
        domain = bounded_tool.split(".", 1)[0] if "." in bounded_tool else "none"
        mv = self._bound_label(model_version, fallback="unknown")
        pv = self._bound_label(policy_version, fallback="unknown")
        outcome_l = bounded_outcome.lower()
        is_clarify = clarification_requested or "clarif" in outcome_l or "margin" in outcome_l
        is_abstain = (
            abstained
            or "abstain" in outcome_l
            or "reject" in outcome_l
            or "ood_score_below_threshold" in outcome_l
            or "low_calibrated_confidence" in outcome_l
        )

        with self._lock:
            self._total_inferences += 1
            self._routing_outcomes[bounded_outcome] += 1
            self._outcomes_window.append(bounded_outcome)

            if is_clarify:
                self._clarification_count += 1
            elif is_abstain:
                self._abstention_count += 1
            else:
                self._accepted_count += 1

            if validation_failed:
                self._validation_failures += 1

            if bounded_tool != "none":
                self._tool_selections[bounded_tool] += 1
                self._domain_selections[domain] += 1
                self._predicted_tools_window.append(bounded_tool)

            if len(self._model_policy_usage) < _MAX_DYNAMIC_LABELS or (
                (mv, pv) in self._model_policy_usage
            ):
                self._model_policy_usage[(mv, pv)] += 1

            if max_calibrated_prob is not None and math.isfinite(max_calibrated_prob):
                self._confidence_scores.append(float(max_calibrated_prob))
            if ood_score is not None and math.isfinite(ood_score):
                self._ood_scores.append(float(ood_score))

    def record_execution_outcome(
        self,
        *,
        status: str,
        duration_ms: float | None = None,
        confirmation_event: str | None = None,
    ) -> None:
        bounded_status = self._bound_label(status)
        with self._lock:
            self._execution_outcomes[bounded_status] += 1
            if bounded_status == "permission_denied":
                self._permission_denials += 1
            if bounded_status == "validation_failure":
                self._validation_failures += 1
            if confirmation_event:
                self._confirmation_events[self._bound_label(confirmation_event)] += 1
            if duration_ms is not None:
                self._stage_latency["sandbox_execution"].observe(duration_ms)

    def get_drift_observations(self) -> dict[str, Any]:
        """Return bounded observable samples for drift evaluation."""
        with self._lock:
            outcomes = list(self._outcomes_window)
            n_outcomes = len(outcomes)
            n_abstain = sum(
                1
                for o in outcomes
                if any(
                    tok in o.lower()
                    for tok in (
                        "abstain",
                        "reject",
                        "ood_score_below_threshold",
                        "low_calibrated_confidence",
                    )
                )
            )
            n_clarify = sum(1 for o in outcomes if "clarif" in o.lower() or "margin" in o.lower())
            tool_counts = Counter(self._predicted_tools_window)
            return {
                "confidence_scores": list(self._confidence_scores),
                "ood_scores": list(self._ood_scores),
                "predicted_tool_counts": dict(tool_counts),
                "n_predicted_tools": sum(tool_counts.values()),
                "n_outcomes": n_outcomes,
                "n_abstain": n_abstain,
                "n_clarify": n_clarify,
            }

    def snapshot(
        self,
        *,
        active_model_version: str | None = None,
        active_policy_version: str | None = None,
        model_version_filter: str | None = None,
    ) -> dict[str, Any]:
        """Produce a sanitized operational monitoring summary."""
        with self._lock:
            total_http = sum(self._http_requests.values())
            total_errors = sum(self._http_errors.values())
            total_exec = sum(self._execution_outcomes.values())
            exec_success = self._execution_outcomes.get("success", 0) + (
                self._execution_outcomes.get("dry_run_preview", 0)
            )
            conf_vals = sorted(self._confidence_scores)
            ood_vals = sorted(self._ood_scores)

            model_usage = [
                {"model_version": mv, "policy_version": pv, "count": cnt}
                for (mv, pv), cnt in self._model_policy_usage.most_common()
                if model_version_filter is None or mv == model_version_filter
            ]

            mcp_total = sum(self._mcp_calls.values())
            mcp_errors = sum(self._mcp_errors.values())
            mcp_outcomes: Counter[str] = Counter()
            for (_tool_lbl, out_lbl), cnt in self._mcp_calls.items():
                mcp_outcomes[out_lbl] += cnt

            return {
                "started_at_utc": self.started_at_utc,
                "uptime_seconds": round(time.monotonic() - self._start_monotonic, 2),
                "active_model_version": active_model_version,
                "active_policy_version": active_policy_version,
                "live_accuracy_available": False,
                "accuracy_disclaimer": (
                    "Observable inference statistics are NOT model accuracy. "
                    "Verified ground-truth labels are required to measure correctness."
                ),
                "mcp": {
                    "total_calls": mcp_total,
                    "total_errors": mcp_errors,
                    "error_rate": round(mcp_errors / mcp_total, 6) if mcp_total else 0.0,
                    "permission_denials": self._mcp_permission_denials,
                    "confirmations_required": self._mcp_confirmations_required,
                    "latency": self._mcp_latency.snapshot(),
                    "outcomes": dict(mcp_outcomes),
                    "errors_by_class": dict(self._mcp_errors.most_common(20)),
                },
                "http": {
                    "total_requests": total_http,
                    "total_errors": total_errors,
                    "error_rate": round(total_errors / total_http, 6) if total_http else 0.0,
                    "latency": self._http_latency_all.snapshot(),
                    "by_route": {
                        route: hist.snapshot()
                        for route, hist in sorted(self._http_latency_by_route.items())
                    },
                    "errors_by_class": dict(self._http_errors.most_common(20)),
                },
                "inference": {
                    "total_inferences": self._total_inferences,
                    "accepted_count": self._accepted_count,
                    "abstention_count": self._abstention_count,
                    "clarification_count": self._clarification_count,
                    "abstention_rate": (
                        round(self._abstention_count / self._total_inferences, 6)
                        if self._total_inferences
                        else 0.0
                    ),
                    "clarification_rate": (
                        round(self._clarification_count / self._total_inferences, 6)
                        if self._total_inferences
                        else 0.0
                    ),
                    "validation_failures": self._validation_failures,
                    "validation_failure_rate": (
                        round(self._validation_failures / self._total_inferences, 6)
                        if self._total_inferences
                        else 0.0
                    ),
                    "outcomes": dict(self._routing_outcomes),
                    "tool_distribution": [
                        {"tool_id": tid, "count": cnt}
                        for tid, cnt in self._tool_selections.most_common(30)
                    ],
                    "domain_distribution": [
                        {"domain": dom, "count": cnt}
                        for dom, cnt in self._domain_selections.most_common(12)
                    ],
                    "model_policy_usage": model_usage,
                    "confidence_summary": {
                        "count": len(conf_vals),
                        "mean": (round(sum(conf_vals) / len(conf_vals), 6) if conf_vals else None),
                        "p50": _percentile(conf_vals, 50.0) if conf_vals else None,
                        "p10": _percentile(conf_vals, 10.0) if conf_vals else None,
                        "p90": _percentile(conf_vals, 90.0) if conf_vals else None,
                    },
                    "ood_score_summary": {
                        "count": len(ood_vals),
                        "mean": round(sum(ood_vals) / len(ood_vals), 6) if ood_vals else None,
                        "p50": _percentile(ood_vals, 50.0) if ood_vals else None,
                        "p10": _percentile(ood_vals, 10.0) if ood_vals else None,
                        "p90": _percentile(ood_vals, 90.0) if ood_vals else None,
                    },
                },
                "execution": {
                    "total_executions": total_exec,
                    "success_or_preview_count": exec_success,
                    "success_rate": round(exec_success / total_exec, 6) if total_exec else 0.0,
                    "permission_denials": self._permission_denials,
                    "permission_denial_rate": (
                        round(self._permission_denials / total_exec, 6) if total_exec else 0.0
                    ),
                    "by_status": dict(self._execution_outcomes),
                    "confirmation_events": dict(self._confirmation_events),
                },
                "stage_latency_ms": {
                    stage: hist.snapshot() for stage, hist in sorted(self._stage_latency.items())
                },
            }

    def recent_traces(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Return newest sanitized request traces up to ``limit``."""
        eff = max(1, min(int(limit), _MAX_TRACES))
        with self._lock:
            items = list(self._traces)[-eff:]
        items.reverse()
        return [t.to_dict() for t in items]

    def render_prometheus(self) -> str:
        """Render bounded-cardinality metrics in Prometheus text exposition format."""
        lines: list[str] = [
            "# HELP toolselect_http_requests_total Total HTTP requests by method, route, status.",
            "# TYPE toolselect_http_requests_total counter",
        ]
        with self._lock:
            for (method, route, status_cls), cnt in sorted(self._http_requests.items()):
                lines.append(
                    f'toolselect_http_requests_total{{method="{method}",route="{route}",'
                    f'status_class="{status_cls}"}} {cnt}'
                )

            lines.extend(
                [
                    "# HELP toolselect_http_duration_ms HTTP request duration histogram (ms).",
                    "# TYPE toolselect_http_duration_ms histogram",
                ]
            )
            for le, cnt in self._http_latency_all.cumulative_buckets():
                lines.append(f'toolselect_http_duration_ms_bucket{{le="{le}"}} {cnt}')
            lines.append(f"toolselect_http_duration_ms_sum {self._http_latency_all.sum_ms:.4f}")
            lines.append(f"toolselect_http_duration_ms_count {self._http_latency_all.count}")

            lines.extend(
                [
                    "# HELP toolselect_inferences_total Total inference calls by outcome.",
                    "# TYPE toolselect_inferences_total counter",
                ]
            )
            for outcome, cnt in sorted(self._routing_outcomes.items()):
                lines.append(f'toolselect_inferences_total{{outcome="{outcome}"}} {cnt}')

            lines.extend(
                [
                    "# HELP toolselect_executions_total Total sandbox executions by status.",
                    "# TYPE toolselect_executions_total counter",
                ]
            )
            for status, cnt in sorted(self._execution_outcomes.items()):
                lines.append(f'toolselect_executions_total{{status="{status}"}} {cnt}')

            lines.extend(
                [
                    "# HELP toolselect_stage_duration_ms Pipeline stage duration histogram (ms).",
                    "# TYPE toolselect_stage_duration_ms histogram",
                ]
            )
            for stage, hist in sorted(self._stage_latency.items()):
                if hist.count == 0:
                    continue
                for le, cnt in hist.cumulative_buckets():
                    lines.append(
                        f'toolselect_stage_duration_ms_bucket{{stage="{stage}",le="{le}"}} {cnt}'
                    )
                lines.append(
                    f'toolselect_stage_duration_ms_sum{{stage="{stage}"}} {hist.sum_ms:.4f}'
                )
                lines.append(f'toolselect_stage_duration_ms_count{{stage="{stage}"}} {hist.count}')

            lines.extend(
                [
                    "# HELP toolselect_validation_failures_total Validation failure counter.",
                    "# TYPE toolselect_validation_failures_total counter",
                    f"toolselect_validation_failures_total {self._validation_failures}",
                    "# HELP toolselect_permission_denials_total Permission denial counter.",
                    "# TYPE toolselect_permission_denials_total counter",
                    f"toolselect_permission_denials_total {self._permission_denials}",
                    "# HELP toolselect_mcp_calls_total Total MCP tool calls.",
                    "# TYPE toolselect_mcp_calls_total counter",
                    f"toolselect_mcp_calls_total {sum(self._mcp_calls.values())}",
                    "# HELP toolselect_mcp_permission_denials_total MCP permission denials.",
                    "# TYPE toolselect_mcp_permission_denials_total counter",
                    f"toolselect_mcp_permission_denials_total {self._mcp_permission_denials}",
                    "# HELP toolselect_mcp_confirmations_required_total "
                    "MCP confirmations required.",
                    "# TYPE toolselect_mcp_confirmations_required_total counter",
                    "toolselect_mcp_confirmations_required_total "
                    f"{self._mcp_confirmations_required}",
                ]
            )
        return "\n".join(lines) + "\n"
