# Phase 17 — Monitoring, Observability, Reviewed Feedback, Model Versioning and Rollback

**Status:** Complete locally (not committed, pushed, or deployed)

## 1. Objective & Scope

Phase 17 adds lightweight operational observability, privacy-conscious telemetry, statistical drift detection, a reviewed feedback workflow with isolated candidate dataset export, and an immutable versioned model-bundle registry with atomic promotion and rollback — without introducing heavy infrastructure or violating the frozen Phase 15 evaluation protocol.

## 2. Architecture Summary

| Module | Responsibility |
| --- | --- |
| `src/toolselect/observability.py` | `LatencyHistogram` (fixed buckets + bounded percentile buffer), `TelemetryCollector` (bounded-cardinality counters, stage timings, observable score reservoirs, sanitized trace ring buffer), `redact_text`, and dependency-free Prometheus exposition (`render_prometheus`). |
| `src/toolselect/drift.py` | Pure NumPy/stdlib `compute_psi`, `compute_js_divergence`, `evaluate_numeric_drift`, `evaluate_categorical_drift`, `evaluate_rate_drift`, and policy/dev reference extraction. Enforces configurable `min_samples` (default `30`), returning `insufficient_data` instead of false alerts. |
| `src/toolselect/feedback.py` | Dedicated SQLite `OpsDatabase` (`artifacts/monitoring/ops.sqlite3`, WAL mode, foreign keys on) storing privacy-redacted feedback records, review state machine transitions, duplicate detection via SHA-256 fingerprint, and controlled candidate JSONL exports that refuse to touch frozen `dataset-v1.3-draft`. |
| `src/toolselect/model_registry.py` | SQLite-backed immutable model-bundle registry tracking classifier, calibrator, OOD policy, catalog hash, dataset hash, checksums, compatibility status, lifecycle states (`registered`, `validated`, `active`, `inactive`, `archived`), and lifecycle events. |
| `src/toolselect/api/services.py` | Atomic `ModelRegistry.activate_policy_bundle()` that loads and verifies the new bundle *before* swapping live pointers under `self._lock`, preventing concurrent requests from seeing partially switched components. |
| `src/toolselect/api/routers/monitoring.py` | Authenticated REST endpoints for metrics, sanitized traces, drift checks, Prometheus text exposition, feedback lifecycle, candidate export, and model bundle registration/validation/activation/rollback. |
| `frontend/src/pages/OperationsPage.tsx` | Light-first Operations workspace with 4 tabs (`Live Metrics`, `Drift Checks`, `Feedback Queue`, `Model Registry`), honest empty states, explicit live-vs-frozen disclaimers, and admin-only confirmation controls for rollback. |
| `frontend/src/components/FeedbackStrip.tsx` | Inline feedback submission strip on Workbench proposal results for signed-in users. |
| `frontend/src/App.tsx` | Route-based `React.lazy` + `Suspense` code splitting isolating the Recharts-heavy `EvaluationPage`. |

## 3. API Endpoints Added

| Method & Path | Auth | Description |
| --- | --- | --- |
| `GET /api/v1/monitoring/summary` | Bearer | Bounded HTTP, inference, stage-latency, execution, and feedback-queue summary (`live_accuracy_available: false`). |
| `GET /api/v1/monitoring/traces` | Admin | Recent sanitized request traces (no raw prompts, bearer tokens, or unredacted arguments). |
| `GET /api/v1/monitoring/drift` | Bearer | PSI, JS divergence, and rate-shift checks vs. authorized policy/dev reference distributions. |
| `GET /api/v1/monitoring/metrics` | Admin | Prometheus text exposition (`text/plain; version=0.0.4`). |
| `POST /api/v1/feedback` | Bearer | Submit privacy-redacted structured feedback with SHA-256 deduplication (`is_human_verified=false`). |
| `GET /api/v1/feedback` | Bearer | Tenant-scoped feedback list (non-admins see own actor records; admins see all in sandbox). |
| `POST /api/v1/feedback/{id}/review` | Admin | Advance review state (`submitted` → `under_review` / `accepted_correction` / `rejected` / `unresolved`). |
| `POST /api/v1/feedback/export` | Admin | Export eligible `accepted_correction` records to a separate candidate JSONL with conflict/duplicate filtering. |
| `GET /api/v1/models` | Bearer | List registered immutable model bundles plus active and rollback target pointers. |
| `GET /api/v1/models/events` | Bearer | List model lifecycle event history. |
| `POST /api/v1/models/register` | Admin | Register a server-side policy bundle confined to `allowed_artifacts_root`. |
| `POST /api/v1/models/{id}/validate` | Admin | Re-verify checksums, catalog hash, and class alignment. |
| `POST /api/v1/models/{id}/activate` | Admin | Atomically verify and promote a compatible model bundle. |
| `POST /api/v1/models/rollback` | Admin | Atomically roll back to a previous compatible bundle (`confirm_rollback: true` required). |

## 4. Measured Benchmarks (Local In-Process `TestClient`)

Measured after Phase 17 instrumentation using `svm_wordchar_c1_hinge` default bundle (sparse SVM + OOD pruning, SQLite WAL, `n=10` warmup):

| Operation | Sample Count | p50 | p95 | Mean | Notes |
| --- | --- | --- | --- | --- | --- |
| Warm proposal (`POST /api/v1/inference/propose`) | 50 | `6.30 ms` | `7.86 ms` | `6.48 ms` | Includes ASGI middleware, tracing, histogram, outcome recording (~1.0 ms above Phase 14 `5.27 ms` uninstrumented p50). |
| Feedback persistence (`POST /api/v1/feedback`) | 20 | `10.97 ms` | `18.89 ms` | `11.86 ms` | Redaction + SHA-256 dedup + SQLite WAL commit. |
| Atomic bundle activation (`SVM` → `LR`) | 1 | `442.22 ms` | — | — | Checksum check + artifact load + lock-protected pointer swap (`HTTP 200`). |
| Atomic bundle rollback (`LR` → `SVM`) | 1 | `432.32 ms` | — | — | Checksum check + artifact load + lock-protected pointer swap (`HTTP 200`). |

### Frontend Bundle Optimization (Route-Based Code Splitting)

Lazy-loading `EvaluationPage` (which pulls in `recharts`) reduced the initial application JavaScript bundle substantially:

- Before Phase 17: single chunk `index-*.js` ~`785 kB` minified (~`227 kB` gzipped).
- After Phase 17:
  - `dist/assets/index-9aGNu6LL.js`: **`344.75 kB`** minified (**`97.70 kB`** gzipped, **-56.1%** initial JS).
  - `dist/assets/EvaluationPage-D6T5clow.js`: **`469.61 kB`** minified (**`133.74 kB`** gzipped, loaded on demand).

## 5. Privacy, Safety & Integrity Guarantees

- **No raw prompts/secrets in telemetry:** `TelemetryCollector` stores only correlation IDs, bounded route groups, status codes, stage timings, tool/domain counts, and scalar scores; `redact_text` strips bearer tokens, key/value secrets, emails, and card-like numbers from feedback excerpts/notes.
- **No fake accuracy:** Monitoring responses explicitly report `live_accuracy_available: false`. Live distributions are never presented as measured accuracy.
- **Protected datasets:** Feedback export explicitly refuses paths matching `dataset-v1.3-draft`, `data/processed/v1_3`, `pilot_test`, or `challenge`. Automated/user feedback is never marked `is_human_verified=true` and never triggers automatic retraining.
- **Authorized immutable bundles:** Promotion and rollback require the `admin` role; rollback requires explicit `confirm_rollback=true`.

## 6. Verification Summary

- `uv run pytest tests/test_phase17_monitoring.py -v` → **7/7 passed** (redaction, histograms, cardinality, Prometheus, drift insufficient-data/shift, feedback dedup/transitions/export guard, live API atomic promotion/rollback under concurrent inference).
- `uv run pytest tests/test_phase13_api.py tests/test_phase14_optimization.py tests/test_phase17_monitoring.py tests/test_cli.py -q` → backend regression suite run (see final report).
- `uv lock --check` → passed (`56 packages`).
- `uv run ruff check` & `ruff format` → passed on all Phase 17 files.
- Frontend `npm run typecheck`, `npm run lint` (0 errors, 5 pre-existing react-refresh warnings), `npm test` (**5/5 passed**), `npm run build` (**passed** with code splitting).

## 7. Known Limitations & Phase 18 Readiness

- In-memory telemetry resets on process restart (feedback and model registry state persist in SQLite `ops.sqlite3`).
- Drift checks approximate numeric reference distributions as Gaussian around policy-split mean/std; non-Gaussian distributions (e.g., bimodal confidence near 1.0) should be upgraded to stored empirical quantile bins in future iterations.
- Playwright is not yet installed in this environment (low-RAM laptop constraint); browser E2E verification used isolated Vitest/Testing Library integration tests plus the live API.
- Ready to proceed to **Phase 18** (optional MCP discovery / agent integration) or commit/publish Phases 16–17 when instructed.
