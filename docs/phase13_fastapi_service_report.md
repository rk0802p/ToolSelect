# Phase 13 Report — FastAPI Inference, Tool Execution & Management API

**Status:** Complete (local, uncommitted on `main`)  
**API Version:** `v1` (`app_version = 0.1.0`)  
**Catalog:** `catalog/tools_v2.json` (`2.0.0`, 30/30 executable in sandbox)  
**Serving Topology:** Single-worker ASGI (`uvicorn --factory toolselect.api.app:create_app_from_env`) with persistent in-process model lifecycle and WAL-mode SQLite sandbox.

---

## 1. Architecture Summary

Phase 13 exposes the existing ToolSelect ML, retrieval, extraction, validation, and sandbox execution layers through a modular, versioned FastAPI service (`src/toolselect/api/`):

```text
src/toolselect/api/
├── __init__.py          # Exports create_app, ApiSettings
├── config.py            # Environment-driven ApiSettings (required secrets, CORS, limits)
├── errors.py            # ApiError, sanitized handlers, correlation ID & latency middleware
├── schemas.py           # Versioned Pydantic v2 contracts (extra="forbid" on requests)
├── auth.py              # HMAC-SHA256 ts1.* tokens & SHA-256 hashed static token registry
├── services.py          # Thread-safe ModelRegistry + SandboxService lifecycle wrappers
├── app.py               # FastAPI factory, lifespan hooks, restricted CORS
└── routers/
    ├── health.py        # /health/live, /health/ready, /api/v1/meta
    ├── catalog.py       # /api/v1/catalog/{tools,tools/{id},tools/{id}/requirements,meta}
    ├── inference.py     # /api/v1/inference/{classify,retrieve,extract,validate,propose}
    ├── execution.py     # /api/v1/execution/{plan,dry-run,execute,confirm,proposals/execute,results/{id},audit}
    └── sandbox.py       # /api/v1/sandbox/{entities,admin/init,admin/reset}
```

### Key Architectural Upgrades Over Phase 9–12 CLI

- **Persistent model loading:** `ModelRegistry` loads and checksum-verifies the catalog, Phase 9 policy, Phase 8 calibrator, classifier, reference index, optional MiniLM ONNX encoder, and Phase 10 retrieval index **once at startup**, eliminating per-request artifact reloading.
- **Conditional embeddings:** `ModelRegistry` skips initializing MiniLM whenever a policy has `requires_embeddings=False` and `ref_index.minilm_train_matrix is None`. For `svm_wordchar_c1_hinge`, the Phase 9 reference index includes a MiniLM matrix for cosine OOD similarity, so MiniLM is loaded once and reused safely under a `threading.RLock`.
- **Environment-sourced secrets:** `sandbox_auth.py` and `SandboxExecutor` now accept an optional `binding_secret: bytes` parameter; `ApiSettings.from_env()` strictly requires `TOOLSELECT_AUTH_SECRET` and `TOOLSELECT_CONFIRMATION_SECRET` (>= 16 chars) with zero hardcoded production defaults.
- **Strict request & error hygiene:** All request schemas set `extra="forbid"` so spoofed fields like `client_authorized` or `role` fail with `422`. Unhandled exceptions return sanitized JSON containing only `correlation_id`.

---

## 2. Endpoint Inventory

| Group | Method & Path | Auth | Purpose |
| --- | --- | --- | --- |
| Health | `GET /health/live` | Public | Process liveness check |
| Health | `GET /health/ready` | Public | Readiness across catalog, policy/classifier, encoder, retrieval index, and sandbox DB (`200` / `503`) |
| Health | `GET /api/v1/meta` | Public | App/API/catalog/model/policy versions, role list, startup timing (no secrets or paths) |
| Catalog | `GET /api/v1/catalog/tools` | Public | Paginated list with `domain`, `risk_level`, `confirmation_policy` filters |
| Catalog | `GET /api/v1/catalog/tools/{tool_id}` | Public | Full tool schema and sandbox executability flag |
| Catalog | `GET /api/v1/catalog/tools/{tool_id}/requirements` | Public | Required, optional, and conditional (`anyOf`) arguments |
| Catalog | `GET /api/v1/catalog/meta` | Public | Domain/risk distributions and executable count |
| Inference | `POST /api/v1/inference/classify` | Public (RO) | Phase 8+9 calibrated routing, OOD scores & abstention |
| Inference | `POST /api/v1/inference/retrieve` | Public (RO) | Top-k tool retrieval (`score_type=retrieval_similarity_not_probability`) |
| Inference | `POST /api/v1/inference/extract` | Public (RO) | Schema-aware argument extraction & normalization |
| Inference | `POST /api/v1/inference/validate` | Public (RO) | Strict JSON-Schema argument validation |
| Inference | `POST /api/v1/inference/propose` | Public (RO) | Unified Phases 9→11 `ToolProposal` (abstention preserved) |
| Execution | `POST /api/v1/execution/plan` | Bearer | Validated, authorized `ExecutionPlan` without mutation |
| Execution | `POST /api/v1/execution/dry-run` | Bearer | Preview side effects (`dry_run=True`, no DB writes) |
| Execution | `POST /api/v1/execution/execute` | Bearer | Execute tool under server-side RBAC, confirmation & idempotency |
| Execution | `POST /api/v1/execution/confirm` | Bearer | Consume bound confirmation atomically and execute |
| Execution | `POST /api/v1/execution/proposals/execute` | Bearer | End-to-end Phases 9→11→12 (defaults to `dry_run=True`) |
| Execution | `GET /api/v1/execution/results/{correlation_id}` | Bearer | Tenant-scoped lookup of recorded execution audit rows |
| Execution | `GET /api/v1/execution/audit` | Bearer | Paginated, redacted audit history (self-only unless `admin`) |
| Sandbox | `GET /api/v1/sandbox/entities` | Bearer | Tenant-scoped entity inspection (denied for `restricted`) |
| Sandbox | `POST /api/v1/sandbox/admin/init` | Admin + flag | Schema migration & integrity check |
| Sandbox | `POST /api/v1/sandbox/admin/reset` | Admin + flag + confirm | Guarded sandbox reset & optional re-seed |

OpenAPI docs are served at `/docs` and `/api/v1/openapi.json`.

---

## 3. Authentication & Security Boundaries

- **Bearer tokens:** Supports HMAC-SHA256 signed `ts1.<payload>.<sig>` tokens (`issue_access_token` / `verify_access_token`) and SHA-256 hashed static tokens loaded from `TOOLSELECT_AUTH_TOKENS_JSON`. All comparisons use `hmac.compare_digest`.
- **RBAC & tenancy:** Supports all 10 sandbox roles (`admin`, `operator`, `finance_analyst`, `commerce_agent`, `support_agent`, `project_manager`, `comms_agent`, `docs_editor`, `viewer`, `restricted`). Actor identity and `sandbox_id` come strictly from the verified token — client headers (`X-Role`, `X-Actor-Id`) and extra body fields are ignored or rejected.
- **CORS:** Explicit allowlist via `TOOLSELECT_CORS_ORIGINS` (default `http://localhost:5173,http://127.0.0.1:5173`). Wildcard `*` is rejected by `ApiSettings`.
- **Input limits:** Configurable `max_request_chars` (default `2000`, `413` on overflow) and `max_top_k` (default `20`, `422` on overflow).
- **Read-only inference:** Inference endpoints never touch the sandbox database or write audit records.

---

## 4. Actual Local Benchmark Results

Measured in-process via FastAPI `TestClient` (Windows 11, Python 3.11.9, single-worker, persistent `ModelRegistry` with `svm_wordchar_c1_hinge` + MiniLM OOD reference index + Phase 10 `index_v2_full` + SQLite WAL sandbox; raw data in gitignored `artifacts/api_phase13/benchmark_phase13.json`):

| Metric | Value | Notes |
| --- | ---: | --- |
| Cold app startup (total) | `1,314.7 ms` | Includes FastAPI app creation, model init, DB migrate/seed |
| Model initialization (`startup_ms`) | `775.6 ms` | Paid once per process lifetime |
| RSS before startup → after startup | `139.3 → 303.7 MiB` | Delta `+164.4 MiB` |
| `POST /api/v1/inference/classify` (warm) | p50 `42.25 ms` / p95 `47.14 ms` | `runs=30`, `warmup=5`; dominated by MiniLM ONNX encoding |
| `POST /api/v1/inference/retrieve` (`tfidf_wordchar`) | p50 `4.20 ms` / p95 `5.06 ms` | `runs=30`, `warmup=5`; lexical only, no MiniLM |
| `POST /api/v1/inference/propose` (warm) | p50 `42.83 ms` / p95 `47.00 ms` | `runs=30`, `warmup=5`; Phase 11 extraction adds ~0.6 ms |
| `POST /api/v1/execution/execute` (sandbox read) | p50 `7.50 ms` / p95 `11.22 ms` | `runs=30`, `warmup=5`; includes HTTP + auth + RBAC + SQLite + audit |
| `POST /api/v1/execution/proposals/execute` (dry-run) | p50 `47.73 ms` / p95 `54.00 ms` | `runs=30`, `warmup=5`; full Phases 9→11→12 |
| Concurrent `/inference/propose` (4 threads, 40 reqs) | `23.66 req/s` (`1.691 s`) | Serialized by `ModelRegistry._lock` |

**Key Phase 14 bottleneck:** Warm classification latency (~42 ms) is dominated by the FP32 MiniLM ONNX encoder called for reference-index OOD similarity. Quantizing MiniLM (INT8) and/or exporting the full routing stack to ONNX Runtime in Phase 14 directly targets this latency and RSS footprint.

---

## 5. Verification & Local Startup

### Install & Run Locally (PowerShell)

```powershell
uv sync --inexact --extra classical --extra api --extra embeddings --group dev

$env:TOOLSELECT_AUTH_SECRET = "<at-least-16-random-chars>"
$env:TOOLSELECT_CONFIRMATION_SECRET = "<at-least-16-random-chars>"
uv run uvicorn --factory toolselect.api.app:create_app_from_env --host 127.0.0.1 --port 8000
```

### Automated Tests (`tests/test_phase13_api.py`)

- `8 passed in 10.03s` covering config/secret validation, wildcard CORS rejection, liveness/readiness (`200` and `503` on missing artifact), metadata redaction, catalog filtering/pagination/`anyOf` requirements, inference endpoints/limits/abstention/read-only invariant, bearer auth/tamper/expiry/spoofing/RBAC/cross-tenant isolation, confirmation lifecycle (dry-run, `202`, tamper `409`, cross-actor `409`, concurrent double-spend race `[200, 409]`, replay `409`), idempotency replay & conflict, correlation-id lookup, end-to-end `proposals/execute`, and guarded admin reset.

---

## 6. Limitations & Phase 14 Readiness

- **Single-process SQLite topology:** Designed for single-worker local serving. Multi-worker/multi-node scaling requires PostgreSQL behind `SandboxDatabase` and an external lock/cache for confirmations and rate limits.
- **No rate limiting or observability backend yet:** Structured request logging and `X-Response-Time-Ms` headers are present; metrics dashboards, tracing, and drift monitoring belong to Phase 17.
- **No ONNX export / quantization of routing stack yet:** Deferred to **Phase 14**.
- **Readiness:** Phase 13 is complete and ready for **Phase 14** (ONNX export, quantization, parity tests, and CPU inference optimization).
