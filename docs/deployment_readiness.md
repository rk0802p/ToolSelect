# ToolSelect Future Deployment Readiness Guide

> **Status:** Planning & architecture assessment only. **No cloud infrastructure, Vercel project, managed database, or public deployment has been provisioned.** ToolSelect currently runs exclusively as a reproducible local application.

---

## 1. Local vs. Public Deployment Gap Analysis

| Concern | Current Local Implementation | Required for Public Deployment |
| --- | --- | --- |
| **Frontend Hosting** | Vite dev server / Nginx container (`frontend/Dockerfile`) | Static CDN hosting (e.g., Vercel, Cloudflare Pages, Netlify) with `VITE_API_BASE_URL` pointing to HTTPS API |
| **Backend Compute** | Single-worker Uvicorn (`127.0.0.1:8000`) | Persistent container service (Fly.io, Render, Cloud Run, Railway) *or* adapted serverless FastAPI |
| **Sandbox Database** | Local SQLite (`artifacts/sandbox/api_sandbox.sqlite3`) | Managed PostgreSQL (with connection pooling) for multi-instance consistency & durability |
| **Ops / Feedback / Registry DB** | Local SQLite (`artifacts/monitoring/ops.sqlite3`) | Managed PostgreSQL + object storage (S3/R2/GCS) for immutable versioned model bundles |
| **Telemetry Persistence** | In-memory `TelemetryCollector` (resets on restart) | Prometheus scrape target, OpenTelemetry collector, or time-series store |
| **Authentication** | HMAC-SHA256 `ts1.*` or SHA-256 static bearer tokens | OIDC / OAuth2 provider (e.g., Auth0, Clerk, Cognito) with short-lived JWTs, rotation, and rate limiting |
| **Secrets Management** | Local `.env` or ephemeral session secrets | Cloud secrets manager (never committed or baked into container images) |
| **CORS & TLS** | `localhost:5173` / `127.0.0.1:5173` HTTP | Strict HTTPS-only origin allowlist + security headers + request throttling |
| **MCP Transport** | Local `stdio` only (`toolselect mcp-serve`) | Streamable HTTP with origin validation and OAuth/bearer auth if remote agents are required |

---

## 2. Vercel Frontend & FastAPI Compatibility Assessment

### Frontend on Vercel
`frontend/` is a standard Vite + React 19 + TypeScript SPA producing static assets under `frontend/dist/`.
- Route-based code splitting isolates Recharts (`EvaluationPage-*.js`), keeping initial JS to `347.19 kB` (`98.28 kB` gzipped).
- No server-side rendering or secrets are required in the browser bundle.
- Setting `VITE_API_BASE_URL` at build time and configuring SPA fallback rewrites (`/* → /index.html`) is sufficient for static deployment.

### FastAPI Backend on Vercel Functions (Constraints Verified via Official Docs)
- **Standard uncompressed bundle limit:** **500 MB** for Python serverless functions (previously 250 MB). The default sparse SVM inference path (`scikit-learn`, `numpy`, `fastapi`, `pydantic`, `model.joblib` `3.77 MiB`, policy dir `6.89 MiB`, zero PyTorch) fits comfortably under this limit.
- **Large Functions (beta):** Up to **5 GB** on Fluid compute (`VERCEL_SUPPORT_LARGE_FUNCTIONS=1`) if optional neural/ONNX models are ever needed.
- **Request/response body limit:** **4.5 MB** (sufficient for natural-language tool routing payloads; large uploads would require presigned object storage URLs).
- **Primary blocker for Vercel Functions:** Serverless functions have **ephemeral filesystems** and no guaranteed single-writer process. SQLite databases (`api_sandbox.sqlite3`, `ops.sqlite3`), in-memory telemetry, and in-process atomic model-bundle pointer swaps would **lose state across cold starts and concurrent instances**.

**Local container footprints (verified via Docker builds):**
- `Dockerfile.backend` (`python:3.11-slim`, non-root `appuser`, inference-only — zero PyTorch, `mcp`, or `pytest`): **`550 MB`** uncompressed.
- `frontend/Dockerfile` (multi-stage Node 22 build → `nginx:1.27-alpine`, `frontend/.dockerignore` keeps build context at `1.72 KB`): **`74.8 MB`** uncompressed.
- Verified with `docker compose up -d` (localhost-bound, healthchecks passing in `20.61s`, read-only artifact mounts, CORS verified, seeded mutation `projects.create_task` → `TSK-503`, confirmation-required `communication.send_email` `202 → 200` + idempotent replay, SQLite task & audit persistence retained across backend restart `tasks 3 → 4 → 4` / `audit 4 → 4` in `7.64s`, zero secrets leaked in logs).

**Recommendation:** If deploying publicly later, host the **frontend on Vercel (or any static CDN)** and the **FastAPI backend as a persistent container** (using `Dockerfile.backend` on Fly.io, Render, Railway, or Google Cloud Run) backed by managed PostgreSQL and object storage for model artifacts.

---

## 3. Recommended Pre-Launch Checklist (When Ready to Deploy)

1. Replace SQLite `sandbox_db` and `ops_db` adapters with PostgreSQL while preserving parameterized queries, foreign keys, transactions, idempotency keys, and tenant isolation.
2. Add rate limiting, request-size enforcement at the reverse proxy, and structured JSON log shipping.
3. Integrate an OIDC/OAuth2 identity provider and automated secret rotation.
4. Store versioned, checksum-verified model bundles in immutable object storage and load them at container startup.
5. Export Prometheus metrics to an external scraper so telemetry survives container restarts.
6. Run an independent security review and load test before exposing any public endpoint.
7. Keep public demos strictly confined to **synthetic sandbox data** and dry-run defaults (`execution_authorized=False` on all inference routes).
