# Phase 16 — ToolSelect Interactive React/TypeScript Workbench

**Status:** Complete (local verification passed; not committed, pushed, or deployed).

## 1. Objective

Phase 16 delivers a light-first, technical React/TypeScript web workbench under `frontend/` connected directly to the live Phase 13–14 FastAPI backend (`/api/v1/*`, `/health/*`) and backed by a sanitized aggregate snapshot of the frozen Phase 14–15 evaluation results.

## 2. Technology Stack

- **Framework & Build:** React 19, TypeScript (`strict: true`), Vite 7
- **Styling:** Tailwind CSS v4 (`@tailwindcss/vite`) with custom light-first neutral/slate-teal tokens (`#F5F6F8` canvas, `#FFFFFF` panels, `#E2E6EC` hairline borders, `#0F4C5C` primary accent)
- **Icons & Charts:** `lucide-react`, `recharts`
- **Testing & Linting:** Vitest, Testing Library (`@testing-library/react`, `@testing-library/user-event`, `@testing-library/jest-dom`), jsdom, ESLint, `tsc -b`

No unnecessary UI kits, glassmorphism effects, or embedded secrets were added.

## 3. Page Inventory

| Route / View | Purpose | Backend Endpoints Used |
| --- | --- | --- |
| **Workbench** (`WorkbenchPage.tsx`) | Natural-language request input, synthetic example prompts, `top_k` / optional `reference_datetime` / retrieval compare toggle, 8-stage pipeline strip, candidate ranking bars, OOD/abstention evidence, schema-aware argument editor with source evidence vs `User-edited` badge, revalidation, Plan/Dry-Run/Execute/Confirm workflow, JSON inspector | `POST /api/v1/inference/propose`, `POST /api/v1/inference/retrieve`, `POST /api/v1/inference/validate`, `GET /api/v1/catalog/tools/{id}/requirements`, `POST /api/v1/execution/plan`, `POST /api/v1/execution/dry-run`, `POST /api/v1/execution/execute`, `POST /api/v1/execution/confirm` |
| **Tool Catalog** (`CatalogPage.tsx`) | Searchable, filterable explorer across all 30 tools (domain, risk level, search query), detail view showing descriptions, permissions, confirmation policy, confusable tools, required/optional/conditional (`anyOf`) arguments, enum values, and "Try in Workbench" | `GET /api/v1/catalog/meta`, `GET /api/v1/catalog/tools`, `GET /api/v1/catalog/tools/{id}` |
| **Model Evaluation** (`EvaluationPage.tsx`) | Interactive dashboard across 5 tabs (`Overview & Limitations`, `Classification`, `Calibration & OOD`, `Retrieval & Extraction`, `Optimization & Robustness`) using verified frozen aggregate JSON | Static sanitized `public/data/evaluation_summary.json` |
| **Sandbox** (`SandboxPage.tsx`) | Auth-gated entity explorer covering 16 entity types grouped by 6 business domains + tenancy, client-side row search, limit control, and admin-only reset modal requiring typing `RESET` | `GET /api/v1/sandbox/entities`, `POST /api/v1/sandbox/admin/reset` |
| **Execution History** (`HistoryPage.tsx`) | Auth-gated, tenant-isolated audit trail with tool/status filters, correlation ID lookup, pagination, redacted arguments, and full JSON detail | `GET /api/v1/execution/audit`, `GET /api/v1/execution/results/{correlation_id}` |
| **System & Auth** (`StatusAuthPage.tsx`) | Live readiness component cards, active runtime metadata (model, policy, runtime, OOD feature mode, embedding pruning state, RBAC roles), and `sessionStorage`-only bearer token sign-in/out | `GET /health/ready`, `GET /api/v1/meta` |

## 4. Safety & UX Invariants

- **Strict abstention preservation:** When policy returns `abstain`, `no_tool`, or `multi_intent_defer`, the UI explicitly renders skipped pipeline stages and displays *"Argument extraction intentionally skipped."*
- **No fabricated evidence:** Manually modified or supplied argument values are labeled `User-edited` and never presented as model-extracted spans.
- **No auto-execution:** Clicking *Analyze Request* never runs tool mutations.
- **Confirmation invalidation:** Editing any argument after a plan or `confirmation_required` (`202`) response immediately clears the pending plan/confirmation and requires generating a fresh plan.
- **Auth hygiene:** Bearer tokens are stored only in browser `sessionStorage` and are never hardcoded or embedded in the JS bundle. The frontend never assigns roles to itself.
- **Sanitized evaluation data:** `frontend/public/data/evaluation_summary.json` contains only aggregate Phase 14–15 metrics — zero raw test records, challenge records, local paths, or machine details.

## 5. Browser Verification Findings & Fixes

Live verification against FastAPI (`127.0.0.1:8000`) and Vite (`127.0.0.1:5173`) caught and resolved three issues:

1. **Candidate ranking field mismatch (Bug):** The live API returns `calibrated_prob` on `candidate_tools` entries; `WorkbenchPage.tsx` initially checked `calibrated_probability`, `probability`, and `score`, causing `0.0%` bars. Updated `types.ts` and `WorkbenchPage.tsx` to read `calibrated_prob` first, verified live at `100.0%` for rank 1 `finance.search_invoices`.
2. **Chart legend overlap (Visual):** On `Model Evaluation -> Classification`, angled x-axis tick labels overlapped the bottom legend. Moved the legend to `verticalAlign="top"` with increased `bottom` margin and `XAxis` height; verified zero overlap at `1440×900`.
3. **Mobile status accessibility (A11y):** Added an explicit `aria-label` to the header API status badge in `Layout.tsx` because its visible text hides on narrow mobile widths.

## 6. Verification Summary

| Check | Result |
| --- | --- |
| `npm run typecheck` (`tsc --noEmit`) | Passed (0 errors) |
| `npm run lint` (`eslint .`) | Passed (0 errors, 5 non-blocking `react-refresh/only-export-components` warnings) |
| `npm test` (`vitest run`) | Passed (`4/4` tests) |
| `npm run build` (`tsc -b && vite build`) | Passed (note: Vite reports single chunk > 500 kB due to Recharts; code-splitting can be added in a later polish pass) |
| Backend regression (`pytest tests/test_phase13_api.py tests/test_phase14_optimization.py tests/test_cli.py`) | Passed (`18/18` tests in `11.18s`) |
| Browser verification (desktop `1440×900` + mobile `390×844`) | Passed across all 6 views, 0 console errors, no horizontal overflow |

## 7. Local Startup Commands

```powershell
# Terminal 1 — FastAPI backend (ephemeral local secrets)
$env:TOOLSELECT_AUTH_SECRET = "<min-16-char-secret>"
$env:TOOLSELECT_CONFIRMATION_SECRET = "<min-16-char-secret>"
$env:TOOLSELECT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
uv run uvicorn --factory toolselect.api.app:create_app_from_env --host 127.0.0.1 --port 8000

# Terminal 2 — React/TypeScript workbench
Set-Location frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

## 8. Limitations & Phase 17 Readiness

- **Authentication flow:** Users currently paste a server-issued `ts1.*` or static bearer token into *System & Auth* (appropriate for local synthetic demos; production hosting auth belongs to deployment).
- **Bundle chunk size:** Recharts is bundled into the main chunk (`~785 kB` minified / `~227 kB` gzipped). Dynamic route-level imports can split it in a future pass.
- **No automated Playwright E2E CI job yet:** Live browser verification was executed interactively against local FastAPI + Vite; Vitest covers UI state/integration with mocked `fetch`.
- **No live monitoring dashboard yet:** Ready for **Phase 17 — Monitoring, Reviewed Feedback, Model Versioning and Rollback**.
