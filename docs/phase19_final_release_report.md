# Phase 19 Report — Final Release, Reproducibility and Deployment Readiness

**Status:** Complete local release (**all 20 phases, 0–19, implemented; public deployment intentionally excluded**).  
**Milestone Scope:** ToolSelect Phases 0–19 implemented and verified as a reproducible, polished local applied ML application.

---

## 1. Completed Phase Inventory (0–19)

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Project specification, scope, safety invariants (`PROJECT_SPEC.md`) | Complete |
| 1 | Repository, Python 3.11 + `uv.lock`, CLI, Ruff, pytest, CI | Complete |
| 2 | Versioned 30-tool catalog (`catalog/tools_v2.json`), schemas, RBAC metadata | Complete |
| 3 | Pilot dataset & template-family group-aware splits | Complete |
| 4 | Keyword & classical sparse TF-IDF baselines (NB, LR, Linear SVM) | Complete |
| 5 | Expanded `dataset-v1.3-draft` (`6,215` synthetic records), autonomous verification, 5-way split | Complete |
| 6 | Frozen ONNX MiniLM embeddings & float32 feature cache | Complete |
| 7 | Dense classifiers & CPU-only PyTorch neural models | Complete |
| 8 | Independent probability calibration (`temperature_scaling`, Platt/log-prob) | Complete |
| 9 | OOD detection, abstention policy & selective prediction | Complete |
| 10 | Semantic retrieval, learned reranking, dynamic catalog & unseen-tool holdout | Complete |
| 11 | Deterministic schema-aware extraction, weak-BIO tagger, strict validation | Complete |
| 12 | SQLite synthetic sandbox (30/30 handlers, RBAC, bound confirmations, idempotency, audit) | Complete |
| 13 | Versioned `/api/v1` FastAPI service, auth, persistent lifecycle, OpenAPI | Complete |
| 14 | ONNX FP32 export, INT8 parity audit & dependency-aware OOD pruning (`8.17×` faster) | Complete |
| 15 | Frozen final evaluation (`test` + separate `240`-record AI challenge), robustness, ablations | Complete |
| 16 | Light-first React 19 + TypeScript + Tailwind v4 + Recharts workbench (`frontend/`) | Complete |
| 17 | Monitoring, Prometheus metrics, PSI/JS drift, feedback workflow, model registry & rollback | Complete |
| 18 | Optional least-privilege `stdio` MCP server (`toolselect mcp-serve`) | Complete |
| 19 | Release audit, bootstrap/start/demo scripts, Docker support, model/benchmark cards, deployment guide | Complete |

---

## 2. Genuine Defects Found & Fixed in Phase 19

1. **`ApiSettings.from_env()` ignored runtime/optimization env vars (`src/toolselect/api/config.py`):** `.env.example` documented `TOOLSELECT_PRUNE_UNUSED_OOD_FEATURES`, yet `from_env()` omitted `TOOLSELECT_INFERENCE_RUNTIME`, `TOOLSELECT_PRUNE_UNUSED_OOD_FEATURES`, `TOOLSELECT_ONNX_ARTIFACT_DIR`, and `TOOLSELECT_ORT_NUM_THREADS`. Wired all four cleanly.
2. **Unconditional optional imports in `tests/test_phase18_mcp.py`:** Module-level imports of `anyio` and `mcp_server` would fail collection when running `pytest` without `--extra mcp`. Guarded with `pytest.importorskip` so core tests pass with or without the optional extra.
3. **Stale `sdist` excludes (`pyproject.toml`):** Added `/CONTRIBUTING.md`, `/frontend/node_modules`, and `/frontend/dist`.
4. **Flaky lazy-chunk `waitFor` timeout (`frontend/src/test/App.test.tsx`):** Under concurrent CPU load, lazy-loading `EvaluationPage` + Recharts exceeded Testing Library's default `1000 ms` `waitFor` timeout. Raised timeout to `5000 ms` on that assertion.
5. **Stale `docs/architecture.md` and `README.md`:** Updated both from Phase 11/15 snapshots to reflect complete Phases 0–19.
6. **CI workflow gap (`.github/workflows/ci.yml`):** Added `--extra mcp` to backend CI and added a dedicated `frontend` job (`npm ci`, `typecheck`, `lint`, `test`, `build`).
7. **Ruff formatting/lint cleanup:** Fixed `E501` line lengths in `scripts/{bootstrap_local,demo_workflows}.py` and formatted `src/toolselect/api/services.py`.

---

## 3. Reproducible Local Setup & Startup

- **Bootstrap checker / minimal preparer:** `uv run python scripts/bootstrap_local.py` (check) and `--prepare` (trains only missing sparse SVM, calibration, and OOD policy artifacts — skips heavy neural/challenge runs). Verified all tracked inputs, minimal artifacts, and optional artifacts present.
- **Windows startup/shutdown helpers:** `scripts/start_local.ps1` (loads `.env` or generates ephemeral session secrets; binds strictly to `127.0.0.1`) and `scripts/stop_local.ps1`.
- **Docker containerization:** Added inference-only `Dockerfile.backend` (no PyTorch/training extras, non-root `appuser`, healthcheck, single Uvicorn worker), multi-stage `frontend/Dockerfile` + `frontend/nginx.conf`, localhost-bound `docker-compose.yml` (persistent SQLite volumes, read-only artifact mounts), and `.dockerignore`.
- **Docker verification status:** Updated in Section 9 below — images built (`550 MB` backend, `74.8 MB` frontend) and Compose runtime, seeded mutations (`TSK-503` + confirmed email), idempotent replay, and restart persistence verified end-to-end.

---

## 4. Verified Demonstration Workflows

Executed `uv run python scripts/demo_workflows.py` end-to-end against the real FastAPI app with isolated temporary SQLite databases (zero sealed test or challenge records):

1. `GET /health/ready` & `/api/v1/meta` → `ready: true`, `svm_wordchar_c1_hinge+temperature_scaling`, `native_sklearn`, `uncertainty_only_sparse`, `requires_embeddings: false`.
2. Routing & extraction (`"Find overdue invoices for Acme Corp in USD"`) → `ready_for_phase12_auth`, `finance.search_invoices`, `{"customer_query": "Acme Corp", "status": "overdue"}`, `execution_authorized: false`.
3. Unsupported request (`"Book me a round-trip flight to Tokyo next Tuesday"`) → `routing_abstain`, `selected_tool: null`, `execution_authorized: false`.
4. Missing-argument request (`"Send an email to the customer"`) → `routing_abstain`, `selected_tool: null`.
5. Retrieval (`"check order shipment status"`, `tfidf_wordchar`, `top_k=3`) → `commerce.get_order_status` (`0.1523`), `commerce.check_inventory` (`0.1438`), `commerce.cancel_order` (`0.1329`).
6. Dry-run preview (`finance.search_invoices`) → `HTTP 200`, `dry_run_preview`.
7. RBAC denial (`viewer` calling `communication.send_email`) → `HTTP 403`, `permission_denied` / `missing_permissions`.
8. Confirmation-required mutation (`comms_agent`) → `HTTP 202`, `confirmation_required` (`cnf_*`) → bound confirm → `HTTP 200 success` → identical-idempotency-key replay safely returns cached `HTTP 200 success` without duplicate mutation.
9. Audit inspection → `HTTP 200`, `5` redacted tenant-scoped events.
10. Monitoring & feedback → feedback `HTTP 201`, `live_accuracy_available: false`, `total_http_requests: 13`.
11. Model registry → active `svm_wordchar_c1_hinge__94925463`, `4` registered bundles.
12. MCP status → `sdk_available: true`, `transport: stdio`, `30` discoverable tools, `7` default meta-tools, `allow_sandbox_execution: false`, `admin_tools_exposed: false`.

---

## 5. Final Verification Suite Results

| Check | Exact Result |
| --- | --- |
| Full backend suite (`uv run pytest -q`) | **`251 passed, 0 failed, 1 deselected`** (`73.45s`; deselected: `embeddings_model` opt-in test) |
| Ruff lint (`uv run ruff check .`) | **All checks passed** |
| Ruff format (`uv run ruff format --check .`) | **123 files already formatted** |
| Dependency lockfile (`uv lock --check`) | **Resolved 72 packages** |
| Frontend typecheck (`npm run typecheck`) | **Passed (0 errors)** |
| Frontend lint (`npm run lint`) | **Passed (0 errors, 5 pre-existing `react-refresh` warnings)** |
| Frontend tests (`npm test`) | **`5 passed, 0 failed`** (`3.44s`, Vitest) |
| Frontend production build (`npm run build`) | **Passed** (`index-DniRmym0.js` `347.19 kB` / `98.28 kB` gz; lazy `EvaluationPage-D3z0n-1O.js` `469.61 kB` / `133.74 kB` gz) |
| Docker Compose syntax (`docker compose config --quiet`) | **Passed** (container builds/runs not executed — daemon stopped) |
| Interactive browser verification | Previously verified in Phases 16–18 (desktop `1440×900` + mobile `390×844`, 0 console errors, no overflow; screenshots saved in local brain artifacts) |

---

## 6. Security, Privacy & Hygiene Findings

- **No hardcoded secrets:** Auth/confirmation secrets are required from environment variables (min 16 chars) or generated ephemerally per local session in `scripts/start_local.ps1`.
- **No privilege escalation:** Role, actor ID, and sandbox ID derive solely from server-side signed `ts1.*` tokens or SHA-256 hashed static tokens. MCP rejects forbidden privilege arguments.
- **Tenant isolation & confirmation binding:** Cross-tenant access denied; confirmation consumption requires matching `confirmation_id`, `tool_id`, and `arguments`.
- **CORS & error sanitization:** Wildcard `*` CORS rejected; unhandled exceptions return sanitized JSON with `correlation_id`.
- **Private & generated files ignored:** Verified via `git check-ignore -v` and `git ls-files` (see Section 14 check below).
- **Security caveat:** ToolSelect has **not** undergone a formal external penetration test or security certification.

---

## 7. Documentation Deliverables

- [docs/model_card.md](model_card.md) — Primary `svm_wordchar_c1_hinge` model card
- [docs/benchmark_summary.md](benchmark_summary.md) — Consolidated Phases 4–18 metrics
- [docs/deployment_readiness.md](deployment_readiness.md) — Vercel & container hosting assessment (official 500 MB / 5 GB / 4.5 MB limits cited)
- [docs/release_notes_v0_1.md](release_notes_v0_1.md) — `v0.1.0` release notes
- [docs/architecture.md](architecture.md) — Updated through Phase 19
- [README.md](../README.md) — Updated portfolio landing page

---

## 8. Remaining Limitations

1. All `6,215` `dataset-v1.3-draft` and `240` `ai_authored_challenge_v1` records are synthetic / AI-assisted with **0 human-verified records**.
2. Held-out `test` contains **0 non-null `expected_arguments` annotations** (argument-value F1 measured on `dev` only: `0.8155`).
3. Primary SVM accepted **`10/82` (`12.2%`)** harder non-supported challenge requests; `test` supported coverage is **`43.1%`**.
4. Public hosting requires replacing local SQLite + in-memory telemetry with managed PostgreSQL, object storage, OIDC auth, and external metrics scraping.
5. Automated Playwright CI tests were not run locally (interactive browser verification completed across desktop and mobile viewports).
6. MCP currently supports local `stdio` transport only.

---

## 9. Targeted Final Release-Readiness Audit (Post-Phase 19)

Completed all three outstanding verification items plus final targeted regressions on an isolated clean copy, real browser, and Docker Engine `29.9.3`:

### 9.1 Fresh-Clone Reproducibility (`225` public repo files in isolated temp directory)

- **Defects discovered & fixed:**
  1. `scripts/bootstrap_local.py` called nonexistent `policy-fit` (fixed to `ood-fit`), omitted `--allow-calibration`/`--allow-policy` + `--authorization-reason`, and passed full neural/embedding configs instead of sparse-only configs.
  2. `src/toolselect/phase8_experiments.py` and `src/toolselect/phase9_experiments.py` unconditionally loaded MiniLM embedding caches even when no candidate required embeddings (and `use_minilm_similarity: false`). Made `embeddings_config_file` and `*_cache_dir` optional for sparse-only runs.
  3. Added `configs/bootstrap_calibration_svm_v1_3.yaml` and `configs/bootstrap_ood_policy_svm_v1_3.yaml` and updated `scripts/bootstrap_local.py` to check `calibrator.json` and run `train-baselines --model svm_wordchar_c1_hinge --skip-benchmark`, `calibrate-fit`, and `ood-fit`.
- **Measured fresh-clone timings & results:**
  - `uv sync --locked --extra classical --extra api`: **`10.7s`** (`34` packages)
  - `uv run python scripts/bootstrap_local.py --prepare`: **`72.9s`** (exact parity: `svm_wordchar_c1_hinge` `OOF F1 0.8589`, `DEV F1 0.9016`; `temperature_scaling` `NLL 2.2727 → 0.3698`, `ECE 0.7678 → 0.0225`; `neg_entropy` `dev AUROC 0.6764`, `policy AUROC 0.7501`)
  - CLI checks (`validate-catalog`, `validate-dataset`, `split-five-way --verify-only`, `predict-tool --keyword`): **`3.0s`**
  - Live `uvicorn` cold startup + readiness: **`7.07s`** (warm restart **`3.14s`**); proposal + argument extraction (`finance.search_invoices`, `execution_authorized=False`), OOD abstention (`routing_abstain`), and authorized execution (`200 success`) all passed.
  - Optional `uv sync --locked --extra classical --extra api --extra mcp`: **`2.2s`** + `toolselect mcp-inspect` (`30` tools, `7` meta-tools, `Allow sandbox execution: False`).
  - Frontend `npm ci`: **`70.1s`**, `npm run build`: **`12.3s`**, Vite dev startup: **`1.18s`** (`HTTP 200`).
  - Temporary copy removed cleanly after verification.

### 9.2 Browser Screenshots & Monitoring Bug Fix

- Captured 6 genuine screenshots from the live React workbench + FastAPI backend on isolated temporary SQLite databases and saved them in `docs/assets/screenshots/`:
  - `workbench.png` (`168.8 KB`), `argument_execution.png` (`151.8 KB`), `tool_catalog.png` (`205.2 KB`), `model_evaluation.png` (`130.2 KB`), `operations_monitoring.png` (`146.6 KB`), and `workbench_mobile.png` (`101.3 KB`).
- **Defect discovered & fixed during screenshot inspection:** `src/toolselect/observability.py` matched only `"abstain"`/`"reject"` substrings, causing `ood_score_below_threshold` and `low_calibrated_confidence` decisions to be miscounted as accepted (`abstain: 0.0%`). Updated `observability.py` and `src/toolselect/api/routers/inference.py` to pass explicit `abstained`/`clarification_requested` flags and recognize those reason codes. Re-verified live on `Operations` (`abstain: 66.7%`, `4/6` inferences).
- Updated `README.md` with an **Application Preview** section using repository-relative paths. Zero tokens, credentials, personal paths, or held-out evaluation records appear in any image.

### 9.3 Docker Build & Compose Runtime Verification (`Docker 29.9.3`, `Compose v5.7.1`)

- **Defects discovered & fixed:**
  1. `Dockerfile.backend`: `uv sync` hit `uv`'s default `30s` HTTP timeout downloading `scikit-learn==1.9.1`. Added `UV_HTTP_TIMEOUT=180`.
  2. Added `frontend/.dockerignore`, reducing frontend build context from **`208.10 MB` (`67.0s`)** to **`1.72 KB` (`1.0s`)**.
- **Verified results:**
  - `toolselect-backend:audit`: **`550 MB`** (`549,904,370` bytes), build **`42.3s`**, non-root `appuser` (`uid=1000`), `torch=False`, `mcp=False`, `pytest=False`, zero private docs/secrets.
  - `toolselect-frontend:audit`: **`74.8 MB`** (`74,791,476` bytes), build **`121.3s`** (initial pull + `node_modules` context before `frontend/.dockerignore`), `nginx:1.27-alpine` serving static assets only.
  - `docker compose -p toolselect-audit up -d --build`: both containers **`healthy`** in **`37.3s`**; `GET /api/v1/meta` (`retrieval=True`, `emb=False`, CORS `http://127.0.0.1:5173`), proposal/extraction, abstention, and frontend `/data/evaluation_summary.json` (`200`, `65,095` bytes) all passed.
  - **Persistence, seeded mutations & logs:** Executed authorized `projects.create_task` on seeded project `billing-v2` (`HTTP 200`, `TSK-503`, `affected: 1`) and confirmation-required `communication.send_email` (`HTTP 202` → confirmed `HTTP 200 success` → identical replay `HTTP 200`, `idempotent_replay: true`) inside Docker Compose (`both healthy` in `20.61s`). `docker compose restart backend` recovered ready in **`7.64s`**, retaining both the mutated task (`TSK-503`, `tasks 3 → 4 → 4`) and audit trail (`4 → 4`). Secret-leak scan across backend & frontend logs returned `SECRET_LEAK_IN_LOGS=False`. Cleanly torn down with `docker compose -p toolselect-release-check down -v`. (Note: the persistence re-run reused the `20:01` backend image whose dependencies and app logic match except for one formatting wrap in `src/toolselect/observability.py`; a clean rebuild attempt stalled inside `uv sync` re-downloading identical wheels after `README.md` invalidated the layer cache.)

### 9.4 Final Targeted Regression & Dependency Results

- **Dependency audit (`npm audit`):** Resolved all 5 dev-only vulnerabilities (`1 moderate, 2 high, 2 critical`; `0` in production) without `--force` via compatible upgrades to `vitest@^4.1.12` (drops `tinypool`, upgrades `@vitest/mocker`) and `jsdom@^27.4.0` (resolves patched `parse5@^8.1.1`, Node `20+/22+/24+`). Final `npm audit` reports **`0` vulnerabilities**.
- `uv run pytest -q`: **`253 passed, 0 failed, 1 deselected`** (`76.97s`; added 2 regression tests for the abstention counter and sparse-only bootstrap configs).
- `uv run ruff check .`: **All checks passed**.
- `uv run ruff format --check .`: **`128 files already formatted`** (auto-formatted 1 line in `src/toolselect/observability.py`).
- `uv lock --check`: **Resolved 72 packages**.
- Frontend: `typecheck` (`0` errors), `lint` (`0` errors, `5` pre-existing `react-refresh` warnings), `test` (`5 passed, 0 failed` on Vitest `4.1.12`), `build` (`index-DniRmym0.js` `347.19 kB` / `98.28 kB` gz; lazy `EvaluationPage-D3z0n-1O.js` `469.61 kB` / `133.74 kB` gz).
- Remaining caveats: no automated Playwright E2E CI; no formal external security audit; synthetic/AI-assisted dataset provenance and Phase 15 challenge FAR (`10/82`) unchanged.
