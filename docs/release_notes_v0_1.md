# ToolSelect Release Notes — `v0.1.0` (Local Release & Deployment-Ready Milestone)

**Status:** Complete local release (**all 20 phases, 0–19, implemented; public deployment intentionally excluded**).

## Summary

ToolSelect `v0.1.0` completes a 20-phase (0–19) end-to-end applied ML and systems engineering project: a CPU-first, trainable natural-language tool router across 30 enterprise tools and 6 domains, with independent calibration, conservative OOD abstention, semantic retrieval and learned ranking, deterministic schema-aware extraction, a policy-gated SQLite synthetic sandbox, a versioned FastAPI service, ONNX/feature-pruning optimizations, a frozen final evaluation, an interactive React/TypeScript workbench, operational monitoring/drift/feedback/model lifecycle controls, optional stdio MCP integration, and reproducible Docker + bootstrap tooling.

## Highlights

- **ML & Evaluation Integrity (Phases 0–15):**
  - `6,215`-record synthetic `dataset-v1.3-draft` with template-family group-aware 5-way splits (`train`, `dev`, `calibration`, `policy`, `test`).
  - Frozen primary model `svm_wordchar_c1_hinge` + `temperature_scaling` + `neg_entropy` OOD policy: `91.51%` Acc / `0.8935` Macro F1 on `test` supported (`n=483`), `100.0%` Top-3, `100.0%` selective accuracy at `43.1%` supported coverage, `0.0%` `test` FAR (`0/152`), and `12.2%` (`10/82`) FAR on the separate `240`-record AI-authored challenge benchmark.
  - Phase 14 dependency-aware OOD pruning achieved `8.17×` speedup and `-74.7%` RSS with `616/616` exact `dev` decision parity.
- **Systems & Product (Phases 12–18):**
  - 30/30 functional SQLite sandbox handlers, 10 RBAC roles, tenant isolation, bound two-step confirmations, idempotency keys, dry runs, and redacted audit logs.
  - Versioned `/api/v1` FastAPI service with persistent model loading, `ts1.*` HMAC & SHA-256 static token auth, and OpenAPI docs.
  - Light-first React 19 / TypeScript / Tailwind v4 workbench with lazy-loaded Recharts evaluation dashboard (`-55.8%` initial JS bundle).
  - Operational monitoring, PSI/JS drift checks, privacy-redacted feedback workflow, and immutable SQLite model-bundle registry with atomic promotion/rollback.
  - Optional least-privilege `stdio` MCP server (`toolselect mcp-serve`) exposing 30 catalog-derived tools and 7 default meta-tools.
- **Reproducibility & Deployment Readiness (Phase 19):**
  - Cross-platform `scripts/bootstrap_local.py` checking/preparing minimal sparse runtime artifacts without rerunning full research pipelines.
  - Windows `scripts/start_local.ps1` and `scripts/stop_local.ps1` with ephemeral session secrets.
  - End-to-end synthetic `scripts/demo_workflows.py` covering routing, abstention, retrieval, dry-run, RBAC denial, confirmation-required mutation, idempotency, audit, monitoring, feedback, model registry, and MCP status.
  - Inference-only `Dockerfile.backend`, multi-stage `frontend/Dockerfile`, `docker-compose.yml` (localhost-bound, persistent volumes, read-only artifact mounts), and `.dockerignore`.
  - Fixed `ApiSettings.from_env()` to honor `TOOLSELECT_INFERENCE_RUNTIME`, `TOOLSELECT_PRUNE_UNUSED_OOD_FEATURES`, `TOOLSELECT_ONNX_ARTIFACT_DIR`, and `TOOLSELECT_ORT_NUM_THREADS`.
  - Guarded `tests/test_phase18_mcp.py` with `pytest.importorskip` so core tests pass with or without `--extra mcp`.
  - Consolidated [Model Card](model_card.md), [Benchmark Summary](benchmark_summary.md), and [Future Deployment Readiness Guide](deployment_readiness.md).

## Known Limitations

- Zero human-verified records in `dataset-v1.3-draft` and `ai_authored_challenge_v1` (synthetic / AI-assisted only).
- Frozen `test` has `0` non-null `expected_arguments` annotations; held-out argument-value F1 is unmeasured (`dev` oracle F1 is `0.8155`).
- Local benchmarks only; Docker Compose builds, seeded mutation (`TSK-503`), two-step confirmation + idempotent replay, and restart persistence (`tasks 3 → 4 → 4`, `audit 4 → 4`) were verified locally on Docker Engine `29.10.2` (`toolselect-backend` `550 MB`, `toolselect-frontend` `74.8 MB`).
- `npm audit` reports `0` vulnerabilities after compatible dev-only upgrades (`vitest@^4.1.12`, `jsdom@^27.4.0`).
- Automated Playwright E2E tests are not configured locally.
- MCP supports local `stdio` transport only.
