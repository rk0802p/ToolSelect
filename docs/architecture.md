# ToolSelect Architecture Overview

> **Status:** Design blueprint through **Phase 11**. Configuration loading, scoped logging, canonical 30-tool catalogs (`catalog/tools_v1.json` preserved, `catalog/tools_v2.json` current default with wheel resources), annotation guidelines (including Phase 5.3 ratified policies), preserved historical datasets (`pilot-v0.1`, `dataset-v1.0-draft`, `dataset-v1.1-draft`, `dataset-v1.2-draft`), the frozen provisional Phase 5.4 dataset (`dataset-v1.3-draft`, zero-leakage 5-way split, `sidecar_metadata.jsonl`, `correction_log.jsonl`), classical baselines (`artifacts/experiments_v1_3/` current), Phase 6 frozen MiniLM embeddings & reproducible float32 feature caches (`artifacts/embeddings/`, `train`/`dev`/`calibration`/`policy`; `test` sealed), **Phase 7 dense-feature classical classifiers + CPU-only PyTorch neural networks** (`src/toolselect/{dense,neural,phase7_experiments}.py`, `artifacts/experiments_phase7/`), **Phase 8 confidence calibration** (`src/toolselect/{calibration,phase8_experiments}.py`, `artifacts/calibration_phase8/`), **Phase 9 OOD detection & abstention policy** (`src/toolselect/{ood,policy,phase9_experiments}.py`, `artifacts/ood_policy_phase9/`), **Phase 10 semantic retrieval, learned ranking & dynamic catalog overlays** (`src/toolselect/{retrieval,ranker,phase10_experiments}.py`, `artifacts/retrieval_phase10/`), and **Phase 11 structured argument extraction, normalization, strict schema validation & unified Phases 9–11 proposal pipeline** (`src/toolselect/{validation,extraction,slot_tagger,pipeline,phase11_experiments}.py`, `artifacts/extraction_phase11/`) are implemented today. **All outputs enforce `execution_authorized=False`.** Phase 12+ (SQLite synthetic sandbox, permissions, confirmation binding, FastAPI service, ONNX optimization, UI) are **planned future phases**.

## High-Level Pipeline

```mermaid
flowchart TD
    Req["Natural-language Request"] --> Norm["Input Processing"]
    Norm --> Router["Closed-Set Classifier / Semantic Tool Ranker"]
    Catalog["Versioned Tool Registry\n(Phase 2)"] --> Router
    Router --> Cal["Confidence Calibration +\nOOD & Ambiguity Checks (Phases 8-9)"]
    Cal --> Policy{"Routing Policy"}
    Policy -->|"clarify / no_tool / unsupported / multi_intent"| Out["Structured Decision + Reason Code"]
    Policy -->|"route"| Args["Argument Extraction &\nSchema Validation (Phase 11)"]
    Args -->|"needs_arguments / blocked"| Out
    Args -->|"valid"| Auth["Authorization & Confirmation Gate\n(Phase 12)"]
    Auth -->|"blocked / confirmation_required"| Out
    Auth -->|"authorized"| Exec["SQLite Synthetic Sandbox\n(idempotent, audited)"]
    Exec --> Out
    Out --> Tel["Versioned Telemetry & Evaluation\n(Phases 15, 17)"]
```

## Module Boundaries (Current vs. Planned)

| Component | Status | Responsibility |
| --- | --- | --- |
| `src/toolselect/config.py` | Implemented (Phase 1) | Load and strictly validate portable YAML config with Pydantic v2 |
| `src/toolselect/logging_utils.py` | Implemented (Phase 1) | Scoped package logger without mutating the root logger |
| `src/toolselect/cli.py` | Implemented (Phases 1–8) | CLI defaulting to `tools_v2.json`, `dataset-v1.3-draft`, and `configs/baselines_v1_3.yaml` with explicit historical flags, cross-version anti-mixing guards, and Phase 7–8 commands |
| `catalog/tools_v2.json` & `catalog/tools_v1.json`, `src/toolselect/catalog.py` | Implemented (Phases 2, 5.1; wheel-bundled) | Canonical 30-tool definitions, `anyOf` + recursive arg schema validation, SHA-256 hashing, MCP export |
| `docs/annotation_guidelines.md` | Implemented (Phases 2–5.3) | Labeling rules, provenance vs review status, boundary table, and 13 Phase 5.3 ratified policies |
| `data/{pilot,v1_draft,v1_1_draft,v1_2_draft,v1_3_draft}/*`, `src/toolselect/{dataset,dedup,splits}.py` | Implemented (Phases 3, 5–5.4) | Schema v1.0.0/v1.1.0 validation, strict missing-arg partition option, transitive exposure propagation, template-aware connected components, strict 5-way splits & role guards |
| Expanded dataset & autonomous verification | Completed / closed (Phases 5–5.4 + Verification) | `dataset-v1.3-draft` frozen, `remediate_v1_{1,2,3}.py`, autonomous verification closed (`6,215/6,215` individually reviewed, archive in gitignored `artifacts/audit/autonomous_verification_v1_3/`), AI-authored challenge benchmark finalized (`240/240`); human verification optional future enhancement |
| Classical baselines | Implemented (Phases 4, 5.2–5.4) | Keyword, TF-IDF + NB / Logistic Regression / Linear SVM (`baselines.py`, `evaluation.py`, `experiments.py` w/ held-out `dev` & template-aware CV; `artifacts/experiments_v1_3/` current) |
| Frozen embeddings & feature cache | Implemented (Phase 6, extended Phase 8) | `embeddings.py` (CPU ONNX Runtime `all-MiniLM-L6-v2` + `tokenizers`, dynamic padding, explicit mean pooling + L2 norm) & `feature_cache.py` (atomic `.npy` + SHA-256 manifest cache; `train`/`dev`/`calibration` materialized, `policy`/`test` sealed) |
| Dense classifiers & neural heads | Implemented (Phase 7, provisional) | `dense.py` (dense LR/LinearSVC/Centroid/KNN), `neural.py` (CPU PyTorch linear & MLP with group-safe early stopping, `state_dict` save/load), `phase7_experiments.py` (`configs/{dense_baselines_v1_3,neural_v1_3}.yaml`, `artifacts/experiments_phase7/`) |
| Confidence calibration | Implemented (Phase 8, provisional) | `calibration.py` & `phase8_experiments.py` (temperature scaling, Platt/log-prob scaling, 5-fold group-aware cross-fitting, SVG reliability diagrams; `artifacts/calibration_phase8/`) |
| OOD detection & abstention policy | Implemented (Phase 9, provisional) | `ood.py`, `policy.py`, & `phase9_experiments.py` (uncertainty/similarity signals, leak-free train OOF detectors, 5-fold group cross-fit thresholds on `policy`, SVG risk-coverage curves; `artifacts/ood_policy_phase9/`) |
| Retrieval & ranker | Implemented (Phase 10, provisional) | `retrieval.py`, `ranker.py`, `phase10_experiments.py` (lexical/BM25/MiniLM/RRF, 6 pairwise rankers, 5-fold unseen-tool holdout, dynamic overlay; `artifacts/retrieval_phase10/`) |
| Arguments & validation | Implemented (Phase 11, provisional) | `validation.py`, `extraction.py`, `slot_tagger.py`, `pipeline.py`, `phase11_experiments.py` (strict schema checks, `anyOf`, deterministic extractor, weak BIO LogReg tagger, unified `ToolProposal`; `artifacts/extraction_phase11/`) |
| Sandbox & auth | Implemented (Phase 12) | `execution_types.py`, `sandbox_db.py`, `sandbox_auth.py`, `sandbox_handlers.py`, `sandbox_executor.py` (30/30 SQLite handlers, RBAC, bound confirmations, idempotency, redacted audit log) |
| FastAPI service | Implemented (Phase 13) | `src/toolselect/api/` (versioned REST API, persistent `ModelRegistry`, HMAC bearer auth, restricted CORS, dry-run defaults, correlation IDs, `docs/phase13_fastapi_service_report.md`) |
| CPU optimization & ONNX | Implemented (Phase 14) | `resolve_ood_dependencies` (8.2× faster proposal, -74.7% RSS, exact parity), `src/toolselect/inference_runtime.py` (ONNX FP32 export for dense LR & MLP, MiniLM INT8 parity audit, `docs/phase14_onnx_optimization_report.md`) |
| Final eval & ablations | Implemented (Phase 15) | `configs/final_eval_v1_3.yaml`, `src/toolselect/phase15_evaluation.py` (frozen `test` + separate AI challenge, calibration/OOD/retrieval/extraction, robustness, ONNX parity, sandbox checks; `docs/phase15_final_evaluation_report.md`) |
| UI, monitoring & MCP | Next (Phases 16–19) | React/TS workbench, drift tracking, optional MCP discovery, deployment packaging |

## Key Invariants

1. **No silent fallbacks:** Missing configs, bad schemas, or missing artifacts fail explicitly.
2. **Untrusted predictions:** Model scores never authorize tool execution; deterministic validation, permission checks, and confirmations sit downstream.
3. **Strict split separation:** Learned preprocessing, model fitting, calibration, policy tuning, and final test evaluation occupy distinct roles.
4. **CPU-first portability:** Relative paths, pinned Python 3.11 + `uv.lock`, and minimal dependencies run identically on Windows and Linux without CUDA.
