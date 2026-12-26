# ToolSelect Architecture Overview

> **Status:** Design blueprint at Phase 5.2. Configuration loading, scoped logging, canonical 30-tool catalogs (`catalog/tools_v1.json` preserved, `catalog/tools_v2.json` current default with wheel resources), annotation guidelines, the preserved 900-example pilot (`pilot-v0.1`), Phase 4 pilot baselines (`artifacts/experiments/`), Phase 5 (`dataset-v1.0-draft`), Phase 5.1 remediated dataset (`dataset-v1.1-draft`, zero-leakage 5-way split, strict recursive JSON Schema arg validation), and Phase 5.2 quality gate (synchronized defaults, strict split checks, hardened idempotent review ingestion, two-step CSV review pack, neutral challenge brief, and provisional `v1.1` classical baselines in `artifacts/experiments_v1_1/`) are implemented today. **Human review and independent human-authored challenge collection are still PENDING.** Embeddings, neural heads, calibration, OOD policy, retrieval, sandbox, API, ONNX, and UI components below are **planned future phases**.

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
| `src/toolselect/cli.py` | Implemented (Phases 1–5.2) | CLI defaulting to `tools_v2.json` & `dataset-v1.1-draft` (explicit historical flags preserved) |
| `catalog/tools_v2.json` & `catalog/tools_v1.json`, `src/toolselect/catalog.py` | Implemented (Phases 2, 5.1; wheel-bundled) | Canonical 30-tool definitions, `anyOf` + recursive arg schema validation, SHA-256 hashing, MCP export |
| `docs/annotation_guidelines.md` | Implemented (Phases 2–3) | Labeling rules, provenance vs review status, boundary table |
| `data/pilot/*`, `data/v1_draft/*`, `data/v1_1_draft/*`, `src/toolselect/{dataset,dedup,splits}.py` | Implemented (Phases 3, 5, 5.1, 5.2) | Schema v1.0.0/v1.1.0 validation, transitive exposure propagation, template-aware connected components, strict 5-way splits & role guards |
| Expanded dataset & workflows | Implemented (Phases 5–5.2, **draft/unreviewed**) | `dataset_builder.py`, `remediate_v1_1.py`, hardened `review.py` (CSV pack + idempotent ledger), `challenge.py`, `data/challenge/manifest_v2.json` (human review & challenge PENDING) |
| Classical baselines | Implemented (Phases 4 & 5.2) | Keyword, TF-IDF + NB / Logistic Regression / Linear SVM (`baselines.py`, `evaluation.py`, `experiments.py` w/ held-out `dev` & template-aware CV) |
| Embeddings & neural heads | Planned (Phases 6–7) | Cached float32 MiniLM features, dense linear/MLP classifiers |
| Calibration & policy | Planned (Phases 8–9) | Separate calibration/policy splits, OOD/ambiguity abstention |
| Retrieval & ranker | Planned (Phase 10) | Pairwise `(request, tool description)` scoring for unseen tools |
| Arguments & sandbox | Planned (Phases 11–12) | Safe extraction, schema validation, SQLite permissions/confirmations |
| API & CPU optimization | Planned (Phases 13–14) | FastAPI dry-run service, ONNX export, quantization, parity tests |
| Dashboard & monitoring | Planned (Phases 16–19) | React/TS workbench, drift tracking, optional MCP discovery |

## Key Invariants

1. **No silent fallbacks:** Missing configs, bad schemas, or missing artifacts fail explicitly.
2. **Untrusted predictions:** Model scores never authorize tool execution; deterministic validation, permission checks, and confirmations sit downstream.
3. **Strict split separation:** Learned preprocessing, model fitting, calibration, policy tuning, and final test evaluation occupy distinct roles.
4. **CPU-first portability:** Relative paths, pinned Python 3.11 + `uv.lock`, and minimal dependencies run identically on Windows and Linux without CUDA.
