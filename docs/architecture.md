# ToolSelect Architecture Overview

> **Status:** Design blueprint at Phase 2. Configuration loading, scoped logging, the canonical 30-tool catalog validator, annotation guidelines, and catalog CLI commands are implemented today. All ML, retrieval, sandbox, API, ONNX, and UI components below are **planned future phases**.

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
| `src/toolselect/cli.py` | Implemented (Phases 1–2) | CLI (`info`, `check-config`, `validate-catalog`, `list-tools`, `show-tool`) |
| `catalog/tools_v1.json` & `src/toolselect/catalog.py` | Implemented (Phase 2) | Canonical 30-tool definitions, JSON Schema validation, risk/permission invariants, SHA-256 hashing, MCP export |
| `docs/annotation_guidelines.md` | Implemented (Phase 2) | Phase 3 labeling rules, edge-case taxonomy, confusing-pair boundaries, adjudication workflow |
| Dataset & split pipeline | Planned (Phases 3, 5) | Versioned JSONL, duplicate detection, group-aware splits |
| Classical baselines | Planned (Phase 4) | Keyword, TF-IDF + NB / Logistic Regression / Linear SVM |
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
