# ToolSelect Architecture Overview

> **Status:** Design blueprint at Phase 5. Configuration loading, scoped logging, the canonical 30-tool catalog validator (with bundled wheel resource), annotation guidelines, the preserved 900-example pilot (`pilot-v0.1`), Phase 4 classical baselines (uncalibrated provisional CV), and Phase 5 expanded dataset engineering (`dataset-v1.0-draft`, schema `1.1.0`, contamination audits, connected-component 5-way splits, code-enforced split-role guards, human-review workflow, and pending human challenge protocol) are implemented today. **Human review and independent human-authored challenge collection are still PENDING.** Embeddings, neural heads, calibration, OOD policy, retrieval, sandbox, API, ONNX, and UI components below are **planned future phases**.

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
| `src/toolselect/cli.py` | Implemented (Phases 1–3) | CLI (`info`, `check-config`, catalog & dataset commands) |
| `catalog/tools_v1.json` & `src/toolselect/catalog.py` | Implemented (Phase 2; wheel-bundled Phase 3) | Canonical 30-tool definitions, JSON Schema validation, SHA-256 hashing, MCP export |
| `docs/annotation_guidelines.md` | Implemented (Phases 2–3) | Labeling rules, provenance vs review status, boundary table |
| `data/pilot/*`, `src/toolselect/{dataset,dedup,splits}.py` | Implemented (Phase 3; extended Phase 5) | Schema v1.0.0/v1.1.0 validation, lineage, contamination audits, union-find components, 5-way splits & role guards |
| Expanded dataset & workflows | Implemented (Phase 5, **draft/unreviewed**) | `dataset_builder.py`, `review.py`, `challenge.py`, `configs/dataset_v1.yaml`, `data/v1_draft/*`, `data/challenge/manifest.json` (human review & challenge PENDING) |
| Classical baselines | Implemented (Phase 4) | Keyword, TF-IDF + NB / Logistic Regression / Linear SVM (`baselines.py`, `evaluation.py`, `experiments.py`) |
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
