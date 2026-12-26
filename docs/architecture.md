# ToolSelect Architecture Overview

> **Status:** Design blueprint at Phase 5.3 + Phase 6. Configuration loading, scoped logging, canonical 30-tool catalogs (`catalog/tools_v1.json` preserved, `catalog/tools_v2.json` current default with wheel resources), annotation guidelines (including Phase 5.3 ratified policies), preserved historical datasets (`pilot-v0.1`, `dataset-v1.0-draft`, `dataset-v1.1-draft`), Phase 4/5.2 baselines (`artifacts/experiments/`, `artifacts/experiments_v1_1/`), the current Phase 5.3 remediated dataset (`dataset-v1.2-draft`, zero-leakage 5-way split, `sidecar_metadata.jsonl`, strict missing-argument partition checks, `artifacts/experiments_v1_2/`), and Phase 6 frozen MiniLM embeddings & reproducible float32 feature caches (`src/toolselect/{embeddings,feature_cache}.py`, `configs/embeddings_minilm_l6_v2.yaml`, separate `v1.2` and preserved `v1.1` caches for `train`/`dev` only in `artifacts/embeddings/`) are implemented today. **Human review (`145` `needs_review` / `6,070` `unreviewed` in `v1.2`) and independent human-authored challenge collection are still PENDING.** Neural heads, calibration, OOD policy, retrieval, sandbox, API, ONNX model export/quantization, and UI components below are **planned future phases**.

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
| `src/toolselect/cli.py` | Implemented (Phases 1–6) | CLI defaulting to `tools_v2.json`, `dataset-v1.2-draft`, and `configs/baselines_v1_2.yaml` with explicit historical flags and cross-version anti-mixing guards |
| `catalog/tools_v2.json` & `catalog/tools_v1.json`, `src/toolselect/catalog.py` | Implemented (Phases 2, 5.1; wheel-bundled) | Canonical 30-tool definitions, `anyOf` + recursive arg schema validation, SHA-256 hashing, MCP export |
| `docs/annotation_guidelines.md` | Implemented (Phases 2–5.3) | Labeling rules, provenance vs review status, boundary table, and 13 Phase 5.3 ratified policies |
| `data/{pilot,v1_draft,v1_1_draft,v1_2_draft}/*`, `src/toolselect/{dataset,dedup,splits}.py` | Implemented (Phases 3, 5, 5.1, 5.2, 5.3) | Schema v1.0.0/v1.1.0 validation, strict missing-arg partition option, transitive exposure propagation, template-aware connected components, strict 5-way splits & role guards |
| Expanded dataset & workflows | Implemented (Phases 5–5.3, **draft/unreviewed**) | `dataset_builder.py`, `remediate_v1_1.py`, `remediate_v1_2.py`, `configs/remediation_v1_2.yaml`, hardened `review.py` (CSV pack, hash checks + idempotent ledger), `challenge.py`, `data/challenge/manifest_v2.json` (human review & challenge PENDING) |
| Classical baselines | Implemented (Phases 4, 5.2, 5.3) | Keyword, TF-IDF + NB / Logistic Regression / Linear SVM (`baselines.py`, `evaluation.py`, `experiments.py` w/ held-out `dev` & template-aware CV; `artifacts/experiments_v1_2/` current) |
| Frozen embeddings & feature cache | Implemented (Phase 6, provisional) | `embeddings.py` (CPU ONNX Runtime `all-MiniLM-L6-v2` + `tokenizers`, dynamic padding, explicit mean pooling + L2 norm) & `feature_cache.py` (atomic `.npy` + SHA-256 manifest cache, split-sealed `cal`/`policy`/`test`) |
| Dense classifiers & neural heads | Planned (Phase 7) | Dense linear/SVM & CPU PyTorch MLP trained on cached float32 features |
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
