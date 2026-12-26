<div align="center">

# ToolSelect

**A CPU-efficient, trainable natural-language tool router with calibrated confidence, abstention, structured argument extraction, and policy-gated synthetic execution.**

[![CI](https://github.com/rk0802p/ToolSelect/actions/workflows/ci.yml/badge.svg)](https://github.com/rk0802p/ToolSelect/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED)
![Tests](https://img.shields.io/badge/tests-236%20passed-2ea44f)

</div>

---

## Overview

Most agent prototypes route tools by pasting every JSON schema into an external LLM prompt on every turn. That approach is slow, expensive, difficult to reproduce, and poorly calibrated for ambiguity or unsupported requests.

**ToolSelect** treats tool routing as a **supervised, measurable ML and systems engineering problem**:

- **Actual trained models, not an LLM wrapper:** Compares keyword rules, classical sparse TF-IDF models, frozen MiniLM dense classifiers, and CPU-only PyTorch neural networks on a strictly group-aware 5-way split.
- **Beyond closed-set classification:** Separates single-tool routing from missing arguments, ambiguous requests, unsupported/OOD requests, no-tool requests, and multi-intent queries.
- **Calibrated uncertainty & selective prediction:** Learns temperature scaling on a dedicated `calibration` split and abstention thresholds on a dedicated `policy` split before touching held-out evaluation.
- **Deterministic execution safety:** Model scores are treated strictly as untrusted proposals. Authorization, RBAC, bound confirmations, idempotency, transactions, and audit logging live outside the ML model.

---

## Verified Results

All numbers below come from the **frozen Phase 15 final evaluation** (`configs/final_eval_v1_3.yaml`, zero post-test tuning) and **Phase 14 optimization benchmarks** on local CPU hardware.

| Metric | Result | Evaluation Context |
| :--- | :---: | :--- |
| Dataset & catalog | `6,215` records / `30` tools | Synthetic `dataset-v1.3-draft`, 6 enterprise domains (`catalog/tools_v2.json`) |
| Held-out classification (primary SVM) | **`91.51%`** Acc / **`0.8935`** Macro F1 | Frozen `test` supported (`n=483`), Top-3 **`100.0%`**, MRR `0.9527` |
| Best closed-set comparative baseline | `93.17%` Acc / `0.9045` Macro F1 | `lr_wordchar_c10_bal` on `test` (`n=483`); overlapping 95% CIs with SVM |
| Selective accuracy (primary SVM) | **`100.0%`** (`208/208`) | Frozen Phase 9 policy at **`43.1%` supported coverage** (`32.8%` overall) |
| Non-supported FAR — held-out `test` | **`0.0%`** (`0/152`) | `test` `n=635`; **does not guarantee universal OOD safety** |
| Non-supported FAR — AI challenge | **`12.2%`** (`10/82`) | Separate `ai_authored_challenge_v1` (`n=240`: `SupMF1=0.9353`, `AUROC=0.8340`) |
| Warm FastAPI proposal latency | **`5.27 ms`** p50 / `6.39 ms` p95 | Pruned sparse SVM (`+32.45 MiB` RSS, `207.85 req/s`, 4 threads, local CPU) |
| Optimization speedup (Phase 14) | **`8.17×`** faster / **`-74.7%`** RAM | Dependency-aware OOD pruning (`100%` parity, `616/616` `dev` exact) |
| Automated test suite | **`236 passed`** | `pytest` (1 opt-in real-model test deselected by default), Ruff clean |

> **Why the primary model stayed `svm_wordchar_c1_hinge`:** Although `lr_wordchar_c10_bal` slightly edged it on closed-set Macro F1 (`0.9045` vs `0.8935`), Phase 15 forbids post-test candidate re-selection. On frozen evaluation, SVM also achieves `100%` Top-3 accuracy, lower AURC (`0.0855` vs `0.0897`), and **`2.1×` higher supported coverage** (`43.1%` vs `20.7%`) at `0.0%` test FAR.

---

## System Architecture

```mermaid
flowchart LR
    Q["Natural-Language Request"] --> P["Input Processing"]
    P --> C["Classifier / Semantic Ranker<br/>(Learned)"]
    C --> CAL["Temperature Calibration<br/>(Learned, calibration split)"]
    CAL --> OOD["OOD & Abstention Policy<br/>(policy split thresholds)"]

    OOD -- "uncertain / OOD / multi-intent" --> ABS["Abstain"]
    OOD -- "ambiguous" --> CLR["Clarify"]
    OOD -- "supported tool" --> EXT["Argument Extraction<br/>(Deterministic schema-aware)"]

    EXT --> VAL["Strict Schema Validation<br/>(Deterministic)"]
    VAL -- "missing / conflicting args" --> NEED["Needs Arguments / Clarify"]
    VAL -- "valid proposal (execution_authorized=false)" --> AUTH["RBAC & Tenant Auth<br/>(Deterministic, server-side)"]

    AUTH -- "denied" --> DENY["Permission Denied"]
    AUTH -- "read / low-risk" --> EXEC["SQLite Synthetic Sandbox<br/>(Tx + Idempotency)"]
    AUTH -- "high-risk / mutation" --> CONF["Bound Confirmation<br/>(Two-step, atomic consume)"]
    CONF -- "confirmed" --> EXEC
    EXEC --> AUD["Redacted Audit Log"]
```

*Note:* The primary sparse SVM serving path skips MiniLM embedding generation because its selected OOD signal (`neg_entropy`) depends solely on calibrated classifier outputs. Retrieval and dense/neural paths invoke the frozen ONNX MiniLM encoder when needed.

---

## Benchmark Visualizations

### 1. Held-Out Classification Comparison (`test` supported, `n=483`)

![Held-Out Test Classification Comparison](docs/assets/classification_comparison.svg)

### 2. Selective Prediction & OOD Safety (`test`, `n=635`)

![Selective Prediction Summary](docs/assets/selective_prediction.svg)

### 3. Phase 14 Dependency-Aware OOD Pruning (`dev`, `n=616`)

![Phase 14 Optimization Before vs After](docs/assets/inference_optimization.svg)

---

## Core Capabilities

- **ML Routing & Evaluation:** Reproducible keyword, TF-IDF (Naive Bayes, Logistic Regression, Linear SVM), dense embedding, and CPU-only PyTorch MLP baselines with template-family group-aware 5-way splits.
- **Semantic Retrieval & Ranking:** Lexical (BM25, TF-IDF), dense MiniLM, hybrid linear, RRF, and description-only learned rerankers supporting dynamic catalog overlays and unseen-tool holdouts.
- **Uncertainty Handling:** Independent temperature/Platt calibration, entropy and similarity OOD signals, selective prediction curves, and risk-targeted abstention thresholds.
- **Schema-Aware Extraction:** Deterministic extraction, normalization, conflict detection, negation checks, conditional `anyOf` validation, and an experimental weak-BIO slot-tagger baseline.
- **Controlled Synthetic Execution:** 30/30 working SQLite handlers across commerce, communication, documents, finance, projects, and support with 10 RBAC roles, tenant isolation, bound two-step confirmations, idempotency keys, dry runs, and redacted audit logs.
- **FastAPI Serving & Optimization:** Versioned `/api/v1` REST API with persistent model loading, SHA-256 token auth, sanitized errors, OpenAPI docs, ONNX Runtime export, and dependency-aware feature pruning.

---

## Quick Start

Prerequisites: **Python 3.11**, **[uv](https://docs.astral.sh/uv/)**, and **Git**.

> **Note on artifacts:** Trained model binaries, embedding caches, generated SQLite databases, and benchmark outputs live in `artifacts/` and are intentionally **Git-ignored**. A fresh clone includes the code, configs, catalogs, and versioned datasets; follow the steps below to regenerate local artifacts.

### 1. Clone and install dependencies

```bash
git clone https://github.com/rk0802p/ToolSelect.git
cd ToolSelect

# Minimal base CLI (catalog, dataset, split verification)
uv sync --locked

# Classical ML baselines + sandbox + CLI
uv sync --locked --extra classical

# Add FastAPI HTTP serving (recommended for local API)
uv sync --locked --extra classical --extra api

# Optional: frozen MiniLM embeddings, PyTorch neural training, or ONNX export
# uv sync --locked --extra classical --extra embeddings --extra neural --extra optimization
```

### 2. Validate catalog, frozen dataset, and run a baseline prediction

```bash
uv run python -m toolselect validate-catalog
uv run python -m toolselect validate-dataset --expected-version dataset-v1.3-draft --require-all-tools
uv run python -m toolselect split-five-way --verify-only

# Immediate keyword baseline (no trained artifact required)
uv run python -m toolselect predict-tool "Find overdue invoices for Acme Corp in USD" --keyword
```

### 3. Train local artifacts for the primary sparse pipeline

```bash
# Train Phase 4/5.4 classical baselines on train/dev (test remains untouched)
uv run python -m toolselect train-baselines --config configs/baselines_v1_3.yaml

# Fit Phase 8 calibrators and Phase 9 OOD/abstention policy
uv run python -m toolselect calibrate-fit --config configs/calibration_v1_3.yaml
uv run python -m toolselect policy-fit --config configs/ood_policy_v1_3.yaml

# Run unified structured proposal (Phases 9-11)
uv run python -m toolselect predict-proposal "Find overdue invoices for Acme Corp in USD"
```

### 4. Start the FastAPI service (local synthetic sandbox)

Copy `.env.example` to `.env` (Git-ignored) and set **unique local secrets** (minimum 16 characters):

```bash
cp .env.example .env
# Generate a SHA-256 hashed bearer token entry for TOOLSELECT_AUTH_TOKENS_JSON
# Required: TOOLSELECT_AUTH_SECRET, TOOLSELECT_CONFIRMATION_SECRET
```

Then start Uvicorn (single worker recommended for local SQLite):

```bash
uv run uvicorn --factory toolselect.api.app:create_app_from_env --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation is served at `http://127.0.0.1:8000/docs`, with health checks at `GET /health/live`, `GET /health/ready`, and `GET /api/v1/meta`.

---

## Example Workflow

All examples below use **synthetic demonstration requests** and the actual Phase 13–14 FastAPI endpoints (verified via `TestClient`):

| Request | Endpoint | Verified Behavior |
| :--- | :--- | :--- |
| `"Find overdue invoices for Acme Corp in USD"` | `POST /api/v1/inference/propose` | `proposal_status="ready_for_phase12_auth"`, `selected_tool="finance.search_invoices"`, `execution_authorized=false` |
| `"Book me a flight to Tokyo next Friday"` | `POST /api/v1/inference/propose` | `proposal_status="routing_abstain"`, `selected_tool=null`, `execution_authorized=false` |
| `"Create an invoice"` | `POST /api/v1/inference/propose` | `proposal_status="routing_abstain"`, `execution_authorized=false` |
| `finance.search_invoices` (dry-run, `finance_analyst`) | `POST /api/v1/execution/dry-run` | `200 OK`, `status="dry_run_preview"` (zero DB mutations) |
| `finance.create_invoice` (`viewer` role) | `POST /api/v1/execution/execute` | `403 Forbidden`, `error_code="permission_denied"` |
| Tenant audit check (`sandbox_acme` vs `sandbox_globex`) | `GET /api/v1/execution/audit` | `200 OK`, returns `1` event for caller tenant, `0` for other tenant |

Inference endpoints never mutate the database, and every proposal returns `execution_authorized: false`.

---

## Technical Stack

| Layer | Technologies |
| :--- | :--- |
| Language & Packaging | Python 3.11, `uv` (`uv.lock`), Hatchling, Pydantic v2 |
| Classical ML & Retrieval | Scikit-learn, NumPy, BM25, TF-IDF, HistGradientBoosting |
| Embeddings & Neural | `all-MiniLM-L6-v2` (frozen, ONNX Runtime), PyTorch (CPU-only) |
| Optimization | ONNX, ONNX Runtime FP32 / INT8 dynamic quantization |
| API & Sandbox | FastAPI, Uvicorn, SQLite (foreign keys, transactions, idempotency) |
| Quality & CI | pytest, Ruff (lint + format), GitHub Actions (`ubuntu-latest`, `windows-latest`) |

---

## Repository Structure

```text
ToolSelect/
├── catalog/             # Authoritative 30-tool catalog (tools_v2.json) & historical v1
├── configs/             # Reproducible YAML configs (baselines, MiniLM, neural, calibration, OOD, final eval)
├── data/                # Frozen dataset-v1.3-draft, historical splits, neutral challenge brief
├── docs/                # Architecture, dataset cards, phase 4–15 reports & README SVG charts
├── src/toolselect/      # Core ML, retrieval, extraction, validation, sandbox, CLI & optimization
│   └── api/             # Versioned FastAPI app, auth, schemas, services & routers
├── tests/               # 236 deterministic unit, integration, security & API tests
├── .github/workflows/   # Cross-platform CI workflow
├── .env.example         # Safe environment variable template
├── PROJECT_SPEC.md      # Technical specification & design invariants
└── pyproject.toml       # Packaging, optional extras, Ruff & pytest configuration
```

---

## Documentation & Research Reports

- **Design & Data:** [PROJECT_SPEC.md](PROJECT_SPEC.md) · [Architecture](docs/architecture.md) · [Catalog Design](docs/catalog_design.md) · [Dataset Card v1.3](docs/dataset_card_v1_3.md) · [Autonomous Verification Report](docs/autonomous_verification_v1_3_report.md)
- **Modeling & Uncertainty:** [Phase 4 Baselines](docs/baseline_report_phase4.md) · [Phase 6 MiniLM Embeddings](docs/phase6_embeddings_report.md) · [Phase 7 Dense & Neural](docs/phase7_dense_and_neural_report.md) · [Phase 8 Calibration](docs/phase8_calibration_report.md) · [Phase 9 OOD & Policy](docs/phase9_ood_and_policy_report.md)
- **Retrieval, Extraction & Systems:** [Phase 10 Retrieval & Ranking](docs/phase10_retrieval_and_ranking_report.md) · [Phase 11 Argument Extraction](docs/phase11_argument_extraction_report.md) · [Phase 12 Sandbox Execution](docs/phase12_sandbox_execution_report.md) · [Phase 13 FastAPI Service](docs/phase13_fastapi_service_report.md)
- **Optimization & Final Evaluation:** [Phase 14 ONNX & Pruning](docs/phase14_onnx_optimization_report.md) · **[Phase 15 Frozen Final Evaluation](docs/phase15_final_evaluation_report.md)**

---

## Limitations & Project Status

- **Synthetic data provenance:** All `6,215` records in `dataset-v1.3-draft` and the separate `240`-record `ai_authored_challenge_v1` benchmark are synthetic or AI-assisted with **0 human-verified records**. Autonomous verification is closed; human annotation remains an optional future enhancement.
- **Conservative coverage:** The primary SVM policy achieves `0.0%` FAR (`0/152`) on held-out `test` at **`43.1%` supported coverage** (`32.8%` overall). On the harder AI-authored challenge set, it accepted **`10/82` (`12.2%`)** non-supported requests.
- **Missing held-out argument ground truth:** Frozen `test` has **`0` non-null `expected_arguments` annotations**, so held-out argument-value F1 was not measured (`dev` oracle F1 is `0.8155`). Missing-argument detection on the `58` labeled `test` records achieves `89.7%` recall (`75.4%` accuracy).
- **Local benchmarks only:** Latency and throughput numbers are measured locally on CPU with a single SQLite worker and do not represent production hosting capacity.
- **Project status:** Core ML research, inference pipeline, synthetic sandbox, FastAPI backend, optimization, and frozen final evaluation (**Phases 0–15**) are complete. The React/TypeScript workbench (Phase 16), monitoring, optional MCP integration, and deployment are **not yet started**.
