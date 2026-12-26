# ToolSelect — Project Specification (Phase 0)

> **Status:** Phase 0 specification (design baseline, editable as empirical evidence develops).  
> **Implementation reality:** No dataset, trained model, retrieval index, API server, sandbox database, or evaluation benchmark exists yet. Every metric, count, latency budget, and memory budget in this document is a **proposed target or design constraint**, not a measured result.

---

## 1. Project Identity

- **Name:** ToolSelect
- **One-line summary:** A CPU-first, trainable natural-language tool-selection and routing engine for AI agents with calibrated confidence, abstention, argument validation, and policy-gated sandbox execution.
- **Problem statement:** Modern AI agents often rely on prompting a large language model (LLM) with every available tool definition in the context window to decide which tool to call. That approach scales poorly in token cost, latency, privacy, and reproducibility, and raw LLM or classifier confidence scores rarely tell you reliably when a request is ambiguous, missing required arguments, unsupported, or unsafe to execute. ToolSelect treats tool selection as a **supervised, measurable ML and systems problem** rather than a prompt-engineering problem.
- **Motivation:**
  1. Build a genuinely trainable, evidence-driven applied ML system—not an LLM wrapper or a dashboard displaying simulated metrics.
  2. Understand and compare classical ML baselines, frozen transformer embeddings, custom neural heads, semantic retrieval, calibration, OOD detection, and CPU inference optimization under realistic hardware limits.
  3. Separate probabilistic ML predictions from deterministic safety, validation, authorization, and execution invariants.
- **Target users:**
  - Developers and applied AI engineers building agentic applications who want fast, low-cost, auditable CPU tool routing or shortlisting before invoking a downstream LLM.
  - ML learners and reviewers evaluating reproducible experimentation, anti-leakage evaluation, selective prediction, and CPU deployment engineering.
- **Intended use cases:**
  - Routing single-intent natural-language requests to the right tool in a bounded enterprise operations catalog.
  - Shortlisting the top-K candidate tools from a larger or dynamically changing catalog (including tools unseen during training).
  - Detecting unsupported/out-of-distribution (OOD), no-tool, ambiguous, missing-argument, and multi-intent requests so the system clarifies, abstains, or defers safely.
  - Validating extracted arguments against explicit schemas and executing approved requests against a local synthetic SQLite sandbox.
- **Concrete routing example (illustrative target behavior, not yet implemented):**
  - *Request:* `"Refund order #ORD-4821 for $49.99 because the item arrived damaged."`
  - *Intended pipeline flow:*
    1. Input processing normalizes text without discarding key entities (`ORD-4821`, `$49.99`).
    2. Classifier/ranker scores candidate tools and ranks `commerce.issue_refund` ahead of near-neighbors like `commerce.get_order_status` or `finance.create_invoice`.
    3. Confidence calibration maps raw scores to an estimated probability using parameters fit on a held-out calibration split.
    4. OOD and ambiguity checks verify the request is in-distribution and has a clear margin over the runner-up.
    5. Routing policy emits `route` (or `confirmation_required` if the tool is high-risk, or `needs_arguments` if required fields such as refund reason/amount are missing—never inventing missing values).
    6. Argument extraction and JSON/Pydantic schema validation check field types, bounds, and enums.
    7. Authorization checks whether the caller holds the required permission for `commerce.issue_refund`.
    8. Confirmation gate binds any human approval to the exact action and arguments before the sandbox handler executes idempotently inside a transaction.
- **Explicit non-goals:**
  - Building a general-purpose chatbot, conversational assistant, or open-ended web-browsing agent.
  - Wrapping a hosted LLM API as the primary classifier.
  - Connecting to real payment processors, email servers, CRMs, or customer records during MVP.
  - Claiming that an ML classifier alone guarantees authorization or execution safety.
  - Multi-node distributed infrastructure, Kubernetes, Redis, PostgreSQL, FAISS, vector databases, or experiment-tracking servers before measured evidence proves they are needed.
  - Fine-tuning large language models or training models that require CUDA/dedicated GPUs.
  - Fabricating benchmark numbers, dataset sizes, or demo metrics.

---

## 2. Problem Decomposition

ToolSelect decomposes tool selection into **12 distinct subproblems**. Treating them as one undifferentiated prompt or classifier hides failure modes and makes debugging, evaluation, and safety auditing impossible.

| # | Subproblem | Primary Question | Failure if Conflated |
| --- | --- | --- | --- |
| 1 | Closed-set tool classification | Which tool in a fixed catalog fits this request? | Cannot generalize to newly added tools; fails silently on unseen intents. |
| 2 | Semantic tool retrieval | Which small subset of tools (top-K) is relevant to this request? | Passing every tool to downstream models wastes context, latency, and accuracy. |
| 3 | Dynamic tool ranking | How should candidate tools (including unseen ones) be ordered by relevance? | Static class indices break whenever the catalog changes. |
| 4 | Confidence calibration | Does a reported 0.85 score actually correspond to ~85% empirical accuracy? | Raw logits, softmax outputs, and cosine similarities are frequently overconfident or uncomparable across models. |
| 5 | Out-of-distribution (OOD) detection | Is this request outside what the catalog supports at all? | Closed-set softmax forces unsupported requests onto the closest known tool. |
| 6 | Ambiguity detection | Could the request plausibly map to multiple tools, or lack sufficient signal? | High-stakes wrong actions happen when a 50/50 split picks a winner arbitrarily. |
| 7 | Structured argument extraction | Which parameter values are explicitly stated, and which are missing? | Inventing IDs, recipients, amounts, or dates corrupts downstream state. |
| 8 | Schema validation | Do extracted arguments satisfy types, formats, ranges, and required keys? | Malformed inputs trigger runtime failures or subtle logic bugs. |
| 9 | Authorization & policy gating | Is the caller allowed to execute this tool with these arguments, and is confirmation required? | An untrusted ML prediction can never be treated as permission to act. |
| 10 | Tool execution (sandbox) | Can an authorized mutation execute safely, transactionally, and idempotently? | Retries duplicate side effects; partial writes leave inconsistent state. |
| 11 | Model optimization | Can inference run within CPU latency and RAM budgets without losing quality? | Exporting to ONNX or quantizing without parity checks silently degrades accuracy and calibration. |
| 12 | Evaluation & observability | How do we measure quality, drift, latency, and regressions reproducibly? | Without frozen splits, hashes, and telemetry, changes become guesswork. |

---

## 3. Closed-Set Classification vs. Dynamic Catalog Ranking

ToolSelect intentionally treats these as **two separate tasks** with separate datasets, metrics, and evaluation splits:

1. **Closed-set classification (Phases 4, 7–9):**
   - Assumes a fixed catalog of known tools `T = {t_1, ..., t_N}`.
   - Input is a user request `x`; output is a score vector over known tool classes (plus optional non-tool/abstention handling).
   - Fast, strong baseline with TF-IDF + linear models and frozen embeddings + linear/MLP heads.
   - Cannot predict a brand-new tool `t_{N+1}` without retraining or expanding the output head.
2. **Dynamic catalog retrieval & ranking (Phase 10):**
   - Input is a pair `(request x, tool description d_t)`.
   - Output is a relevance score `s(x, d_t)` allowing arbitrary tool additions, removals, or edits without changing model output dimensions.
   - Must be evaluated on **held-out tool identities and description families** to measure genuine zero-shot/open-catalog generalization rather than memorization of training tools.

---

## 4. Initial Operating Domain (Proposed)

The planned MVP operates in a synthetic **enterprise operations sandbox** across 6 domains, targeting approximately **30 tools** (subject to refinement in Phase 2):

| Domain | Example Operations (illustrative, finalized in Phase 2) | Typical Risk Profile |
| --- | --- | --- |
| Finance & billing | List/fetch invoices, check payment status, create draft invoice, flag billing dispute, export expense summary | Read-low to mutation-high (financial drafts/disputes) |
| Communication | Draft/send internal message, send customer email, schedule notification, check thread status | Read-low to external/irreversible-high |
| Customer support | Search tickets, fetch ticket details, create ticket, update priority/status, assign agent, add internal note | Read-low to workflow mutation-medium |
| E-commerce | Look up order, track shipment, check inventory, cancel order, issue refund, update shipping address | Read-low to financial/fulfillment-high |
| Project management | List tasks, create task, update task status/assignee, log time, create milestone, fetch sprint summary | Read-low to state mutation-medium |
| Documents & knowledge | Search wiki/SOPs, retrieve document, summarize record metadata, create note, tag/archive document | Read-low to archive mutation-medium |

Every handler in the MVP will run against **synthetic data inside a local SQLite database** (Phase 12). No real payments, email accounts, or customer PII are used.

---

## 5. Expected Routing Decisions & Execution Outcomes

ToolSelect separates **routing/policy decisions** (produced by the ML + policy layer) from **execution outcomes** (produced by the validation/authorization/sandbox layer).

### Routing and Policy Decisions

| State | Meaning | Trigger Condition (intended) |
| --- | --- | --- |
| `route` | Confident single-tool match ready for argument validation and policy checks | In-distribution, calibrated confidence above threshold, clear margin over runner-up, single intent |
| `clarify` | Request is ambiguous between two or more plausible tools or meanings | Small top-1/top-2 margin, high entropy, or underspecified intent |
| `needs_arguments` | Tool is identified, but one or more required parameters are missing or unresolvable | Schema check finds missing/ambiguous required fields; system must ask rather than invent values |
| `no_tool` | Valid conversational, informational, or meta request that requires no tool invocation | Classifier/policy recognizes no external tool action is needed |
| `unsupported` | Out-of-distribution or out-of-scope request not covered by the catalog | OOD detector triggers or confidence falls below abstention floor |
| `multi_intent` | Request asks for multiple distinct tool actions that cannot be collapsed into one call | Multi-intent detector/rules identify multiple intents requiring decomposition or deferral |

### Validation, Authorization, and Execution Outcomes

| State | Meaning | Layer |
| --- | --- | --- |
| `blocked` | Request fails schema validation, allowlist, permission, ownership, or business-constraint checks | Validation / Authorization |
| `confirmation_required` | Valid, authorized high-risk mutation paused until human approval is bound to exact action + arguments | Policy / Confirmation |
| `execution_failed` | Authorized sandbox handler encountered a runtime/constraint/transaction error | Sandbox Execution |
| `executed` | Authorized sandbox handler completed cleanly and recorded an audited, idempotent result | Sandbox Execution |

Dry-run mode is the default for public demos: routing, validation, and policy checks run without mutating sandbox state.

---

## 6. MVP Scope vs. Deferred Extensions

### In Scope for MVP (Phases 0–15 core)

- Reproducible Python 3.11 + `uv` project foundation on Windows/Linux (Phase 1).
- Versioned ~30-tool synthetic catalog with schemas, risk tiers, permissions, and labeling guide (Phase 2).
- Validated pilot dataset (~500–1,000 examples) and expanded reviewed dataset (proposed ~8,400 examples) with group-aware splits and anti-leakage checks (Phases 3, 5).
- Classical baselines (keyword, TF-IDF + Naive Bayes, Logistic Regression, Linear SVM) evaluated fairly on identical splits (Phase 4).
- Cached float32 frozen MiniLM embeddings and trainable PyTorch MLP / dense-feature classifiers (Phases 6–7).
- Independent confidence calibration and reliability evaluation (Phase 8).
- OOD detection, ambiguity detection, and selective abstention policy (Phase 9).
- Semantic retrieval and learned ranking evaluated on held-out unseen tools (Phase 10).
- Structured argument extraction, schema validation, and missing-field handling (Phase 11).
- SQLite synthetic sandbox with permissions, confirmations, idempotency, and audit log (Phase 12).
- FastAPI service with dry-run default, timing, and integration tests (Phase 13).
- ONNX Runtime CPU export, optional quantization, parity verification, and hardware benchmarks (Phase 14).
- Frozen evaluation, robustness checks, ablations, and honest limitation report (Phase 15).

### Deferred / Post-MVP

- React/TypeScript evaluation workbench (Phase 16).
- Monitoring, reviewed feedback loops, model versioning, and rollback tooling (Phase 17).
- Optional MCP discovery and shortlisted-vs-full-catalog agent integration (Phase 18).
- Public dry-run demo packaging and deployment artifacts (Phase 19).
- Fine-tuning transformer backbones, multi-agent orchestration, external SaaS integrations, or distributed infrastructure (out of scope unless justified by evidence).

---

## 7. Proposed Architecture & Module Boundaries

Strict separation of responsibilities prevents training-time leakage, keeps inference lightweight, and ensures ML predictions never bypass deterministic safety checks.

```mermaid
flowchart LR
    subgraph Offline["Offline ML & Registry Pipeline"]
        D["Versioned JSONL Datasets\n(group-aware splits)"] --> T["Training\n(classical, embeddings, MLP, ranker)"]
        R["Tool Registry\n(schemas, risk, perms)"] --> D
        T --> C["Calibration & Policy Selection\n(separate cal/policy splits)"]
        C --> E["Frozen Evaluation\n(isolated held-out test)"]
        C --> A["Versioned Artifacts\n(model + config + hashes)"]
    end

    subgraph Online["Online Inference & Execution Pipeline"]
        U["User Request"] --> P["Input Processing"]
        P --> M["Classifier / Semantic Ranker\n(loaded from versioned artifacts)"]
        R --> M
        M --> G["Calibration + OOD/Ambiguity\n+ Routing Policy"]
        G -->|"clarify / no_tool / unsupported / multi_intent"| O["Structured Decision\n+ Reason Code"]
        G -->|"route"| X["Argument Extraction\n& Schema Validation"]
        X -->|"needs_arguments / blocked"| O
        X -->|"valid"| Z["Authorization &\nConfirmation Gate"]
        Z -->|"blocked / confirmation_required"| O
        Z -->|"authorized"| S["SQLite Sandbox Execution\n(idempotent, audited)"]
        S --> O
        O --> L["Versioned Telemetry\n& Audit Log"]
    end

    A -.->|"verified load"| M
```

Boundary invariants:
- **Dataset preparation** never leaks labels, provenance metadata, or paraphrase groups across splits.
- **Training** fits all learned preprocessing (including TF-IDF vectorizers, scalers, and encoders' downstream heads) on training data only.
- **Evaluation** consumes frozen artifacts and never tunes hyperparameters or thresholds on the final held-out test set.
- **Inference** is stateless relative to training code and loads pinned, hashed artifacts explicitly (no silent fallback models).
- **Tool registry** is the single source of truth for tool IDs, descriptions, schemas, risk levels, permissions, and confirmation flags.
- **Routing policy** emits explicit decision enums and reason codes; it separates raw model scores from calibrated probabilities and policy thresholds.
- **Execution gateway** independently validates arguments, permissions, confirmations, and idempotency before calling any sandbox handler.
- **API & future dashboard** are thin consumers of structured contracts and real backend outputs.

---

## 8. Planned Dataset Schema & Anti-Leakage Controls

Datasets (starting in Phase 3) will use versioned JSONL records with explicit provenance and grouping fields. Proposed minimal schema fields:

- `example_id`: stable unique identifier.
- `dataset_version`: semantic/version tag (e.g., `pilot-v0.1`).
- `text`: raw user request (the only text feature allowed into inference unless context is explicitly modeled).
- `label_type`: `single_tool`, `ambiguous`, `no_tool`, `unsupported`, `multi_intent`, `missing_arguments`.
- `target_tool`: canonical tool ID for `single_tool` (or `null` otherwise).
- `candidate_tools`: list of plausible tools for `ambiguous` or `multi_intent` cases.
- `arguments` / `missing_arguments`: explicit gold parameter annotations where applicable.
- `group_id`: paraphrase/template family ID so closely related phrasings always stay in the same split.
- `source`: provenance (`human_authored`, `template_expanded`, `reviewed_synthetic`, etc.).
- `difficulty`: `standard`, `hard_negative`, `near_ood`, `far_ood`, `noisy`, `challenge`.
- `notes`: optional labeling rationale (never fed to models).

Anti-leakage rules:
1. **Group-aware splitting:** Split by `group_id`, never by random individual rows, so paraphrases from one template cannot appear in both train and test.
2. **Duplicate detection:** Run exact normalization checks and near-duplicate similarity checks before finalizing splits.
3. **Strict split roles:** Keep **train** (model fitting), **dev** (hyperparameter/model selection), **calibration** (temperature scaling / Platt / isotonic calibration), **policy** (OOD, ambiguity, and abstention threshold selection), and **test/audit** (frozen final evaluation) separate. For the small Phase 3 pilot, group-aware cross-validation may be used before Phase 5 expands the dataset.
4. **Feature hygiene:** Assert at pipeline boundaries that metadata columns (`source`, `group_id`, `difficulty`, `notes`, labels) cannot enter model features.
5. **Independent challenge inputs:** Include human-authored, out-of-template requests, hard negatives (adjacent tools sharing vocabulary), near-OOD requests (domain-adjacent but unsupported), and far-OOD requests.
6. **License hygiene:** Verify licenses before importing any external public dataset; do not treat LLM-generated labels as ground truth without review.

---

## 9. Planned Evaluation Strategy & Proposed Targets

Every metric below is a **planned evaluation requirement**—nothing has been measured yet.

| Dimension | Planned Metrics | Notes / Why It Matters |
| --- | --- | --- |
| Closed-set routing | Accuracy, **Macro F1**, per-class precision/recall/F1, confusion matrix | Macro F1 exposes weak minority tools that overall accuracy hides. |
| Retrieval & ranking | Top-K Recall (`R@1`, `R@3`, `R@5`), Mean Reciprocal Rank (MRR), NDCG | Measures shortlisting quality separately from closed-set classification, including held-out unseen tools. |
| Confidence calibration | Expected Calibration Error (ECE), Negative Log-Likelihood (NLL), Brier score, reliability diagrams | Verifies whether predicted probabilities reflect empirical correctness. |
| OOD & abstention | AUROC, AUPRC, False Acceptance Rate (FAR) on unsupported, False Rejection Rate (FRR) on valid | Measures how cleanly unsupported/ambiguous requests are separated from routable ones. |
| Selective prediction | Coverage vs. Selective Risk curve, accuracy at target coverage | Shows the real trade-off between automation rate and error rate. |
| Arguments & execution | Exact-match & per-field argument accuracy, missing-field recall, schema-valid rate, end-to-end execution correctness | Routing to the right tool fails in practice if arguments are wrong or invented. |
| CPU performance & footprint | Cold-start time, warm p50/p95/p99 latency, throughput, peak working-set RSS, artifact size on disk | Must be measured on CPU-only hardware with explicit thread, batch, and sequence settings. |

### Initial Proposed Engineering Targets (NOT Achieved Results)

- **Closed-set routing quality (pilot/MVP exploration target):** Macro F1 substantially beating keyword and majority baselines; final deployment model chosen strictly by evidence (a simpler linear model wins if it matches or beats an MLP).
- **Warm CPU inference latency target (single request, post-Phase 14 goal):** investigate keeping single-request routing comfortably under ~50 ms p95 on CPU once embeddings/classifiers are benchmarked.
- **Peak inference memory target:** stay within a conservative CPU memory footprint (e.g., aiming for <300–500 MiB working set for the serving process, to be measured accurately once ML dependencies exist).
- **Calibration & safety target:** never silently execute a high-risk tool without authorization and confirmation; report both failures and successes transparently.

---

## 10. Reproducibility Strategy

Future ML phases will record and preserve:

1. **Dataset versioning & hashes:** SHA-256 content hashes and version IDs recorded in experiment manifests.
2. **Configuration hashing:** Immutable snapshot + SHA-256 hash of effective config YAML/JSON for every run.
3. **Group-aware split manifests:** Saved IDs/hashes for train/dev/calibration/policy/test splits.
4. **Encoder & model revisions:** Exact Hugging Face model ID, commit revision, tokenizer settings, and max sequence length (starting Phase 6).
5. **Random seeds:** Explicit integer seeds recorded across Python, NumPy, scikit-learn, and PyTorch; multi-seed variance reported when comparing models.
6. **Dependency locking:** `pyproject.toml`, `.python-version`, and `uv.lock` committed on `main`.
7. **Git commit tracking:** Each experiment run records the active commit hash and clean/dirty status.
8. **Artifact isolation:** Large generated weights, cached float32 embeddings, checkpoints, and bulky outputs are gitignored rather than committed directly; small metadata/summary manifests may be tracked.

---

## 11. Hardware & Resource Constraints

ToolSelect is designed for **CPU-only, resource-constrained local development and inference**:

- **Device target:** Commodity x86-64 CPU with no dedicated GPU or CUDA requirement.
- **Memory discipline:** Keep runtime dependencies, batch sizes, and serving working sets small enough for machines with limited free physical RAM.
- **Storage:** Standard local filesystem; no external database or vector-store server required for MVP.

Architectural consequences:
- **CPU-only by design:** No CUDA dependencies or GPU-only training assumptions.
- **Lightweight initial environment:** Phase 1 installs zero heavy ML/serving dependencies (no PyTorch, Sentence Transformers, ONNX, FastAPI, Docker, or WSL).
- **Cached float32 embeddings:** Compute transformer embeddings once per dataset snapshot in small batches (starting batch size 4–8), cache on disk, and train classifiers cheaply from cached arrays.
- **Configurable thread counts:** Expose thread count explicitly and benchmark on real tasks instead of assuming all logical cores are optimal.
- **Single-process discipline:** Run one heavy experiment at a time; avoid unnecessary multiprocessing or large hyperparameter grids during local runs.
- **Minimal local storage:** Prefer SQLite and NumPy over external servers until scale demands otherwise.

---

## 12. Security & Safety Principles

These are **application-level invariants**, not claims that an ML model guarantees safety:

1. **Model predictions are untrusted recommendations.** A classifier saying `route -> commerce.issue_refund` never grants permission to issue a refund.
2. **Defense-in-depth pipeline:** Routing, argument extraction, schema validation, authorization, confirmation, and execution are separate components.
3. **No hallucinated arguments:** Never fabricate IDs, recipients, amounts, dates, or free-text payloads. Relative dates normalize against an explicit reference time and timezone.
4. **Explicit confirmation binding:** High-risk mutations require confirmation bound to the exact validated tool name and argument payload; re-check authorization at execution time.
5. **Untrusted inputs:** Treat both user prompts and imported tool descriptions as untrusted data; neither may alter system permissions or policies.
6. **Transactional, idempotent sandbox:** Mutation handlers in Phase 12 use SQLite transactions and idempotency keys; public demos default to dry-run.
7. **Privacy & secrets:** Keep secrets in local environment variables (never committed). Keep private study documents (`learning_journal.md`, `interview_prep.md`) gitignored, untracked, and excluded from builds and artifacts.

---

## 13. Acceptance Criteria (Phase 0 & Phase 1)

- [x] `PROJECT_SPEC.md` documents problem identity, decomposition, domains, decision states, MVP scope, architecture, evaluation strategy, reproducibility, hardware constraints, security invariants, and roadmap without claiming unmeasured results.
- [ ] Git repository initialized on `main` only (no feature/temporary branches).
- [ ] Root `.gitignore` ignores `.venv/`, caches, build outputs, local secrets, future bulky artifacts, and both private study documents before creating them.
- [ ] Reproducible Python 3.11 + `uv` project with `src/toolselect/` layout, `pyproject.toml`, `.python-version`, and generated `uv.lock`.
- [ ] Minimal working CLI (`--help`, `--version`, `info`, `check-config`) with zero placeholder ML commands.
- [ ] Automated pytest suite verifying imports, CLI behavior, config loading/validation, and error paths.
- [ ] Ruff lint and formatting config + passing checks.
- [ ] GitHub Actions CI workflow configured for `uv sync --locked`, Ruff, and pytest.
- [ ] Accurate `README.md`, `docs/architecture.md`, and `.env.example`.
- [ ] Private `learning_journal.md` and `interview_prep.md` created, comprehensive, ignored, and untracked.
- [ ] Stop after Phase 1 and await explicit authorization for Phase 2.

---

## 14. Phased Development Roadmap

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Project specification, scope, architecture, evaluation & safety design | Complete (this document) |
| 1 | Repository, Python 3.11 + `uv` foundation, minimal package, CLI, tests, lint, CI, docs, private study logs | Complete (local + wheel verified) |
| 2 | Versioned 30-tool catalog, schemas, risk/permission metadata, labeling guidelines | Complete (`catalog/tools_v1.json`, `docs/annotation_guidelines.md`) |
| 3 | Validated pilot dataset (~500–1,000 labeled examples) and group-aware splits | Complete (`data/pilot/pilot_v0_1.jsonl`, `docs/dataset_card.md`) |
| 4 | Keyword, TF-IDF + Naive Bayes, Logistic Regression, Linear SVM fair baselines | Complete (`docs/baseline_report_phase4.md`, provisional synthetic pilot) |
| 5 | Expanded reviewed dataset (~8,400 proposed examples), hard negatives, anti-leakage checks, isolated test set, dataset card | Engineering complete (provisional `dataset-v1.0-draft`, human review & challenge set pending; see `docs/dataset_card_v1.md`) |
| 6 | Frozen MiniLM semantic embeddings, cached float32 features, encoder reproducibility | Not started |
| 7 | Dense-feature classifiers and trainable PyTorch MLP with reproducible experiments | Not started |
| 8 | Independent confidence calibration and reliability measurements | Not started |
| 9 | OOD detection, ambiguity and abstention policy, selective prediction analysis | Not started |
| 10 | Semantic tool retrieval, learned ranker, dynamic catalog & held-out-tool benchmark | Not started |
| 11 | Structured argument extraction, validation, missing-field handling & evaluation | Not started |
| 12 | SQLite synthetic enterprise sandbox, permissions, confirmations, idempotency & audit log | Not started |
| 13 | FastAPI routing/inference service, version compatibility, dry-run & integration tests | Not started |
| 14 | ONNX export, CPU inference, quantization, parity & hardware benchmarks | Not started |
| 15 | Frozen evaluation, robustness, ablations, measured results & limitations | Not started |
| 16 | React/TypeScript evaluation workbench using real predictions & metrics | Not started |
| 17 | Monitoring, reviewed feedback, model versioning & rollback | Not started |
| 18 | Optional MCP discovery and agent integration; shortlisted vs. full catalog comparison | Not started |
| 19 | Reproducible deployment, model/dataset cards, benchmark report, public dry-run demo | Not started |

---

## 15. Known Limitations at Phase 0

1. No real or synthetic dataset exists yet; example counts (~500–1,000 pilot, ~8,400 expanded) are planning estimates.
2. The 30-tool catalog has not been formally specified yet (Phase 2).
3. No model has been trained, calibrated, or benchmarked; performance and memory targets remain hypotheses.
4. Initial local verification covers one development platform; Linux and Windows compatibility are checked through CI.
5. Exact dependency versions for ML phases (scikit-learn, NumPy, PyTorch CPU, Sentence Transformers, ONNX Runtime) are intentionally deferred until the phases that consume them, to keep Phase 1 fast and RAM-friendly.
