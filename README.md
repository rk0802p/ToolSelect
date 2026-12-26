# ToolSelect

A CPU-first, trainable natural-language tool-selection and routing engine for AI agents.

ToolSelect treats tool routing as a **supervised, measurable ML and systems engineering problem**—combining classical and neural baselines, frozen transformer embeddings, semantic retrieval for dynamic catalogs, independent confidence calibration, OOD/ambiguity abstention, argument validation, and policy-gated sandbox execution.

> **Current Status (Phase 9 Complete on Frozen `dataset-v1.3-draft` — Autonomous Dataset Verification Closed):**  
> Current defaults target **`catalog/tools_v2.json`** (`2.0.0`, schema `1.1.0`), **`dataset-v1.3-draft`** (**frozen provisional experimental dataset for Phases 7–10**; `6,215` records, `35` cross-audited non-test corrections over `v1.2`, strict zero-leakage 5-way split, `0` semantic changes to sealed `test`), **`configs/baselines_v1_3.yaml`** (`artifacts/experiments_v1_3/`, `17` classical baselines), compatible `v1.3` frozen **`sentence-transformers/all-MiniLM-L6-v2`** (`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Apache-2.0) embedding caches (`train` `[3,705, 384]`, `dev` `[616, 384]`, Phase 8 `calibration` `[619, 384]`, and explicitly authorized Phase 9 `policy` `[640, 384]`, `float32`, CPU-only `onnxruntime` `CPUExecutionProvider`; **`test`, `pilot_test`, and AI challenge set remain strictly sealed**), **Phase 7 dense-feature classical classifiers + CPU-only PyTorch neural networks** (`13` dense runs + `6` neural architectures × `3` seeds = `18` neural runs, `108` trained networks in `artifacts/experiments_phase7/`), **Phase 8 confidence calibration & reliability evaluation** (`configs/calibration_v1_3.yaml`, `artifacts/calibration_phase8/`), and **Phase 9 OOD detection, ambiguity handling, selective prediction & abstention policy** (`configs/ood_policy_v1_3.yaml`, `artifacts/ood_policy_phase9/`, 5-fold group OOF detector training + 5-fold group cross-fit threshold evaluation on `policy`, checksum-verified artifacts, SVG risk-coverage curves, CLI `ood-fit` / `ood-compare` / `policy-inspect` / `policy-predict` / `policy-benchmark`). At the `max_far = 0.10` **tuning target** (not a guaranteed out-of-sample maximum), **`svm_wordchar_c1_hinge` + `temperature_scaling` + `neg_entropy`** (`ood_threshold=-0.005345`) achieves **`AURC=0.1565`**, cross-fit supported coverage **`201/475` (`42.32%`)**, selective accuracy **`200/219` (`91.32%`)**, wrong supported-tool rate **`1/475` (`0.21%`)**, and FAR **`18/165` (`10.91%`)**; **`pt_mlp128_adamw_ln__seed202` + `neg_entropy`** leads OOD AUROC (`0.7885` on `policy`, `0.6979` on `dev`). **Autonomous dataset verification is closed**: individual semantic review completed for all **`6,215/6,215`** records (`5,580` non-test + `635` isolated sealed-test, aggregate only), independent blind AI cross-auditing completed (`490` dual-session records, `92.04%` coarse agreement), Wave 1 targeted schema re-verification completed (`245/245`), blind final adjudication completed (`4/4`), and the **AI-authored robustness benchmark (`240/240`) is finalized**. **Human verification was not performed and is an optional future enhancement, not a pending project requirement.** **Safety note:** Phase 9 outputs always set `execution_authorized=False` and `argument_extraction_complete=False`. Phase 10+ (dynamic retrieval/ranker, argument extraction, sandbox DB, API server, ONNX model export/quantization, UI) are **not yet implemented**.

See [docs/phase9_ood_and_policy_report.md](docs/phase9_ood_and_policy_report.md), [docs/autonomous_verification_v1_3_report.md](docs/autonomous_verification_v1_3_report.md), [docs/phase8_calibration_report.md](docs/phase8_calibration_report.md), [docs/phase7_dense_and_neural_report.md](docs/phase7_dense_and_neural_report.md), [docs/dataset_card_v1_3.md](docs/dataset_card_v1_3.md), [docs/phase5_4_audit_report.md](docs/phase5_4_audit_report.md), [docs/dataset_card_v1_2.md](docs/dataset_card_v1_2.md), [docs/baseline_report_v1_2.md](docs/baseline_report_v1_2.md), [docs/phase6_embeddings_report.md](docs/phase6_embeddings_report.md), [docs/baseline_report_phase5_2_v1_1.md](docs/baseline_report_phase5_2_v1_1.md), [docs/phase5_1_audit_report.md](docs/phase5_1_audit_report.md), [docs/dataset_card_v1_1.md](docs/dataset_card_v1_1.md), [docs/dataset_card_v1.md](docs/dataset_card_v1.md), [docs/review_workflow.md](docs/review_workflow.md), [docs/challenge_set_protocol.md](docs/challenge_set_protocol.md), and [docs/baseline_report_phase4.md](docs/baseline_report_phase4.md).

## Problem Statement

Prompting an LLM with every available tool definition on every turn is slow, costly, difficult to reproduce, and poorly calibrated for ambiguity or unsupported requests. ToolSelect separates tool selection into explicit, testable stages:

```text
Request
  -> input processing
  -> supervised classifier / semantic tool ranker
  -> confidence calibration + OOD & ambiguity checks
  -> routing policy (route / clarify / needs_arguments / no_tool / unsupported / multi_intent)
  -> argument extraction & schema validation
  -> authorization & confirmation gate
  -> optional synthetic SQLite sandbox execution
  -> versioned telemetry & evaluation
```

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for the full design specification and [docs/architecture.md](docs/architecture.md) for the architecture overview.

## Repository Structure

```text
ToolSelect/
├── PROJECT_SPEC.md           # Phase 0 public technical specification
├── README.md                 # This file
├── pyproject.toml            # Packaging, dependencies, Ruff & pytest config
├── uv.lock                   # Locked dependency graph generated by uv
├── .python-version           # Python 3.11 pin
├── .gitignore                # Ignore rules (venv, caches, artifacts, private notes)
├── .env.example              # Safe environment variable template
├── catalog/
│   ├── tools_v1.json         # Historical 30-tool catalog (Phase 2–4 compatibility)
│   └── tools_v2.json         # Current authoritative 30-tool catalog (v2.0.0)
├── configs/
│   ├── project.yaml          # Portable base configuration (defaults to v1.3 + tools_v2)
│   ├── dataset_v1.yaml       # Expanded dataset build configuration
│   ├── remediation_v1_2.yaml # Phase 5.3 policy remediation config (v1.1 -> v1.2-draft)
│   ├── remediation_v1_3.yaml # Phase 5.4 cross-audited remediation config (v1.2 -> v1.3-draft)
│   ├── embeddings_minilm_l6_v2.yaml # Pinned Phase 6 frozen MiniLM encoder config
│   ├── baselines_v1.yaml     # Preserved Phase 4 pilot classical baseline suite config
│   ├── baselines_v1_1.yaml   # Preserved Phase 5.2 classical baseline suite config (v1.1)
│   ├── baselines_v1_2.yaml   # Preserved Phase 5.3 classical baseline suite config (v1.2)
│   ├── baselines_v1_3.yaml   # Current Phase 5.4 classical baseline suite config (v1.3)
│   ├── dense_baselines_v1_3.yaml # Phase 7 dense-feature classical classifier configs
│   ├── neural_v1_3.yaml      # Phase 7 CPU-only PyTorch neural classifier configs
│   ├── calibration_v1_3.yaml # Phase 8 confidence calibration & cross-fitting config
│   └── ood_policy_v1_3.yaml  # Phase 9 OOD detection & abstention policy config
├── data/
│   ├── pilot/                # Preserved Phase 3 synthetic pilot (pilot-v0.1, 900 rows)
│   ├── v1_draft/             # Preserved superseded Phase 5 draft (dataset-v1.0-draft)
│   ├── v1_1_draft/           # Preserved Phase 5.1/5.2 draft (dataset-v1.1-draft, 80 needs_review)
│   ├── v1_2_draft/           # Preserved Phase 5.3 draft (dataset-v1.2-draft, 145 needs_review)
│   ├── v1_3_draft/           # Current frozen dataset-v1.3-draft (6,215 rows, 148 needs_review)
│   └── challenge/            # Neutral contributor brief & challenge manifests (raw JSONL ignored)
├── docs/
│   ├── architecture.md       # High-level architecture & module boundaries
│   ├── catalog_design.md     # Representation trade-offs, invariants & versioning
│   ├── annotation_guidelines.md # Dataset labeling rules & Phase 5.3 ratified policies
│   ├── dataset_card.md       # Historical pilot dataset card
│   ├── dataset_card_v1.md    # Historical v1.0 draft dataset card
│   ├── dataset_card_v1_1.md  # Historical v1.1 draft dataset card (80 needs_review)
│   ├── dataset_card_v1_2.md  # Historical v1.2 draft dataset card (145 needs_review)
│   ├── dataset_card_v1_3.md  # Current frozen v1.3 draft dataset card & limitations
│   ├── phase5_1_audit_report.md # Phase 5.1 remediation audit report
│   ├── phase5_4_audit_report.md # Phase 5.4 promotion & freeze report
│   ├── autonomous_verification_v1_3_report.md # Closed autonomous verification report (6,215/6,215)
│   ├── phase6_embeddings_report.md # Phase 6 frozen MiniLM report & CPU benchmarks
│   ├── phase7_dense_and_neural_report.md # Phase 7 dense & PyTorch neural report
│   ├── phase8_calibration_report.md # Phase 8 confidence calibration & reliability report
│   ├── phase9_ood_and_policy_report.md # Phase 9 OOD detection & abstention policy report
│   ├── review_workflow.md    # Review & two-step CSV adjudication workflow
│   ├── challenge_set_protocol.md # Independent challenge-set protocol
│   ├── baseline_report_phase4.md # Historical Phase 4 pilot CV comparison & benchmarks
│   ├── baseline_report_phase5_2_v1_1.md # Historical Phase 5.2 v1.1 baseline report
│   └── baseline_report_v1_2.md # Historical Phase 5.3 v1.2 baseline report
├── src/
│   └── toolselect/
│       ├── __init__.py       # Package metadata (__version__)
│       ├── __main__.py       # `python -m toolselect` entrypoint
│       ├── baselines.py      # Model 0 keyword router + TF-IDF NB/LR/LinearSVC pipelines
│       ├── calibration.py    # Phase 8 temperature/Platt/log-prob calibrators & reliability metrics
│       ├── catalog.py        # Catalog validator, hashing, recursive schema checks & MCP export
│       ├── challenge.py      # Independent challenge brief & validation helpers
│       ├── cli.py            # CLI (catalog, dataset, split, review, baselines, embeddings, Phase 7-8)
│       ├── config.py         # Pydantic v2 YAML config loader & validator
│       ├── dataset.py        # Dataset schema, validator, strict missing partition & feature guard
│       ├── dataset_builder.py # Deterministic expanded draft dataset generator
│       ├── dedup.py          # Normalization, exact/near-dup & catalog-overlap audit
│       ├── dense.py          # Phase 7 dense-feature classical classifiers (LR/LinearSVC/Centroid/KNN)
│       ├── embeddings.py     # CPU-only ONNX Runtime frozen MiniLM encoder & benchmarks
│       ├── evaluation.py     # Score semantics, metrics, slices, confusions & fold stats
│       ├── experiments.py    # Group-CV runner, held-out dev eval, persistence & benchmarking
│       ├── feature_cache.py  # Atomic SHA-256-verified float32 embedding cache & split guards
│       ├── logging_utils.py  # Scoped package logger helper
│       ├── neural.py         # Phase 7 CPU-only PyTorch linear/MLP models & training loop
│       ├── ood.py            # Phase 9 uncertainty signals, similarity index & OOD detectors
│       ├── phase7_experiments.py # Phase 7 experiment runner, comparison & prediction
│       ├── phase8_experiments.py # Phase 8 calibration cross-fitting runner & SVG reliability diagrams
│       ├── phase9_experiments.py # Phase 9 leak-free OOF OOD/policy runner & inference
│       ├── policy.py         # Phase 9 typed RoutingDecision, selective metrics & policy artifacts
│       ├── remediate_v1_1.py # Deterministic Phase 5.1 remediation pipeline (v1.0 -> v1.1)
│       ├── remediate_v1_2.py # Deterministic Phase 5.3 remediation pipeline (v1.1 -> v1.2)
│       ├── remediate_v1_3.py # Deterministic Phase 5.4 remediation pipeline (v1.2 -> v1.3)
│       ├── review.py         # Hardened review pack, CSV conversion & idempotent ledger
│       └── splits.py         # Deterministic stratified group & 5-way leakage-checked splits
├── tests/
│   ├── test_smoke.py         # Import, metadata & logging tests
│   ├── test_config.py        # Config loading & validation failure tests
│   ├── test_catalog.py       # Catalog schema, policy, hash, lookup & CLI tests
│   ├── test_dataset.py       # Dataset schema, dedup, splitting, leakage & CLI tests
│   ├── test_baselines.py     # Metrics, anti-leakage, models, persistence & CLI tests
│   ├── test_phase5.py        # Expanded dataset, review & 5-way split tests
│   ├── test_phase5_1.py      # Phase 5.1 remediation & catalog v2 regression tests
│   ├── test_phase5_2.py      # Phase 5.2 defaults, strict split, review & CSV regression tests
│   ├── test_phase5_3.py      # Phase 5.3 v1.2 remediation, sealed test & policy tests
│   ├── test_phase5_4.py      # Phase 5.4 v1.3 promotion, freeze & compatibility tests
│   ├── test_embeddings.py    # Phase 6 unit & opt-in real-model MiniLM integration tests
│   ├── test_phase7.py          # Phase 7 dense/neural training & artifact tests
│   ├── test_phase8_calibration.py # Phase 8 calibration math, guards & artifact tests
│   ├── test_phase9_ood_policy.py # Phase 9 OOD signals, policy routing & guard tests
│   └── test_cli.py           # CLI & module entrypoint tests
└── .github/
    └── workflows/
        └── ci.yml            # GitHub Actions CI (ubuntu-latest & windows-latest)
```

## Hardware Design Target

ToolSelect is designed for **CPU-only, resource-constrained local execution** with no CUDA requirement and conservative memory usage (configurable thread counts and batch sizes).

To stay lightweight and portable:
- Base runtime dependencies stay minimal (`pydantic`, `pyyaml`).
- Classical ML dependencies (`numpy`, `scikit-learn`, `psutil`, with transitive `scipy`, `joblib`, `threadpoolctl`) live in the optional `--extra classical` group.
- Phase 6 CPU embedding dependencies (`onnxruntime`, `tokenizers`, `huggingface-hub`, `numpy`, `psutil`) live in `--extra embeddings` (zero PyTorch/CUDA).
- Phase 7 CPU-only PyTorch neural training dependencies (`torch` from the explicit `pytorch-cpu` index, `numpy`, `scikit-learn`, `psutil`) live in the optional `--extra neural` group, keeping ordinary CI and the ONNX embedding runtime lightweight.
- Serving/UI dependencies (`fastapi`, frontend tooling) remain deferred until Phase 13+ where they are actually required.

## Local Setup (Windows PowerShell)

Prerequisites: **Python 3.11**, **[uv](https://docs.astral.sh/uv/)**, and **Git**.

```powershell
# Install exact locked dependencies (base CLI only)
uv sync --locked

# Or include optional classical ML baseline dependencies (NumPy, scikit-learn, psutil)
uv sync --locked --extra classical

# Or also include Phase 7 CPU-only PyTorch neural training dependencies
uv sync --locked --extra classical --extra embeddings --extra neural

# Verify CLI help, version, and runtime info
uv run python -m toolselect --help
uv run python -m toolselect --version
uv run python -m toolselect info

# Validate base YAML configuration
uv run python -m toolselect check-config --config configs/project.yaml

# Validate and inspect the 30-tool catalog (works inside or outside repo via wheel resource)
uv run python -m toolselect validate-catalog
uv run python -m toolselect list-tools --risk high
uv run python -m toolselect show-tool finance.search_invoices --mcp

# Validate, inspect, audit, and strictly verify the frozen v1.3 dataset + tools_v2.json
uv run python -m toolselect validate-dataset --expected-version dataset-v1.3-draft --require-all-tools
uv run python -m toolselect dataset-stats --splits data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json --readiness
uv run python -m toolselect audit-dataset
uv run python -m toolselect audit-contamination --splits data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json
uv run python -m toolselect split-five-way --verify-only

# Historical artifacts remain explicitly accessible (cross-version mixing is rejected)
uv run python -m toolselect validate-dataset --dataset data/v1_2_draft/dataset_v1_2_draft.jsonl --catalog catalog/tools_v2.json --expected-version dataset-v1.2-draft --require-all-tools
uv run python -m toolselect split-five-way --verify-only --dataset data/v1_2_draft/dataset_v1_2_draft.jsonl --catalog catalog/tools_v2.json --output data/v1_2_draft/splits/dataset_v1_2_draft_5way_seed42.json
uv run python -m toolselect validate-dataset --dataset data/v1_1_draft/dataset_v1_1_draft.jsonl --catalog catalog/tools_v2.json --expected-version dataset-v1.1-draft --require-all-tools
uv run python -m toolselect validate-dataset --dataset data/pilot/pilot_v0_1.jsonl --catalog catalog/tools_v1.json --require-all-tools

# Train, compare, inspect, predict, and benchmark frozen v1.3 classical baselines (cal/policy/test sealed)
uv run python -m toolselect train-baselines --config configs/baselines_v1_3.yaml
uv run python -m toolselect compare-experiments --experiments-dir artifacts/experiments_v1_3
uv run python -m toolselect evaluate-baselines --experiment artifacts/experiments_v1_3/phase5_4_v1_3_draft__svm_wordchar_c1_hinge
uv run python -m toolselect predict-tool "Find all overdue invoices for Acme" --keyword
uv run python -m toolselect predict-tool "Find all overdue invoices for Acme" --artifact artifacts/experiments_v1_3/phase5_4_v1_3_draft__svm_wordchar_c1_hinge/model.joblib
uv run python -m toolselect benchmark-baselines --artifact artifacts/experiments_v1_3/phase5_4_v1_3_draft__svm_wordchar_c1_hinge/model.joblib

# Phase 6 frozen MiniLM embeddings (v1.3 train & dev by default; calibration authorized for Phase 8; policy/test sealed)
uv run python -m toolselect encoder-info --resolve-artifacts
uv run python -m toolselect extract-embeddings --local-files-only
uv run python -m toolselect validate-embeddings --cache-dir artifacts/embeddings/minilm_l6_v2__dataset_v1_3_draft__train --config configs/embeddings_minilm_l6_v2.yaml --dataset data/v1_3_draft/dataset_v1_3_draft.jsonl --splits data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json --split-name train --catalog catalog/tools_v2.json
uv run python -m toolselect inspect-embeddings --cache-dir artifacts/embeddings/minilm_l6_v2__dataset_v1_3_draft__dev
uv run python -m toolselect benchmark-encoder --local-files-only --sample-size 128 --batch-sizes 4,8,16 --illustrative-similarity

# Phase 7 dense-feature classical classifiers & CPU-only PyTorch MLPs (v1.3 train & dev only; cal/policy/test sealed)
uv run python -m toolselect train-dense --config configs/dense_baselines_v1_3.yaml
uv run python -m toolselect train-neural --config configs/neural_v1_3.yaml
uv run python -m toolselect compare-phase7
uv run python -m toolselect inspect-phase7-model --model-dir artifacts/experiments_phase7/phase7_neural_v1_3__pt_mlp128_adamw_ln__seed202
uv run python -m toolselect predict-phase7 --model-dir artifacts/experiments_phase7/phase7_neural_v1_3__pt_mlp128_adamw_ln__seed202 --text "Find all overdue invoices for Acme" --local-files-only
uv run python -m toolselect benchmark-phase7 --model-dir artifacts/experiments_phase7/phase7_neural_v1_3__pt_mlp128_adamw_ln__seed202 --local-files-only

# Phase 8 confidence calibration & reliability evaluation (requires explicit --allow-calibration; policy/test sealed)
uv run python -m toolselect calibrate-fit --config configs/calibration_v1_3.yaml --allow-calibration --authorization-reason "Phase 8 calibration"
uv run python -m toolselect calibrate-compare
uv run python -m toolselect calibrate-inspect --artifact artifacts/calibration_phase8/svm_wordchar_c1_hinge/calibrator.json
uv run python -m toolselect calibrate-predict --artifact artifacts/calibration_phase8/svm_wordchar_c1_hinge/calibrator.json --text "Find all overdue invoices for Acme" --top-k 3
uv run python -m toolselect calibrate-benchmark --artifact artifacts/calibration_phase8/svm_wordchar_c1_hinge/calibrator.json

# Phase 9 OOD detection, selective prediction & abstention policy (requires explicit --allow-policy; test/challenge sealed)
uv run python -m toolselect ood-fit --config configs/ood_policy_v1_3.yaml --allow-policy --authorization-reason "Phase 9 OOD policy"
uv run python -m toolselect ood-compare
uv run python -m toolselect policy-inspect --artifact artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json
uv run python -m toolselect policy-predict --artifact artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json --text "Find all overdue invoices for Acme Corp" --local-files-only
uv run python -m toolselect policy-benchmark --artifact artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json --local-files-only
```

*(On Linux/macOS, the exact same `uv` commands apply.)*

## Quality Checks

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run pytest -m embeddings_model -v
```

## Continuous Integration

[.github/workflows/ci.yml](.github/workflows/ci.yml) defines a lightweight matrix workflow for `ubuntu-latest` and `windows-latest` running `uv sync --locked --extra classical`, Ruff lint/format checks, `pytest` (default suite excluding opt-in `embeddings_model`), `encoder-info`, and CLI smoke commands across current (`dataset-v1.3-draft` / `catalog/tools_v2.json`) and preserved historical (`pilot-v0.1`, `dataset-v1.0-draft`, `dataset-v1.1-draft`, `dataset-v1.2-draft`, `catalog/tools_v1.json`) artifacts on pushes and pull requests to `main`. Ordinary CI intentionally omits PyTorch and model-weight downloads.

## Development Roadmap

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Project specification, architecture, evaluation & safety design | Complete |
| 1 | Repository, Python 3.11 + `uv`, minimal package, CLI, tests, lint, CI, docs | Complete (local + wheel verified) |
| 2 | Versioned 30-tool catalog, schemas, risk/permission metadata, labeling guide | Complete (local) |
| 3 | Validated pilot dataset (~500–1,000 examples) & group-aware splits | Complete (900 synthetic unreviewed drafts) |
| 4 | Classical baselines (keyword, TF-IDF + NB / LogReg / Linear SVM) | Complete (provisional uncalibrated pilot CV; `pilot_test` sealed) |
| 5 | Expanded dataset engineering, review workflow, challenge protocol & 5-way splits | Superseded draft (`dataset-v1.0-draft`, preserved) |
| 5.1 | Leakage/exposure remediation, catalog v2 (`tools_v2.json`), semantic fixes & argument validation | Preserved (`dataset-v1.1-draft`, `80` `needs_review`) |
| 5.2 | Quality gate: defaults/CI sync, strict split checks, review hardening + CSV pack, refreshed v1.1 baselines | Preserved (`artifacts/experiments_v1_1/`) |
| 5.3 | Ratified annotation-policy remediation (`185` non-test fixes, sidecar metadata), refreshed v1.2 baselines | Preserved (`dataset-v1.2-draft`, `145` `needs_review`) |
| 5.4 | Autonomous multi-agent audit, `35` cross-audited corrections, frozen provisional dataset for Phases 7–10 | Complete (`dataset-v1.3-draft`; autonomous verification closed `6,215/6,215` + `240/240` AI challenge benchmark; human verification optional future enhancement) |
| 6 | Frozen MiniLM embeddings, cached float32 features, encoder reproducibility | Complete (local ONNX CPU caches for `v1.3` `train`/`dev` + Phase 8 `calibration`; `policy`/`test` sealed) |
| 7 | Dense-feature classical classifiers & CPU-only PyTorch MLPs (`48` models compared, `108` trained networks) | Complete (local artifacts; `svm_wordchar_c1_hinge` leads at `0.9016` dev F1) |
| 8 | Independent confidence calibration & reliability evaluation (5-fold group cross-fitting, SVG reliability diagrams) | Complete (`svm_wordchar_c1_hinge` + `temperature_scaling`: OOF NLL `2.2727` → `0.3698`, ECE `0.7678` → `0.0225`) |
| 9 | OOD detection, ambiguity & abstention policy, selective prediction | Complete (`svm_wordchar_c1_hinge` + `neg_entropy`: `AURC=0.1565`, `CF cov=42.3%`, `sel_acc=91.3%`, `FAR=10.9%`; `pt_mlp128_adamw_ln__seed202`: `pol AUROC=0.7885`; `test`/challenge sealed) |
| 10–12 | Dynamic retrieval/ranker, argument extraction, SQLite sandbox | Next (Phase 10) / Planned |
| 13–15 | FastAPI service, ONNX CPU optimization, frozen evaluation & ablations | Planned |
| 16–19 | React/TS workbench, monitoring, optional MCP, public dry-run demo | Planned |
