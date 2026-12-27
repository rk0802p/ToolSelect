# ToolSelect Model Card — Primary Recommended Configuration

**Model Bundle:** `svm_wordchar_c1_hinge` + `temperature_scaling` + `neg_entropy` OOD Policy  
**Catalog Compatibility:** `catalog/tools_v2.json` (`v2.0.0`, 30 tools, 6 domains)  
**Dataset Compatibility:** `dataset-v1.3-draft` (`6,215` synthetic records, 5-way group-aware split `seed=42`)  
**Default Serving Runtime:** `native_sklearn` with dependency-aware OOD feature pruning (`prune_unused_ood_features=true`)  
**Status:** Frozen Phase 15 reference candidate (no post-test tuning)

---

## 1. Intended Use & Out-of-Scope Uses

**Intended use:** CPU-efficient, reproducible natural-language routing of enterprise requests to a fixed catalog of 30 tools, paired with independent probability calibration, conservative OOD/ambiguity abstention, deterministic schema-aware argument extraction, and policy-gated synthetic sandbox execution.

**Out-of-scope uses:**
- Direct execution of real-world financial, commerce, messaging, document, project, or customer-support mutations.
- Autonomous authorization based on classifier confidence or calibrated probabilities.
- Unseen-tool zero-shot routing (use the Phase 10 description-only retrieval/ranker path for dynamic catalog overlays).
- High-stakes production deployment without human-verified ground truth, external security review, and production identity/database infrastructure.

---

## 2. Model Architecture & Training Approach

| Component | Details |
| --- | --- |
| Feature Extraction | Sparse TF-IDF union (`word` n-grams 1–2 + `char_wb` n-grams 3–5), fitted strictly on `train` |
| Classifier | Scikit-learn Linear SVM (`C=1.0`, hinge loss, balanced class weights) trained on supported single-tool and missing-argument requests in `train` |
| Confidence Calibration | Single-parameter **temperature scaling** fitted strictly on the dedicated `calibration` split |
| OOD / Abstention Signal | Negative Shannon entropy (`neg_entropy`) of calibrated class probabilities; **skips MiniLM embedding generation at serving time** |
| Abstention Threshold | Fitted on the dedicated `policy` split targeting `max_far ≈ 0.10` |
| Argument Extraction | Deterministic schema-aware extractor (`deterministic_schema_v1`) with strict JSON Schema + `anyOf` + conflict validation |

**Why this candidate was kept over `lr_wordchar_c10_bal`:** On held-out `test` (`n=483`), `lr_wordchar_c10_bal` slightly edged `svm_wordchar_c1_hinge` in closed-set Macro F1 (`0.9045` vs `0.8935`), with overlapping 95% group-bootstrap CIs. Under the frozen Phase 15 protocol, post-test re-selection is forbidden. Additionally, `svm_wordchar_c1_hinge` achieved **100.0% Top-3 accuracy**, lower AURC (`0.0855` vs `0.0897`), and **`2.1×` higher supported coverage** (`43.1%` vs `20.7%`) at `0.0%` held-out `test` FAR.

---

## 3. Dataset Provenance & Evaluation Isolation

- **Primary dataset:** `dataset-v1.3-draft` (`6,215` records total; `test` = `635`: `483` supported, `152` non-supported). See [dataset_card_v1_3.md](dataset_card_v1_3.md).
- **Split protocol:** Template-family group-aware 5-way split (`train`, `dev`, `calibration`, `policy`, `test`) preventing paraphrase leakage across splits.
- **Provenance disclosure:** All `6,215` records in `dataset-v1.3-draft` and all `240` records in `ai_authored_challenge_v1` are **synthetic / AI-assisted with 0 human-verified records**. Human annotation remains an optional future enhancement.
- **Separate challenge benchmark:** `ai_authored_challenge_v1` (`n=240`: `158` supported, `82` non-supported) is reported strictly separately from `test`.

---

## 4. Measured Performance (Frozen Phase 15)

### Closed-Set Classification (`test` supported, `n=483`)
- **Accuracy:** `91.51%`
- **Macro F1:** `0.8935` (95% conditional group-bootstrap CI: `[0.8467, 1.0000]`)
- **Top-3 / Top-5 Accuracy:** `100.0%` / `100.0%`
- **MRR:** `0.9527`

### Probability Calibration (`test` supported, `n=483`)
- **NLL:** `2.1924 → 0.3444`
- **Brier Score:** `0.8016 → 0.1345`
- **ECE:** `0.7907 → 0.0486` (`16×` reduction)
- **MCE:** `0.8093 → 0.6970`

### OOD Detection & Selective Prediction (`test`, `n=635`)
- **AUROC:** `0.8921` | **FPR@95:** `0.5132` | **AURC:** `0.0855`
- **Selective Accuracy:** `100.0%` (`208/208` accepted supported requests)
- **Supported Coverage:** `43.1%` (`208/483`; overall coverage `32.8%`)
- **Non-supported FAR:** `0.0%` (`0/152` accepted — `64/64` unsupported, `37/37` ambiguous, `29/29` no-tool, `22/22` multi-intent rejected)
- **Missing-argument detection:** `52/58` recalled (`89.7%`), `0/58` routed to execution

### Separate AI-Authored Challenge Benchmark (`n=240`)
- **Supported Accuracy / Macro F1:** `93.67%` / `0.9353`
- **OOD AUROC:** `0.8340`
- **Supported Coverage / Selective Accuracy:** `58.86%` / `89.32%`
- **Non-supported FAR:** **`12.20%` (`10/82` accepted)** — demonstrates real-world near-OOD risk

### Runtime & Footprint (Local CPU)
- **Artifact size:** `model.joblib` = `3.77 MiB`; policy directory = `6.89 MiB`
- **Uninstrumented FastAPI warm proposal (Phase 14):** `5.27 ms` p50 / `6.39 ms` p95 (`+32.45 MiB` RSS, `207.85 req/s`)
- **Instrumented FastAPI warm proposal (Phase 17):** `6.30 ms` p50 / `7.86 ms` p95 (`+~1.0 ms` observability overhead)
- **MCP in-process proposal (Phase 18):** `3.34 ms` p50 / `3.57 ms` p95
- **Optimization gain (Phase 14):** `8.17×` faster and `-74.7%` RAM vs unpruned sparse path (`616/616` `dev` exact parity)

---

## 5. Known Failure Modes & Operational Limitations

1. **Synthetic data only:** Zero human-verified labels in training, calibration, policy, test, or challenge data.
2. **Conservative abstention:** At `0.0%` held-out `test` FAR, the policy abstains on `56.9%` of supported requests.
3. **Challenge-set false acceptance:** Accepted `10/82` (`12.2%`) harder non-supported challenge requests.
4. **No held-out argument-value F1:** Frozen `test` contains `0` non-null `expected_arguments` annotations; `dev` oracle extraction F1 is `0.8155`.
5. **Sensitivity to irrelevant context:** Prepending unrelated text reduced `dev` single-tool accuracy by `-8.0` percentage points (`0.7200 → 0.6400`).
6. **Model outputs are untrusted proposals:** Always enforce server-side schema validation, RBAC, tenant isolation, bound two-step confirmations, and idempotency keys downstream.
