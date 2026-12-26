# Phase 5.2 Classical Baselines Report (`dataset-v1.1-draft` + `catalog/tools_v2.json`)

> **Provisional / Unreviewed Draft Notice:** Every metric below was measured on **`dataset-v1.1-draft`** (`6,215` synthetic/AI-assisted records, `0` human-authored, `0` human-reviewed, `80` `needs_review`). All scores are **uncalibrated**. **`calibration` (`619`), `policy` (`640`), and `test` (`635`) remained completely sealed and untouched.** Do **not** directly compare raw F1 scores here against the preserved Phase 4 `pilot-v0.1` report ([docs/baseline_report_phase4.md](baseline_report_phase4.md)) — the dataset size, catalog contract, class imbalance, and template-aware CV protocol are all different.

---

## 1. Protocol, Hashes & Environment

- **Config:** [configs/baselines_v1_1.yaml](../configs/baselines_v1_1.yaml) → outputs in `artifacts/experiments_v1_1/` (historical `artifacts/experiments/` preserved untouched)
- **Catalog:** `toolselect-enterprise-ops` v`2.0.0` (`f71daf4031baf149875cd85dcacf2c3650ed1779d56666a523619a615e03ca7b`, `30` tools)
- **Dataset:** `dataset-v1.1-draft` (`4053b3dd339cb78442014055ef7d3be946725571545fda23342ca7484dd919f3`, `6,215` rows)
- **Split manifest:** `data/v1_1_draft/splits/dataset_v1_1_draft_5way_seed42.json` (`91a5f1dda75a90264088d4f31f45b8081a233c17d158c34667608e06cf65647d`)
- **Partitions:**
  - `train` supported pool: **`2,771`** rows (`41` `documents.archive_document` to `151` `commerce.search_orders`), `5`-fold **template-family-aware** group CV (`include_template_families=True`, `seed=42`, vectorizer fit strictly inside each training fold)
  - `train` non-supported diagnostic pool: `934` rows
  - Held-out `dev` supported evaluation: **`458`** rows (`11` `needs_review` included)
  - Held-out `dev` non-supported diagnostic: `158` rows (`ambiguous=37`, `multi_intent=26`, `no_tool=30`, `unsupported=65`)
  - **`calibration`, `policy`, `test`: SEALED (untouched)**
- **Handling of `needs_review`:** Primary suite includes all `36` `train` + `11` `dev` `needs_review` rows (explicitly tracked in `experiment.json` under `dataset.needs_review_handling`). See Section 4 for the exclusion ablation.
- **Hardware & environment:** CPU-only (no CUDA, single-process, `num_threads=6`; machine-specific hardware and OS build identifiers are omitted from the public report, which limits exact latency reproduction without the original CPU and memory configuration), Python `3.11.9`, `numpy 2.4.6`, `scipy 1.17.1`, `scikit-learn 1.9.1`, `joblib 1.6.0`, `threadpoolctl 3.8.0`, `psutil 6.1.1`. Base commit `36aaeda45237b42f27218ea81559b37e3487b1eb` (pre-sanitization commit hash; dirty during Phase 5.2 run). Total runtime for all 17 sequential models: `2m 17s`.

---

## 2. Full 17-Model Comparison (Sorted by `dev` Macro F1)

| Model | Family | OOF Macro F1 | OOF W-F1 | OOF Acc | OOF R@3 | OOF MRR | DEV Macro F1 | DEV Acc | DEV R@3 | CV Mean ± Std | Warn | Art (KB) | Warm p50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `svm_wordchar_c1_hinge` | `linear_svc` | **0.8672** | **0.8444** | **0.8445** | 0.9527 | **0.8991** | **0.9109** | **0.8974** | 0.9913 | 0.8576 ± 0.0403 | **1** | 3,862.7 | 1.674 |
| `lr_wordchar_c10_bal` | `logistic_regression` | 0.8501 | 0.8304 | 0.8304 | 0.9614 | 0.8956 | 0.9052 | 0.8908 | 0.9891 | 0.8416 ± 0.0419 | 0 | 7,256.4 | 1.528 |
| `lr_wordchar_c3` | `logistic_regression` | 0.8388 | 0.8213 | 0.8210 | 0.9599 | 0.8912 | 0.9014 | 0.8908 | 0.9935 | 0.8278 ± 0.0376 | 0 | 7,256.3 | 1.514 |
| `svm_wordchar_c1` | `linear_svc` | 0.8583 | 0.8378 | 0.8380 | 0.9509 | 0.8962 | 0.8982 | 0.8843 | 0.9935 | 0.8478 ± 0.0391 | 0 | 4,255.1 | 1.532 |
| `svm_char_c0.5` | `linear_svc` | 0.8352 | 0.8170 | 0.8178 | 0.9567 | 0.8873 | 0.8853 | 0.8734 | 0.9935 | 0.8257 ± 0.0368 | 0 | 2,193.7 | 0.763 |
| `svm_wordchar_c0.3` | `linear_svc` | 0.8461 | 0.8264 | 0.8271 | 0.9495 | 0.8909 | 0.8833 | 0.8646 | 0.9935 | 0.8352 ± 0.0395 | 0 | 4,846.8 | 1.499 |
| `lr_wordchar_c1` | `logistic_regression` | 0.8188 | 0.8050 | 0.8044 | 0.9560 | 0.8800 | 0.8612 | 0.8515 | 0.9891 | 0.8026 ± 0.0352 | 0 | 7,256.9 | 1.509 |
| `lr_char_c3` | `logistic_regression` | 0.8306 | 0.8163 | 0.8160 | **0.9700** | 0.8915 | 0.8584 | 0.8603 | **0.9978** | 0.8193 ± 0.0469 | 0 | 2,880.4 | 0.770 |
| `nb_tfidf_char_a0.1` | `multinomial_nb` | 0.7729 | 0.7575 | 0.7578 | 0.9401 | 0.8497 | 0.8161 | 0.8144 | 0.9629 | 0.7598 ± 0.0199 | 0 | 1,203.7 | 2.621 |
| `svm_word2_c1` | `linear_svc` | 0.7681 | 0.7473 | 0.7488 | 0.8910 | 0.8247 | 0.8039 | 0.7904 | 0.9345 | 0.7471 ± 0.0290 | 0 | 1,674.4 | 0.668 |
| `lr_word2_c3` | `logistic_regression` | 0.7430 | 0.7252 | 0.7243 | 0.8907 | 0.8127 | 0.7716 | 0.7620 | 0.9323 | 0.7159 ± 0.0184 | 0 | 2,322.9 | 0.663 |
| `lr_word1_c3` | `logistic_regression` | 0.7619 | 0.7447 | 0.7441 | 0.9105 | 0.8282 | 0.7455 | 0.7445 | 0.9629 | 0.7408 ± 0.0192 | 0 | 642.2 | 0.636 |
| `nb_tfidf_word2_a0.1` | `multinomial_nb` | 0.6522 | 0.6317 | 0.6315 | 0.8452 | 0.7427 | 0.7390 | 0.7380 | 0.8624 | 0.6310 ± 0.0310 | 0 | 422.7 | 1.884 |
| `nb_count_a0.2` | `multinomial_nb` | 0.6737 | 0.6458 | 0.6463 | 0.8304 | 0.7417 | 0.7314 | 0.7227 | 0.8624 | 0.6501 ± 0.0295 | 0 | 241.2 | 1.530 |
| `nb_count_a0.5` | `multinomial_nb` | 0.6320 | 0.6115 | 0.6135 | 0.8210 | 0.7198 | 0.7031 | 0.6943 | 0.8581 | 0.6108 ± 0.0235 | 0 | 239.3 | 1.340 |
| `nb_tfidf_word2_a0.5` | `multinomial_nb` | 0.5604 | 0.5667 | 0.5727 | 0.7892 | 0.6895 | 0.6741 | 0.6878 | 0.8362 | 0.5394 ± 0.0265 | 0 | 421.9 | 1.836 |
| `keyword_rules` | `keyword_rules` | 0.6148 | 0.6135 | 0.6092 | 0.7420 | 0.6706 | 0.6219 | 0.6135 | 0.7445 | 0.5953 ± 0.0488 | 0 | — | 0.652 |

**Selected runtime & memory details (process RSS includes Python + NumPy/SciPy/scikit-learn; `vocab=43,362` for word+char models):**
- `svm_wordchar_c1_hinge`: `cv_fit=8,158.0 ms`, `full_fit=2,207.1 ms`, `cold_load=98.7 ms`, `p95=2.64 ms`, `rss=187.54 MiB`, `peak_wset=572.93 MiB`. **Note:** 1 `ConvergenceWarning` (`Liblinear failed to converge` at `max_iter=3000`).
- `svm_wordchar_c1` (0 warnings): `cv_fit=3,623.9 ms`, `full_fit=792.6 ms`, `cold_load=101.5 ms`, `p95=2.05 ms`, `rss=189.37 MiB`, `peak_wset=572.93 MiB`.
- `lr_wordchar_c3` (0 warnings): `cv_fit=15,731.0 ms`, `full_fit=4,219.7 ms`, `cold_load=126.9 ms`, `p95=2.06 ms`, `rss=199.19 MiB`, `peak_wset=572.93 MiB`.
- `lr_char_c3` (0 warnings, `vocab=16,940`): `cv_fit=9,277.6 ms`, `full_fit=2,619.8 ms`, `cold_load=91.1 ms`, `p95=1.41 ms`, `rss=179.33 MiB`, `peak_wset=327.09 MiB`.
- `keyword_rules`: `rss=69.68 MiB`, `peak_wset=69.74 MiB`, `p95=0.89 ms`.

*(Full per-class precision/recall/F1, confusion matrices, fold metrics, and top features live in each `artifacts/experiments_v1_1/<exp>/experiment.json`.)*

---

## 3. Error Analysis, Slices & Imbalance Observations

- **Macro F1 > Weighted F1 (+0.020 to +0.023):** High-frequency search/read tools (`projects.search_tasks` `n=150`, `commerce.search_orders` `n=151`, `finance.search_invoices` `n=144`) are actually **harder** to disambiguate than rare high-risk tools (`finance.create_invoice` `n=52` F1 `0.990`, `commerce.cancel_order` `n=47` F1 `0.978`).
- **Worst 5 tools (`svm_wordchar_c1` OOF):** `projects.search_tasks` (`0.627`), `documents.create_document` (`0.714`), `commerce.search_orders` (`0.725`), `finance.get_invoice_details` (`0.749`), `finance.search_invoices` (`0.763`).
- **Top OOF confusions (`svm_wordchar_c1`):** `documents.search_documents → create_document` (`37`), `finance.get_payment_status → get_invoice_details` (`25`), `projects.search_tasks → create_task` (`24`), `projects.assign_task → update_task_status` (`21`), `commerce.get_order_status → search_orders` (`20`), `commerce.search_orders → projects.search_tasks` (`19`).
- **Top `dev` confusions (`svm_wordchar_c1`):** `commerce.get_order_status → search_orders` (`18`), `documents.search_documents → search_messages` (`9`), `documents.get_document → summarize_document` (`6`).
- **OOF slices (`keyword` / `nb_char` / `lr_wc_c3` / `svm_wc_c1` Acc):**
  - `single_tool` (`n=2,329`): `0.593` / `0.769` / `0.808` / `0.822`
  - `missing_arguments` (`n=442`): `0.692` / `0.697` / `0.891` / `0.921`
  - `hard_negative` (`n=793`): `0.594` / `0.725` / `0.716` / `0.747`
  - `noisy` (`n=165`): `0.588` / `0.848` / `0.915` / `0.933`
  - `standard` (`n=1,744`): `0.612` / `0.757` / `0.853` / `0.864`
  - `adversarial` (`n=64`): `0.734` / `0.938` / `1.000` / `1.000` — **Caveat:** `1.000` reflects repetitive synthetic prompt-injection phrasing, NOT genuine adversarial robustness!

---

## 4. `needs_review` Exclusion Ablation (In-Memory, `train` 36 Rows Removed)

| Model | Setting | `n_train` | OOF Macro F1 | DEV Macro F1 | DEV Acc | DEV R@3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `lr_wordchar_c3` | Include `needs_review` | 2,771 | **0.8388** | **0.9014** | **0.8908** | **0.9935** |
| `lr_wordchar_c3` | Exclude 36 `needs_review` | 2,735 | 0.8239 | 0.8979 | 0.8886 | 0.9913 |
| `svm_wordchar_c1` | Include `needs_review` | 2,771 | **0.8583** | **0.8982** | **0.8843** | 0.9935 |
| `svm_wordchar_c1` | Exclude 36 `needs_review` | 2,735 | 0.8412 | 0.8946 | 0.8821 | 0.9935 |

Dropping the 36 flagged rows slightly **hurt** both OOF and `dev` Macro F1 — resolving them via genuine human adjudication is preferable to blindly deleting hard/ambiguous families.

---

## 5. Diagnostic: Non-Supported Requests on `dev` (`n=158`, NOT OOD Detection)

| Model | `ambiguous` (`n=37`) forced / max | `multi_intent` (`n=26`) forced / max | `no_tool` (`n=30`) forced / max | `unsupported` (`n=65`) forced / max |
| --- | --- | --- | --- | --- |
| `keyword_rules` | 34/37 (`no_match=3`) / `3.75` | 25/26 (`no_match=1`) / `6.90` | 20/30 (`no_match=10`) / `1.30` | 40/65 (`no_match=25`) / `3.75` |
| `nb_tfidf_char_a0.1` | 37/37 / `0.999` | 26/26 / `1.000` | 30/30 / `0.995` | 65/65 / `1.000` |
| `lr_wordchar_c3` | 37/37 / `0.858` | 26/26 / `0.924` | 30/30 / `0.614` | 65/65 / `0.871` |
| `svm_wordchar_c1` | 37/37 / `0.815` | 26/26 / `1.254` | 30/30 / `0.224` | 65/65 / `0.832` |

Every closed-set ML classifier forced **100%** of non-supported requests onto a supported tool with high raw scores (Naive Bayes reached `0.9999` on `unsupported`). Formal calibration (Phase 8) and OOD/ambiguity abstention (Phase 9) remain mandatory.

---

## 6. Recommended Classical Reference Baselines for Phase 6+

1. **`svm_wordchar_c1`** (squared hinge, `0` warnings, OOF F1 `0.8583`, DEV F1 `0.8982`, 4× faster fit than LR).
2. **`lr_wordchar_c3`** (`0` warnings, OOF F1 `0.8388`, DEV F1 `0.9014`, DEV R@3 `0.9935`, probabilistic score head).
3. **`lr_char_c3`** (highest OOF R@3 `0.9700`, DEV R@3 `0.9978`, 2× faster inference `0.770 ms` p50, 60% smaller artifact).
4. **`keyword_rules`** (zero-ML floor, DEV F1 `0.6219`).
