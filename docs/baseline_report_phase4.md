# Phase 4 Classical Baselines Evaluation Report (`pilot-v0.1`)

> **Provisional results notice:** Every metric below was measured on the **100% synthetic, unreviewed, AI-assisted pilot dataset (`pilot-v0.1`, `review_status = "unreviewed"`)**. All scores are **uncalibrated**. These numbers are **exploratory baselines**, NOT production accuracy, safety, OOD detection, or calibration claims. The 135-record `pilot_test` partition remained **sealed and untouched** throughout Phase 4.  
> **Phase 5.2 Audit Reconciliation Note (historical record preserved):** (1) The `48 near matches` figure (`train=27, dev=11, pilot_test=10`) cited below came from a pre-Phase-5 untracked script before `audit_catalog_overlap()` existed in `src/toolselect/dedup.py`; under the canonical tracked `audit_catalog_overlap(ngram_size=4, char_threshold=0.50, token_threshold=0.60)`, `pilot-v0.1` vs `catalog/tools_v1.json` reproduces **`19 exact`** (`train=15, dev=2, pilot_test=2`) and **`40 near`** (`train=23, dev=9, pilot_test=8`). (2) `pilot_v0_1_seed42.json` passes legacy basic `verify_split_manifest()` (group/id/exact/norm text), while strict `--strict` / `check_contrastive_isolation=True` flags the 2 known historical contrastive-group crossings (`contrast_email_01`, `contrast_inv_acme_02`). All measured Phase 4 metrics below remain untouched and are tied exclusively to `pilot-v0.1` + `catalog/tools_v1.json`.

---

## 1. Research Question & Scope

**Primary question:** Can lightweight classical NLP models learn to distinguish the 30 known ToolSelect intents from natural-language requests, and how do they compare with a deterministic keyword baseline on CPU?

**Problems separated:**
- **Evaluated in Phase 4:** (1) closed-set 30-tool classification, (2) top-K tool ranking (`R@1`, `R@3`, `R@5`, `MRR`).
- **Explicitly deferred (NOT solved here):** routing-decision classification, OOD/ambiguity detection (Phases 8–9), structured argument extraction (Phase 11), authorization/confirmation/execution (Phase 12).

Only **supported** intents with an unambiguous `target_tool` (`single_tool` = 425, `missing_arguments` = 85; total **510** rows in `train+dev`, exactly **17 per tool**) entered supervised training and CV evaluation. `missing_arguments` rows are also scored as a separate slice. Non-supported rows (`ambiguous` = 68, `multi_intent` = 51, `no_tool` = 51, `unsupported` = 85; total 255 in `train+dev`) were **never** forced into the 30 training classes; they were used solely for a clearly separated diagnostic check of closed-set forced-prediction behavior.

---

## 2. Phase 3 Dataset Audit Findings (Pre-Training)

Before training, `pilot-v0.1` (`SHA-256: 062a39910b86e108625d377f6932d440d0bcebdf7d5613cc785c2c81af116b07`) was independently audited:

1. **Validation & integrity:** 900/900 records pass schema and catalog validation (`catalog/tools_v1.json`, `SHA-256: 9e210a32100c99f61d9b2b45ffc762f5abe1bb2ba65d74f73cd9cab2611205ae`). Split manifest `pilot_v0_1_seed42.json` (`SHA-256: 0dcc880b37d1ac4861be967c39725edff3108596d276df30f820891e722b1b4f`) passes zero `example_id`, `group_id`, exact-text, and normalized-text leakage checks.
2. **All 900 examples are unreviewed:** `review_status = "unreviewed"` for 900/900 rows (`ai_assisted_draft`: 831, `paraphrased_from_seed`: 69).
3. **Catalog usage example overlap (NEW finding):** Comparing `pilot_v0_1.jsonl` against all 177 `positive_examples` / `negative_examples` in `catalog/tools_v1.json` surfaced **19 exact normalized matches** (`train`: 15, `dev`: 2, `pilot_test`: 2 — specifically `ex_000283` and `ex_000401`) and **48 near matches** (`char4 >= 0.50` or `token >= 0.60`: `train`: 27, `dev`: 11, `pilot_test`: 10). Model 0's keyword rules were authored from general domain/action semantics without copying catalog usage examples.
4. **Near-duplicate threshold sensitivity (`src/toolselect/dedup.py`):**
   - `0.78` (default): 175 pairs scored, 0 flagged.
   - `0.70`: 289 pairs scored, 1 `intentional_contrastive_pair` (`ex_000101` vs `ex_000161`, `draft_email` vs `send_email`, `char4=0.712`).
   - `0.60`: 610 pairs scored, +1 minimal pair (`ex_000441` in `train` vs `ex_000457` in `pilot_test`, `single_tool` vs `missing_arguments` on `projects.get_sprint_summary`, `char4=0.644`).
   - `0.50`: 1,457 pairs scored, 4 `same_grp`, 1 contrastive, 3 cross-group differing-label minimal pairs (`ex_000201`/`ex_000218`, `ex_000441`/`ex_000457`, `ex_000597`/`ex_000761`).
5. **Group structure & synthetic artifacts:** 831 unique groups across 900 rows (762 singletons, 69 pairs). Repeated synthetic identifiers (`TKT-4091`: 16×, `ORD-4821`: 15×, `INV-2026-014`: 14×, `TSK-204`: 10×, `DOC-104`: 7×) and repeated emails (`alice@example.com`: 14×) reflect single-generator drafting.
6. **Reproducibility from clean checkout:** `data/pilot/pilot_v0_1.jsonl`, its hash, and split manifest are tracked and reproducible from a clean checkout. The original AI-assisted authoring scratch scripts are **not** tracked in Git, so re-generating the raw draft text from scratch is not reproducible from the repository alone.
7. **Owner review queue:** Generated `data/pilot/review_sample_seed42.json` (100 prioritized records covering all 19 exact catalog overlaps, contrastive pairs, adversarial, challenge, near-OOD, ambiguous, hard negatives, missing args, multi-intent, no-tool, and random single-tool rows). All entries remain `pending` / `unreviewed`.
8. **No mutation to `pilot-v0.1`:** Original dataset, hash, and split manifest were preserved unchanged.

---

## 3. Experimental Protocol & Hardware

- **Splits & CV:** `train` (630) + `dev` (135) filtered to supported intents → **510** records (17/tool). **5-fold deterministic group-aware CV** (`greedy_stratified_group_kfold_v1`, `seed = 42`, fold sizes `[102, 102, 102, 102, 102]`, `0` missing tool slots in any train or validation fold, `min_val_per_tool = 3`, `min_trn_per_tool = 13`). **`pilot_test` (135 records) was sealed and never touched.**
- **Leakage controls:** Vectorizers live inside scikit-learn `Pipeline`s fit strictly on each training fold. `extract_model_inputs(record)` exposes only `text` and `context`.
- **Execution config:** `configs/baselines_v1.yaml`, sequential single-process runs, `num_threads = 6` via `threadpoolctl`.
- **Machine & environment:**
  - Platform: CPU-only (no CUDA), single-process; machine-specific hardware and OS build identifiers are omitted from the public report (exact latency reproduction is limited without the original CPU and memory configuration)
  - Python `3.11.9`, `numpy 2.4.6`, `scipy 1.17.1`, `scikit-learn 1.9.1`, `joblib 1.6.0`, `threadpoolctl 3.8.0`, `psutil 6.1.1`
  - Git base commit: `e1a224bca9821a82cf65bafbb88d57cf28cf900f` (pre-sanitization commit hash; branch `main`, dirty during Phase 4 implementation run)
- **Dependency footprint:** Base CLI `.venv` = `46.00 MiB`; with optional `--extra classical` = `220.95 MiB`. No PyTorch, Transformers, Sentence Transformers, ONNX, or GPU packages installed.

---

## 4. Full Model Comparison Table (5-Fold Group CV, `n = 510` OOF)

All 17 attempted configurations completed with **0 convergence warnings**.

| Model | Family | Score Kind (uncalibrated) | OOF Macro F1 | CV F1 Mean ± Std | OOF Acc | R@3 | MRR | Warm p50 (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lr_wordchar_c10_bal` | `logistic_regression` | `probability_uncalibrated` | **0.7653** | 0.7472 ± 0.0296 | **0.7686** | 0.9490 | **0.8547** | 1.917 |
| `lr_wordchar_c3` | `logistic_regression` | `probability_uncalibrated` | 0.7566 | 0.7390 ± 0.0244 | 0.7608 | 0.9510 | 0.8509 | 1.516 |
| `svm_wordchar_c1` | `linear_svc` | `decision_function` | 0.7506 | 0.7346 ± 0.0366 | 0.7549 | 0.9373 | 0.8425 | 1.476 |
| `svm_wordchar_c1_hinge` | `linear_svc` | `decision_function` | 0.7493 | 0.7338 ± 0.0416 | 0.7529 | 0.9275 | 0.8405 | 1.497 |
| `svm_wordchar_c0.3` | `linear_svc` | `decision_function` | 0.7485 | 0.7315 ± 0.0298 | 0.7549 | 0.9373 | 0.8426 | 2.232 |
| `lr_char_c3` | `logistic_regression` | `probability_uncalibrated` | 0.7463 | 0.7308 ± 0.0407 | 0.7510 | **0.9588** | 0.8504 | 0.742 |
| `lr_wordchar_c1` | `logistic_regression` | `probability_uncalibrated` | 0.7418 | 0.7265 ± 0.0202 | 0.7490 | 0.9529 | 0.8441 | 1.503 |
| `svm_char_c0.5` | `linear_svc` | `decision_function` | 0.7347 | 0.7195 ± 0.0429 | 0.7431 | 0.9471 | 0.8395 | 0.725 |
| `nb_tfidf_char_a0.1` | `multinomial_nb` | `probability_uncalibrated` | 0.6982 | 0.6834 ± 0.0244 | 0.7098 | 0.9118 | 0.8120 | 1.648 |
| `svm_word2_c1` | `linear_svc` | `decision_function` | 0.6774 | 0.6612 ± 0.0133 | 0.6824 | 0.8745 | 0.7811 | 0.693 |
| `lr_word2_c3` | `logistic_regression` | `probability_uncalibrated` | 0.6737 | 0.6564 ± 0.0200 | 0.6765 | 0.8706 | 0.7784 | 0.664 |
| `lr_word1_c3` | `logistic_regression` | `probability_uncalibrated` | 0.6663 | 0.6481 ± 0.0376 | 0.6686 | 0.8706 | 0.7749 | 0.664 |
| `keyword_rules` | `keyword_rules` | `keyword_heuristic` | 0.6560 | 0.6411 ± 0.0598 | 0.6549 | 0.8098 | 0.7282 | **0.549** |
| `nb_tfidf_word2_a0.5` | `multinomial_nb` | `probability_uncalibrated` | 0.6343 | 0.6222 ± 0.0032 | 0.6392 | 0.8667 | 0.7522 | 1.202 |
| `nb_count_a0.5` | `multinomial_nb` | `probability_uncalibrated` | 0.5995 | 0.5860 ± 0.0194 | 0.6078 | 0.8000 | 0.7144 | 0.796 |
| `nb_tfidf_word2_a0.1` | `multinomial_nb` | `probability_uncalibrated` | 0.5965 | 0.5841 ± 0.0290 | 0.6020 | 0.8471 | 0.7301 | 1.226 |
| `nb_count_a0.2` | `multinomial_nb` | `probability_uncalibrated` | 0.5738 | 0.5590 ± 0.0116 | 0.5784 | 0.8098 | 0.7002 | 0.813 |

**Key findings:**
- **Character n-grams drove the largest gain** across every ML family (+0.064 to +0.083 Macro F1 over word bigrams alone) because morphological stems, abbreviations (`cncl`, `smmz`, `tkt`), and ID prefixes (`ORD-`, `INV-`, `TKT-`, `DOC-`, `SKU-`, `PAY-`) generalize sharply when each tool only has ~13–14 training rows per fold.
- **Top LR vs top SVM difference is within fold variance:** `lr_wordchar_c10_bal` (`0.7653`, CV std `0.0296`) vs `lr_wordchar_c3` (`0.7566`) vs `svm_wordchar_c1` (`0.7506`, CV std `0.0366`). Notice also that because all 30 tools have identical support (17 rows), `class_weight="balanced"` has no reweighting effect here.
- **TF-IDF beat Count for Naive Bayes** at α=0.5 (`0.6343` vs `0.5995`), and lower smoothing (`α=0.1`) helped character n-grams (`0.6982`).
- **`keyword_rules` had 28 `no_match` errors** on supported rows (`finance.create_invoice` and `support.create_ticket` recall = `0.18` at precision `1.00`), dragging its F1 down to `0.6560` with high fold variance (`±0.0598`). *(Note: an automated unit test caught an initial regex bug where `r"\bwh[-_ ]?[a-z0-9-]{1,}"` falsely matched English `"what"`; tightening `entity_patterns` to require word boundaries and separators/digits jumped `no_tool` abstentions from `22/51` → `36/51` and `unsupported` abstentions from `36/85` → `42/85`.)*

### Fold-Level Variability (Top Model per Family)

| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean ± Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `keyword_rules` | 0.5561 | 0.7246 | 0.6355 | 0.6389 | 0.6504 | 0.6411 ± 0.0598 |
| `nb_tfidf_char_a0.1` | 0.6925 | 0.7202 | 0.6729 | 0.6556 | 0.6760 | 0.6834 ± 0.0244 |
| `lr_wordchar_c10_bal` | 0.7019 | 0.7753 | 0.7412 | 0.7722 | 0.7451 | 0.7472 ± 0.0296 |
| `svm_wordchar_c1` | 0.6788 | 0.7698 | 0.7234 | 0.7371 | 0.7640 | 0.7346 ± 0.0366 |

---

## 5. Slice Breakdown & Confusion Analysis

| Slice (`n` in OOF) | `keyword_rules` Acc | `nb_tfidf_char_a0.1` Acc | `lr_wordchar_c10_bal` Acc | `lr_char_c3` Acc | `svm_wordchar_c1` Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| `single_tool` (`425`) | 0.638 | 0.689 | 0.760 | 0.741 | 0.746 |
| `missing_arguments` (`85`) | 0.741 | 0.812 | 0.812 | 0.800 | 0.800 |
| `standard` (`321`) | 0.698 | 0.745 | 0.801 | 0.776 | 0.791 |
| `hard_negative` (`136`) | 0.581 | 0.603 | 0.706 | 0.676 | 0.669 |
| `noisy` (`44`) | 0.523 | 0.750 | 0.705 | **0.773** | 0.727 |
| `direct` (`133`) | 0.729 | — | 0.820 | — | 0.797 |
| `indirect` (`85`) | 0.612 | — | 0.765 | — | 0.765 |
| `negation` (`83`) | 0.494 | — | 0.614 | — | 0.578 |
| `abbreviation` (`24`) | 0.458 | — | 0.625 | — | 0.667 |

*(Small slices like `adversarial` (`n=5`), `challenge` (`n=4`), and `contrastive_pair` (`n=3`) are intentionally excluded from headline comparisons to avoid overinterpreting tiny sample sizes.)*

**Why Macro F1 hides individual tool failures (`lr_wordchar_c10_bal`):**
- **Strongest 5 tools:** `finance.flag_billing_dispute` (`0.970`), `finance.create_invoice` (`0.944`), `documents.archive_document` (`0.919`), `communication.schedule_notification` (`0.909`), `projects.get_sprint_summary` (`0.889`).
- **Weakest 5 tools:** `commerce.get_order_status` (`0.485`), `communication.send_email` (`0.500`), `communication.draft_email` (`0.541`), `projects.search_tasks` (`0.571`), `communication.send_internal_message` (`0.593`).

**Dominant confusions (`lr_wordchar_c10_bal`):**
- `communication.send_email -> communication.draft_email` (8) & `draft_email -> send_email` (7): **15 errors on one boundary!** Top learned coefficients in `lr_word2_c3` explain why: both classes load heavily on shared nouns/placeholders (`subject`, `example`, `email`, `body`) which overwhelm single action cues and negated clauses (`don't send`).
- `commerce.get_order_status -> commerce.cancel_order` (4) & `cancel_order -> get_order_status` (3).
- `documents.create_document -> support.add_ticket_note` (3), `documents.summarize_document -> documents.get_document` (3), `projects.assign_task -> projects.update_task_status` (3), `projects.search_tasks -> projects.assign_task` (3).

---

## 6. Diagnostic: Non-Supported Requests (NOT OOD Detection)

A closed-set classifier has **no abstention class**. Running the `train+dev` full-fit models on the 255 non-supported `train+dev` examples confirms this clearly:

- **`lr_wordchar_c10_bal`:** Forced **100%** of `ambiguous` (`68/68`, mean `0.209`, max `0.665`), `multi_intent` (`51/51`, mean `0.459`, max **`0.910`**), `no_tool` (`51/51`, mean `0.172`, max `0.570`), and `unsupported` (`85/85`, mean `0.208`, max **`0.878`**) onto a supported tool!
- **`svm_wordchar_c1`:** Forced 100% onto a supported tool (mean decision margins on `ambiguous`/`no_tool`/`unsupported` were negative: `-0.374`, `-0.460`, `-0.396`, while max hit `0.790` on `unsupported` and `0.792` on `multi_intent`).
- **`keyword_rules`:** Returned `no_match` on `42/85` unsupported, `36/51` no_tool, `19/68` ambiguous, and `1/51` multi_intent—still forcing `43/85` unsupported rows onto a tool!
- **Concrete near-OOD failure:** `"Permanently wipe document DOC-104 from all backups."`
  - `nb_char`: `documents.archive_document = 0.8455` (severely overconfident under feature independence)
  - `lr_wordchar_c3`: `documents.archive_document = 0.2841`
  - `svm_wordchar_c1`: `documents.archive_document = -0.0242` (negative margin)
  - `keyword_rules`: tie at `1.0500` between `archive_document` and `summarize_document` (broken alphabetically).

---

## 7. CPU Performance, Artifact Sizes & Process Memory

Measured with `warmup_runs = 20`, `measure_repeats = 5` (150 end-to-end single-query calls across 30 fixed queries, `num_threads = 6`, single process). Process RSS/peak_wset (`psutil.Process().memory_info()`) includes the Python interpreter and imported NumPy/SciPy/scikit-learn libraries—it is **not** equal to serialized artifact size.

| Model | Vocab | Parameters | 5-Fold Fit (ms) | Artifact (KB) | Cold Load (ms) | Warm p50 (ms) | Warm p95 (ms) | QPS | RSS After (MiB) | Peak WSet (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `keyword_rules` | 0 | 0 | 0.0 | — | — | 0.549 | 0.746 | 1,776 | 40.91 | 40.96 |
| `nb_tfidf_char_a0.1` | 8,413 | 252,420 | 216.0 | 467.2 | 21.7 | 1.648 | 2.920 | 540 | 143.86 | 149.61 |
| `lr_char_c3` | 8,413 | 252,420 | 1,787.4 | 1,381.0 | 22.9 | 0.742 | 1.045 | 1,283 | 141.08 | 212.41 |
| `lr_wordchar_c3` | 22,245 | 667,380 | 3,877.6 | 3,374.1 | 54.1 | 1.516 | 1.972 | 635 | 151.54 | 340.84 |
| `lr_wordchar_c10_bal` | 22,245 | 667,380 | 4,770.7 | 3,375.0 | 82.9 | 1.917 | 2.502 | 519 | 153.20 | 341.22 |
| `svm_wordchar_c1` | 22,245 | 667,380 | 623.8 | 2,632.1 | 55.2 | 1.476 | 1.757 | 652 | 152.84 | 341.22 |

Every classical model runs well under **2–3 ms p95** and fits in **~141–153 MiB RSS** (~212–341 MiB peak working set during training/benchmarking).

---

## 8. Limitations, Threats to Validity & Candidate Models

1. **Synthetic unreviewed pilot:** 100% AI-assisted drafts (`review_status = "unreviewed"`), balanced 17/tool, single-turn only, no inter-annotator agreement. Real enterprise traffic will be noisier, imbalanced, and harder.
2. **Catalog-example overlap:** 19 exact + 48 near overlaps with `catalog/tools_v1.json` usage examples (noted honestly; not relied on by Model 0).
3. **Small sample size:** 17 training+dev examples per tool means wide fold variance (±0.024–0.043 F1). Do **not** over-interpret differences < ~0.015 Macro F1.
4. **Lexical ceiling on negation & paraphrase:** Bag-of-n-grams struggles with `draft_email` vs `send_email` (`F1 ≈ 0.50–0.54`) and negated commands (`0.614` acc). This directly motivates Phase 6/7 semantic embeddings!
5. **Security warning on serialization:** `model.joblib` uses pickle under the hood—never load untrusted artifacts.

**Recommended classical baseline candidates to carry forward into Phase 7 comparisons:**
- **`lr_wordchar_c3`** (OOF F1 `0.7566`, CV `±0.0244`, R@3 `0.9510`, p50 `1.516 ms` — simpler/better-regularized than `C=10` and within noise of `lr_wordchar_c10_bal`)
- **`lr_char_c3`** (OOF F1 `0.7463`, highest R@3 **`0.9588`**, best noisy slice **`0.773`**, 2× faster at `0.742 ms` p50, 41% smaller artifact)
- **`svm_wordchar_c1`** (fast margin baseline, 6× faster to fit than LR at `623.8 ms`)
- **`keyword_rules`** (zero-ML floor for sanity checks)
