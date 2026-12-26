# Phase 7 Report — Dense-Feature Classifiers & CPU-Only PyTorch Neural Networks

**Dataset:** `dataset-v1.3-draft` (frozen provisional, hash `708fb7509088ea619b79a49ba241416de02a801a6932023c3ca003ef41d82f1a`)  
**Catalog:** `catalog/tools_v2.json` (30 supported tools)  
**Encoder:** Frozen `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (384-dim L2-normalized `float32`, ONNX Runtime CPU)  
**CV protocol:** 5-fold template-aware group cross-validation (`seed=42`, identical fold assignments across all 48 models)  
**Sealed splits (untouched):** `calibration`, `policy`, `test`, and the 240-record AI-authored synthetic challenge set  

> **Disclosure:** `dataset-v1.3-draft` contains zero human-authored or human-verified records. All results below are provisional engineering evaluations on a frozen synthetic dataset and must not be interpreted as human-benchmark accuracy.

## 1. Task & Input Alignment

- Closed-set 30-class tool classification from a frozen 384-dimensional MiniLM embedding (no artificial 31st class in Phase 7).
- **Training pool (`train`):** `3,705` total cached vectors → `2,760` supported (`single_tool=2,303`, `missing_arguments=457`), `945` non-supported.
- **Development pool (`dev`):** `616` total cached vectors → `455` supported (`single_tool=392`, `missing_arguments=63`), `161` non-supported (diagnostic only).
- **Class imbalance:** `train` tool support ranges from `36` (`support.escalate_ticket`) to `151` (`commerce.search_orders`, ~4.2× ratio). `dev` includes a very rare class: `projects.get_sprint_summary` has only `2` examples.

## 2. Model Implementations & Exact Parameter Counts

- **Dense classical baselines (`src/toolselect/dense.py`):** 13 models spanning Logistic Regression (`C` ∈ `{1, 5, 10, 10 balanced, 25}`), LinearSVC (`C` ∈ `{0.5, 1, 3, 1 balanced, 1 hinge}`), Nearest Centroid, and cosine-distance KNN (`k` ∈ `{5, 11}`).
- **CPU-only PyTorch neural networks (`src/toolselect/neural.py`, optional `neural` extra: `torch==2.16.0+cpu`):** 6 architectures × 3 seeds (`42, 101, 202`) = 18 runs. Every neural model uses group-safe inner validation drawn strictly from each fold's training records for early stopping (never touching outer CV validation or `dev`), logs exact weight update L2 norm (`||w_final - w_init||_2`), and saves `state_dict` separately for safe `weights_only=True` loading.

| Architecture | Structure | Exact Trainable Params |
| --- | --- | ---: |
| `pt_linear` (Model A) | `384 → 30` | `11,550` |
| `pt_mlp64` / `pt_mlp64_sqrtbal` (Model B) | `384 → 64 (ReLU, dropout 0.2) → 30` | `26,590` |
| `pt_mlp128` (Model C) | `384 → 128 (ReLU, dropout 0.25) → 30` | `53,150` |
| `pt_mlp128_adamw_ln` | `384 → 128 (LayerNorm, GELU, dropout 0.25) → 30` | `53,406` |
| `pt_mlp128_64` (Model D) | `384 → 128 → 64 → 30` (2-layer depth ablation) | `59,486` |

## 3. Comparative Results (48 Models Total)

### Top Models Overall (sorted by Development Macro F1)

| Model | Suite | OOF Macro F1 | Dev Macro F1 | Dev Acc | Dev MRR | R@3 | R@5 | Params |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `svm_wordchar_c1_hinge` | `classical_tfidf_v1_3` | **0.8589** | **0.9016** | **0.8923** | **0.9430** | 0.9912 | 0.9978 | — |
| `lr_wordchar_c10_bal` | `classical_tfidf_v1_3` | 0.8540 | 0.8970 | 0.8879 | 0.9345 | 0.9890 | **1.0000** | — |
| `lr_wordchar_c3` | `classical_tfidf_v1_3` | 0.8426 | 0.8963 | 0.8901 | 0.9418 | 0.9934 | **1.0000** | — |
| `svm_wordchar_c1` | `classical_tfidf_v1_3` | 0.8527 | 0.8931 | 0.8835 | 0.9396 | 0.9934 | 0.9978 | — |
| `svm_char_c0.5` | `classical_tfidf_v1_3` | 0.8345 | 0.8840 | 0.8703 | 0.9297 | 0.9934 | 0.9978 | — |
| `pt_mlp128__seed202` | `pytorch_neural` | 0.8037 | 0.8814 | 0.8747 | 0.9277 | 0.9824 | 0.9934 | 53,150 |
| `pt_mlp128__seed42` | `pytorch_neural` | 0.8204 | 0.8688 | 0.8725 | 0.9261 | 0.9824 | 0.9934 | 53,150 |
| `pt_mlp64_sqrtbal__seed202` | `pytorch_neural` | 0.8049 | 0.8642 | 0.8659 | 0.9246 | 0.9868 | 0.9956 | 26,590 |
| `pt_mlp64__seed202` | `pytorch_neural` | 0.8109 | 0.8629 | 0.8593 | 0.9190 | 0.9802 | 0.9956 | 26,590 |
| `dense_lr_c10_bal` | `dense_classical` | 0.8237 | 0.8322 | 0.8396 | 0.9016 | — | — | 11,550 |
| `dense_lr_c25` | `dense_classical` | 0.8306 | 0.8297 | 0.8440 | 0.9065 | — | — | 11,550 |
| `dense_svm_c3` | `dense_classical` | 0.8337 | 0.8174 | 0.8264 | 0.8758 | — | — | 11,550 |
| `dense_centroid` | `dense_classical` | 0.7565 | 0.7308 | 0.7319 | 0.8384 | — | — | 11,520 |
| `dense_knn_k11_cos_dist` | `dense_classical` | 0.6945 | 0.7116 | 0.7187 | 0.8000 | — | — | 0 |
| `keyword_rules` | `classical_tfidf_v1_3` | 0.6124 | 0.6156 | 0.6110 | — | — | — | — |

### Neural Multi-Seed Variability (3 seeds: `42, 101, 202`)

| Architecture | Params | OOF Macro F1 (mean ± std) | Dev Macro F1 (mean ± std) | Dev Range (min–max) | Dev Acc (mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pt_mlp128` | 53,150 | 0.8128 ± 0.0084 | 0.8562 ± 0.0333 | 0.8185–0.8814 | 0.8579 |
| `pt_mlp64` | 26,590 | 0.8090 ± 0.0045 | 0.8427 ± 0.0194 | 0.8241–0.8629 | 0.8484 |
| `pt_mlp64_sqrtbal` | 26,590 | 0.8046 ± 0.0037 | 0.8361 ± 0.0268 | 0.8109–0.8642 | 0.8410 |
| `pt_mlp128_adamw_ln` | 53,406 | **0.8211 ± 0.0043** | 0.8249 ± 0.0042 | 0.8202–0.8284 | 0.8264 |
| `pt_mlp128_64` | 59,486 | 0.7499 ± 0.0132 | 0.8240 ± 0.0117 | 0.8127–0.8360 | 0.8352 |
| `pt_linear` | 11,550 | 0.8082 ± 0.0073 | 0.8188 ± 0.0143 | 0.8090–0.8352 | 0.8249 |

Key empirical findings:
1. **TF-IDF still leads:** Sparse word+char n-grams (`svm_wordchar_c1_hinge`, Dev F1 `0.9016`, OOF F1 `0.8589`) outperform every frozen-MiniLM model.
2. **Non-linear head helps dense embeddings:** `pt_mlp128` outperforms linear dense classifiers (`dense_lr_c10_bal`: `0.8322`, `pt_linear`: `0.8188 ± 0.0143`), showing useful non-linear structure exists in MiniLM vectors.
3. **Seed variance is substantial:** `pt_mlp128` varies by `6.3` F1 points across 3 seeds (`0.8185–0.8814`), whereas `pt_mlp128_adamw_ln` is remarkably stable (`±0.0042` dev std, highest neural OOF mean `0.8211`).
4. **Deeper MLP overfits:** `pt_mlp128_64` (2 hidden layers) drops sharply on 5-fold OOF (`0.7499`), confirming a single hidden layer is better matched to 2,760 training rows.

## 4. Failure Analysis & Non-Supported Diagnostics

For `pt_mlp128__seed202` (`57` errors on `455` supported `dev` rows):
- **Single dominant confusion pair (`25/57 = 44%` of errors):** `commerce.search_orders` ↔ `commerce.get_order_status` (`15` + `10`).
- **Secondary action-verb confusions:** `communication.send_email` → `communication.draft_email` (`4`), `commerce.cancel_order` → `commerce.request_refund` (`3`), `communication.send_internal_message` → `support.add_ticket_note` (`3`).
- **By label type:** `53` `single_tool` errors, `4` `missing_arguments` errors.
- **By difficulty:** `24` `noisy`, `23` `standard`, `10` `hard_negative`.
- **Non-supported `dev` diagnostic (161 rows; NO OOD/abstention yet):** All closed-set classifiers force **100%** of non-supported requests onto a supported tool. Raw top-1 logit means on `pt_mlp128__seed202`: `no_tool=1.11`, `unsupported=1.69`, `multi_intent=4.27`, `ambiguous=7.52` — clear signal motivating Phase 8 calibration and Phase 9 abstention.

## 5. CPU Inference & Resource Benchmarks

| Model | Artifact Size | Cached Single Mean (p95) | Live E2E Mean (p95) | Encoder / Clf Split | Peak Process WSet |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dense_lr_c10_bal` | `48.5 KB` | `0.296 ms` (`0.456 ms`) | `4.770 ms` (`5.824 ms`) | `4.142 ms` / `0.628 ms` | `289.0 MiB` |
| `pt_mlp128__seed202` | `224.8 KB` | `0.153 ms` (`0.223 ms`) | `4.512 ms` (`5.594 ms`) | `4.076 ms` / `0.436 ms` | `374.5 MiB` |

ONNX MiniLM encoding accounts for ~90% of end-to-end CPU latency (~4.1 ms). PyTorch adds ~85 MiB process RSS overhead over scikit-learn; both models remain tiny on disk.

## 6. Score Semantics & Recommended Phase 8 Calibration Candidates

Score types are explicitly distinguished across model families and must **not** be compared as probabilities before Phase 8 calibration:
- **`decision_function` (Linear SVM margins):** unbounded signed margins (`svm_wordchar_c1_hinge`, `dense_svm_*`).
- **`probability_uncalibrated` (Logistic Regression softmax/OvR outputs):** normalized outputs trained with cross-entropy/L2 regularization (`lr_wordchar_*`, `dense_lr_*`), not yet calibrated on held-out `calibration` data.
- **`raw_logit` (PyTorch linear/MLP outputs):** unnormalized pre-softmax activations (`pt_*`), preserved verbatim in `scores/` `.npy` bundles for temperature scaling in Phase 8.

Reporting discipline:
- **`pt_mlp128__seed202` (`0.8814` dev F1) is the best single neural run, NOT typical neural performance.** Across 3 seeds (`42, 101, 202`), `pt_mlp128` averages **`0.8562 ± 0.0333`** dev F1 (`0.8185–0.8814`) and **`0.8128 ± 0.0084`** OOF F1.
- **Sparse classical models still lead overall:** `svm_wordchar_c1_hinge` achieves `0.9016` dev F1 and `0.8589` OOF F1 with zero encoder latency and remains a primary candidate for Phase 8.
- **Dense classical models (`dense_lr_c10_bal`: `0.8322` dev F1, `48.5 KB`)** trail sparse TF-IDF and single-layer MLPs, but provide a compact, low-RSS linear baseline.
- **Cached vs. live latency:** cached-feature single-query inference takes `0.15–0.30 ms`, while full live E2E inference (ONNX MiniLM + classifier) takes `4.51–4.77 ms` because encoding accounts for ~90% of CPU time.

Select diverse score families for Phase 8 independent calibration on the sealed `calibration` split:
1. **`svm_wordchar_c1_hinge` (TF-IDF, `decision_function`)** — strongest overall baseline (`0.9016` dev, `0.8589` OOF, zero encoder latency).
2. **`lr_wordchar_c10_bal` (TF-IDF, `probability_uncalibrated`)** — strong probabilistic sparse baseline (`0.8970` dev, `R@5=1.0000`).
3. **`pt_mlp128_adamw_ln` (PyTorch, `raw_logit`)** — highest neural OOF (`0.8211 ± 0.0043`) and lowest seed variance (`±0.0042` dev).
4. **`pt_mlp128__seed202` (PyTorch, `raw_logit`)** — strongest single neural checkpoint (`0.8814` dev, diagnostic non-supported logit separation).
5. **`dense_lr_c10_bal` (Dense LR, `probability_uncalibrated`)** — lightweight dense linear control (`48.5 KB`, lower RSS).
