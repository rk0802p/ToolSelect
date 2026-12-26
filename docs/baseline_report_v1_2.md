# Phase 5.3 Refreshed Classical Baseline Report (`dataset-v1.2-draft`)

> **Provisional & Non-Blinded Notice:** All metrics below were measured on **`dataset-v1.2-draft`** (`6,215` synthetic/programmatic & AI-assisted records, `0` human-authored, `0` human-verified individual records, `145` `needs_review`) and **`catalog/tools_v2.json`** (`2.0.0`).  
> Because `dev` labels were revised following Phase 5.3 annotation-policy reconciliation (`27` `dev` records modified, including `projects.get_sprint_summary` dropping from `12` → `2`), **these `dev` scores are NOT an independently blinded evaluation**. Do **not** interpret differences between `dataset-v1.1-draft` (`artifacts/experiments_v1_1/`) and `dataset-v1.2-draft` (`artifacts/experiments_v1_2/`) as pure model improvements.

---

## 1. Protocol & Data Roles

| Setting | Value |
| --- | --- |
| Suite config | `configs/baselines_v1_2.yaml` (`phase5_3_v1_2_draft`) |
| Output directory | `artifacts/experiments_v1_2/` (`17` models; `artifacts/experiments_v1_1/` preserved untouched) |
| Dataset SHA-256 | `2ebb8a48b88ffd6cef0692abd5abaa706c4b8629ef65e9b702f6410a9a339a0d` |
| Split manifest SHA-256 | `d0a3ec21ef114f29f3aec556e382555698af5f30cfe64e2a79f25b016e57310c` |
| Catalog SHA-256 | `f71daf4031baf149875cd85dcacf2c3650ed1779d56666a523619a615e03ca7b` (`tools_v2.json`, `2.0.0`) |
| Supported CV pool (`train`) | `2,760` (`945` non-supported diagnostic-only; `67` supported `needs_review` included out of `99` total `train` `needs_review`) |
| Dev evaluation (`dev`) | `455` supported (`161` non-supported diagnostic-only; `9` supported `needs_review` out of `11` total `dev` `needs_review`) |
| Sealed splits untouched | `calibration` (`619`), `policy` (`640`), `test` (`635`) — `sealed_splits_touched = false` |
| CV scheme | `5`-fold `greedy_stratified_group_kfold_v1` (`include_template_families = true`, `seed = 42`, `train_fold_only` vectorizer fitting) |
| Runtime settings | CPU-only, `num_threads = 6`, sequential execution |

*(Note: Personal hardware specifications are intentionally omitted from public reports; latencies reflect relative comparisons under the same runtime settings.)*

---

## 2. Full 17-Model Comparison Table

Sorted by `dev` Macro F1 (descending), then OOF Macro F1. All probability and decision-function scores are **uncalibrated**.

| Model | Family | Score Kind | OOF F1 | OOF Acc | CV F1 ± Std | Dev F1 | Dev Acc | Dev W-F1 | R@3 | MRR | Conv Warn | P50 (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `svm_wordchar_c1_hinge` | `linear_svc` | `decision_function` | 0.8572 | 0.8366 | 0.8470 ± 0.0374 | **0.9016** | 0.8923 | 0.8863 | 0.9446 | 0.8913 | 3 | 1.506 |
| `lr_wordchar_c10_bal` | `logistic_regression` | `probability_uncalibrated` | 0.8531 | 0.8355 | 0.8433 ± 0.0250 | 0.8970 | 0.8879 | 0.8783 | 0.9569 | 0.8978 | 0 | 1.513 |
| `lr_wordchar_c3` | `logistic_regression` | `probability_uncalibrated` | 0.8396 | 0.8254 | 0.8271 ± 0.0322 | 0.8963 | 0.8901 | 0.8816 | 0.9580 | 0.8911 | 0 | 1.565 |
| `svm_wordchar_c1` | `linear_svc` | `decision_function` | 0.8513 | 0.8304 | 0.8407 ± 0.0361 | 0.8931 | 0.8835 | 0.8743 | 0.9464 | 0.8893 | 0 | 1.507 |
| `svm_char_c0.5` | `linear_svc` | `decision_function` | 0.8412 | 0.8236 | 0.8333 ± 0.0291 | 0.8840 | 0.8703 | 0.8589 | 0.9576 | 0.8898 | 0 | 0.731 |
| `svm_wordchar_c0.3` | `linear_svc` | `decision_function` | 0.8465 | 0.8268 | 0.8362 ± 0.0279 | 0.8782 | 0.8637 | 0.8540 | 0.9496 | 0.8878 | 0 | 1.494 |
| `lr_char_c3` | `logistic_regression` | `probability_uncalibrated` | 0.8345 | 0.8264 | 0.8226 ± 0.0287 | 0.8573 | 0.8549 | 0.8426 | **0.9685** | 0.8965 | 0 | 0.723 |
| `lr_wordchar_c1` | `logistic_regression` | `probability_uncalibrated` | 0.8163 | 0.8043 | 0.8008 ± 0.0321 | 0.8561 | 0.8505 | 0.8380 | 0.9562 | 0.8789 | 0 | 1.465 |
| `nb_tfidf_char_a0.1` | `multinomial_nb` | `probability_uncalibrated` | 0.7753 | 0.7674 | 0.7615 ± 0.0315 | 0.8160 | 0.8132 | 0.7939 | 0.9377 | 0.8526 | 0 | 2.355 |
| `svm_word2_c1` | `linear_svc` | `decision_function` | 0.7423 | 0.7199 | 0.7253 ± 0.0504 | 0.7988 | 0.7890 | 0.7734 | 0.8891 | 0.8080 | 0 | 0.662 |
| `lr_word2_c3` | `logistic_regression` | `probability_uncalibrated` | 0.7327 | 0.7127 | 0.7109 ± 0.0478 | 0.7735 | 0.7648 | 0.7466 | 0.8859 | 0.8044 | 0 | 0.641 |
| `lr_word1_c3` | `logistic_regression` | `probability_uncalibrated` | 0.7540 | 0.7326 | 0.7352 ± 0.0512 | 0.7436 | 0.7451 | 0.7203 | 0.8942 | 0.8183 | 0 | 0.643 |
| `nb_tfidf_word2_a0.1` | `multinomial_nb` | `probability_uncalibrated` | 0.6362 | 0.6214 | 0.6173 ± 0.0323 | 0.7406 | 0.7407 | 0.7168 | 0.8391 | 0.7371 | 0 | 3.139 |
| `nb_count_a0.2` | `multinomial_nb` | `probability_uncalibrated` | 0.6614 | 0.6380 | 0.6399 ± 0.0272 | 0.7186 | 0.7165 | 0.6950 | 0.8286 | 0.7355 | 0 | 1.780 |
| `nb_count_a0.5` | `multinomial_nb` | `probability_uncalibrated` | 0.6327 | 0.6112 | 0.6100 ± 0.0353 | 0.7032 | 0.6945 | 0.6678 | 0.8185 | 0.7171 | 0 | 1.397 |
| `nb_tfidf_word2_a0.5` | `multinomial_nb` | `probability_uncalibrated` | 0.5377 | 0.5605 | 0.5152 ± 0.0202 | 0.6872 | 0.7011 | 0.6718 | 0.7808 | 0.6807 | 0 | 1.663 |
| `keyword_rules` | `keyword_rules` | `keyword_heuristic` | 0.6124 | 0.6076 | 0.5924 ± 0.0262 | 0.6156 | 0.6110 | 0.6122 | 0.7409 | 0.6693 | 0 | 0.580 |

---

## 3. Key Observations & Caveats

1. **Top models & convergence:** `svm_wordchar_c1_hinge` leads `dev` Macro F1 (`0.9016`) and OOF Macro F1 (`0.8572`), but emits **`3` convergence warnings** (`max_iter = 3000` still tight for hinge dual optimization). `lr_wordchar_c10_bal` (`dev = 0.8970`, OOF `0.8531`, lower CV std `0.0250`, best MRR `0.8978`, `0` warnings) and `lr_wordchar_c3` (`dev = 0.8963`, `0` warnings) provide strong zero-warning reference points for Phase 7.
2. **Low-support variance in `dev` (`P-ROLLUP` Option A2):** On both `svm_wordchar_c1_hinge` and `lr_wordchar_c10_bal`, `projects.get_sprint_summary` in `dev` has `support = 2` (`tp = 2, fp = 1, fn = 0` → `precision = 0.6667`, `recall = 1.0`, `f1 = 0.8000`). A single false positive reduces that class's F1 by `0.20` and shifts 30-class Macro F1 by `0.0067`.
3. **Closed-set scope only:** These results measure 30-way tool classification on supported intents (`single_tool` + `missing_arguments`). They do **not** measure OOD rejection, abstention, calibration, argument extraction, or execution safety.
4. **Embedding reference readiness:** Cleanly re-extracted `train` (`[3705, 384]`, `float32`) and `dev` (`[616, 384]`, `float32`) MiniLM embeddings live under `artifacts/embeddings/minilm_l6_v2__dataset_v1_2_draft__{train,dev}` (verified bit-identical `max_abs_diff = 0.00e+00` to `v1.1` caches, while `feature_cache.py` rejects `v1.1` caches against `v1.2-draft` hashes). Use `dataset-v1.2-draft` artifacts exclusively for Phase 7 comparisons.
