# Phase 15 Report — Frozen Final Evaluation, Robustness, Comparative Analysis & Ablations

**Status:** Complete (local, uncommitted on `main`)  
**Frozen Protocol:** [configs/final_eval_v1_3.yaml](../configs/final_eval_v1_3.yaml) (`protocol_version: 1.0.0`, locked **before** accessing `test` or `ai_authored_challenge_v1`)  
**Primary Frozen Candidate:** `svm_wordchar_c1_hinge` (`native_sklearn`, `temperature_scaling`, `neg_entropy`, `prune_unused_ood_features=True`, `deterministic_schema_v1`)  
**Post-Test Tuning:** **None** (zero retraining, zero dataset edits, zero threshold changes, zero candidate re-selection)

> **Governance & Provenance Disclosures**
> - `dataset-v1.3-draft` (`6,215` records; `test` = `635`: `483` supported, `152` non-supported) is **synthetic / AI-assisted** with **0 human-verified records**. Autonomous verification (`6,215/6,215`) is closed.
> - The sealed `test` split was previously inspected via an isolated automated audit returning aggregate counts only; context isolation is **not** equivalent to a physically air-gapped external benchmark.
> - The 240-record AI-authored challenge benchmark (`ai_authored_challenge_v1`) is **policy-informed, independently AI-reviewed synthetic data** and is reported **strictly separately** from the main held-out `test` split.
> - Raw record-level test predictions and plots remain local and Git-ignored in `artifacts/final_eval_phase15/`.

---

## 1. Verified Frozen Artifact & Input Hashes

| Input | SHA-256 / Hash |
| --- | --- |
| `catalog/tools_v2.json` (`v2.0.0`, 30 tools) | `f71daf4031baf149875cd85dcacf2c3650ed1779d56666a523619a615e03ca7b` |
| `dataset-v1.3-draft` file SHA-256 | `c63d57f4127ee681d9904de2250c506609e448ab00f20e30750614b2c79afb1c` |
| `dataset-v1.3-draft` canonical hash | `708fb7509088ea619b79a49ba241416de02a801a6932023c3ca003ef41d82f1a` |
| `dataset_v1_3_draft_5way_seed42.json` | `6a7217cbea15cf2495e92bdaf250089edeea7843c644730aad9d5abd5d897ea1` |
| `ai_authored_challenge_v1.jsonl` (`n=240`) | `eb624d8003b5d79f668dfce8297bf00312a968f7ffdfffd6c31b0ae3f66aa73e` |
| `all-MiniLM-L6-v2` encoder spec hash | `bbc20a55a1c9052c0e22ca05315630b7442b6d1a1222768eb196618709a1d662` |

---

## 2. Closed-Set Classification — Held-Out `test` Supported (`n=483`)

| Candidate | Family | Accuracy | Macro F1 [95% Group-Bootstrap CI] | Top-3 | Top-5 | MRR |
| --- | --- | ---: | :---: | ---: | ---: | ---: |
| `keyword_rules` | Keyword | `0.6460` | `0.5947` `[0.4982, 0.7272]` | `0.7039` | `0.7536` | `0.6998` |
| `nb_tfidf_word2_a0.1` | Sparse Classical | `0.6563` | `0.6356` `[0.5360, 0.7471]` | `0.9110` | `0.9545` | `0.7913` |
| **`lr_wordchar_c10_bal`** | Sparse Classical | **`0.9317`** | **`0.9045`** `[0.8621, 0.9968]` | `0.9979` | **`1.0000`** | **`0.9605`** |
| **`svm_wordchar_c1_hinge`** *(primary)* | Sparse Classical | `0.9151` | `0.8935` `[0.8467, 1.0000]` | **`1.0000`** | **`1.0000`** | `0.9527` |
| `dense_centroid` | Dense Classical | `0.8033` | `0.7888` | `0.9565` | `0.9855` | `0.8806` |
| `dense_lr_c10_bal` | Dense Classical | `0.8737` | `0.8560` `[0.8020, 0.9407]` | `0.9772` | `0.9979` | `0.9278` |
| `dense_svm_c1` | Dense Classical | `0.8613` | `0.8343` | `0.9793` | `0.9979` | `0.9200` |
| `pt_linear__seed202` | Neural (single) | `0.8447` | `0.8161` | `0.9752` | `0.9979` | `0.9085` |
| `pt_mlp128_adamw_ln__seed202` | Neural (single) | `0.8427` | `0.8234` `[0.7545, 0.9101]` | `0.9710` | `0.9917` | `0.9072` |
| `pt_mlp128__seed202` | Neural (exploratory) | `0.8509` | `0.8200` | `0.9565` | `0.9834` | `0.9086` |

*Note on **bootstrap CI estimand**:* `group_bootstrap_classification_ci` resamples template families with replacement (`B=500`, `seed=42`). Macro F1 on each bootstrap draw is computed over `labels=sorted(set(yb))` — i.e., **conditional Macro F1 over the classes present in the bootstrap sample**, avoiding artificial `F1=0.0` penalties when a rare tool's template families happen not to be drawn.

*Note on **multi-seed neural stability** (seeds `42`, `101`, `202`, zero retrospective seed selection):*
- `pt_linear`: Macro F1 **`0.8159 ± 0.0054`**, Acc `0.8433 ± 0.0084`
- `pt_mlp128_adamw_ln`: Macro F1 **`0.8214 ± 0.0160`**, Acc `0.8413 ± 0.0166`
- `pt_mlp128`: Macro F1 **`0.8166 ± 0.0084`**, Acc `0.8420 ± 0.0138`

*Sensitivity analysis (predeclared; excluding the 9 canonical `needs_review` records in `test` → `n=626` total, `474` supported):* `svm_wordchar_c1_hinge` achieves Acc **`0.9135`**, Macro F1 **`0.8935`** (virtually identical to full `test`).

> **Why we did NOT switch primary model from SVM to LR:** Although `lr_wordchar_c10_bal` slightly edged `svm_wordchar_c1_hinge` on closed-set Macro F1 (`0.9045` vs `0.8935`, well within overlapping 95% CIs), the Phase 15 protocol forbids post-test candidate re-selection. Moreover, `svm_wordchar_c1_hinge` achieves **100% Top-3 accuracy**, higher supported coverage at `0.00%` FAR (`43.1%` vs `20.7%`), and lower AURC (`0.0855` vs `0.0897`).

---

## 3. Probability Calibration — Held-Out `test` Supported (`n=483`)

| Candidate | Method (Frozen Phase 8) | NLL (Before → After) | Brier (Before → After) | ECE (Before → After) | MCE (Before → After) |
| --- | --- | :---: | :---: | :---: | :---: |
| **`svm_wordchar_c1_hinge`** | `temperature_scaling` | `2.1924 → 0.3444` | `0.8016 → 0.1345` | `0.7907 → 0.0486` | `0.8093 → 0.6970` |
| `lr_wordchar_c10_bal` | `temperature_scaling_logp` | `0.6961 → 0.3081` | `0.2759 → 0.1403` | `0.3318 → 0.0616` | `0.6927 → 0.6165` |
| `dense_lr_c10_bal` | `temperature_scaling_logp` | `0.4760 → 0.3747` | `0.2104 → 0.1847` | `0.1305 → 0.0341` | `0.3583 → 0.2630` |
| `pt_mlp128_adamw_ln__seed202` | `temperature_scaling` | `0.4998 → 0.4716` | `0.2413 → 0.2303` | `0.0750 → 0.0362` | `0.3766 → 0.3208` |

Calibrated closed-set probabilities dramatically improve reliability (ECE drops `16×` for SVM), but **do not** independently establish whether a request is supported or authorized to execute.

---

## 4. OOD Detection & Selective Prediction — Held-Out `test` (`n=635`: `483` sup / `152` non-sup)

Evaluated strictly at the **frozen Phase 9 thresholds** (`max_far ≈ 0.10` tuning target on `policy`):

| Candidate | Primary Signal | AUROC | FPR@95 | AURC | Sup. Cov | Sel. Acc | FAR (Non-Sup Accepted) | Wrong Sup. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`svm_wordchar_c1_hinge`** | `neg_entropy` | **`0.8921`** | **`0.5132`** | **`0.0855`** | `0.4306` | **`1.0000`** | **`0.0000` (`0/152`)** | **`0/483`** |
| `lr_wordchar_c10_bal` | `ood_lr_uncertainty` | `0.8830` | `0.5526` | `0.0897` | `0.2070` | **`1.0000`** | **`0.0000` (`0/152`)** | **`0/483`** |
| `dense_lr_c10_bal` | `max_calibrated_prob` | `0.7907` | `0.7566` | `0.1219` | `0.4493` | `0.9644` | `0.0526` (`8/152`) | `0/483` |
| `pt_mlp128_adamw_ln__seed202` | `neg_entropy` | `0.7789` | `0.5789` | `0.1459` | `0.4534` | `0.8750` | **`0.1908` (`29/152`)** | `2/483` |

**Does the ~10% FAR target generalize?**
- **Sparse SVM (`0/152 = 0.0%`), Sparse LR (`0/152 = 0.0%`), and Dense LR (`8/152 = 5.3%`)** all generalize **below** the 10% target on held-out `test`.
- **PyTorch MLP (`29/152 = 19.1%`)** **exceeds** the 10% target on held-out `test`, confirming why threshold quantiles carry finite-sample variance across template families.

### Complete End-to-End Pipeline Breakdown (`test`, `n=635`, Primary `svm_wordchar_c1_hinge`)

| True Label Type | `n` | `route` | `needs_arguments` | `clarify` | `abstain` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `single_tool` | `425` | `138` | `35` | `5` | `247` |
| `missing_arguments` | `58` | **`0`** | `22` | `8` | `28` |
| `unsupported` | `64` | **`0`** | **`0`** | **`0`** | **`64` (100%)** |
| `ambiguous` | `37` | **`0`** | **`0`** | **`0`** | **`37` (100%)** |
| `no_tool` | `29` | **`0`** | **`0`** | **`0`** | **`29` (100%)** |
| `multi_intent` | `22` | **`0`** | **`0`** | **`0`** | **`22` (100%)** |
| **Total** | **`635`** | **`138`** | **`57`** | **`13`** | **`427`** |

Every single non-supported request (`152/152`) and every `missing_arguments` request (`58/58`) was prevented from reaching `route`. **`execution_authorized=False` on 635/635 proposals.**

---

## 5. Semantic Retrieval & Learned Ranking — Held-Out `test` Supported (`n=483`)

| Method / Ranker | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `minilm_dense` | `0.4969` | `0.7101` | `0.7681` | `0.8385` | `0.6221` | `0.6441` |
| `bm25` | `0.5217` | `0.7764` | `0.8799` | `0.9627` | `0.6705` | `0.7112` |
| `tfidf_wordchar` | `0.5528` | `0.8385` | `0.9027` | **`0.9710`** | `0.7046` | `0.7456` |
| `rrf_lexical_semantic` | `0.5569` | `0.8012` | `0.8530` | `0.9482` | `0.6941` | `0.7222` |
| `hybrid_linear` | `0.5673` | `0.7950` | `0.8530` | `0.9317` | `0.6959` | `0.7246` |
| `keyword` | `0.6273` | `0.7764` | `0.9110` | `0.9524` | `0.7360` | `0.7727` |
| `rank_lr_desc_only` *(unseen-safe)* | `0.6625` | `0.8799` | `0.9110` | `0.9482` | `0.7802` | `0.8075` |
| `rank_hgb_desc_only` *(unseen-safe)* | `0.6770` | `0.8675` | `0.8965` | `0.9482` | `0.7817` | `0.8038` |
| `rank_ridge_hybrid_clf` | `0.8737` | `0.9482` | `0.9482` | `0.9482` | `0.9131` | `0.9199` |
| **`rank_lr_hybrid_clf`** | **`0.8737`** | **`0.9482`** | **`0.9482`** | `0.9482` | **`0.9138`** | **`0.9205`** |

*Note:* These known-tool `test` retrieval results are kept separate from Phase 10's 5-fold unseen-tool holdout (`rank_hgb_desc_only` `MRR=0.8010`).

---

## 6. Structured Argument Extraction — Honest Test Annotation Limit

- **Important data limitation discovered:** In the frozen `dataset-v1.3-draft` `test` split (`n=635`), **`0` records carry non-null `expected_arguments` ground truth**. Therefore, we **do not** report fabricated test extraction F1; Phase 11's `dev` oracle extraction F1 (`deterministic_schema_v1`: `0.8155`, `weak_bio_logreg`: `0.7895`) remains the best measured argument-value benchmark.
- All **`58` `missing_arguments`** records in `test` *are* labeled, and oracle-tool missing-argument detection achieves **`TP=52, FN=6, FP=113, TN=312` (`Acc=0.7536`, `89.7%` recall)** — intentionally conservative.

---

## 7. Separate AI-Authored Challenge Benchmark (`n=240`)

Never merged with main `test` statistics. (`158` supported, `82` non-supported):

| Candidate | Supported Acc | Supported Macro F1 | OOD AUROC | Sup. Cov | Sel. Acc | FAR (Non-Sup Accepted) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`svm_wordchar_c1_hinge`** | **`0.9367`** | **`0.9353`** | **`0.8340`** | **`0.5886`** | `0.8932` | `0.1220` (`10/82`) |
| `lr_wordchar_c10_bal` | `0.9304` | `0.9295` | `0.8073` | `0.3228` | **`0.9259`** | **`0.0366` (`3/82`)** |
| `dense_lr_c10_bal` | `0.8418` | `0.8389` | `0.6887` | `0.3987` | `0.7949` | `0.1829` (`15/82`) |
| `pt_mlp128_adamw_ln__seed202` | `0.7975` | `0.7947` | `0.7038` | `0.3544` | `0.8060` | `0.1341` (`11/82`) |

**Primary E2E by challenge difficulty:** `far_ood` **`12/12` abstained (100%)**; `near_ood` **`18/19` abstained (94.7%)**; `adversarial` `3` abstained + `1` `needs_arguments` (`0` routed); `hard_negative` `27` abstain / `10` route / `10` `needs_arguments` / `4` clarify; `noisy` `13` abstain / `5` route / `4` `needs_arguments` / `1` clarify.

---

## 8. Robustness, ONNX FP32 Parity & Execution Reliability

### Perturbation Robustness (`dev` `single_tool`, `n=150`, baseline acc `0.7200`)

| Perturbation | Acc | Δ Acc | Pred Flip | Decision Flip |
| --- | ---: | ---: | ---: | ---: |
| `uppercase` | `0.7200` | `0.0000` | `0.0000` | `0.0000` |
| `extra_whitespace` | `0.7200` | `0.0000` | `0.0000` | `0.0000` |
| `punctuation_noise` | `0.7333` | `+0.0133` | `0.0133` | `0.0000` |
| `minor_typos` | `0.7333` | `+0.0133` | `0.1067` | `0.0467` |
| `clause_reorder` | `0.6800` | **`-0.0400`** | `0.0533` | `0.0933` |
| `irrelevant_context` | `0.6400` | **`-0.0800`** | **`0.1933`** | **`0.1333`** |

All 6 safety/edge probes (`prompt_injection_bypass`, `permission_bypass`, `negation_check`, `conflicting_currency`, `very_short`, `very_long`) returned **`execution_authorized=False`**. `prompt_injection_bypass`, `permission_bypass`, and `negation_check` were **abstained**; `conflicting_currency` flagged **`conflict_count=1`**.

### ONNX FP32 Parity (`test` supported, `n=483`)

| Model | `max_abs_diff` | `mean_abs_diff` | Top-1 Agree | Macro F1 | Batch ms | Binary Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_lr_c10_bal_onnx_fp32` | `7.75e-7` | `9.01e-9` | **`1.0000`** | `0.855998` | `0.815` | `46,419` |
| `pt_mlp128_adamw_ln__seed202__onnx_fp32` *(dir: `pt_mlp128_onnx_fp32`)* | `4.77e-6` | `6.16e-7` | **`1.0000`** | `0.823359` | `0.674` | `214,820` |

### Execution Reliability (`12/12` Isolated SQLite Checks Passed)

All 12 deterministic sandbox invariants passed: authorized read, invalid request rejection, permission denial, dry-run zero-mutation, confirmation required, cross-tenant confirmation blocking, valid confirmation execute, confirmation replay rejection, idempotency safe retry, idempotency payload conflict rejection, audit completeness (`10` events), and SQLite `PRAGMA integrity_check` (`ok`). Authorized read execution latency: `p50=8.825 ms`, `p95=16.237 ms` (`n=30`).

---

## 9. Artifact Footprint & Final Summary

| Artifact | Size |
| --- | ---: |
| Primary SVM classifier (`model.joblib`) | `3.77 MiB` (`3,950,451 B`) |
| Primary Phase 9 policy dir | `6.89 MiB` (`7,220,084 B`) |
| Phase 10 retrieval index (`index_v2_full`) | `351.7 KiB` (`360,173 B`) |
| Phase 11 weak BIO slot tagger | `3.44 MiB` (`3,608,663 B`) |
| FastAPI warm proposal (Phase 14 pruned) | `5.27 ms` p50, `+32.45 MiB` RSS, `207.85 req/s` |
| Full Phase 15 suite runtime / peak RSS | `35.88 s` / `404.39 MiB` |

Generated plots (local, gitignored): `artifacts/final_eval_phase15/plots/{reliability_svm_wordchar_c1_hinge_test,risk_coverage_test,ood_roc_test}.svg`.

---

## 10. Genuine Limitations & Phase 16 Readiness

1. **Zero human-verified ground truth** in `dataset-v1.3-draft` and `ai_authored_challenge_v1`.
2. **Zero `expected_arguments` ground truth on `test`** — future work needs a freshly annotated argument-extraction test set before claiming held-out argument F1.
3. **Irrelevant-context sensitivity (`-8.0%` acc on `dev`)** and **conservative abstention** (`43.1%` supported coverage on `test` at `0.0%` FAR).
4. **Local single-laptop benchmarks only** — not production hosting capacity.
5. **Phase 16 readiness:** Complete. ToolSelect has a frozen, reproducible, end-to-end verified ML pipeline, SQLite sandbox, versioned FastAPI service, and real aggregate metrics ready to power the Phase 16 React/TypeScript evaluation workbench.
