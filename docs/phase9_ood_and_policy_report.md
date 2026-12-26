# Phase 9 Report — Out-of-Distribution Detection, Ambiguity Handling, Selective Prediction & Abstention Policy

**Dataset:** `dataset-v1.3-draft` (frozen provisional, SHA-256 `708fb7509088ea619b79a49ba241416de02a801a6932023c3ca003ef41d82f1a`)  
**Catalog:** `catalog/tools_v2.json` (`v2.0.0`, 30 supported tools)  
**Split roles (strictly enforced):**
- **`train` (`3,705` total: `2,760` supported, `945` non-supported, `1,077` groups):** fit reference similarity indices, tool centroids, and lightweight OOD detectors using **5-fold template-aware group out-of-fold classifier scores** and **leave-one-group-out similarity** (zero in-sample confidence leakage).
- **`dev` (`616` total: `455` supported, `161` non-supported, `152` groups):** exploratory comparison and **primary OOD signal selection** (`dev` AUROC, tie-broken by `-FPR@95TPR`).
- **`calibration` (`619` total: `454` supported, `165` non-supported):** frozen Phase 8 calibrators loaded and checksum-verified (**not refit**).
- **`policy` (`640` total: `475` supported, `165` non-supported, `170` groups):** threshold selection and risk-coverage operating points under explicit Phase 9 authorization, evaluated with both **5-fold group cross-fitting** and full-split tuned metrics.
- **`test` (`635` records), `pilot_test`, and 240-record AI-authored challenge set:** **strictly SEALED and untouched.**

> **Positive-class orientation (explicit):** `y_supported = 1` denotes supported (in-distribution) requests (`single_tool`, `missing_arguments`); `y_supported = 0` denotes non-supported/OOD requests (`unsupported`, `ambiguous`, `no_tool`, `multi_intent`). All uncertainty/OOD scores are oriented so **higher score = more likely supported**.

> **Scope & Safety Disclosure:** Phase 9 produces typed `RoutingDecision` outputs (`route`, `needs_arguments`, `clarify`, `multi_intent`, `no_tool`, `unsupported`, `abstain`) with **`execution_authorized=False`** and **`argument_extraction_complete=False`**. Full structured argument extraction belongs to Phase 11; permission checks, confirmation gates, and sandbox execution belong to Phase 12. `dataset-v1.3-draft` has zero human-authored or human-verified records.

## 1. Candidate Models & Configuration

All candidates were locked in [configs/ood_policy_v1_3.yaml](../configs/ood_policy_v1_3.yaml) before inspecting `policy` results:

| Candidate ID | Model Kind | Score Kind | Calibrator (Phase 8, frozen) | Energy-Compatible |
| --- | --- | --- | --- | :---: |
| `svm_wordchar_c1_hinge` | Sparse TF-IDF LinearSVC | `decision_function` | `temperature_scaling` (`T=0.1089`) | Yes |
| `lr_wordchar_c10_bal` | Sparse TF-IDF LogisticRegression | `probability_uncalibrated` | `temperature_scaling_logp` (`T=0.3951`) | No |
| `pt_mlp128_adamw_ln__seed202` | PyTorch MLP (LayerNorm, GELU, AdamW) | `raw_logit` | `temperature_scaling` (`T=1.3329`) | Yes |
| `dense_lr_c10_bal` | Dense MiniLM LogisticRegression | `probability_uncalibrated` | `temperature_scaling_logp` (`T=0.6089`) | No |

Policy MiniLM embeddings were extracted offline under explicit Phase 9 authorization: `[640, 384]`, `float32`, `truncated_count=0`, `duration_ms=1,743.87`, `spec_hash=bbc20a55a1c9052c...`, stored separately at `artifacts/embeddings/minilm_l6_v2__dataset_v1_3_draft__policy`.

## 2. OOD & Uncertainty Signal Comparison (Top Signals)

Signals evaluated per candidate:
- **Classifier uncertainty:** `max_calibrated_prob`, `top1_top2_margin`, `neg_entropy`, `top3_prob_mass`, plus `energy_score` and `raw_top1_score` (**only** for `raw_logit`/`decision_function`).
- **Reference similarity (train-only, leave-one-group-out on train):** `sparse_tfidf_max_sim`, `sparse_centroid_max_sim`, `minilm_max_sim`, `minilm_knn_mean_sim_k5`, `minilm_centroid_max_sim`, `minilm_centroid_margin`.
- **Unsupervised hybrid:** `hybrid_zscore_conf_sim` (z-score average standardized on train supported rows).
- **Lightweight learned detectors (fit on train only):** `ood_lr_uncertainty`, `ood_lr_full`, `ood_rf_full`, `ood_iforest_minilm` (unsupervised one-class novelty on train supported MiniLM embeddings), plus diagnostic `nonsup_subtype_lr` (4-class over non-supported subtypes).

### Primary Signal Selected Strictly by `dev` AUROC (Evaluated on `policy`)

| Candidate | Selected Signal (`dev` rule) | `dev` AUROC | `policy` AUROC [95% CI] | `policy` FPR@95TPR | `max_cal_prob` Baseline AUROC | `AURC` (Primary / Conf) |
| --- | --- | ---: | :---: | ---: | ---: | :---: |
| **`pt_mlp128_adamw_ln__seed202`** | `neg_entropy` | **`0.6979`** | **`0.7885`** | `0.6848` | `0.7776` | `0.1594` / `0.1604` |
| **`svm_wordchar_c1_hinge`** | `neg_entropy` | `0.6764` | `0.7501` `[0.626, 0.874]` | `0.7212` | `0.7443` | **`0.1565`** / **`0.1563`** |
| `dense_lr_c10_bal` | `max_calibrated_prob` | `0.6706` | `0.7513` `[0.652, 0.841]` | **`0.6545`** | `0.7513` | `0.1633` / `0.1633` |
| `lr_wordchar_c10_bal` | `ood_lr_uncertainty` | `0.6665` | `0.7347` `[0.583, 0.874]` | `0.6667` | `0.7264` | `0.1979` / `0.1958` |

### Key Honest Experimental Findings

1. **Semantic neural head leads OOD separation:** `pt_mlp128_adamw_ln__seed202` + `neg_entropy` achieves the highest AUROC on both `dev` (`0.6979`) and `policy` (`0.7885`), outperforming sparse `svm_wordchar_c1_hinge` (`0.7501`) by `+0.038` AUROC.
2. **Simple entropy beats complex learned detectors on generalization:** On `svm_wordchar_c1_hinge`, `ood_rf_full` slightly edges `neg_entropy` on `policy` (`0.7574` vs `0.7501`, `AUPRC_OOD=0.6345` vs `0.5788`), while `ood_lr_full` **overfits / drops sharply** (`0.5063` `dev`, `0.6128` `policy`) and raw `sparse_tfidf_max_sim` is weak (`0.5276` `policy`). Retaining these negative results demonstrates why combining collinear confidence and similarity features in an unpruned linear model can degrade separation.
3. **Why FPR@95TPR remains high (`0.65–0.72`):** Near-OOD, ambiguous, and multi-intent requests share heavy vocabulary and semantics with the 30 supported tools. Achieving 95% supported recall requires admitting a large fraction of hard non-supported examples.
4. **Non-supported subtypes are NOT reliably separable:** The 4-class subtype classifier (`unsupported` / `ambiguous` / `no_tool` / `multi_intent`) reaches only:
   - `svm_wordchar_c1_hinge`: `Acc=0.5879`, `Macro F1=0.5548` (`n=165`)
   - `pt_mlp128_adamw_ln__seed202`: `Acc=0.4788`, `Macro F1=0.4796` (`n=165`)
   - `dense_lr_c10_bal`: `Acc=0.5091`, `Macro F1=0.4772` (`n=165`)
   - `lr_wordchar_c10_bal`: `Acc=0.5091`, `Macro F1=0.4530` (`n=165`)
   
   This empirically justifies emitting conservative **`abstain`** decisions instead of pretending to classify every non-supported category accurately.

## 3. Selective Prediction & Policy Operating Points (`max_far = 0.10` tuning target)

Thresholds were selected on `policy` (`n = 640`: `475` supported, `165` non-supported) to maximize accepted correct-tool rate subject to unsupported FAR ≤ `0.10` **on the tuning set**, with **5-fold group-aware cross-fitting** (`include_template_families`) reporting out-of-fold policy stability alongside full-split tuned metrics.

> **Important:** `max_far = 0.10` is a **tuning-set constraint / approximate target**, **not** a guaranteed out-of-sample maximum. Because threshold quantiles generalize with finite-sample variance across template families, 3 of 4 candidates exceed `10%` slightly in 5-fold cross-fitting (`10.91%–12.12%`).

| Candidate | `ood_threshold` (full tuned) | Fold Threshold Mean ± Std | 5-Fold Cross-Fit Supported Cov | Cross-Fit Selective Acc | Cross-Fit FAR | Cross-Fit Wrong-Tool Rate | Tuned Supported Cov | Tuned Selective Acc | Tuned FAR |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`svm_wordchar_c1_hinge`** | `-0.005345` | `-0.005395 ± 0.001603` | **`0.4232`** | **`0.9132`** | `0.1091` | **`0.0021`** | **`0.4126`** | **`0.9242`** | **`0.0909`** |
| `pt_mlp128_adamw_ln__seed202` | `-0.227352` | `-0.234858 ± 0.024268` | `0.4000` | `0.8990` | `0.1091` | `0.0063` | `0.3979` | `0.9171` | `0.0970` |
| `dense_lr_c10_bal` | `0.985199` | `0.986749 ± 0.003950` | `0.3432` | `0.9101` | **`0.0909`** | **`0.0021`** | `0.3579` | `0.9086` | `0.0970` |
| `lr_wordchar_c10_bal` | `0.726794` | `0.724953 ± 0.004030` | `0.2211` | `0.8400` | `0.1212` | **`0.0000`** | `0.1958` | `0.8532` | `0.0970` |

### Exact Metric Denominators & Accepted/Rejected Counts (`policy`, 5-Fold Cross-Fit)

| Candidate | Overall Accepted (`n=640`) | Supported Accepted / Abstained (`n=475`) | Correct Supported (`n=475`) | Wrong Supported (`n=475`) | Selective Accuracy (`correct / accepted`) | Non-Supported Accepted / Rejected (`n=165`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`svm_wordchar_c1_hinge`** | `219/640` (`34.22%`) | `201/475` (`42.32%`) / `274/475` (`57.68%`) | `200/475` (`42.11%`) | `1/475` (`0.21%`) | **`200/219` (`91.32%`)** | `18/165` (`10.91%`) / `147/165` (`89.09%`) |
| `pt_mlp128_adamw_ln__seed202` | `208/640` (`32.50%`) | `190/475` (`40.00%`) / `285/475` (`60.00%`) | `187/475` (`39.37%`) | `3/475` (`0.63%`) | `187/208` (`89.90%`) | `18/165` (`10.91%`) / `147/165` (`89.09%`) |
| `dense_lr_c10_bal` | `178/640` (`27.81%`) | `163/475` (`34.32%`) / `312/475` (`65.68%`) | `162/475` (`34.11%`) | `1/475` (`0.21%`) | `162/178` (`91.01%`) | `15/165` (`9.09%`) / `150/165` (`90.91%`) |
| `lr_wordchar_c10_bal` | `125/640` (`19.53%`) | `105/475` (`22.11%`) / `370/475` (`77.89%`) | `105/475` (`22.11%`) | `0/475` (`0.00%`) | `105/125` (`84.00%`) | `20/165` (`12.12%`) / `145/165` (`87.88%`) |

*(Full-split tuned integer counts for `svm_wordchar_c1_hinge`: `211/640` accepted, `196/475` supported, `195/211` correct = `92.42%`, `1/475` wrong supported = `0.21%`, `15/165` non-supported accepted = `9.09%`, `150/165` rejected = `90.91%`.)*

### Risk at Coverage (`policy` split, primary signal)

| Candidate | AURC | Risk @ 50% Cov | Risk @ 70% Cov | Risk @ 80% Cov | Risk @ 90% Cov |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`svm_wordchar_c1_hinge`** | **`0.1565`** | **`0.1313`** | `0.2232` | **`0.2422`** | **`0.2882`** |
| `pt_mlp128_adamw_ln__seed202` | `0.1594` | `0.1344` | `0.2388` | `0.2871` | `0.3420` |
| `dense_lr_c10_bal` | `0.1633` | `0.1750` | **`0.2210`** | `0.2520` | `0.2986` |
| `lr_wordchar_c10_bal` | `0.1979` | `0.1938` | `0.2344` | `0.2578` | `0.3038` |

### Per-Category Acceptance Diagnostics at Tuned Threshold (`max_far = 0.10`)

| Label Type | `n` | `svm_wordchar_c1_hinge` Accepted | `pt_mlp128_adamw_ln__seed202` Accepted | `dense_lr_c10_bal` Accepted |
| --- | ---: | ---: | ---: | ---: |
| `single_tool` | 421 | `166 (39.4%)` | **`170 (40.4%)`** | `150 (35.6%)` |
| `missing_arguments` | 54 | `30 (55.6%)` | `19 (35.2%)` | `20 (37.0%)` |
| `unsupported` | 71 | `10 (14.1%)` | `10 (14.1%)` | `10 (14.1%)` |
| `multi_intent` | 31 | `5 (16.1%)` | `4 (12.9%)` | **`1 (3.2%)`** |
| `ambiguous` | 34 | **`0 (0.0%)`** | `1 (2.9%)` | `1 (2.9%)` |
| `no_tool` | 29 | **`0 (0.0%)`** | `1 (3.4%)` | `4 (13.8%)` |

**Notable failure-mode observation:** At `FAR ≈ 10%`, **`svm_wordchar_c1_hinge`** rejects **100% of `ambiguous` (`34/34`) and `no_tool` (`29/29`)** requests! The remaining false acceptances come almost exclusively from **high-confidence `unsupported` (`10/71`)** and **`multi_intent` (`5/31`)** requests that strongly overlap supported-tool phrasing. Meanwhile, **`missing_arguments`** requests pass the OOD gate at `55.6%` (`svm`), proving why Phase 11 argument extraction is mandatory before execution.

## 4. Operational Overhead & Latency

- **Detector & index fitting:** `ref_index_fit_ms = 1,703.9 ms` (shared once across candidates); `detector_fit_ms = 820–938 ms` per candidate.
- **Artifact size (`svm_wordchar_c1_hinge`):** `7,220,084 B` (~6.9 MiB including compressed TF-IDF + MiniLM reference indices and OOD bundle).
- **CLI single-request benchmark latency (`policy-benchmark`, 10 runs, 3 warmup — warm encoder + cold artifact reload):**
  - `svm_wordchar_c1_hinge` (`neg_entropy`): `mean = 334.46 ms`, `p50 = 332.65 ms`, `p95 = 360.31 ms`, `artifact_bytes = 7,220,084 B`, `RSS = 286.06 MiB`.
  - `pt_mlp128_adamw_ln__seed202` (`neg_entropy`): `mean = 266.38 ms`, `p50 = 263.83 ms`, `p95 = 279.39 ms`, `artifact_bytes = 7,242,271 B`, `RSS = 448.40 MiB` (~162 MiB higher RSS due to PyTorch runtime).
  - **Latency distinction:** `policy-benchmark` keeps the MiniLM ONNX encoder warm across runs, **but** calls `predict_with_policy()`, which reloads `policy.json`, `ood_bundle.joblib`, `ref_index.joblib`, `calibrator.json`, and the base model from disk on **every** call, and invokes MiniLM because `ref_index` retains a dense index. These numbers are **not** warm in-memory serving latencies; keeping artifacts resident in memory and skipping unused MiniLM encoding for `neg_entropy`-only policies belong to Phases 13–14.

## 5. Generated Local Artifacts (Git-Ignored)

- `artifacts/ood_policy_phase9/phase9_comparison.json`
- `artifacts/ood_policy_phase9/risk_coverage_comparison.svg`
- `artifacts/ood_policy_phase9/<candidate_id>/{policy.json, ood_bundle.joblib, ref_index.joblib, risk_coverage.svg}`

## 6. Recommended Deployment Candidate & Next Steps

1. **Primary Phase 9 candidate:** **`svm_wordchar_c1_hinge` + `temperature_scaling` + `neg_entropy` (`ood_threshold=-0.0053`)** — lowest AURC (`0.1565`), highest cross-fit supported coverage (`42.3%`) and selective accuracy (`91.3%`) at `FAR ≈ 10%`, `0.2%` wrong supported tool error, and `0%` acceptance of `ambiguous` and `no_tool` requests.
2. **Secondary / complementary semantic candidate:** **`pt_mlp128_adamw_ln__seed202` + `temperature_scaling` + `neg_entropy`** — strongest overall OOD AUROC (`0.7885` policy, `0.6979` dev), valuable for hybrid/ensemble routing in future ablations.
3. **Phase 10 readiness:** Open-catalog semantic tool retrieval and learned pairwise `(request, tool description)` ranking can proceed cleanly on frozen `dataset-v1.3-draft`, keeping `test`, `pilot_test`, and the 240-record AI challenge set sealed until Phase 15.

## 7. Known Limitations

1. **Synthetic dataset:** `dataset-v1.3-draft` contains zero human-authored or human-verified records.
2. **Hard near-OOD / multi-intent overlap:** `unsupported` (`14.1%` accepted) and `multi_intent` (`16.1%` accepted) remain the hardest leakage vectors at `FAR ≈ 10%`.
3. **Policy-split metrics are NOT test metrics:** True held-out generalization awaits sealed `test` evaluation in Phase 15.
4. **Missing arguments are not extracted yet:** Requests passing the OOD gate still emit `argument_extraction_complete=False` and `execution_authorized=False` pending Phases 11–12.
5. **CLI single-request reload overhead:** `policy-predict` / `policy-benchmark` reload `joblib` artifacts and invoke MiniLM per call; production serving optimizations belong to Phases 13–14.
