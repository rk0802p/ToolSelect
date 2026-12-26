# Phase 8 Report — Confidence Calibration & Reliability Evaluation

**Dataset:** `dataset-v1.3-draft` (frozen provisional, SHA-256 `708fb7509088ea619b79a49ba241416de02a801a6932023c3ca003ef41d82f1a`)  
**Catalog:** `catalog/tools_v2.json` (`v2.0.0`, 30 supported tools)  
**Calibration split:** `calibration` (`619` total → `454` supported across all 30 tools and 101 groups; `165` non-supported diagnostic only)  
**Cross-fitting protocol:** 5-fold template-aware group cross-fitting (`seed=42`, `include_template_families=True`, fold sizes `[85, 93, 98, 84, 94]`)  
**Sealed splits (untouched):** `policy`, `test`, and the 240-record AI-authored synthetic challenge set  

> **Scope & Safety Disclosure:** All calibrators estimate **closed-set conditional probability** $P(Y = k \mid x, \text{supported})$. A high calibrated probability does **not** prove a request is supported, does **not** detect OOD/unsupported/ambiguous inputs, and does **not** authorize tool execution. OOD detection and abstention policy belong to Phase 9. `dataset-v1.3-draft` contains zero human-authored or human-verified records.

## 1. Selected Candidate Models (Locked Before Inspecting Calibration Results)

| Candidate ID | Model Kind | Score Kind | Selection Criterion |
| --- | --- | --- | --- |
| `svm_wordchar_c1_hinge` | Sparse TF-IDF LinearSVC | `decision_function` | Strongest overall baseline (`Dev F1 0.9016`, `OOF 0.8589`, 0 convergence warnings, zero encoder latency). |
| `lr_wordchar_c10_bal` | Sparse TF-IDF LogisticRegression | `probability_uncalibrated` | Strong probabilistic sparse baseline (`Dev F1 0.8970`, `OOF 0.8540`, `R@5=1.0000`). |
| `pt_mlp128_adamw_ln__seed202` | PyTorch MLP (LayerNorm, GELU, AdamW) | `raw_logit` | Most stable neural architecture (`dev std ±0.0042`); seed `202` picked by **predefined highest 5-fold OOF Macro F1** (`0.8258` vs `0.8203`/`0.8172`). |
| `pt_mlp128__seed202` *(exploratory)* | PyTorch MLP (ReLU, Adam) | `raw_logit` | **EXPLORATORY ONLY:** best single observed `dev` neural run (`0.8814`). Not unbiased typical performance (3-seed mean `0.8562 ± 0.0333`). |
| `dense_lr_c10_bal` | Dense MiniLM LogisticRegression | `probability_uncalibrated` | Compact dense linear control (`48.5 KB`, `Dev F1 0.8322`, `OOF 0.8237`). |

All base model weights remain **completely frozen**. Calibration embeddings for `calibration` were extracted under explicit Phase 8 authorization (`[619, 384]`, `float32`, L2 norm `1.0`, `truncated=0`, stored separately at `artifacts/embeddings/minilm_l6_v2__dataset_v1_3_draft__calibration`).

## 2. Out-of-Fold Calibration Results (`n=454` Supported Calibration Records)

Every calibration method was evaluated strictly **out-of-fold** using 5-fold template-aware group cross-fitting. The best method per model was selected by **lowest out-of-fold NLL** (proper scoring rule) before refitting the final calibrator on all `454` supported records.

| Model | Ref Method → Selected Method | Final Params | OOF NLL (ref → cal) | NLL 95% CI (cal) | OOF Brier (ref → cal) | ECE Uniform (ref → cal) | ECE Adaptive (ref → cal) | MCE Uniform (ref → cal) | Top-1 Acc | Macro F1 |
| --- | --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`svm_wordchar_c1_hinge`** | `softmax_reference` → **`temperature_scaling`** | `T=0.1089` | `2.2727` → **`0.3698`** | `[0.2889, 0.4557]` | `0.8129` → **`0.1739`** | `0.7678` → **`0.0225`** | `0.7678` → **`0.0233`** | `0.8566` → **`0.0737`** | `0.8855` | `0.8935` |
| `lr_wordchar_c10_bal` | `identity_probability` → **`temperature_scaling_logp`** | `T=0.3951` | `0.8896` → **`0.4761`** | `[0.3916, 0.5627]` | `0.3508` → **`0.2419`** | `0.2981` → **`0.0604`** | `0.2981` → **`0.0620`** | `0.4968` → **`0.2747`** | `0.8414` | `0.8580` |
| `dense_lr_c10_bal` | `identity_probability` → **`temperature_scaling_logp`** | `T=0.6089` | `0.6863` → **`0.5846`** | `[0.4841, 0.6827]` | `0.2967` → **`0.2673`** | `0.1499` → **`0.0561`** | `0.1499` → **`0.0527`** | `0.3893` → **`0.2122`** | `0.8260` | `0.8213` |
| `pt_mlp128_adamw_ln__seed202` | `softmax_reference` → **`temperature_scaling`** | `T=1.3329` | `0.6945` → **`0.6512`** | `[0.5523, 0.7478]` | `0.3161` → **`0.2997`** | `0.0972` → **`0.0531`** | `0.0947` → **`0.0588`** | `0.4073` → **`0.2879`** | `0.7863` | `0.7736` |
| `pt_mlp128__seed202`* | `softmax_reference` → **`softmax_reference`** | `T=1.0000` | `0.5662` → `0.5662` | `[0.4658, 0.6526]` | `0.2602` → `0.2602` | `0.0756` → `0.0756` | `0.0580` → `0.0580` | `0.2572` → `0.2572` | `0.8348` | `0.8250` |

*\*Exploratory best-dev-seed checkpoint. Ranking preservation check passed for **all 5 models**: `top1_preserved=True` and `top5_exact_rate=1.0000`.*

### All Evaluated Methods (Out-of-Fold)

- **`svm_wordchar_c1_hinge` (`decision_function`):**
  - `softmax_reference` *(reference transform, NOT an intrinsic SVM probability)*: NLL `2.2727`, Brier `0.8129`, ECE-u `0.7678`
  - `temperature_scaling`: NLL **`0.3698`**, Brier **`0.1739`**, ECE-u **`0.0225`**
  - `platt_sigmoid_shared`: NLL `0.4550`, Brier `0.2087`, ECE-u `0.1164`
- **`lr_wordchar_c10_bal` (`probability_uncalibrated`):**
  - `identity_probability`: NLL `0.8896`, Brier `0.3508`, ECE-u `0.2981`
  - `temperature_scaling_logp`: NLL **`0.4761`**, Brier **`0.2419`**, ECE-u **`0.0604`**
  - `shrinkage_blend`: NLL `0.8896`, Brier `0.3508`, ECE-u `0.2981` (learned `alpha ≈ 0`, confirming underconfidence rather than overconfidence)
- **`dense_lr_c10_bal` (`probability_uncalibrated`):**
  - `identity_probability`: NLL `0.6863`, Brier `0.2967`, ECE-u `0.1499`
  - `temperature_scaling_logp`: NLL **`0.5846`**, Brier **`0.2673`**, ECE-u **`0.0561`**
  - `shrinkage_blend`: NLL `0.6863`, Brier `0.2967`, ECE-u `0.1499`
- **`pt_mlp128_adamw_ln__seed202` (`raw_logit`):**
  - `softmax_reference`: NLL `0.6945`, Brier `0.3161`, ECE-u `0.0972`
  - `temperature_scaling`: NLL **`0.6512`**, Brier **`0.2997`**, ECE-u **`0.0531`**
- **`pt_mlp128__seed202` (`raw_logit`, exploratory):**
  - `softmax_reference`: NLL **`0.5662`**, Brier **`0.2602`**, ECE-u `0.0756`
  - `temperature_scaling`: NLL `0.5707`, Brier `0.2622`, ECE-u `0.0755` (honest negative result: fitting a free temperature added slight estimation variance on an already well-calibrated model)

## 3. Why the Calibrators Learned Opposite Temperature Directions

- **LinearSVC (`T = 0.1089 < 1`):** Hinge-loss decision margins live on a compact scale (roughly `[-1, +1]`), making naive `softmax(s / 1.0)` severely **underconfident**. Dividing by `0.1089` amplifies margins by `~9.2×`, slashing ECE from `0.7678` to **`0.0225`**.
- **Balanced Logistic Regression (`T = 0.3951` sparse, `T = 0.6089` dense):** Regularized One-vs-Rest / balanced class probabilities across 30 classes are dampened (**underconfident**). Power scaling via `temperature_scaling_logp` (`T < 1`) sharpens them into well-calibrated estimates.
- **PyTorch MLP with LayerNorm/AdamW (`T = 1.3329 > 1`):** Classic neural **overconfidence** — dividing logits by `1.33` softens extreme predictions and cuts ECE nearly in half (`0.0972` → `0.0531`).

## 4. Reliability Diagrams (Local Generated SVGs)

Side-by-side before/after out-of-fold reliability diagrams (10 equal-width bins, sample counts labeled per bar) are generated under the ignored local artifact directory:

- `artifacts/calibration_phase8/svm_wordchar_c1_hinge/reliability_diagram.svg`
- `artifacts/calibration_phase8/lr_wordchar_c10_bal/reliability_diagram.svg`
- `artifacts/calibration_phase8/dense_lr_c10_bal/reliability_diagram.svg`
- `artifacts/calibration_phase8/pt_mlp128_adamw_ln__seed202/reliability_diagram.svg`
- `artifacts/calibration_phase8/pt_mlp128__seed202/reliability_diagram.svg`

## 5. Descriptive Non-Supported Calibration Diagnostics (NO OOD Thresholds Yet)

On the `165` non-supported calibration records (`unsupported=67`, `ambiguous=42`, `no_tool=31`, `multi_intent=25`):

| Model | Ref Mean Max Prob | Calibrated Mean Max Prob |
| --- | ---: | ---: |
| `svm_wordchar_c1_hinge` | `0.1025` | `0.7072` |
| `lr_wordchar_c10_bal` | `0.3634` | `0.6491` |
| `dense_lr_c10_bal` | `0.5775` | `0.7354` |
| `pt_mlp128_adamw_ln__seed202` | `0.7411` | `0.6500` |
| `pt_mlp128__seed202`* | `0.6164` | `0.6164` |

**Critical Phase 9 motivation:** After closed-set calibration, **every single model still assigns mean max probability `0.62–0.74` to non-supported requests.** This empirically confirms that closed-set probability calibration is **not** OOD detection and must be paired with explicit Phase 9 OOD/ambiguity checks and abstention policy on the sealed `policy` split.

## 6. Resource & Latency Overhead

| Model | Final Fit Time | Artifact Size | Single Transform Mean |
| --- | ---: | ---: | ---: |
| `svm_wordchar_c1_hinge` | `2.43 ms` | `3,848 B` | `0.0522 ms` |
| `lr_wordchar_c10_bal` | `2.37 ms` | `3,840 B` | `0.0699 ms` |
| `dense_lr_c10_bal` | `2.21 ms` | `3,899 B` | `0.0659 ms` |
| `pt_mlp128_adamw_ln__seed202` | `2.54 ms` | `3,990 B` | `0.0510 ms` |
| `pt_mlp128__seed202`* | `0.23 ms` | `3,918 B` | `0.0553 ms` |

Calibration adds **~0.05–0.07 ms** per query and **<4 KB** on disk — negligible overhead on CPU.

## 7. Known Limitations

1. **7 rare tools (`<10` supported examples in calibration)** are excluded from per-tool calibration reliability claims: `commerce.cancel_order` (8), `commerce.request_refund` (7), `communication.send_email` (9), `documents.archive_document` (6), `finance.create_invoice` (9), `finance.flag_billing_dispute` (8), `support.escalate_ticket` (6).
2. **Closed-set only:** High calibrated probability does not protect against unsupported, ambiguous, multi-intent, or no-tool requests.
3. **Final calibrator refit:** Out-of-fold metrics evaluate cross-fitted calibrators; final saved calibrators are refit on all 454 supported calibration records. Truly independent post-calibration verification waits for sealed `policy`/`test` stages.
4. **Synthetic dataset:** Zero human-authored or human-verified records exist in `dataset-v1.3-draft`.

## 8. Recommended Candidates for Phase 9

1. **`svm_wordchar_c1_hinge` + `temperature_scaling` (`T=0.1089`)** — Best accuracy (`0.8855`), best Macro F1 (`0.8935`), best NLL (`0.3698`), best Brier (`0.1739`), best ECE (`0.0225`), and **zero encoder latency**. Clear primary candidate.
2. **`lr_wordchar_c10_bal` + `temperature_scaling_logp` (`T=0.3951`)** — Strong secondary sparse probabilistic model (`NLL=0.4761`, `ECE=0.0604`, `F1=0.8580`).
3. **`pt_mlp128_adamw_ln__seed202` + `temperature_scaling` (`T=1.3329`)** — Stable neural semantic model providing genuine feature diversity alongside sparse TF-IDF (useful for hybrid/embedding-distance OOD signals in Phase 9).
