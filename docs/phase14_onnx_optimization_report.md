# Phase 14 Report — ONNX Inference Optimization, Quantization & Runtime Efficiency

**Status:** Complete (local, uncommitted on `main`)  
**Evaluation Split:** Permitted `dev` (`n=616`, `455` supported; `test`, `pilot_test`, and AI challenge sets remain strictly sealed)  
**Recommended Production Configuration:** `svm_wordchar_c1_hinge` (`native_sklearn`, `temperature_scaling`, `neg_entropy`) with **dependency-aware OOD feature pruning enabled** (`prune_unused_ood_features=True`)

---

## 1. Root-Cause Bottleneck Discovery

Profiling the Phase 13 FastAPI service revealed that the dominant cost (`~41.4 ms` p50, `+128.5 MiB` RSS) was **not** the Linear SVM classifier or Phase 11 argument extraction (`~0.6 ms`), but loading and running the FP32 `all-MiniLM-L6-v2` ONNX encoder solely because `ReferenceSimilarityIndex` contained a cached MiniLM matrix — **even though `svm_wordchar_c1_hinge`'s selected Phase 9 OOD signal is `neg_entropy`, which depends strictly on classifier logits and calibrated probabilities!**

Inspection of all four Phase 9 policy artifacts showed the same pattern:
- `svm_wordchar_c1_hinge` (`neg_entropy`): needs **neither** MiniLM nor `ref_index` (`uncertainty_only_sparse`).
- `lr_wordchar_c10_bal` (`ood_lr_uncertainty`): needs **neither** MiniLM nor `ref_index` (`uncertainty_bundle_sparse`).
- `dense_lr_c10_bal` (`max_calibrated_prob`): needs MiniLM for the classifier only (`classifier_embeddings_only`).
- `pt_mlp128_adamw_ln__seed202` (`neg_entropy`): needs MiniLM for the MLP classifier only (`classifier_embeddings_only`).

---

## 2. Optimization #1 — Dependency-Aware OOD Feature Pruning

Added `OodFeatureDependencies` and `resolve_ood_dependencies()` in `src/toolselect/policy.py`, integrated into `ModelRegistry` (`src/toolselect/api/services.py`). Unknown or hybrid detectors conservatively retain all dependencies.

### Measured Before vs. After (FastAPI `TestClient`, `svm_wordchar_c1_hinge`)

| Metric | Before (`pruning=False`) | After (`pruning=True`) | Change |
| --- | ---: | ---: | ---: |
| `dev` decision agreement (`n=616`) | baseline | **`616/616` (`100.0%`, `max_diff=0.0`)** | Exact |
| Model initialization (`startup_ms`) | `700.6 ms` | **`275.4 ms`** | **2.54× faster** |
| Total cold startup | `1,055.2 ms` | **`603.0 ms`** | **1.75× faster** |
| Process RSS delta | `+128.47 MiB` | **`+32.45 MiB`** | **-74.7% (3.96× less RAM)** |
| `POST /inference/classify` (p50 / p95) | `41.42 / 45.54 ms` | **`4.92 / 6.96 ms`** | **8.41× faster** |
| `POST /inference/propose` (p50 / p95) | `43.07 / 46.70 ms` | **`5.27 / 6.39 ms`** | **8.17× faster** |
| Concurrent `/inference/propose` (4 threads, 40 reqs) | `24.08 req/s` | **`207.85 req/s`** | **8.63× throughput** |

---

## 3. Optimization #2 — ONNX Export & Runtime Abstraction

Added `src/toolselect/inference_runtime.py` with `InferenceRuntimeType`, checksum-verified `OptimizedArtifactManifest`, `export_linear_head_to_onnx()`, `export_pytorch_classifier_to_onnx()`, `quantize_onnx_model_dynamic_int8()`, `OnnxClassifierSession`, and `OptimizedMiniLMEncoder` (reusing `FrozenMiniLMEncoder` tokenization).

> **Key catch during parity testing:** Exporting `dense_lr_c10_bal` (`probability_uncalibrated`) as a raw `Gemm` node emitted negative logits (`min=-5.2959`), which failed Phase 8's log-prob calibrator. Adding a `Softmax(axis=1)` node inside the ONNX graph restored exact output semantics and `1.0` decision parity.

### Exported Classifier Parity & Latency (`dev`, `n=616`, `runs=50`)

| Model & Runtime | Size (bytes) | `max_abs_diff` | Top-1 Agree | Macro F1 (sup.) | Single p50 (ms) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dense_lr_c10_bal` native sklearn | `48,459` | — | — | `0.832164` | `0.2277` | Reference |
| `dense_lr_c10_bal` **ONNX FP32** | `46,419` | `6.6e-7` | **`1.0000`** | **`0.832164`** | **`0.0166`** (**13.7×**) | **Approved** |
| `pt_mlp128_adamw_ln__seed202` native PyTorch | `216,277` | — | — | `0.820234` | `0.2013` | Reference |
| `pt_mlp128_adamw_ln__seed202` **ONNX FP32** *(dir: `pt_mlp128_onnx_fp32`)* | `214,820` | `4.77e-6` | **`1.0000`** | **`0.820234`** | **`0.0227`** (**8.9×**) | **Approved** |
| `pt_mlp128_adamw_ln__seed202` ONNX INT8 (dynamic) *(dir: `pt_mlp128_onnx_int8`)* | `58,017` | `0.3539` | `0.9951` | `0.817820` | `0.0222` | **Rejected** (no speed gain over FP32, slight F1 drop) |

---

## 4. Optimization #3 — MiniLM Dynamic INT8 Quantization (Preserved Negative Result)

Quantized `all-MiniLM-L6-v2` (`1110a243...`) into a separate artifact (`artifacts/optimization_phase14/minilm_l6_v2_int8_dynamic/`); original cached FP32 weights were left untouched.

| Metric | MiniLM FP32 (`t=4`) | MiniLM INT8 dynamic (`t=4`) | Delta |
| --- | ---: | ---: | ---: |
| Model binary size | `86.22 MiB` (`90,405,214 B`) | **`21.84 MiB`** (`22,903,734 B`) | **-74.67%** |
| Single query (`bs=1`, p50) | `4.6478 ms` | **`2.7723 ms`** | **1.68× faster** |
| Batch (`bs=8`, p50) | `26.2337 ms` | **`18.0970 ms`** | **1.45× faster** |
| Embedding cosine sim (`n=128`) | `1.0000` | mean `0.9550` / min `0.9177` / p5 `0.9361` | **Drift** |
| Downstream `pt_mlp128` top-1 agree | `1.0000` | **`0.9141`** (`8.59%` disagreement!) | **REJECTED** |
| Downstream `cal_prob_max_abs_diff` | `0.0000` | **`0.4661`** | **REJECTED** |

**Why rejected:** Without retraining/recalibrating downstream classifiers on quantized embeddings, un-recalibrated dynamic INT8 MiniLM degrades routing agreement by `8.59%` and breaks Phase 8 calibration assumptions.

---

## 5. Selected Production Inference Configuration

| Property | Choice |
| --- | --- |
| Primary serving policy | `svm_wordchar_c1_hinge` + `temperature_scaling` + `neg_entropy` |
| Runtime | `native_sklearn` with `prune_unused_ood_features=True` (`uncertainty_only_sparse`) |
| Latency / Memory | **`5.27 ms` p50** full proposal, **`+32.45 MiB` RSS**, **`207.85 req/s`** (4 threads) |
| Parity | **`100.0%`** exact agreement with unpruned Phase 9 policy (`max_score_diff=0.0`) |
| Secondary approved ONNX heads | `dense_lr_onnx_fp32` (`0.0166 ms`), `pt_mlp128_adamw_ln__seed202__onnx_fp32` (`0.0227 ms`, dir `pt_mlp128_onnx_fp32`) |

*Dependency note:* Added optional `optimization` extra (`onnx==1.24.0`, `3.0 MiB` wheel). Production sparse API serving does **not** require `onnx` or `torch`.

---

## 6. Known Limitations & Phase 15 Readiness

- Quantization warnings noted that `onnxruntime` recommends graph pre-processing (`quant_pre_process`) before INT8 quantization; static QDQ quantization with train-only calibration was not run and remains optional future research.
- Sealed `test`, `pilot_test`, and AI-authored challenge sets remain untouched.
- **Readiness:** Phase 14 is complete and ready for **Phase 15** (frozen final evaluation, robustness, ablations, and published measured results).
