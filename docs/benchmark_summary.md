# ToolSelect Consolidated Benchmark Summary (Phases 4–18)

All metrics below are reproduced from verified local experiment reports. **Historical research measurements** (Phases 4–15) are clearly separated from **live local runtime measurements** (Phases 13, 14, 17, 18). All latency/throughput benchmarks were executed on local CPU hardware (single worker, SQLite local file/WAL) and do **not** represent production cloud capacity.

---

## 1. Frozen Held-Out Evaluation (`dataset-v1.3-draft` `test`, Phase 15)

Primary frozen candidate: **`svm_wordchar_c1_hinge`** (`native_sklearn`, `temperature_scaling`, `neg_entropy`, `prune_unused_ood_features=true`).

| Category | Metric | Value | Denominator / Notes |
| --- | --- | ---: | --- |
| Classification | Accuracy | `91.51%` | `test` supported (`n=483`) |
| Classification | Macro F1 | `0.8935` | 95% group-bootstrap CI `[0.8467, 1.0000]` |
| Classification | Top-3 / Top-5 / MRR | `100.0%` / `100.0%` / `0.9527` | `test` supported (`n=483`) |
| Comparative best | `lr_wordchar_c10_bal` Acc / Macro F1 | `93.17%` / `0.9045` | Overlapping 95% CI with SVM; not re-selected post-test |
| Calibration | NLL (before → after) | `2.1924 → 0.3444` | Temperature scaling fitted on `calibration` |
| Calibration | ECE (before → after) | `0.7907 → 0.0486` | `16×` reduction (`n=483`) |
| Calibration | Brier (before → after) | `0.8016 → 0.1345` | `test` supported (`n=483`) |
| OOD Detection | AUROC / FPR@95 / AURC | `0.8921` / `0.5132` / `0.0855` | `test` (`n=635`: `483` sup / `152` non-sup) |
| Selective Prediction | Selective Accuracy | `100.0%` (`208/208`) | Frozen Phase 9 policy thresholds |
| Selective Prediction | Supported / Overall Coverage | `43.1%` / `32.8%` | `208/483` supported, `208/635` total |
| OOD Safety | Test Non-Supported FAR | `0.0%` (`0/152`) | Does not imply universal OOD safety |
| Missing Arguments | Recall / Accuracy | `89.7%` (`52/58`) / `75.4%` | `0/58` routed to execution |
| Retrieval (`test`) | `rank_lr_hybrid_clf` R@1 / R@3 / MRR | `0.8737` / `0.9482` / `0.9138` | Known-tool `test` (`n=483`) |
| Unseen-Tool Holdout | `rank_hgb_desc_only` MRR | `0.8010` | Phase 10 5-fold unseen-tool holdout (separate) |
| Argument Extraction | `deterministic_schema_v1` Oracle F1 | `0.8155` | `dev` only (`0` non-null `expected_arguments` on `test`) |
| Argument Extraction | `weak_bio_logreg` Oracle F1 | `0.7895` | `dev` only (experimental weak supervision) |

## 2. Separate AI-Authored Challenge Benchmark (`n=240`, Phase 15)

| Candidate | Supported Acc | Supported Macro F1 | OOD AUROC | Sup. Cov | Sel. Acc | Non-Sup FAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `svm_wordchar_c1_hinge` *(primary)* | `93.67%` | `0.9353` | `0.8340` | `58.86%` | `89.32%` | `12.20%` (`10/82`) |
| `lr_wordchar_c10_bal` | `93.04%` | `0.9295` | `0.8073` | `32.28%` | `92.59%` | `3.66%` (`3/82`) |
| `dense_lr_c10_bal` | `84.18%` | `0.8389` | `0.6887` | `39.87%` | `79.49%` | `18.29%` (`15/82`) |
| `pt_mlp128_adamw_ln__seed202` | `79.75%` | `0.7947` | `0.7038` | `35.44%` | `80.60%` | `13.41%` (`11/82`) |

## 3. ONNX FP32 Parity (`test` supported, `n=483`, Phase 15)

| Exported Model | `max_abs_diff` | `mean_abs_diff` | Top-1 Agree | Macro F1 | Batch Latency | Binary Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_lr_c10_bal_onnx_fp32` | `7.75e-7` | `9.01e-9` | `100.0%` | `0.855998` | `0.815 ms` | `46,419 B` |
| `pt_mlp128_adamw_ln__seed202__onnx_fp32` | `4.77e-6` | `6.16e-7` | `100.0%` | `0.823359` | `0.674 ms` | `214,820 B` |

## 4. Runtime, Optimization & Protocol Overhead (Phases 13–18)

| Measurement | Context | p50 | p95 | Notes |
| --- | --- | ---: | ---: | --- |
| Phase 14 OOD pruning gain | `dev` (`n=616`) | `8.17×` faster | `-74.7%` RSS | `616/616` exact decision parity |
| FastAPI warm proposal (uninstrumented) | Phase 14 (`native_sklearn`) | `5.27 ms` | `6.39 ms` | `+32.45 MiB` RSS, `207.85 req/s` |
| FastAPI warm proposal (instrumented) | Phase 17 (telemetry + tracing) | `6.30 ms` | `7.86 ms` | `~+1.0 ms` observability overhead (`n=50`) |
| Sandbox authorized read execution | Phase 15 (`n=30`) | `8.83 ms` | `16.24 ms` | `12/12` isolated SQLite invariants passed |
| Feedback persistence | Phase 17 (`n=20`, SQLite WAL) | `10.97 ms` | `18.89 ms` | Redaction + SHA-256 deduplication |
| Atomic bundle activation / rollback | Phase 17 (`SVM ↔ LR`) | `442.22 ms` / `432.32 ms` | — | Checksum verify + lock-protected swap |
| MCP server init / handshake | Phase 18 (`stdio` in-proc) | `634.14 ms` / `2.44 ms` | — | Cold runtime init / protocol handshake |
| MCP `list_tools()` (37 tools) | Phase 18 (`n=10`) | `1.07 ms` | `1.48 ms` | 30 catalog + 7 default meta-tools |
| MCP warm `toolselect_propose_tool` | Phase 18 (`n=30`) | `3.34 ms` | `3.57 ms` | In-process memory stream |
| MCP read-only `toolselect_preview_operation` | Phase 18 (`n=20`) | `7.89 ms` | `10.02 ms` | Via `SandboxExecutor` dry-run |

## 5. Frontend Bundle Optimization (Phase 17)

| Metric | Before Code Splitting | After Route-Based `React.lazy` | Change |
| --- | ---: | ---: | ---: |
| Initial JS chunk (`index-*.js`) | `~785 kB` (`~227 kB` gz) | `347.19 kB` (`98.28 kB` gz) | **`-55.8%`** initial JS |
| Lazy chunk (`EvaluationPage-*.js`) | Bundled in main | `469.61 kB` (`133.74 kB` gz) | Loaded on demand |

## 6. Artifact Footprint

- Primary SVM classifier (`model.joblib`): `3.77 MiB`
- Primary Phase 9 policy directory: `6.89 MiB`
- Phase 10 retrieval index (`index_v2_full`): `351.7 KiB`
- Phase 11 weak BIO slot tagger: `3.44 MiB`
