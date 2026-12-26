# Phase 6 Technical Report — Frozen Semantic Embeddings & Feature Caching

> **Provisional Draft Notice:** Current cached features correspond to **`dataset-v1.2-draft`** (`6,215` synthetic/AI-assisted records, `0` human-authored, `0` human-verified individual records, `145` `needs_review` [`99` `train`, `11` `dev`, `6` `calibration`, `20` `policy`, `9` sealed `test`], `6,070` `unreviewed`) and **`catalog/tools_v2.json`** (`2.0.0`). Earlier **`dataset-v1.1-draft`** caches (`80` `needs_review` [`36` `train`, `11` `dev`, `5` `calibration`, `19` `policy`, `9` sealed `test`], `6,135` `unreviewed`) remain preserved separately. Only **`train` (`3,705`)** and **`dev` (`616`)** were embedded; **`calibration` (`619`), `policy` (`640`), and `test` (`635`) remain sealed and untouched.**  
> **No Routing-Accuracy Claim:** Phase 6 implements frozen feature extraction, caching, validation, and CPU benchmarking only. Whether these embeddings improve routing quality over classical TF-IDF baselines will be tested fairly in **Phase 7**. Cosine similarities below are **uncalibrated geometric scores, NOT probabilities**.

---

## 1. Selected Model, Revision & Runtime

| Property | Value |
| --- | --- |
| Model ID | `sentence-transformers/all-MiniLM-L6-v2` |
| Base model | `nreimers/MiniLM-L6-H384-uncased` (`BertModel`: 6 layers, 12 heads, hidden 384, intermediate 1536, vocab 30,522) |
| Pinned revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| License | `apache-2.0` |
| Embedding dimension | `384` |
| Output dtype | `float32` (contiguous little-endian NumPy `.npy`, `allow_pickle=False`) |
| Pooling | Attention-masked mean pooling (explicit NumPy implementation matching `1_Pooling/config.json`) |
| Normalization | L2 unit normalization (`2_Normalize` in `modules.json`) |
| Max sequence length | `256` (matches `sentence_bert_config.json`; model `max_position_embeddings` is `512`) |
| Padding mode | Dynamic longest-in-batch (explicitly overrides upstream `tokenizer.json`'s baked-in `padding.length=128` and `truncation.max_length=128`) |
| Runtime | `onnxruntime==1.32.0` (`CPUExecutionProvider` only), `tokenizers==1.0.1`, `huggingface-hub==2.8.0`, `numpy==2.4.6`, `psutil==6.1.1` |
| Artifact files | `onnx/model.onnx` (`90,405,214` B, SHA-256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`), `tokenizer.json` (`466,247` B, SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`) |
| Config spec hash | `bbc20a55a1c9052c0e22ca05315630b7442b6d1a1222768eb196618709a1d662` |
| Total model cache size | `90,873,333` B (`86.66 MiB`) in local gitignored `cache/huggingface/` |

### Runtime Alternatives Compared

| Option | Dry-Run Resolution | Wheel / Install Impact | Decision |
| --- | --- | --- | --- |
| **`onnxruntime` CPU + `tokenizers` + `huggingface-hub`** | 21 packages (`+16` added on top of base+`classical`+`dev`) | `.venv`: `241.22 → 313.37 MiB` (**`+72.15 MiB`**); zero PyTorch/CUDA | **Selected** — smallest reliable CPU-only runtime, explicit pooling/normalization, lowest RAM |
| `transformers` + CPU-only `torch` + `safetensors` | ~40+ packages (110 lines in `uv pip compile`) | `torch` wheel alone `~126 MiB` + heavy transitive graph | **Deferred to Phase 7** (where autograd is genuinely needed for trainable MLP training) |
| `sentence-transformers` (wraps `transformers` + `torch` + `sklearn`) | ~50+ packages (136 lines in `uv pip compile`) | Largest footprint; hides pooling/tokenizer overrides behind high-level defaults | **Rejected for Phase 6** |

> **Implementation note (`tokenizers==1.0.1`):** Upstream `tokenizers 1.0.1` replaced `enable_truncation()`/`enable_padding()` with declarative `Truncation`/`Padding` properties and `.compile()`. `FrozenMiniLMEncoder` supports `tokenizers >= 1.0` natively (with legacy `0.2x` compatibility) and explicitly overrides upstream `tokenizer.json`'s baked-in `length=128` padding/truncation so `max_seq_length=256` works truthfully with dynamic per-batch padding.

---

## 2. Reproducible Feature Cache Format (`artifacts/embeddings/`)

Each cached split directory (`minilm_l6_v2__<dataset_slug>__<split>/`, currently `dataset_v1_2_draft` with preserved `dataset_v1_1_draft` siblings) contains:

- `embeddings.npy` — contiguous `float32` array of shape `(N, 384)` (loaded strictly with `allow_pickle=False`).
- `example_ids.json` — unique example IDs sorted lexicographically matching matrix row order.
- `manifest.json` — schema version (`1.0.0`), dataset version & hash, catalog ID/version/hash, split name & manifest hash, encoder ID/revision/license/file SHA-256/`spec_hash`, tokenizer metadata, token length & truncation stats, matrix norm/finiteness stats, checksums, dependency versions, extraction timing, and review-status counts.

**Integrity & anti-leakage guarantees:**
1. Atomic sibling writes (`.tmp`) + `os.replace()` with cleanup on error/interruption; leftover `.tmp` files fail validation.
2. Strict validation detects checksum mismatches, corrupted manifests, shape/dtype/NaN/Inf/zero-vector/unit-norm violations, stale dataset/catalog/split/`spec_hash`, and missing/extra/duplicate/reordered `example_ids`.
3. `spec_hash` covers embedding-affecting fields (`model_id`, `revision`, `runtime`, filenames, `embedding_dim`, `max_seq_length`, `pooling`, `normalize_embeddings`, `dtype`). Changing runtime-only knobs (`batch_size`, `num_threads`) does not falsely invalidate cached matrices.
4. `encode_records()` strictly calls `extract_model_inputs(record)` (`text` and `context` only). No labels, arguments, provenance, group IDs, template IDs, or split assignments can reach the tokenizer or model.
5. Default Phase 6 split policy permits only `train` and `dev`. `calibration`, `policy`, `test`, and `pilot_test` fail immediately before model loading unless explicitly authorized with `allow_sealed_splits=True` and a non-empty `authorization_reason`.

### Feature Artifact Inventory (`dataset-v1.2-draft` Current + Preserved `dataset-v1.1-draft`)

| Dataset | Split | Shape | Dtype | `embeddings.npy` (B) | Total Dir (B) | `needs_review` / `unreviewed` | Truncated | Extraction Time | `embeddings.npy` SHA-256 |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| **`dataset-v1.2-draft`** | `train` | `[3705, 384]` | `float32` | `5,691,008` (`5.43 MiB`) | `5,753,154` | `99 / 3,606` | `0` | `10,723.8 ms` (`345.5 req/s`) | `2b3378f0c27c76c627d284508058175f8823a51782ed0e237492e2109787705d` |
| **`dataset-v1.2-draft`** | `dev` | `[616, 384]` | `float32` | `946,304` (`0.90 MiB`) | `960,169` | `11 / 605` | `0` | `1,877.6 ms` (`328.1 req/s`) | `b638f1705aecd902ac825a06d3c11be9c4dd0f1a613070490cbaaa0ea1f676ba` |
| `dataset-v1.1-draft` *(preserved)* | `train` | `[3705, 384]` | `float32` | `5,691,008` (`5.43 MiB`) | `5,753,153` | `36 / 3,669` | `0` | `10,229.2 ms` (`362.2 req/s`) | `2b3378f0c27c76c627d284508058175f8823a51782ed0e237492e2109787705d` |
| `dataset-v1.1-draft` *(preserved)* | `dev` | `[616, 384]` | `float32` | `946,304` (`0.90 MiB`) | `960,169` | `11 / 605` | `0` | `1,674.5 ms` (`367.9 req/s`) | `b638f1705aecd902ac825a06d3c11be9c4dd0f1a613070490cbaaa0ea1f676ba` |
| `calibration` / `policy` / `test` | *sealed* | — | — | — | — | *no features extracted* | — | — | — |

Token lengths (identical across `v1.1` and `v1.2` because request text, context, and split IDs are unchanged): `train` `min=5 / p50=21.0 / p95=34.0 / max=47`, `dev` `min=7 / p50=20.0 / p95=35.0 / max=41`.

Because Phase 5.3 never altered request texts, contexts, example IDs, or split memberships, the `v1.2` matrices are **bit-identical** to `v1.1` (`max_abs_diff = 0.0` on both `train` and `dev`, identical `embeddings.npy` SHA-256 and `example_ids.json` ordering). Even so, they live in separate versioned directories with distinct `dataset_version`, `dataset_hash`, `split_manifest_hash`, and `review_status_counts` manifests, and `validate-embeddings` explicitly **rejects `v1.1` caches when checked against `v1.2` hashes** (and vice versa).

Total `artifacts/embeddings/` size: **`13,426,645` bytes (`12.80 MiB`)** (`6,713,323` B for `v1.2` + `6,713,322` B for preserved `v1.1`). All four cached splits verified unit L2 norm (`min=1.0`, `max=1.0`, `mean=1.0`, `std=0.0`), zero non-finite entries, zero zero-vectors, and zero sealed-split caches.

*(Note: The `needs_review` reconciliation between earlier `v1.1` notes (`80` total: `36` `train`, `11` `dev`, `5` `calibration`, `19` `policy`, `9` `test`) and `v1.2` (`145` total: `99` `train`, `11` `dev`, `6` `calibration`, `20` `policy`, `9` `test`) reflects `+65` automated policy-remediation flags added in Phase 5.3 (`+63` `train`, `+1` `calibration`, `+1` `policy`).)*

---

## 3. CPU Performance Benchmarks

Measured sequentially on a CPU-only Windows x64 environment (`CPUExecutionProvider`, `max_seq_length=256`, `dev` sample `n=128`, `single_sample_size=30`, `warmup=3`, `repeats=3`, `local_files_only=True`). Personal hardware identifiers are intentionally excluded from public reports; absolute timings will vary across machines and thermal/background loads.

- **Cold model load (`threads=6`):** `555.4 ms` (`72.36 MiB` → `203.07 MiB` RSS; `244.65 MiB` peak WSet).
- **Warm single-request latency (`threads=6`):** `p50=4.08 ms`, `p95=5.09 ms`, `p99=5.39 ms`, `mean=4.11 ms` (`245.2 req/s`).
- **Peak working set across full batch sweep:** **`260.13 MiB`** (`RSS=258.35 MiB`).

### Batch-Size Sweep (`num_threads=6`, `n=128`)

| Batch Size | Median Total (ms) | ms / Text | Throughput (req/s) |
| ---: | ---: | ---: | ---: |
| 1 | `483.9` | `3.780` | `264.5` |
| 4 | `422.9` | `3.304` | `302.7` |
| 8 | `406.2` | `3.174` | `315.1` |
| **16** | **`357.4`** | **`2.792`** | **`358.2`** |
| 32 | `380.6` | `2.973` | `336.3` |

*(Throughput peaks around `bs=16` here; larger batches incur extra dynamic padding to the longest item in the batch plus worse cache locality.)*

### Thread-Count Sweep (`batch_size=8`, `n=128`)

| Threads | Cold Load (ms) | Single `p50` / `p95` (ms) | Batch `bs=8` Throughput (req/s) | Peak WSet (MiB) |
| ---: | ---: | --- | ---: | ---: |
| 1 | `530.9` | `6.96 / 8.59` | `154.9` | `243.69` |
| 2 | `672.2` | `4.85 / 6.64` | `262.7` | `244.07` |
| 4 | `554.9` | `4.83 / 6.83` | `372.1` | `244.19` |
| **6** | `575.7` | `4.84 / 5.89` | `335.7` | `244.36` |
| 12 | `534.7` | `4.17 / 7.15` | **`393.2`** | `245.36` |

*(Default stays `num_threads=6`: best single-request `p95` tail latency (`5.89 ms`) without oversubscribing logical threads.)*

---

## 4. Illustrative Semantic Similarity Sanity Checks (NOT an Evaluation)

These 8 hand-picked pairs illustrate geometric behavior of raw frozen MiniLM cosine similarities (`uncalibrated`, **not** probabilities or routing accuracy):

| Category | Pair Summary | Cosine Sim | Observation |
| --- | --- | ---: | --- |
| `paraphrase` | Unpaid invoices vs overdue billing statements (Acme) | `0.7438` | Captures lexical paraphrase well |
| `paraphrase` | Payment settle vs transaction cleared/bounced (`PAY-402`) | `0.6554` | Captures synonymy |
| `unrelated_ood` | Overdue invoices vs Tokyo weather forecast | **`0.0233`** | Clear separation from far-OOD |
| `ambiguous_vs_specific` | "Take care of the invoice." vs explicit line items query | `0.5216` | Lower similarity reflects underspecification |
| `negation` | Send reply immediately vs do **not** send yet, draft | `0.5754` | Moderate drop, **still positive** |
| `confusable_pair` | Cancel order before ship vs request refund (`ORD-4821`) | `0.7156` | High overlap on shared entity/domain |
| `hard_negative` | Search invoices vs create invoice (Acme) | **`0.8640`** | Shared entity overwhelms opposite verb! |
| `confusable_pair` | Draft email vs send email (`billing@acme.example`) | **`0.9545`** | Extremely close geometrically despite huge risk gap! |

**Key takeaway for Phase 7:** Raw cosine similarity **cannot** safely separate confusable actions (`draft` vs `send`, `search` vs `create`) that share entities/nouns. Supervised classification heads trained on top of these frozen embeddings (and fair comparison against sparse lexical TF-IDF baselines) are required.

---

## 5. Reproducible Commands

```powershell
# Install base + classical + CPU embedding runtime (zero PyTorch/CUDA)
uv sync --locked --extra classical --extra embeddings

# Inspect pinned config & download/verify revision-pinned ONNX + tokenizer files
uv run toolselect encoder-info --resolve-artifacts --json

# Extract & cache v1.2 train + dev only (cal/policy/test remain sealed)
uv run toolselect extract-embeddings --local-files-only

# Validate integrity, checksums, alignment & compatibility
uv run toolselect validate-embeddings --cache-dir artifacts/embeddings/minilm_l6_v2__dataset_v1_2_draft__train --config configs/embeddings_minilm_l6_v2.yaml --dataset data/v1_2_draft/dataset_v1_2_draft.jsonl --splits data/v1_2_draft/splits/dataset_v1_2_draft_5way_seed42.json --split-name train --catalog catalog/tools_v2.json
uv run toolselect inspect-embeddings --cache-dir artifacts/embeddings/minilm_l6_v2__dataset_v1_2_draft__dev

# Run CPU benchmark + illustrative sanity checks
uv run toolselect benchmark-encoder --local-files-only --dataset data/v1_2_draft/dataset_v1_2_draft.jsonl --splits data/v1_2_draft/splits/dataset_v1_2_draft_5way_seed42.json --split dev --sample-size 128 --batch-sizes 1,4,8,16,32 --illustrative-similarity

# Run real-model integration test (excluded from default lightweight CI)
uv run pytest -m embeddings_model -v
```

---

## 6. Known Limitations & Preparation for Phase 7

1. **Synthetic, unreviewed draft:** `dataset-v1.2-draft` has `0` human-authored or human-verified individual records, `145` `needs_review` items (`136` non-test + `9` sealed `test`), and `6,070` `unreviewed` items. Human review and the independent human challenge set remain pending quality gates.
2. **Logical vs. secret isolation:** Split guards enforce logical isolation inside code, but the synthetic dataset is stored in the local repository — it is not a secretly held-out human benchmark.
3. **No downstream classifier evaluated yet:** Embeddings are cached and verified; supervised accuracy/F1 comparisons against Phase 5.3 classical baselines belong to Phase 7.
4. **Cross-platform CI unexecuted:** Local Windows x64 verified; remote GitHub Actions (including Linux) has not run for Phase 5.3/6 changes.
5. **Phase 7 readiness:** `artifacts/embeddings/minilm_l6_v2__dataset_v1_2_draft__{train,dev}` are ready to feed frozen dense-feature classifiers (Logistic Regression, Linear SVM, and a small CPU-only PyTorch MLP) using the exact same `train`/`dev` splits and `configs/baselines_v1_2.yaml` (`artifacts/experiments_v1_2/`) Phase 5.3 reference baselines.
