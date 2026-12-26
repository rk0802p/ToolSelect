# Phase 10 Report — Semantic Tool Retrieval, Learned Ranking & Dynamic Catalog

> **Status:** Complete (provisional experimental evaluation on frozen `dataset-v1.3-draft`, `dev` split).  
> **Sealed partitions:** `test`, `pilot_test`, and the AI-authored challenge benchmark remain strictly untouched.  
> **Safety invariant:** All retrieval and ranking scores are explicitly marked `is_probability=False` / `scores_are_probabilities=False`, and all outputs emit `execution_authorized=False`.

---

## 1. Scope & Artifacts

- **Config:** `configs/retrieval_v1_3.yaml`
- **Modules:** `src/toolselect/retrieval.py`, `src/toolselect/ranker.py`, `src/toolselect/phase10_experiments.py`
- **Tests:** `tests/test_phase10_retrieval.py` (`9 passed in 3.47s`)
- **Output directory:** `artifacts/retrieval_phase10/` (gitignored)
  - `phase10_comparison.json` (suite runtime `47.84s`, peak RSS `514.4 MiB`)
  - `index_v2_full/` (`360,173` bytes; `30` active tools, `full_catalog` representation, `384`-d MiniLM embeddings, manifest checksum `882157826a7a57f135234f1620cee804a1601ed92ba7c6ff425daa4535ffc828`)
  - `rankers/` (`6` serialized pairwise rankers, `3.2 KiB`–`83.1 KiB` each)
  - `dynamic_overlay_fixture/` (`3` added, `1` updated, `1` disabled tool overlay; base catalog unmutated)

---

## 2. Retrieval Baselines on `dev` (`n=455` supported requests)

| Method | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.5341 | 0.7780 | 0.8967 | 0.9670 | 0.6802 | 0.7254 |
| `tfidf_word` | 0.5099 | 0.7802 | 0.8879 | 0.9626 | 0.6636 | 0.7104 |
| `tfidf_char` | 0.5868 | 0.7846 | 0.8769 | 0.9648 | 0.7135 | 0.7433 |
| **`tfidf_wordchar`** | **0.6154** | 0.8044 | **0.9143** | **0.9670** | **0.7354** | **0.7724** |
| `keyword` | 0.5956 | **0.8593** | 0.8945 | 0.9648 | 0.7258 | 0.7599 |
| `minilm_dense` | 0.4813 | 0.6923 | 0.8132 | 0.8989 | 0.6173 | 0.6527 |
| `hybrid_linear` | 0.5758 | 0.8198 | 0.8901 | 0.9516 | 0.7116 | 0.7481 |
| `rrf_lexical_semantic` | 0.5626 | 0.8286 | 0.8901 | 0.9626 | 0.7055 | 0.7430 |

**Negative result preserved:** Zero-shot frozen `minilm_dense` cosine similarity (`R@1=0.4813`, `MRR=0.6173`) underperformed every lexical baseline on catalog-only retrieval, likely because domain-specific enterprise tool descriptions share overlapping vocabulary (e.g., `documents.*` and `finance.*`) without fine-tuning. `rrf_lexical_semantic` achieved a top-10 candidate generation ceiling of `R@10=0.9626` (`3.74%` miss rate).

---

## 3. Representation Strategy Ablation (`dev` MRR)

| Strategy | `bm25` | `minilm_dense` | `rrf_lexical_semantic` |
| --- | ---: | ---: | ---: |
| `id_name_desc` | 0.6327 | 0.5863 | 0.6964 |
| `structured_core` | 0.7625 | 0.6179 | **0.7244** |
| `full_catalog` | 0.6802 | 0.6173 | 0.7055 |
| `full_with_examples` | **0.7773** | **0.6280** | 0.7239 |

Adding capabilities, parameters, and examples substantially improved BM25 (`0.6327` → `0.7773`), whereas `full_catalog` diluted BM25 slightly due to longer negative-example text.

---

## 4. Learned Pairwise Rankers (`dev`, top-10 candidate reranking)

| Ranker | Features | Size (bytes) | CV MRR | R@1 | R@3 | R@5 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_hgb_desc_only` | 24 | 80,326 | 0.7859 | 0.7011 | 0.8901 | 0.9363 | 0.8039 | 0.8326 |
| `rank_lr_desc_only` | 24 | 3,275 | 0.7905 | 0.6725 | 0.9077 | 0.9407 | 0.7912 | 0.8252 |
| `rank_ridge_desc_only` | 24 | 3,160 | 0.7744 | 0.6462 | 0.8747 | 0.9407 | 0.7681 | 0.8075 |
| `rank_hgb_hybrid_clf` | 27 | 83,120 | 0.8874 | 0.8615 | 0.9473 | 0.9626 | 0.9082 | 0.9205 |
| `rank_lr_hybrid_clf` | 27 | 3,403 | 0.8797 | 0.8659 | 0.9604 | 0.9604 | 0.9128 | 0.9233 |
| **`rank_ridge_hybrid_clf`** | 27 | 3,288 | 0.8732 | **0.8681** | **0.9604** | 0.9604 | **0.9135** | **0.9238** |

Hybrid classifier-augmented rankers stay strictly closed-set (requiring the classifier's per-tool scores), while `*_desc_only` rankers support arbitrary unseen/dynamic tools.

---

## 5. Unseen-Tool 5-Fold Holdout & Leave-One-Domain-Out

Zero-shot / description-only evaluation (held-out tool IDs excluded from all ranker training pairs and scalers):

| Method | R@1 | R@3 | R@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| `bm25` | 0.5341 | 0.7780 | 0.8967 | 0.6802 |
| `minilm_dense` | 0.4813 | 0.6923 | 0.8132 | 0.6173 |
| `rrf_lexical_semantic` | 0.5626 | 0.8286 | 0.8901 | 0.7055 |
| `hybrid_linear` | 0.5758 | 0.8198 | 0.8901 | 0.7116 |
| `rank_ridge_desc_only` | 0.6396 | 0.8286 | 0.8747 | 0.7485 |
| `rank_lr_desc_only` | 0.6857 | 0.8725 | 0.9033 | 0.7857 |
| **`rank_hgb_desc_only`** | **0.7099** | **0.8725** | **0.9121** | **0.8010** |

Leave-one-domain-out MRR (`rank_lr_desc_only` vs `rrf_lexical_semantic` vs `minilm_dense`):

| Domain | `minilm_dense` | `rrf_lexical_semantic` | `rank_lr_desc_only` |
| --- | ---: | ---: | ---: |
| `commerce` | 0.6602 | 0.6399 | **0.7653** |
| `communication` | 0.6386 | **0.7218** | 0.6891 |
| `documents` | 0.4171 | 0.4669 | **0.6282** |
| `finance` | 0.7189 | 0.8379 | **0.9342** |
| `projects` | 0.7425 | 0.8499 | **0.8760** |
| `support` | 0.5217 | 0.7088 | **0.7560** |

`documents` remains the hardest domain across all methods due to overlapping vocabulary across `get_document`, `search_documents`, `summarize_document`, `create_document`, and `archive_document`.

---

## 6. Dynamic Catalog Overlay & Phase 9 Integration

- **Dynamic overlay fixture:** Added 3 tools (`finance.export_ledger_csv`, `support.reopen_ticket`, `projects.archive_milestone`), updated 1 (`finance.search_invoices`), disabled 1 (`documents.archive_document`).
  - `base_catalog_mutated=False`, `disabled_tool_in_active_index=False`, `reused_embeddings=28`, `newly_encoded_tools=4`.
  - Incremental vs full rebuild max abs embedding diff: `1e-08`.
  - Fixture retrieval on new tools (`n=6`): `R@1=1.0`, `MRR=1.0` (small synthetic fixture; not a broad generalization claim).
- **Frozen Phase 9 integration (`dev`, `n=616`, thresholds NOT retuned):**
  - Classifier-only Phase 9 policy: `route=241`, `abstain=375`, supported coverage `0.4440`, selective accuracy `0.8008`, non-supported FAR `0.2422`.
  - Classifier-first retrieval fallback: of `253` abstained supported requests, `209` (`82.61%`) have the true tool inside RRF top-5 without overriding abstention to `route`.
  - Diagnostic OOD AUROC of retrieval signals alone is weak (`top1_rrf=0.5381`, `top1_minilm_sim=0.5237`, `minilm_margin=0.5200`, `clf_retriever_agreement=0.5815`).

---

## 7. CPU Latency & Storage Benchmarks (warm in-memory, `runs=15`, `warmup=2`)

| Pipeline | Cold load (ms) | Retrieval-only p50 / p95 (ms) | Live E2E w/ MiniLM p50 / p95 (ms) | Index + Ranker (bytes) | RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `retrieval:rrf_lexical_semantic` | 573.20 | 2.114 / 2.403 | 7.060 / 7.927 | 360,173 | 259.68 |
| `retrieval+ranker:rank_lr_desc_only` | 546.13 | 4.599 / 4.928 | 8.868 / 9.807 | 363,448 | 260.55 |

---

## 8. Limitations & Handoff to Phase 11

- Zero-shot MiniLM embeddings alone are weaker than lexical TF-IDF/BM25 for catalog-only tool retrieval.
- Retrieval scores are ranking scores, not calibrated probabilities; agreement gating diagnostics do not replace Phase 9 OOD policy.
- Dynamic overlay fixture (`n=6`) validates mechanics, not production-scale unseen-tool accuracy.
- Phase 11 builds schema-driven **argument extraction, normalization, validation, and missing-argument clarification** on top of the frozen Phases 9–10 routing stack while preserving `execution_authorized=False`.
