# ToolSelect Pilot Dataset Card (`pilot-v0.1`)

> **Honesty notice:** This dataset is **100% synthetic and AI-assisted**, created for Phase 3 pipeline validation and Phase 4 classical baseline experimentation. **Zero examples have been human-authored or independently human-reviewed (`review_status = "unreviewed"`).** It does **not** represent real enterprise traffic, real user error rates, or independently validated ground truth.

---

## 1. Summary & Reproducibility Metadata

| Field | Value |
| --- | --- |
| Dataset version | `pilot-v0.1` |
| Dataset schema version | `1.0.0` |
| Dataset file | `data/pilot/pilot_v0_1.jsonl` (committed: small synthetic pilot) |
| Dataset SHA-256 | `062a39910b86e108625d377f6932d440d0bcebdf7d5613cc785c2c81af116b07` |
| Authoritative catalog | `catalog/tools_v1.json` (`toolselect-enterprise-ops` v`1.0.0`) |
| Catalog SHA-256 | `9e210a32100c99f61d9b2b45ffc762f5abe1bb2ba65d74f73cd9cab2611205ae` |
| Split manifest | `data/pilot/splits/pilot_v0_1_seed42.json` |
| Split manifest SHA-256 | `0dcc880b37d1ac4861be967c39725edff3108596d276df30f820891e722b1b4f` |
| Total records | **900** |
| Unique `group_id` count | **831** |
| Supported tools covered | **30 / 30** (20 examples per tool) |
| Provenance | `ai_assisted_draft`: 831, `paraphrased_from_seed`: 69 |
| Review status | `unreviewed`: 900 |

---

## 2. Intended & Unintended Uses

**Intended uses:**
- Exercising ToolSelect's schema validation, duplicate auditing, and group-aware splitting pipeline.
- Running fair Phase 4 classical baseline comparisons (keyword, TF-IDF + NB / Logistic Regression / Linear SVM).
- Prototyping error analysis on hard negatives, negation, `missing_arguments`, `near_ood`, `far_ood`, `ambiguous`, `multi_intent`, and `no_tool` slices.

**Unintended / forbidden uses:**
- Making production accuracy, safety, or calibration release claims without an independently authored and reviewed test set (Phase 5+).
- Claiming synthetic metrics reflect real enterprise customer language or traffic distributions.
- Treating `expected_arguments` in this pilot as a complete production argument-extraction benchmark.
- Training models on metadata, labels, provenance, or `group_id` fields.

---

## 3. Storage Format Decision

We chose **UTF-8 JSONL** (one self-contained JSON object per line) for `pilot_v0_1.jsonl`, paired with canonical JSON manifests:
- **Why JSONL:** Clean line-oriented Git diffs, streaming-friendly, native support for nested types (`candidate_tools`, `expected_arguments`, `missing_arguments`, `slice_tags`, `context`), zero extra dependencies.
- **Why not single JSON array:** Harder to stream and produces noisier diffs when adding/editing records.
- **Why not CSV:** Loses type fidelity (`null` vs `""`, `bool` vs `int`) and requires fragile escaping for lists/dicts.
- **Why not Parquet:** Requires heavyweight dependencies (`pyarrow`/`fastparquet`), breaks plain-text diffs, and provides no benefit at ~900 rows. Revisit only past ~50k–100k rows.

**Commit policy:** Because `pilot_v0_1.jsonl` is small, fully synthetic, and PII-free, committing it directly ensures deterministic reproduction right after cloning. Future large datasets (~8,400+ rows), raw logs, and cached embeddings will be gitignored or versioned externally.

---

## 4. Schema & Feature-Hygiene Separation

Enforced by `src/toolselect/dataset.py` (`assert_record_fields_partitioned()`):
- **Model inputs (`MODEL_INPUT_FIELDS`):** `text`, `context` (only `text` is populated in pilot v0.1; `context` is `null`).
- **Supervised labels (`LABEL_FIELDS`):** `label_type`, `routing_decision`, `target_tool`, `candidate_tools`, `expected_arguments`, `missing_arguments`.
- **Metadata (`METADATA_FIELDS`):** `example_id`, `schema_version`, `dataset_version`, `catalog_id`, `catalog_version`, `catalog_hash`, `domain`, `difficulty`, `slice_tags`, `confusion_pair`, `contrast_group_id`, `group_id`, `source`, `review_status`, `annotator_confidence`, `notes`.

`extract_model_inputs(record)` returns strictly `{"text": ..., "context": ...}`.

---

## 5. Actual Distribution (`pilot-v0.1`)

*(Generated via `toolselect dataset-stats --splits data/pilot/splits/pilot_v0_1_seed42.json --json` — run that command to verify live values.)*

### By `label_type` / `routing_decision`
| `label_type` | `routing_decision` | Count | Share |
| --- | --- | ---: | ---: |
| `single_tool` | `route` | 500 | 55.6% |
| `missing_arguments` | `needs_arguments` | 100 | 11.1% |
| `unsupported` | `unsupported` | 100 | 11.1% |
| `ambiguous` | `clarify` | 80 | 8.9% |
| `multi_intent` | `multi_intent` | 60 | 6.7% |
| `no_tool` | `no_tool` | 60 | 6.7% |
| **Total** | | **900** | **100.0%** |

- **Supported per tool:** Exactly **20** examples for every one of the 30 catalog tools (25 tools with required parameters have 16 `single_tool` + 4 `missing_arguments`; the 5 tools with `required: []` — `commerce.search_orders`, `finance.get_payment_status`, `finance.search_invoices`, `projects.search_tasks`, `support.search_tickets` — have 20 `single_tool`).
- **Unsupported breakdown:** **65 `near_ood`** across all 6 domains + **35 `far_ood`** (`domain = "out_of_domain"`).

*(Exact per-domain, difficulty, slice, confusion-pair, length, and group stats are stored canonically in `data/pilot/manifest.json`.)*

---

## 6. Grouping, Duplicate Audit & Split Methodology

- **Duplicate prevention (`src/toolselect/dedup.py`):**
  - Explicit normalization: Unicode NFKC, curly quote/dash folding, `casefold()`, negation contraction expansion (`don't` → `do not`), decorative punctuation stripping while keeping IDs/hyphens/underscores, whitespace collapse.
  - Inverted-index character 4-gram Jaccard near-duplicate check (no dense $N \times N$ similarity matrix).
  - **Audit at default `near_dup_threshold=0.78`:** 0 exact duplicates, 0 normalized duplicates, 0 conflicting duplicates, 0 template clusters (`min_size=4`), 175 candidate pairs scored (out of 404,550 possible).
  - **Sensitivity sweep observation:** At `0.70`, the intentional contrastive pair `contrast_email_01` (`draft_email` vs `send_email`, `char4=0.712`, `tok=0.680`) is surfaced and properly classified as `intentional_contrastive_pair`. At `0.60`, one minimal pair (`single_tool` vs `missing_arguments` on `projects.get_sprint_summary`, `char4=0.644`) is surfaced.
- **Splitting (`src/toolselect/splits.py`):**
  - Algorithm: `greedy_stratified_group_assignment_v1` with `seed = 42`.
  - **Why holdout 70/15/15 + K-fold helper:** Locks an untouched `pilot_test` manifest while `assign_group_kfold(..., n_folds=5)` enables lower-variance Phase 4 dev evaluation (since 135 test examples averages only ~3 supported rows per tool). Phase 5 will expand to all 5 distinct roles (`train`, `dev`, `calibration`, `policy`, `test`).
  - **Actual split sizes:**
    - `train`: 630 (0.7000, delta `+0.0000`), 595 groups, 30/30 tools, 6/6 labels
    - `dev`: 135 (0.1500, delta `+0.0000`), 117 groups, 30/30 tools, 6/6 labels
    - `pilot_test`: 135 (0.1500, delta `+0.0000`), 119 groups, 30/30 tools, 6/6 labels
  - Verified zero `example_id` overlap, zero `group_id` overlap, and zero exact/normalized text crossing split boundaries.

---

## 7. Provenance, Review Workflow & Limitations

- **Actual provenance:** Every record is honestly marked `source = "ai_assisted_draft"` (831) or `source = "paraphrased_from_seed"` (69), with `review_status = "unreviewed"` (900). No inter-annotator agreement score exists.
- **Owner review workflow (before trusting labels for Phase 5 claims):**
  1. Run `uv run python -m toolselect audit-dataset --near-dup-threshold 0.65` to inspect borderline pairs.
  2. Manually review records (prioritizing `hard_negative`, `near_ood`, `ambiguous`, `missing_arguments`, and `adversarial`), editing labels/notes as needed and updating `review_status` to `approved`, `corrected`, or `rejected`.
  3. Re-run `validate-dataset --require-all-tools`, `audit-dataset`, and `split-dataset` to regenerate hashes and manifests.
- **Known biases & limitations:**
  1. **Single-generator stylistic artifacts:** All 900 rows came from one AI-assisted authoring session; models may exploit subtle phrasing/punctuation/ID conventions even with zero `group_id` leakage.
  2. **Clean synthetic identifiers:** Entity IDs (`ORD-4821`, `INV-2026-014`, `TKT-4091`, `DOC-312`) follow fairly neat catalog patterns; noisy slice is small relative to real chat logs.
  3. **Single-turn only:** `context` is `null` throughout; multi-turn follow-ups and pronoun resolution are not yet represented.
  4. **Balanced class ratios:** 20 examples/tool is unrealistic compared to Zipfian enterprise traffic (where a few tools dominate).
  5. **Small test variance:** ~3 supported rows per tool in `pilot_test` yields wide per-tool F1 confidence intervals.
  6. **Schema `anyOf` gap:** `finance.get_payment_status` has `required: []` in catalog v1.0.0; its runtime at-least-one-of (`payment_id` or `invoice_id`) rule is deferred to Phase 11.
  7. **No independent challenge set yet:** Real human-authored out-of-distribution test data is required in Phase 5.
  8. **Catalog-usage overlap (Phase 4 audit):** 19 exact normalized matches (`train`: 15, `dev`: 2, `pilot_test`: 2) and 48 near matches (`char4 >= 0.50` or `token >= 0.60`: `train`: 27, `dev`: 11, `pilot_test`: 10) exist between `pilot_v0_1.jsonl` and `catalog/tools_v1.json` usage examples. See `docs/baseline_report_phase4.md` and the read-only review queue `data/pilot/review_sample_seed42.json`.
  9. **Untracked drafting scripts:** The original AI-assisted drafting scratch scripts are not tracked in Git; only the validated JSONL output, hash, and split manifest are reproducible from a clean checkout.

---

## 8. Planned Phase 5 Improvements

- Expand from 900 pilot drafts to ~8,400 reviewed examples with genuine class imbalance realism and broader phrasing diversity.
- Add human-authored, independently written challenge test examples isolated from the generation pipeline.
- Double-annotate confusing pairs, near-OOD, negation, and ambiguity; report real inter-annotator agreement (Cohen's κ) after human passes exist.
- Split cleanly into 5 disjoint roles: `train`, `dev`, `calibration`, `policy`, and `test`.
- Add multi-turn `context` examples where reference resolution genuinely affects routing.
