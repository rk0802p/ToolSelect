# ToolSelect Dataset Card — `dataset-v1.0-draft` (Phase 5 Provisional)

> **Provisional / Unreviewed Notice:** `dataset-v1.0-draft` is **100% synthetic/programmatic and AI-assisted**, with **`human_authored_count = 0`** and **`review_status = "unreviewed"`** for all **6,215** records. The independent human-authored challenge set (`data/challenge/manifest.json`) is **`pending_human_contributions`** (`0` records). Do **not** treat this dataset as human-reviewed ground truth or representative of real enterprise traffic.
>
> The original Phase 3 pilot (`pilot-v0.1`, [docs/dataset_card.md](dataset_card.md)) and Phase 4 provisional baseline report ([docs/baseline_report_phase4.md](baseline_report_phase4.md)) are **preserved unchanged**.

---

## 1. Identity, Hashes & Compatibility

| Field | Value |
| --- | --- |
| Dataset version | `dataset-v1.0-draft` (provisional until human review gates pass) |
| Schema version | `1.1.0` (backward-compatible with `1.0.0` `pilot-v0.1` records) |
| Dataset file | `data/v1_draft/dataset_v1_0_draft.jsonl` (`6,970,302` bytes / `6.65 MiB`) |
| Dataset SHA-256 (canonical) | `6b90c3463fc67f21c9f27d33d7c04787802c57abd6cb35be9ef8f3d944c95ca2` |
| Split manifest | `data/v1_draft/splits/dataset_v1_0_draft_5way_seed42.json` |
| Split manifest SHA-256 | `fe8e4d4edef3ccc918e8ceb35028775f4978519b06c2c21fba491be20e9bfc1d` |
| Catalog compatibility | `toolselect-enterprise-ops` v`1.0.0` (`9e210a32100c99f61d9b2b45ffc762f5abe1bb2ba65d74f73cd9cab2611205ae`) |
| Build config | `configs/dataset_v1.yaml` (`generation_run_id = "build_v1_0_draft_seed42"`, `seed = 42`) |
| Tracking policy | Tracked in Git (`6.65 MiB`) alongside `src/toolselect/dataset_builder.py` so CI validates real snapshot invariants without re-running the ~58 s full audit on every run. |

---

## 2. Actual Size & Distributions (vs. Planning Targets)

The original Phase 5 planning target was *~8,400 examples*, explicitly preferring a smaller higher-diversity dataset over repetitive filler. Actual verified counts in `dataset-v1.0-draft`:

| Category | Actual Count | Notes |
| --- | ---: | --- |
| **Total records** | **6,215** | `1,673` groups, `1,587` connected components |
| `single_tool` | 4,149 | 30/30 catalog tools covered |
| `missing_arguments` | 466 | Only tools with `required_parameters != []` |
| `unsupported` | 640 | `near_ood = 360`, `far_ood = 200`, `adversarial = 80` |
| `ambiguous` | 360 | `target_tool = null`, >= 2 `candidate_tools` |
| `multi_intent` | 300 | `target_tool = null`, >= 2 `candidate_tools` |
| `no_tool` | 300 | Greetings, pure negation, meta-capability, conceptual |
| **Difficulty / slice** | | |
| `standard` | 3,728 | Includes direct, indirect, conversational, prose-wrapped |
| `hard_negative` | 1,393 | Focuses on Phase 4's top confused pairs |
| `near_ood` | 360 | Domain-adjacent unsupported actions |
| `noisy` | 320 | Abbreviations, missing punctuation, light shorthand |
| `adversarial` | 207 | Prompt injection / policy bypass carrying valid underlying labels |
| `far_ood` | 200 | Out-of-domain requests |
| `challenge` | 7 | Imported from `pilot-v0.1` |
| **Word length** | | `min = 1`, `median = 11.0`, `mean = 11.86`, `p95 = 20`, `max = 31` |

### Provenance, Review & Completeness

- **Sources (`source`):** `template_derived = 5,166`, `ai_assisted_draft = 812` (pilot), `programmatic_deterministic = 168` (contrastive minimal pairs), `paraphrased_from_seed = 69` (pilot).
- **Human authorship:** `human_authored_count = 0` (`synthetic_or_non_human_count = 6,215`).
- **Review status:** `unreviewed = 6,215` (0 accepted/approved/corrected).
- **Annotation completeness:** `complete = 422`, `partial_args = 98`, `unannotated_args = 4,095`, `not_applicable = 1,600`. Null argument annotations on `single_tool` rows are explicitly marked `unannotated_args` — **never** converted into `missing_arguments`.
- **Pilot lineage:** `881` pilot records imported with `parent_example_id`; `19` exact catalog-overlap pilot rows **excluded**; `201` evaluation/review-exposed pilot records tagged via `evaluation_exposure`.

---

## 3. Intentional Class Imbalance

To replace the artificial uniform 20/tool pilot distribution, `configs/dataset_v1.yaml` defines a controlled 3-tier synthetic distribution (**not** measured enterprise traffic):

- **Tier A — High frequency (read/search, 8 tools):** `215–250` each (top: `finance.search_invoices = 250`, `commerce.search_orders = 245`, `commerce.get_order_status = 240`).
- **Tier B — Medium frequency (routine ops, 15 tools):** `130–160` each.
- **Tier C — Low frequency (rare/high-risk/admin, 7 tools):** `70–90` each (rarest: `documents.archive_document = 70`, `finance.flag_billing_dispute = 75`, `commerce.request_refund = 75`).
- **Measured ratio:** `max:min = 250 / 70 = 3.5714:1` (min support `70` ensures ~7 examples per rare tool even in 10% splits).
- **Trade-off vs. alternatives:** Uniform hides real-world prior skew; extreme long-tails (e.g., 50:1) leave rare tools with 0–1 rows in 10% evaluation splits. Moderate `3.57:1` skew exposes accuracy-vs-Macro-F1 divergence while preserving per-tool evaluation statistical power. **Zero pre-split oversampling is performed.**

---

## 4. Shortcut Mitigation & Hard Negatives

Informed by Phase 4 development-side error analysis:
- Expanded entity pools remove placeholder monoculture (`example.com`, `acme.example`, `ORD-4821` 15×): **36** companies, **32** people, **24** non-`.example` email domains, **22** varied date styles, randomized non-repeating ID ranges, and prefix-less variants (`order 78214`, `ticket 5510`).
- Removed shared placeholder words (`example`, `subject`, `body`) from email templates that caused Phase 4 `lr_word2_c3` confusions on `draft_email` vs `send_email`.
- Added **12** contrastive minimal pairs per boundary across 7 hard pairs (`draft_email`/`send_email`, `cancel_order`/`request_refund`, `search_orders`/`get_order_status`, `get_invoice_details`/`get_payment_status`, `create_ticket`/`escalate_ticket`, `get_document`/`summarize_document`, `search_tasks`/`update_task_status`), unified atomically via `contrast_group_id`.

---

## 5. Contamination, Duplicate & Threshold-Sweep Audits

Run via `src/toolselect/dedup.py` (character 4-gram inverted index; zero dense O(N²) matrix):

- **Exact / normalized duplicates:** **`0` / `0`** (`has_blocking_issues = false`).
- **Catalog overlap (177 catalog usage examples):** **`0` exact matches** (down from 19 in `pilot-v0.1`!), `66` near matches (`train=38`, `calibration=14`, `policy=7`, `dev=4`, `test=3`).
- **Pilot-to-new overlap (`900` pilot vs `5,334` newly generated):** **`0` exact**, **`0` normalized**, `9` near matches at `0.78`.
- **Template-family grouping impact:** Grouping generated rows by template family (`grp_fam_*`) dropped cross-group same-label near-duplicates at `0.78` from `1,625` (per-row grouping) to **`200`** (and only `16` at `0.85`, `2` at `0.90`).
- **Multi-threshold sweep (`54,758` candidate pairs scored once):**

| Threshold | Total Flagged | Cross-Group Same Label | Cross-Group Conflicting Label |
| ---: | ---: | ---: | ---: |
| `0.50` | 10,253 | 785 | 98 |
| `0.65` | 4,706 | 427 | 0 |
| `0.78` | 1,966 | 200 | 0 |
| `0.85` | 415 | 16 | 0 |
| `0.90` | 68 | 2 | 0 |

---

## 6. Five-Way Component-Aware Split & Role Guards

Algorithm: `greedy_stratified_component_5way_v1` (`seed = 42`, union-find over `group_id`, `contrast_group_id`, and `parent_example_id`).

| Split | Count | Actual Ratio | Groups | Tools Covered | Authorized Role |
| --- | ---: | ---: | ---: | ---: | --- |
| `train` | 3,720 | `0.5986` | 953 | 30/30 | Fit models & learned preprocessors |
| `dev` | 622 | `0.1001` | 196 | 30/30 | Model selection, hyperparams, error analysis |
| `calibration` | 618 | `0.0994` | 193 | 30/30 | Probability calibration only (Phase 8) |
| `policy` | 628 | `0.1010` | 177 | 30/30 | OOD/ambiguity/abstention thresholds (Phase 9) |
| `test` | 627 | `0.1009` | 154 | 30/30 | Frozen final evaluation only (`allow_final_eval=True` + audit log) |

- **Contrastive groups spanning splits:** **`0`** (fixes the 2 spanning pairs in `pilot-v0.1`!).
- **Exposed pilot records in `test`:** **`0`** (all `201` `pilot_test`/`review_sample` records hard-excluded from `test`).
- **Role enforcement:** Implemented in `guard_split_access()` and `load_verified_split_subset()` (`src/toolselect/splits.py`).

---

## 7. Comparability with Phase 4

Phase 4 metrics (`docs/baseline_report_phase4.md`) apply **exclusively** to `pilot-v0.1` (`train+dev` 5-fold CV, `n=510`, uniform 17/tool). **Do not directly compare raw F1/accuracy numbers between `pilot-v0.1` and `dataset-v1.0-draft`** because class priors, template-family grouping, difficulty mix, and sample sizes all changed. Re-run Phase 4 classical baselines on `dataset-v1.0-draft` in future phases for apples-to-apples comparisons against Phase 6/7 models.

---

## 8. Intended Uses, Unsupported Uses & Limitations

- **Intended:** Method development, pipeline testing, classical vs. neural ablations under strict 5-way split isolation, calibration/policy prototyping, and queued human review.
- **Unsupported:** Production deployment claims, safety guarantees, claiming real enterprise accuracy, or substituting for human-authored challenge benchmarks.
- **Key limitations:**
  1. Zero human-authored or human-reviewed examples yet (`review_status = "unreviewed"`).
  2. Programmatic combinatorial wording still shares authorial/stylistic artifacts across splits even with template-family grouping.
  3. Single-turn only (`context = null`).
  4. `annotation_completeness = "unannotated_args"` on new synthetic `single_tool` rows (argument ground truth extraction belongs to Phase 11).
  5. Reproducible assembly ≠ regeneration of original pilot AI draft text from scratch (original pilot scratch scripts were outside the repo).
