# ToolSelect Phase 5.1 Remediation & Verification Audit Report

> **Scope:** Dataset quality, historical exposure remediation, template/paraphrase leakage elimination, semantic label correction, catalog contract consistency (`tools_v2.json`), strict argument schema validation, automated pilot review inspection, dev review batch export, and neutral challenge brief preparation.  
> **Honesty notice:** Zero records are human-authored or human-verified. All corrections in `data/v1_1_draft/correction_log.jsonl` carry `reviewer_kind = "automated_audit"` and `human_verified = false`. Phase 6 (embeddings/neural models) has **not** been started.

---

## 1. Before / After Defect Summary (`dataset-v1.0-draft` → `dataset-v1.1-draft`)

| Defect / Metric | Phase 5 (`dataset-v1.0-draft`) | Phase 5.1 (`dataset-v1.1-draft`) | Status |
| --- | ---: | ---: | --- |
| Catalog version / contract fixes | `tools_v1.json` (`1.0.0`, 6 contract gaps) | `tools_v2.json` (`2.0.0`, schema `1.1.0`, all 6 fixed) | Resolved (`tools_v1.json` preserved) |
| Test records with `parent_example_id` (pilot lineage) | 77 (`62` train, `15` dev) | **0** | Resolved |
| Historically exposed records in `test` | 77 (`52` CV + `25` diagnostic) | **0** (`822` units / `921` rows excluded) | Resolved |
| Template families spanning `>1` split | 24 (`19` train–test) | **0** | Resolved |
| Contrastive groups spanning `>1` split | 0 | **0** | Verified |
| Cross-group same-label near-dups (`@0.78`) crossing splits | 128 (`17` train–test, `26` test–other) | **0** | Resolved |
| Exact / normalized duplicates | 0 / 0 | **0 / 0** | Verified |
| Near catalog overlaps in `test` | 3 (`66` total) | **0** (`66` total: `train=47`, `policy=9`, `cal=5`, `dev=5`) | Improved |
| Semantic label corrections logged (`correction_log.jsonl`) | — | **252 corrected**, **48 flagged `needs_review`** (`300` total) | Audited (needs human sign-off) |
| Annotated argument schema errors | unchecked (`format`/`pattern`/`anyOf`) | **0** across `520` annotated records | Validated |
| Human verdicts completed / Cohen's κ | 0 / `null` | **0 / `null`** | Pending owner/human review |
| Human-authored challenge records | 0 (`pending_human_contributions`) | **0 (`pending_human_contributions`)** | Pending contributors |

---

## 2. Phase 5.1A — Historical Evaluation Exposure

- **Root cause reproduced:** `_load_pilot_with_lineage()` only tagged `pilot_v0_1:pilot_test` and `pilot_v0_1:review_sample`. All `62` `pilot_train` and `15` `pilot_dev` rows imported into the new `test` split (`52` supported Phase 4 CV + `25` Phase 4 closed-set diagnostic) carried `evaluation_exposure = []`.
- **Fix:** Added `HISTORICAL_EXPOSURE_MARKERS`, `is_historically_exposed()`, and transitive `propagate_historical_exposure()` in `src/toolselect/splits.py`. Tagged all pilot rows with `pilot_v0_1:<split>`, `pilot_v0_1:review_sample` (when applicable), `phase4:cv_train_dev`, and `phase4:diagnostic_eval`. Excluded every connected component containing any exposed record from `test` (`822` components / `921` rows excluded).
- **Regression check:** `verify_split_manifest(..., check_exposure_isolation=True)` now rejects any historical marker inside `test`.

---

## 3. Phase 5.1B — Template-Family & Paraphrase Leakage

- **Root cause reproduced:** `adv_sup:*` and `contrast:*` families used per-row / per-pair `group_id`s, so `24` `template_family_id`s spanned multiple splits (`19` across `train` and `test`). Of `200` cross-group same-label near-dup pairs (`@0.78`), `104` were `adv_sup<->adv_sup` and `82` were `contrast<->contrast` (same template family!), plus `7` `near_ood<->pilot`, `1` `far_ood<->pilot`, `5` `contrast<->tpl`, and `1` `contrast<->pilot`.
- **Fix:** Extended `build_group_components()` (`src/toolselect/dedup.py`) with `include_template_families=True` and `extra_pair_links`. Full per-pair report written to `data/v1_1_draft/near_duplicate_audit.json`. Rebuilt 5-way split (`greedy_stratified_component_5way_v2`, `seed=42`).
- **Result:** `0` template-family crossings, `0` contrast-group crossings, `0` cross-split near-dup pairs (`@0.78`), and `30/30` tools + `6/6` labels covered in every split.

---

## 4. Phase 5.1C — Semantic Label Corrections (`data/v1_1_draft/correction_log.jsonl`)

| Issue Code | Count | Action |
| --- | ---: | --- |
| `5.1C_A_status_explicitly_stated` (`miss:projects.update_task_status:1`) | 9 | Removed `'status'` from `missing_arguments` |
| `5.1C_B_status_explicitly_stated` (`miss:support.update_ticket_status:1`) | 7 | Removed `'status'` from `missing_arguments` |
| `5.1C_C_schedule_missing_tz_or_fields` | 104 | Relabeled `single_tool` → `missing_arguments` (`channel`/`recipient`/`message`/`send_at` per template) |
| `5.1C_C_schedule_date_only_missing_tz` | 5 | Added `'send_at'` to `missing_arguments` |
| `5.1C_D_ticket_note_missing_content` (`tpl:support.add_ticket_note:2`) | 14 | Relabeled → `missing_arguments` (`['note']`) |
| `5.1C_D_ticket_note_vague_reference` (`tpl:support.add_ticket_note:8`) | 4 | Flagged `needs_review` + uncertainty note |
| `5.1C_E_create_task_supports_assignee` (`mi:7`) | 27 | Relabeled `multi_intent` → `single_tool` (`projects.create_task`) |
| `5.1C_F_invoice_missing_line_items` | 20 | Relabeled → `missing_arguments` (`['line_items']`) |
| `5.1C_F_invoice_line_items_and_currency_conflict` | 32 | Relabeled → `missing_arguments` (`['line_items']`) + flagged `needs_review` |
| `5.1C_F_invoice_currency_conflict` | 6 | Flagged `needs_review` + uncertainty note (qty + unit_price present) |
| `5.1C_G_archive_missing_reason` | 10 | Relabeled → `missing_arguments` (`['reason']`) |
| `5.1C_G_archive_weak_reason` | 12 | Flagged `needs_review` + uncertainty note |
| `5.1C_G_draft_email_missing_body` | 13 | Relabeled → `missing_arguments` (`['body']`) |
| `5.1C_G_escalate_unsupported_queue` (`on_call`) | 26 | Flagged `needs_review` + uncertainty note |
| `5.1C_G_sprint_summary_missing_project_id` | 11 | Relabeled → `missing_arguments` (`['project_id']`) |

*(Note: 38 `finance.create_invoice` records matched multi-currency detection across USD/EUR/GBP/INR/CAD, including 32 without structured `line_items` and 6 with qty+unit_price. Conflicting currencies and `'on_call'` escalation targets were never rewritten or fabricated.)*

---

## 5. Phase 5.1D & 5.1E — Catalog Contract v2 & Argument Validation

- Preserved `catalog/tools_v1.json` (`9e210a32100c99f61d9b2b45ffc762f5abe1bb2ba65d74f73cd9cab2611205ae`).
- Released `catalog/tools_v2.json` (`schema_version = "1.1.0"`, `catalog_version = "2.0.0"`, hash `f71daf4031baf149875cd85dcacf2c3650ed1779d56666a523619a615e03ca7b`):
  1. `finance.get_payment_status`: added `anyOf: [{"required": ["invoice_id"]}, {"required": ["payment_id"]}]`.
  2. `commerce.request_refund`: replaced amount-less full-refund positive example with explicit amount `$84.50 USD`.
  3. `support.escalate_ticket`: aligned wording strictly to the 4 enum queues (`tier_2`, `tier_3`, `security`, `billing_specialist`).
  4. `communication.search_messages`: added optional `recipient` and `date_to`.
  5. `support.search_tickets`: added optional `created_from` and `created_to`.
  6. `commerce.search_orders` & `finance.search_invoices`: added optional `max_amount`.
- Implemented shared `validate_value_against_parameter_schema()` & `validate_arguments_against_schema()` in `src/toolselect/catalog.py` enforcing required fields, `anyOf`, strict types (`bool` ≠ `int`), enums, regex patterns, real calendar `date`, timezone-aware `date-time`, `email`, min/max bounds, string/array lengths, nested objects, and `additionalProperties: false`.
- Added `compute_readiness_summary()` separating routing readiness from argument-extraction readiness (`complete=422`, `partial_args=98`, `unannotated_args=4,122`, `not_applicable=1,573`, `schema_errors=0`).

---

## 6. Phase 5.1F & 5.1G — Review Queues & Challenge Set Preparation

- `data/v1_1_draft/pilot_review_inspection.json/.md`: automated inspection of the 100-item pilot queue (`85` train/dev + `15` strictly isolated `pilot_test` items; `0` human verdicts completed).
- `data/v1_1_draft/review_batches/v1_1_dev_batch_01.json/.md`: 120-item dev-side review queue built from the corrected split (`test` excluded, `30/30` tools covered, all verdicts `pending`).
- `data/challenge/contributor_brief.md` & `data/challenge/manifest_v2.json`: neutral contributor brief exported from `tools_v2.json` with zero training examples; `status = "pending_human_contributions"`, `0` human-authored records.

---

## 7. Preserved Historical Evidence

- `catalog/tools_v1.json`: `9e210a32100c99f61d9b2b45ffc762f5abe1bb2ba65d74f73cd9cab2611205ae`
- `data/pilot/pilot_v0_1.jsonl`: `062a39910b86e108625d377f6932d440d0bcebdf7d5613cc785c2c81af116b07`
- `data/pilot/splits/pilot_v0_1_seed42.json`: `0dcc880b37d1ac4861be967c39725edff3108596d276df30f820891e722b1b4f`
- `data/v1_draft/dataset_v1_0_draft.jsonl`: `6b90c3463fc67f21c9f27d33d7c04787802c57abd6cb35be9ef8f3d944c95ca2`
- `data/v1_draft/splits/dataset_v1_0_draft_5way_seed42.json`: `fe8e4d4edef3ccc918e8ceb35028775f4978519b06c2c21fba491be20e9bfc1d`
- `artifacts/experiments/*` (Phase 4 runs): untouched.
