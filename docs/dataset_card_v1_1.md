# ToolSelect Dataset Card — `dataset-v1.1-draft` (Phase 5.1 Remediated Provisional)

> **Provisional / Human Review Pending:** `dataset-v1.1-draft` fixes Phase 5.1 historical exposure, template-family/near-duplicate leakage, catalog contract gaps (`catalog/tools_v2.json`), and audited semantic label defects from `dataset-v1.0-draft`. It remains **100% synthetic/programmatic and AI-assisted** (`human_authored_count = 0`, `human_reviewed_records = 0`, `needs_review = 80`, `unreviewed = 6,135`). Do **not** treat this draft as human-verified ground truth or production-ready.

---

## 1. Identity & Compatibility

| Field | Value |
| --- | --- |
| Dataset version | `dataset-v1.1-draft` (derived deterministically from `dataset-v1.0-draft`) |
| Schema version | `1.1.0` |
| Dataset file | `data/v1_1_draft/dataset_v1_1_draft.jsonl` (`6,215` rows) |
| Dataset SHA-256 | `4053b3dd339cb78442014055ef7d3be946725571545fda23342ca7484dd919f3` |
| Split manifest | `data/v1_1_draft/splits/dataset_v1_1_draft_5way_seed42.json` |
| Split manifest SHA-256 | `91a5f1dda75a90264088d4f31f45b8081a233c17d158c34667608e06cf65647d` |
| Catalog compatibility | `toolselect-enterprise-ops` v`2.0.0` (`f71daf4031baf149875cd85dcacf2c3650ed1779d56666a523619a615e03ca7b`) |
| Audit trail | `data/v1_1_draft/correction_log.jsonl`, `data/v1_1_draft/near_duplicate_audit.json`, [docs/phase5_1_audit_report.md](phase5_1_audit_report.md) |
| Historical artifacts | `pilot-v0.1`, `dataset-v1.0-draft`, `tools_v1.json`, and Phase 4 experiments are preserved untouched |

---

## 2. Distributions & Readiness Separation

- **Labels:** `single_tool = 3,972`, `missing_arguments = 670`, `unsupported = 640`, `ambiguous = 360`, `no_tool = 300`, `multi_intent = 273`.
- **Class imbalance (`single_tool` + `missing_arguments`, `4,642` rows):** `min = 70` (`documents.archive_document`), `max = 250` (`finance.search_invoices`), `max:min = 3.5714:1`.
- **Routing readiness:** `30/30` tools covered; `provisional` until human review sign-off.
- **Argument-extraction readiness (reported separately):** `complete = 422`, `partial_args = 98`, `unannotated_args = 4,122`, `not_applicable = 1,573`, `argument_schema_error_count = 0` (`520` annotated records validated against `tools_v2.json`).

---

## 3. Five-Way Leakage-Free Partition (`seed = 42`)

Algorithm: `greedy_stratified_component_5way_v2` (union-find over `group_id`, `contrast_group_id`, `parent_example_id`, `template_family_id`, and confirmed near-duplicate `extra_pair_links`).

| Split | Count | Actual Ratio | Delta | Groups | Tools | Labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 3,705 | `0.5961` | `-0.0039` | 1,077 | 30/30 | 6/6 |
| `dev` | 616 | `0.0991` | `-0.0009` | 152 | 30/30 | 6/6 |
| `calibration` | 619 | `0.0996` | `-0.0004` | 151 | 30/30 | 6/6 |
| `policy` | 640 | `0.1030` | `+0.0030` | 170 | 30/30 | 6/6 |
| `test` | 635 | `0.1022` | `+0.0022` | 123 | 30/30 | 6/6 |

Verified invariants: `0` pilot-parent/exposed rows in `test`, `0` template-family crossings, `0` contrast-group crossings, `0` cross-split near-dups (`@0.78`), `0` exact/normalized duplicates, `0` near catalog overlaps in `test`.

---

## 4. Remaining Limitations

1. **Zero human review:** Automated corrections and flags require human review via `data/v1_1_draft/review_batches/v1_1_dev_batch_01.json`.
2. **Pending human challenge set:** `data/challenge/manifest_v2.json` remains `pending_human_contributions` (`0` records).
3. **Synthetic stylistic sharing:** Template-derived data can still share authorial phrasing habits across splits despite template-family isolation.
4. **Unannotated arguments:** `4,122` supported rows remain `unannotated_args` (never fabricated or converted to `missing_arguments`).
5. **Single-turn scope:** `context = null` across all records.
6. **Sandbox execution unverified:** Phase 12 SQLite sandbox does not exist yet, so tool contract consistency against runtime execution handlers remains deferred.
