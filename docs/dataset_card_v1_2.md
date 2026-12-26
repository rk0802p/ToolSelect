# ToolSelect Dataset Card — `dataset-v1.2-draft` (Phase 5.3 Policy-Reconciled Provisional)

> **Provisional / Human Review Pending:** `dataset-v1.2-draft` applies the 13 owner-ratified Phase 5.3 annotation policies, 21 authorized automated amendment candidates, and 3 owner policy case dispositions to non-test splits of `dataset-v1.1-draft`. It remains **100% synthetic/programmatic and AI-assisted** (`human_authored_records = 0`, `human_verified_individual_records = 0`, `needs_review = 145`, `unreviewed = 6,070`). **Do not treat this draft as human-verified ground truth or production-ready.**

---

## 1. Identity & Lineage

| Field | Value |
| --- | --- |
| Dataset version | `dataset-v1.2-draft` (derived deterministically from `dataset-v1.1-draft`) |
| Schema version | `1.1.0` (unchanged; structured caveats stored in `sidecar_metadata.jsonl`) |
| Parent dataset | `dataset-v1.1-draft` (`4053b3dd339cb78442014055ef7d3be946725571545fda23342ca7484dd919f3`) — preserved untouched |
| Parent split manifest | `data/v1_1_draft/splits/dataset_v1_1_draft_5way_seed42.json` (`91a5f1dda75a90264088d4f31f45b8081a233c17d158c34667608e06cf65647d`) — preserved untouched |
| Dataset file | `data/v1_2_draft/dataset_v1_2_draft.jsonl` (`6,215` rows, `7,064,541` bytes) |
| Dataset SHA-256 | `2ebb8a48b88ffd6cef0692abd5abaa706c4b8629ef65e9b702f6410a9a339a0d` |
| Split manifest | `data/v1_2_draft/splits/dataset_v1_2_draft_5way_seed42.json` (exact `split_example_ids` preserved) |
| Split manifest SHA-256 | `d0a3ec21ef114f29f3aec556e382555698af5f30cfe64e2a79f25b016e57310c` |
| Catalog compatibility | `toolselect-enterprise-ops` v`2.0.0` (`f71daf4031baf149875cd85dcacf2c3650ed1779d56666a523619a615e03ca7b`) |
| Remediation config | `configs/remediation_v1_2.yaml` (self-contained; cross-checked against local audit artifacts) |
| Audit & sidecar logs | `data/v1_2_draft/correction_log.jsonl`, `data/v1_2_draft/policy_decisions_log.jsonl`, `data/v1_2_draft/sidecar_metadata.jsonl`, `data/v1_2_draft/near_duplicate_audit.json`, `data/v1_2_draft/manifest.json` |
| Historical artifacts | `pilot-v0.1`, `dataset-v1.0-draft`, `dataset-v1.1-draft`, `tools_v1.json`, `tools_v2.json`, Phase 4 (`artifacts/experiments/`), and Phase 5.2 (`artifacts/experiments_v1_1/`) preserved untouched |

---

## 2. Phase 5.3 Remediation Summary

- **Modified non-test records:** `185` (`train = 127`, `dev = 27`, `policy = 20`, `calibration = 11`, `test = 0`).
- **Text/context/ID/group/split preservation:** `100%` identical across all `6,215` records; `0` records moved across splits.
- **Provenance breakdown (`correction_log.jsonl`, `185` entries):**
  - `automated_rule_remediation`: `184` (includes all `21` authorized amendment candidates and family-wide policy applications)
  - `project_owner_policy_decision`: `1` (`v1_001490`; plus `2` `policy_retained` decisions logged in `policy_decisions_log.jsonl`: `v1_004576`, `v1p_ex_000709`)
  - `accepted` / `approved` / `corrected` human-verified records: **`0`**
- **Sidecar metadata (`sidecar_metadata.jsonl`):** `273` non-test records (`pre_execution_clarification = 167`, `step_assessments = 50`, `unsupported_suboperations = 64`, `unresolved_constraints = 132`, `argument_caveats = 201`).
- **Qualifier-only `on-call` expressions preserved:** `5` (`support.escalate_ticket` rows pairing valid catalog v2 enums with `"on-call"`).

### Label-Type Changes (`v1.1` → `v1.2`)

| Label Type | `dataset-v1.1-draft` | `dataset-v1.2-draft` | Delta |
| --- | ---: | ---: | ---: |
| `single_tool` | 3,972 | 3,956 | `-16` |
| `missing_arguments` | 670 | 670 | `0` (`-27 -1 +28`) |
| `unsupported` | 640 | 673 | `+33` |
| `ambiguous` | 360 | 350 | `-10` |
| `no_tool` | 300 | 300 | `0` |
| `multi_intent` | 273 | 266 | `-7` |

### Exact Label Transitions (`185` Modified Records)

`missing_arguments -> missing_arguments` (`43`), `ambiguous -> ambiguous` (`36`), `single_tool -> missing_arguments` (`28`), `missing_arguments -> single_tool` (`27`), `single_tool -> unsupported` (`25`), `ambiguous -> single_tool` (`10`), `single_tool -> single_tool` (`8`), `multi_intent -> unsupported` (`7`), `missing_arguments -> unsupported` (`1`).

---

## 3. Readiness Separation & Class Imbalance

- **Routing readiness:** `30/30` tools covered (`supported = 4,626`, `non_supported = 1,589`); `status = ready_for_provisional_routing_experiments` (`human_reviewed_records = 0`, `needs_review = 145`, `unreviewed = 6,070`).
- **Argument-extraction readiness (separate):** `complete = 426`, `partial_args = 108`, `unannotated_args = 4,092`, `not_applicable = 1,589`, `annotated_records_validated = 534`, `argument_schema_error_count = 0`, `strict_missing_partition_errors = 0`.
- **Class imbalance (`single_tool` + `missing_arguments`, `4,626` rows):** `min = 69` (`support.escalate_ticket`), `max = 250` (`finance.search_invoices`), `max:min = 3.6232:1`.
- **Concentration note (`P-ROLLUP` Option A2):** All `10` `burndown` rows (`tpl:projects.get_sprint_summary:6`) lived in `dev`, reducing `dev` support for `projects.get_sprint_summary` from **`12` → `2`**. No records were moved across splits to mask this shift; expect higher per-class variance for that class in `dev`.

---

## 4. Five-Way Partition & Integrity Checks (`seed = 42`)

Exact `split_example_ids` preserved from `dataset-v1.1-draft`:

| Split | Count | Actual Ratio | Groups | Tools | Missing Tools / Labels |
| --- | ---: | ---: | ---: | ---: | --- |
| `train` | 3,705 | `0.5961` | 1,077 | 30/30 | `[]` / `[]` |
| `dev` | 616 | `0.0991` | 152 | 30/30 | `[]` / `[]` |
| `calibration` | 619 | `0.0996` | 151 | 30/30 | `[]` / `[]` |
| `policy` | 640 | `0.1030` | 170 | 30/30 | `[]` / `[]` |
| `test` | 635 | `0.1022` | 123 | 30/30 | `[]` / `[]` |

Verified invariants: `0` exact duplicates, `0` normalized duplicates, `0` cross-split near-duplicate review pairs (`@0.78`), `0` contrast-group crossings, `0` template-family crossings, `0` historically exposed records in `test`, `0` catalog exact overlaps (`66` near overlaps), `0` sealed test IDs in `correction_log.jsonl`, `policy_decisions_log.jsonl`, `sidecar_metadata.jsonl`, or `near_duplicate_audit.json`.

### Reconciled `review_status` Counts (`v1.1` → `v1.2`)

Computed directly from the validated JSONL records and five-way split manifests (`0` `accepted`/`approved`/`corrected` in both versions; all `65` transitions in `v1.1` → `v1.2` are `unreviewed` → `needs_review`):

| Split | Total | `v1.1` `needs_review` (sup / nonsup) | `v1.2` `needs_review` (sup / nonsup) | `v1.2` `unreviewed` | Delta (`needs_review`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 3,705 | 36 (36 / 0) | 99 (67 / 32) | 3,606 | `+63` |
| `dev` | 616 | 11 (11 / 0) | 11 (9 / 2) | 605 | `0` |
| `calibration` | 619 | 5 (5 / 0) | 6 (4 / 2) | 613 | `+1` |
| `policy` | 640 | 19 (12 / 7) | 20 (12 / 8) | 620 | `+1` |
| `test` (sealed) | 635 | 9 (9 / 0) | 9 (9 / 0) | 626 | `0` |
| **Global Total** | **6,215** | **80 (73 / 7)** | **145 (101 / 44)** | **6,070** | **`+65`** |

*(Non-test totals: `v1.1 = 71`, `v1.2 = 136`; `sup` = `single_tool` + `missing_arguments`, `nonsup` = `ambiguous` + `multi_intent` + `no_tool` + `unsupported`. Prior mentions of `80` refer strictly to `dataset-v1.1-draft`.)*

---

## 5. Sealed Test Protection & Known Aggregate Limitations

Sealed `test` records (`635` rows) were **NOT modified semantically** (`0` semantic diffs; only `dataset_version` aligned for single-file validation) and **NOT inspected individually**. Authorized aggregate-only screening counts for known unresolved issues in `test`:

- `bare_on_call_escalate_single_or_miss`: `3` (`multi_intent`: `0`, qualifier-only: `0`)
- `create_invoice_conflicting_currencies`: `6`
- `create_invoice_unflagged_non_iso_due_date`: `8`
- `generic_dispute_wording_matches`: `3`
- `search_invoices_open_ambiguous_filter`: `2`
- `search_quarter_missing_year`: `4`
- `needs_review_status_count`: `9`
- `strict_after_before_search_dates`, `get_sprint_summary_burndown`, `send_internal_message_title_only_family`, `add_ticket_note_vague_findings_family`, `archive_document_decommission_only_family`, `search_messages_urgent_miss_family`, `amb_4_6_13_family_rows`: `0`

**Disclosure:** Because these known issues remain unmodified in the retained `test` split (and because `dev` labels were revised following Phase 5.3 policy reconciliation), neither `dev` nor `test` constitutes an independently blinded, human-verified final benchmark. Separate independent adjudication and a fresh human-authored challenge set remain required before release claims.

---

## 6. Unresolved Limitations & Baseline Comparability

1. **Zero human review:** Individual records still lack independent human verification (`human_verified_individual_records = 0`).
2. **Pending human challenge set:** `0` independent human-authored challenge records exist yet.
3. **Unannotated arguments:** `4,092` supported rows remain `unannotated_args` (never converted to `missing_arguments`).
4. **Deferred schema extensions:** `anyOf` missing-argument encoding (`finance.get_payment_status`) and first-class `step_assessments` fields are deferred until Phase 11 (currently tracked via sidecar metadata).
5. **Cross-version metric comparability:** Do **not** compare `dataset-v1.1-draft` metrics directly against `dataset-v1.2-draft` metrics as pure model gains — `185` non-test records changed labels, arguments, or metadata (including `27` `dev` records and `127` `train` records). Use `artifacts/experiments_v1_2/` and `minilm_l6_v2__dataset_v1_2_draft__{train,dev}` exclusively for Phase 7 comparisons.
