# Phase 11 Report — Structured Argument Extraction, Normalization & Schema Validation

> **Status:** Complete (provisional experimental evaluation on frozen `dataset-v1.3-draft`, `train` & `dev` splits).  
> **Sealed partitions:** `test`, `pilot_test`, and the AI-authored challenge benchmark remain strictly untouched.  
> **Safety invariant:** Schema validity never proves semantic correctness and never authorizes execution (`execution_authorized=False`). Phase 12 owns permissions, confirmations, and synthetic SQLite sandbox execution.

---

## 1. Catalog Schema Inventory (`catalog/tools_v2.json`, 30 tools)

- **Properties:** `121` total (`52` required, `69` optional, `19` with defaults).
- **Types:** `string` (`99`), `integer` (`7`), `number` (`6`), `array` (`6`), `boolean` (`3`).
- **Formats:** `date` (`11`), `date-time` (`1`), plus `email` on `to`/`cc` array items.
- **Constraints:** `24` enum fields, `16` regex `pattern` ID fields, `6` array fields (including `1` nested object array: `finance.create_invoice.line_items`), and `1` conditional `anyOf` constraint (`finance.get_payment_status`: `payment_id` OR `invoice_id`).
- **Strictness:** All 30 tools enforce `additionalProperties: false`.

## 2. Dataset Annotation Suitability (`dataset-v1.3-draft`)

- **`train` (`n=3,705`):** `354` records carry non-empty `expected_arguments` (`285` `single_tool`, `69` `missing_arguments`), covering all 30 tools; `457/457` `missing_arguments` records carry `missing_arguments`.
- **`dev` (`n=616`):** `62` records carry non-empty `expected_arguments` (`59` after excluding `null` markers); `63/63` `missing_arguments` records carry `missing_arguments`.
- **Weak-supervision alignment audit (`train`):** Only `666` `(field, value)` pairs across `332` records aligned cleanly to unique character spans (`4,948` tokens, `1,297` entity tokens). Explicitly excluded: `91` unaligned paraphrases, `75` `null` markers, `5` non-span types (bool/dict), `2` multi-item lists, `1` overlap, and `22` zero-aligned records.
- **Conclusion:** This data regime cannot credibly support a large neural sequence labeler (e.g., BiLSTM-CRF or fine-tuned transformer) on an 8 GiB CPU-only laptop. We therefore compare a **deterministic schema-aware extractor** against a **lightweight weakly-supervised `DictVectorizer` + `LogisticRegression` BIO slot tagger**.

---

## 3. Extraction Architecture

- `src/toolselect/validation.py`: Strict recursive schema validator (`schema_to_dict`, `validate_arguments_against_schema`, `inspect_tool_requirements`) enforcing required fields, `anyOf`, types, enums, regex patterns, formats (`email`, `date`, `date-time` w/ timezone), numeric/length/array bounds, unknown field rejection, and cross-field range checks (`min_amount <= max_amount`, `*_from <= *_to`).
- `src/toolselect/extraction.py`: Deterministic schema-aware extractor & normalizer with per-field `FieldEvidence` (source text, char offsets, original/normalized values, method, confidence), conflict detection (conflicting currencies/IDs/amounts/enums), negation-aware booleans, unanchored relative-date blocking (no invented clock!), unsupported-mention flagging (e.g., `USD` on `finance.search_invoices`), and concise schema-grounded clarification questions.
- `src/toolselect/slot_tagger.py`: Weakly-supervised CPU-only `WeakSlotTagger` (`weak_bio_logreg`, `67` BIO tags, `6,430` sparse features, `3.44 MiB` artifact, SHA-256 verified).
- `src/toolselect/pipeline.py`: Unified Phases 9–11 `ToolProposal` pipeline strictly preserving Phase 9 abstention (never runs extraction on `abstain` / `clarify` / `no_tool` / `unsupported` / `multi_intent`) and supporting schema-driven extraction for dynamic catalog entries.
- `src/toolselect/phase11_experiments.py`: Reproducible evaluation suite (`artifacts/extraction_phase11/phase11_comparison.json`, runtime `60.55s`, RSS `195.82 MiB`).

---

## 4. Oracle-Tool Evaluation (`dataset-v1.3-draft` `dev`)

Evaluated on `n=59` records with non-null `expected_arguments` and `n=455` supported records (`392` `single_tool` + `63` `missing_arguments`):

| Metric | `deterministic_schema_v1` | `weak_bio_logreg` |
| --- | ---: | ---: |
| Precision | **0.9500** | 0.9474 |
| Recall / Field EM | **0.7143** | 0.6767 |
| **F1** | **0.8155** | 0.7895 |
| Complete arg-set exact match | 0.3898 | **0.4237** |
| Required-arg recovery rate | 0.7222 | **0.7667** |
| Typed normalization accuracy | **0.9524** | 0.8235 |
| Schema validation success rate | 0.5932 | 0.5932 |
| Unsupported / fabricated arg rate | **0.0000 (0)** | **0.0000 (0)** |
| Missing-arg detection accuracy | **0.6901** | 0.5275 |
| Incorrectly accepted missing-arg sets | **1 / 63** | **1 / 63** |
| Clarification accuracy | **0.9841** | **0.9841** |
| 5-fold group CV entity micro-F1 (`train`) | N/A | 0.7312 ± 0.0490 |

`deterministic_schema_v1` wins on overall F1, typed normalization, missing-arg detection accuracy, and latency, so it is the default extractor. `weak_bio_logreg` slightly leads complete exact match (`0.4237` vs `0.3898`) and required-arg recovery (`0.7667` vs `0.7222`), motivating a future hybrid extractor once gold span annotations exist.

*(Note: `schema_validation_success_rate=0.5932` is intentionally lower than precision because records annotated with `missing_arguments` properly fail validation until required fields are supplied.)*

---

## 5. End-to-End Evaluation (Frozen Phase 9 Policy -> Phase 11, `dev`, `n=616`)

Using frozen `artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json` (thresholds untouched):

| Metric | `deterministic_schema_v1` | `weak_bio_logreg` |
| --- | ---: | ---: |
| Decision counts | `abstain=375`, `needs_arguments=117`, `route=114`, `clarify=10` | `abstain=375`, `needs_arguments=139`, `route=102` |
| Non-supported abstention preserved | `122 / 161` (**75.78%**) | `122 / 161` (**75.78%**) |
| Non-supported extraction leaked via Phase 9 FAR | `39` (`24.22%`) | `39` (`24.22%`) |
| Supported routed (correct / wrong tool) | `193` / `9` | `193` / `9` |
| E2E argument P / R / F1 (`n=32` routed w/ args) | **0.9818 / 0.7200 / 0.8308** | 0.9434 / 0.6667 / 0.7812 |
| E2E complete EM on routed | 0.4062 | 0.4062 |

All `375` Phase 9 abstentions skipped argument extraction completely. The `39` leaked non-supported requests reflect Phase 9's upstream false-acceptance rate on `dev`, not a bypass in Phase 11.

---

## 6. CPU Latency & Artifact Size (`100` warm runs, RSS `195.61 MiB`)

| Method | Mean (ms) | p50 (ms) | p95 (ms) | Artifact Size |
| --- | ---: | ---: | ---: | ---: |
| `deterministic_schema_v1` | **0.1684** | **0.1605** | **0.2222** | 0 bytes (code/schema) |
| `weak_bio_logreg` | 0.7992 | 0.7614 | 1.0032 | 3,607,695 bytes (`3.44 MiB`) |

---

## 7. Representative Structured Output & Safety Notes

- Input: `"Find overdue invoices for Acme Corp in USD"` (`finance.search_invoices`)
  - Extracted: `{"customer_query": "Acme Corp", "status": "overdue"}`
  - `currency` is **NOT** fabricated (schema has no `currency` field); recorded in `unsupported_mentions: [{"kind": "unsupported_argument", "mention": "USD", ...}]`.
  - `validation.is_valid=True`, `execution_authorized=False`.
- Relative date without clock (`"due tomorrow"` on `finance.create_invoice`):
  - Returns `status="ambiguous_arguments"`, `unresolved_relative_dates=["tomorrow"]`, `validation.is_execution_ready=False`, and asks for an explicit `YYYY-MM-DD` date.
- Conditional `anyOf` (`finance.get_payment_status`):
  - `{"payment_id": "PAY-3019"}` -> valid (`COMPLETE`).
  - `{"invoice_id": "INV-2026-014"}` -> valid (`COMPLETE`).
  - Neither -> `MISSING_ARGUMENTS` with `missing_any_of=[["invoice_id"], ["payment_id"]]`.

---

## 8. Limitations & Phase 12 Readiness

- Free-text paraphrased fields (`reason`, `description`, `body`, `message`) remain harder for both deterministic clauses and weak BIO tagging than typed IDs/enums/dates.
- Missing-argument detection is intentionally conservative (`fp=140` deterministic, `fp=214` weak BIO), favoring safe clarification over silent false acceptance (`fn=1/63`).
- `dataset-v1.3-draft` lacks gold character-span annotations; future work can evaluate a hybrid extractor or gold-span CRF/transformer if annotated spans are collected.
- **Phase 12 readiness:** ToolSelect now emits typed, schema-validated `ToolProposal` objects with explicit `decision_type`, `clarification_questions`, `execution_ready_proposal`, and `execution_authorized=False`, ready for Phase 12's SQLite synthetic sandbox, permission checks, confirmation binding, and idempotent execution.
