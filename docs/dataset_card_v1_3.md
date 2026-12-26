# Dataset Card — `dataset-v1.3-draft` (Frozen Provisional Experimental Dataset)

- **Version:** `dataset-v1.3-draft`
- **Schema version:** `1.1.0`
- **Catalog:** `catalog/tools_v2.json` (`toolselect-enterprise-ops`, version `2.0.0`, SHA-256 `f71daf4031baf149875cd85dcacf2c3650ed1779d56666a523619a615e03ca7b`)
- **Status:** **Frozen provisional experimental dataset for Phases 7–10** (`frozen_provisional_experimental_phases_7_to_10`). Human review pending.
- **Parent version:** `dataset-v1.2-draft` (preserved unmodified under `data/v1_2_draft/`)
- **Canonical dataset hash:** `708fb7509088ea619b79a49ba241416de02a801a6932023c3ca003ef41d82f1a`
- **Split manifest hash:** `6a7217cbea15cf2495e92bdaf250089edeea7843c644730aad9d5abd5d897ea1`

## 1. Provenance and Human-Verification Disclosure

- **`human_authored_records`: `0`**
- **`human_verified_individual_records`: `0`**
- **`review_status` counts:** `needs_review = 148` (`139` non-test + `9` quarantined sealed `test`), `unreviewed = 6,067`. Zero records are marked `accepted`, `approved`, or `corrected`.
- **Changes from `dataset-v1.2-draft` → `dataset-v1.3-draft`:**
  - Exactly **`35`** non-test annotation corrections applied (`train = 24`, `calibration = 9`, `policy = 2`, `dev = 0`, `test = 0`).
  - Zero request texts, contexts, IDs, group IDs, template family IDs, contrast group IDs, or split memberships changed.
  - **`0`** sealed `test` records were semantically modified (only `dataset_version` was aligned to maintain the single-file invariant).
  - **`2`** previously proposed false-positive corrections (`v1p_ex_000282`, `v1p_ex_000297`) were explicitly rejected and remain unchanged.
  - **`84`** non-test `quarantine_candidate` records are retained unmodified (no speculative removals and no retroactive reference-clock assumptions).

## 2. Review Coverage Disclosure

Do **not** claim all 5,580 non-test records received independent individual semantic review. Actual coverage is:

| Method / Depth | Non-Test Records | Notes |
| --- | ---: | --- |
| Deterministic programmatic validation | `5,580` | Schema, catalog, enum, duplicate, date/currency, and split checks |
| Family-level review + record deterministic checks | `4,369` | Not individually read line-by-line by an LLM |
| Record-level single-session rubric review + deterministic checks | `1,211` | Flagged, pilot, high/medium severity, and expected-argument slices |
| Separate-session AI cross-audit (`multi_agent_review`) | `92` | `35` applied corrections + `2` reverted false positives + `55` prior quarantine candidates |
| Sealed `test` split (excluded from audit) | `635` | Including `9` quarantined `needs_review` items reserved for controlled evaluation-stage audit |

AI/rubric agreement statistics are **not** human inter-annotator agreement (IAA) and must never be reported as such.

## 3. Splits and Label Distribution

Total records: **`6,215`** (`train = 3,705`, `dev = 616`, `calibration = 619`, `policy = 640`, sealed `test = 635`).

| Label Type | `v1.2-draft` | `v1.3-draft` | Delta |
| --- | ---: | ---: | ---: |
| `single_tool` | `3,956` | `3,926` | `-30` |
| `missing_arguments` | `670` | `701` | `+31` |
| `unsupported` | `673` | `673` | `0` |
| `ambiguous` | `350` | `349` | `-1` |
| `multi_intent` | `266` | `266` | `0` |
| `no_tool` | `300` | `300` | `0` |

## 4. Freeze Policy (Phases 7–10)

`dataset-v1.3-draft` is frozen as the provisional experimental dataset for Phases 7–10:

- Routine annotation findings discovered during modeling should be logged separately rather than triggering repeated dataset-version churn.
- Reopen the frozen dataset only if a critical correctness, security, or leakage defect invalidates experimentation.
- Do **not** compare metrics across `v1.1`, `v1.2`, and `v1.3` as if they represent pure model improvements.
- `calibration`, `policy`, and `test` remain strictly isolated from Phase 7 training and hyperparameter selection.

## 5. Known Limitations

- Zero human-authored or human-verified records exist in the main dataset.
- No universal reference clock is declared in the repository; future/past-looking relative dates (such as date-bearing `2027` search requests) are retained rather than invalidated retrospectively.
- `84` non-test `quarantine_candidate` records (including future-relative non-task `search_*` wording, inverted `between` date ranges, and synthetic slot contradictions) remain retained unmodified pending future human review.
- `mi:8` (`17` train `multi_intent` rows) and `9` pilot `multi_intent` email rows omit inline email `body` (documented in `data/v1_3_draft/sidecar_metadata.jsonl`).
- Wrapper prevalence, raw snake_case enum tokens, and synthetic phrasing patterns remain present in the dataset.
- `9` quarantined sealed `test` `needs_review` items remain uninspected.

## 6. Reproducibility

Reproduce `data/v1_3_draft/` deterministically from `data/v1_2_draft/` and `configs/remediation_v1_3.yaml` via `toolselect.remediate_v1_3.run_remediation_v1_3()`. Historical versions (`v1.0`, `v1.1`, `v1.2`) and their experiment artifacts remain preserved unchanged.
