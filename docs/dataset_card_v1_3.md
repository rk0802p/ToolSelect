# Dataset Card — `dataset-v1.3-draft` (Frozen Provisional Experimental Dataset)

- **Version:** `dataset-v1.3-draft`
- **Schema version:** `1.1.0`
- **Catalog:** `catalog/tools_v2.json` (`toolselect-enterprise-ops`, version `2.0.0`, SHA-256 `f71daf4031baf149875cd85dcacf2c3650ed1779d56666a523619a615e03ca7b`)
- **Status:** **Frozen provisional experimental dataset for Phases 7–10** (`frozen_provisional_experimental_phases_7_to_10`). **Autonomous dataset verification closed** (`6,215/6,215` individually semantically reviewed, independent AI cross-auditing completed, AI challenge benchmark finalized). Human verification was not performed and is an optional future enhancement, not a pending requirement.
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

**Historical Phase 5.4 coverage** (superseded by the completed autonomous verification documented in [docs/autonomous_verification_v1_3_report.md](autonomous_verification_v1_3_report.md)) covered `1,211` record-level single-session rubric reviews, `4,369` family-level reviews, and `92` separate-session cross-audits.

**Closed autonomous verification coverage (2026-12-27):**

| Method / Depth | Records | Notes |
| --- | ---: | --- |
| Individual semantic review (non-test, 20 separate subagent batches) | `5,580 / 5,580` | `automated_review_complete=5,068`, `independently_cross_audited=350`, `automated_correction_complete=32`, `quarantined=129`, `unresolved_annotation=1`, `not_reviewed=0` |
| Wave 1 targeted schema re-verification (`catalog/tools_v2.json`) | `245 / 245` | `244` `valid_missing_args` (`missing_args_match=true`), `1` `retain` (`v1_000043`), `0` `quarantine`/`correct`/`uncertain` |
| Independent blind final adjudication (`catalog/tools_v2.json`) | `4 / 4` | `3` `retain` (`v1_002124`, `v1p_ex_000753`, `v1p_ex_000770`), `1` irreducible uncertainty (`v1_000740`), `0` correction candidates |
| Independent blind dual-session AI cross-audit (non-test) | `490` | `312` priority union + `178` stratified retained (`30/30` tools); `79.39%` exact / `92.04%` coarse agreement |
| Isolated sealed `test` audit (aggregate only) | `635 / 635` | `pass=601`, `pass_with_minor_note=25`, `needs_revision=9` (exact match to 9 flagged `needs_review` items; zero IDs/texts exposed) |
| AI-authored robustness benchmark (`ai_authored_v1`) | `240 / 240` | `235` retain, `4` warning-accepted, `1` minor phrasing finalized (`aich_0114` `'tier_3'` enum retained). Optional human-authored benchmark remains future work |

Canonical `review_status` fields on frozen `dataset-v1.3-draft` remain untouched (`needs_review = 148`, `unreviewed = 6,067`) so automated reviews are never conflated with human approval. AI/subagent agreement statistics are **not** human inter-annotator agreement (IAA) and must never be reported as such.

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

- Zero human-authored or human-verified records exist in the main dataset (human verification is an optional future enhancement, not a pending requirement).
- No universal reference clock is declared in the repository; future/past-looking relative dates (such as date-bearing `2027` search requests) are retained rather than invalidated retrospectively.
- `129` non-test records are classified as `quarantined` in the closed autonomous audit sidecar (including `84` prior Phase 5.4 `quarantine_candidate` records: future-relative non-task `search_*` wording, inverted `between` date ranges, and synthetic slot/currency contradictions), plus `1` irreducible uncertainty (`v1_000740`). All remain retained unmodified inside frozen `dataset-v1.3-draft` to preserve Phase 7–8 comparability.
- `mi:8` (`17` train `multi_intent` rows) and `9` pilot `multi_intent` email rows omit inline email `body` (documented in `data/v1_3_draft/sidecar_metadata.jsonl`).
- Wrapper prevalence, raw snake_case enum tokens, and synthetic phrasing patterns remain present in the dataset.
- `9` quarantined sealed `test` `needs_review` items remain unmodified. The isolated sealed `test` audit relied on the initial generated catalog summary rather than reading `catalog/tools_v2.json` directly, so its schema-level findings carry that limitation.

## 6. Reproducibility

Reproduce `data/v1_3_draft/` deterministically from `data/v1_2_draft/` and `configs/remediation_v1_3.yaml` via `toolselect.remediate_v1_3.run_remediation_v1_3()`. Historical versions (`v1.0`, `v1.1`, `v1.2`) and their experiment artifacts remain preserved unchanged.
