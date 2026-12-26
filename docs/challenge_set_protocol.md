# ToolSelect Independent Human-Authored Challenge Set Protocol

> **Current status:** `pending_human_contributions` (`record_count = 0`, `human_authored_count = 0`). Current manifest: `data/challenge/manifest_v2.json` (`catalog/tools_v2.json`, v`2.0.0`, hash `f71daf4031ba...`). Historical v1 manifest preserved at `data/challenge/manifest.json`. Infrastructure, schema validation, neutral contributor instructions with target mix & submission JSONL template, overlap auditing, and split-role isolation are implemented in `src/toolselect/challenge.py`. No AI-generated queries are substituted for this set.

---

## 1. Purpose

Synthetic training and development datasets share wording patterns, slot pools, and author style across splits even under strict group-aware partitioning. An **independently human-authored challenge set** measures whether a trained ToolSelect model generalizes to genuinely natural phrasing written by people who never saw the training templates.

- **Target size:** 300–500 examples (a smaller honestly labeled release is acceptable if contributor availability is limited).
- **Coverage goals:** All 30 supported tools where practical, plus `missing_arguments`, `ambiguous`, `multi_intent`, `no_tool`, `unsupported` (`near_ood` & `far_ood`), natural informal language, typos/abbreviations, negation/corrections, and realistic hard negatives.

---

## 2. Neutral Contributor Workflow (Bias Prevention)

1. Generate the neutral contributor brief (contains **only** tool IDs, descriptions, required parameter names, and limitations — **zero** training examples or paraphrases):
   ```powershell
   uv run toolselect export-challenge-brief --output data/challenge/contributor_brief.md
   ```
2. Ask contributors to author requests independently in their own words without consulting `data/pilot/`, `data/v1_draft/`, or `configs/dataset_v1.yaml`.
3. **Separate authorship from annotation validation:** Assign a second reviewer (`validator_id != author_id`) to confirm the intended `label_type`, `target_tool` / `candidate_tools`, and `missing_arguments`. `ChallengeRecord` enforces `validator_id != author_id`.
4. Record disagreements transparently via `disagreement_recorded: true` and `resolution_notes`. Retain genuine ambiguity as `label_type: "ambiguous"` rather than forcing a single tool.
5. **No AI rewriting:** Do not pass human-authored queries through an LLM or template generator to "clean them up."

---

## 3. Validation & Contamination Audit

Before accepting any human batch into the isolated audit directory:

```powershell
uv run toolselect validate-challenge `
  --challenge <path-to-human-challenge.jsonl> `
  --dev-dataset data/v1_draft/dataset_v1_0_draft.jsonl
```

Enforced checks (`src/toolselect/challenge.py`):
- `author_kind == "independent_human"` (AI-generated entries fail validation).
- Unique `challenge_id`, catalog ID/hash compatibility, valid tool IDs, valid `missing_arguments ⊆ required_parameters`.
- Label/decision consistency matching `docs/annotation_guidelines.md`.
- Pseudonymous opaque IDs only (no personal emails/PII).
- Exact normalized and character 4-gram inverted-index overlap check against `dataset_v1_0_draft.jsonl`.

---

## 4. Isolation & Access Policy

- Final challenge JSONL files and gold labels must **never** enter training, prompt construction, calibration, threshold tuning, or iterative error debugging.
- Running evaluation on `SplitRole.CHALLENGE` requires `operation="challenge_audit"`, `allow_challenge_eval=True`, a non-empty `authorization_reason`, and an audit log file via `guard_split_access()`.
- Keep sensitive final gold files untracked outside ordinary development access; track only `data/challenge/manifest.json` until an approved frozen audit release is authorized.
