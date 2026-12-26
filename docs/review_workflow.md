# ToolSelect Human Review & Adjudication Workflow

## Start the current v1.1 review (Phase 5.2 two-step CSV workflow)

Phase 5.2 adds a spreadsheet-friendly, bias-resistant review pack (`artifacts/tmp/phase5_2_human_review/`, Git-ignored) combining `v1_1_dev_batch_01` (`120` items) with the `70` extra non-test `needs_review` items (`1` overlap `v1_004996` → **`190` non-test items total**; `9` sealed `test` `needs_review` items are **strictly withheld**):

1. Export/refresh the pack (uses current defaults `catalog/tools_v2.json` and `dataset-v1.1-draft`):
   ```powershell
   uv run --no-sync toolselect export-human-review-pack `
     --automated-decisions artifacts/tmp/v1_1_dev_batch_01_decisions/decisions.json `
     --output-dir artifacts/tmp/phase5_2_human_review
   ```
2. Complete **`first_pass_blind_queue.csv`** first (no proposed labels or AI suggestions shown, preventing anchoring bias).
3. Complete **`adjudication_sheet.csv`** second (compares your blind judgment against current labels, `annotation_uncertainty`, and the `20` `AUTOMATED_AUDIT:` amendment references). Follow `adjudication_guide.md`.
4. Convert and import (now **idempotent** and hardened against duplicate/conflicting verdicts, `dataset_version` / `split_manifest_hash` mismatches, bot-like human IDs, sealed-split writes, and invalid JSON Schema `expected_arguments`):
   ```powershell
   uv run --no-sync toolselect convert-review-csv `
     --csv artifacts/tmp/phase5_2_human_review/adjudication_sheet.csv `
     --batch-name v1_1_phase5_2_owner_pass `
     --output artifacts/tmp/v1_1_phase5_2_owner_pass.json

   uv run --no-sync toolselect import-review-batch `
     --batch artifacts/tmp/v1_1_phase5_2_owner_pass.json `
     --ledger data/v1_1_draft/review_ledger.jsonl
   ```

The original JSON-only batch command for `v1_1_dev_batch_01` remains supported below (with all defaults now targeting `dataset-v1.1-draft` and `catalog/tools_v2.json`).

---

## Original v1.1 JSON batch instructions

The prepared batch contains 120 pending items from `dataset-v1.1-draft`. Read [the batch checklist](../data/v1_1_draft/review_batches/v1_1_dev_batch_01.md) and use [catalog v2](../catalog/tools_v2.json) when checking labels. Keep each reviewer's working JSON under the Git-ignored `artifacts/tmp/` directory. From the repository root, initialize a working copy once:

```powershell
$working = "artifacts/tmp/v1_1_dev_batch_01.json"
New-Item -ItemType Directory -Force artifacts/tmp | Out-Null
if (!(Test-Path -LiteralPath $working)) {
    Copy-Item -LiteralPath data/v1_1_draft/review_batches/v1_1_dev_batch_01.json -Destination $working
}
```

In the working copy, complete the verdict and reviewer fields for each item you personally inspect. Leave the other items pending. The following command uses the dataset, split, and catalog revisions for this batch. With every verdict pending it reads the inputs and appends zero entries.

```powershell
uv run --locked toolselect import-review-batch `
  --batch artifacts/tmp/v1_1_dev_batch_01.json `
  --dataset data/v1_1_draft/dataset_v1_1_draft.jsonl `
  --splits data/v1_1_draft/splits/dataset_v1_1_draft_5way_seed42.json `
  --catalog catalog/tools_v2.json `
  --ledger data/v1_1_draft/review_ledger.jsonl --json
```

Phase 5.2 hardens `import-review-batch` to skip identical already-imported entries idempotently and reject duplicate/conflicting verdicts for the same `(example_id, reviewer_id, round_name)` slot. Keep completed batches for provenance. The v1.0 commands below document the earlier dataset revision.

---

## 1. Review States & Allowed Transitions

| State | Meaning |
| --- | --- |
| `unreviewed` | Drafted/generated; not yet inspected by a human reviewer. |
| `pending_review` / `needs_review` | Queued for review or flagged by automated audit. |
| `accepted` / `approved` | Inspected by a human reviewer and accepted without label changes. |
| `corrected` | Inspected by a human reviewer; corrected label saved alongside original label in the append-only ledger. |
| `rejected` | Excluded due to incoherence, unresolvable defect, or policy violation. |
| `requires_adjudication` | Flagged for second-pass review / disagreement resolution. |

**Hard provenance guard:** `reviewer_kind="automated_audit"` is rejected by `ReviewEntry` if it attempts to set `accepted`, `approved`, or `corrected`. Only `project_owner`, `independent_human`, or `adjudicator` may record human-verified verdicts.

---

## 2. Exporting a Manageable Dev-Side Batch

Development review queues exclude sealed evaluation splits (`test`, `pilot_test`) by default:

```powershell
uv run toolselect export-review-batch `
  --dataset data/v1_draft/dataset_v1_0_draft.jsonl `
  --splits data/v1_draft/splits/dataset_v1_0_draft_5way_seed42.json `
  --batch-name v1_dev_batch_01 `
  --batch-size 120 `
  --output-dir data/v1_draft/review_batches
```

Priority sampling order ensures each batch covers:
1. Suspected duplicate/overlap records (when provided)
2. Every catalog tool (at least 1 item per tool when `batch_size >= 30`)
3. Rare-tier tools, confusing tool pairs, `near_ood`, `ambiguous`, `adversarial`, `missing_arguments`, `multi_intent`, `no_tool`, and `contrastive_pair`
4. Random ordinary rows to fill the remaining quota

Outputs: `<batch_name>.json` (structured import file) and `<batch_name>.md` (human-readable checklist).

---

## 3. Recording & Importing Verdicts (Immutable Ledger)

Edit the exported JSON batch with pseudonymous `reviewer_id` (no real email/PII), `reviewer_kind`, `verdict` (`accept` / `correct` / `reject` / `adjudicate`), optional `corrected_label`, `scenario_realism` (1–5), `ambiguity_assessment`, `duplicate_or_paraphrase_note`, and `rationale`.

```powershell
uv run toolselect import-review-batch `
  --batch data/v1_draft/review_batches/v1_dev_batch_01.json `
  --ledger data/v1_draft/review_ledger.jsonl `
  --dataset data/v1_draft/dataset_v1_0_draft.jsonl `
  --splits data/v1_draft/splits/dataset_v1_0_draft_5way_seed42.json
```

Guarantees:
- Original JSONL dataset is **never** mutated in place; `apply_review_entries()` produces a new revisioned copy.
- Every verdict appends to `review_ledger.jsonl` preserving both `original_label` and `corrected_label`.
- Pending items are safely skipped.
- Dataset hash and catalog hash must match before import proceeds.

---

## 4. Inter-Annotator Agreement (Cohen's κ)

`compute_cohens_kappa(entries)` computes exact:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

ONLY when at least **two distinct independent human reviewers** (`project_owner`, `independent_human`, or `adjudicator`) have labeled overlapping examples. Otherwise it honestly returns `status = "insufficient_independent_annotators"` and `kappa = null`.

---

## 5. Disposition of Pilot (`pilot-v0.1`) Findings

| # | Pilot Finding | Classification | Phase 5 Disposition |
| --- | --- | --- | --- |
| 1 | All 900 pilot rows `unreviewed` | Pending human review | Preserved honestly in `pilot-v0.1` and `dataset-v1.0-draft` (`review_status='unreviewed'`). |
| 2 | All 100 verdicts in `review_sample_seed42.json` `pending` | Pending human review | Preserved untouched; new batch export/import ledger workflow added. |
| 3 | Review sample includes 15 `pilot_test` items | Evaluation exposure | Tagged with `evaluation_exposure=["pilot_v0_1:pilot_test", "pilot_v0_1:review_sample"]` and hard-excluded from new `test` split. |
| 4 | 19 exact + 48 near catalog overlaps | Contamination defect | Exact 19 pilot rows **excluded** from `dataset-v1.0-draft` (logged in manifest); new builds filter out exact catalog matches (`0` exact overlaps). |
| 5 | 762 singleton + 69 pair groups | Small pilot grouping | Replaced in new data by template-family grouping (`grp_fam_*`) keeping phrasing families atomic inside one split. |
| 6 | 2 contrastive groups spanning pilot splits | Leakage risk | Resolved in `dataset-v1.0-draft` via union-find connected components (`contrast_groups_spanning_splits = 0`). |
| 7 | Repeated IDs (`ORD-4821`, `TKT-4091`) & `example.com` | Shortcut risk | New data uses 36 companies, 32 people, 24 non-`.example` domains, randomized numeric IDs, varied dates, and prefix-less ID variants. |
| 8 | Uniform 20/tool supported counts | Artificial distribution | New data introduces intentional 3-tier imbalance (high-freq read/search, mid-freq routine ops, low-freq high-risk/admin). |
| 9 | 60 `single_tool` rows have `expected_arguments=null` | Incomplete annotation (NOT missing arg!) | Tagged `annotation_completeness="unannotated_args"`. **Never** converted into `missing_arguments` or fabricated. |
| 10 | `context=null` across all rows | Scope choice | Single-turn routing explicitly retained as Phase 5 scope; multi-turn deferred with separate future protocol. |
| 11 | Original pilot authoring scratch scripts untracked | Reproducibility gap | Documented honestly; Phase 5 `configs/dataset_v1.yaml` + `src/toolselect/dataset_builder.py` are tracked for deterministic assembly. |
