"""Independent human-authored challenge set schema, validation, and isolation.

Honesty invariants:
- The challenge set is strictly for **independent human-authored** requests.
- ``author_kind`` must be ``"independent_human"``; AI-generated requests are
  rejected so synthetic drafts can never masquerade as a human audit set.
- Contributor briefs expose ONLY neutral tool capabilities and domain rules —
  never synthetic training examples or model-generated paraphrases.
- When no real human examples have been collected yet, manifests honestly report
  ``status="pending_human_contributions"`` with ``record_count=0``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from toolselect.catalog import ToolCatalog
from toolselect.dataset import (
    LABEL_TO_DECISION,
    DatasetRecord,
    Difficulty,
    LabelType,
    RoutingDecision,
)

_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_-]{2,63}$")


class ChallengeError(ValueError):
    """Raised when a challenge dataset or manifest fails validation."""


class ChallengeStatus(StrEnum):
    PENDING_HUMAN = "pending_human_contributions"
    PARTIAL_COLLECTION = "partial_collection"
    READY_FOR_AUDIT = "ready_for_audit"
    EVALUATED = "evaluated"


class ChallengeRecord(BaseModel):
    """Schema for one independently human-authored audit example."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    challenge_id: str
    catalog_id: str
    catalog_version: str
    catalog_hash: str
    text: str = Field(min_length=1)
    context: str | None = None
    label_type: LabelType
    routing_decision: RoutingDecision
    target_tool: str | None = None
    candidate_tools: tuple[str, ...] = ()
    missing_arguments: tuple[str, ...] = ()
    domain: str
    difficulty: Difficulty = Difficulty.CHALLENGE
    author_id: str
    author_kind: str = "independent_human"
    validator_id: str | None = None
    disagreement_recorded: bool = False
    resolution_notes: str | None = None

    @field_validator("challenge_id", "author_id")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        if not _ID_RE.match(value):
            raise ValueError(f"Invalid pseudonymous identifier {value!r}; expected lowercase slug.")
        return value

    @field_validator("validator_id")
    @classmethod
    def _check_validator_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _ID_RE.match(value):
            raise ValueError(f"Invalid validator_id {value!r}.")
        return value

    @field_validator("author_kind")
    @classmethod
    def _require_independent_human(cls, value: str) -> str:
        if value != "independent_human":
            raise ValueError(
                "Challenge audit set requires author_kind='independent_human'. "
                "Do not place AI-generated or synthetic queries in the human challenge set."
            )
        return value

    @model_validator(mode="after")
    def _check_label_consistency(self) -> ChallengeRecord:
        expected = LABEL_TO_DECISION[self.label_type]
        if self.routing_decision is not expected:
            raise ValueError(
                f"label_type={self.label_type.value!r} requires "
                f"routing_decision={expected.value!r}, got {self.routing_decision.value!r}."
            )
        if self.label_type in (LabelType.SINGLE_TOOL, LabelType.MISSING_ARGUMENTS):
            if self.target_tool is None:
                raise ValueError(f"{self.label_type.value} requires target_tool.")
        elif self.target_tool is not None:
            raise ValueError(f"{self.label_type.value} must have target_tool=null.")
        if self.label_type is LabelType.MISSING_ARGUMENTS and not self.missing_arguments:
            raise ValueError("missing_arguments requires at least one parameter name.")
        if self.label_type in (LabelType.AMBIGUOUS, LabelType.MULTI_INTENT) and (
            len(self.candidate_tools) < 2
        ):
            raise ValueError(f"{self.label_type.value} requires >= 2 candidate_tools.")
        if self.validator_id is not None and self.validator_id == self.author_id:
            raise ValueError(
                "Independent validation requires validator_id != author_id "
                "(separate query authorship from annotation validation)."
            )
        return self


class ChallengeManifest(BaseModel):
    """Public metadata manifest for the independent human-authored challenge set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: str = "1.0.0"
    challenge_set_id: str
    status: ChallengeStatus = ChallengeStatus.PENDING_HUMAN
    catalog_id: str
    catalog_version: str
    catalog_hash: str
    target_size_min: int = 300
    target_size_max: int = 500
    record_count: int = Field(default=0, ge=0)
    human_authored_count: int = Field(default=0, ge=0)
    double_validated_count: int = Field(default=0, ge=0)
    data_file_tracked: bool = False
    gold_access_policy: str = (
        "Isolated from training, prompt construction, threshold selection, "
        "and development debugging."
    )
    notes: str = ""

    @model_validator(mode="after")
    def _check_status_vs_count(self) -> ChallengeManifest:
        if self.status is ChallengeStatus.PENDING_HUMAN and self.record_count != 0:
            raise ValueError("status='pending_human_contributions' requires record_count=0.")
        if self.human_authored_count > self.record_count:
            raise ValueError("human_authored_count cannot exceed record_count.")
        if self.double_validated_count > self.record_count:
            raise ValueError("double_validated_count cannot exceed record_count.")
        return self


def load_challenge_jsonl(path: str | Path) -> list[ChallengeRecord]:
    """Load and strictly validate a human-authored challenge JSONL file."""
    cpath = Path(path)
    if not cpath.is_file():
        raise ChallengeError(f"Challenge file not found: {cpath}")
    records: list[ChallengeRecord] = []
    errors: list[str] = []
    for line_no, raw in enumerate(cpath.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            records.append(ChallengeRecord.model_validate(json.loads(stripped)))
        except (json.JSONDecodeError, ValidationError) as exc:
            errors.append(f"line {line_no}: {exc}")
    if errors:
        raise ChallengeError(
            f"Challenge validation failed ({len(errors)} error(s)):\n  " + "\n  ".join(errors[:20])
        )
    return records


def validate_challenge_dataset(
    records: Sequence[ChallengeRecord],
    catalog: ToolCatalog,
    *,
    dev_or_train_records: Sequence[DatasetRecord] | None = None,
    near_dup_threshold: float = 0.78,
) -> tuple[list[str], dict[str, Any]]:
    """Validate challenge records against the catalog and check dev/train overlap."""
    from toolselect.dedup import char_ngrams, jaccard_similarity, normalize_text

    errors: list[str] = []
    seen_ids: set[str] = set()
    cat_hash = catalog.content_hash()

    for rec in records:
        if rec.challenge_id in seen_ids:
            errors.append(f"{rec.challenge_id}: duplicate challenge_id.")
        seen_ids.add(rec.challenge_id)
        if rec.catalog_id != catalog.catalog_id or rec.catalog_hash != cat_hash:
            errors.append(f"{rec.challenge_id}: catalog incompatibility.")
        if rec.target_tool is not None and not catalog.has_tool(rec.target_tool):
            errors.append(f"{rec.challenge_id}: unknown target_tool {rec.target_tool!r}.")
        for tid in rec.candidate_tools:
            if not catalog.has_tool(tid):
                errors.append(f"{rec.challenge_id}: unknown candidate tool {tid!r}.")
        if rec.label_type is LabelType.MISSING_ARGUMENTS and rec.target_tool is not None:
            tool = catalog.find_tool(rec.target_tool)
            if tool is not None:
                bad = sorted(set(rec.missing_arguments) - set(tool.required_parameters))
                if bad:
                    errors.append(
                        f"{rec.challenge_id}: missing_arguments {bad} not required "
                        f"on {tool.tool_id!r}."
                    )

    overlap_report: dict[str, Any] = {
        "exact_normalized_overlaps": 0,
        "near_duplicate_overlaps": 0,
        "overlap_pairs": [],
    }
    if dev_or_train_records and records:
        ref_by_norm: dict[str, list[str]] = {}
        ref_grams: list[tuple[str, frozenset[str]]] = []
        for ref in dev_or_train_records:
            rn = normalize_text(ref.text)
            ref_by_norm.setdefault(rn, []).append(ref.example_id)
            ref_grams.append((ref.example_id, char_ngrams(rn, 4)))
        # Build lightweight inverted index over reference 4-grams
        posting: dict[str, list[int]] = {}
        for idx, (_, grams) in enumerate(ref_grams):
            for g in grams:
                posting.setdefault(g, []).append(idx)

        max_post = max(4, int(len(ref_grams) * 0.25))
        for rec in records:
            cn = normalize_text(rec.text)
            if cn in ref_by_norm:
                overlap_report["exact_normalized_overlaps"] += 1
                overlap_report["overlap_pairs"].append(
                    {
                        "challenge_id": rec.challenge_id,
                        "matched_ids": ref_by_norm[cn][:5],
                        "kind": "exact_normalized",
                        "char_jaccard": 1.0,
                    }
                )
                continue
            cg = char_ngrams(cn, 4)
            counts: dict[int, int] = {}
            for g in cg:
                idxs = posting.get(g)
                if idxs and len(idxs) <= max_post:
                    for idx in idxs:
                        counts[idx] = counts.get(idx, 0) + 1
            for idx, shared in counts.items():
                eid, rg = ref_grams[idx]
                if shared / max(len(cg), len(rg), 1) < near_dup_threshold * 0.45:
                    continue
                sim = jaccard_similarity(cg, rg)
                if sim >= near_dup_threshold:
                    overlap_report["near_duplicate_overlaps"] += 1
                    overlap_report["overlap_pairs"].append(
                        {
                            "challenge_id": rec.challenge_id,
                            "matched_ids": [eid],
                            "kind": "near_duplicate",
                            "char_jaccard": round(sim, 4),
                        }
                    )
                    break

    summary: dict[str, Any] = {
        "record_count": len(records),
        "human_authored_count": sum(1 for r in records if r.author_kind == "independent_human"),
        "double_validated_count": sum(1 for r in records if r.validator_id is not None),
        "overlap": overlap_report,
    }
    return errors, summary


def export_contributor_brief(catalog: ToolCatalog) -> str:
    """Generate neutral contributor instructions WITHOUT any training examples.

    Exposes only tool identifiers, neutral descriptions, capabilities,
    limitations, and required parameter names so authors write unbiased queries.
    """
    lines = [
        "# ToolSelect Independent Challenge Set — Contributor Brief",
        "",
        "> **Bias guard:** This brief intentionally omits synthetic training examples "
        "and model-generated paraphrases. Write natural operational requests in your own words.",
        "",
        f"Catalog: `{catalog.catalog_id}` v`{catalog.catalog_version}` "
        f"(`{catalog.content_hash()[:12]}...`)",
        "",
        "## What to Write",
        "",
        "- Natural single-turn enterprise operations requests "
        "(formal, casual, terse, typos, indirect).",
        "- Mix of clear single-tool intents, missing-argument requests, ambiguous requests, "
        "multi-step requests, no-tool chat/questions, and unsupported "
        "(near-OOD / far-OOD) actions.",
        "- Include negation and corrections (e.g., *'wait, don't send it yet — just save it'*).",
        "- Do **not** include real customer names, emails, PII, or credentials.",
        "",
        "## Suggested Target Mix (300-500 Total)",
        "",
        "| Category | Target Share | Notes |",
        "| --- | --- | --- |",
        "| Clear supported single-tool | ~50% | Spread across all 30 tools where practical |",
        "| Missing required arguments | ~12% | Omit >=1 required param (do not invent) |",
        "| Confusable tool boundaries | ~10% | Draft vs send, cancel vs refund, search vs status |",
        "| Unsupported (`near_ood`/`far_ood`) | ~10% | Plausible requests outside schemas |",
        "| Ambiguous requests | ~8% | Genuinely underspecified between >=2 tools |",
        "| Multi-intent requests | ~5% | Require >=2 separate tool calls |",
        "| No-tool requests | ~5% | General questions, chitchat, conceptual explanations |",
        "",
        "Include casual wording, abbreviations, typos, negation/corrections, and extra background.",
        "",
        "## Submission Format (UTF-8 JSONL)",
        "",
        "Submit one JSON object per line with pseudonymous IDs (`author_id != validator_id`).",
        'Keep `author_kind` strictly equal to `"independent_human"` (no AI-generated queries).',
        "",
        "```json",
        '{"challenge_id": "ch_0001", "catalog_id": "'
        + catalog.catalog_id
        + '", "catalog_version": "'
        + catalog.catalog_version
        + '", "catalog_hash": "'
        + catalog.content_hash()
        + '", "text": "<your original natural request>", "context": null, '
        '"label_type": "single_tool", "routing_decision": "route", '
        '"target_tool": "<domain.tool_name>", "candidate_tools": [], '
        '"missing_arguments": [], "domain": "<domain>", "difficulty": "challenge", '
        '"author_id": "contrib_a", "author_kind": "independent_human", '
        '"validator_id": "reviewer_b", "disagreement_recorded": false, "resolution_notes": null}',
        "```",
        "",
        "## Supported Tool Capabilities (Neutral Reference)",
        "",
    ]
    for domain in catalog.domains:
        lines.append(f"### Domain: `{domain.domain_id}` — {domain.display_name}")
        lines.append("")
        for tool in catalog.filter_tools(domain=domain.domain_id):
            req = ", ".join(tool.required_parameters) if tool.required_parameters else "none"
            lines.append(f"- **`{tool.tool_id}`** ({tool.name}): {tool.description}")
            lines.append(f"  - Required params: `{req}`")
            lines.append(f"  - Limitations: {'; '.join(tool.limitations)}")
        lines.append("")
    return "\n".join(lines)
