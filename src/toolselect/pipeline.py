"""Unified Phases 9-11 inference pipeline (routing + policy + extraction + validation).

Safety invariants:
- Phase 9 abstention/clarify/OOD decisions are STRICTLY preserved: when the policy
  does not select a tool, argument extraction is NOT executed (prevents generating
  plausible-looking tool invocations for rejected or ambiguous requests).
- Dynamic catalog additions can use schema-driven extraction directly without
  falsely claiming supervised generalization.
- ``execution_authorized`` is ALWAYS ``False`` (Phase 12 owns permissions & sandbox).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from toolselect.catalog import ToolCatalog, ToolDefinition
from toolselect.extraction import ArgumentStatus, ExtractionResult, extract_and_normalize_arguments
from toolselect.policy import DecisionType, RoutingDecision
from toolselect.slot_tagger import WeakSlotTagger


class ToolProposal(BaseModel):
    """Structured end-to-end tool proposal emitted by the unified Phases 9-11 pipeline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_text: str
    decision_type: DecisionType
    selected_tool: str | None = None
    calibrated_confidence: float | None = None
    routing_reason_code: str
    routing_reason_detail: str
    candidate_tools: list[dict[str, Any]] = Field(default_factory=list)
    extraction_performed: bool = False
    extraction: ExtractionResult | None = None
    proposal_status: str
    clarification_questions: list[str] = Field(default_factory=list)
    execution_ready_proposal: bool = False
    execution_authorized: bool = False
    is_dynamic_catalog_tool: bool = False


def build_proposal_from_routing(
    request_text: str,
    routing: RoutingDecision,
    catalog: ToolCatalog,
    *,
    reference_datetime: datetime | None = None,
    slot_tagger: WeakSlotTagger | None = None,
    dynamic_tool_def: ToolDefinition | None = None,
    retrieval_fallback_candidates: list[dict[str, Any]] | None = None,
) -> ToolProposal:
    """Apply Phase 11 extraction & validation ONLY when Phase 9 selected a tool."""
    candidates = list(routing.candidate_tools)
    if retrieval_fallback_candidates and not candidates:
        candidates = list(retrieval_fallback_candidates)

    # Strict abstention preservation: NEVER extract arguments for rejected/ambiguous requests
    if routing.decision_type not in {DecisionType.ROUTE, DecisionType.NEEDS_ARGUMENTS} or (
        routing.selected_tool is None
    ):
        return ToolProposal(
            request_text=request_text,
            decision_type=routing.decision_type,
            selected_tool=None,
            calibrated_confidence=routing.calibrated_confidence,
            routing_reason_code=routing.reason_code,
            routing_reason_detail=routing.reason_detail,
            candidate_tools=candidates,
            extraction_performed=False,
            extraction=None,
            proposal_status=f"routing_{routing.decision_type.value}",
            clarification_questions=[],
            execution_ready_proposal=False,
            execution_authorized=False,
        )

    tool_id = routing.selected_tool
    is_dynamic = False
    tool_def: ToolDefinition | None = None
    if dynamic_tool_def is not None and dynamic_tool_def.tool_id == tool_id:
        tool_def = dynamic_tool_def
        is_dynamic = True
    else:
        tool_def = (
            catalog.get_tool(tool_id) if tool_id in {t.tool_id for t in catalog.tools} else None
        )

    if tool_def is None:
        return ToolProposal(
            request_text=request_text,
            decision_type=DecisionType.ABSTAIN,
            selected_tool=None,
            calibrated_confidence=routing.calibrated_confidence,
            routing_reason_code="unknown_tool_id",
            routing_reason_detail=f"Selected tool {tool_id!r} not found in authoritative catalog.",
            candidate_tools=candidates,
            extraction_performed=False,
            extraction=None,
            proposal_status="blocked_unknown_tool",
            clarification_questions=[],
            execution_ready_proposal=False,
            execution_authorized=False,
        )

    if slot_tagger is not None and not is_dynamic:
        ext = slot_tagger.extract(request_text, tool_def)
    else:
        ext = extract_and_normalize_arguments(
            request_text,
            tool_def,
            reference_datetime=reference_datetime,
        )

    if ext.status == ArgumentStatus.COMPLETE and ext.validation.is_execution_ready:
        final_decision = DecisionType.ROUTE
        proposal_status = "ready_for_phase12_auth"
        ready = True
    elif ext.status == ArgumentStatus.MISSING_ARGUMENTS:
        final_decision = DecisionType.NEEDS_ARGUMENTS
        proposal_status = "needs_arguments"
        ready = False
    elif ext.status in {ArgumentStatus.CONFLICTING_ARGUMENTS, ArgumentStatus.AMBIGUOUS_ARGUMENTS}:
        final_decision = DecisionType.CLARIFY
        proposal_status = ext.status.value
        ready = False
    else:
        final_decision = DecisionType.NEEDS_ARGUMENTS
        proposal_status = "invalid_arguments"
        ready = False

    return ToolProposal(
        request_text=request_text,
        decision_type=final_decision,
        selected_tool=tool_id,
        calibrated_confidence=routing.calibrated_confidence,
        routing_reason_code=routing.reason_code,
        routing_reason_detail=routing.reason_detail,
        candidate_tools=candidates,
        extraction_performed=True,
        extraction=ext,
        proposal_status=proposal_status,
        clarification_questions=ext.clarification_questions,
        execution_ready_proposal=ready,
        execution_authorized=False,
        is_dynamic_catalog_tool=is_dynamic,
    )


def predict_unified_proposal(
    request_text: str,
    *,
    policy_artifact_path: str | Path,
    catalog: ToolCatalog,
    reference_datetime: datetime | None = None,
    slot_tagger_dir: str | Path | None = None,
    local_files_only: bool = True,
) -> ToolProposal:
    """Run the full Phase 9 -> Phase 11 pipeline on one natural-language request."""
    from toolselect.phase9_experiments import predict_with_policy

    routing = predict_with_policy(
        policy_artifact=policy_artifact_path,
        text=request_text,
        local_files_only=local_files_only,
    )
    tagger = WeakSlotTagger.load(slot_tagger_dir) if slot_tagger_dir is not None else None
    return build_proposal_from_routing(
        request_text,
        routing,
        catalog,
        reference_datetime=reference_datetime,
        slot_tagger=tagger,
    )
