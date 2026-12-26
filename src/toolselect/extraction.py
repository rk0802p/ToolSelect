"""Deterministic schema-aware argument extraction, normalization & clarification (Phase 11).

Design invariants:
- Never invent argument names or values not supported by the authoritative tool schema
  and user text.
- Never resolve relative dates against an invented reference clock; require an explicit
  ``reference_datetime`` or emit an unresolved temporal clarification signal.
- Separate extraction (candidate spans & evidence) from normalization (canonical typed
  values) and strict validation (``validation.py``).
- Detect conflicting values (e.g., conflicting currencies or amounts), explicit negation
  (e.g., "skip the customer email" -> ``notify_customer=False``), and unsupported
  requested values (e.g., currency requested for a tool that has no ``currency`` field).
- Works identically on all 30 catalog tools AND dynamic catalog additions driven by schema.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from toolselect.catalog import ToolDefinition
from toolselect.validation import (
    ValidationResult,
    schema_to_dict,
    validate_arguments_against_schema,
)

# ---------------------------------------------------------------------------
# Public structured contracts
# ---------------------------------------------------------------------------


class ArgumentStatus(StrEnum):
    """High-level outcome of extraction + normalization + validation."""

    COMPLETE = "complete"
    MISSING_ARGUMENTS = "missing_arguments"
    INVALID_ARGUMENTS = "invalid_arguments"
    CONFLICTING_ARGUMENTS = "conflicting_arguments"
    AMBIGUOUS_ARGUMENTS = "ambiguous_arguments"


class FieldEvidence(BaseModel):
    """Provenance and transformation trace for a single extracted argument value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field_name: str
    source_text: str
    char_start: int | None = None
    char_end: int | None = None
    original_value: Any
    normalized_value: Any
    method: str
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty_note: str | None = None


class ConflictDetail(BaseModel):
    """Detected contradiction or repeated conflicting value for a field."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field_name: str
    values: list[Any]
    reason: str


class UnsupportedMention(BaseModel):
    """Explicit entity/constraint found in text that the target schema does not support."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    mention: str
    reason: str


class ExtractionResult(BaseModel):
    """Complete structured output from deterministic or learned extraction + validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_id: str
    extraction_method: str
    status: ArgumentStatus
    raw_arguments: dict[str, Any] = Field(default_factory=dict)
    normalized_arguments: dict[str, Any] = Field(default_factory=dict)
    evidence: list[FieldEvidence] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    missing_any_of: list[list[str]] = Field(default_factory=list)
    conflicts: list[ConflictDetail] = Field(default_factory=list)
    unresolved_relative_dates: list[str] = Field(default_factory=list)
    unsupported_mentions: list[UnsupportedMention] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    validation: ValidationResult
    execution_authorized: bool = False


# ---------------------------------------------------------------------------
# Compiled patterns & alias tables
# ---------------------------------------------------------------------------

RE_ORDER_ID: Final[re.Pattern[str]] = re.compile(r"#?(ORD-\d{4,10})\b", re.IGNORECASE)
RE_SKU_ID: Final[re.Pattern[str]] = re.compile(r"\b(SKU-[A-Z0-9\-]{3,16})\b", re.IGNORECASE)
RE_INV_ID: Final[re.Pattern[str]] = re.compile(r"#?(INV-\d{4}-\d{3,6})\b", re.IGNORECASE)
RE_PAY_ID: Final[re.Pattern[str]] = re.compile(r"#?(PAY-\d{4,10})\b", re.IGNORECASE)
RE_DOC_ID: Final[re.Pattern[str]] = re.compile(r"\b(DOC-\d{3,10})\b", re.IGNORECASE)
RE_TSK_ID: Final[re.Pattern[str]] = re.compile(r"\b(TSK-\d{3,10})\b", re.IGNORECASE)
RE_TKT_ID: Final[re.Pattern[str]] = re.compile(r"#?(TKT-\d{4,10})\b", re.IGNORECASE)
RE_CUST_ID: Final[re.Pattern[str]] = re.compile(r"\b(cust_\d{1,10})\b", re.IGNORECASE)
RE_USER_ID: Final[re.Pattern[str]] = re.compile(r"\b(user_\d{1,10})\b", re.IGNORECASE)
RE_SPR_ID: Final[re.Pattern[str]] = re.compile(r"\b(SPR-\d{4}-\d{1,6})\b", re.IGNORECASE)
RE_WH_ID: Final[re.Pattern[str]] = re.compile(r"\b(WH-[A-Z0-9\-]{2,20})\b", re.IGNORECASE)
RE_THREAD_ID: Final[re.Pattern[str]] = re.compile(
    r"\b((?:THR|TH|thread)[_\-][A-Za-z0-9\-]{2,24})\b", re.IGNORECASE
)
RE_CHANNEL: Final[re.Pattern[str]] = re.compile(r"(#[a-z][a-z0-9_\-]{1,40})\b", re.IGNORECASE)
RE_EMAIL: Final[re.Pattern[str]] = re.compile(
    r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b"
)
RE_ISO_DATETIME_TZ: Final[re.Pattern[str]] = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+\-]\d{2}:\d{2}))\b"
)
RE_ISO_DATE: Final[re.Pattern[str]] = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
RE_SLASH_DATE: Final[re.Pattern[str]] = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
RE_MONTH_NAME_DATE: Final[re.Pattern[str]] = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
    re.IGNORECASE,
)
RE_MONTH_ONLY_DAY: Final[re.Pattern[str]] = re.compile(
    r"\b(mid-(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2}(?!,?\s*\d{4}))\b",
    re.IGNORECASE,
)
RE_RELATIVE_DATE: Final[re.Pattern[str]] = re.compile(
    r"\b(today|tomorrow|yesterday|next\s+(?:week|month|quarter|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday)|last\s+(?:week|month|quarter|\d+\s+days?)|"
    r"this\s+(?:week|month|quarter)|in\s+\d+\s+days?)\b",
    re.IGNORECASE,
)
RE_CURRENCY_CODE: Final[re.Pattern[str]] = re.compile(r"\b(USD|EUR|GBP|INR|CAD)\b")
RE_CURRENCY_SYMBOL: Final[re.Pattern[str]] = re.compile(
    r"(?:(US\$|CA\$|C\$|\$|€|£|₹)\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?))"
)
RE_AMOUNT_WITH_CODE: Final[re.Pattern[str]] = re.compile(
    r"\b(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\s*(USD|EUR|GBP|INR|CAD)\b",
    re.IGNORECASE,
)
RE_SYMBOL_TO_CODE: Final[dict[str, str]] = {
    "$": "USD",
    "US$": "USD",
    "€": "EUR",
    "£": "GBP",
    "₹": "INR",
    "CA$": "CAD",
    "C$": "CAD",
}
MONTH_MAP: Final[dict[str, int]] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

# Alias dictionaries for enum fields (lowercased phrases -> canonical enum value)
ENUM_ALIASES: Final[dict[str, dict[str, tuple[str, ...]]]] = {
    "reason": {
        "damaged_item": ("damaged", "arrived broken", "broken", "cracked", "smashed", "dented"),
        "wrong_item": (
            "wrong item",
            "wrong size",
            "wrong jacket",
            "wrong product",
            "incorrect item",
        ),
        "late_delivery": ("late delivery", "arrived late", "delayed delivery", "missed delivery"),
        "returned_unused": ("returned unused", "unopened return", "sent back unused", "returned"),
        "defective": ("defective", "malfunctioning", "faulty", "doesn't work", "stopped working"),
    },
    "reason_code": {
        "duplicate_charge": (
            "duplicate charge",
            "double-charged",
            "double charged",
            "billed twice",
            "charged twice",
        ),
        "unrecognized_fee": (
            "unrecognized fee",
            "unknown fee",
            "mystery fee",
            "unauthorized fee",
            "overage fee",
        ),
        "incorrect_amount": (
            "incorrect amount",
            "wrong amount",
            "overcharged",
            "wrong total",
            "billing discrepancy",
        ),
        "tax_error": ("tax error", "incorrect tax", "wrong tax", "tax miscalculation"),
        "service_not_rendered": (
            "service not rendered",
            "never delivered",
            "not provided",
            "undelivered service",
        ),
    },
    "status": {
        "in_progress": ("in progress", "in-progress", "working on"),
        "in_review": ("in review", "in-review", "under review", "ready for review"),
        "todo": ("to do", "to-do", "backlog"),
        "done": ("done", "completed", "finished"),
        "blocked": ("blocked", "stuck"),
        "cancelled": ("cancelled", "canceled"),
        "overdue": ("overdue", "past due", "late"),
        "disputed": ("disputed", "under dispute"),
        "draft": ("draft", "unsent"),
        "issued": ("issued",),
        "paid": ("paid",),
        "void": ("void", "voided"),
        "pending": ("pending", "waiting"),
        "processing": ("processing",),
        "shipped": ("shipped", "in transit"),
        "delivered": ("delivered",),
        "refunded": ("refunded",),
        "open": ("open", "reopened"),
        "escalated": ("escalated",),
        "resolved": ("resolved", "fixed"),
        "closed": ("closed",),
    },
    "target_tier": {
        "tier_2": ("tier 2", "tier-2", "tier_2", "l2"),
        "tier_3": ("tier 3", "tier-3", "tier_3", "l3"),
        "security": ("security", "secops", "infosec"),
        "billing_specialist": ("billing specialist", "billing_specialist", "billing team"),
    },
    "style": {
        "bullets": ("bullet", "bullets", "bullet points", "bullet-point"),
        "executive": ("executive", "exec summary"),
        "brief": ("brief", "short", "tl;dr", "tldr", "concise"),
    },
    "channel": {
        "internal": ("internal", "slack", "chat", "team channel"),
        "email": ("email", "mail"),
        "all": ("all channels", "all"),
    },
    "category": {
        "sop": ("sop", "standard operating procedure"),
        "policy": ("policy", "policies"),
        "memo": ("memo", "memorandum"),
        "runbook": ("runbook", "playbook"),
        "note": ("note", "notes"),
        "technical": ("technical", "bug", "error", "outage", "sso", "login", "crash", "timeout"),
        "billing": ("billing", "invoice", "receipt", "charge", "payment"),
        "account": ("account", "password", "profile", "access"),
        "order": ("order", "shipment", "delivery", "refund"),
        "feature_request": ("feature request", "feature_request", "enhancement"),
    },
    "priority": {
        "urgent": ("urgent", "critical", "asap", "p0", "sev0", "sev1", "emergency"),
        "high": ("high priority", "high-priority", "priority: high", "high"),
        "medium": ("medium priority", "medium-priority", "normal priority", "medium"),
        "low": ("low priority", "low-priority", "low"),
    },
    "initial_status": {
        "draft": ("draft", "save as draft"),
        "issued": ("issue ", "issued", "issue a ", "send immediately"),
    },
}


def _normalize_number_str(raw: str) -> float:
    return float(raw.replace(",", ""))


def _parse_explicit_date(text: str) -> list[tuple[int, int, str, str]]:
    """Return list of (start, end, original, iso_yyyy_mm_dd) for explicit dates."""
    found: list[tuple[int, int, str, str]] = []
    used_spans: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= us or s >= ue) for us, ue in used_spans)

    for m in RE_ISO_DATE.finditer(text):
        # Skip if part of ISO datetime
        if m.end() < len(text) and text[m.end()] == "T":
            continue
        raw = m.group(1)
        try:
            date.fromisoformat(raw)
        except ValueError:
            continue
        found.append((m.start(1), m.end(1), raw, raw))
        used_spans.append((m.start(1), m.end(1)))

    for m in RE_SLASH_DATE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        mm, dd, yyyy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            iso = date(yyyy, mm, dd).isoformat()
        except ValueError:
            continue
        found.append((m.start(), m.end(), m.group(0), iso))
        used_spans.append((m.start(), m.end()))

    for m in RE_MONTH_NAME_DATE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        mon = MONTH_MAP.get(m.group(1).lower())
        dd = int(m.group(2))
        yyyy = int(m.group(3))
        if mon is None:
            continue
        try:
            iso = date(yyyy, mon, dd).isoformat()
        except ValueError:
            continue
        found.append((m.start(), m.end(), m.group(0), iso))
        used_spans.append((m.start(), m.end()))

    found.sort(key=lambda item: item[0])
    return found


def _resolve_relative_date_if_anchored(
    phrase: str,
    reference_datetime: datetime | None,
) -> str | None:
    """Resolve simple relative dates ONLY when an explicit reference_datetime is provided."""
    if reference_datetime is None:
        return None
    low = phrase.strip().lower()
    ref_date = reference_datetime.date()
    if low == "today":
        return ref_date.isoformat()
    if low == "tomorrow":
        return (ref_date + timedelta(days=1)).isoformat()
    if low == "yesterday":
        return (ref_date - timedelta(days=1)).isoformat()
    m_in = re.fullmatch(r"in\s+(\d+)\s+days?", low)
    if m_in:
        return (ref_date + timedelta(days=int(m_in.group(1)))).isoformat()
    m_last = re.fullmatch(r"last\s+(\d+)\s+days?", low)
    if m_last:
        return (ref_date - timedelta(days=int(m_last.group(1)))).isoformat()
    return None


def _extract_quoted_value(text: str, label_patterns: list[str]) -> tuple[str, int, int] | None:
    for pat in label_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            val = m.group(1).strip()
            if val:
                return val, m.start(1), m.end(1)
    return None


def _match_enum_in_text(
    text: str,
    field_name: str,
    allowed: list[str],
) -> tuple[list[tuple[str, str, int, int]], list[str]]:
    """Return (matches, conflicting_values). Each match is (canonical, source, start, end)."""
    low = text.lower()
    alias_map = ENUM_ALIASES.get(field_name, {})
    hits: list[tuple[str, str, int, int]] = []
    seen_canon: set[str] = set()

    for canon in allowed:
        candidates = list(alias_map.get(canon, ()))
        # Always include canonical form and space-separated form
        candidates.append(canon.lower())
        space_form = canon.lower().replace("_", " ")
        if space_form not in candidates:
            candidates.append(space_form)
        # Longest phrase first to prevent partial shadowing
        candidates.sort(key=len, reverse=True)
        for phrase in candidates:
            if len(phrase) < 2:
                continue
            pat = re.compile(rf"(?<![a-z0-9_]){re.escape(phrase)}(?![a-z0-9_])", re.IGNORECASE)
            m = pat.search(low)
            if m:
                # Special guard for "open" as verb ("open a ticket", "open document")
                if field_name == "status" and canon == "open":
                    after = low[m.end() : m.end() + 18]
                    if re.match(r"^\s+(?:a|an|the|new|doc|document|ticket)\b", after):
                        continue
                # Special guard for "note" as verb/noun when looking up category
                if (
                    field_name == "category"
                    and canon == "note"
                    and ("add a note" in low or "add an internal note" in low)
                ):
                    continue
                if canon not in seen_canon:
                    hits.append((canon, text[m.start() : m.end()], m.start(), m.end()))
                    seen_canon.add(canon)
                break

    if len(hits) <= 1:
        return hits, []
    return hits, [h[0] for h in hits]


def _extract_customer_name(text: str) -> tuple[str, int, int] | None:
    m_cust = RE_CUST_ID.search(text)
    if m_cust:
        return m_cust.group(1), m_cust.start(1), m_cust.end(1)
    m_email = RE_EMAIL.search(text)
    if m_email:
        return m_email.group(1), m_email.start(1), m_email.end(1)
    m_name = re.search(
        r"\b(?:for|from|by|sent\s+to|placed\s+by|customer)\s+"
        r"([A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,3})",
        text,
    )
    if m_name:
        cand = m_name.group(1).strip().rstrip(".,;:")
        if cand.lower() not in {
            "usd",
            "eur",
            "gbp",
            "inr",
            "cad",
            "jan",
            "january",
            "feb",
            "february",
            "mar",
            "march",
            "apr",
            "april",
            "may",
            "jun",
            "june",
            "jul",
            "july",
            "aug",
            "august",
            "sep",
            "september",
            "oct",
            "october",
            "nov",
            "november",
            "dec",
            "december",
        }:
            return cand, m_name.start(1), m_name.end(1)
    return None


def _extract_line_items(text: str) -> list[dict[str, Any]]:
    """Extract structured invoice line_items from common natural-language patterns."""
    items: list[dict[str, Any]] = []
    # Pattern 1: "2 hours of consulting at $150 each" / "1 annual license priced at $1200"
    pat1 = re.compile(
        r"(?<![\-\d/])\b(\d+)\s+([A-Za-z][A-Za-z0-9\s\-]{2,45}?)\s+(?:priced\s+at|at|@)\s+"
        r"(?:US\$|CA\$|\$|€|£|₹)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
        r"(?:\s+each)?",
        re.IGNORECASE,
    )
    for m in pat1.finditer(text):
        qty = int(m.group(1))
        desc = m.group(2).strip().rstrip(".,;:")
        price = _normalize_number_str(m.group(3))
        if qty >= 1 and price > 0 and len(desc) >= 2:
            items.append({"description": desc, "quantity": qty, "unit_price": price})

    # Pattern 2: "line item 'Onboarding Setup' qty 1 at $500"
    if not items:
        pat2 = re.compile(
            r"['\"]([^'\"]{2,80})['\"]\s*(?:qty|quantity|x)\s*(\d+)\s*(?:at|@)\s*"
            r"(?:US\$|CA\$|\$|€|£|₹)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)",
            re.IGNORECASE,
        )
        for m in pat2.finditer(text):
            items.append(
                {
                    "description": m.group(1).strip(),
                    "quantity": int(m.group(2)),
                    "unit_price": _normalize_number_str(m.group(3)),
                }
            )
    return items


def _generate_clarification_questions(
    tool: ToolDefinition,
    missing_fields: list[str],
    missing_any_of: list[list[str]],
    conflicts: list[ConflictDetail],
    unresolved_relative_dates: list[str],
    validation: ValidationResult,
) -> list[str]:
    """Generate concise clarification questions tied strictly to schema fields."""
    props = schema_to_dict(tool).get("properties", {})
    questions: list[str] = []

    for c in conflicts:
        questions.append(
            f"Conflicting values detected for '{c.field_name}' ({c.values}). "
            "Which value should be used?"
        )

    for rel in unresolved_relative_dates:
        questions.append(
            "Please provide an explicit calendar date (YYYY-MM-DD) instead of "
            f"relative date '{rel}'."
        )

    for group in missing_any_of:
        joined = " or ".join(group)
        questions.append(f"Please provide at least one of the following identifiers: {joined}.")
    # Avoid duplicating branch fields already mentioned in missing_any_of
    any_of_fields = {f for g in missing_any_of for f in g}

    for fname in missing_fields:
        if fname in any_of_fields:
            continue
        p = props.get(fname, {})
        desc = p.get("description", "").strip()
        if p.get("enum"):
            opts = ", ".join(str(x) for x in p["enum"])
            questions.append(f"What value should be used for '{fname}'? (Allowed: {opts})")
        elif p.get("format") == "date":
            questions.append(f"What explicit date (YYYY-MM-DD) should be used for '{fname}'?")
        elif p.get("format") == "date-time":
            questions.append(
                "What explicit timestamp with timezone (e.g. 2026-12-28T14:30:00Z) "
                f"should be used for '{fname}'?"
            )
        elif fname == "line_items":
            questions.append(
                "Please provide at least one line item with description, quantity, and unit_price."
            )
        elif desc:
            questions.append(f"Please provide '{fname}' ({desc}).")
        else:
            questions.append(f"Please provide a value for required field '{fname}'.")

    for issue in validation.issues:
        if issue.code in {"missing_required", "missing_any_of"}:
            continue
        questions.append(f"Invalid value for '{issue.path}': {issue.message}")

    return questions


def _detect_currency_mentions(text: str) -> tuple[list[tuple[str, str, int, int]], list[str]]:
    """Detect all currency codes and symbols, returning (mentions, unique_codes)."""
    mentions: list[tuple[str, str, int, int]] = []
    seen_codes: list[str] = []

    for m in RE_CURRENCY_CODE.finditer(text):
        code = m.group(1).upper()
        mentions.append((code, m.group(1), m.start(1), m.end(1)))
        if code not in seen_codes:
            seen_codes.append(code)

    for m in RE_CURRENCY_SYMBOL.finditer(text):
        sym = m.group(1)
        code = RE_SYMBOL_TO_CODE.get(sym, "USD")
        mentions.append((code, sym, m.start(1), m.end(1)))
        if code not in seen_codes:
            seen_codes.append(code)

    return mentions, seen_codes


def extract_and_normalize_arguments(
    text: str,
    tool: ToolDefinition,
    *,
    reference_datetime: datetime | None = None,
) -> ExtractionResult:
    """Deterministically extract, normalize, and validate arguments for a tool schema."""
    cleaned = text.strip()
    schema_dict = schema_to_dict(tool)
    props: dict[str, Any] = schema_dict.get("properties", {})
    raw_args: dict[str, Any] = {}
    norm_args: dict[str, Any] = {}
    evidence: list[FieldEvidence] = []
    conflicts: list[ConflictDetail] = []
    unsupported_mentions: list[UnsupportedMention] = []
    unresolved_relative: list[str] = []

    def _record(
        field_name: str,
        orig: Any,
        norm: Any,
        source: str,
        start: int | None,
        end: int | None,
        method: str,
        confidence: float,
        note: str | None = None,
    ) -> None:
        raw_args[field_name] = orig
        norm_args[field_name] = norm
        evidence.append(
            FieldEvidence(
                field_name=field_name,
                source_text=source,
                char_start=start,
                char_end=end,
                original_value=orig,
                normalized_value=norm,
                method=method,
                confidence=round(float(confidence), 3),
                uncertainty_note=note,
            )
        )

    # 1. Detect currency mentions (also catch unsupported currency mentions!)
    currency_mentions, unique_currencies = _detect_currency_mentions(cleaned)
    if "currency" in props:
        allowed_curr = list(props["currency"].get("enum", []))
        if len(unique_currencies) > 1:
            conflicts.append(
                ConflictDetail(
                    field_name="currency",
                    values=unique_currencies,
                    reason=(
                        f"Multiple conflicting currencies found in request: {unique_currencies}."
                    ),
                )
            )
        elif len(unique_currencies) == 1:
            code = unique_currencies[0]
            _, src, s, e = currency_mentions[0]
            if not allowed_curr or code in allowed_curr:
                _record("currency", src, code, src, s, e, "currency_norm", 0.96)
            else:
                _record(
                    "currency",
                    src,
                    code,
                    src,
                    s,
                    e,
                    "currency_norm",
                    0.70,
                    f"Currency {code} not in tool enum {allowed_curr}.",
                )
    elif currency_mentions:
        # Tool has NO currency property — explicitly record as unsupported mention, NEVER invent!
        for code in unique_currencies:
            unsupported_mentions.append(
                UnsupportedMention(
                    kind="unsupported_argument",
                    mention=code,
                    reason=f"Tool '{tool.tool_id}' schema does not define a 'currency' parameter.",
                )
            )

    # 2. Extract strongly typed ID fields using regex patterns
    id_extractors: dict[str, re.Pattern[str]] = {
        "order_id": RE_ORDER_ID,
        "sku": RE_SKU_ID,
        "invoice_id": RE_INV_ID,
        "payment_id": RE_PAY_ID,
        "document_id": RE_DOC_ID,
        "task_id": RE_TSK_ID,
        "ticket_id": RE_TKT_ID,
        "sprint_id": RE_SPR_ID,
        "warehouse_id": RE_WH_ID,
        "reply_to_thread_id": RE_THREAD_ID,
    }
    for fname, pat in id_extractors.items():
        if fname not in props:
            continue
        matches = list(pat.finditer(cleaned))
        if not matches:
            continue
        vals = list(dict.fromkeys(m.group(1).upper() for m in matches))
        if len(vals) > 1:
            conflicts.append(
                ConflictDetail(
                    field_name=fname,
                    values=vals,
                    reason=f"Multiple distinct values found for '{fname}': {vals}.",
                )
            )
            continue
        m = matches[0]
        raw_val = m.group(1)
        norm_val = raw_val.upper() if fname != "reply_to_thread_id" else raw_val
        _record(fname, raw_val, norm_val, m.group(0), m.start(1), m.end(1), "regex_id", 0.99)

    if "reference_id" in props:
        ref_matches = list(RE_INV_ID.finditer(cleaned)) + list(RE_PAY_ID.finditer(cleaned))
        ref_matches.sort(key=lambda m: m.start())
        vals = list(dict.fromkeys(m.group(1).upper() for m in ref_matches))
        if len(vals) > 1:
            conflicts.append(
                ConflictDetail(
                    field_name="reference_id",
                    values=vals,
                    reason=f"Multiple distinct reference IDs found: {vals}.",
                )
            )
        elif len(vals) == 1:
            m = ref_matches[0]
            _record(
                "reference_id",
                m.group(1),
                m.group(1).upper(),
                m.group(0),
                m.start(1),
                m.end(1),
                "regex_id",
                0.98,
            )

    # 3. Customer, assignee, recipient, target, sender, project_id
    if "customer_id" in props:
        cust = _extract_customer_name(cleaned)
        if cust:
            val, s, e = cust
            _record("customer_id", val, val, val, s, e, "entity_pattern", 0.90)
    if "customer_query" in props:
        cust = _extract_customer_name(cleaned)
        if cust:
            val, s, e = cust
            _record("customer_query", val, val, val, s, e, "entity_pattern", 0.85)

    if "assignee_id" in props:
        u_matches = list(RE_USER_ID.finditer(cleaned))
        if u_matches:
            # Prefer user_XX after "to"/"assign"/"for" if multiple
            chosen = u_matches[-1]
            _record(
                "assignee_id",
                chosen.group(1),
                chosen.group(1).lower(),
                chosen.group(0),
                chosen.start(1),
                chosen.end(1),
                "regex_id",
                0.95,
            )
        else:
            m_to = re.search(
                r"\b(?:assign(?:ed)?\s+to|reassign\s+\S+\s+to)\s+([A-Z][a-z]+)\b", cleaned
            )
            if m_to:
                _record(
                    "assignee_id",
                    m_to.group(1),
                    m_to.group(1),
                    m_to.group(0),
                    m_to.start(1),
                    m_to.end(1),
                    "context_name",
                    0.75,
                )

    if "project_id" in props:
        m_proj = re.search(
            r"\b(?:in|to|under|for)\s+project\s+([A-Za-z0-9][A-Za-z0-9_\-]{1,40})\b",
            cleaned,
            re.IGNORECASE,
        )
        if not m_proj:
            m_proj = re.search(
                r"\bproject\s+([A-Za-z0-9][A-Za-z0-9_\-]{1,40})\b", cleaned, re.IGNORECASE
            )
        if m_proj:
            val = m_proj.group(1).strip().rstrip(".,;:")
            _record(
                "project_id",
                val,
                val,
                m_proj.group(0),
                m_proj.start(1),
                m_proj.end(1),
                "context_id",
                0.92,
            )

    if "target" in props:
        m_ch = RE_CHANNEL.search(cleaned)
        if m_ch:
            _record(
                "target",
                m_ch.group(1),
                m_ch.group(1),
                m_ch.group(1),
                m_ch.start(1),
                m_ch.end(1),
                "channel_regex",
                0.97,
            )
        else:
            m_u = RE_USER_ID.search(cleaned)
            if m_u:
                _record(
                    "target",
                    m_u.group(1),
                    m_u.group(1).lower(),
                    m_u.group(1),
                    m_u.start(1),
                    m_u.end(1),
                    "regex_id",
                    0.95,
                )

    if "recipient" in props:
        m_ch = RE_CHANNEL.search(cleaned)
        m_em = RE_EMAIL.search(cleaned)
        m_u = RE_USER_ID.search(cleaned)
        cand = m_ch or m_em or m_u
        if cand:
            _record(
                "recipient",
                cand.group(1),
                cand.group(1),
                cand.group(1),
                cand.start(1),
                cand.end(1),
                "entity_regex",
                0.95,
            )

    if "sender" in props:
        m_from = re.search(
            r"\bfrom\s+([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}|user_\d+)\b",
            cleaned,
            re.IGNORECASE,
        )
        if m_from:
            _record(
                "sender",
                m_from.group(1),
                m_from.group(1),
                m_from.group(0),
                m_from.start(1),
                m_from.end(1),
                "context_email",
                0.95,
            )

    # 4. Emails (arrays `to` / `cc`)
    if "to" in props and props["to"].get("type") == "array":
        all_emails = list(RE_EMAIL.finditer(cleaned))
        cc_emails: list[str] = []
        to_emails: list[str] = []
        cc_start = -1
        m_cc = re.search(r"\bcc\b", cleaned, re.IGNORECASE)
        if m_cc:
            cc_start = m_cc.start()
        for em in all_emails:
            addr = em.group(1)
            if cc_start != -1 and em.start() > cc_start:
                if addr not in cc_emails:
                    cc_emails.append(addr)
            elif addr not in to_emails:
                to_emails.append(addr)
        if to_emails:
            _record(
                "to",
                to_emails,
                to_emails,
                ", ".join(to_emails),
                all_emails[0].start(1),
                all_emails[0].end(1),
                "email_array",
                0.98,
            )
        if cc_emails and "cc" in props:
            _record(
                "cc", cc_emails, cc_emails, ", ".join(cc_emails), None, None, "email_array", 0.95
            )

    # 5. Date-time & explicit dates (never invent clock!)
    if "send_at" in props:
        m_dt = RE_ISO_DATETIME_TZ.search(cleaned)
        if m_dt:
            val = m_dt.group(1)
            _record("send_at", val, val, val, m_dt.start(1), m_dt.end(1), "iso_datetime_tz", 0.99)
        else:
            m_rel = RE_RELATIVE_DATE.search(cleaned)
            if m_rel:
                unresolved_relative.append(m_rel.group(0))

    explicit_dates = _parse_explicit_date(cleaned)
    date_fields = [k for k, v in props.items() if v.get("format") == "date"]
    if date_fields:
        if "date_from" in date_fields and "date_to" in date_fields and len(explicit_dates) >= 2:
            _record(
                "date_from",
                explicit_dates[0][2],
                explicit_dates[0][3],
                explicit_dates[0][2],
                explicit_dates[0][0],
                explicit_dates[0][1],
                "date_norm",
                0.95,
            )
            _record(
                "date_to",
                explicit_dates[1][2],
                explicit_dates[1][3],
                explicit_dates[1][2],
                explicit_dates[1][0],
                explicit_dates[1][1],
                "date_norm",
                0.95,
            )
        elif "due_from" in date_fields and "due_to" in date_fields and len(explicit_dates) >= 2:
            _record(
                "due_from",
                explicit_dates[0][2],
                explicit_dates[0][3],
                explicit_dates[0][2],
                explicit_dates[0][0],
                explicit_dates[0][1],
                "date_norm",
                0.95,
            )
            _record(
                "due_to",
                explicit_dates[1][2],
                explicit_dates[1][3],
                explicit_dates[1][2],
                explicit_dates[1][0],
                explicit_dates[1][1],
                "date_norm",
                0.95,
            )
        elif (
            "created_from" in date_fields
            and "created_to" in date_fields
            and len(explicit_dates) >= 2
        ):
            _record(
                "created_from",
                explicit_dates[0][2],
                explicit_dates[0][3],
                explicit_dates[0][2],
                explicit_dates[0][0],
                explicit_dates[0][1],
                "date_norm",
                0.95,
            )
            _record(
                "created_to",
                explicit_dates[1][2],
                explicit_dates[1][3],
                explicit_dates[1][2],
                explicit_dates[1][0],
                explicit_dates[1][1],
                "date_norm",
                0.95,
            )
        elif len(explicit_dates) == 1:
            d_s, d_e, d_orig, d_iso = explicit_dates[0]
            target_d = date_fields[0]
            for cand_df in ("due_date", "due_before", "date_from", "due_from", "created_from"):
                if cand_df in date_fields:
                    target_d = cand_df
                    break
            _record(target_d, d_orig, d_iso, d_orig, d_s, d_e, "date_norm", 0.95)
        elif not explicit_dates:
            m_rel = RE_RELATIVE_DATE.search(cleaned)
            m_partial = RE_MONTH_ONLY_DAY.search(cleaned)
            if m_rel:
                resolved = _resolve_relative_date_if_anchored(m_rel.group(0), reference_datetime)
                if resolved is not None:
                    target_d = "due_date" if "due_date" in date_fields else date_fields[0]
                    _record(
                        target_d,
                        m_rel.group(0),
                        resolved,
                        m_rel.group(0),
                        m_rel.start(),
                        m_rel.end(),
                        "relative_date_anchored",
                        0.90,
                    )
                else:
                    unresolved_relative.append(m_rel.group(0))
            elif m_partial and (
                "due_date" in props and "due_date" in schema_dict.get("required", [])
            ):
                unresolved_relative.append(m_partial.group(0))

    # 6. Numeric amounts, min/max, limit, max_sentences
    if "amount" in props or "disputed_amount" in props:
        amt_field = "amount" if "amount" in props else "disputed_amount"
        amt_matches: list[tuple[float, str, int, int]] = []
        for m in RE_CURRENCY_SYMBOL.finditer(cleaned):
            amt_matches.append((_normalize_number_str(m.group(2)), m.group(0), m.start(), m.end()))
        for m in RE_AMOUNT_WITH_CODE.finditer(cleaned):
            val = _normalize_number_str(m.group(1))
            if not any(
                abs(existing[0] - val) < 1e-6 and existing[2] <= m.start() <= existing[3]
                for existing in amt_matches
            ):
                amt_matches.append((val, m.group(0), m.start(), m.end()))
        unique_amts = list(dict.fromkeys(round(a[0], 2) for a in amt_matches))
        if len(unique_amts) > 1:
            conflicts.append(
                ConflictDetail(
                    field_name=amt_field,
                    values=unique_amts,
                    reason=f"Multiple distinct monetary amounts detected: {unique_amts}.",
                )
            )
        elif len(amt_matches) >= 1:
            val, src, s, e = amt_matches[0]
            _record(amt_field, src, round(val, 2), src, s, e, "currency_amount", 0.96)

    if "min_amount" in props:
        m_min = re.search(
            r"\b(?:over|above|at\s+least|more\s+than|>=?|min(?:imum)?)\s*(?:US\$|CA\$|\$|€|£|₹)?\s*"
            r"(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)",
            cleaned,
            re.IGNORECASE,
        )
        if m_min:
            _record(
                "min_amount",
                m_min.group(1),
                _normalize_number_str(m_min.group(1)),
                m_min.group(0),
                m_min.start(1),
                m_min.end(1),
                "range_amount",
                0.94,
            )

    if "max_amount" in props:
        m_max = re.search(
            r"\b(?:under|below|at\s+most|less\s+than|<=?|max(?:imum)?)\s*(?:US\$|CA\$|\$|€|£|₹)?\s*"
            r"(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)",
            cleaned,
            re.IGNORECASE,
        )
        if m_max:
            _record(
                "max_amount",
                m_max.group(1),
                _normalize_number_str(m_max.group(1)),
                m_max.group(0),
                m_max.start(1),
                m_max.end(1),
                "range_amount",
                0.94,
            )

    if "limit" in props:
        m_lim = re.search(
            r"\b(?:top|limit|first|up\s+to|max(?:imum)?)\s+(\d{1,3})\b",
            cleaned,
            re.IGNORECASE,
        )
        if m_lim:
            _record(
                "limit",
                m_lim.group(1),
                int(m_lim.group(1)),
                m_lim.group(0),
                m_lim.start(1),
                m_lim.end(1),
                "int_regex",
                0.94,
            )

    if "max_sentences" in props:
        m_ms = re.search(
            r"\b(?:in\s+)?(\d{1,2}|three|four|five|six|seven|eight|nine|ten)\s+(?:bullet(?:s|\s+points?)?|sentences?)\b",
            cleaned,
            re.IGNORECASE,
        )
        if m_ms:
            word_to_int = {
                "three": 3,
                "four": 4,
                "five": 5,
                "six": 6,
                "seven": 7,
                "eight": 8,
                "nine": 9,
                "ten": 10,
            }
            raw_v = m_ms.group(1).lower()
            ival = int(raw_v) if raw_v.isdigit() else word_to_int[raw_v]
            _record(
                "max_sentences",
                m_ms.group(1),
                ival,
                m_ms.group(0),
                m_ms.start(1),
                m_ms.end(1),
                "int_regex",
                0.93,
            )

    # 7. Nested array of objects (`line_items` for finance.create_invoice)
    if "line_items" in props:
        items = _extract_line_items(cleaned)
        if items:
            _record("line_items", items, items, cleaned, None, None, "nested_line_items", 0.85)

    # 8. Booleans with explicit negation awareness
    low = cleaned.lower()
    if "notify_customer" in props:
        if re.search(
            r"\b(?:skip|don'?t|do\s+not|no|without)\b.{0,22}\b(?:customer\s+)?(?:email|notif\w*|notice)\b",
            low,
        ):
            _record(
                "notify_customer", "negated", False, cleaned, None, None, "boolean_negation", 0.92
            )
        elif re.search(r"\b(?:notify|email)\s+(?:the\s+)?customer\b", low):
            _record(
                "notify_customer", "affirmative", True, cleaned, None, None, "boolean_rule", 0.90
            )

    if "include_tracking" in props:
        if re.search(r"\b(?:no|without|skip|exclude)\s+(?:carrier\s+)?tracking\b", low):
            _record(
                "include_tracking", "negated", False, cleaned, None, None, "boolean_negation", 0.94
            )
        elif re.search(r"\b(?:include|with)\s+(?:carrier\s+)?tracking\b", low):
            _record(
                "include_tracking", "affirmative", True, cleaned, None, None, "boolean_rule", 0.92
            )

    if "include_archived" in props:
        if re.search(r"\b(?:include|including|with)\s+archived\b", low):
            _record(
                "include_archived", "affirmative", True, cleaned, None, None, "boolean_rule", 0.94
            )
        elif re.search(r"\b(?:exclude|excluding|without|no)\s+archived\b", low):
            _record(
                "include_archived", "negated", False, cleaned, None, None, "boolean_negation", 0.94
            )

    # 9. Enum fields (skip currency — already handled with conflict detection)
    for fname, p in props.items():
        if fname == "currency" or "enum" not in p:
            continue
        hits, enum_conflicts = _match_enum_in_text(cleaned, fname, list(p["enum"]))
        if enum_conflicts:
            conflicts.append(
                ConflictDetail(
                    field_name=fname,
                    values=enum_conflicts,
                    reason=(
                        f"Multiple conflicting enum values found for '{fname}': {enum_conflicts}."
                    ),
                )
            )
        elif hits:
            canon, src, s, e = hits[0]
            _record(fname, src, canon, src, s, e, "enum_alias", 0.91)

    # 10. Free-text / clause fields (subject, title, body, message, reason, etc.)
    if "subject" in props and "subject" not in norm_args:
        res = _extract_quoted_value(
            cleaned,
            [
                r"\bsubject\s*[:=]?\s*['\"]([^'\"]{2,200})['\"]",
                r"\btitled\s+['\"]([^'\"]{2,200})['\"]",
                r"\babout\s+([^.,;]{3,120}?)(?:\s+saying|\s+with\b|[.,;]|$)",
            ],
        )
        if res:
            _record("subject", res[0], res[0], res[0], res[1], res[2], "clause_regex", 0.80)

    if "title" in props and "title" not in norm_args:
        res = _extract_quoted_value(
            cleaned,
            [
                r"\btitled\s+['\"]([^'\"]{3,200})['\"]",
                r"\btitle\s*[:=]\s*['\"]([^'\"]{3,200})['\"]",
                r":\s*['\"]([^'\"]{3,200})['\"]",
            ],
        )
        if res:
            _record("title", res[0], res[0], res[0], res[1], res[2], "clause_regex", 0.86)

    if "body" in props and "body" not in norm_args:
        res = _extract_quoted_value(
            cleaned,
            [
                r"\bsaying\s+['\"]?([^'\"]{3,500})['\"]?$",
                r"\bbody\s*[:=]\s*['\"]([^'\"]{1,500})['\"]",
                r"\bwith\s+(?:these\s+)?([^.]{5,300})$",
            ],
        )
        if res:
            _record("body", res[0], res[0], res[0], res[1], res[2], "clause_regex", 0.78)

    if "message" in props and "message" not in norm_args:
        res = _extract_quoted_value(
            cleaned,
            [
                r"\b(?:saying|that)\s+['\"]?([^'\"]{3,500})['\"]?(?:\.|$)",
                r"\bmessage\s*[:=]\s*['\"]([^'\"]{1,500})['\"]",
            ],
        )
        if res:
            _record("message", res[0], res[0], res[0], res[1], res[2], "clause_regex", 0.78)

    if "reason" in props and "reason" not in norm_args:
        res = _extract_quoted_value(
            cleaned,
            [
                r"\breason\s*[:=]\s*['\"]?([^'\".;]{3,200})['\"]?",
                r"\bbecause\s+([^.;]{3,200})",
                r"\bdue\s+to\s+([^.;]{3,200})",
            ],
        )
        if res:
            _record("reason", res[0], res[0], res[0], res[1], res[2], "clause_regex", 0.82)

    if "description" in props and "description" not in norm_args:
        res = _extract_quoted_value(
            cleaned,
            [
                r"\b(?:because|for|reporting|about)\s+([^.;]{5,300})",
                r"\bdescription\s*[:=]\s*['\"]([^'\"]{5,300})['\"]",
            ],
        )
        if res:
            _record("description", res[0], res[0], res[0], res[1], res[2], "clause_regex", 0.76)

    if "note" in props and "note" not in norm_args:
        res = _extract_quoted_value(
            cleaned,
            [
                r"\b(?:saying|note)\s*[:=]\s*['\"]?([^'\".]{3,300})['\"]?",
                r"\b(?:saying|comment\s+on\s+\S+:)\s*([^.]{3,300})",
            ],
        )
        if res:
            _record("note", res[0], res[0], res[0], res[1], res[2], "clause_regex", 0.80)

    if "comment" in props and "comment" not in norm_args:
        res = _extract_quoted_value(
            cleaned,
            [r"\bbecause\s+([^.;]{3,200})", r"\bcomment\s*[:=]\s*['\"]([^'\"]{1,200})['\"]"],
        )
        if res:
            _record("comment", res[0], res[0], res[0], res[1], res[2], "clause_regex", 0.80)

    if "focus" in props and "focus" not in norm_args:
        res = _extract_quoted_value(cleaned, [r"\bfocus(?:ing)?\s+on\s+([^.,;]{2,120})"])
        if res:
            _record("focus", res[0], res[0], res[0], res[1], res[2], "clause_regex", 0.85)

    if "resolution_summary" in props and "resolution_summary" not in norm_args:
        res = _extract_quoted_value(cleaned, [r"\bas\s+(duplicate\s+resolved|[^.,;]{3,120})$"])
        if res:
            _record(
                "resolution_summary", res[0], res[0], res[0], res[1], res[2], "clause_regex", 0.72
            )

    if "query" in props and "query" not in norm_args:
        res = _extract_quoted_value(
            cleaned,
            [
                r"\b(?:mentioning|about|for\s+anything|for|covering|regarding)\s+['\"]?([^.,;?]{2,80})['\"]?",
                r"\btagged\s+([A-Za-z0-9_\-\s]+?)(?:\s+and\b|[.,;?]|$)",
            ],
        )
        if res:
            qval = res[0].strip().rstrip("?.!")
            if qval:
                _record("query", qval, qval, qval, res[1], res[2], "clause_regex", 0.78)

    if "tags" in props and props["tags"].get("type") == "array":
        m_tags = re.search(
            r"\btagged\s+([a-z0-9_\-,\s]+?)(?:\s+explaining|\s+with\b|[.,;]|$)",
            cleaned,
            re.IGNORECASE,
        )
        if m_tags:
            raw_t = m_tags.group(1)
            tags = [t.strip().lower() for t in re.split(r"[,&]|\band\b", raw_t) if t.strip()]
            if tags:
                _record(
                    "tags", raw_t, tags, raw_t, m_tags.start(1), m_tags.end(1), "tag_list", 0.88
                )

    # 11. Strict schema validation
    validation = validate_arguments_against_schema(
        tool,
        norm_args,
        has_conflicts=bool(conflicts),
        has_unresolved_relative_dates=bool(unresolved_relative),
    )

    # 12. Classify final ArgumentStatus
    if conflicts:
        status = ArgumentStatus.CONFLICTING_ARGUMENTS
    elif unresolved_relative:
        status = ArgumentStatus.AMBIGUOUS_ARGUMENTS
    elif validation.missing_required or validation.missing_any_of:
        status = ArgumentStatus.MISSING_ARGUMENTS
    elif not validation.is_valid:
        status = ArgumentStatus.INVALID_ARGUMENTS
    else:
        status = ArgumentStatus.COMPLETE

    questions = _generate_clarification_questions(
        tool=tool,
        missing_fields=validation.missing_required,
        missing_any_of=validation.missing_any_of,
        conflicts=conflicts,
        unresolved_relative_dates=unresolved_relative,
        validation=validation,
    )

    return ExtractionResult(
        tool_id=tool.tool_id,
        extraction_method="deterministic_schema_v1",
        status=status,
        raw_arguments=raw_args,
        normalized_arguments=norm_args,
        evidence=evidence,
        missing_fields=validation.missing_required,
        missing_any_of=validation.missing_any_of,
        conflicts=conflicts,
        unresolved_relative_dates=unresolved_relative,
        unsupported_mentions=unsupported_mentions,
        clarification_questions=questions,
        validation=validation,
        execution_authorized=False,
    )
