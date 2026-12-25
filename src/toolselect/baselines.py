"""Phase 4 routing baselines: deterministic keyword rules & sparse classical ML.

Models implemented:
- Model 0: ``KeywordToolRouter`` (non-ML, deterministic domain/action rules).
- Model 1: ``MultinomialNB`` over count or TF-IDF features.
- Model 2: ``LogisticRegression`` over sparse TF-IDF features.
- Model 3: ``LinearSVC`` over sparse TF-IDF features (decision-function scores
  only — never fabricates ``predict_proba`` or calibrated probabilities).

Anti-leakage guarantees:
- ``predict_records()`` strictly calls ``extract_model_inputs(record)`` so
  labels, decisions, provenance, group IDs, and slice tags cannot enter models.
- Vectorizer and classifier live inside one scikit-learn ``Pipeline``, so
  ``fit()`` always learns vocabulary/IDF strictly from the training fold.
- No dense ``.toarray()`` conversions anywhere in the pipeline.
"""

from __future__ import annotations

import re
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from toolselect.dataset import DatasetRecord, extract_model_inputs
from toolselect.evaluation import ScoreKind, ToolPrediction, rank_scores

VectorizerKind = Literal[
    "word_unigram",
    "word_bigram",
    "char_wb",
    "combined_word_char",
    "count_word_bigram",
]

ModelFamily = Literal[
    "keyword_rules",
    "multinomial_nb",
    "logistic_regression",
    "linear_svc",
]

MODEL_FAMILY_SCORE_KIND: Final[dict[ModelFamily, ScoreKind]] = {
    "keyword_rules": ScoreKind.KEYWORD_HEURISTIC,
    "multinomial_nb": ScoreKind.PROBABILITY_UNCALIBRATED,
    "logistic_regression": ScoreKind.PROBABILITY_UNCALIBRATED,
    "linear_svc": ScoreKind.DECISION_FUNCTION,
}


def prepare_text_input(text: str, context: str | None = None) -> str:
    """Combine approved model-input fields deterministically."""
    cleaned = text.strip()
    if context and context.strip():
        return f"{cleaned}\n{context.strip()}"
    return cleaned


class ToolRouter(Protocol):
    """Common prediction protocol for keyword, classical, and future neural routers."""

    model_family: str
    score_kind: ScoreKind
    classes_: tuple[str, ...]

    def predict_texts(
        self,
        texts: Sequence[str],
        *,
        example_ids: Sequence[str] | None = None,
        top_k: int = 5,
    ) -> list[ToolPrediction]: ...


# ---------------------------------------------------------------------------
# Model 0: Deterministic keyword / phrase rule baseline (no ML dependencies)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KeywordRule:
    """Deterministic lexical matching rule derived from catalog/domain semantics.

    NOTE: Rules intentionally avoid copying catalog ``positive_examples``,
    ``negative_examples``, or any held-out dataset utterances. They encode
    general action verbs, domain nouns, common shorthand, and simple negation
    guards so we measure an honest non-ML baseline.
    """

    tool_id: str
    phrases: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    entity_patterns: tuple[str, ...] = ()
    negative_phrases: tuple[str, ...] = ()
    boost_if_negated_phrases: tuple[str, ...] = ()
    priority: int = 0


DEFAULT_KEYWORD_RULES: Final[tuple[KeywordRule, ...]] = (
    # --- Finance & billing ---
    KeywordRule(
        tool_id="finance.search_invoices",
        phrases=(
            "overdue invoices",
            "draft invoices",
            "open invoices",
            "paid invoices",
            "unpaid invoices",
            "list invoices",
            "find invoices",
            "search invoices",
            "pull up invoices",
            "all invoices",
            "latest invoice",
            "recent invoices",
            "invoices for",
            "invoices from",
            "invoices over",
        ),
        keywords=("invoices", "invs", "overdue", "billing history", "receivables"),
        negative_phrases=("create invoice", "new invoice", "fresh invoice", "draft an invoice"),
        priority=1,
    ),
    KeywordRule(
        tool_id="finance.get_invoice_details",
        phrases=(
            "invoice details",
            "line items",
            "itemized",
            "breakdown of invoice",
            "full invoice",
            "open invoice",
            "show invoice",
            "view invoice",
            "fetch invoice",
            "tax breakdown",
        ),
        keywords=("breakdown", "subtotal", "tax", "inv"),
        entity_patterns=(r"\binv[-_ ]?\d{2,}\b",),
        negative_phrases=("create invoice", "dispute", "paid", "payment fail", "bounce"),
        priority=2,
    ),
    KeywordRule(
        tool_id="finance.get_payment_status",
        phrases=(
            "payment status",
            "did payment",
            "payment fail",
            "payment go through",
            "payment clear",
            "payment settle",
            "payment bounce",
            "actually paid",
            "has been paid",
            "card payment",
            "ach payment",
            "refund cleared",
            "wire status",
            "settlement status",
            "check payment",
        ),
        keywords=("payment", "paid", "settled", "settlement", "cleared", "bounced", "pay"),
        entity_patterns=(r"\bpay[-_ ]?\d{2,}\b",),
        priority=4,
    ),
    KeywordRule(
        tool_id="finance.create_invoice",
        phrases=(
            "create invoice",
            "create an invoice",
            "create a draft invoice",
            "new invoice",
            "fresh invoice",
            "generate invoice",
            "generate an invoice",
            "issue invoice",
            "issue an invoice",
            "prepare invoice",
            "prepare a fresh invoice",
            "draft an invoice",
            "bill customer",
            "make an invoice",
        ),
        keywords=("unit price", "line item", "billable", "consulting hours"),
        negative_phrases=("don't create", "do not create", "search invoice", "list invoice"),
        priority=5,
    ),
    KeywordRule(
        tool_id="finance.flag_billing_dispute",
        phrases=(
            "billing dispute",
            "flag dispute",
            "open dispute",
            "file a dispute",
            "dispute invoice",
            "dispute charge",
            "duplicate charge",
            "double charged",
            "charged twice",
            "overcharged",
            "erroneous charge",
            "unauthorized charge",
            "contest invoice",
            "flag this invoice",
        ),
        keywords=("dispute", "overcharged", "duplicate charge", "contest", "fraudulent"),
        priority=6,
    ),
    # --- Communication ---
    KeywordRule(
        tool_id="communication.draft_email",
        phrases=(
            "draft email",
            "draft an email",
            "draft a reply",
            "prepare the reply",
            "prepare a draft",
            "save as draft",
            "save a draft",
            "write up an email",
            "compose a draft",
            "for review first",
            "before sending",
            "not send it",
            "don't send",
            "do not send",
            "without sending",
            "hold off on sending",
        ),
        keywords=("draft", "compose", "unsent"),
        boost_if_negated_phrases=("send",),
        priority=6,
    ),
    KeywordRule(
        tool_id="communication.send_email",
        phrases=(
            "send email",
            "send an email",
            "send the email",
            "email right now",
            "fire off an email",
            "dispatch email",
            "deliver email",
            "send immediately",
            "mail to",
            "reply to",
        ),
        keywords=("email", "subject", "mail"),
        negative_phrases=(
            "don't send",
            "do not send",
            "not send",
            "without sending",
            "draft",
            "find emails",
            "search emails",
            "before sending",
            "for review",
        ),
        priority=2,
    ),
    KeywordRule(
        tool_id="communication.send_internal_message",
        phrases=(
            "post in",
            "post to",
            "send internal",
            "internal message",
            "slack channel",
            "team channel",
            "dm ",
            "direct message",
            "ping ",
            "message #",
            "drop a note in",
            "announce in",
        ),
        keywords=("slack", "ping", "dm", "channel"),
        entity_patterns=(r"#[a-z][a-z0-9_-]{1,}",),
        negative_phrases=("ticket note", "internal note to ticket", "note on ticket"),
        priority=4,
    ),
    KeywordRule(
        tool_id="communication.schedule_notification",
        phrases=(
            "schedule notification",
            "schedule a reminder",
            "remind me",
            "remind ",
            "set a reminder",
            "schedule alert",
            "send reminder at",
            "notify at",
            "ping me at",
            "scheduled message",
        ),
        keywords=("remind", "reminder", "schedule", "scheduled", "notify"),
        priority=5,
    ),
    KeywordRule(
        tool_id="communication.search_messages",
        phrases=(
            "find emails",
            "search emails",
            "search messages",
            "find messages",
            "look up messages",
            "emails from",
            "messages from",
            "messages mentioning",
            "past emails",
            "email thread",
            "message history",
            "in slack from",
        ),
        keywords=("inbox", "thread", "threads", "correspondence", "mentions"),
        negative_phrases=("send email", "draft email"),
        priority=4,
    ),
    # --- Customer support ---
    KeywordRule(
        tool_id="support.search_tickets",
        phrases=(
            "search tickets",
            "find tickets",
            "list tickets",
            "show tickets",
            "open tickets",
            "pending tickets",
            "urgent tickets",
            "billing tickets",
            "support tickets",
            "all tickets",
            "tickets opened",
            "tickets with",
        ),
        keywords=("tickets", "tkts", "queue"),
        negative_phrases=("create ticket", "new ticket", "open a ticket"),
        priority=2,
    ),
    KeywordRule(
        tool_id="support.create_ticket",
        phrases=(
            "create ticket",
            "create a ticket",
            "open a ticket",
            "open ticket",
            "file a ticket",
            "file ticket",
            "log a ticket",
            "submit a ticket",
            "new support ticket",
            "high-priority support ticket",
            "raise a ticket",
        ),
        keywords=("reported", "customer issue"),
        negative_phrases=("escalate", "internal note", "don't create"),
        priority=5,
    ),
    KeywordRule(
        tool_id="support.update_ticket_status",
        phrases=(
            "mark ticket",
            "mark support ticket",
            "move ticket",
            "close ticket",
            "reopen ticket",
            "resolve ticket",
            "ticket status",
            "set ticket",
            "update ticket status",
            "as resolved",
            "as pending",
            "as closed",
            "to pending",
            "to resolved",
            "to open",
        ),
        keywords=("resolved", "reopen", "close", "pending"),
        entity_patterns=(r"\btkt[-_ ]?\d{2,}\b",),
        negative_phrases=("escalate", "internal note", "add note", "don't close"),
        priority=4,
    ),
    KeywordRule(
        tool_id="support.escalate_ticket",
        phrases=(
            "escalate ticket",
            "escalate tkt",
            "bump to tier",
            "move to tier",
            "page security",
            "page on-call",
            "on-call",
            "tier_2",
            "tier_3",
            "tier 2",
            "tier 3",
            "sla breach",
            "security escalation",
        ),
        keywords=("escalate", "escalating", "escalation", "tier_3", "tier_2", "page", "on-call"),
        entity_patterns=(r"\btkt[-_ ]?\d{2,}\b",),
        negative_phrases=("don't escalate", "do not escalate", "without escalating"),
        priority=6,
    ),
    KeywordRule(
        tool_id="support.add_ticket_note",
        phrases=(
            "internal note",
            "add a note",
            "add note",
            "comment on ticket",
            "leave a note",
            "note to ticket",
            "note on tkt",
            "agent note",
            "log findings on ticket",
        ),
        keywords=("note", "comment", "annotation", "workaround"),
        entity_patterns=(r"\btkt[-_ ]?\d{2,}\b",),
        negative_phrases=("post in", "slack", "email customer"),
        priority=5,
    ),
    # --- E-commerce ---
    KeywordRule(
        tool_id="commerce.search_orders",
        phrases=(
            "search orders",
            "find orders",
            "list orders",
            "show orders",
            "pending orders",
            "recent orders",
            "all orders",
            "orders for",
            "orders from",
            "orders over",
            "cancelled orders",
            "shipped orders",
        ),
        keywords=("orders", "purchases"),
        negative_phrases=("cancel order", "refund"),
        priority=2,
    ),
    KeywordRule(
        tool_id="commerce.get_order_status",
        phrases=(
            "order status",
            "track order",
            "tracking",
            "already shipped",
            "has it shipped",
            "where is order",
            "delivery status",
            "carrier status",
            "shipment status",
            "eta for order",
            "check order",
        ),
        keywords=("track", "tracking", "shipment", "shipped", "carrier", "delivery", "eta"),
        entity_patterns=(r"\bord[-_ ]?\d{2,}\b",),
        negative_phrases=("cancel", "refund", "payment"),
        priority=3,
    ),
    KeywordRule(
        tool_id="commerce.check_inventory",
        phrases=(
            "check inventory",
            "inventory level",
            "inventory numbers",
            "stock level",
            "in stock",
            "how many units",
            "warehouse stock",
            "available units",
            "sku stock",
            "stock count",
            "quantity available",
        ),
        keywords=("inventory", "stock", "sku", "units", "warehouse", "qty"),
        entity_patterns=(r"\bsku[-_ ][a-z0-9-]{2,}\b", r"\bwh[-_][a-z0-9-]+\b"),
        priority=5,
    ),
    KeywordRule(
        tool_id="commerce.cancel_order",
        phrases=(
            "cancel order",
            "cancel my order",
            "cancel ord",
            "cncl ord",
            "abort fulfillment",
            "stop shipment",
            "call off order",
            "before it ships",
            "before shipping",
            "unshipped order",
        ),
        keywords=("cancel", "cncl", "abort", "unshipped"),
        entity_patterns=(r"\bord[-_ ]?\d{2,}\b",),
        negative_phrases=(
            "don't cancel",
            "do not cancel",
            "not cancel",
            "instead of cancelling",
            "refund",
        ),
        priority=5,
    ),
    KeywordRule(
        tool_id="commerce.request_refund",
        phrases=(
            "request refund",
            "request a refund",
            "issue refund",
            "issue a refund",
            "submit a refund",
            "refund order",
            "refund for order",
            "refund on ord",
            "money back",
            "arrived damaged",
            "defective",
            "returned item",
            "partial refund",
            "full refund",
        ),
        keywords=("refund", "reimburse", "reimbursement", "damaged", "defective"),
        entity_patterns=(r"\bord[-_ ]?\d{2,}\b",),
        negative_phrases=("refund cleared", "refund policy", "refund approval", "dispute"),
        priority=6,
    ),
    # --- Project management ---
    KeywordRule(
        tool_id="projects.search_tasks",
        phrases=(
            "search tasks",
            "find tasks",
            "list tasks",
            "show tasks",
            "blocked tasks",
            "open tasks",
            "tasks assigned",
            "tasks in project",
            "overdue tasks",
            "all tasks",
            "backlog tasks",
        ),
        keywords=("tasks", "backlog", "in_progress"),
        negative_phrases=("create task", "new task", "assign task", "mark task"),
        priority=2,
    ),
    KeywordRule(
        tool_id="projects.create_task",
        phrases=(
            "create task",
            "create a task",
            "high-priority task",
            "new task",
            "add a task",
            "log a task",
            "file a task",
            "create work item",
            "open a task",
            "task in project",
        ),
        keywords=("titled", "work item"),
        negative_phrases=("don't create", "search tasks", "create ticket"),
        priority=5,
    ),
    KeywordRule(
        tool_id="projects.assign_task",
        phrases=(
            "assign task",
            "assign tsk",
            "reassign task",
            "reassign tsk",
            "hand over task",
            "give task to",
            "transfer task",
            "change assignee",
            "owner of task",
        ),
        keywords=("assign", "reassign", "assignee", "ownership"),
        entity_patterns=(r"\btsk[-_ ]?\d{2,}\b",),
        priority=6,
    ),
    KeywordRule(
        tool_id="projects.update_task_status",
        phrases=(
            "mark task",
            "mark tsk",
            "move task",
            "move tsk",
            "update task status",
            "set task",
            "task as done",
            "task as blocked",
            "task to done",
            "task to in_review",
            "task to in_progress",
            "in_review",
            "mark as done",
            "mark as blocked",
        ),
        keywords=("done", "blocked", "in_review", "completed", "status"),
        entity_patterns=(r"\btsk[-_ ]?\d{2,}\b",),
        negative_phrases=("find all blocked", "search tasks", "list tasks", "assign", "ticket"),
        priority=4,
    ),
    KeywordRule(
        tool_id="projects.get_sprint_summary",
        phrases=(
            "sprint summary",
            "sprint report",
            "sprint progress",
            "sprint metrics",
            "sprint velocity",
            "burndown",
            "summary for sprint",
            "how is sprint",
            "sprint recap",
        ),
        keywords=("sprint", "velocity", "burndown", "spr"),
        entity_patterns=(r"\bspr[-_ ]?\d{2,}\b",),
        priority=6,
    ),
    # --- Documents & knowledge ---
    KeywordRule(
        tool_id="documents.search_documents",
        phrases=(
            "search documents",
            "search docs",
            "search sops",
            "search wiki",
            "find document",
            "find docs",
            "policy documents",
            "which policy",
            "look up policy",
            "runbook for",
            "sop for",
            "knowledge base",
            "docs about",
        ),
        keywords=("sops", "sop", "wiki", "policy", "policies", "kb", "docs", "runbooks"),
        negative_phrases=("summarize", "tl;dr", "tldr", "archive", "create document"),
        priority=2,
    ),
    KeywordRule(
        tool_id="documents.get_document",
        phrases=(
            "open document",
            "open doc",
            "show document",
            "fetch document",
            "retrieve document",
            "full text",
            "full unmodified",
            "read document",
            "pull up doc",
            "view doc",
        ),
        keywords=("unmodified", "verbatim", "contents"),
        entity_patterns=(r"\bdoc[-_ ]?\d{2,}\b",),
        negative_phrases=("summarize", "tl;dr", "tldr", "archive", "bullets"),
        priority=4,
    ),
    KeywordRule(
        tool_id="documents.create_document",
        phrases=(
            "create document",
            "create a document",
            "new document",
            "write a doc",
            "create a wiki",
            "create sop",
            "new sop",
            "save a memo",
            "draft a memo",
            "publish a doc",
            "new runbook",
            "create doc",
        ),
        keywords=("memo", "playbook", "wiki page"),
        negative_phrases=("archive", "summarize", "email"),
        priority=5,
    ),
    KeywordRule(
        tool_id="documents.archive_document",
        phrases=(
            "archive document",
            "archive doc",
            "archive outdated",
            "move to archive",
            "to the archive",
            "deprecate doc",
            "retire doc",
            "soft archive",
        ),
        keywords=("archive", "archived", "retire", "obsolete", "superseded"),
        entity_patterns=(r"\bdoc[-_ ]?\d{2,}\b",),
        negative_phrases=("don't archive", "do not archive", "permanently delete"),
        priority=6,
    ),
    KeywordRule(
        tool_id="documents.summarize_document",
        phrases=(
            "summarize document",
            "summarize doc",
            "tl;dr",
            "tldr",
            "bullet points",
            "key takeaways",
            "brief summary",
            "condense doc",
            "smmz doc",
            "recap doc",
            "exec summary",
            "executive summary",
            "key bullets",
        ),
        keywords=("summarize", "summary", "smmz", "tldr", "bullets", "recap", "condense"),
        entity_patterns=(r"\bdoc[-_ ]?\d{2,}\b",),
        negative_phrases=("sprint summary",),
        priority=6,
    ),
)


class KeywordToolRouter:
    """Non-ML deterministic keyword/phrase baseline router (Model 0).

    Scores are **heuristic rule match points**, NOT probabilities.
    """

    model_family: str = "keyword_rules"
    score_kind: ScoreKind = ScoreKind.KEYWORD_HEURISTIC

    def __init__(
        self,
        rules: Sequence[KeywordRule] = DEFAULT_KEYWORD_RULES,
        *,
        allowed_tools: Sequence[str] | None = None,
    ) -> None:
        if allowed_tools is not None:
            allowed_set = set(allowed_tools)
            self._rules = tuple(r for r in rules if r.tool_id in allowed_set)
            self.classes_ = tuple(sorted(allowed_set))
        else:
            self._rules = tuple(rules)
            self.classes_ = tuple(sorted({r.tool_id for r in self._rules}))

        # Precompile word-boundary regexes once for fast deterministic scoring.
        self._compiled: list[
            tuple[
                KeywordRule,
                tuple[re.Pattern[str], ...],
                tuple[re.Pattern[str], ...],
                tuple[re.Pattern[str], ...],
                tuple[re.Pattern[str], ...],
                tuple[re.Pattern[str], ...],
            ]
        ] = []
        for rule in self._rules:
            self._compiled.append(
                (
                    rule,
                    tuple(re.compile(rf"\b{re.escape(p)}\b", re.I) for p in rule.phrases),
                    tuple(re.compile(rf"\b{re.escape(k)}\b", re.I) for k in rule.keywords),
                    tuple(re.compile(pat, re.I) for pat in rule.entity_patterns),
                    tuple(re.compile(rf"\b{re.escape(n)}\b", re.I) for n in rule.negative_phrases),
                    tuple(
                        re.compile(
                            rf"\b(?:don't|do not|not|without|avoid)\s+(?:\w+\s+){{0,2}}"
                            rf"{re.escape(b)}\b",
                            re.I,
                        )
                        for b in rule.boost_if_negated_phrases
                    ),
                )
            )

    def score_text(self, text: str) -> dict[str, float]:
        """Compute heuristic scores for every rule tool."""
        scores: dict[str, float] = dict.fromkeys(self.classes_, 0.0)
        for rule, phrases, keywords, entities, negs, neg_boosts in self._compiled:
            s = 0.0
            for pat in phrases:
                if pat.search(text):
                    s += 2.5
            for pat in keywords:
                if pat.search(text):
                    s += 1.0
            for pat in entities:
                if pat.search(text):
                    s += 0.75
            for pat in neg_boosts:
                if pat.search(text):
                    s += 2.0
            for pat in negs:
                if pat.search(text):
                    s -= 3.0
            if s > 0.0:
                s += rule.priority * 0.05
            scores[rule.tool_id] = max(0.0, round(s, 6))
        return scores

    def predict_texts(
        self,
        texts: Sequence[str],
        *,
        example_ids: Sequence[str] | None = None,
        top_k: int = 5,
    ) -> list[ToolPrediction]:
        ids = (
            list(example_ids) if example_ids is not None else [f"q_{i}" for i in range(len(texts))]
        )
        if len(ids) != len(texts):
            raise ValueError("example_ids length must match texts length.")
        preds: list[ToolPrediction] = []
        for eid, text in zip(ids, texts, strict=True):
            score_map = self.score_text(text)
            positive_items = [(tid, sc) for tid, sc in score_map.items() if sc > 0.0]
            if not positive_items:
                preds.append(
                    ToolPrediction(
                        example_id=eid,
                        predicted_tool=None,
                        score_kind=self.score_kind,
                        candidates=(),
                        no_match=True,
                    )
                )
                continue
            labels = [tid for tid, _ in positive_items]
            vals = [sc for _, sc in positive_items]
            ranked = rank_scores(labels, vals, top_k=top_k)
            preds.append(
                ToolPrediction(
                    example_id=eid,
                    predicted_tool=ranked[0].tool_id,
                    score_kind=self.score_kind,
                    candidates=ranked,
                    no_match=False,
                )
            )
        return preds

    def predict_records(
        self,
        records: Sequence[DatasetRecord],
        *,
        top_k: int = 5,
    ) -> list[ToolPrediction]:
        texts: list[str] = []
        ids: list[str] = []
        for rec in records:
            inp = extract_model_inputs(rec)
            texts.append(prepare_text_input(inp["text"] or "", inp["context"]))
            ids.append(rec.example_id)
        return self.predict_texts(texts, example_ids=ids, top_k=top_k)

    def fit_metadata(self) -> dict[str, Any]:
        return {
            "rule_count": len(self._rules),
            "phrase_count": sum(len(r.phrases) for r in self._rules),
            "keyword_count": sum(len(r.keywords) for r in self._rules),
            "knowledge_source": "domain_and_catalog_action_semantics_only_no_example_copying",
        }


# ---------------------------------------------------------------------------
# Sparse classical ML configuration & scikit-learn wrappers (lazy import)
# ---------------------------------------------------------------------------


def _require_sklearn() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    try:
        import numpy as np
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import FeatureUnion, Pipeline
        from sklearn.svm import LinearSVC
    except ImportError as exc:
        raise ImportError(
            "Classical ML dependencies are not installed. "
            "Install them with: uv sync --extra classical"
        ) from exc
    return (
        np,
        ConvergenceWarning,
        CountVectorizer,
        TfidfVectorizer,
        FeatureUnion,
        Pipeline,
        (MultinomialNB, LogisticRegression, LinearSVC),
    )


class VectorizerConfig(BaseModel):
    """Explicit configuration for sparse text feature extraction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: VectorizerKind = "word_bigram"
    lowercase: bool = True
    min_df: int = Field(default=1, ge=1)
    max_df: float = Field(default=0.95, gt=0.0, le=1.0)
    max_features: int | None = Field(default=None, ge=1)
    sublinear_tf: bool = True
    norm: Literal["l1", "l2"] | None = "l2"
    word_ngram_max: int = Field(default=2, ge=1, le=4)
    char_ngram_min: int = Field(default=3, ge=2, le=6)
    char_ngram_max: int = Field(default=5, ge=2, le=7)
    # Keep alphanumeric words, underscores (in_progress), hashes (#ops), and apostrophes.
    token_pattern: str = r"(?u)\b[a-zA-Z0-9_][a-zA-Z0-9_'-]*\b"


class ClassicalModelConfig(BaseModel):
    """Explicit configuration for one classical baseline experiment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    model_family: ModelFamily
    vectorizer: VectorizerConfig = Field(default_factory=VectorizerConfig)
    # Hyperparameters validated per model family at build time.
    alpha: float = Field(default=0.5, gt=0.0)
    fit_prior: bool = True
    c: float = Field(default=1.0, gt=0.0)
    class_weight: Literal["balanced"] | None = None
    solver: Literal["lbfgs", "saga"] = "lbfgs"
    max_iter: int = Field(default=1000, ge=50)
    loss: Literal["hinge", "squared_hinge"] = "squared_hinge"
    dual: Literal["auto", True, False] = "auto"
    random_state: int = Field(default=42, ge=0)


def build_feature_extractor(cfg: VectorizerConfig) -> Any:
    """Construct an unfitted sparse scikit-learn vectorizer or FeatureUnion."""
    _, _, CountVectorizer, TfidfVectorizer, FeatureUnion, _, _ = _require_sklearn()
    if cfg.char_ngram_min > cfg.char_ngram_max:
        raise ValueError("char_ngram_min must be <= char_ngram_max.")

    if cfg.kind == "word_unigram":
        return TfidfVectorizer(
            ngram_range=(1, 1),
            lowercase=cfg.lowercase,
            min_df=cfg.min_df,
            max_df=cfg.max_df,
            max_features=cfg.max_features,
            sublinear_tf=cfg.sublinear_tf,
            norm=cfg.norm,
            token_pattern=cfg.token_pattern,
        )
    if cfg.kind == "word_bigram":
        return TfidfVectorizer(
            ngram_range=(1, cfg.word_ngram_max),
            lowercase=cfg.lowercase,
            min_df=cfg.min_df,
            max_df=cfg.max_df,
            max_features=cfg.max_features,
            sublinear_tf=cfg.sublinear_tf,
            norm=cfg.norm,
            token_pattern=cfg.token_pattern,
        )
    if cfg.kind == "char_wb":
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(cfg.char_ngram_min, cfg.char_ngram_max),
            lowercase=cfg.lowercase,
            min_df=cfg.min_df,
            max_df=cfg.max_df,
            max_features=cfg.max_features,
            sublinear_tf=cfg.sublinear_tf,
            norm=cfg.norm,
        )
    if cfg.kind == "combined_word_char":
        word_vec = TfidfVectorizer(
            ngram_range=(1, cfg.word_ngram_max),
            lowercase=cfg.lowercase,
            min_df=cfg.min_df,
            max_df=cfg.max_df,
            max_features=cfg.max_features,
            sublinear_tf=cfg.sublinear_tf,
            norm=cfg.norm,
            token_pattern=cfg.token_pattern,
        )
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(cfg.char_ngram_min, cfg.char_ngram_max),
            lowercase=cfg.lowercase,
            min_df=cfg.min_df,
            max_df=cfg.max_df,
            max_features=cfg.max_features,
            sublinear_tf=cfg.sublinear_tf,
            norm=cfg.norm,
        )
        return FeatureUnion([("word", word_vec), ("char", char_vec)])
    if cfg.kind == "count_word_bigram":
        return CountVectorizer(
            ngram_range=(1, cfg.word_ngram_max),
            lowercase=cfg.lowercase,
            min_df=cfg.min_df,
            max_df=cfg.max_df,
            max_features=cfg.max_features,
            token_pattern=cfg.token_pattern,
        )
    raise ValueError(f"Unsupported vectorizer kind: {cfg.kind!r}")


def _build_estimator(cfg: ClassicalModelConfig) -> Any:
    _, _, _, _, _, _, (MultinomialNB, LogisticRegression, LinearSVC) = _require_sklearn()
    if cfg.model_family == "multinomial_nb":
        return MultinomialNB(alpha=cfg.alpha, fit_prior=cfg.fit_prior)
    if cfg.model_family == "logistic_regression":
        return LogisticRegression(
            C=cfg.c,
            solver=cfg.solver,
            class_weight=cfg.class_weight,
            max_iter=cfg.max_iter,
            random_state=cfg.random_state,
        )
    if cfg.model_family == "linear_svc":
        return LinearSVC(
            C=cfg.c,
            loss=cfg.loss,
            dual=cfg.dual,
            class_weight=cfg.class_weight,
            max_iter=cfg.max_iter,
            random_state=cfg.random_state,
        )
    raise ValueError(f"Model family {cfg.model_family!r} is not a scikit-learn classifier.")


@dataclass(frozen=True)
class FitDiagnostics:
    """Actual timing and warning counts recorded during a single pipeline fit."""

    vectorizer_fit_ms: float
    classifier_fit_ms: float
    total_fit_ms: float
    vocabulary_size: int
    n_train_samples: int
    n_classes: int
    convergence_warnings: int
    warning_messages: tuple[str, ...]


class SklearnToolClassifier:
    """Leakage-safe Pipeline wrapper for NB, Logistic Regression, and Linear SVM."""

    def __init__(self, config: ClassicalModelConfig) -> None:
        if config.model_family == "keyword_rules":
            raise ValueError("Use KeywordToolRouter for model_family='keyword_rules'.")
        self.config = config
        self.model_family: str = config.model_family
        self.score_kind: ScoreKind = MODEL_FAMILY_SCORE_KIND[config.model_family]
        self.pipeline: Any | None = None
        self.classes_: tuple[str, ...] = ()

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> FitDiagnostics:
        """Fit vectorizer then classifier strictly on the supplied training split."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have identical lengths.")
        if not texts:
            raise ValueError("Cannot fit on empty training set.")

        _, ConvergenceWarning, _, _, _, Pipeline, _ = _require_sklearn()
        features = build_feature_extractor(self.config.vectorizer)
        estimator = _build_estimator(self.config)

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x_train = features.fit_transform(list(texts))
            t1 = time.perf_counter()
            estimator.fit(x_train, list(labels))
            t2 = time.perf_counter()

        conv_count = 0
        warn_msgs: list[str] = []
        for w in caught:
            if issubclass(w.category, ConvergenceWarning):
                conv_count += 1
            warn_msgs.append(f"{w.category.__name__}: {w.message}")

        self.pipeline = Pipeline([("features", features), ("clf", estimator)])
        self.classes_ = tuple(str(c) for c in estimator.classes_)

        return FitDiagnostics(
            vectorizer_fit_ms=round((t1 - t0) * 1000.0, 3),
            classifier_fit_ms=round((t2 - t1) * 1000.0, 3),
            total_fit_ms=round((t2 - t0) * 1000.0, 3),
            vocabulary_size=int(x_train.shape[1]),
            n_train_samples=len(texts),
            n_classes=len(self.classes_),
            convergence_warnings=conv_count,
            warning_messages=tuple(warn_msgs[:10]),
        )

    def _require_fitted(self) -> Any:
        if self.pipeline is None or not self.classes_:
            raise RuntimeError(f"Model {self.config.name!r} is not fitted yet.")
        return self.pipeline

    def _score_matrix(self, texts: Sequence[str]) -> tuple[Any, ScoreKind]:
        """Return (score_matrix, score_kind) strictly honoring model semantics."""
        np, *_ = _require_sklearn()
        pipe = self._require_fitted()
        clf = pipe.named_steps["clf"]
        if self.model_family in ("multinomial_nb", "logistic_regression"):
            scores = np.asarray(pipe.predict_proba(list(texts)), dtype=float)
            return scores, ScoreKind.PROBABILITY_UNCALIBRATED
        if self.model_family == "linear_svc":
            raw = np.asarray(pipe.decision_function(list(texts)), dtype=float)
            if raw.ndim == 1:
                # Binary LinearSVC returns 1D margin for positive class only.
                raw = np.column_stack([-raw, raw])
            if raw.shape[1] != len(clf.classes_):
                raise RuntimeError("Unexpected decision_function output shape.")
            return raw, ScoreKind.DECISION_FUNCTION
        raise RuntimeError(f"Unsupported model_family: {self.model_family!r}")

    def predict_texts(
        self,
        texts: Sequence[str],
        *,
        example_ids: Sequence[str] | None = None,
        top_k: int = 5,
    ) -> list[ToolPrediction]:
        if not texts:
            return []
        ids = (
            list(example_ids) if example_ids is not None else [f"q_{i}" for i in range(len(texts))]
        )
        if len(ids) != len(texts):
            raise ValueError("example_ids length must match texts length.")
        matrix, score_kind = self._score_matrix(texts)
        preds: list[ToolPrediction] = []
        for idx, eid in enumerate(ids):
            ranked = rank_scores(self.classes_, matrix[idx].tolist(), top_k=top_k)
            preds.append(
                ToolPrediction(
                    example_id=eid,
                    predicted_tool=ranked[0].tool_id,
                    score_kind=score_kind,
                    candidates=ranked,
                    no_match=False,
                )
            )
        return preds

    def predict_records(
        self,
        records: Sequence[DatasetRecord],
        *,
        top_k: int = 5,
    ) -> list[ToolPrediction]:
        texts: list[str] = []
        ids: list[str] = []
        for rec in records:
            inp = extract_model_inputs(rec)
            texts.append(prepare_text_input(inp["text"] or "", inp["context"]))
            ids.append(rec.example_id)
        return self.predict_texts(texts, example_ids=ids, top_k=top_k)

    def vocabulary_size(self) -> int:
        pipe = self._require_fitted()
        feat = pipe.named_steps["features"]
        if hasattr(feat, "vocabulary_"):
            return len(feat.vocabulary_)
        if hasattr(feat, "transformer_list"):
            return sum(len(tr.vocabulary_) for _, tr in feat.transformer_list)
        return 0

    def model_dimensions(self) -> dict[str, Any]:
        pipe = self._require_fitted()
        clf = pipe.named_steps["clf"]
        dims: dict[str, Any] = {
            "vocabulary_size": self.vocabulary_size(),
            "n_classes": len(self.classes_),
        }
        if hasattr(clf, "coef_"):
            dims["coef_shape"] = [int(d) for d in clf.coef_.shape]
            dims["parameter_count"] = int(clf.coef_.size + clf.intercept_.size)
        elif hasattr(clf, "feature_log_prob_"):
            dims["feature_log_prob_shape"] = [int(d) for d in clf.feature_log_prob_.shape]
            dims["parameter_count"] = int(clf.feature_log_prob_.size + clf.class_log_prior_.size)
        return dims

    def top_features_per_class(self, top_n: int = 6) -> dict[str, list[dict[str, Any]]]:
        """Extract top positive weights/log-probs per tool for interpretability."""
        pipe = self._require_fitted()
        feat = pipe.named_steps["features"]
        clf = pipe.named_steps["clf"]
        names = list(feat.get_feature_names_out())
        weights = getattr(clf, "coef_", None)
        if weights is None:
            weights = getattr(clf, "feature_log_prob_", None)
        if weights is None:
            return {}
        out: dict[str, list[dict[str, Any]]] = {}
        for c_idx, cls_name in enumerate(self.classes_):
            row = weights[c_idx]
            top_idxs = row.argsort()[::-1][:top_n]
            out[cls_name] = [
                {"feature": str(names[i]), "weight": round(float(row[i]), 4)} for i in top_idxs
            ]
        return out
