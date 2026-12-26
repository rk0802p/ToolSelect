"""Approved parameterized SQLite handlers for all 30 canonical tools (Phase 12).

Every tool in ``catalog/tools_v2.json`` is explicitly mapped in ``APPROVED_HANDLERS``.
Dynamic catalog additions without an entry here remain non-executable.
All SQL queries are parameterized (``?`` placeholders) and scoped by ``sandbox_id``.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final

from toolselect.execution_types import (
    ActorContext,
    ExecutionStatus,
    format_utc,
    parse_utc,
)


@dataclass(frozen=True)
class HandlerOutcome:
    """Typed return value from a sandbox tool handler."""

    status: ExecutionStatus
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    affected_count: int = 0
    affected_entities: list[str] = field(default_factory=list)
    side_effects: list[str] = field(default_factory=list)
    error_code: str | None = None


HandlerFunc = Callable[
    [sqlite3.Connection, str, ActorContext, dict[str, Any], bool, datetime],
    HandlerOutcome,
]


def _next_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"


# ---------------------------------------------------------------------------
# Commerce (5 tools)
# ---------------------------------------------------------------------------


def _handle_commerce_get_order_status(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    order_id = args["order_id"]
    include_tracking = args.get("include_tracking", True)
    row = conn.execute(
        """
        SELECT order_id, customer_id, customer_email, status, total_amount, currency,
               carrier, tracking_number, estimated_delivery, cancel_reason, created_at, updated_at
        FROM orders WHERE sandbox_id = ? AND order_id = ?
        """,
        (sandbox_id, order_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Order '{order_id}' was not found.",
            error_code="order_not_found",
        )
    result = dict(row)
    if include_tracking:
        events = conn.execute(
            """
            SELECT event_time, location, description
            FROM order_tracking_events
            WHERE sandbox_id = ? AND order_id = ?
            ORDER BY event_time ASC
            """,
            (sandbox_id, order_id),
        ).fetchall()
        result["tracking_events"] = [dict(e) for e in events]
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Retrieved status for order {order_id}.",
        data=result,
        affected_entities=[order_id],
        side_effects=[],
    )


def _handle_commerce_search_orders(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    clauses = ["sandbox_id = ?"]
    params: list[Any] = [sandbox_id]
    if "customer_query" in args:
        like = f"%{args['customer_query']}%"
        clauses.append("(customer_id LIKE ? OR customer_email LIKE ?)")
        params.extend([like, like])
    if "status" in args:
        clauses.append("status = ?")
        params.append(args["status"])
    if "date_from" in args:
        clauses.append("substr(created_at, 1, 10) >= ?")
        params.append(args["date_from"])
    if "date_to" in args:
        clauses.append("substr(created_at, 1, 10) <= ?")
        params.append(args["date_to"])
    if "min_amount" in args:
        clauses.append("total_amount >= ?")
        params.append(float(args["min_amount"]))
    if "max_amount" in args:
        clauses.append("total_amount <= ?")
        params.append(float(args["max_amount"]))
    limit = int(args.get("limit", 20))
    params.append(limit)
    sql = (
        "SELECT order_id, customer_id, customer_email, status, total_amount, currency, created_at "
        f"FROM orders WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?"
    )
    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Found {len(rows)} matching order(s).",
        data={"orders": rows, "count": len(rows)},
        affected_entities=[r["order_id"] for r in rows],
    )


def _handle_commerce_check_inventory(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    sku = args["sku"]
    product = conn.execute(
        "SELECT sku, name, unit_price, currency FROM products WHERE sandbox_id = ? AND sku = ?",
        (sandbox_id, sku),
    ).fetchone()
    if product is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Product SKU '{sku}' was not found.",
            error_code="sku_not_found",
        )
    if "warehouse_id" in args:
        rows = conn.execute(
            """
            SELECT warehouse_id, on_hand, reserved, restock_status, updated_at
            FROM inventory WHERE sandbox_id = ? AND sku = ? AND warehouse_id = ?
            """,
            (sandbox_id, sku, args["warehouse_id"]),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT warehouse_id, on_hand, reserved, restock_status, updated_at
            FROM inventory WHERE sandbox_id = ? AND sku = ? ORDER BY warehouse_id ASC
            """,
            (sandbox_id, sku),
        ).fetchall()
    warehouses = [
        {
            **dict(r),
            "available": int(r["on_hand"]) - int(r["reserved"]),
        }
        for r in rows
    ]
    total_available = sum(w["available"] for w in warehouses)
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Checked inventory for {sku} ({total_available} available).",
        data={
            "sku": sku,
            "name": product["name"],
            "total_available": total_available,
            "warehouses": warehouses,
        },
        affected_entities=[sku],
    )


def _handle_commerce_cancel_order(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    order_id = args["order_id"]
    reason = args["reason"]
    notify = bool(args.get("notify_customer", True))
    row = conn.execute(
        "SELECT order_id, status FROM orders WHERE sandbox_id = ? AND order_id = ?",
        (sandbox_id, order_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Order '{order_id}' was not found.",
            error_code="order_not_found",
        )
    status = row["status"]
    if status == "cancelled":
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_CONFLICT,
            message=f"Order '{order_id}' is already cancelled.",
            error_code="order_already_cancelled",
            affected_entities=[order_id],
        )
    if status not in {"pending", "processing"}:
        return HandlerOutcome(
            status=ExecutionStatus.BUSINESS_RULE_VIOLATION,
            message=(
                f"Order '{order_id}' has status '{status}' and cannot be cancelled pre-shipment."
            ),
            error_code="order_not_cancellable",
            affected_entities=[order_id],
        )
    side_effects = [f"Transition order {order_id} from '{status}' to 'cancelled'."]
    if notify:
        side_effects.append(f"Queue sandbox cancellation notice for {order_id}.")
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: order {order_id} is eligible for cancellation.",
            data={"order_id": order_id, "current_status": status, "new_status": "cancelled"},
            affected_count=1,
            affected_entities=[order_id],
            side_effects=side_effects,
        )
    conn.execute(
        """
        UPDATE orders
        SET status = 'cancelled', cancel_reason = ?, updated_at = ?
        WHERE sandbox_id = ? AND order_id = ?
        """,
        (reason, format_utc(now), sandbox_id, order_id),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Cancelled order {order_id}.",
        data={
            "order_id": order_id,
            "previous_status": status,
            "status": "cancelled",
            "reason": reason,
            "notify_customer": notify,
        },
        affected_count=1,
        affected_entities=[order_id],
        side_effects=side_effects,
    )


def _handle_commerce_request_refund(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    order_id = args["order_id"]
    amount = float(args["amount"])
    currency = args.get("currency", "USD")
    reason = args["reason"]
    notes = args.get("notes")
    row = conn.execute(
        """
        SELECT order_id, status, total_amount, currency
        FROM orders WHERE sandbox_id = ? AND order_id = ?
        """,
        (sandbox_id, order_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Order '{order_id}' was not found.",
            error_code="order_not_found",
        )
    if row["status"] not in {"paid", "shipped", "delivered"}:
        return HandlerOutcome(
            status=ExecutionStatus.BUSINESS_RULE_VIOLATION,
            message=f"Order '{order_id}' with status '{row['status']}' is not eligible for refund.",
            error_code="order_not_refundable",
            affected_entities=[order_id],
        )
    if currency != row["currency"]:
        return HandlerOutcome(
            status=ExecutionStatus.BUSINESS_RULE_VIOLATION,
            message=(
                f"Refund currency '{currency}' does not match order currency '{row['currency']}'."
            ),
            error_code="currency_mismatch",
            affected_entities=[order_id],
        )
    prior = conn.execute(
        (
            "SELECT COALESCE(SUM(amount), 0.0) AS total "
            "FROM refunds WHERE sandbox_id = ? AND order_id = ?"
        ),
        (sandbox_id, order_id),
    ).fetchone()["total"]
    remaining = round(float(row["total_amount"]) - float(prior), 2)
    if amount > remaining + 1e-9:
        return HandlerOutcome(
            status=ExecutionStatus.BUSINESS_RULE_VIOLATION,
            message=(
                f"Refund amount {amount:.2f} {currency} exceeds remaining refundable balance "
                f"{remaining:.2f} {currency}."
            ),
            error_code="refund_exceeds_balance",
            affected_entities=[order_id],
        )
    new_order_status = "refunded" if abs(remaining - amount) < 1e-6 else row["status"]
    side_effects = [f"Create refund record of {amount:.2f} {currency} for {order_id}."]
    if new_order_status == "refunded":
        side_effects.append(f"Transition order {order_id} status to 'refunded'.")
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: refund of {amount:.2f} {currency} on {order_id} is valid.",
            data={
                "order_id": order_id,
                "amount": amount,
                "currency": currency,
                "remaining_after": round(remaining - amount, 2),
                "projected_order_status": new_order_status,
            },
            affected_count=1,
            affected_entities=[order_id],
            side_effects=side_effects,
        )
    refund_id = _next_id("REF")
    conn.execute(
        """
        INSERT INTO refunds (
            refund_id, sandbox_id, order_id, amount, currency,
            reason, notes, status, requested_by, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)
        """,
        (
            refund_id,
            sandbox_id,
            order_id,
            amount,
            currency,
            reason,
            notes,
            actor.actor_id,
            format_utc(now),
        ),
    )
    if new_order_status != row["status"]:
        conn.execute(
            "UPDATE orders SET status = ?, updated_at = ? WHERE sandbox_id = ? AND order_id = ?",
            (new_order_status, format_utc(now), sandbox_id, order_id),
        )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Created refund {refund_id} for order {order_id}.",
        data={
            "refund_id": refund_id,
            "order_id": order_id,
            "amount": amount,
            "currency": currency,
            "reason": reason,
            "status": "queued",
            "order_status": new_order_status,
        },
        affected_count=1 + (1 if new_order_status != row["status"] else 0),
        affected_entities=[refund_id, order_id],
        side_effects=side_effects,
    )


# ---------------------------------------------------------------------------
# Communication (5 tools)
# ---------------------------------------------------------------------------


def _handle_communication_search_messages(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    clauses = ["sandbox_id = ?"]
    params: list[Any] = [sandbox_id]
    like = f"%{args['query']}%"
    clauses.append("(COALESCE(subject, '') LIKE ? OR body LIKE ?)")
    params.extend([like, like])
    channel = args.get("channel", "all")
    if channel != "all":
        clauses.append("channel_type = ?")
        params.append(channel)
    if "sender" in args:
        clauses.append("sender LIKE ?")
        params.append(f"%{args['sender']}%")
    if "recipient" in args:
        clauses.append("recipients_json LIKE ?")
        params.append(f"%{args['recipient']}%")
    if "date_from" in args:
        clauses.append("substr(sent_at, 1, 10) >= ?")
        params.append(args["date_from"])
    if "date_to" in args:
        clauses.append("substr(sent_at, 1, 10) <= ?")
        params.append(args["date_to"])
    params.append(int(args.get("limit", 15)))
    sql = (
        "SELECT message_id, thread_id, channel_type, sender, recipients_json, subject, "
        "substr(body, 1, 160) AS snippet, priority, sent_at "
        f"FROM messages WHERE {' AND '.join(clauses)} ORDER BY sent_at DESC LIMIT ?"
    )
    rows = []
    for r in conn.execute(sql, params).fetchall():
        d = dict(r)
        d["recipients"] = json.loads(d.pop("recipients_json"))
        rows.append(d)
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Found {len(rows)} matching message(s).",
        data={"messages": rows, "count": len(rows)},
        affected_entities=[r["message_id"] for r in rows],
    )


def _handle_communication_draft_email(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message="Dry-run: email draft would be saved without sending.",
            data={"to": args["to"], "subject": args["subject"]},
            affected_count=1,
            side_effects=["Insert unsent draft into email_drafts."],
        )
    draft_id = _next_id("DRF")
    conn.execute(
        """
        INSERT INTO email_drafts (
            draft_id, sandbox_id, to_json, cc_json, subject,
            body, reply_to_thread_id, created_by, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            draft_id,
            sandbox_id,
            json.dumps(args["to"]),
            json.dumps(args.get("cc", [])),
            args["subject"],
            args["body"],
            args.get("reply_to_thread_id"),
            actor.actor_id,
            format_utc(now),
        ),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Saved email draft {draft_id}.",
        data={"draft_id": draft_id, "to": args["to"], "subject": args["subject"], "sent": False},
        affected_count=1,
        affected_entities=[draft_id],
        side_effects=["Saved unsent email draft."],
    )


def _handle_communication_send_email(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    side_effects = [f"Record synthetic outbound email to {', '.join(args['to'])}."]
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message="Dry-run: outbound email would be recorded in sandbox.",
            data={"to": args["to"], "subject": args["subject"]},
            affected_count=1,
            side_effects=side_effects,
        )
    msg_id = _next_id("EML")
    thread_id = args.get("reply_to_thread_id") or _next_id("THR")
    conn.execute(
        """
        INSERT OR IGNORE INTO message_threads
            (thread_id, sandbox_id, channel_type, subject, created_at)
        VALUES (?, ?, 'email', ?, ?)
        """,
        (thread_id, sandbox_id, args["subject"], format_utc(now)),
    )
    conn.execute(
        """
        INSERT INTO messages (
            message_id, sandbox_id, thread_id, channel_type, sender, recipients_json,
            cc_json, subject, body, priority, direction, sent_at
        ) VALUES (?, ?, ?, 'email', ?, ?, ?, ?, ?, 'normal', 'outbound', ?)
        """,
        (
            msg_id,
            sandbox_id,
            thread_id,
            actor.actor_id,
            json.dumps(args["to"]),
            json.dumps(args.get("cc", [])),
            args["subject"],
            args["body"],
            format_utc(now),
        ),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Sent synthetic email {msg_id}.",
        data={
            "message_id": msg_id,
            "thread_id": thread_id,
            "to": args["to"],
            "subject": args["subject"],
        },
        affected_count=1,
        affected_entities=[msg_id, thread_id],
        side_effects=side_effects,
    )


def _handle_communication_send_internal_message(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    priority = args.get("priority", "normal")
    target = args["target"]
    side_effects = [f"Post internal message to {target} (priority={priority})."]
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: internal message would be posted to {target}.",
            data={"target": target, "priority": priority},
            affected_count=1,
            side_effects=side_effects,
        )
    msg_id = _next_id("MSG")
    conn.execute(
        """
        INSERT INTO messages (
            message_id, sandbox_id, thread_id, channel_type, sender, recipients_json,
            cc_json, subject, body, priority, direction, sent_at
        ) VALUES (?, ?, NULL, 'internal', ?, ?, '[]', NULL, ?, ?, 'internal', ?)
        """,
        (
            msg_id,
            sandbox_id,
            actor.actor_id,
            json.dumps([target]),
            args["message"],
            priority,
            format_utc(now),
        ),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Posted internal message {msg_id} to {target}.",
        data={"message_id": msg_id, "target": target, "priority": priority},
        affected_count=1,
        affected_entities=[msg_id],
        side_effects=side_effects,
    )


def _handle_communication_schedule_notification(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    send_at = parse_utc(args["send_at"])
    if send_at <= now:
        return HandlerOutcome(
            status=ExecutionStatus.BUSINESS_RULE_VIOLATION,
            message=f"Scheduled timestamp '{args['send_at']}' must be in the future.",
            error_code="send_at_in_past",
        )
    side_effects = [f"Queue scheduled notification for {args['recipient']} at {args['send_at']}."]
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message="Dry-run: notification schedule is valid.",
            data={
                "recipient": args["recipient"],
                "channel": args["channel"],
                "send_at": args["send_at"],
            },
            affected_count=1,
            side_effects=side_effects,
        )
    notif_id = _next_id("NTF")
    conn.execute(
        """
        INSERT INTO scheduled_notifications (
            notification_id, sandbox_id, recipient, channel, message,
            send_at, status, created_by, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, 'scheduled', ?, ?)
        """,
        (
            notif_id,
            sandbox_id,
            args["recipient"],
            args["channel"],
            args["message"],
            format_utc(send_at),
            actor.actor_id,
            format_utc(now),
        ),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Scheduled notification {notif_id}.",
        data={
            "notification_id": notif_id,
            "recipient": args["recipient"],
            "channel": args["channel"],
            "send_at": format_utc(send_at),
            "status": "scheduled",
        },
        affected_count=1,
        affected_entities=[notif_id],
        side_effects=side_effects,
    )


# ---------------------------------------------------------------------------
# Documents (5 tools)
# ---------------------------------------------------------------------------


def _handle_documents_get_document(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    doc_id = args["document_id"]
    row = conn.execute(
        """
        SELECT document_id, title, body, category, tags_json, author,
               is_archived, archive_reason, created_at, updated_at
        FROM documents WHERE sandbox_id = ? AND document_id = ?
        """,
        (sandbox_id, doc_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Document '{doc_id}' was not found.",
            error_code="document_not_found",
        )
    d = dict(row)
    d["tags"] = json.loads(d.pop("tags_json"))
    d["is_archived"] = bool(d["is_archived"])
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Retrieved document {doc_id}.",
        data=d,
        affected_entities=[doc_id],
    )


def _handle_documents_search_documents(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    clauses = ["sandbox_id = ?"]
    params: list[Any] = [sandbox_id]
    like = f"%{args['query']}%"
    clauses.append("(title LIKE ? OR body LIKE ? OR tags_json LIKE ?)")
    params.extend([like, like, like])
    if "category" in args:
        clauses.append("category = ?")
        params.append(args["category"])
    if "tag" in args:
        clauses.append("tags_json LIKE ?")
        params.append(f'%"{args["tag"]}"%')
    if not args.get("include_archived", False):
        clauses.append("is_archived = 0")
    params.append(int(args.get("limit", 10)))
    sql = (
        "SELECT document_id, title, category, tags_json, is_archived, "
        "substr(body, 1, 140) AS snippet "
        f"FROM documents WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC LIMIT ?"
    )
    rows = []
    for r in conn.execute(sql, params).fetchall():
        d = dict(r)
        d["tags"] = json.loads(d.pop("tags_json"))
        d["is_archived"] = bool(d["is_archived"])
        rows.append(d)
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Found {len(rows)} matching document(s).",
        data={"documents": rows, "count": len(rows)},
        affected_entities=[r["document_id"] for r in rows],
    )


def _handle_documents_summarize_document(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    doc_id = args["document_id"]
    style = args.get("style", "brief")
    max_sentences = int(args.get("max_sentences", 5))
    focus = args.get("focus")
    row = conn.execute(
        (
            "SELECT document_id, title, body, category "
            "FROM documents WHERE sandbox_id = ? AND document_id = ?"
        ),
        (sandbox_id, doc_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Document '{doc_id}' was not found.",
            error_code="document_not_found",
        )
    sentences = [s.strip() for s in row["body"].replace("\n", " ").split(".") if s.strip()]
    if focus:
        focused = [s for s in sentences if focus.lower() in s.lower()]
        if focused:
            sentences = focused
    selected = sentences[:max_sentences]
    if style == "bullets":
        summary = "\n".join(f"- {s}." for s in selected)
    else:
        summary = ". ".join(selected) + ("." if selected else "")
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Generated {style} summary for {doc_id}.",
        data={
            "document_id": doc_id,
            "title": row["title"],
            "style": style,
            "sentence_count": len(selected),
            "summary": summary,
        },
        affected_entities=[doc_id],
    )


def _handle_documents_create_document(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    category = args.get("category", "note")
    tags = [t.lower() for t in args.get("tags", [])]
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message="Dry-run: new document would be created.",
            data={"title": args["title"], "category": category, "tags": tags},
            affected_count=1,
            side_effects=[f"Insert new {category} document '{args['title']}'."],
        )
    doc_num = 1000 + int(
        conn.execute(
            "SELECT COUNT(*) AS c FROM documents WHERE sandbox_id = ?", (sandbox_id,)
        ).fetchone()["c"]
    )
    doc_id = f"DOC-{doc_num}"
    ts = format_utc(now)
    conn.execute(
        """
        INSERT INTO documents (
            document_id, sandbox_id, title, body, category, tags_json, author,
            is_archived, archive_reason, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
        """,
        (
            doc_id,
            sandbox_id,
            args["title"],
            args["body"],
            category,
            json.dumps(tags),
            actor.actor_id,
            ts,
            ts,
        ),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Created document {doc_id}.",
        data={"document_id": doc_id, "title": args["title"], "category": category, "tags": tags},
        affected_count=1,
        affected_entities=[doc_id],
        side_effects=[f"Created document {doc_id}."],
    )


def _handle_documents_archive_document(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    doc_id = args["document_id"]
    reason = args["reason"]
    row = conn.execute(
        "SELECT document_id, is_archived FROM documents WHERE sandbox_id = ? AND document_id = ?",
        (sandbox_id, doc_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Document '{doc_id}' was not found.",
            error_code="document_not_found",
        )
    if row["is_archived"]:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_CONFLICT,
            message=f"Document '{doc_id}' is already archived.",
            error_code="document_already_archived",
            affected_entities=[doc_id],
        )
    side_effects = [f"Soft-archive document {doc_id} (preserves content for audit)."]
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: document {doc_id} is eligible for archiving.",
            data={"document_id": doc_id, "is_archived": True, "reason": reason},
            affected_count=1,
            affected_entities=[doc_id],
            side_effects=side_effects,
        )
    conn.execute(
        """
        UPDATE documents
        SET is_archived = 1, archive_reason = ?, updated_at = ?
        WHERE sandbox_id = ? AND document_id = ?
        """,
        (reason, format_utc(now), sandbox_id, doc_id),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Archived document {doc_id}.",
        data={"document_id": doc_id, "is_archived": True, "reason": reason},
        affected_count=1,
        affected_entities=[doc_id],
        side_effects=side_effects,
    )


# ---------------------------------------------------------------------------
# Finance (5 tools)
# ---------------------------------------------------------------------------


def _handle_finance_search_invoices(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    clauses = ["i.sandbox_id = ?"]
    params: list[Any] = [sandbox_id]
    if "customer_query" in args:
        like = f"%{args['customer_query']}%"
        clauses.append("(i.customer_id LIKE ? OR c.name LIKE ?)")
        params.extend([like, like])
    if "status" in args:
        clauses.append("i.status = ?")
        params.append(args["status"])
    if "due_from" in args:
        clauses.append("i.due_date >= ?")
        params.append(args["due_from"])
    if "due_to" in args:
        clauses.append("i.due_date <= ?")
        params.append(args["due_to"])
    if "min_amount" in args:
        clauses.append("i.total_amount >= ?")
        params.append(float(args["min_amount"]))
    if "max_amount" in args:
        clauses.append("i.total_amount <= ?")
        params.append(float(args["max_amount"]))
    params.append(int(args.get("limit", 20)))
    sql = (
        "SELECT i.invoice_id, i.customer_id, c.name AS customer_name, i.status, i.currency, "
        "i.total_amount, i.due_date "
        "FROM invoices i "
        "JOIN customers c ON c.sandbox_id = i.sandbox_id AND c.customer_id = i.customer_id "
        f"WHERE {' AND '.join(clauses)} ORDER BY i.due_date ASC LIMIT ?"
    )
    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Found {len(rows)} matching invoice(s).",
        data={"invoices": rows, "count": len(rows)},
        affected_entities=[r["invoice_id"] for r in rows],
    )


def _handle_finance_get_invoice_details(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    invoice_id = args["invoice_id"]
    row = conn.execute(
        """
        SELECT invoice_id, customer_id, status, currency, subtotal, tax_amount,
               total_amount, due_date, notes, created_at, updated_at
        FROM invoices WHERE sandbox_id = ? AND invoice_id = ?
        """,
        (sandbox_id, invoice_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Invoice '{invoice_id}' was not found.",
            error_code="invoice_not_found",
        )
    items = conn.execute(
        """
        SELECT line_item_id, description, quantity, unit_price, line_total
        FROM invoice_line_items WHERE sandbox_id = ? AND invoice_id = ?
        """,
        (sandbox_id, invoice_id),
    ).fetchall()
    d = dict(row)
    d["line_items"] = [dict(it) for it in items]
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Retrieved details for invoice {invoice_id}.",
        data=d,
        affected_entities=[invoice_id],
    )


def _handle_finance_get_payment_status(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    payment_id = args.get("payment_id")
    invoice_id = args.get("invoice_id")
    if payment_id and invoice_id:
        row = conn.execute(
            """
            SELECT payment_id, invoice_id, amount, currency, status, method,
                   failure_reason, settled_at, created_at
            FROM payments WHERE sandbox_id = ? AND payment_id = ? AND invoice_id = ?
            """,
            (sandbox_id, payment_id, invoice_id),
        ).fetchone()
    elif payment_id:
        row = conn.execute(
            """
            SELECT payment_id, invoice_id, amount, currency, status, method,
                   failure_reason, settled_at, created_at
            FROM payments WHERE sandbox_id = ? AND payment_id = ?
            """,
            (sandbox_id, payment_id),
        ).fetchone()
    elif invoice_id:
        row = conn.execute(
            """
            SELECT payment_id, invoice_id, amount, currency, status, method,
                   failure_reason, settled_at, created_at
            FROM payments WHERE sandbox_id = ? AND invoice_id = ?
            ORDER BY created_at DESC LIMIT 1
            """,
            (sandbox_id, invoice_id),
        ).fetchone()
    else:
        return HandlerOutcome(
            status=ExecutionStatus.VALIDATION_FAILURE,
            message="Either payment_id or invoice_id is required.",
            error_code="missing_any_of",
        )
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message="Matching payment record was not found.",
            error_code="payment_not_found",
        )
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Retrieved payment status for {row['payment_id']}.",
        data=dict(row),
        affected_entities=[row["payment_id"], row["invoice_id"]],
    )


def _handle_finance_create_invoice(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    customer_id = args["customer_id"]
    cust = conn.execute(
        "SELECT customer_id, name FROM customers WHERE sandbox_id = ? AND customer_id = ?",
        (sandbox_id, customer_id),
    ).fetchone()
    if cust is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Customer '{customer_id}' was not found.",
            error_code="customer_not_found",
        )
    line_items = args["line_items"]
    subtotal = round(sum(int(li["quantity"]) * float(li["unit_price"]) for li in line_items), 2)
    tax_amount = 0.0
    total_amount = round(subtotal + tax_amount, 2)
    initial_status = args.get("initial_status", "draft")
    side_effects = [
        (
            f"Create {initial_status} invoice for {customer_id} "
            f"totaling {total_amount:.2f} {args['currency']}."
        ),
        f"Insert {len(line_items)} invoice line item(s).",
    ]
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message="Dry-run: invoice creation is valid.",
            data={
                "customer_id": customer_id,
                "currency": args["currency"],
                "due_date": args["due_date"],
                "initial_status": initial_status,
                "subtotal": subtotal,
                "total_amount": total_amount,
                "line_item_count": len(line_items),
            },
            affected_count=1 + len(line_items),
            affected_entities=[customer_id],
            side_effects=side_effects,
        )
    count = int(
        conn.execute(
            "SELECT COUNT(*) AS c FROM invoices WHERE sandbox_id = ?", (sandbox_id,)
        ).fetchone()["c"]
    )
    invoice_id = f"INV-{now.year}-{200 + count:03d}"
    ts = format_utc(now)
    conn.execute(
        """
        INSERT INTO invoices (
            invoice_id, sandbox_id, customer_id, status, currency, subtotal,
            tax_amount, total_amount, due_date, notes, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            invoice_id,
            sandbox_id,
            customer_id,
            initial_status,
            args["currency"],
            subtotal,
            tax_amount,
            total_amount,
            args["due_date"],
            args.get("notes"),
            ts,
            ts,
        ),
    )
    for idx, li in enumerate(line_items, start=1):
        line_total = round(int(li["quantity"]) * float(li["unit_price"]), 2)
        conn.execute(
            """
            INSERT INTO invoice_line_items
                (line_item_id, sandbox_id, invoice_id, description,
                 quantity, unit_price, line_total)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"{invoice_id}-L{idx}-{uuid.uuid4().hex[:4]}",
                sandbox_id,
                invoice_id,
                li["description"],
                int(li["quantity"]),
                float(li["unit_price"]),
                line_total,
            ),
        )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Created invoice {invoice_id}.",
        data={
            "invoice_id": invoice_id,
            "customer_id": customer_id,
            "status": initial_status,
            "currency": args["currency"],
            "subtotal": subtotal,
            "total_amount": total_amount,
            "due_date": args["due_date"],
            "line_item_count": len(line_items),
        },
        affected_count=1 + len(line_items),
        affected_entities=[invoice_id, customer_id],
        side_effects=side_effects,
    )


def _handle_finance_flag_billing_dispute(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    ref_id = args["reference_id"]
    if ref_id.startswith("INV-"):
        ref_type = "invoice"
        ref_row = conn.execute(
            (
                "SELECT total_amount AS amount, currency "
                "FROM invoices WHERE sandbox_id = ? AND invoice_id = ?"
            ),
            (sandbox_id, ref_id),
        ).fetchone()
    else:
        ref_type = "payment"
        ref_row = conn.execute(
            "SELECT amount, currency FROM payments WHERE sandbox_id = ? AND payment_id = ?",
            (sandbox_id, ref_id),
        ).fetchone()
    if ref_row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Referenced {ref_type} '{ref_id}' was not found.",
            error_code="reference_not_found",
        )
    existing = conn.execute(
        (
            "SELECT dispute_id FROM billing_disputes "
            "WHERE sandbox_id = ? AND reference_id = ? AND status = 'open'"
        ),
        (sandbox_id, ref_id),
    ).fetchone()
    if existing is not None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_CONFLICT,
            message=f"An open dispute ({existing['dispute_id']}) already exists for '{ref_id}'.",
            error_code="dispute_already_open",
            affected_entities=[ref_id, existing["dispute_id"]],
        )
    disputed_amount = args.get("disputed_amount")
    if disputed_amount is not None and float(disputed_amount) > float(ref_row["amount"]) + 1e-9:
        return HandlerOutcome(
            status=ExecutionStatus.BUSINESS_RULE_VIOLATION,
            message=(
                f"Disputed amount {float(disputed_amount):.2f} exceeds {ref_type} amount "
                f"{float(ref_row['amount']):.2f}."
            ),
            error_code="disputed_amount_exceeds_total",
            affected_entities=[ref_id],
        )
    side_effects = [f"Open billing dispute on {ref_type} {ref_id}."]
    if ref_type == "invoice":
        side_effects.append(f"Mark invoice {ref_id} status as 'disputed'.")
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: billing dispute on {ref_id} is valid.",
            data={"reference_id": ref_id, "reason_code": args["reason_code"]},
            affected_count=1,
            affected_entities=[ref_id],
            side_effects=side_effects,
        )
    dispute_id = _next_id("DSP")
    conn.execute(
        """
        INSERT INTO billing_disputes (
            dispute_id, sandbox_id, reference_id, reference_type, reason_code,
            disputed_amount, description, status, opened_by, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)
        """,
        (
            dispute_id,
            sandbox_id,
            ref_id,
            ref_type,
            args["reason_code"],
            disputed_amount,
            args["description"],
            actor.actor_id,
            format_utc(now),
        ),
    )
    if ref_type == "invoice":
        conn.execute(
            (
                "UPDATE invoices SET status = 'disputed', updated_at = ? "
                "WHERE sandbox_id = ? AND invoice_id = ?"
            ),
            (format_utc(now), sandbox_id, ref_id),
        )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Opened billing dispute {dispute_id} for {ref_id}.",
        data={
            "dispute_id": dispute_id,
            "reference_id": ref_id,
            "reason_code": args["reason_code"],
            "disputed_amount": disputed_amount,
            "status": "open",
        },
        affected_count=2 if ref_type == "invoice" else 1,
        affected_entities=[dispute_id, ref_id],
        side_effects=side_effects,
    )


# ---------------------------------------------------------------------------
# Projects (5 tools)
# ---------------------------------------------------------------------------


def _handle_projects_search_tasks(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    clauses = ["sandbox_id = ?"]
    params: list[Any] = [sandbox_id]
    if "project_id" in args:
        clauses.append("project_id = ?")
        params.append(args["project_id"])
    if "query" in args:
        like = f"%{args['query']}%"
        clauses.append("(title LIKE ? OR COALESCE(description, '') LIKE ?)")
        params.extend([like, like])
    if "assignee_id" in args:
        clauses.append("assignee_id = ?")
        params.append(args["assignee_id"])
    if "status" in args:
        clauses.append("status = ?")
        params.append(args["status"])
    if "priority" in args:
        clauses.append("priority = ?")
        params.append(args["priority"])
    if "due_before" in args:
        clauses.append("due_date IS NOT NULL AND due_date <= ?")
        params.append(args["due_before"])
    params.append(int(args.get("limit", 25)))
    sql = (
        "SELECT task_id, project_id, title, assignee_id, status, priority, due_date "
        f"FROM tasks WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC LIMIT ?"
    )
    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Found {len(rows)} matching task(s).",
        data={"tasks": rows, "count": len(rows)},
        affected_entities=[r["task_id"] for r in rows],
    )


def _handle_projects_get_sprint_summary(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    project_id = args["project_id"]
    proj = conn.execute(
        (
            "SELECT project_id, name, active_sprint_id "
            "FROM projects WHERE sandbox_id = ? AND project_id = ?"
        ),
        (sandbox_id, project_id),
    ).fetchone()
    if proj is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Project '{project_id}' was not found.",
            error_code="project_not_found",
        )
    sprint_id = args.get("sprint_id") or proj["active_sprint_id"]
    rows = conn.execute(
        (
            "SELECT status, due_date FROM tasks "
            "WHERE sandbox_id = ? AND project_id = ? AND (sprint_id = ? OR ? IS NULL)"
        ),
        (sandbox_id, project_id, sprint_id, sprint_id),
    ).fetchall()
    by_status: dict[str, int] = {}
    today = now.date().isoformat()
    overdue = 0
    for r in rows:
        st = r["status"]
        by_status[st] = by_status.get(st, 0) + 1
        if r["due_date"] and r["due_date"] < today and st != "done":
            overdue += 1
    total = len(rows)
    done = by_status.get("done", 0)
    completion_pct = round(100.0 * done / total, 1) if total > 0 else 0.0
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Computed sprint summary for {project_id} ({sprint_id}).",
        data={
            "project_id": project_id,
            "sprint_id": sprint_id,
            "total_tasks": total,
            "by_status": by_status,
            "blocked_count": by_status.get("blocked", 0),
            "overdue_count": overdue,
            "completion_pct": completion_pct,
        },
        affected_entities=[project_id] + ([sprint_id] if sprint_id else []),
    )


def _handle_projects_create_task(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    project_id = args["project_id"]
    proj = conn.execute(
        "SELECT project_id, active_sprint_id FROM projects WHERE sandbox_id = ? AND project_id = ?",
        (sandbox_id, project_id),
    ).fetchone()
    if proj is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Project '{project_id}' was not found.",
            error_code="project_not_found",
        )
    priority = args.get("priority", "medium")
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: task would be created in project {project_id}.",
            data={"project_id": project_id, "title": args["title"], "priority": priority},
            affected_count=1,
            affected_entities=[project_id],
            side_effects=[f"Insert new task in project {project_id}."],
        )
    count = int(
        conn.execute(
            "SELECT COUNT(*) AS c FROM tasks WHERE sandbox_id = ?", (sandbox_id,)
        ).fetchone()["c"]
    )
    task_id = f"TSK-{500 + count}"
    ts = format_utc(now)
    conn.execute(
        """
        INSERT INTO tasks (
            task_id, sandbox_id, project_id, sprint_id, title, description,
            assignee_id, status, priority, due_date, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'todo', ?, ?, ?, ?)
        """,
        (
            task_id,
            sandbox_id,
            project_id,
            proj["active_sprint_id"],
            args["title"],
            args.get("description"),
            args.get("assignee_id"),
            priority,
            args.get("due_date"),
            ts,
            ts,
        ),
    )
    conn.execute(
        """
        INSERT INTO task_events (
            event_id, sandbox_id, task_id, actor_id, event_type,
            old_value, new_value, comment, created_at
        )
        VALUES (?, ?, ?, ?, 'created', NULL, 'todo', ?, ?)
        """,
        (_next_id("TEV"), sandbox_id, task_id, actor.actor_id, args["title"], ts),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Created task {task_id} in {project_id}.",
        data={
            "task_id": task_id,
            "project_id": project_id,
            "title": args["title"],
            "status": "todo",
            "priority": priority,
            "assignee_id": args.get("assignee_id"),
        },
        affected_count=1,
        affected_entities=[task_id, project_id],
        side_effects=[f"Created task {task_id}."],
    )


def _handle_projects_assign_task(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    task_id = args["task_id"]
    assignee_id = args["assignee_id"]
    row = conn.execute(
        "SELECT task_id, assignee_id FROM tasks WHERE sandbox_id = ? AND task_id = ?",
        (sandbox_id, task_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Task '{task_id}' was not found.",
            error_code="task_not_found",
        )
    old_assignee = row["assignee_id"]
    side_effects = [f"Reassign task {task_id} from {old_assignee} to {assignee_id}."]
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: task {task_id} would be assigned to {assignee_id}.",
            data={"task_id": task_id, "old_assignee": old_assignee, "new_assignee": assignee_id},
            affected_count=1,
            affected_entities=[task_id],
            side_effects=side_effects,
        )
    ts = format_utc(now)
    conn.execute(
        "UPDATE tasks SET assignee_id = ?, updated_at = ? WHERE sandbox_id = ? AND task_id = ?",
        (assignee_id, ts, sandbox_id, task_id),
    )
    conn.execute(
        """
        INSERT INTO task_events (
            event_id, sandbox_id, task_id, actor_id, event_type,
            old_value, new_value, comment, created_at
        )
        VALUES (?, ?, ?, ?, 'assigned', ?, ?, ?, ?)
        """,
        (
            _next_id("TEV"),
            sandbox_id,
            task_id,
            actor.actor_id,
            old_assignee,
            assignee_id,
            args.get("note"),
            ts,
        ),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Assigned task {task_id} to {assignee_id}.",
        data={"task_id": task_id, "previous_assignee": old_assignee, "assignee_id": assignee_id},
        affected_count=1,
        affected_entities=[task_id],
        side_effects=side_effects,
    )


def _handle_projects_update_task_status(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    task_id = args["task_id"]
    new_status = args["status"]
    row = conn.execute(
        "SELECT task_id, status FROM tasks WHERE sandbox_id = ? AND task_id = ?",
        (sandbox_id, task_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Task '{task_id}' was not found.",
            error_code="task_not_found",
        )
    old_status = row["status"]
    side_effects = [f"Transition task {task_id} from '{old_status}' to '{new_status}'."]
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: task {task_id} would transition to '{new_status}'.",
            data={"task_id": task_id, "previous_status": old_status, "new_status": new_status},
            affected_count=1,
            affected_entities=[task_id],
            side_effects=side_effects,
        )
    ts = format_utc(now)
    conn.execute(
        "UPDATE tasks SET status = ?, updated_at = ? WHERE sandbox_id = ? AND task_id = ?",
        (new_status, ts, sandbox_id, task_id),
    )
    conn.execute(
        """
        INSERT INTO task_events (
            event_id, sandbox_id, task_id, actor_id, event_type,
            old_value, new_value, comment, created_at
        )
        VALUES (?, ?, ?, ?, 'status_changed', ?, ?, ?, ?)
        """,
        (
            _next_id("TEV"),
            sandbox_id,
            task_id,
            actor.actor_id,
            old_status,
            new_status,
            args.get("comment"),
            ts,
        ),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Updated task {task_id} status to '{new_status}'.",
        data={"task_id": task_id, "previous_status": old_status, "status": new_status},
        affected_count=1,
        affected_entities=[task_id],
        side_effects=side_effects,
    )


# ---------------------------------------------------------------------------
# Support (5 tools)
# ---------------------------------------------------------------------------


def _handle_support_search_tickets(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    _now: datetime,
) -> HandlerOutcome:
    clauses = ["sandbox_id = ?"]
    params: list[Any] = [sandbox_id]
    if "query" in args:
        like = f"%{args['query']}%"
        clauses.append("(subject LIKE ? OR description LIKE ?)")
        params.extend([like, like])
    if "customer_id" in args:
        clauses.append("customer_id = ?")
        params.append(args["customer_id"])
    if "status" in args:
        clauses.append("status = ?")
        params.append(args["status"])
    if "priority" in args:
        clauses.append("priority = ?")
        params.append(args["priority"])
    if "category" in args:
        clauses.append("category = ?")
        params.append(args["category"])
    if "created_from" in args:
        clauses.append("substr(created_at, 1, 10) >= ?")
        params.append(args["created_from"])
    if "created_to" in args:
        clauses.append("substr(created_at, 1, 10) <= ?")
        params.append(args["created_to"])
    params.append(int(args.get("limit", 20)))
    sql = (
        "SELECT ticket_id, customer_id, subject, category, priority, "
        "status, escalated_tier, created_at "
        f"FROM tickets WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?"
    )
    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    return HandlerOutcome(
        status=ExecutionStatus.DRY_RUN_PREVIEW if dry_run else ExecutionStatus.SUCCESS,
        message=f"Found {len(rows)} matching ticket(s).",
        data={"tickets": rows, "count": len(rows)},
        affected_entities=[r["ticket_id"] for r in rows],
    )


def _handle_support_create_ticket(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    category = args.get("category", "technical")
    priority = args.get("priority", "medium")
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message="Dry-run: new support ticket would be opened.",
            data={
                "customer_id": args["customer_id"],
                "subject": args["subject"],
                "category": category,
                "priority": priority,
            },
            affected_count=1,
            side_effects=[f"Open new {priority} {category} ticket."],
        )
    count = int(
        conn.execute(
            "SELECT COUNT(*) AS c FROM tickets WHERE sandbox_id = ?", (sandbox_id,)
        ).fetchone()["c"]
    )
    ticket_id = f"TKT-{8000 + count}"
    ts = format_utc(now)
    conn.execute(
        """
        INSERT INTO tickets (
            ticket_id, sandbox_id, customer_id, subject, description, category,
            priority, status, escalated_tier, resolution_summary, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', NULL, NULL, ?, ?)
        """,
        (
            ticket_id,
            sandbox_id,
            args["customer_id"],
            args["subject"],
            args["description"],
            category,
            priority,
            ts,
            ts,
        ),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Created support ticket {ticket_id}.",
        data={
            "ticket_id": ticket_id,
            "customer_id": args["customer_id"],
            "subject": args["subject"],
            "category": category,
            "priority": priority,
            "status": "open",
        },
        affected_count=1,
        affected_entities=[ticket_id],
        side_effects=[f"Created support ticket {ticket_id}."],
    )


def _handle_support_add_ticket_note(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    ticket_id = args["ticket_id"]
    row = conn.execute(
        "SELECT ticket_id FROM tickets WHERE sandbox_id = ? AND ticket_id = ?",
        (sandbox_id, ticket_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Ticket '{ticket_id}' was not found.",
            error_code="ticket_not_found",
        )
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: internal note would be attached to {ticket_id}.",
            data={"ticket_id": ticket_id},
            affected_count=1,
            affected_entities=[ticket_id],
            side_effects=[f"Append internal agent-only note to {ticket_id}."],
        )
    note_id = _next_id("NOT")
    conn.execute(
        """
        INSERT INTO ticket_notes (note_id, sandbox_id, ticket_id, author_id, note, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (note_id, sandbox_id, ticket_id, actor.actor_id, args["note"], format_utc(now)),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Added internal note {note_id} to ticket {ticket_id}.",
        data={"note_id": note_id, "ticket_id": ticket_id},
        affected_count=1,
        affected_entities=[note_id, ticket_id],
        side_effects=[f"Added internal note {note_id} to {ticket_id}."],
    )


def _handle_support_update_ticket_status(
    conn: sqlite3.Connection,
    sandbox_id: str,
    _actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    ticket_id = args["ticket_id"]
    new_status = args["status"]
    row = conn.execute(
        "SELECT ticket_id, status FROM tickets WHERE sandbox_id = ? AND ticket_id = ?",
        (sandbox_id, ticket_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Ticket '{ticket_id}' was not found.",
            error_code="ticket_not_found",
        )
    old_status = row["status"]
    side_effects = [f"Transition ticket {ticket_id} from '{old_status}' to '{new_status}'."]
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: ticket {ticket_id} would transition to '{new_status}'.",
            data={"ticket_id": ticket_id, "previous_status": old_status, "new_status": new_status},
            affected_count=1,
            affected_entities=[ticket_id],
            side_effects=side_effects,
        )
    conn.execute(
        """
        UPDATE tickets
        SET status = ?, resolution_summary = COALESCE(?, resolution_summary), updated_at = ?
        WHERE sandbox_id = ? AND ticket_id = ?
        """,
        (new_status, args.get("resolution_summary"), format_utc(now), sandbox_id, ticket_id),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Updated ticket {ticket_id} status to '{new_status}'.",
        data={"ticket_id": ticket_id, "previous_status": old_status, "status": new_status},
        affected_count=1,
        affected_entities=[ticket_id],
        side_effects=side_effects,
    )


def _handle_support_escalate_ticket(
    conn: sqlite3.Connection,
    sandbox_id: str,
    actor: ActorContext,
    args: dict[str, Any],
    dry_run: bool,
    now: datetime,
) -> HandlerOutcome:
    ticket_id = args["ticket_id"]
    target_tier = args["target_tier"]
    reason = args["reason"]
    row = conn.execute(
        (
            "SELECT ticket_id, status, escalated_tier "
            "FROM tickets WHERE sandbox_id = ? AND ticket_id = ?"
        ),
        (sandbox_id, ticket_id),
    ).fetchone()
    if row is None:
        return HandlerOutcome(
            status=ExecutionStatus.RESOURCE_NOT_FOUND,
            message=f"Ticket '{ticket_id}' was not found.",
            error_code="ticket_not_found",
        )
    if row["status"] in {"resolved", "closed"}:
        return HandlerOutcome(
            status=ExecutionStatus.BUSINESS_RULE_VIOLATION,
            message=f"Ticket '{ticket_id}' is '{row['status']}' and cannot be escalated.",
            error_code="ticket_not_escalatable",
            affected_entities=[ticket_id],
        )
    side_effects = [f"Escalate ticket {ticket_id} to '{target_tier}' queue."]
    if dry_run:
        return HandlerOutcome(
            status=ExecutionStatus.DRY_RUN_PREVIEW,
            message=f"Dry-run: ticket {ticket_id} would be escalated to '{target_tier}'.",
            data={"ticket_id": ticket_id, "target_tier": target_tier, "reason": reason},
            affected_count=1,
            affected_entities=[ticket_id],
            side_effects=side_effects,
        )
    esc_id = _next_id("ESC")
    ts = format_utc(now)
    conn.execute(
        """
        INSERT INTO ticket_escalations
            (escalation_id, sandbox_id, ticket_id, target_tier, reason, escalated_by, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (esc_id, sandbox_id, ticket_id, target_tier, reason, actor.actor_id, ts),
    )
    conn.execute(
        """
        UPDATE tickets
        SET status = 'escalated', escalated_tier = ?, updated_at = ?
        WHERE sandbox_id = ? AND ticket_id = ?
        """,
        (target_tier, ts, sandbox_id, ticket_id),
    )
    return HandlerOutcome(
        status=ExecutionStatus.SUCCESS,
        message=f"Escalated ticket {ticket_id} to {target_tier}.",
        data={
            "escalation_id": esc_id,
            "ticket_id": ticket_id,
            "target_tier": target_tier,
            "status": "escalated",
        },
        affected_count=2,
        affected_entities=[esc_id, ticket_id],
        side_effects=side_effects,
    )


APPROVED_HANDLERS: Final[dict[str, HandlerFunc]] = {
    # Commerce (5)
    "commerce.cancel_order": _handle_commerce_cancel_order,
    "commerce.check_inventory": _handle_commerce_check_inventory,
    "commerce.get_order_status": _handle_commerce_get_order_status,
    "commerce.request_refund": _handle_commerce_request_refund,
    "commerce.search_orders": _handle_commerce_search_orders,
    # Communication (5)
    "communication.draft_email": _handle_communication_draft_email,
    "communication.schedule_notification": _handle_communication_schedule_notification,
    "communication.search_messages": _handle_communication_search_messages,
    "communication.send_email": _handle_communication_send_email,
    "communication.send_internal_message": _handle_communication_send_internal_message,
    # Documents (5)
    "documents.archive_document": _handle_documents_archive_document,
    "documents.create_document": _handle_documents_create_document,
    "documents.get_document": _handle_documents_get_document,
    "documents.search_documents": _handle_documents_search_documents,
    "documents.summarize_document": _handle_documents_summarize_document,
    # Finance (5)
    "finance.create_invoice": _handle_finance_create_invoice,
    "finance.flag_billing_dispute": _handle_finance_flag_billing_dispute,
    "finance.get_invoice_details": _handle_finance_get_invoice_details,
    "finance.get_payment_status": _handle_finance_get_payment_status,
    "finance.search_invoices": _handle_finance_search_invoices,
    # Projects (5)
    "projects.assign_task": _handle_projects_assign_task,
    "projects.create_task": _handle_projects_create_task,
    "projects.get_sprint_summary": _handle_projects_get_sprint_summary,
    "projects.search_tasks": _handle_projects_search_tasks,
    "projects.update_task_status": _handle_projects_update_task_status,
    # Support (5)
    "support.add_ticket_note": _handle_support_add_ticket_note,
    "support.create_ticket": _handle_support_create_ticket,
    "support.escalate_ticket": _handle_support_escalate_ticket,
    "support.search_tickets": _handle_support_search_tickets,
    "support.update_ticket_status": _handle_support_update_ticket_status,
}
