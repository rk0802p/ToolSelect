# Phase 12 Report — Synthetic Enterprise Sandbox, Permissions, Confirmation & Audited Execution

**Status:** Complete (local, uncommitted on `main`)  
**Catalog:** `catalog/tools_v2.json` (`2.0.0`, schema `1.1.0`, 30/30 canonical tools implemented)  
**Database Engine:** SQLite 3 (WAL mode, `PRAGMA foreign_keys = ON`, `schema_version = 1`, zero external server dependencies)  
**Policy Version:** `1.0.0`

---

## 1. Architecture Summary

Phase 12 extends ToolSelect from validated tool proposals (`ToolProposal` in Phase 11) to real, isolated execution inside a synthetic local SQLite enterprise environment. It preserves a strict separation of stages:

```text
Natural-language request
  -> Phase 9  routing + calibrated confidence + OOD abstention policy
  -> Phase 11 argument extraction + strict JSON-Schema validation (ToolProposal)
  -> Phase 12 server-side RBAC authorization & sandbox scoping (AuthDecision)
  -> Phase 12 bound two-step confirmation for 8 confirmation-required tools
  -> Phase 12 atomic SQLite transaction (BEGIN IMMEDIATE) + idempotency key check
  -> Phase 12 approved parameterized tool handler (30/30 canonical tools)
  -> Phase 12 persistent redacted operational audit log (execution_audit_log)
```

### Key Modules Added

| Module | Responsibility |
| --- | --- |
| `src/toolselect/execution_types.py` | Typed contracts (`ExecutionStatus`, `ActorContext`, `AuthDecision`, `ConfirmationRequest`, `ExecutionPlan`, `ExecutionResult`, `AuditRecord`), 10 RBAC roles, canonical payload hashing, sensitive-field redaction |
| `src/toolselect/sandbox_db.py` | `SandboxDatabase` (thread-safe, `BEGIN IMMEDIATE` transactions, rollback on error), versioned DDL (`schema_migrations`), deterministic seed data for 2 isolated sandboxes (`sandbox_acme`, `sandbox_northwind`), integrity check, reset guard |
| `src/toolselect/sandbox_auth.py` | Server-side authorization (`authorize_execution`), HMAC-SHA256 bound confirmation creation (`create_confirmation_request`), atomic verify-and-consume (`verify_and_consume_confirmation`) |
| `src/toolselect/sandbox_handlers.py` | Explicit `APPROVED_HANDLERS` registry covering all 30 canonical tools across all 6 domains with parameterized SQL, business-rule enforcement, and dry-run previews |
| `src/toolselect/sandbox_executor.py` | `SandboxExecutor` orchestrator (`create_execution_plan`, `execute_tool`, `execute_proposal`), idempotency handling, audit recording, latency benchmarking |
| `tests/test_phase12_sandbox.py` | 14 deterministic test suites covering all 30 handlers, security, isolation, confirmation lifecycle, idempotency, concurrency, rollback, dynamic tool blocking, redaction, and CLI smoke tests |

---

## 2. Database Schema & Tenancy

The SQLite schema (`SCHEMA_VERSION = 1`) models 28 tables derived directly from `catalog/tools_v2.json`:

- **Core & Tenancy:** `sandboxes`, `actors`, `customers`
- **Commerce:** `warehouses`, `products`, `inventory`, `orders`, `order_tracking_events`, `refunds`
- **Finance:** `invoices`, `invoice_line_items`, `payments`, `billing_disputes`
- **Communication:** `message_threads`, `messages`, `email_drafts`, `scheduled_notifications`
- **Documents:** `documents`
- **Projects:** `projects`, `sprints`, `tasks`, `task_events`
- **Support:** `tickets`, `ticket_notes`, `ticket_escalations`
- **Operational Execution:** `confirmation_requests`, `idempotency_records`, `execution_audit_log`, `schema_migrations`

Every business entity is scoped by `sandbox_id`. Cross-tenant queries return `RESOURCE_NOT_FOUND` rather than leaking records from another sandbox.

---

## 3. Tool Handler Coverage (30/30 Canonical Tools)

| Domain | Read Tools (15 total) | Write Tools — Direct (7) | Write Tools — Confirmation Required (8) |
| --- | --- | --- | --- |
| **Commerce** | `get_order_status`, `search_orders`, `check_inventory` | — | `cancel_order` (`high`), `request_refund` (`high`) |
| **Communication** | `search_messages` | `draft_email`, `send_internal_message` | `schedule_notification` (`medium`), `send_email` (`high`) |
| **Documents** | `get_document`, `search_documents`, `summarize_document` | `create_document` | `archive_document` (`medium`) |
| **Finance** | `search_invoices`, `get_invoice_details`, `get_payment_status` (`anyOf`) | — | `create_invoice` (`high`), `flag_billing_dispute` (`medium`) |
| **Projects** | `search_tasks`, `get_sprint_summary` | `create_task`, `assign_task`, `update_task_status` | — |
| **Support** | `search_tickets` | `create_ticket`, `add_ticket_note`, `update_ticket_status` | `escalate_ticket` (`high`) |

Dynamic catalog additions without an entry in `APPROVED_HANDLERS` are rejected server-side with `UNSUPPORTED_EXECUTION` (`no_approved_handler`), even if an upstream classifier routes to them.

---

## 4. Authorization, Confirmation & Idempotency Invariants

1. **Authorization is strictly server-side:** High classifier confidence, retrieval scores, schema validity, or client-supplied flags (`client_authorized=True`) are ignored and never authorize execution.
2. **Abstention preservation:** `execute_proposal()` refuses `ABSTAIN`, `CLARIFY`, `NEEDS_ARGUMENTS`, `NO_TOOL`, `UNSUPPORTED`, `MULTI_INTENT`, or `execution_ready_proposal=False` before any handler is invoked.
3. **Bound two-step confirmation:** Confirmation records store an HMAC-SHA256 `binding_digest` over `(confirmation_id, tool_id, payload_hash, actor_id, sandbox_id, catalog_version, policy_version, expires_at)`. Payloads modified after issuance, expired requests, cross-actor/cross-sandbox attempts, and replays are rejected. Consumption happens atomically (`UPDATE ... WHERE status = 'pending'`) inside the execution transaction.
4. **Idempotency & rollback:** Repeated requests with the same `(sandbox_id, idempotency_key, actor_id, tool_id, payload_hash)` return the recorded `ExecutionResult` with `idempotent_replay=True` without re-executing mutations. Reusing a key with a different payload/tool/actor returns `RESOURCE_CONFLICT`. Unexpected exceptions roll back the SQLite transaction, sanitize the returned error message, and still persist an audit entry.
5. **Audit redaction:** Every execution and rejection attempt records an `execution_audit_log` row with sensitive keys (`password`, `secret`, `token`, `api_key`, etc.), bearer assignments, and card-like digit sequences redacted.

---

## 5. Actual Benchmark Results

Measured on Windows 11, Python 3.11.9, SQLite WAL mode (`artifacts/sandbox/demo_phase12.sqlite3`, `runs=30`, `warmup=5`, full server-side RBAC + persistent audit logging included):

| Operation | p50 (ms) | p95 (ms) | Mean (ms) |
| --- | ---: | ---: | ---: |
| `read_search_invoices` (`finance.search_invoices`) | 0.2892 | 0.6178 | 0.3286 |
| `dry_run_cancel_order` (`commerce.cancel_order`, `dry_run=True`) | 0.2932 | 0.4566 | 0.3019 |
| `permission_denied` (`commerce.cancel_order`, viewer role) | 0.1806 | 0.3292 | 0.2072 |
| `write_idempotent_ticket_note` (`support.add_ticket_note`) | 0.3113 | 0.4174 | 0.3201 |

---

## 6. Actual End-to-End CLI Demos (`execute-request`)

Using frozen Phase 9 `svm_wordchar_c1_hinge` policy + Phase 11 deterministic extractor + Phase 12 SQLite sandbox:

1. **Supported read:** `"Find overdue invoices for Acme Corp"`  
   → Proposal: `route | tool=finance.search_invoices | status=ready_for_phase12_auth`  
   → Execution: `success | auth=authorized | confirm=not_required | Found 1 matching invoice(s).`
2. **Unsupported / OOD abstention:** `"Book me a flight to Mars tomorrow"`  
   → Proposal: `abstain | tool=None | status=routing_abstain`  
   → Execution: `abstained | auth=skipped_non_routed_proposal`
3. **Missing-argument clarification:** `"Request a refund on order ORD-4821"`  
   → Proposal: `needs_arguments | tool=commerce.request_refund | status=needs_arguments`  
   → Execution: `needs_arguments | auth=skipped_non_routed_proposal`

---

## 7. Known Limitations & Phase 13 Readiness

- **Single-process SQLite concurrency:** In-process writes are serialized with a `threading.RLock` and SQLite `BEGIN IMMEDIATE`. Multi-process production deployments would require PostgreSQL or an equivalent transactional store behind the `SandboxDatabase` interface.
- **Local synthetic HMAC secret:** Confirmation binding uses a static synthetic secret for local sandbox reproducibility. Phase 13+ HTTP deployments must load secrets from environment configuration/secret management.
- **No real external integrations:** All emails, refunds, invoices, tickets, and notifications exist exclusively inside the local SQLite database.
- **Readiness:** Phase 12 is complete and ready for **Phase 13** (FastAPI routing/inference/execution service wrapping `predict_unified_proposal` and `SandboxExecutor` with dry-run defaults).
