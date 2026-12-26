# ToolSelect Independent Challenge Set — Contributor Brief

> **Bias guard:** This brief intentionally omits synthetic training examples and model-generated paraphrases. Write natural operational requests in your own words.

Catalog: `toolselect-enterprise-ops` v`2.0.0` (`f71daf4031ba...`)

## What to Write

- Natural single-turn enterprise operations requests (formal, casual, terse, typos, indirect).
- Mix of clear single-tool intents, missing-argument requests, ambiguous requests, multi-step requests, no-tool chat/questions, and unsupported (near-OOD / far-OOD) actions.
- Include negation and corrections (e.g., *'wait, don't send it yet — just save it'*).
- Do **not** include real customer names, emails, PII, or credentials.

## Suggested Target Mix (300-500 Total)

| Category | Target Share | Notes |
| --- | --- | --- |
| Clear supported single-tool | ~50% | Spread across all 30 tools where practical |
| Missing required arguments | ~12% | Omit >=1 required param (do not invent) |
| Confusable tool boundaries | ~10% | Draft vs send, cancel vs refund, search vs status |
| Unsupported (`near_ood`/`far_ood`) | ~10% | Plausible requests outside schemas |
| Ambiguous requests | ~8% | Genuinely underspecified between >=2 tools |
| Multi-intent requests | ~5% | Require >=2 separate tool calls |
| No-tool requests | ~5% | General questions, chitchat, conceptual explanations |

Include casual wording, abbreviations, typos, negation/corrections, and extra background.

## Submission Format (UTF-8 JSONL)

Submit one JSON object per line with pseudonymous IDs (`author_id != validator_id`).
Keep `author_kind` strictly equal to `"independent_human"` (no AI-generated queries).

```json
{"challenge_id": "ch_0001", "catalog_id": "toolselect-enterprise-ops", "catalog_version": "2.0.0", "catalog_hash": "f71daf4031baf149875cd85dcacf2c3650ed1779d56666a523619a615e03ca7b", "text": "<your original natural request>", "context": null, "label_type": "single_tool", "routing_decision": "route", "target_tool": "<domain.tool_name>", "candidate_tools": [], "missing_arguments": [], "domain": "<domain>", "difficulty": "challenge", "author_id": "contrib_a", "author_kind": "independent_human", "validator_id": "reviewer_b", "disagreement_recorded": false, "resolution_notes": null}
```

## Supported Tool Capabilities (Neutral Reference)

### Domain: `commerce` — E-commerce

- **`commerce.cancel_order`** (Cancel Order): Cancel an unshipped e-commerce order before fulfillment or carrier pickup. Stops shipment preparation and marks the order as cancelled. Does not initiate a refund for orders that have already shipped or been delivered.
  - Required params: `order_id, reason`
  - Limitations: Cannot cancel orders already shipped, in transit, or delivered; Does not process monetary refunds or reverse settled card charges directly; Cannot cancel individual line items independently of the full order
- **`commerce.check_inventory`** (Check Inventory): Check current available stock quantity, reserved count, and restock status for a product SKU across all warehouses or a specific warehouse location.
  - Required params: `sku`
  - Limitations: Does not reserve, decrement, or transfer stock quantities; Cannot create supplier purchase orders for out-of-stock items; Does not show historical sales orders containing the SKU
- **`commerce.get_order_status`** (Get Order Status): Retrieve the current fulfillment, shipment, carrier tracking, and delivery status for a single known order ID. Read-only lookup for one specific order rather than searching across orders.
  - Required params: `order_id`
  - Limitations: Requires a specific order ID; cannot search by customer name, email, or date range; Does not verify bank settlement or credit card clearing details; Does not modify, cancel, or refund the order
- **`commerce.request_refund`** (Request Refund): Submit a full or partial refund request for a paid, shipped, delivered, or returned order. Records refund amount, currency, and reason for financial processing. Does not cancel an unshipped order before fulfillment.
  - Required params: `amount, order_id, reason`
  - Limitations: Does not stop warehouse fulfillment of an unshipped order (use cancel_order instead); Cannot open a chargeback or billing dispute on an invoice without an order refund context; Cannot invent a refund amount when full or partial refund value is omitted (treat as missing_arguments)
- **`commerce.search_orders`** (Search Orders): Search and list multiple e-commerce orders using filter criteria such as customer identifier, fulfillment status, date range, or order total range. Returns matching order summaries rather than detailed tracking for one known order ID.
  - Required params: `none`
  - Limitations: Does not return step-by-step carrier scan events (use get_order_status for a specific order); Cannot search accounting invoices or non-commerce billing statements; Read-only; cannot cancel or refund orders found in results

### Domain: `communication` — Communication

- **`communication.draft_email`** (Draft Email): Create and save an unsent email draft containing recipients, subject, and body text so a user can review or edit it before sending. Never transmits or delivers email externally.
  - Required params: `body, subject, to`
  - Limitations: Does not send or deliver the email to any recipient; Cannot schedule automatic future transmission; Does not create internal wiki documents or SOP pages
- **`communication.schedule_notification`** (Schedule Notification): Schedule an automated future reminder or notification to be delivered to a recipient or channel at an explicit ISO 8601 timestamp with timezone. Does not send immediately.
  - Required params: `channel, message, recipient, send_at`
  - Limitations: Does not deliver messages immediately (use send_internal_message or send_email); Requires an explicit timestamp with timezone offset or UTC indicator; Cannot create recurring cron schedules in v1
- **`communication.search_messages`** (Search Messages): Search historical email and internal message threads by keyword, sender, recipient, channel, or date range. Read-only lookup across past communications.
  - Required params: `query`
  - Limitations: Cannot draft, send, or delete messages; Does not search wiki documents, SOPs, or PDFs (use search_documents); Does not search customer support ticket records (use search_tickets)
- **`communication.send_email`** (Send Email): Immediately transmit an email message to one or more external or internal email recipients. Irreversible external communication action that requires explicit confirmation; does not merely save a draft.
  - Required params: `body, subject, to`
  - Limitations: Irreversible once sent; use draft_email when the user wants to review first; Cannot send unconfirmed emails or invent missing recipient addresses/body text; Not intended for team-channel chat messages (use send_internal_message)
- **`communication.send_internal_message`** (Send Internal Message): Post an immediate chat message to an internal team channel (such as #ops-alerts) or a colleague's direct message inside the organization. Does not send external emails or attach notes directly to support tickets.
  - Required params: `message, target`
  - Limitations: Cannot deliver messages to external customer email addresses; Does not record notes inside a specific support ticket record (use add_ticket_note); Does not schedule messages for future timestamps

### Domain: `documents` — Documents and Knowledge

- **`documents.archive_document`** (Archive Document): Soft-archive an existing internal document, memo, or wiki page so it is marked inactive and excluded from default search results. Preserves content for auditability and does not permanently delete data.
  - Required params: `document_id, reason`
  - Limitations: Does not permanently delete or purge documents; Does not edit document body text or create a new revision; Cannot close or archive support tickets or project tasks
- **`documents.create_document`** (Create Document): Create a new internal knowledge-base document, SOP, memo, or note with a title, body content, category, and optional tags. Intended for persistent shared documentation rather than outbound messages or email drafts.
  - Required params: `body, title`
  - Limitations: Does not draft or transmit email messages (use draft_email or send_email); Does not create project tasks or assignees (use create_task); Cannot overwrite an existing document in place
- **`documents.get_document`** (Get Document): Fetch the full unmodified content and metadata of a single known internal document by document ID. Use when the caller wants the exact text rather than a search listing or condensed summary.
  - Required params: `document_id`
  - Limitations: Requires an exact document ID; cannot search by topic or keyword; Returns raw full content rather than a condensed summary (use summarize_document); Does not edit or archive the document
- **`documents.search_documents`** (Search Documents): Search internal documents, SOPs, policies, memos, and runbooks by keyword, category, or tag. Returns matching document titles, IDs, and snippets rather than summarizing one specified document.
  - Required params: `query`
  - Limitations: Does not produce an abstractive summary of a single document (use summarize_document); Does not return full unmodified text of a document (use get_document); Does not search email threads or chat messages (use search_messages)
- **`documents.summarize_document`** (Summarize Document): Generate a concise summary or bullet-point digest of a single identified internal document. Requires a document ID; does not search across the knowledge base to discover documents.
  - Required params: `document_id`
  - Limitations: Requires an existing document ID (use search_documents first if unknown); Does not return the complete verbatim text (use get_document); Cannot summarize external web URLs or unindexed local files

### Domain: `finance` — Finance and Billing

- **`finance.create_invoice`** (Create Invoice): Create a new customer invoice (draft or issued) with customer ID, currency, due date, and explicit line items. Financial mutation requiring confirmation; does not search or read existing invoices.
  - Required params: `currency, customer_id, due_date, line_items`
  - Limitations: Cannot look up or filter existing invoices (use search_invoices or get_invoice_details); Never charges a customer payment method automatically; Cannot invent missing customer IDs, quantities, unit prices, or due dates
- **`finance.flag_billing_dispute`** (Flag Billing Dispute): Open or flag a formal billing dispute on an invoice or payment charge for finance team investigation (e.g. duplicate charge, unrecognized fee, billing discrepancy). Does not issue an automatic order refund.
  - Required params: `description, reason_code, reference_id`
  - Limitations: Does not refund an e-commerce product order (use request_refund); Does not resolve or reverse settled card payments automatically; Not intended for general technical product support tickets (use create_ticket)
- **`finance.get_invoice_details`** (Get Invoice Details): Retrieve the complete record and itemized line items for a single specific invoice ID. Use when the invoice identifier is already known; does not search multiple invoices or inspect payment processor settlement hops.
  - Required params: `invoice_id`
  - Limitations: Requires an exact invoice ID; cannot search by customer or date range; Does not provide bank/gateway settlement events for a payment ID (use get_payment_status); Cannot edit or create invoices
- **`finance.get_payment_status`** (Get Payment Status): Check the real-time settlement, processing, failure, or reversal status of a payment transaction by payment_id or associated invoice_id (at least one identifier is required). Focuses on money-movement state rather than listing invoices or tracking package shipments.
  - Required params: `none`
  - Limitations: Cannot search or list invoices by customer, amount, or overdue date (use search_invoices); Does not track warehouse fulfillment or courier delivery (use get_order_status); Read-only; cannot retry charges, flag disputes, or issue refunds
- **`finance.search_invoices`** (Search Invoices): Search and filter existing billing invoices by customer, status (draft, issued, paid, overdue, disputed), due-date range, or amount range. Returns invoice summaries; does not create invoices or inspect payment processor settlement status.
  - Required params: `none`
  - Limitations: Does not create or modify invoices (use create_invoice); Does not inspect low-level payment gateway settlement or failure reasons (use get_payment_status); Does not search e-commerce shipment orders (use search_orders)

### Domain: `projects` — Project Management

- **`projects.assign_task`** (Assign Task): Assign or reassign an existing project task to a specific team member. Changes ownership only; does not alter workflow status or create a new task.
  - Required params: `assignee_id, task_id`
  - Limitations: Does not update task completion status (use update_task_status); Cannot create new tasks (use create_task); Does not escalate customer support tickets (use escalate_ticket)
- **`projects.create_task`** (Create Task): Create a new internal work item or task inside a project board with a title, optional description, priority, assignee, and due date. For internal team tracking rather than external customer support tickets.
  - Required params: `project_id, title`
  - Limitations: Does not open customer-facing support tickets (use support.create_ticket); Does not modify existing tasks (use update_task_status or assign_task); Does not create standalone wiki documents (use create_document)
- **`projects.get_sprint_summary`** (Get Sprint Summary): Retrieve aggregate progress statistics for a sprint or project window, including counts of tasks by status, completion percentage, blocked count, and overdue totals. Does not return individual task edit operations.
  - Required params: `project_id`
  - Limitations: Returns aggregate rollups rather than detailed searchable task lists (use search_tasks); Does not summarize knowledge-base documents (use summarize_document); Read-only; cannot close sprints or change task states
- **`projects.search_tasks`** (Search Tasks): Search and list individual project tasks filtered by project, assignee, workflow status, priority, keyword, or due date. Read-only query that never updates task state.
  - Required params: `none`
  - Limitations: Does not update task status or assignee (use update_task_status or assign_task); Does not compute full sprint completion analytics (use get_sprint_summary); Does not search customer support tickets (use search_tickets)
- **`projects.update_task_status`** (Update Task Status): Transition an existing project task to a new workflow status (todo, in_progress, blocked, in_review, done) with an optional status comment. Mutates task state; does not list or search tasks.
  - Required params: `status, task_id`
  - Limitations: Cannot search or filter tasks (use search_tasks); Does not reassign task ownership (use assign_task); Does not update customer support tickets (use support.update_ticket_status)

### Domain: `support` — Customer Support

- **`support.add_ticket_note`** (Add Ticket Note): Append an internal agent-only note to an existing customer support ticket for context sharing and audit history. Never emails the customer or changes ticket status.
  - Required params: `note, ticket_id`
  - Limitations: Does not notify or email the external customer (use send_email); Does not post messages in general team chat channels (use send_internal_message); Does not escalate or resolve the ticket
- **`support.create_ticket`** (Create Ticket): Open a brand-new customer support ticket for a reported customer issue, question, or incident with subject, description, category, and priority. Does not escalate an already existing ticket.
  - Required params: `customer_id, description, subject`
  - Limitations: Cannot escalate an existing ticket ID (use escalate_ticket); Does not create internal engineering/project tasks (use projects.create_task); Does not open a formal invoice billing dispute (use finance.flag_billing_dispute)
- **`support.escalate_ticket`** (Escalate Ticket): Escalate an existing customer support ticket to one of the four supported escalation queues (tier_2, tier_3, security, or billing_specialist) with an urgency justification. High-risk workflow trigger requiring confirmation; does not create new tickets.
  - Required params: `reason, target_tier, ticket_id`
  - Limitations: Requires an existing ticket ID; cannot create a brand-new ticket (use create_ticket); Supports only target_tier values tier_2, tier_3, security, and billing_specialist (no free-form on-call team names); Not for routine status transitions like marking resolved (use update_ticket_status); Does not add passive internal notes without triggering escalation (use add_ticket_note)
- **`support.search_tickets`** (Search Tickets): Search and filter customer support tickets by keyword, customer, status, priority, category, or creation date. Read-only lookup across ticket records.
  - Required params: `none`
  - Limitations: Does not search internal project tasks (use projects.search_tasks); Does not search email or chat message history (use search_messages); Cannot create, update, or escalate tickets
- **`support.update_ticket_status`** (Update Ticket Status): Change the lifecycle status (open, pending, resolved, closed) of an existing customer support ticket with an optional resolution summary. Does not escalate tickets to higher tiers or mutate project tasks.
  - Required params: `status, ticket_id`
  - Limitations: Does not escalate tickets to specialist or on-call queues (use escalate_ticket); Does not update internal project task statuses (use projects.update_task_status); Does not send an outbound customer email automatically
