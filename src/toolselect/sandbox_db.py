"""SQLite synthetic enterprise sandbox database, migrations, seeding & transactions (Phase 12).

Covers all six catalog domains derived directly from ``catalog/tools_v2.json``:
- Commerce: warehouses, products, inventory, orders, order_tracking_events, refunds
- Finance: invoices, invoice_line_items, payments, billing_disputes
- Communication: message_threads, messages, email_drafts, scheduled_notifications
- Documents: documents
- Projects: projects, sprints, tasks, task_events
- Support: tickets, ticket_notes, ticket_escalations

Plus operational tables:
- sandboxes, actors, customers
- confirmation_requests, idempotency_records, execution_audit_log
- schema_migrations

All queries use parameterized SQL and explicit foreign-key enforcement.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

from toolselect.execution_types import ROLE_PERMISSIONS, format_utc, utc_now

SCHEMA_VERSION: Final[int] = 1
DEFAULT_SANDBOX_ID: Final[str] = "sandbox_acme"
SECONDARY_SANDBOX_ID: Final[str] = "sandbox_northwind"
DEFAULT_SANDBOX_DB_PATH: Final[Path] = Path("artifacts/sandbox/toolselect_sandbox.sqlite3")

_SCHEMA_DDL_V1: Final[str] = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sandboxes (
    sandbox_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS actors (
    actor_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    role TEXT NOT NULL,
    display_name TEXT NOT NULL,
    permissions_json TEXT NOT NULL DEFAULT '[]',
    is_active INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    tier TEXT NOT NULL DEFAULT 'standard',
    PRIMARY KEY (sandbox_id, customer_id),
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);

-- Commerce
CREATE TABLE IF NOT EXISTS warehouses (
    warehouse_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, warehouse_id),
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);

CREATE TABLE IF NOT EXISTS products (
    sku TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    name TEXT NOT NULL,
    unit_price REAL NOT NULL CHECK (unit_price >= 0),
    currency TEXT NOT NULL DEFAULT 'USD',
    PRIMARY KEY (sandbox_id, sku),
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);

CREATE TABLE IF NOT EXISTS inventory (
    sandbox_id TEXT NOT NULL,
    sku TEXT NOT NULL,
    warehouse_id TEXT NOT NULL,
    on_hand INTEGER NOT NULL CHECK (on_hand >= 0),
    reserved INTEGER NOT NULL CHECK (reserved >= 0),
    restock_status TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, sku, warehouse_id),
    FOREIGN KEY (sandbox_id, sku) REFERENCES products(sandbox_id, sku),
    FOREIGN KEY (sandbox_id, warehouse_id) REFERENCES warehouses(sandbox_id, warehouse_id)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    customer_email TEXT NOT NULL,
    status TEXT NOT NULL,
    total_amount REAL NOT NULL CHECK (total_amount >= 0),
    currency TEXT NOT NULL DEFAULT 'USD',
    carrier TEXT,
    tracking_number TEXT,
    estimated_delivery TEXT,
    cancel_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, order_id),
    FOREIGN KEY (sandbox_id, customer_id) REFERENCES customers(sandbox_id, customer_id)
);
CREATE INDEX IF NOT EXISTS idx_orders_sandbox_status ON orders(sandbox_id, status);
CREATE INDEX IF NOT EXISTS idx_orders_sandbox_customer ON orders(sandbox_id, customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_sandbox_created ON orders(sandbox_id, created_at);

CREATE TABLE IF NOT EXISTS order_tracking_events (
    event_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    event_time TEXT NOT NULL,
    location TEXT NOT NULL,
    description TEXT NOT NULL,
    FOREIGN KEY (sandbox_id, order_id) REFERENCES orders(sandbox_id, order_id)
);
CREATE INDEX IF NOT EXISTS idx_tracking_order ON order_tracking_events(sandbox_id, order_id);

CREATE TABLE IF NOT EXISTS refunds (
    refund_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount > 0),
    currency TEXT NOT NULL,
    reason TEXT NOT NULL,
    notes TEXT,
    status TEXT NOT NULL,
    requested_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (sandbox_id, order_id) REFERENCES orders(sandbox_id, order_id)
);
CREATE INDEX IF NOT EXISTS idx_refunds_order ON refunds(sandbox_id, order_id);

-- Finance
CREATE TABLE IF NOT EXISTS invoices (
    invoice_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    status TEXT NOT NULL,
    currency TEXT NOT NULL,
    subtotal REAL NOT NULL CHECK (subtotal >= 0),
    tax_amount REAL NOT NULL CHECK (tax_amount >= 0),
    total_amount REAL NOT NULL CHECK (total_amount >= 0),
    due_date TEXT NOT NULL,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, invoice_id),
    FOREIGN KEY (sandbox_id, customer_id) REFERENCES customers(sandbox_id, customer_id)
);
CREATE INDEX IF NOT EXISTS idx_invoices_sandbox_status ON invoices(sandbox_id, status);
CREATE INDEX IF NOT EXISTS idx_invoices_sandbox_customer ON invoices(sandbox_id, customer_id);
CREATE INDEX IF NOT EXISTS idx_invoices_sandbox_due ON invoices(sandbox_id, due_date);

CREATE TABLE IF NOT EXISTS invoice_line_items (
    line_item_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    invoice_id TEXT NOT NULL,
    description TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price REAL NOT NULL CHECK (unit_price > 0),
    line_total REAL NOT NULL CHECK (line_total > 0),
    FOREIGN KEY (sandbox_id, invoice_id) REFERENCES invoices(sandbox_id, invoice_id)
);
CREATE INDEX IF NOT EXISTS idx_invoice_items_inv ON invoice_line_items(sandbox_id, invoice_id);

CREATE TABLE IF NOT EXISTS payments (
    payment_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    invoice_id TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount > 0),
    currency TEXT NOT NULL,
    status TEXT NOT NULL,
    method TEXT NOT NULL,
    failure_reason TEXT,
    settled_at TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, payment_id),
    FOREIGN KEY (sandbox_id, invoice_id) REFERENCES invoices(sandbox_id, invoice_id)
);
CREATE INDEX IF NOT EXISTS idx_payments_invoice ON payments(sandbox_id, invoice_id);

CREATE TABLE IF NOT EXISTS billing_disputes (
    dispute_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    reference_id TEXT NOT NULL,
    reference_type TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    disputed_amount REAL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    opened_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);
CREATE INDEX IF NOT EXISTS idx_disputes_ref ON billing_disputes(sandbox_id, reference_id);

-- Communication
CREATE TABLE IF NOT EXISTS message_threads (
    thread_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    channel_type TEXT NOT NULL,
    subject TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, thread_id),
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    thread_id TEXT,
    channel_type TEXT NOT NULL,
    sender TEXT NOT NULL,
    recipients_json TEXT NOT NULL,
    cc_json TEXT NOT NULL DEFAULT '[]',
    subject TEXT,
    body TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'normal',
    direction TEXT NOT NULL,
    sent_at TEXT NOT NULL,
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);
CREATE INDEX IF NOT EXISTS idx_messages_sandbox_channel ON messages(sandbox_id, channel_type);
CREATE INDEX IF NOT EXISTS idx_messages_sandbox_sent ON messages(sandbox_id, sent_at);

CREATE TABLE IF NOT EXISTS email_drafts (
    draft_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    to_json TEXT NOT NULL,
    cc_json TEXT NOT NULL DEFAULT '[]',
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    reply_to_thread_id TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);

CREATE TABLE IF NOT EXISTS scheduled_notifications (
    notification_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    recipient TEXT NOT NULL,
    channel TEXT NOT NULL,
    message TEXT NOT NULL,
    send_at TEXT NOT NULL,
    status TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);
CREATE INDEX IF NOT EXISTS idx_sched_notif_sandbox ON scheduled_notifications(sandbox_id, send_at);

-- Documents
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    category TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    author TEXT NOT NULL,
    is_archived INTEGER NOT NULL DEFAULT 0,
    archive_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, document_id),
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);
CREATE INDEX IF NOT EXISTS idx_documents_sandbox_cat ON documents(sandbox_id, category);
CREATE INDEX IF NOT EXISTS idx_documents_sandbox_arch ON documents(sandbox_id, is_archived);

-- Projects
CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    active_sprint_id TEXT,
    PRIMARY KEY (sandbox_id, project_id),
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);

CREATE TABLE IF NOT EXISTS sprints (
    sprint_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    name TEXT NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    status TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, sprint_id),
    FOREIGN KEY (sandbox_id, project_id) REFERENCES projects(sandbox_id, project_id)
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    sprint_id TEXT,
    title TEXT NOT NULL,
    description TEXT,
    assignee_id TEXT,
    status TEXT NOT NULL,
    priority TEXT NOT NULL,
    due_date TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, task_id),
    FOREIGN KEY (sandbox_id, project_id) REFERENCES projects(sandbox_id, project_id)
);
CREATE INDEX IF NOT EXISTS idx_tasks_sandbox_proj ON tasks(sandbox_id, project_id);
CREATE INDEX IF NOT EXISTS idx_tasks_sandbox_status ON tasks(sandbox_id, status);
CREATE INDEX IF NOT EXISTS idx_tasks_sandbox_assignee ON tasks(sandbox_id, assignee_id);

CREATE TABLE IF NOT EXISTS task_events (
    event_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    old_value TEXT,
    new_value TEXT,
    comment TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (sandbox_id, task_id) REFERENCES tasks(sandbox_id, task_id)
);

-- Support
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    category TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    escalated_tier TEXT,
    resolution_summary TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, ticket_id),
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);
CREATE INDEX IF NOT EXISTS idx_tickets_sandbox_status ON tickets(sandbox_id, status);
CREATE INDEX IF NOT EXISTS idx_tickets_sandbox_customer ON tickets(sandbox_id, customer_id);

CREATE TABLE IF NOT EXISTS ticket_notes (
    note_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    author_id TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (sandbox_id, ticket_id) REFERENCES tickets(sandbox_id, ticket_id)
);

CREATE TABLE IF NOT EXISTS ticket_escalations (
    escalation_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    target_tier TEXT NOT NULL,
    reason TEXT NOT NULL,
    escalated_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (sandbox_id, ticket_id) REFERENCES tickets(sandbox_id, ticket_id)
);

-- Operational Execution Tables
CREATE TABLE IF NOT EXISTS confirmation_requests (
    confirmation_id TEXT PRIMARY KEY,
    sandbox_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    tool_id TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    catalog_version TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    binding_digest TEXT NOT NULL,
    status TEXT NOT NULL,
    summary TEXT NOT NULL,
    redacted_arguments_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    consumed_at TEXT,
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);
CREATE INDEX IF NOT EXISTS idx_conf_sandbox_status ON confirmation_requests(sandbox_id, status);

CREATE TABLE IF NOT EXISTS idempotency_records (
    sandbox_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    tool_id TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    result_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (sandbox_id, idempotency_key),
    FOREIGN KEY (sandbox_id) REFERENCES sandboxes(sandbox_id)
);

CREATE TABLE IF NOT EXISTS execution_audit_log (
    audit_id TEXT PRIMARY KEY,
    correlation_id TEXT NOT NULL,
    sandbox_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    tool_id TEXT,
    dry_run INTEGER NOT NULL,
    idempotency_key TEXT,
    idempotent_replay INTEGER NOT NULL,
    redacted_arguments_json TEXT NOT NULL,
    payload_hash TEXT,
    permission_decision TEXT NOT NULL,
    confirmation_status TEXT NOT NULL,
    execution_status TEXT NOT NULL,
    error_code TEXT,
    affected_count INTEGER NOT NULL,
    affected_entities_json TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_sandbox_created ON execution_audit_log(sandbox_id, created_at);
CREATE INDEX IF NOT EXISTS idx_audit_actor ON execution_audit_log(actor_id);
CREATE INDEX IF NOT EXISTS idx_audit_tool ON execution_audit_log(tool_id);
"""


class SandboxDatabase:
    """Thread-safe SQLite sandbox database abstraction with explicit transactions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(db_path),
            isolation_level=None,  # explicit transaction control
            check_same_thread=False,
            timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()

    def _configure_connection(self) -> None:
        self._conn.execute("PRAGMA foreign_keys = ON")
        if str(self.db_path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA busy_timeout = 5000")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SandboxDatabase:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire an atomic write transaction (BEGIN IMMEDIATE) with rollback on error."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def schema_version(self) -> int:
        with self.read() as conn:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
            ).fetchone()
            if row is None:
                return 0
            ver = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            return int(ver["v"] or 0)

    def migrate(self) -> int:
        """Apply idempotent versioned schema migrations."""
        current = self.schema_version()
        if current < 1:
            with self.transaction() as conn:
                conn.executescript(_SCHEMA_DDL_V1)
                # executescript implicitly commits in sqlite3; re-open for migration record
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT OR IGNORE INTO schema_migrations (version, applied_at, description)
                    VALUES (?, ?, ?)
                    """,
                    (1, format_utc(utc_now()), "Initial Phase 12 6-domain sandbox schema"),
                )
        return self.schema_version()

    def seed(self, *, force: bool = False) -> dict[str, int]:
        """Populate deterministic synthetic data across two isolated tenant sandboxes."""
        self.migrate()
        with self.transaction() as conn:
            existing = conn.execute("SELECT COUNT(*) AS c FROM sandboxes").fetchone()["c"]
            if existing > 0 and not force:
                return self._table_counts_in_conn(conn)
            _insert_seed_data(conn)
            return self._table_counts_in_conn(conn)

    def reset(self, *, confirm_reset: bool = False, reseed: bool = True) -> dict[str, int]:
        """Drop and recreate all sandbox tables. Requires explicit ``confirm_reset=True``."""
        if not confirm_reset:
            raise ValueError("Destructive sandbox reset requires explicit confirm_reset=True.")
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = OFF")
            try:
                rows = self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
                for row in rows:
                    tbl = row["name"]
                    self._conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')
            finally:
                self._conn.execute("PRAGMA foreign_keys = ON")
        self.migrate()
        if reseed:
            return self.seed(force=True)
        return self.table_counts()

    def _table_counts_in_conn(self, conn: sqlite3.Connection) -> dict[str, int]:
        tables = [
            "sandboxes",
            "actors",
            "customers",
            "warehouses",
            "products",
            "inventory",
            "orders",
            "order_tracking_events",
            "refunds",
            "invoices",
            "invoice_line_items",
            "payments",
            "billing_disputes",
            "message_threads",
            "messages",
            "email_drafts",
            "scheduled_notifications",
            "documents",
            "projects",
            "sprints",
            "tasks",
            "task_events",
            "tickets",
            "ticket_notes",
            "ticket_escalations",
            "confirmation_requests",
            "idempotency_records",
            "execution_audit_log",
        ]
        counts: dict[str, int] = {}
        for tbl in tables:
            counts[tbl] = int(conn.execute(f'SELECT COUNT(*) AS c FROM "{tbl}"').fetchone()["c"])
        return counts

    def table_counts(self) -> dict[str, int]:
        with self.read() as conn:
            return self._table_counts_in_conn(conn)


def _insert_seed_data(conn: sqlite3.Connection) -> None:
    """Insert deterministic synthetic enterprise entities for two isolated sandboxes."""
    ts = "2026-12-20T10:00:00Z"

    conn.executemany(
        "INSERT OR IGNORE INTO sandboxes (sandbox_id, display_name, created_at) VALUES (?, ?, ?)",
        [
            (DEFAULT_SANDBOX_ID, "Acme Corp (Synthetic Primary)", ts),
            (SECONDARY_SANDBOX_ID, "Northwind LLC (Synthetic Secondary)", ts),
        ],
    )

    actors = [
        ("admin_01", DEFAULT_SANDBOX_ID, "admin", "System Admin (Acme)", "[]", 1),
        ("ops_01", DEFAULT_SANDBOX_ID, "operator", "Ops Lead (Acme)", "[]", 1),
        ("fin_01", DEFAULT_SANDBOX_ID, "finance_analyst", "Finance Analyst", "[]", 1),
        ("com_01", DEFAULT_SANDBOX_ID, "commerce_agent", "Commerce Agent", "[]", 1),
        ("sup_01", DEFAULT_SANDBOX_ID, "support_agent", "Support Agent", "[]", 1),
        ("pm_01", DEFAULT_SANDBOX_ID, "project_manager", "Project Manager", "[]", 1),
        ("viewer_01", DEFAULT_SANDBOX_ID, "viewer", "Read-Only Viewer", "[]", 1),
        ("inactive_01", DEFAULT_SANDBOX_ID, "admin", "Deactivated Admin", "[]", 0),
        ("nw_admin_01", SECONDARY_SANDBOX_ID, "admin", "Northwind Admin", "[]", 1),
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO actors
            (actor_id, sandbox_id, role, display_name, permissions_json, is_active)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        actors,
    )

    customers = [
        ("cust_101", DEFAULT_SANDBOX_ID, "Acme Corp", "billing@acme.example", "enterprise"),
        ("cust_104", DEFAULT_SANDBOX_ID, "Maria Shop", "maria@example.com", "growth"),
        ("cust_204", DEFAULT_SANDBOX_ID, "Globex Inc", "ap@globex.example", "enterprise"),
        ("cust_302", DEFAULT_SANDBOX_ID, "Initech LLC", "ops@initech.example", "standard"),
        ("cust_309", DEFAULT_SANDBOX_ID, "Umbrella Ltd", "finance@umbrella.example", "growth"),
        (
            "cust_901",
            SECONDARY_SANDBOX_ID,
            "Northwind Retail",
            "nw@northwind.example",
            "enterprise",
        ),
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO customers (customer_id, sandbox_id, name, email, tier)
        VALUES (?, ?, ?, ?, ?)
        """,
        customers,
    )

    # Commerce
    conn.executemany(
        (
            "INSERT OR IGNORE INTO warehouses (warehouse_id, sandbox_id, name, region) "
            "VALUES (?, ?, ?, ?)"
        ),
        [
            ("WH-EAST", DEFAULT_SANDBOX_ID, "East Coast Fulfillment", "us-east"),
            ("WH-WEST", DEFAULT_SANDBOX_ID, "West Coast Fulfillment", "us-west"),
            ("WH-NW", SECONDARY_SANDBOX_ID, "Northwind Hub", "eu-central"),
        ],
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO products (sku, sandbox_id, name, unit_price, currency)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            ("SKU-1042", DEFAULT_SANDBOX_ID, "Ergonomic Mouse", 49.99, "USD"),
            ("SKU-8820", DEFAULT_SANDBOX_ID, "Wireless Keyboard", 89.50, "USD"),
            ("SKU-4410", DEFAULT_SANDBOX_ID, "USB-C Dock", 129.00, "USD"),
            ("SKU-9901", SECONDARY_SANDBOX_ID, "NW Scanner", 199.00, "USD"),
        ],
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO inventory
            (sandbox_id, sku, warehouse_id, on_hand, reserved, restock_status, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (DEFAULT_SANDBOX_ID, "SKU-1042", "WH-EAST", 42, 7, "in_stock", ts),
            (DEFAULT_SANDBOX_ID, "SKU-1042", "WH-WEST", 15, 3, "in_stock", ts),
            (DEFAULT_SANDBOX_ID, "SKU-8820", "WH-EAST", 4, 2, "low_stock", ts),
            (DEFAULT_SANDBOX_ID, "SKU-4410", "WH-WEST", 0, 0, "backordered", ts),
            (SECONDARY_SANDBOX_ID, "SKU-9901", "WH-NW", 12, 1, "in_stock", ts),
        ],
    )
    orders = [
        (
            "ORD-4821",
            DEFAULT_SANDBOX_ID,
            "cust_104",
            "maria@example.com",
            "delivered",
            120.00,
            "USD",
            "UPS",
            "1Z999AA101",
            "2026-12-18",
            None,
            "2026-12-14T09:00:00Z",
            "2026-12-18T14:00:00Z",
        ),
        (
            "ORD-5103",
            DEFAULT_SANDBOX_ID,
            "cust_101",
            "billing@acme.example",
            "pending",
            640.00,
            "USD",
            None,
            None,
            "2026-12-30",
            None,
            "2026-12-20T08:00:00Z",
            "2026-12-20T08:00:00Z",
        ),
        (
            "ORD-3390",
            DEFAULT_SANDBOX_ID,
            "cust_204",
            "ap@globex.example",
            "processing",
            280.00,
            "USD",
            None,
            None,
            "2026-12-29",
            None,
            "2026-12-19T12:00:00Z",
            "2026-12-19T15:00:00Z",
        ),
        (
            "ORD-6120",
            DEFAULT_SANDBOX_ID,
            "cust_302",
            "ops@initech.example",
            "delivered",
            84.50,
            "USD",
            "FedEx",
            "FX882019",
            "2026-12-15",
            None,
            "2026-12-10T11:00:00Z",
            "2026-12-15T16:00:00Z",
        ),
        (
            "ORD-7741",
            DEFAULT_SANDBOX_ID,
            "cust_104",
            "maria@example.com",
            "shipped",
            210.00,
            "USD",
            "DHL",
            "DHL771122",
            "2026-12-28",
            None,
            "2026-12-19T07:00:00Z",
            "2026-12-20T06:00:00Z",
        ),
        (
            "ORD-9901",
            SECONDARY_SANDBOX_ID,
            "cust_901",
            "nw@northwind.example",
            "pending",
            398.00,
            "USD",
            None,
            None,
            "2026-12-31",
            None,
            "2026-12-20T09:00:00Z",
            "2026-12-20T09:00:00Z",
        ),
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO orders (
            order_id, sandbox_id, customer_id, customer_email, status, total_amount, currency,
            carrier, tracking_number, estimated_delivery, cancel_reason, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        orders,
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO order_tracking_events
            (event_id, sandbox_id, order_id, event_time, location, description)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "evt_1",
                DEFAULT_SANDBOX_ID,
                "ORD-4821",
                "2026-12-15T10:00:00Z",
                "Newark, NJ",
                "Picked up by carrier",
            ),
            (
                "evt_2",
                DEFAULT_SANDBOX_ID,
                "ORD-4821",
                "2026-12-18T14:00:00Z",
                "Austin, TX",
                "Delivered to front desk",
            ),
            (
                "evt_3",
                DEFAULT_SANDBOX_ID,
                "ORD-7741",
                "2026-12-20T06:00:00Z",
                "Memphis, TN",
                "In transit at hub",
            ),
        ],
    )

    # Finance
    invoices = [
        (
            "INV-2026-014",
            DEFAULT_SANDBOX_ID,
            "cust_101",
            "overdue",
            "USD",
            1200.00,
            0.0,
            1200.00,
            "2026-11-30",
            "Annual platform renewal",
            "2026-10-31T10:00:00Z",
            ts,
        ),
        (
            "INV-2026-055",
            DEFAULT_SANDBOX_ID,
            "cust_204",
            "paid",
            "USD",
            850.00,
            0.0,
            850.00,
            "2026-12-10",
            "Q4 consulting retainer",
            "2026-11-10T10:00:00Z",
            ts,
        ),
        (
            "INV-2026-092",
            DEFAULT_SANDBOX_ID,
            "cust_302",
            "issued",
            "EUR",
            450.00,
            0.0,
            450.00,
            "2027-01-15",
            "EU onboarding package",
            "2026-12-15T10:00:00Z",
            ts,
        ),
        (
            "INV-2026-102",
            DEFAULT_SANDBOX_ID,
            "cust_101",
            "draft",
            "USD",
            2400.00,
            0.0,
            2400.00,
            "2027-01-31",
            "Enterprise seats expansion",
            "2026-12-18T10:00:00Z",
            ts,
        ),
        (
            "INV-2026-901",
            SECONDARY_SANDBOX_ID,
            "cust_901",
            "overdue",
            "USD",
            990.00,
            0.0,
            990.00,
            "2026-11-25",
            "Northwind subscription",
            "2026-10-25T10:00:00Z",
            ts,
        ),
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO invoices (
            invoice_id, sandbox_id, customer_id, status, currency, subtotal, tax_amount,
            total_amount, due_date, notes, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        invoices,
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO invoice_line_items
            (line_item_id, sandbox_id, invoice_id, description, quantity, unit_price, line_total)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "li_1",
                DEFAULT_SANDBOX_ID,
                "INV-2026-014",
                "Annual Platform License",
                1,
                1200.0,
                1200.0,
            ),
            ("li_2", DEFAULT_SANDBOX_ID, "INV-2026-055", "Consulting Hours", 5, 170.0, 850.0),
            ("li_3", DEFAULT_SANDBOX_ID, "INV-2026-092", "EU Onboarding", 1, 450.0, 450.0),
            ("li_4", DEFAULT_SANDBOX_ID, "INV-2026-102", "Enterprise Seat Pack", 2, 1200.0, 2400.0),
            ("li_5", SECONDARY_SANDBOX_ID, "INV-2026-901", "NW License", 1, 990.0, 990.0),
        ],
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO payments (
            payment_id, sandbox_id, invoice_id, amount, currency, status,
            method, failure_reason, settled_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "PAY-3019",
                DEFAULT_SANDBOX_ID,
                "INV-2026-055",
                850.00,
                "USD",
                "settled",
                "ach",
                None,
                "2026-12-09T11:30:00Z",
                "2026-12-08T09:00:00Z",
            ),
            (
                "PAY-5501",
                DEFAULT_SANDBOX_ID,
                "INV-2026-014",
                1200.00,
                "USD",
                "failed",
                "card",
                "insufficient_funds",
                None,
                "2026-12-01T10:00:00Z",
            ),
            (
                "PAY-8812",
                DEFAULT_SANDBOX_ID,
                "INV-2026-092",
                450.00,
                "EUR",
                "pending",
                "wire",
                None,
                None,
                "2026-12-19T14:00:00Z",
            ),
            (
                "PAY-9901",
                SECONDARY_SANDBOX_ID,
                "INV-2026-901",
                990.00,
                "USD",
                "failed",
                "card",
                "expired_card",
                None,
                "2026-11-26T10:00:00Z",
            ),
        ],
    )

    # Communication
    conn.executemany(
        """
        INSERT OR IGNORE INTO message_threads
            (thread_id, sandbox_id, channel_type, subject, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                "THR-101",
                DEFAULT_SANDBOX_ID,
                "email",
                "Q4 invoice follow-up",
                "2026-12-12T10:00:00Z",
            ),
            (
                "THR-102",
                DEFAULT_SANDBOX_ID,
                "internal",
                "#support-ops outage",
                "2026-12-16T08:00:00Z",
            ),
        ],
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO messages (
            message_id, sandbox_id, thread_id, channel_type, sender, recipients_json,
            cc_json, subject, body, priority, direction, sent_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "msg_1",
                DEFAULT_SANDBOX_ID,
                "THR-101",
                "email",
                "alice@example.com",
                json.dumps(["billing@acme.example"]),
                "[]",
                "Q4 invoice follow-up",
                "Could you confirm the due date for invoice INV-2026-014?",
                "normal",
                "inbound",
                "2026-12-12T10:05:00Z",
            ),
            (
                "msg_2",
                DEFAULT_SANDBOX_ID,
                "THR-102",
                "internal",
                "ops_01",
                json.dumps(["#support-ops"]),
                "[]",
                None,
                (
                    "Checkout latency outage mitigated in EU-west; "
                    "monitoring contract renewal webhook."
                ),
                "high",
                "internal",
                "2026-12-16T08:10:00Z",
            ),
        ],
    )

    # Documents
    docs = [
        (
            "DOC-104",
            DEFAULT_SANDBOX_ID,
            "Onboarding Guide v1",
            (
                "Legacy onboarding checklist superseded by the 2026 edition. "
                "Follow setup steps 1 to 4."
            ),
            "sop",
            json.dumps(["onboarding", "legacy"]),
            "docs_admin",
            0,
            None,
            "2025-05-01T10:00:00Z",
            "2025-05-01T10:00:00Z",
        ),
        (
            "DOC-108",
            DEFAULT_SANDBOX_ID,
            "Refund Approval SOP",
            "Refunds above $500 require manager confirmation. "
            "Damaged items qualify for full refunds. "
            "Always verify order status before submitting. Log all exceptions in the audit trail.",
            "sop",
            json.dumps(["refund", "billing", "policy"]),
            "fin_01",
            0,
            None,
            "2026-06-10T10:00:00Z",
            "2026-06-10T10:00:00Z",
        ),
        (
            "DOC-204",
            DEFAULT_SANDBOX_ID,
            "Incident Escalation Runbook",
            "Check health dashboard first. If error rate exceeds 5%, escalate to tier_3. "
            "Security incidents must page the security queue immediately. Record postmortem notes.",
            "runbook",
            json.dumps(["security", "incidents", "escalation"]),
            "ops_01",
            0,
            None,
            "2026-08-20T10:00:00Z",
            "2026-08-20T10:00:00Z",
        ),
        (
            "DOC-229",
            DEFAULT_SANDBOX_ID,
            "Deprecated Cancellation Policy",
            "Old cancellation guidelines replaced by the 2026 commerce policy.",
            "policy",
            json.dumps(["cancellation", "policy"]),
            "com_01",
            0,
            None,
            "2024-03-11T10:00:00Z",
            "2024-03-11T10:00:00Z",
        ),
        (
            "DOC-312",
            DEFAULT_SANDBOX_ID,
            "2026 Refund Policy",
            "Customers may request refunds within 30 days of delivery. "
            "Partial refunds require explicit amounts. "
            "Unshipped orders must be cancelled prior to carrier pickup. "
            "Disputed charges route to finance.",
            "policy",
            json.dumps(["refund", "policy", "2026"]),
            "fin_01",
            0,
            None,
            "2026-01-15T10:00:00Z",
            "2026-01-15T10:00:00Z",
        ),
        (
            "DOC-901",
            SECONDARY_SANDBOX_ID,
            "Northwind Secret SOP",
            "Tenant-isolated Northwind internal procedure.",
            "sop",
            json.dumps(["northwind", "internal"]),
            "nw_admin_01",
            0,
            None,
            "2026-09-01T10:00:00Z",
            "2026-09-01T10:00:00Z",
        ),
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO documents (
            document_id, sandbox_id, title, body, category, tags_json, author,
            is_archived, archive_reason, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        docs,
    )

    # Projects
    conn.executemany(
        """
        INSERT OR IGNORE INTO projects (project_id, sandbox_id, name, description, active_sprint_id)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                "billing-v2",
                DEFAULT_SANDBOX_ID,
                "Billing v2",
                "Modern invoicing workflow",
                "SPR-2026-12",
            ),
            ("platform", DEFAULT_SANDBOX_ID, "Platform Core", "Inference & infra", "SPR-2026-12"),
            ("nw-core", SECONDARY_SANDBOX_ID, "Northwind Core", "NW project", "SPR-NW-01"),
        ],
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO sprints
            (sprint_id, sandbox_id, project_id, name, start_date, end_date, status)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "SPR-2026-12",
                DEFAULT_SANDBOX_ID,
                "platform",
                "December Sprint",
                "2026-12-01",
                "2026-12-31",
                "active",
            ),
            (
                "SPR-NW-01",
                SECONDARY_SANDBOX_ID,
                "nw-core",
                "NW Sprint 1",
                "2026-12-01",
                "2026-12-31",
                "active",
            ),
        ],
    )
    tasks = [
        (
            "TSK-204",
            DEFAULT_SANDBOX_ID,
            "billing-v2",
            "SPR-2026-12",
            "Implement invoice PDF export",
            "Generate deterministic PDF layout.",
            "user_14",
            "in_progress",
            "high",
            "2027-01-05",
            ts,
            ts,
        ),
        (
            "TSK-318",
            DEFAULT_SANDBOX_ID,
            "billing-v2",
            "SPR-2026-12",
            "Webhook retry hardening",
            "Waiting on API credentials.",
            "user_07",
            "blocked",
            "urgent",
            "2026-12-28",
            ts,
            ts,
        ),
        (
            "TSK-405",
            DEFAULT_SANDBOX_ID,
            "platform",
            "SPR-2026-12",
            "Benchmark CPU thread counts",
            "Profile ONNX inference latency.",
            "user_09",
            "done",
            "medium",
            "2026-12-22",
            ts,
            ts,
        ),
        (
            "TSK-901",
            SECONDARY_SANDBOX_ID,
            "nw-core",
            "SPR-NW-01",
            "Northwind private task",
            "Isolated task.",
            "nw_admin_01",
            "todo",
            "low",
            "2027-01-10",
            ts,
            ts,
        ),
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO tasks (
            task_id, sandbox_id, project_id, sprint_id, title, description,
            assignee_id, status, priority, due_date, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        tasks,
    )

    # Support
    tickets = [
        (
            "TKT-4091",
            DEFAULT_SANDBOX_ID,
            "cust_101",
            "Checkout timeout on EU-west",
            "Enterprise checkout times out intermittently under load.",
            "technical",
            "high",
            "open",
            None,
            None,
            "2026-12-19T10:00:00Z",
            ts,
        ),
        (
            "TKT-5508",
            DEFAULT_SANDBOX_ID,
            "cust_302",
            "Missing PDF receipt",
            "Billing receipt missing for December payment.",
            "billing",
            "medium",
            "pending",
            None,
            None,
            "2026-12-18T12:00:00Z",
            ts,
        ),
        (
            "TKT-5510",
            DEFAULT_SANDBOX_ID,
            "cust_104",
            "Refund inquiry",
            "Customer asking about damaged mug refund.",
            "order",
            "medium",
            "open",
            None,
            None,
            "2026-12-17T14:00:00Z",
            ts,
        ),
        (
            "TKT-3302",
            DEFAULT_SANDBOX_ID,
            "cust_204",
            "Duplicate login prompt",
            "Resolved after clearing session cache.",
            "account",
            "low",
            "resolved",
            None,
            "Cleared stale SSO session.",
            "2026-12-10T09:00:00Z",
            "2026-12-11T16:00:00Z",
        ),
        (
            "TKT-7820",
            DEFAULT_SANDBOX_ID,
            "cust_101",
            "Suspected unauthorized login",
            "Unrecognized IP attempted admin login.",
            "account",
            "urgent",
            "open",
            None,
            None,
            "2026-12-20T09:30:00Z",
            ts,
        ),
        (
            "TKT-9001",
            SECONDARY_SANDBOX_ID,
            "cust_901",
            "Northwind private ticket",
            "Tenant-isolated ticket.",
            "technical",
            "high",
            "open",
            None,
            None,
            "2026-12-20T09:00:00Z",
            ts,
        ),
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO tickets (
            ticket_id, sandbox_id, customer_id, subject, description, category,
            priority, status, escalated_tier, resolution_summary, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        tickets,
    )


def initialize_sandbox(
    db_path: str | Path = DEFAULT_SANDBOX_DB_PATH,
    *,
    seed: bool = True,
    reset: bool = False,
    confirm_reset: bool = False,
) -> tuple[SandboxDatabase, dict[str, int]]:
    """Open, migrate, optionally reset, and seed a sandbox database."""
    db = SandboxDatabase(db_path)
    if reset:
        counts = db.reset(confirm_reset=confirm_reset, reseed=seed)
    else:
        db.migrate()
        counts = db.seed(force=False) if seed else db.table_counts()
    return db, counts


def check_db_integrity(db: SandboxDatabase) -> dict[str, Any]:
    """Run SQLite structural and foreign-key integrity checks."""
    with db.read() as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchall()
        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
    return {
        "schema_version": db.schema_version(),
        "integrity_check": [str(row[0]) for row in integrity],
        "integrity_ok": len(integrity) == 1 and str(integrity[0][0]) == "ok",
        "foreign_key_errors": [dict(row) for row in fk_errors],
        "foreign_keys_ok": len(fk_errors) == 0,
    }


def list_sandbox_entities(
    db: SandboxDatabase,
    entity_type: str,
    *,
    sandbox_id: str = DEFAULT_SANDBOX_ID,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Inspect seeded or mutated entities in a sandbox tenant safely."""
    allowed_tables: dict[str, str] = {
        "sandboxes": "SELECT sandbox_id, display_name, created_at FROM sandboxes LIMIT ?",
        "actors": (
            "SELECT actor_id, sandbox_id, role, display_name, is_active "
            "FROM actors WHERE sandbox_id = ? LIMIT ?"
        ),
        "customers": (
            "SELECT customer_id, name, email, tier FROM customers WHERE sandbox_id = ? LIMIT ?"
        ),
        "orders": (
            "SELECT order_id, customer_id, status, total_amount, currency, created_at "
            "FROM orders WHERE sandbox_id = ? LIMIT ?"
        ),
        "inventory": (
            "SELECT sku, warehouse_id, on_hand, reserved, restock_status "
            "FROM inventory WHERE sandbox_id = ? LIMIT ?"
        ),
        "refunds": (
            "SELECT refund_id, order_id, amount, currency, reason, status, created_at "
            "FROM refunds WHERE sandbox_id = ? LIMIT ?"
        ),
        "invoices": (
            "SELECT invoice_id, customer_id, status, currency, total_amount, due_date "
            "FROM invoices WHERE sandbox_id = ? LIMIT ?"
        ),
        "payments": (
            "SELECT payment_id, invoice_id, amount, currency, status, method "
            "FROM payments WHERE sandbox_id = ? LIMIT ?"
        ),
        "disputes": (
            "SELECT dispute_id, reference_id, reason_code, disputed_amount, status "
            "FROM billing_disputes WHERE sandbox_id = ? LIMIT ?"
        ),
        "messages": (
            "SELECT message_id, channel_type, sender, subject, priority, sent_at "
            "FROM messages WHERE sandbox_id = ? LIMIT ?"
        ),
        "drafts": (
            "SELECT draft_id, to_json, subject, created_by, created_at "
            "FROM email_drafts WHERE sandbox_id = ? LIMIT ?"
        ),
        "notifications": (
            "SELECT notification_id, recipient, channel, send_at, status "
            "FROM scheduled_notifications WHERE sandbox_id = ? LIMIT ?"
        ),
        "documents": (
            "SELECT document_id, title, category, is_archived, updated_at "
            "FROM documents WHERE sandbox_id = ? LIMIT ?"
        ),
        "projects": (
            "SELECT project_id, name, active_sprint_id FROM projects WHERE sandbox_id = ? LIMIT ?"
        ),
        "tasks": (
            "SELECT task_id, project_id, title, assignee_id, status, priority, due_date "
            "FROM tasks WHERE sandbox_id = ? LIMIT ?"
        ),
        "tickets": (
            "SELECT ticket_id, customer_id, subject, category, priority, status, escalated_tier "
            "FROM tickets WHERE sandbox_id = ? LIMIT ?"
        ),
    }
    if entity_type not in allowed_tables:
        raise ValueError(
            f"Unsupported entity_type {entity_type!r}. Choose from: {sorted(allowed_tables)}"
        )
    sql = allowed_tables[entity_type]
    params: tuple[Any, ...] = (limit,) if entity_type == "sandboxes" else (sandbox_id, limit)
    with db.read() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def role_catalog_summary() -> dict[str, list[str]]:
    """Return sorted permissions per synthetic RBAC role."""
    return {role: sorted(perms) for role, perms in sorted(ROLE_PERMISSIONS.items())}
