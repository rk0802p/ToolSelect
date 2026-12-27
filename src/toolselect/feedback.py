"""SQLite-backed reviewed feedback workflow & candidate dataset export (Phase 17).

Safety and ML-integrity invariants:
- Operational feedback is stored in a dedicated SQLite DB (separate from sandbox business
  tables and separate from frozen ``dataset-v1.3-draft``).
- User-submitted and synthetic/automated feedback are never marked human-verified.
- Duplicate submissions are detected via SHA-256 fingerprints.
- Candidate exports contain ONLY ``accepted_correction`` records, perform conflict and
  duplicate checks, and refuse to write into frozen dataset paths.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from toolselect.observability import redact_text

FEEDBACK_TYPES: Final[frozenset[str]] = frozenset(
    {
        "correct_tool_selection",
        "incorrect_tool_selection",
        "unnecessary_abstention",
        "incorrect_clarification",
        "argument_extraction_error",
        "unexpected_execution_behavior",
    }
)

REVIEW_STATES: Final[frozenset[str]] = frozenset(
    {
        "submitted",
        "under_review",
        "accepted_correction",
        "rejected",
        "unresolved",
    }
)

SOURCE_KINDS: Final[frozenset[str]] = frozenset(
    {
        "user_submitted",
        "synthetic_demo",
        "automated_test",
    }
)

ALLOWED_REVIEW_TRANSITIONS: Final[dict[str, frozenset[str]]] = {
    "submitted": frozenset({"under_review", "accepted_correction", "rejected", "unresolved"}),
    "under_review": frozenset({"accepted_correction", "rejected", "unresolved"}),
    "unresolved": frozenset({"under_review", "accepted_correction", "rejected"}),
    "accepted_correction": frozenset({"under_review"}),
    "rejected": frozenset({"under_review"}),
}

_PROTECTED_DATASET_TOKENS: Final[tuple[str, ...]] = (
    "dataset-v1.3-draft",
    "data/processed/v1_3",
    "pilot_test",
    "challenge",
)


class FeedbackError(ValueError):
    """Raised on invalid feedback payloads, duplicate submissions, or illegal transitions."""


class OpsDatabase:
    """Thread-safe SQLite database for Phase 17 feedback and model registry metadata."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self.migrate()

    @contextmanager
    def transaction(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def migrate(self) -> None:
        with self.transaction() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback_records (
                    feedback_id TEXT PRIMARY KEY,
                    sandbox_id TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    correlation_id TEXT,
                    feedback_type TEXT NOT NULL,
                    source_kind TEXT NOT NULL DEFAULT 'user_submitted',
                    request_excerpt_redacted TEXT NOT NULL,
                    request_fingerprint TEXT NOT NULL,
                    predicted_tool_id TEXT,
                    expected_tool_id TEXT,
                    notes_redacted TEXT,
                    model_version TEXT,
                    policy_version TEXT,
                    catalog_version TEXT,
                    review_state TEXT NOT NULL DEFAULT 'submitted',
                    reviewer_id TEXT,
                    review_notes_redacted TEXT,
                    is_human_verified INTEGER NOT NULL DEFAULT 0,
                    dedup_hash TEXT NOT NULL UNIQUE,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_feedback_sandbox_state
                    ON feedback_records (sandbox_id, review_state, created_at_utc DESC);

                CREATE INDEX IF NOT EXISTS idx_feedback_fingerprint
                    ON feedback_records (request_fingerprint);

                CREATE TABLE IF NOT EXISTS feedback_review_events (
                    event_id TEXT PRIMARY KEY,
                    feedback_id TEXT NOT NULL REFERENCES feedback_records(feedback_id),
                    from_state TEXT NOT NULL,
                    to_state TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    notes_redacted TEXT,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_bundles (
                    bundle_id TEXT PRIMARY KEY,
                    model_version TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    model_kind TEXT NOT NULL,
                    calibrator_method TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    catalog_version TEXT NOT NULL,
                    catalog_hash TEXT NOT NULL,
                    policy_artifact_path TEXT NOT NULL,
                    policy_sha256 TEXT NOT NULL,
                    calibrator_artifact_path TEXT NOT NULL,
                    calibrator_sha256 TEXT,
                    base_model_dir TEXT NOT NULL,
                    base_model_hash TEXT NOT NULL,
                    retrieval_index_dir TEXT,
                    extraction_method TEXT NOT NULL,
                    runtime_name TEXT NOT NULL,
                    ood_signal TEXT NOT NULL,
                    ood_mode TEXT NOT NULL,
                    requires_embeddings INTEGER NOT NULL DEFAULT 0,
                    evaluation_summary_json TEXT NOT NULL,
                    compatibility_status TEXT NOT NULL DEFAULT 'unverified',
                    compatibility_detail TEXT,
                    lifecycle_state TEXT NOT NULL DEFAULT 'registered',
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_lifecycle_events (
                    event_id TEXT PRIMARY KEY,
                    bundle_id TEXT NOT NULL REFERENCES model_bundles(bundle_id),
                    event_type TEXT NOT NULL,
                    from_state TEXT,
                    to_state TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    reason TEXT,
                    duration_ms REAL,
                    created_at_utc TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _fingerprint_text(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


def _row_to_feedback_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "feedback_id": row["feedback_id"],
        "sandbox_id": row["sandbox_id"],
        "actor_id": row["actor_id"],
        "correlation_id": row["correlation_id"],
        "feedback_type": row["feedback_type"],
        "source_kind": row["source_kind"],
        "request_excerpt_redacted": row["request_excerpt_redacted"],
        "request_fingerprint": row["request_fingerprint"],
        "predicted_tool_id": row["predicted_tool_id"],
        "expected_tool_id": row["expected_tool_id"],
        "notes_redacted": row["notes_redacted"],
        "model_version": row["model_version"],
        "policy_version": row["policy_version"],
        "catalog_version": row["catalog_version"],
        "review_state": row["review_state"],
        "reviewer_id": row["reviewer_id"],
        "review_notes_redacted": row["review_notes_redacted"],
        "is_human_verified": bool(row["is_human_verified"]),
        "created_at_utc": row["created_at_utc"],
        "updated_at_utc": row["updated_at_utc"],
    }


def submit_feedback(
    ops_db: OpsDatabase,
    *,
    sandbox_id: str,
    actor_id: str,
    feedback_type: str,
    request_excerpt: str,
    correlation_id: str | None = None,
    predicted_tool_id: str | None = None,
    expected_tool_id: str | None = None,
    notes: str | None = None,
    model_version: str | None = None,
    policy_version: str | None = None,
    catalog_version: str | None = None,
    source_kind: str = "user_submitted",
) -> dict[str, Any]:
    """Store a privacy-redacted feedback entry with duplicate detection."""
    if feedback_type not in FEEDBACK_TYPES:
        raise FeedbackError(f"Unsupported feedback_type: {feedback_type!r}")
    if source_kind not in SOURCE_KINDS:
        raise FeedbackError(f"Unsupported source_kind: {source_kind!r}")
    excerpt = redact_text(request_excerpt, max_chars=240)
    if not excerpt:
        raise FeedbackError("request_excerpt must be non-empty.")

    req_fp = _fingerprint_text(excerpt)
    dedup_raw = (
        f"{sandbox_id}|{req_fp}|{predicted_tool_id or ''}|{expected_tool_id or ''}|{feedback_type}"
    )
    dedup_hash = hashlib.sha256(dedup_raw.encode("utf-8")).hexdigest()
    feedback_id = f"fb_{uuid.uuid4().hex[:12]}"
    now = datetime.now(UTC).isoformat()
    clean_notes = redact_text(notes, max_chars=400) if notes else None

    try:
        with ops_db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO feedback_records (
                    feedback_id, sandbox_id, actor_id, correlation_id,
                    feedback_type, source_kind, request_excerpt_redacted,
                    request_fingerprint, predicted_tool_id, expected_tool_id,
                    notes_redacted, model_version, policy_version, catalog_version,
                    review_state, is_human_verified, dedup_hash, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'submitted', 0, ?, ?, ?)
                """,
                (
                    feedback_id,
                    sandbox_id,
                    actor_id,
                    correlation_id,
                    feedback_type,
                    source_kind,
                    excerpt,
                    req_fp,
                    predicted_tool_id,
                    expected_tool_id,
                    clean_notes,
                    model_version,
                    policy_version,
                    catalog_version,
                    dedup_hash,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM feedback_records WHERE feedback_id = ?", (feedback_id,)
            ).fetchone()
    except sqlite3.IntegrityError as exc:
        raise FeedbackError("Duplicate feedback record already submitted.") from exc

    return _row_to_feedback_dict(row)


def list_feedback(
    ops_db: OpsDatabase,
    *,
    sandbox_id: str,
    actor_id: str | None = None,
    review_state: str | None = None,
    feedback_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Query feedback records scoped strictly to ``sandbox_id``."""
    clauses = ["sandbox_id = ?"]
    params: list[Any] = [sandbox_id]
    if actor_id:
        clauses.append("actor_id = ?")
        params.append(actor_id)
    if review_state:
        clauses.append("review_state = ?")
        params.append(review_state)
    if feedback_type:
        clauses.append("feedback_type = ?")
        params.append(feedback_type)
    eff_limit = max(1, min(int(limit), 200))
    eff_offset = max(0, int(offset))
    params.extend([eff_limit, eff_offset])
    sql = (
        f"SELECT * FROM feedback_records WHERE {' AND '.join(clauses)} "
        "ORDER BY created_at_utc DESC LIMIT ? OFFSET ?"
    )
    with ops_db.transaction() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_feedback_dict(r) for r in rows]


def transition_feedback_state(
    ops_db: OpsDatabase,
    *,
    feedback_id: str,
    sandbox_id: str,
    to_state: str,
    reviewer_id: str,
    review_notes: str | None = None,
) -> dict[str, Any]:
    """Advance a feedback record through the legal review state machine."""
    if to_state not in REVIEW_STATES:
        raise FeedbackError(f"Unsupported review state: {to_state!r}")
    now = datetime.now(UTC).isoformat()
    clean_notes = redact_text(review_notes, max_chars=400) if review_notes else None

    with ops_db.transaction() as conn:
        row = conn.execute(
            "SELECT * FROM feedback_records WHERE feedback_id = ? AND sandbox_id = ?",
            (feedback_id, sandbox_id),
        ).fetchone()
        if row is None:
            raise KeyError(f"Feedback record '{feedback_id}' not found.")
        from_state = str(row["review_state"])
        allowed = ALLOWED_REVIEW_TRANSITIONS.get(from_state, frozenset())
        if to_state not in allowed:
            raise FeedbackError(f"Illegal review transition: {from_state!r} -> {to_state!r}.")
        conn.execute(
            """
            UPDATE feedback_records
               SET review_state = ?,
                   reviewer_id = ?,
                   review_notes_redacted = ?,
                   updated_at_utc = ?
             WHERE feedback_id = ? AND sandbox_id = ?
            """,
            (to_state, reviewer_id, clean_notes, now, feedback_id, sandbox_id),
        )
        conn.execute(
            """
            INSERT INTO feedback_review_events (
                event_id, feedback_id, from_state, to_state,
                reviewer_id, notes_redacted, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"fbev_{uuid.uuid4().hex[:12]}",
                feedback_id,
                from_state,
                to_state,
                reviewer_id,
                clean_notes,
                now,
            ),
        )
        updated = conn.execute(
            "SELECT * FROM feedback_records WHERE feedback_id = ?", (feedback_id,)
        ).fetchone()
    return _row_to_feedback_dict(updated)


def export_reviewed_feedback_dataset(
    ops_db: OpsDatabase,
    *,
    sandbox_id: str,
    output_dir: Path | str,
    candidate_version: str | None = None,
) -> dict[str, Any]:
    """Export only ``accepted_correction`` feedback into a separate candidate JSONL."""
    out_path = Path(output_dir)
    normalized_out = str(out_path).replace("\\", "/").lower()
    for token in _PROTECTED_DATASET_TOKENS:
        if token in normalized_out:
            raise FeedbackError(
                f"Refusing to export feedback into protected dataset path containing {token!r}."
            )

    version_tag = (
        candidate_version or f"feedback-candidate-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    )
    out_path.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path / f"{version_tag}.jsonl"
    manifest_path = out_path / f"{version_tag}.manifest.json"

    with ops_db.transaction() as conn:
        rows = conn.execute(
            """
            SELECT * FROM feedback_records
             WHERE sandbox_id = ? AND review_state = 'accepted_correction'
             ORDER BY created_at_utc ASC
            """,
            (sandbox_id,),
        ).fetchall()

    # Conflict & duplicate detection by request_fingerprint
    by_fp: dict[str, set[str]] = {}
    for row in rows:
        label = str(row["expected_tool_id"] or "")
        by_fp.setdefault(str(row["request_fingerprint"]), set()).add(label)

    conflicting_fps = {fp for fp, labels in by_fp.items() if len(labels) > 1}
    seen_fps: set[str] = set()
    exported_records: list[dict[str, Any]] = []
    skipped_conflicts = 0
    skipped_duplicates = 0

    for row in rows:
        fp = str(row["request_fingerprint"])
        if fp in conflicting_fps:
            skipped_conflicts += 1
            continue
        if fp in seen_fps:
            skipped_duplicates += 1
            continue
        seen_fps.add(fp)
        exported_records.append(
            {
                "id": row["feedback_id"],
                "candidate_version": version_tag,
                "source_kind": row["source_kind"],
                "is_human_verified": bool(row["is_human_verified"]),
                "request_excerpt_redacted": row["request_excerpt_redacted"],
                "request_fingerprint": fp,
                "predicted_tool_id": row["predicted_tool_id"],
                "expected_tool_id": row["expected_tool_id"],
                "feedback_type": row["feedback_type"],
                "review_state": row["review_state"],
                "reviewer_id": row["reviewer_id"],
                "model_version": row["model_version"],
                "policy_version": row["policy_version"],
                "catalog_version": row["catalog_version"],
                "created_at_utc": row["created_at_utc"],
            }
        )

    lines = [json.dumps(rec, sort_keys=True) for rec in exported_records]
    payload_bytes = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    jsonl_path.write_bytes(payload_bytes)
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()

    manifest = {
        "candidate_version": version_tag,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "sandbox_id": sandbox_id,
        "separated_from_frozen_dataset": "dataset-v1.3-draft",
        "exported_count": len(exported_records),
        "skipped_conflicts": skipped_conflicts,
        "skipped_duplicates": skipped_duplicates,
        "jsonl_filename": jsonl_path.name,
        "jsonl_sha256": payload_sha256,
        "warning": (
            "Candidate export only. Do not train automatically or merge into frozen "
            "dataset-v1.3-draft splits without explicit review and new evaluation protocol."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest
