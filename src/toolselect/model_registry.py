"""Versioned model-bundle registry, compatibility checks, and rollback (Phase 17).

Design principles:
- A serving configuration is an immutable bundle pairing classifier + calibrator +
  OOD policy + catalog hash + dataset hash + runtime metadata.
- Components are never switched independently into incompatible combinations.
- Activation requires verified checksums, matching catalog hash, matching tool labels,
  and importable runtime dependencies.
- Only server-side paths under the configured artifacts root may be registered.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from toolselect.catalog import ToolCatalog
from toolselect.feedback import OpsDatabase
from toolselect.policy import load_policy_artifact, resolve_ood_dependencies

LIFECYCLE_STATES: Final[frozenset[str]] = frozenset(
    {"registered", "validated", "active", "inactive", "archived"}
)


class ModelRegistryError(ValueError):
    """Raised when bundle registration, verification, or activation fails."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _row_to_bundle_dict(row: Any) -> dict[str, Any]:
    return {
        "bundle_id": row["bundle_id"],
        "model_version": row["model_version"],
        "candidate_id": row["candidate_id"],
        "model_kind": row["model_kind"],
        "calibrator_method": row["calibrator_method"],
        "dataset_version": row["dataset_version"],
        "dataset_hash": row["dataset_hash"],
        "catalog_version": row["catalog_version"],
        "catalog_hash": row["catalog_hash"],
        "policy_artifact_path": row["policy_artifact_path"],
        "policy_sha256": row["policy_sha256"],
        "calibrator_artifact_path": row["calibrator_artifact_path"],
        "calibrator_sha256": row["calibrator_sha256"],
        "base_model_dir": row["base_model_dir"],
        "base_model_hash": row["base_model_hash"],
        "retrieval_index_dir": row["retrieval_index_dir"],
        "extraction_method": row["extraction_method"],
        "runtime_name": row["runtime_name"],
        "ood_signal": row["ood_signal"],
        "ood_mode": row["ood_mode"],
        "requires_embeddings": bool(row["requires_embeddings"]),
        "evaluation_summary": json.loads(row["evaluation_summary_json"] or "{}"),
        "compatibility_status": row["compatibility_status"],
        "compatibility_detail": row["compatibility_detail"],
        "lifecycle_state": row["lifecycle_state"],
        "is_active": bool(row["is_active"]),
        "created_at_utc": row["created_at_utc"],
        "updated_at_utc": row["updated_at_utc"],
    }


def _record_event(
    conn: Any,
    *,
    bundle_id: str,
    event_type: str,
    from_state: str | None,
    to_state: str,
    actor_id: str,
    reason: str | None = None,
    duration_ms: float | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO model_lifecycle_events (
            event_id, bundle_id, event_type, from_state, to_state,
            actor_id, reason, duration_ms, created_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            f"mlev_{uuid.uuid4().hex[:12]}",
            bundle_id,
            event_type,
            from_state,
            to_state,
            actor_id,
            reason,
            duration_ms,
            datetime.now(UTC).isoformat(),
        ),
    )


def register_bundle_from_policy(
    ops_db: OpsDatabase,
    *,
    policy_artifact_path: Path | str,
    catalog: ToolCatalog,
    allowed_artifacts_root: Path | str = "artifacts",
    bundle_id: str | None = None,
    retrieval_index_dir: str | None = "artifacts/retrieval_phase10/index_v2_full",
    extraction_method: str = "deterministic_schema_v1",
    prune_unused_ood_features: bool = True,
    actor_id: str = "system",
    mark_active: bool = False,
) -> dict[str, Any]:
    """Register a versioned model bundle derived from a verified Phase 9 policy file."""
    policy_path = Path(policy_artifact_path).resolve()
    root = Path(allowed_artifacts_root).resolve()
    try:
        policy_path.relative_to(root)
    except ValueError as exc:
        raise ModelRegistryError(
            "Policy artifact path must reside inside the configured server artifacts root."
        ) from exc

    if not policy_path.is_file():
        raise ModelRegistryError(f"Policy artifact does not exist: {policy_path.name}")

    meta, thresholds, _ood_bundle, ref_index = load_policy_artifact(
        policy_path,
        expected_catalog_hash=catalog.content_hash(),
    )
    policy_file_sha = _sha256_file(policy_path)
    cal_path = Path(meta["calibrator_artifact"])
    cal_sha = _sha256_file(cal_path) if cal_path.is_file() else None
    model_kind = str(meta["model_kind"])
    runtime_name = (
        "native_sklearn"
        if model_kind in {"classical_sklearn", "dense_sklearn"}
        else "native_pytorch"
    )
    deps = (
        resolve_ood_dependencies(
            primary_ood_signal=thresholds.primary_ood_signal,
            requires_embeddings=bool(meta["requires_embeddings"]),
            has_ref_index_embeddings=bool(ref_index.minilm_train_matrix is not None),
        )
        if prune_unused_ood_features
        else None
    )
    ood_mode = deps.mode if deps is not None else "pruning_disabled_full_ref_index"
    requires_emb = (
        deps.needs_embeddings
        if deps is not None
        else (bool(meta["requires_embeddings"]) or ref_index.minilm_train_matrix is not None)
    )

    candidate_id = str(meta["candidate_id"])
    model_version = f"{candidate_id}+{meta['calibrator_method']}"
    eff_bundle_id = bundle_id or f"{candidate_id}__{str(meta['artifact_sha256'])[:8]}"
    now = datetime.now(UTC).isoformat()

    tuned = meta.get("policy_tuned_metrics") or {}
    eval_summary = {
        "source_split": "policy_split_tuned_reference",
        "selective_accuracy": tuned.get("selective_accuracy"),
        "supported_coverage": tuned.get("supported_coverage"),
        "unsupported_acceptance_rate_far": tuned.get("unsupported_acceptance_rate_far"),
        "primary_ood_signal": thresholds.primary_ood_signal,
        "ood_threshold": thresholds.ood_threshold,
    }

    # Store relative path when possible so DB remains portable across hosts
    cwd = Path.cwd().resolve()
    try:
        stored_policy_path = str(policy_path.relative_to(cwd)).replace("\\", "/")
    except ValueError:
        stored_policy_path = str(policy_path)

    with ops_db.transaction() as conn:
        existing = conn.execute(
            "SELECT * FROM model_bundles WHERE bundle_id = ?", (eff_bundle_id,)
        ).fetchone()
        if existing is not None:
            if mark_active and not existing["is_active"]:
                conn.execute("UPDATE model_bundles SET is_active = 0 WHERE is_active = 1")
                conn.execute(
                    """
                    UPDATE model_bundles
                       SET is_active = 1, lifecycle_state = 'active', updated_at_utc = ?
                     WHERE bundle_id = ?
                    """,
                    (now, eff_bundle_id),
                )
                _record_event(
                    conn,
                    bundle_id=eff_bundle_id,
                    event_type="activated",
                    from_state=str(existing["lifecycle_state"]),
                    to_state="active",
                    actor_id=actor_id,
                    reason="startup_default_bundle",
                )
                existing = conn.execute(
                    "SELECT * FROM model_bundles WHERE bundle_id = ?", (eff_bundle_id,)
                ).fetchone()
            return _row_to_bundle_dict(existing)

        if mark_active:
            conn.execute(
                """
                UPDATE model_bundles
                   SET is_active = 0,
                       lifecycle_state = CASE
                           WHEN lifecycle_state = 'active' THEN 'inactive'
                           ELSE lifecycle_state
                       END,
                       updated_at_utc = ?
                 WHERE is_active = 1
                """,
                (now,),
            )

        state = "active" if mark_active else "validated"
        conn.execute(
            """
            INSERT INTO model_bundles (
                bundle_id, model_version, candidate_id, model_kind, calibrator_method,
                dataset_version, dataset_hash, catalog_version, catalog_hash,
                policy_artifact_path, policy_sha256, calibrator_artifact_path, calibrator_sha256,
                base_model_dir, base_model_hash, retrieval_index_dir, extraction_method,
                runtime_name, ood_signal, ood_mode, requires_embeddings,
                evaluation_summary_json, compatibility_status, compatibility_detail,
                lifecycle_state, is_active, created_at_utc, updated_at_utc
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                eff_bundle_id,
                model_version,
                candidate_id,
                model_kind,
                str(meta["calibrator_method"]),
                str(meta["dataset_version"]),
                str(meta["dataset_hash"]),
                str(meta["catalog_version"]),
                str(meta["catalog_hash"]),
                stored_policy_path,
                policy_file_sha,
                str(meta["calibrator_artifact"]),
                cal_sha,
                str(meta["base_model_dir"]),
                str(meta["base_model_hash"]),
                retrieval_index_dir,
                extraction_method,
                runtime_name,
                thresholds.primary_ood_signal,
                ood_mode,
                1 if requires_emb else 0,
                json.dumps(eval_summary, sort_keys=True),
                "compatible",
                "Verified catalog hash, policy artifact checksum, and calibrator metadata.",
                state,
                1 if mark_active else 0,
                now,
                now,
            ),
        )
        _record_event(
            conn,
            bundle_id=eff_bundle_id,
            event_type="activated" if mark_active else "registered",
            from_state=None,
            to_state=state,
            actor_id=actor_id,
            reason="initial_registration" if not mark_active else "startup_default_active",
        )
        row = conn.execute(
            "SELECT * FROM model_bundles WHERE bundle_id = ?", (eff_bundle_id,)
        ).fetchone()
    return _row_to_bundle_dict(row)


def list_bundles(ops_db: OpsDatabase) -> list[dict[str, Any]]:
    with ops_db.transaction() as conn:
        rows = conn.execute(
            "SELECT * FROM model_bundles ORDER BY is_active DESC, updated_at_utc DESC"
        ).fetchall()
    return [_row_to_bundle_dict(r) for r in rows]


def get_bundle(ops_db: OpsDatabase, bundle_id: str) -> dict[str, Any] | None:
    with ops_db.transaction() as conn:
        row = conn.execute(
            "SELECT * FROM model_bundles WHERE bundle_id = ?", (bundle_id,)
        ).fetchone()
    return _row_to_bundle_dict(row) if row is not None else None


def list_lifecycle_events(ops_db: OpsDatabase, *, limit: int = 50) -> list[dict[str, Any]]:
    eff = max(1, min(int(limit), 200))
    with ops_db.transaction() as conn:
        rows = conn.execute(
            "SELECT * FROM model_lifecycle_events ORDER BY created_at_utc DESC LIMIT ?",
            (eff,),
        ).fetchall()
    return [
        {
            "event_id": r["event_id"],
            "bundle_id": r["bundle_id"],
            "event_type": r["event_type"],
            "from_state": r["from_state"],
            "to_state": r["to_state"],
            "actor_id": r["actor_id"],
            "reason": r["reason"],
            "duration_ms": r["duration_ms"],
            "created_at_utc": r["created_at_utc"],
        }
        for r in rows
    ]


def verify_bundle_compatibility(
    ops_db: OpsDatabase,
    *,
    bundle_id: str,
    catalog: ToolCatalog,
    actor_id: str,
) -> dict[str, Any]:
    """Re-verify artifact existence, checksums, catalog hash, and class alignment."""
    bundle = get_bundle(ops_db, bundle_id)
    if bundle is None:
        raise KeyError(f"Model bundle '{bundle_id}' not found.")

    issues: list[str] = []
    policy_path = Path(bundle["policy_artifact_path"])
    if not policy_path.is_file():
        issues.append("Policy artifact file is missing.")
    else:
        actual_sha = _sha256_file(policy_path)
        if actual_sha != bundle["policy_sha256"]:
            issues.append("Policy artifact SHA-256 mismatch.")
        else:
            try:
                meta, _thresholds, _ood, _ref = load_policy_artifact(
                    policy_path,
                    expected_catalog_hash=catalog.content_hash(),
                )
                catalog_ids = sorted(t.tool_id for t in catalog.tools)
                if sorted(meta["classes"]) != catalog_ids:
                    issues.append("Classifier classes do not match current catalog tool IDs.")
            except Exception as exc:
                issues.append(f"Policy compatibility check failed: {type(exc).__name__}.")

    cal_path = Path(bundle["calibrator_artifact_path"])
    if not cal_path.is_file():
        issues.append("Calibrator artifact file is missing.")
    elif bundle["calibrator_sha256"] and _sha256_file(cal_path) != bundle["calibrator_sha256"]:
        issues.append("Calibrator artifact SHA-256 mismatch.")

    base_dir = Path(bundle["base_model_dir"])
    if not base_dir.is_dir():
        issues.append("Base model directory is missing.")

    status = "compatible" if not issues else "incompatible"
    detail = (
        "All artifact checksums and catalog checks passed." if not issues else "; ".join(issues)
    )
    now = datetime.now(UTC).isoformat()

    with ops_db.transaction() as conn:
        from_state = str(bundle["lifecycle_state"])
        new_state = (
            from_state
            if from_state == "active" and status == "compatible"
            else ("validated" if status == "compatible" else "inactive")
        )
        conn.execute(
            """
            UPDATE model_bundles
               SET compatibility_status = ?,
                   compatibility_detail = ?,
                   lifecycle_state = ?,
                   updated_at_utc = ?
             WHERE bundle_id = ?
            """,
            (status, detail, new_state, now, bundle_id),
        )
        _record_event(
            conn,
            bundle_id=bundle_id,
            event_type="validated" if status == "compatible" else "validation_failed",
            from_state=from_state,
            to_state=new_state,
            actor_id=actor_id,
            reason=detail,
        )
        updated = conn.execute(
            "SELECT * FROM model_bundles WHERE bundle_id = ?", (bundle_id,)
        ).fetchone()
    return _row_to_bundle_dict(updated)


def mark_bundle_active(
    ops_db: OpsDatabase,
    *,
    bundle_id: str,
    actor_id: str,
    event_type: str = "activated",
    reason: str | None = None,
    duration_ms: float | None = None,
) -> dict[str, Any]:
    """Atomically update persisted active/inactive flags and record lifecycle event."""
    now = datetime.now(UTC).isoformat()
    with ops_db.transaction() as conn:
        target = conn.execute(
            "SELECT * FROM model_bundles WHERE bundle_id = ?", (bundle_id,)
        ).fetchone()
        if target is None:
            raise KeyError(f"Model bundle '{bundle_id}' not found.")

        prev_active = conn.execute(
            "SELECT bundle_id, lifecycle_state FROM model_bundles WHERE is_active = 1"
        ).fetchone()
        if prev_active is not None and prev_active["bundle_id"] != bundle_id:
            conn.execute(
                """
                UPDATE model_bundles
                   SET is_active = 0, lifecycle_state = 'inactive', updated_at_utc = ?
                 WHERE bundle_id = ?
                """,
                (now, prev_active["bundle_id"]),
            )
            _record_event(
                conn,
                bundle_id=str(prev_active["bundle_id"]),
                event_type="deactivated",
                from_state=str(prev_active["lifecycle_state"]),
                to_state="inactive",
                actor_id=actor_id,
                reason=f"replaced_by:{bundle_id}",
            )

        from_state = str(target["lifecycle_state"])
        conn.execute(
            """
            UPDATE model_bundles
               SET is_active = 1, lifecycle_state = 'active', updated_at_utc = ?
             WHERE bundle_id = ?
            """,
            (now, bundle_id),
        )
        _record_event(
            conn,
            bundle_id=bundle_id,
            event_type=event_type,
            from_state=from_state,
            to_state="active",
            actor_id=actor_id,
            reason=reason,
            duration_ms=round(duration_ms, 4) if duration_ms is not None else None,
        )
        updated = conn.execute(
            "SELECT * FROM model_bundles WHERE bundle_id = ?", (bundle_id,)
        ).fetchone()
    return _row_to_bundle_dict(updated)


def find_rollback_target(
    ops_db: OpsDatabase,
    *,
    current_bundle_id: str | None,
) -> dict[str, Any] | None:
    """Return the most recently deactivated compatible bundle different from current."""
    with ops_db.transaction() as conn:
        rows = conn.execute(
            """
            SELECT b.*
              FROM model_bundles b
              JOIN model_lifecycle_events e ON e.bundle_id = b.bundle_id
             WHERE e.event_type IN ('deactivated', 'activated', 'rolled_back')
               AND b.bundle_id != ?
               AND b.compatibility_status = 'compatible'
             ORDER BY e.created_at_utc DESC
             LIMIT 1
            """,
            (current_bundle_id or "",),
        ).fetchone()
    return _row_to_bundle_dict(rows) if rows is not None else None
