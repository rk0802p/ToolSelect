"""Phase 17 deterministic tests for observability, drift, feedback, and model lifecycle."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from toolselect.api.app import create_app
from toolselect.api.auth import issue_access_token
from toolselect.api.config import ApiSettings
from toolselect.drift import (
    compute_js_divergence,
    compute_psi,
    evaluate_all_drift_checks,
    evaluate_categorical_drift,
    evaluate_numeric_drift,
    evaluate_rate_drift,
)
from toolselect.execution_types import ROLE_PERMISSIONS, ActorContext
from toolselect.feedback import (
    FeedbackError,
    OpsDatabase,
    export_reviewed_feedback_dataset,
    list_feedback,
    submit_feedback,
    transition_feedback_state,
)
from toolselect.observability import (
    LatencyHistogram,
    TelemetryCollector,
    redact_text,
)

TEST_AUTH_SECRET = "phase17-test-auth-secret-minimum-16-chars"
TEST_CONFIRM_SECRET = "phase17-test-confirm-secret-minimum-16-chars"
SVM_POLICY = Path("artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json")
LR_POLICY = Path("artifacts/ood_policy_phase9/lr_wordchar_c10_bal/policy.json")


def _make_token(role: str = "admin", actor_id: str = "p17_admin", sandbox_id: str = "sandbox_acme"):
    actor = ActorContext(
        actor_id=actor_id,
        role=role,
        sandbox_id=sandbox_id,
        permissions=ROLE_PERMISSIONS[role],
        is_active=True,
    )
    return issue_access_token(actor, auth_secret=TEST_AUTH_SECRET, ttl_seconds=3600)


# ---------------------------------------------------------------------------
# Observability & Redaction
# ---------------------------------------------------------------------------
def test_redact_text_strips_tokens_secrets_and_emails() -> None:
    raw = (
        "Email alice@example.com with Bearer ts1.abcDEF.ghiJKL and api_key=supersecret12345 please"
    )
    redacted = redact_text(raw)
    assert "alice@example.com" not in redacted
    assert "ts1.abcDEF.ghiJKL" not in redacted
    assert "supersecret12345" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_TOKEN]" in redacted
    assert "[REDACTED]" in redacted


def test_latency_histogram_percentiles_and_buckets() -> None:
    hist = LatencyHistogram()
    for v in [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 50.0, 100.0]:
        hist.observe(v)
    snap = hist.snapshot()
    assert snap["count"] == 8
    assert snap["max_ms"] == 100.0
    assert snap["p50_ms"] <= snap["p95_ms"] <= snap["p99_ms"]
    buckets = hist.cumulative_buckets()
    assert buckets[-1] == ("+Inf", 8)


def test_telemetry_cardinality_bounds_and_prometheus() -> None:
    col = TelemetryCollector(allowed_tools=frozenset({"finance.search_invoices"}))
    for i in range(100):
        col.record_inference_outcome(
            outcome="accepted_above_threshold",
            selected_tool=f"unknown.tool_{i}",
            max_calibrated_prob=0.9,
            ood_score=-0.2,
            model_version="svm+temp",
            policy_version="p9_v1",
        )
    col.record_stage_latency("classification", 4.8)
    col.record_http_request(
        correlation_id="req_test1",
        method="POST",
        path="/api/v1/inference/propose",
        status_code=200,
        duration_ms=5.2,
        stage_timings_ms={"classification": 4.8},
    )
    snap = col.snapshot(active_model_version="svm+temp", active_policy_version="p9_v1")
    assert snap["live_accuracy_available"] is False
    assert snap["inference"]["total_inferences"] == 100
    assert len(snap["inference"]["tool_distribution"]) <= 65
    prom = col.render_prometheus()
    assert "toolselect_http_requests_total" in prom
    assert "toolselect_stage_duration_ms_bucket" in prom
    assert "toolselect_inferences_total" in prom


# ---------------------------------------------------------------------------
# Drift Detection
# ---------------------------------------------------------------------------
def test_drift_insufficient_data_never_alerts() -> None:
    res = evaluate_numeric_drift(
        name="max_calibrated_prob",
        reference_mean=0.9,
        reference_std=0.1,
        current_values=[0.1, 0.2, 0.15],
        min_samples=30,
    )
    assert res["status"] == "insufficient_data"
    assert res["score"] is None

    cat = evaluate_categorical_drift(
        name="tools",
        reference_counts={"a": 10, "b": 10},
        current_counts={"a": 5},
        min_samples=30,
    )
    assert cat["status"] == "insufficient_data"

    rate = evaluate_rate_drift(
        name="abstention_rate",
        reference_rate=0.5,
        current_hits=5,
        current_total=5,
        min_samples=30,
    )
    assert rate["status"] == "insufficient_data"


def test_drift_detects_synthetic_shift() -> None:
    rng = np.random.default_rng(42)
    in_dist = rng.normal(0.9, 0.08, size=100).tolist()
    shifted = rng.normal(0.4, 0.12, size=100).tolist()

    ok_res = evaluate_numeric_drift(
        name="conf",
        reference_mean=0.9,
        reference_std=0.08,
        current_values=in_dist,
        min_samples=30,
    )
    alert_res = evaluate_numeric_drift(
        name="conf",
        reference_mean=0.9,
        reference_std=0.08,
        current_values=shifted,
        min_samples=30,
    )
    assert ok_res["score"] < alert_res["score"]
    assert alert_res["status"] == "alert"

    js_same = compute_js_divergence(np.array([10, 10]), np.array([10, 10]))
    js_diff = compute_js_divergence(np.array([100, 0]), np.array([0, 100]))
    assert js_same == pytest.approx(0.0, abs=1e-9)
    assert js_diff > 0.9

    psi_zero = compute_psi(np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    assert psi_zero == pytest.approx(0.0, abs=1e-9)

    all_res = evaluate_all_drift_checks(
        observations={
            "confidence_scores": shifted,
            "ood_scores": shifted,
            "predicted_tool_counts": {"finance.search_invoices": 80},
            "n_abstain": 75,
            "n_clarify": 0,
            "n_outcomes": 80,
        },
        reference={
            "source": "synthetic_fixture",
            "confidence_mean": 0.9,
            "confidence_std": 0.08,
            "ood_signal": "neg_entropy",
            "ood_mean": -0.2,
            "ood_std": 0.2,
            "abstention_rate": 0.2,
            "clarification_rate": 0.0,
            "tool_counts": {"finance.search_invoices": 1, "support.search_tickets": 1},
        },
        min_samples=30,
    )
    assert all_res["overall_status"] == "alert"


# ---------------------------------------------------------------------------
# Feedback Workflow & Protected Dataset Export
# ---------------------------------------------------------------------------
def test_feedback_lifecycle_dedup_and_export(tmp_path: Path) -> None:
    ops_db = OpsDatabase(tmp_path / "ops.sqlite3")
    try:
        fb = submit_feedback(
            ops_db,
            sandbox_id="sandbox_acme",
            actor_id="alice",
            feedback_type="incorrect_tool_selection",
            request_excerpt="Check overdue invoice for bob@example.com",
            predicted_tool_id="commerce.search_orders",
            expected_tool_id="finance.search_invoices",
            source_kind="synthetic_demo",
        )
        assert fb["is_human_verified"] is False
        assert "bob@example.com" not in fb["request_excerpt_redacted"]

        with pytest.raises(FeedbackError, match="Duplicate"):
            submit_feedback(
                ops_db,
                sandbox_id="sandbox_acme",
                actor_id="alice",
                feedback_type="incorrect_tool_selection",
                request_excerpt="Check overdue invoice for bob@example.com",
                predicted_tool_id="commerce.search_orders",
                expected_tool_id="finance.search_invoices",
                source_kind="synthetic_demo",
            )

        reviewed = transition_feedback_state(
            ops_db,
            feedback_id=fb["feedback_id"],
            sandbox_id="sandbox_acme",
            to_state="accepted_correction",
            reviewer_id="admin_reviewer",
            review_notes="Confirmed synthetic correction.",
        )
        assert reviewed["review_state"] == "accepted_correction"

        with pytest.raises(FeedbackError, match="Illegal review transition"):
            transition_feedback_state(
                ops_db,
                feedback_id=fb["feedback_id"],
                sandbox_id="sandbox_acme",
                to_state="rejected",
                reviewer_id="admin_reviewer",
            )

        # Refuse exporting into protected canonical dataset path
        with pytest.raises(FeedbackError, match="protected dataset path"):
            export_reviewed_feedback_dataset(
                ops_db,
                sandbox_id="sandbox_acme",
                output_dir=tmp_path / "data/processed/v1_3/bad",
            )

        manifest = export_reviewed_feedback_dataset(
            ops_db,
            sandbox_id="sandbox_acme",
            output_dir=tmp_path / "exports",
            candidate_version="cand_test_1",
        )
        assert manifest["exported_count"] == 1
        assert (tmp_path / "exports" / "cand_test_1.jsonl").is_file()
        exported = json.loads(
            (tmp_path / "exports" / "cand_test_1.jsonl").read_text(encoding="utf-8").strip()
        )
        assert exported["is_human_verified"] is False
        assert len(list_feedback(ops_db, sandbox_id="sandbox_acme")) == 1
    finally:
        ops_db.close()


# ---------------------------------------------------------------------------
# Integrated FastAPI Monitoring, Feedback & Model Lifecycle Tests
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (SVM_POLICY.is_file() and LR_POLICY.is_file()),
    reason="Phase 9 policy artifacts not available locally.",
)
def test_api_monitoring_feedback_and_atomic_rollback(tmp_path: Path) -> None:
    cfg = ApiSettings(
        auth_secret=TEST_AUTH_SECRET,
        confirmation_secret=TEST_CONFIRM_SECRET,
        sandbox_db_path=tmp_path / "sandbox.sqlite3",
        ops_db_path=tmp_path / "ops.sqlite3",
        policy_artifact_path=SVM_POLICY,
        retrieval_index_dir=None,
        load_models_on_startup=True,
        register_available_bundles_on_startup=True,
        monitoring_min_drift_samples=10,
    )
    app = create_app(cfg)
    admin_hdr = {"Authorization": f"Bearer {_make_token('admin', 'admin_u')}"}
    viewer_hdr = {"Authorization": f"Bearer {_make_token('support_agent', 'agent_u')}"}

    with TestClient(app) as client:
        # Unauthenticated monitoring denied
        assert client.get("/api/v1/monitoring/summary").status_code == 401
        assert client.get("/api/v1/monitoring/metrics").status_code == 401

        # Viewer cannot access admin-only traces/metrics/model activation
        assert client.get("/api/v1/monitoring/traces", headers=viewer_hdr).status_code == 403
        assert client.get("/api/v1/monitoring/metrics", headers=viewer_hdr).status_code == 403

        # Run a live proposal so telemetry captures it
        prop = client.post(
            "/api/v1/inference/propose",
            json={"text": "Find overdue invoices for Acme Corp"},
        )
        assert prop.status_code == 200

        summary = client.get("/api/v1/monitoring/summary", headers=admin_hdr)
        assert summary.status_code == 200
        mon = summary.json()["monitoring"]
        assert mon["live_accuracy_available"] is False
        assert mon["inference"]["total_inferences"] >= 1

        drift = client.get("/api/v1/monitoring/drift", headers=admin_hdr)
        assert drift.status_code == 200
        assert drift.json()["drift"]["overall_status"] == "insufficient_data"

        prom = client.get("/api/v1/monitoring/metrics", headers=admin_hdr)
        assert prom.status_code == 200
        assert "toolselect_inferences_total" in prom.text

        # Feedback submission + review
        fb_resp = client.post(
            "/api/v1/feedback",
            headers=viewer_hdr,
            json={
                "feedback_type": "correct_tool_selection",
                "request_excerpt": "Find overdue invoices for Acme Corp",
                "predicted_tool_id": "finance.search_invoices",
                "source_kind": "automated_test",
            },
        )
        assert fb_resp.status_code == 201
        fb_id = fb_resp.json()["feedback"]["feedback_id"]
        assert (
            client.post(
                f"/api/v1/feedback/{fb_id}/review",
                headers=viewer_hdr,
                json={"to_state": "accepted_correction"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/feedback/{fb_id}/review",
                headers=admin_hdr,
                json={"to_state": "accepted_correction", "review_notes": "Verified test."},
            ).status_code
            == 200
        )

        # Model bundles listed; SVM active by default
        models_resp = client.get("/api/v1/models", headers=admin_hdr)
        assert models_resp.status_code == 200
        bundles = models_resp.json()["bundles"]
        active_id = models_resp.json()["active_bundle_id"]
        assert "svm_wordchar_c1_hinge" in active_id
        lr_bundle = next(b for b in bundles if b["candidate_id"] == "lr_wordchar_c10_bal")

        # Unauthorized activation rejected
        assert (
            client.post(
                f"/api/v1/models/{lr_bundle['bundle_id']}/activate",
                headers=viewer_hdr,
                json={"reason": "should fail"},
            ).status_code
            == 403
        )

        # Concurrent inference while activating LR bundle
        errors: list[str] = []

        def _worker() -> None:
            for _ in range(5):
                r = client.post(
                    "/api/v1/inference/propose",
                    json={"text": "Search open support tickets"},
                )
                if r.status_code != 200:
                    errors.append(f"unexpected status {r.status_code}")

        t = threading.Thread(target=_worker)
        t.start()
        act = client.post(
            f"/api/v1/models/{lr_bundle['bundle_id']}/activate",
            headers=admin_hdr,
            json={"reason": "phase17 test promotion"},
        )
        t.join()
        assert not errors
        assert act.status_code == 200
        assert act.json()["bundle"]["is_active"] is True

        # Rollback requires explicit confirmation flag
        assert (
            client.post(
                "/api/v1/models/rollback",
                headers=admin_hdr,
                json={"confirm_rollback": False},
            ).status_code
            == 422
        )

        # Rollback back to SVM
        rb = client.post(
            "/api/v1/models/rollback",
            headers=admin_hdr,
            json={"confirm_rollback": True, "reason": "restore phase15 default"},
        )
        assert rb.status_code == 200
        assert "svm_wordchar_c1_hinge" in rb.json()["bundle"]["bundle_id"]


def test_observability_counts_ood_threshold_and_explicit_abstentions() -> None:
    telemetry = TelemetryCollector()
    telemetry.record_inference_outcome(
        outcome="ood_score_below_threshold",
        selected_tool=None,
        max_calibrated_prob=0.61,
        ood_score=-0.42,
        model_version="svm_wordchar_c1_hinge+temperature_scaling",
        policy_version="phase9_v1_test",
        abstained=True,
    )
    telemetry.record_inference_outcome(
        outcome="low_calibrated_confidence",
        selected_tool=None,
        max_calibrated_prob=0.31,
        ood_score=-0.50,
        model_version="svm_wordchar_c1_hinge+temperature_scaling",
        policy_version="phase9_v1_test",
    )
    telemetry.record_inference_outcome(
        outcome="confident_single_tool",
        selected_tool="finance.search_invoices",
        max_calibrated_prob=0.99,
        ood_score=-0.001,
        model_version="svm_wordchar_c1_hinge+temperature_scaling",
        policy_version="phase9_v1_test",
    )
    snap = telemetry.snapshot()["inference"]
    assert snap["total_inferences"] == 3
    assert snap["accepted_count"] == 1
    assert snap["abstention_count"] == 2
    assert snap["abstention_rate"] == pytest.approx(2 / 3, abs=1e-5)
    drift_obs = telemetry.get_drift_observations()
    assert drift_obs["n_abstain"] == 2


def test_sparse_only_bootstrap_configs_validate_without_embeddings() -> None:
    from toolselect.phase8_experiments import load_calibration_suite_config
    from toolselect.phase9_experiments import load_phase9_config

    cal_cfg = load_calibration_suite_config("configs/bootstrap_calibration_svm_v1_3.yaml")
    assert cal_cfg.embeddings_config_file is None
    assert cal_cfg.calibration_cache_dir is None
    assert not any(c.requires_embeddings for c in cal_cfg.candidates)

    ood_cfg = load_phase9_config("configs/bootstrap_ood_policy_svm_v1_3.yaml")
    assert ood_cfg.embeddings_config_file is None
    assert ood_cfg.train_cache_dir is None
    assert ood_cfg.dev_cache_dir is None
    assert ood_cfg.policy_cache_dir is None
    assert ood_cfg.ood.use_minilm_similarity is False
