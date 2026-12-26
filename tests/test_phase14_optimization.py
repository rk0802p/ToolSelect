"""Deterministic Phase 14 optimization, ONNX parity, and runtime tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from toolselect.api import ApiSettings, create_app
from toolselect.inference_runtime import (
    InferenceRuntimeError,
    InferenceRuntimeType,
    OnnxClassifierSession,
    load_and_verify_manifest,
)
from toolselect.policy import resolve_ood_dependencies

PHASE14_DIR = Path("artifacts/optimization_phase14")
SVM_POLICY = Path("artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json")
RETRIEVAL_DIR = Path("artifacts/retrieval_phase10/index_v2_full")


def test_resolve_ood_dependencies_prunes_only_when_safe() -> None:
    # Sparse entropy-only policy skips BOTH ref-index and embeddings
    d_svm = resolve_ood_dependencies(
        primary_ood_signal="neg_entropy",
        requires_embeddings=False,
        has_ref_index_embeddings=True,
    )
    assert d_svm.needs_embeddings is False
    assert d_svm.needs_ref_index is False
    assert d_svm.needs_learned_bundle is False
    assert d_svm.mode == "uncertainty_only_sparse"

    # Dense classifier with max_calibrated_prob keeps embeddings for classifier, skips ref-index
    d_dense = resolve_ood_dependencies(
        primary_ood_signal="max_calibrated_prob",
        requires_embeddings=True,
        has_ref_index_embeddings=True,
    )
    assert d_dense.needs_embeddings is True
    assert d_dense.needs_ref_index is False
    assert d_dense.mode == "classifier_embeddings_only"

    # Uncertainty-only learned LR skips ref-index when features are strictly uncertainty
    d_lr = resolve_ood_dependencies(
        primary_ood_signal="ood_lr_uncertainty",
        requires_embeddings=False,
        has_ref_index_embeddings=True,
        learned_bundle_feature_names=["max_calibrated_prob", "neg_entropy"],
    )
    assert d_lr.needs_embeddings is False
    assert d_lr.needs_ref_index is False
    assert d_lr.needs_learned_bundle is True

    # Unknown or hybrid detectors conservatively retain ALL dependencies
    d_hybrid = resolve_ood_dependencies(
        primary_ood_signal="ood_lr_all",
        requires_embeddings=False,
        has_ref_index_embeddings=True,
    )
    assert d_hybrid.needs_embeddings is True
    assert d_hybrid.needs_ref_index is True
    assert d_hybrid.needs_ref_index_embeddings is True
    assert d_hybrid.mode == "hybrid_with_ref_index"


def test_onnx_manifest_checksum_verification_and_tamper_detection(tmp_path: Path) -> None:
    dlr_dir = PHASE14_DIR / "dense_lr_onnx_fp32"
    if not dlr_dir.is_dir():
        pytest.skip("Phase 14 ONNX artifacts not generated in this environment.")

    manifest, onnx_path = load_and_verify_manifest(dlr_dir)
    assert manifest.runtime_type == InferenceRuntimeType.ONNX_RUNTIME
    assert manifest.score_kind == "probability_uncalibrated"
    assert len(manifest.labels) == 30

    # Verify ONNX session outputs valid probabilities summing to 1.0
    sess = OnnxClassifierSession(dlr_dir, num_threads=1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 384)).astype(np.float32)
    probs = sess.predict_scores(x)
    assert probs.shape == (4, 30)
    assert np.all(probs >= 0.0)
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)

    # Copy & tamper binary -> must raise InferenceRuntimeError
    tampered_dir = tmp_path / "tampered_onnx"
    tampered_dir.mkdir()
    (tampered_dir / "optimized_manifest.json").write_bytes(
        (dlr_dir / "optimized_manifest.json").read_bytes()
    )
    raw = bytearray(onnx_path.read_bytes())
    raw[-1] ^= 0xFF
    (tampered_dir / manifest.artifact_filename).write_bytes(bytes(raw))
    with pytest.raises(InferenceRuntimeError, match="checksum mismatch"):
        load_and_verify_manifest(tampered_dir)


@pytest.mark.skipif(
    not SVM_POLICY.exists(),
    reason="Local Phase 9 SVM policy artifact not generated in this environment.",
)
def test_fastapi_pruned_mode_skips_minilm_and_preserves_abstention(tmp_path: Path) -> None:
    settings = ApiSettings(
        auth_secret="test-auth-secret-phase14-0123456789",
        confirmation_secret="test-conf-secret-phase14-9876543210",
        catalog_path=Path("catalog/tools_v2.json"),
        policy_artifact_path=SVM_POLICY,
        retrieval_index_dir=RETRIEVAL_DIR,
        sandbox_db_path=tmp_path / "phase14_api.sqlite3",
        prune_unused_ood_features=True,
    )
    with TestClient(create_app(settings)) as client:
        meta = client.get("/api/v1/meta").json()
        assert meta["active_runtime"] == "native_sklearn"
        assert meta["ood_mode"] == "uncertainty_only_sparse"
        assert meta["requires_embeddings"] is False
        assert meta["embeddings_loaded"] is False

        ok = client.post(
            "/api/v1/inference/propose",
            json={"text": "Find overdue invoices for Acme Corp"},
        )
        assert ok.status_code == 200
        assert ok.json()["proposal"]["selected_tool"] == "finance.search_invoices"
        assert ok.json()["execution_authorized"] is False

        abstain = client.post(
            "/api/v1/inference/propose",
            json={"text": "Book me a flight to Mars tomorrow"},
        )
        assert abstain.status_code == 200
        assert abstain.json()["proposal"]["decision_type"] == "abstain"
        assert abstain.json()["proposal"]["extraction_performed"] is False


def test_fastapi_rejects_unsupported_runtime_setting(tmp_path: Path) -> None:
    settings = ApiSettings(
        auth_secret="test-auth-secret-phase14-0123456789",
        confirmation_secret="test-conf-secret-phase14-9876543210",
        catalog_path=Path("catalog/tools_v2.json"),
        policy_artifact_path=SVM_POLICY,
        sandbox_db_path=tmp_path / "phase14_bad_rt.sqlite3",
        inference_runtime="cuda_tensorrt",
    )
    with (
        pytest.raises(RuntimeError, match="Unsupported inference_runtime"),
        TestClient(create_app(settings)),
    ):
        pass
