"""Unit and integration tests for Phase 7 dense & CPU-only PyTorch classifiers.

Uses small deterministic synthetic fixtures so CI stays fast and independent of
downloaded model weights or generated local caches.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from toolselect.dataset import DatasetRecord, Difficulty, LabelType, RoutingDecision
from toolselect.dense import DenseModelConfig, DenseSklearnClassifier
from toolselect.evaluation import ScoreKind
from toolselect.feature_cache import FeatureCacheError, enforce_split_policy
from toolselect.neural import (
    NeuralModelConfig,
    NeuralToolClassifier,
    compute_class_weights,
    compute_exact_parameter_count,
)
from toolselect.phase7_experiments import split_inner_validation_group_safe


def _make_synthetic_dense_data(
    *,
    n_classes: int = 6,
    per_class: int = 12,
    dim: int = 16,
    seed: int = 7,
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Generate linearly separable L2-normalized float32 embeddings."""
    rng = np.random.default_rng(seed)
    labels = [f"domain.tool_{i:02d}" for i in range(n_classes)]
    centroids = rng.normal(0.0, 1.0, size=(n_classes, dim))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    xs: list[np.ndarray] = []
    ys: list[str] = []
    ids: list[str] = []
    for c_idx, lbl in enumerate(labels):
        for j in range(per_class):
            vec = centroids[c_idx] + rng.normal(0.0, 0.25, size=(dim,))
            vec /= np.linalg.norm(vec)
            xs.append(vec.astype(np.float32))
            ys.append(lbl)
            ids.append(f"syn_{c_idx}_{j:02d}")
    return np.stack(xs, axis=0), ys, ids, labels


def _make_synthetic_records(n_classes: int = 5, groups_per_class: int = 5) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    idx = 0
    for c in range(n_classes):
        tool = f"finance.tool_{c}"
        for g in range(groups_per_class):
            gid = f"grp_{c}_{g}"
            tfid = f"tf_{c}_{g}"
            for k in range(2):
                records.append(
                    DatasetRecord(
                        example_id=f"ex_{idx:04d}",
                        dataset_version="test-v0",
                        catalog_id="toolselect-enterprise",
                        catalog_version="2.0.0",
                        catalog_hash="a" * 64,
                        text=f"Run action {c} group {g} variant {k}",
                        label_type=LabelType.SINGLE_TOOL,
                        routing_decision=RoutingDecision.ROUTE,
                        target_tool=tool,
                        domain="finance",
                        difficulty=Difficulty.STANDARD,
                        group_id=gid,
                        template_family_id=tfid,
                        source="template_derived",
                    )
                )
                idx += 1
    return records


def test_parameter_counts_analytical_match() -> None:
    cfg_lin = NeuralModelConfig(name="lin", architecture="linear", input_dim=384)
    assert compute_exact_parameter_count(cfg_lin, 30)["total"] == 384 * 30 + 30

    cfg_64 = NeuralModelConfig(name="m64", architecture="mlp_1layer", input_dim=384, hidden_dim=64)
    assert compute_exact_parameter_count(cfg_64, 30)["total"] == (384 * 64 + 64) + (64 * 30 + 30)

    cfg_128 = NeuralModelConfig(
        name="m128", architecture="mlp_1layer", input_dim=384, hidden_dim=128
    )
    assert compute_exact_parameter_count(cfg_128, 30)["total"] == (384 * 128 + 128) + (
        128 * 30 + 30
    )

    cfg_2l = NeuralModelConfig(
        name="m128_64",
        architecture="mlp_2layer",
        input_dim=384,
        hidden_dim=128,
        hidden_dim_2=64,
    )
    expected_2l = (384 * 128 + 128) + (128 * 64 + 64) + (64 * 30 + 30)
    assert compute_exact_parameter_count(cfg_2l, 30)["total"] == expected_2l


def test_dense_classifiers_fit_predict_and_save_load(tmp_path: Path) -> None:
    x, y, ids, labels = _make_synthetic_dense_data()
    for family in ("logistic_regression", "linear_svc", "nearest_centroid", "knn"):
        cfg = DenseModelConfig(name=f"test_{family}", model_family=family)
        clf = DenseSklearnClassifier(cfg, list(reversed(labels)))  # unstable input order
        assert clf.labels == tuple(sorted(labels))  # canonical sorted order

        clf.fit(x, y)
        preds = clf.predict_features(x[:10], ids[:10], top_k=3)
        assert len(preds) == 10
        assert len(preds[0].candidates) == 3
        assert preds[0].candidates[0].rank == 1

        if family in ("linear_svc", "nearest_centroid"):
            assert preds[0].score_kind == ScoreKind.DECISION_FUNCTION
        else:
            assert preds[0].score_kind == ScoreKind.PROBABILITY_UNCALIBRATED

        out = tmp_path / f"{family}.joblib"
        clf.save(out)
        loaded = DenseSklearnClassifier.load(out)
        preds_2 = loaded.predict_features(x[:10], ids[:10], top_k=3)
        assert [p.predicted_tool for p in preds] == [p.predicted_tool for p in preds_2]


def test_neural_forward_updates_reproducibility_and_safe_serialization(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    x, y, ids, labels = _make_synthetic_dense_data(n_classes=6, per_class=14, dim=16, seed=11)
    x_tr, y_tr = x[:-12], y[:-12]
    x_va, y_va = x[-12:], y[-12:]

    cfg = NeuralModelConfig(
        name="mlp_test",
        architecture="mlp_1layer",
        input_dim=16,
        hidden_dim=12,
        dropout=0.1,
        learning_rate=0.02,
        batch_size=16,
        max_epochs=20,
        patience=10,
        seed=42,
        num_threads=1,
    )

    m1 = NeuralToolClassifier(cfg, labels)
    m1.fit(x_tr, y_tr, x_val=x_va, y_val=y_va)
    assert m1.trainable_param_count == (16 * 12 + 12) + (12 * 6 + 6)
    assert m1.weight_update_l2_norm > 0.0
    assert len(m1.history) >= 1

    logits1 = m1.predict_logits(x)
    probs1 = m1.predict_proba(x)
    assert logits1.shape == (len(x), 6)
    assert probs1.shape == (len(x), 6)
    assert np.all(np.isfinite(logits1))
    assert np.allclose(np.sum(probs1, axis=1), 1.0, atol=1e-5)

    # Reproducibility check with identical seed
    m2 = NeuralToolClassifier(cfg, labels)
    m2.fit(x_tr, y_tr, x_val=x_va, y_val=y_va)
    logits2 = m2.predict_logits(x)
    assert np.allclose(logits1, logits2, atol=1e-5)

    # Score kind distinction
    raw_preds = m1.predict_features(x[:5], ids[:5], top_k=3, score_mode="raw_logit")
    prob_preds = m1.predict_features(x[:5], ids[:5], top_k=3, score_mode="probability_uncalibrated")
    assert raw_preds[0].score_kind == ScoreKind.RAW_LOGIT
    assert prob_preds[0].score_kind == ScoreKind.PROBABILITY_UNCALIBRATED

    # Safe state_dict save/load (weights_only=True)
    mdir = tmp_path / "neural_model"
    w_path, meta_path = m1.save(mdir)
    assert w_path.is_file() and meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["trainable_param_count"] == m1.trainable_param_count
    assert meta["weight_update_l2_norm"] > 0.0

    loaded = NeuralToolClassifier.load(mdir)
    assert np.allclose(logits1, loaded.predict_logits(x), atol=1e-6)


def test_neural_invalid_inputs_and_class_weights() -> None:
    pytest.importorskip("torch")
    x, y, _, labels = _make_synthetic_dense_data(n_classes=4, per_class=6, dim=8)
    cfg = NeuralModelConfig(name="lin8", architecture="linear", input_dim=8, max_epochs=2)
    clf = NeuralToolClassifier(cfg, labels)

    # Wrong feature dimension
    with pytest.raises(ValueError, match="input_dim"):
        clf.fit(x[:, :4], y)

    # Non-finite input
    x_bad = x.copy()
    x_bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        clf.fit(x_bad, y)

    # Unknown label
    y_bad = list(y)
    y_bad[0] = "unknown.tool"
    with pytest.raises(ValueError, match="Unknown label"):
        clf.fit(x, y_bad)

    # Class weights sqrt_balanced mean == 1.0
    w = compute_class_weights([0, 0, 0, 0, 1, 2, 2, 3], num_classes=4, mode="sqrt_balanced")
    assert w is not None
    assert abs(float(w.mean().item()) - 1.0) < 1e-5


def test_inner_validation_is_group_and_template_family_safe() -> None:
    records = _make_synthetic_records(n_classes=4, groups_per_class=6)
    inner_tr, inner_va = split_inner_validation_group_safe(
        records, val_fraction=0.2, seed=42, include_template_families=True
    )
    assert len(inner_tr) > 0 and len(inner_va) > 0
    tr_groups = {r.group_id for r in inner_tr}
    va_groups = {r.group_id for r in inner_va}
    assert tr_groups.isdisjoint(va_groups)
    tr_tfs = {r.template_family_id for r in inner_tr}
    va_tfs = {r.template_family_id for r in inner_va}
    assert tr_tfs.isdisjoint(va_tfs)
    assert {r.target_tool for r in inner_tr} == {r.target_tool for r in records}


@pytest.mark.parametrize("sealed_split", ["calibration", "policy", "test", "pilot_test"])
def test_sealed_splits_refused(sealed_split: str) -> None:
    with pytest.raises(FeatureCacheError, match="sealed"):
        enforce_split_policy(sealed_split, allow_sealed_splits=False, authorization_reason=None)
