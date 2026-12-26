"""Deterministic tests for Phase 15 frozen final evaluation guards & metrics."""

from __future__ import annotations

import numpy as np
import pytest

from toolselect.phase15_evaluation import (
    DEFAULT_PHASE15_CONFIG_PATH,
    Phase15EvaluationError,
    _compute_arg_prf,
    _topk_accuracy_and_mrr,
    enforce_test_authorization,
    group_bootstrap_classification_ci,
    load_phase15_config,
)


def test_enforce_test_authorization_rejects_unauthorized() -> None:
    with pytest.raises(Phase15EvaluationError):
        enforce_test_authorization(allow_test=False, authorization_reason="valid reason")
    with pytest.raises(Phase15EvaluationError):
        enforce_test_authorization(allow_test=True, authorization_reason="   ")
    enforce_test_authorization(allow_test=True, authorization_reason="Phase 15 frozen audit")


def test_load_phase15_config_has_locked_primary_and_hashes() -> None:
    cfg = load_phase15_config(DEFAULT_PHASE15_CONFIG_PATH)
    assert cfg["primary_candidate_id"] == "svm_wordchar_c1_hinge"
    assert cfg["primary_runtime"] == "native_sklearn"
    assert cfg["primary_prune_unused_ood_features"] is True
    assert cfg["dataset"]["expected_test_count"] == 635
    assert cfg["challenge_benchmark"]["expected_record_count"] == 240
    assert cfg["authorized_splits"] == ["test"]


def test_topk_and_mrr_metrics() -> None:
    classes = ["a", "b", "c", "d"]
    scores = np.array(
        [
            [5.0, 2.0, 1.0, 0.0],  # rank 1 for a
            [1.0, 4.0, 5.0, 0.0],  # rank 2 for b
            [0.0, 0.0, 1.0, 5.0],  # rank 2 for c
        ]
    )
    out = _topk_accuracy_and_mrr(scores, classes, ["a", "b", "c"], ks=(1, 2))
    assert out["top_1_accuracy"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert out["top_2_accuracy"] == pytest.approx(1.0, abs=1e-5)
    assert out["mrr"] == pytest.approx((1.0 + 0.5 + 0.5) / 3.0, abs=1e-5)


def test_group_bootstrap_ci_bounds_and_determinism() -> None:
    y_true = ["a", "a", "b", "b", "c", "c"]
    y_pred = ["a", "b", "b", "b", "c", "c"]
    groups = ["g1", "g1", "g2", "g2", "g3", "g3"]
    ci1 = group_bootstrap_classification_ci(y_true, y_pred, groups, n_bootstrap=100, seed=42)
    ci2 = group_bootstrap_classification_ci(y_true, y_pred, groups, n_bootstrap=100, seed=42)
    assert ci1 == ci2
    assert 0.0 <= ci1["accuracy"]["low"] <= ci1["accuracy"]["high"] <= 1.0
    assert 0.0 <= ci1["macro_f1"]["low"] <= ci1["macro_f1"]["high"] <= 1.0


def test_compute_arg_prf_exact_and_partial() -> None:
    tp, fp, fn, exact = _compute_arg_prf(
        {"status": "overdue", "customer_query": "Acme"},
        {"status": "overdue", "customer_query": "Acme"},
    )
    assert (tp, fp, fn, exact) == (2, 0, 0, True)

    tp2, fp2, fn2, exact2 = _compute_arg_prf(
        {"status": "overdue", "customer_query": "Acme"},
        {"status": "overdue", "extra": "foo"},
    )
    assert (tp2, fp2, fn2, exact2) == (1, 1, 1, False)
