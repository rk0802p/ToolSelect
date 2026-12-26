"""Deterministic tests for Phase 9 OOD detection, selective prediction & decision policy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from toolselect.cli import main as cli_main
from toolselect.evaluation import ScoreKind
from toolselect.ood import (
    OODError,
    ReferenceSimilarityIndex,
    compute_category_ood_diagnostics,
    compute_classifier_uncertainty_signals,
    compute_ood_metrics,
    fit_ood_bundle,
)
from toolselect.phase9_experiments import _enforce_policy_authorization
from toolselect.policy import (
    DecisionType,
    PolicyError,
    PolicyThresholds,
    compute_risk_coverage_curve,
    compute_selective_metrics,
    decide_single,
    load_policy_artifact,
    save_policy_artifact,
)


def _make_synthetic_dataset(seed: int = 42):
    rng = np.random.default_rng(seed)
    classes = ["tool_a", "tool_b", "tool_c"]
    n_sup = 60
    n_ood = 30
    texts = []
    labels = []
    groups = []
    embs = []
    for i in range(n_sup):
        ci = i % 3
        vec = np.zeros(8, dtype=np.float32)
        vec[ci] = 1.0
        vec += rng.normal(0.0, 0.08, size=8).astype(np.float32)
        vec /= np.linalg.norm(vec)
        texts.append(f"perform {classes[ci]} operation item {i}")
        labels.append(classes[ci])
        groups.append(f"grp_{i // 3}")
        embs.append(vec)
    sup_embs = np.vstack(embs)
    ood_embs = rng.normal(0.0, 1.0, size=(n_ood, 8)).astype(np.float32)
    ood_embs /= np.linalg.norm(ood_embs, axis=1, keepdims=True)
    ood_texts = [f"completely unrelated query banana galaxy {i}" for i in range(n_ood)]
    return classes, texts, labels, groups, sup_embs, ood_texts, ood_embs


def test_uncertainty_signals_and_energy_compatibility() -> None:
    probs = np.array([[0.90, 0.06, 0.04], [0.40, 0.35, 0.25]], dtype=np.float64)
    raw = np.array([[4.0, 1.0, 0.5], [1.0, 0.8, 0.5]], dtype=np.float64)

    mat, names = compute_classifier_uncertainty_signals(
        raw_scores=raw,
        calibrated_probs=probs,
        score_kind=ScoreKind.RAW_LOGIT,
        temperature=1.0,
        energy_compatible=True,
    )
    assert mat.shape == (2, 6)
    assert "energy_score" in names
    assert "raw_top1_score" in names
    # Higher confidence row has higher max_prob, margin, neg_entropy, and energy.
    assert mat[0, 0] > mat[1, 0]
    assert mat[0, 1] > mat[1, 1]
    assert mat[0, 2] > mat[1, 2]
    assert mat[0, 4] > mat[1, 4]

    # Incompatible score kind must fail loudly when energy_compatible=True.
    with pytest.raises(OODError, match="raw_logit or decision_function"):
        compute_classifier_uncertainty_signals(
            raw_scores=probs,
            calibrated_probs=probs,
            score_kind=ScoreKind.PROBABILITY_UNCALIBRATED,
            energy_compatible=True,
        )


def test_uncertainty_rejects_non_finite() -> None:
    probs = np.array([[0.8, np.nan, 0.2]])
    raw = np.array([[2.0, 0.0, 0.5]])
    with pytest.raises(OODError, match="NaN or infinite"):
        compute_classifier_uncertainty_signals(
            raw_scores=raw,
            calibrated_probs=probs,
            score_kind=ScoreKind.RAW_LOGIT,
        )


def test_reference_index_leave_one_group_out() -> None:
    classes, texts, labels, groups, sup_embs, _ood_texts, _ood_embs = _make_synthetic_dataset()
    idx = ReferenceSimilarityIndex.fit(
        texts=texts,
        labels=labels,
        group_ids=groups,
        classes=classes,
        minilm_embeddings=sup_embs,
        use_sparse=True,
        use_minilm=True,
        knn_k=3,
    )
    sim_self, names = idx.transform(
        texts=texts[:3],
        minilm_embeddings=sup_embs[:3],
        query_group_ids=groups[:3],
        leave_one_group_out=False,
    )
    sim_logo, _ = idx.transform(
        texts=texts[:3],
        minilm_embeddings=sup_embs[:3],
        query_group_ids=groups[:3],
        leave_one_group_out=True,
    )
    max_col = names.index("minilm_max_sim")
    assert np.allclose(sim_self[:, max_col], 1.0, atol=1e-5)
    assert np.all(sim_logo[:, max_col] < 0.999)


def test_fit_ood_bundle_and_metrics() -> None:
    rng = np.random.default_rng(7)
    classes, texts, labels, groups, sup_embs, ood_texts, ood_embs = _make_synthetic_dataset()
    idx = ReferenceSimilarityIndex.fit(
        texts=texts,
        labels=labels,
        group_ids=groups,
        classes=classes,
        minilm_embeddings=sup_embs,
        use_sparse=False,
        use_minilm=True,
        knn_k=3,
    )
    all_texts = texts + ood_texts
    all_embs = np.vstack([sup_embs, ood_embs])
    sim, sim_names = idx.transform(
        texts=all_texts,
        minilm_embeddings=all_embs,
        query_group_ids=groups + [f"ood_{i}" for i in range(len(ood_texts))],
        leave_one_group_out=True,
    )
    sup_probs = np.tile(np.array([[0.88, 0.08, 0.04]]), (len(texts), 1))
    ood_probs = np.tile(np.array([[0.42, 0.32, 0.26]]), (len(ood_texts), 1))
    probs = np.vstack([sup_probs, ood_probs]) + rng.normal(0.0, 0.01, size=(len(all_texts), 3))
    probs = np.clip(probs, 0.01, 0.99)
    probs /= probs.sum(axis=1, keepdims=True)
    unc, unc_names = compute_classifier_uncertainty_signals(
        raw_scores=probs,
        calibrated_probs=probs,
        score_kind=ScoreKind.PROBABILITY_UNCALIBRATED,
    )
    x = np.column_stack([unc, sim])
    y = np.array([1] * len(texts) + [0] * len(ood_texts), dtype=np.int64)
    lt = ["single_tool"] * len(texts) + ["unsupported"] * len(ood_texts)
    bundle = fit_ood_bundle(
        train_features=x,
        feature_names=unc_names + sim_names,
        y_train_supported=y,
        train_label_types=lt,
        train_minilm_supported=sup_embs,
        seed=42,
    )
    scores = bundle.score_all(x, minilm_embeddings=all_embs)
    assert "ood_lr_full" in scores
    assert "ood_iforest_minilm" in scores
    assert "hybrid_zscore_conf_sim" in scores

    m = compute_ood_metrics(y, scores["ood_lr_full"], n_bootstrap=60, bootstrap_seed=42)
    assert "supported=1" in m["positive_class_orientation"]
    assert m["auroc"] > 0.95
    cat = compute_category_ood_diagnostics(lt, scores["ood_lr_full"], threshold=0.5)
    assert set(cat.keys()) == {"single_tool", "unsupported"}


def test_decide_single_all_policy_branches() -> None:
    classes = ["finance.search_invoices", "commerce.get_order", "support.search_tickets"]
    thresholds = PolicyThresholds(
        primary_ood_signal="ood_lr_full",
        ood_threshold=0.5,
        min_confidence_threshold=0.4,
        clarify_margin_threshold=0.15,
        conservative_missing_args=True,
    )

    # 1) OOD below threshold -> abstain
    d_ood = decide_single(
        calibrated_probs=np.array([0.85, 0.10, 0.05]),
        raw_scores=np.array([2.0, 0.2, -0.5]),
        score_kind="decision_function",
        classes=classes,
        ood_scores={"ood_lr_full": 0.20},
        thresholds=thresholds,
        model_version="m1",
        policy_version="p1",
    )
    assert d_ood.decision_type == DecisionType.ABSTAIN
    assert d_ood.selected_tool is None
    assert d_ood.execution_authorized is False

    # 2) Low calibrated confidence -> abstain
    d_conf = decide_single(
        calibrated_probs=np.array([0.36, 0.34, 0.30]),
        raw_scores=np.array([0.5, 0.4, 0.3]),
        score_kind="decision_function",
        classes=classes,
        ood_scores={"ood_lr_full": 0.80},
        thresholds=thresholds,
        model_version="m1",
        policy_version="p1",
    )
    assert d_conf.decision_type == DecisionType.ABSTAIN
    assert d_conf.reason_code == "low_calibrated_confidence"

    # 3) Low top1-top2 margin -> clarify
    d_clar = decide_single(
        calibrated_probs=np.array([0.52, 0.43, 0.05]),
        raw_scores=np.array([1.1, 0.9, -0.5]),
        score_kind="decision_function",
        classes=classes,
        ood_scores={"ood_lr_full": 0.85},
        thresholds=thresholds,
        model_version="m1",
        policy_version="p1",
    )
    assert d_clar.decision_type == DecisionType.CLARIFY
    assert d_clar.selected_tool is None

    # 4) Missing arguments hint -> needs_arguments (never auto-executable)
    d_miss = decide_single(
        calibrated_probs=np.array([0.90, 0.06, 0.04]),
        raw_scores=np.array([2.5, 0.1, -0.4]),
        score_kind="decision_function",
        classes=classes,
        ood_scores={"ood_lr_full": 0.92},
        thresholds=thresholds,
        model_version="m1",
        policy_version="p1",
        is_missing_arguments_hint=True,
    )
    assert d_miss.decision_type == DecisionType.NEEDS_ARGUMENTS
    assert d_miss.selected_tool == "finance.search_invoices"
    assert d_miss.execution_authorized is False

    # 5) Confident route -> route (still execution_authorized=False)
    d_route = decide_single(
        calibrated_probs=np.array([0.90, 0.06, 0.04]),
        raw_scores=np.array([2.5, 0.1, -0.4]),
        score_kind="decision_function",
        classes=classes,
        ood_scores={"ood_lr_full": 0.92},
        thresholds=thresholds,
        model_version="m1",
        policy_version="p1",
    )
    assert d_route.decision_type == DecisionType.ROUTE
    assert d_route.selected_tool == "finance.search_invoices"
    assert d_route.execution_authorized is False


def test_selective_metrics_and_risk_coverage_curve() -> None:
    y_sup = np.array([1, 1, 1, 1, 0, 0], dtype=np.int64)
    gold = ["a", "b", "a", "b", None, None]
    pred = ["a", "b", "b", "b", "a", "b"]
    cal_probs = np.array(
        [
            [0.95, 0.05],
            [0.90, 0.10],
            [0.55, 0.45],
            [0.80, 0.20],
            [0.40, 0.60],
            [0.51, 0.49],
        ]
    )
    ood_scores = np.array([0.95, 0.90, 0.60, 0.85, 0.20, 0.30])
    thresholds = PolicyThresholds(
        primary_ood_signal="s",
        ood_threshold=0.50,
        min_confidence_threshold=0.50,
        clarify_margin_threshold=0.15,
    )
    m = compute_selective_metrics(
        y_supported=y_sup,
        gold_tools=gold,
        pred_tools=pred,
        cal_probs=cal_probs,
        ood_scores=ood_scores,
        thresholds=thresholds,
        label_types=[
            "single_tool",
            "single_tool",
            "single_tool",
            "single_tool",
            "unsupported",
            "unsupported",
        ],
    )
    assert m["n_accepted"] == 3
    assert m["selective_accuracy"] == pytest.approx(1.0)
    assert m["unsupported_acceptance_rate_far"] == pytest.approx(0.0)
    assert m["supported_clarify_rate"] == pytest.approx(0.25)

    rc = compute_risk_coverage_curve(
        y_supported=y_sup,
        gold_tools=gold,
        pred_tools=pred,
        scores=ood_scores,
    )
    assert 0.0 <= rc["aurc"] <= 1.0
    assert rc["risk_at_coverage"]["0.50"] == pytest.approx(0.0)


def test_policy_artifact_checksum_and_hash_guards(tmp_path: Path) -> None:
    classes, texts, labels, groups, sup_embs, ood_texts, _ood_embs = _make_synthetic_dataset()
    idx = ReferenceSimilarityIndex.fit(
        texts=texts,
        labels=labels,
        group_ids=groups,
        classes=classes,
        minilm_embeddings=sup_embs,
        use_sparse=False,
        use_minilm=True,
        knn_k=3,
    )
    x = np.vstack([np.ones((len(texts), 2)), np.zeros((len(ood_texts), 2))])
    y = np.array([1] * len(texts) + [0] * len(ood_texts), dtype=np.int64)
    bundle = fit_ood_bundle(
        train_features=x,
        feature_names=("max_calibrated_prob", "top1_top2_margin"),
        y_train_supported=y,
        train_label_types=["single_tool"] * len(texts) + ["unsupported"] * len(ood_texts),
        train_minilm_supported=None,
    )
    meta = {
        "candidate_id": "unit_test_cand",
        "dataset_hash": "abc123",
        "catalog_hash": "def456",
        "thresholds": PolicyThresholds(
            primary_ood_signal="ood_lr_full",
            ood_threshold=0.5,
            min_confidence_threshold=0.0,
            clarify_margin_threshold=0.1,
        ).to_dict(),
    }
    p = save_policy_artifact(
        output_dir=tmp_path,
        metadata=meta,
        ood_bundle=bundle,
        ref_index=idx,
    )
    raw, t, _b, _r = load_policy_artifact(
        p, expected_dataset_hash="abc123", expected_catalog_hash="def456"
    )
    assert raw["candidate_id"] == "unit_test_cand"
    assert t.ood_threshold == pytest.approx(0.5)

    with pytest.raises(PolicyError, match="Dataset hash mismatch"):
        load_policy_artifact(p, expected_dataset_hash="wrong_hash")

    # Tamper with policy.json -> checksum must fail.
    bad = json.loads(p.read_text(encoding="utf-8"))
    bad["candidate_id"] = "tampered"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(PolicyError, match="checksum mismatch"):
        load_policy_artifact(p)


def test_policy_split_authorization_and_cli_guards(tmp_path: Path) -> None:
    with pytest.raises(PolicyError, match="strictly sealed"):
        _enforce_policy_authorization("test", allow_policy=True, authorization_reason="attempt")
    with pytest.raises(PolicyError, match="strictly sealed"):
        _enforce_policy_authorization(
            "pilot_test", allow_policy=True, authorization_reason="attempt"
        )
    with pytest.raises(PolicyError, match="allow_policy=True"):
        _enforce_policy_authorization("policy", allow_policy=False, authorization_reason=None)

    assert cli_main(["ood-fit", "--config", "configs/ood_policy_v1_3.yaml"]) == 1
    assert cli_main(["policy-inspect", "--artifact", str(tmp_path / "missing.json")]) == 1


def test_cross_fit_policy_thresholds_records_exact_counts() -> None:
    from toolselect.policy import cross_fit_policy_thresholds

    rng = np.random.default_rng(123)
    n_sup, n_ood = 30, 20
    n = n_sup + n_ood
    y_sup = np.array([1] * n_sup + [0] * n_ood, dtype=np.int64)
    gold = ["a"] * n_sup + [None] * n_ood
    pred = ["a"] * n_sup + ["a"] * n_ood
    cal_probs = np.tile(np.array([[0.90, 0.06, 0.04]]), (n, 1))
    ood_scores = np.concatenate(
        [
            rng.uniform(0.65, 0.99, size=n_sup),
            rng.uniform(0.05, 0.60, size=n_ood),
        ]
    )
    groups = [f"g_{i // 2}" for i in range(n)]
    label_types = ["single_tool"] * n_sup + ["unsupported"] * n_ood

    _thresholds, cf, tuned = cross_fit_policy_thresholds(
        y_supported=y_sup,
        gold_tools=gold,
        pred_tools=pred,
        cal_probs=cal_probs,
        ood_scores=ood_scores,
        primary_ood_signal="neg_entropy",
        group_ids=groups,
        label_types=label_types,
        max_far=0.10,
        n_folds=5,
        seed=42,
    )
    assert cf["n_total"] == n
    assert cf["n_supported"] == n_sup
    assert cf["n_non_supported"] == n_ood
    assert cf["n_accepted"] == cf["n_accepted_supported"] + cf["n_accepted_non_supported"]
    assert cf["n_accepted_supported"] == (
        cf["n_accepted_correct"] + cf["n_accepted_wrong_supported"]
    )
    assert cf["n_non_supported"] == (
        cf["n_accepted_non_supported"] + cf["n_rejected_non_supported"]
    )
    assert tuned["n_total"] == n


def test_load_policy_artifact_rejects_corrupted_json_and_missing_companion(tmp_path: Path) -> None:
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(PolicyError, match="Corrupted policy artifact JSON"):
        load_policy_artifact(bad_json)

    classes, texts, labels, groups, sup_embs, ood_texts, _ood_embs = _make_synthetic_dataset()
    idx = ReferenceSimilarityIndex.fit(
        texts=texts,
        labels=labels,
        group_ids=groups,
        classes=classes,
        minilm_embeddings=sup_embs,
        use_sparse=False,
        use_minilm=True,
        knn_k=3,
    )
    x = np.vstack([np.ones((len(texts), 2)), np.zeros((len(ood_texts), 2))])
    y = np.array([1] * len(texts) + [0] * len(ood_texts), dtype=np.int64)
    bundle = fit_ood_bundle(
        train_features=x,
        feature_names=("max_calibrated_prob", "top1_top2_margin"),
        y_train_supported=y,
        train_label_types=["single_tool"] * len(texts) + ["unsupported"] * len(ood_texts),
        train_minilm_supported=None,
    )
    meta = {
        "candidate_id": "missing_companion_test",
        "dataset_hash": "abc123",
        "catalog_hash": "def456",
        "thresholds": PolicyThresholds(
            primary_ood_signal="ood_lr_full",
            ood_threshold=0.5,
            min_confidence_threshold=0.0,
            clarify_margin_threshold=0.1,
        ).to_dict(),
    }
    out_dir = tmp_path / "art"
    p = save_policy_artifact(output_dir=out_dir, metadata=meta, ood_bundle=bundle, ref_index=idx)
    (out_dir / "ood_bundle.joblib").unlink()
    with pytest.raises(PolicyError, match="Missing companion policy artifact file"):
        load_policy_artifact(p)
