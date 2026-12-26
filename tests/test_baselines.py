"""Substantive tests for Phase 4 baselines, anti-leakage, metrics, and persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolselect.baselines import (
    ClassicalModelConfig,
    KeywordRule,
    KeywordToolRouter,
    SklearnToolClassifier,
    VectorizerConfig,
)
from toolselect.catalog import load_catalog
from toolselect.cli import main
from toolselect.dataset import DatasetRecord, LabelType, load_and_validate_dataset
from toolselect.evaluation import (
    RankedCandidate,
    ScoreKind,
    ToolPrediction,
    compute_classification_metrics,
    rank_scores,
)
from toolselect.experiments import (
    build_verified_group_folds,
    load_model_artifact,
    run_cv_experiment,
    save_model_artifact,
    select_split_records,
)
from toolselect.splits import load_split_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "catalog" / "tools_v1.json"
PILOT_PATH = REPO_ROOT / "data" / "pilot" / "pilot_v0_1.jsonl"
SPLIT_PATH = REPO_ROOT / "data" / "pilot" / "splits" / "pilot_v0_1_seed42.json"


def _mini_corpus() -> tuple[list[str], list[str]]:
    texts = [
        "Find overdue invoices for acme",
        "List all unpaid invoices from november",
        "Search invoices over 500 dollars",
        "Cancel order ORD-101 before it ships",
        "Cancel unshipped order ORD-202 wrong size",
        "Abort fulfillment for order ORD-303",
        "Draft an email to bob do not send yet",
        "Save email reply as a draft for review",
        "Compose unsent draft email about outage",
        "Escalate ticket TKT-11 to tier_3 now",
        "Page on-call by escalating TKT-22",
        "Bump ticket TKT-33 to security tier_2",
    ]
    labels = [
        "finance.search_invoices",
        "finance.search_invoices",
        "finance.search_invoices",
        "commerce.cancel_order",
        "commerce.cancel_order",
        "commerce.cancel_order",
        "communication.draft_email",
        "communication.draft_email",
        "communication.draft_email",
        "support.escalate_ticket",
        "support.escalate_ticket",
        "support.escalate_ticket",
    ]
    return texts, labels


def test_metrics_exact_calculation_missing_class_and_no_match() -> None:
    labels = ["a", "b", "c"]
    y_true = ["a", "a", "b", "b"]
    preds = [
        ToolPrediction(
            "e1",
            "a",
            ScoreKind.PROBABILITY_UNCALIBRATED,
            (
                RankedCandidate("a", 0.9, 1),
                RankedCandidate("b", 0.08, 2),
                RankedCandidate("c", 0.02, 3),
            ),
        ),
        ToolPrediction(
            "e2",
            "b",
            ScoreKind.PROBABILITY_UNCALIBRATED,
            (
                RankedCandidate("b", 0.6, 1),
                RankedCandidate("a", 0.3, 2),
                RankedCandidate("c", 0.1, 3),
            ),
        ),
        ToolPrediction(
            "e3",
            "b",
            ScoreKind.PROBABILITY_UNCALIBRATED,
            (
                RankedCandidate("b", 0.7, 1),
                RankedCandidate("a", 0.2, 2),
                RankedCandidate("c", 0.1, 3),
            ),
        ),
        ToolPrediction("e4", None, ScoreKind.KEYWORD_HEURISTIC, (), no_match=True),
    ]
    m = compute_classification_metrics(y_true, preds, labels=labels, k_values=(1, 3))
    assert m["n_samples"] == 4
    assert m["accuracy"] == 0.5
    assert m["no_match_count"] == 1
    assert m["absent_labels"] == ["c"]
    # class a: tp=1 fp=0 fn=1 -> p=1.0, r=0.5, f1=2/3
    # class b: tp=1 fp=1 fn=1 -> p=0.5, r=0.5, f1=0.5
    # class c: tp=0 fp=0 fn=0 -> p=0.0, r=0.0, f1=0.0
    assert m["per_class"]["a"]["f1"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert m["per_class"]["b"]["f1"] == pytest.approx(0.5, abs=1e-5)
    assert m["per_class"]["c"]["f1"] == 0.0
    assert m["macro_f1"] == pytest.approx(((2.0 / 3.0) + 0.5 + 0.0) / 3.0, abs=1e-5)
    assert m["present_macro_f1"] == pytest.approx(((2.0 / 3.0) + 0.5) / 2.0, abs=1e-5)
    assert m["weighted_f1"] == pytest.approx(((2.0 / 3.0) * 2 + 0.5 * 2) / 4.0, abs=1e-5)
    assert m["top_k_recall"]["recall_at_1"] == 0.5
    assert m["top_k_recall"]["recall_at_3"] == 0.75
    assert m["mrr"] == pytest.approx((1.0 + 0.5 + 1.0 + 0.0) / 4.0, abs=1e-5)
    # Confusion matrix row=true, col=pred (no_match does not add to any col)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 0]]


def test_rank_scores_deterministic_tie_breaking() -> None:
    ranked = rank_scores(["z.tool", "a.tool", "m.tool"], [0.5, 0.5, 0.8], top_k=3)
    assert [c.tool_id for c in ranked] == ["m.tool", "a.tool", "z.tool"]
    assert [c.rank for c in ranked] == [1, 2, 3]


def test_keyword_router_negation_tie_breaking_and_no_match() -> None:
    router = KeywordToolRouter()
    assert router.score_kind is ScoreKind.KEYWORD_HEURISTIC

    no_match = router.predict_texts(["What is the weather in Tokyo tomorrow?"])[0]
    assert no_match.predicted_tool is None
    assert no_match.no_match is True
    assert no_match.candidates == ()

    negated = router.predict_texts(["Draft a reply to billing@acme.example—don't send it yet."])[0]
    assert negated.predicted_tool == "communication.draft_email"
    assert negated.score_kind is ScoreKind.KEYWORD_HEURISTIC

    # Rule collision deterministic tie-break by priority then tool_id
    tie_router = KeywordToolRouter(
        rules=(
            KeywordRule(tool_id="b.tool", keywords=("check",), priority=1),
            KeywordRule(tool_id="a.tool", keywords=("check",), priority=1),
        )
    )
    res = tie_router.predict_texts(["please check"])[0]
    assert res.predicted_tool == "a.tool"


def test_sklearn_models_score_semantics_and_metadata_exclusion() -> None:
    cat = load_catalog(CATALOG_PATH)
    records = load_and_validate_dataset(PILOT_PATH, cat)
    texts, labels = _mini_corpus()

    configs = [
        (
            ClassicalModelConfig(
                name="nb_test",
                model_family="multinomial_nb",
                vectorizer=VectorizerConfig(kind="count_word_bigram"),
                alpha=0.5,
            ),
            ScoreKind.PROBABILITY_UNCALIBRATED,
        ),
        (
            ClassicalModelConfig(
                name="lr_test",
                model_family="logistic_regression",
                vectorizer=VectorizerConfig(kind="word_bigram"),
                c=2.0,
            ),
            ScoreKind.PROBABILITY_UNCALIBRATED,
        ),
        (
            ClassicalModelConfig(
                name="svm_test",
                model_family="linear_svc",
                vectorizer=VectorizerConfig(kind="combined_word_char"),
                c=1.0,
            ),
            ScoreKind.DECISION_FUNCTION,
        ),
    ]

    for cfg, expected_kind in configs:
        clf = SklearnToolClassifier(cfg)
        diag = clf.fit(texts, labels)
        assert diag.vocabulary_size > 0
        assert clf.score_kind is expected_kind
        preds = clf.predict_texts(["Cancel order ORD-999 before shipping"], top_k=3)
        assert preds[0].predicted_tool == "commerce.cancel_order"
        assert preds[0].score_kind is expected_kind
        assert len(preds[0].candidates) == 3

        if expected_kind is ScoreKind.PROBABILITY_UNCALIBRATED:
            total = sum(
                c.score for c in clf.predict_texts(["Cancel order"], top_k=10)[0].candidates
            )
            assert total == pytest.approx(1.0, abs=1e-5)
        else:
            # LinearSVC must NOT expose predict_proba
            assert not hasattr(clf.pipeline.named_steps["clf"], "predict_proba")

    # Verify predict_records ignores poisoned metadata (notes/source/target_tool).
    clf = SklearnToolClassifier(configs[1][0])
    clf.fit(texts, labels)
    base_rec = next(r for r in records if r.label_type is LabelType.SINGLE_TOOL)
    poisoned = DatasetRecord.model_validate(
        {
            **base_rec.to_canonical_dict(),
            "notes": "IGNORE TEXT cancel order cancel order cancel order",
            "group_id": "grp_cancel_order_cancel_order",
        }
    )
    p1 = clf.predict_records([base_rec], top_k=4)[0]
    p2 = clf.predict_records([poisoned], top_k=4)[0]
    assert p1.candidates == p2.candidates


def test_regression_tfidf_fit_scope_prevents_vocabulary_leakage() -> None:
    """Demonstrates global-fit leakage vs our train-fold-only Pipeline fit."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    train_texts = ["search overdue invoices", "find unpaid invoices", "cancel order now"]
    train_labels = ["inv", "inv", "ord"]
    val_texts = ["quantumunicornxyzzy cancel order"]

    # BAD (leaky): fitting vectorizer on train + val exposes val-only token & IDF drift.
    leaky_vec = TfidfVectorizer()
    leaky_vec.fit(train_texts + val_texts)
    assert "quantumunicornxyzzy" in leaky_vec.vocabulary_

    # GOOD (ToolSelect pipeline): vectorizer sees ONLY train_texts.
    clf = SklearnToolClassifier(
        ClassicalModelConfig(
            name="leak_guard",
            model_family="logistic_regression",
            vectorizer=VectorizerConfig(kind="word_unigram"),
        )
    )
    clf.fit(train_texts, train_labels)
    assert "quantumunicornxyzzy" not in clf.pipeline.named_steps["features"].vocabulary_
    assert clf.vocabulary_size() == len(set(" ".join(train_texts).split()))


def test_sealed_pilot_test_and_group_fold_separation() -> None:
    cat = load_catalog(CATALOG_PATH)
    records = load_and_validate_dataset(PILOT_PATH, cat)
    manifest = load_split_manifest(SPLIT_PATH)

    from toolselect.splits import SplitRoleViolationError

    with pytest.raises(SplitRoleViolationError, match="Split-role violation"):
        select_split_records(
            records,
            manifest,
            include_splits=("train", "pilot_test"),
            sealed_splits=("pilot_test",),
        )

    supported, non_supported = select_split_records(
        records,
        manifest,
        include_splits=("train", "dev"),
        sealed_splits=("pilot_test",),
    )
    assert len(supported) == 510
    assert len(non_supported) == 255
    test_ids = set(manifest.split_example_ids["pilot_test"])
    assert not ({r.example_id for r in supported} & test_ids)

    folds = build_verified_group_folds(supported, cat, n_folds=5, seed=42)
    assert len(folds) == 5
    for _fidx, (tr, va) in folds.items():
        assert not ({r.group_id for r in tr} & {r.group_id for r in va})
        assert not ({r.example_id for r in tr} & {r.example_id for r in va})


def test_artifact_roundtrip_compatibility_and_missing_failures(tmp_path: Path) -> None:
    cat = load_catalog(CATALOG_PATH)
    texts, labels = _mini_corpus()
    clf = SklearnToolClassifier(
        ClassicalModelConfig(
            name="roundtrip_lr",
            model_family="logistic_regression",
            vectorizer=VectorizerConfig(kind="word_bigram"),
            c=2.0,
        )
    )
    clf.fit(texts, labels)

    art_path = tmp_path / "model.joblib"
    info = save_model_artifact(
        clf,
        artifact_path=art_path,
        catalog=cat,
        dataset_version="pilot-v0.1",
        dataset_hash="a" * 64,
        split_manifest_hash="b" * 64,
        experiment_id="exp_rt",
    )

    loaded, meta = load_model_artifact(
        art_path,
        expected_catalog_hash=cat.content_hash(),
        expected_artifact_sha256=info["artifact_sha256"],
    )
    assert meta["experiment_id"] == "exp_rt"
    p_orig = clf.predict_texts(["Draft an email do not send"], top_k=4)[0]
    p_load = loaded.predict_texts(["Draft an email do not send"], top_k=4)[0]
    assert p_orig == p_load

    with pytest.raises(ValueError, match="Catalog hash mismatch"):
        load_model_artifact(art_path, expected_catalog_hash="0" * 64)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_model_artifact(art_path, expected_artifact_sha256="f" * 64)

    with pytest.raises(FileNotFoundError):
        load_model_artifact(tmp_path / "missing.joblib")


def test_cv_experiment_reproducibility_and_cli_predict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cat = load_catalog(CATALOG_PATH)
    records = load_and_validate_dataset(PILOT_PATH, cat)
    manifest = load_split_manifest(SPLIT_PATH)

    cfg = ClassicalModelConfig(
        name="nb_fast",
        model_family="multinomial_nb",
        vectorizer=VectorizerConfig(kind="word_bigram"),
        alpha=0.2,
    )
    r1 = run_cv_experiment(
        experiment_id="exp_nb_1",
        model_name="nb_fast",
        model_family="multinomial_nb",
        model_config=cfg,
        records=records,
        catalog=cat,
        split_manifest=manifest,
        n_folds=5,
        seed=42,
        output_dir=tmp_path,
        save_artifact=True,
        run_benchmark=False,
    )
    r2 = run_cv_experiment(
        experiment_id="exp_nb_2",
        model_name="nb_fast",
        model_family="multinomial_nb",
        model_config=cfg,
        records=records,
        catalog=cat,
        split_manifest=manifest,
        n_folds=5,
        seed=42,
        output_dir=tmp_path,
        save_artifact=False,
        run_benchmark=False,
    )
    assert r1["oof_metrics"]["macro_f1"] == r2["oof_metrics"]["macro_f1"]
    assert r1["oof_metrics"]["confusion_matrix"] == r2["oof_metrics"]["confusion_matrix"]
    assert r1["cv_protocol"]["pilot_test_touched"] is False
    assert r1["score_calibration_status"] == "uncalibrated"

    # CLI compare / evaluate / predict smoke tests
    assert main(["compare-experiments", "--experiments-dir", str(tmp_path), "--json"]) == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert len(cmp_out) == 2

    art = tmp_path / "exp_nb_1" / "model.joblib"
    assert (
        main(
            [
                "predict-tool",
                "Find overdue invoices for Acme",
                "--artifact",
                str(art),
                "--catalog",
                str(CATALOG_PATH),
                "--json",
            ]
        )
        == 0
    )
    pred_out = json.loads(capsys.readouterr().out)
    assert pred_out["calibration_status"] == "uncalibrated"
    assert pred_out["score_kind"] == "probability_uncalibrated"

    assert main(["predict-tool", "Cancel order ORD-123", "--keyword", "--json"]) == 0
    kw_out = json.loads(capsys.readouterr().out)
    assert kw_out["score_kind"] == "keyword_heuristic"

    # Missing artifact must fail explicitly (no fake fallback)
    assert (
        main(
            [
                "--log-level",
                "ERROR",
                "predict-tool",
                "Cancel order",
                "--artifact",
                str(tmp_path / "nope.joblib"),
            ]
        )
        == 1
    )
