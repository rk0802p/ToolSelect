"""Deterministic unit & regression tests for Phase 8 confidence calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from toolselect.calibration import (
    CalibrationError,
    CalibratorType,
    FittedCalibrator,
    compute_brier_score,
    compute_ece_summary,
    compute_nll,
    fit_calibrator,
    load_calibrator_artifact,
    render_reliability_diagram_svg,
    save_calibrator_artifact,
    stable_softmax,
    summarize_non_supported_confidence,
    transform_scores,
    validate_probabilities,
    verify_ranking_preservation,
)
from toolselect.evaluation import ScoreKind
from toolselect.phase8_experiments import _enforce_calibration_authorization


def test_stable_softmax_extreme_logits_and_normalization() -> None:
    logits = np.array([[1000.0, 999.0, 998.0], [-1e6, -1e6 + 2.0, -1e6 + 1.0]])
    probs = stable_softmax(logits, temperature=1.0)
    validate_probabilities(probs)
    assert probs.shape == (2, 3)
    assert probs[0, 0] > probs[0, 1] > probs[0, 2]
    assert probs[1, 1] > probs[1, 2] > probs[1, 0]


@pytest.mark.parametrize("bad_temp", [0.0, -1.5, float("nan"), float("inf")])
def test_stable_softmax_rejects_invalid_temperature(bad_temp: float) -> None:
    with pytest.raises(CalibrationError, match="temperature"):
        stable_softmax(np.array([[1.0, 2.0]]), temperature=bad_temp)


def test_stable_softmax_rejects_non_finite_scores() -> None:
    with pytest.raises(CalibrationError, match="NaN or infinite"):
        stable_softmax(np.array([[1.0, float("nan")]]))


def test_score_kind_compatibility_enforced() -> None:
    scores = np.array([[0.8, 0.2], [0.3, 0.7]])
    y = np.array([0, 1])

    with pytest.raises(CalibrationError, match="not valid for score_kind"):
        fit_calibrator(
            scores,
            y,
            score_kind=ScoreKind.RAW_LOGIT,
            method=CalibratorType.TEMPERATURE_SCALING_LOGP,
        )
    with pytest.raises(CalibrationError, match="not valid for score_kind"):
        fit_calibrator(
            scores,
            y,
            score_kind=ScoreKind.PROBABILITY_UNCALIBRATED,
            method=CalibratorType.PLATT_SIGMOID_SHARED,
        )
    with pytest.raises(CalibrationError, match="not valid for score_kind"):
        fit_calibrator(
            scores,
            y,
            score_kind=ScoreKind.DECISION_FUNCTION,
            method=CalibratorType.IDENTITY_PROBABILITY,
        )


def test_temperature_scaling_recovers_overconfidence_and_preserves_ranking() -> None:
    rng = np.random.default_rng(123)
    n, k = 300, 4
    true_logits = rng.normal(0.0, 1.2, size=(n, k))
    probs_true = stable_softmax(true_logits, temperature=1.0)
    y = np.array([rng.choice(k, p=p) for p in probs_true], dtype=np.int64)
    # Artificially inflate logits by 3x (overconfident)
    overconf_logits = true_logits * 3.0

    ref_nll = compute_nll(stable_softmax(overconf_logits), y)
    cal = fit_calibrator(
        overconf_logits,
        y,
        score_kind=ScoreKind.RAW_LOGIT,
        method=CalibratorType.TEMPERATURE_SCALING,
    )
    cal_probs = transform_scores(overconf_logits, cal)
    cal_nll = compute_nll(cal_probs, y)

    assert cal.params["temperature"] > 1.5
    assert cal_nll < ref_nll
    ranking = verify_ranking_preservation(overconf_logits, cal_probs, top_k=4)
    assert ranking["top1_preserved"] is True
    assert ranking["topk_exact_rate"] == 1.0


def test_svm_platt_and_temperature_scaling_deterministic() -> None:
    rng = np.random.default_rng(7)
    n, k = 200, 5
    y = rng.integers(0, k, size=n)
    margins = rng.normal(-0.5, 0.4, size=(n, k))
    margins[np.arange(n), y] += 1.2

    cal_t = fit_calibrator(
        margins,
        y,
        score_kind=ScoreKind.DECISION_FUNCTION,
        method=CalibratorType.TEMPERATURE_SCALING,
    )
    p1 = transform_scores(margins, cal_t)
    p2 = transform_scores(margins, cal_t)
    np.testing.assert_array_equal(p1, p2)
    validate_probabilities(p1)

    cal_p = fit_calibrator(
        margins,
        y,
        score_kind=ScoreKind.DECISION_FUNCTION,
        method=CalibratorType.PLATT_SIGMOID_SHARED,
    )
    assert cal_p.params["a"] > 0.0
    validate_probabilities(transform_scores(margins, cal_p))


def test_nll_brier_and_ece_exact_values() -> None:
    # 2 samples, 2 classes: exact hand-verified values
    probs = np.array([[0.8, 0.2], [0.4, 0.6]])
    y = np.array([0, 1])

    expected_nll = -(math.log(0.8) + math.log(0.6)) / 2.0
    assert math.isclose(compute_nll(probs, y), expected_nll, rel_tol=1e-9)

    expected_brier = ((0.2**2 + 0.2**2) + (0.4**2 + 0.4**2)) / 2.0
    assert math.isclose(compute_brier_score(probs, y), expected_brier, rel_tol=1e-9)

    ece_summary = compute_ece_summary(probs, y, n_bins=5, strategy="uniform")
    # Sample 0: conf=0.8 acc=1.0 gap=0.2; Sample 1: conf=0.6 acc=1.0 gap=0.4 -> ECE=0.3
    assert math.isclose(ece_summary["ece"], 0.3, abs_tol=1e-6)
    assert math.isclose(ece_summary["mce"], 0.4, abs_tol=1e-6)


def test_calibrator_artifact_save_load_and_rejection(tmp_path: Path) -> None:
    cal = FittedCalibrator(
        method=CalibratorType.TEMPERATURE_SCALING,
        score_kind=ScoreKind.RAW_LOGIT,
        n_classes=3,
        params={"temperature": 1.25},
        fit_n_samples=100,
        fit_nll=0.55,
    )
    labels = ["a", "b", "c"]
    meta = {
        "dataset_hash": "ds1",
        "catalog_hash": "cat1",
        "split_manifest_hash": "sp1",
        "base_model_artifact_hash": "bm1",
    }
    art_path = tmp_path / "calibrator.json"
    save_calibrator_artifact(art_path, calibrator=cal, labels=labels, metadata=meta)

    loaded, loaded_labels, _ = load_calibrator_artifact(
        art_path,
        expected_dataset_hash="ds1",
        expected_catalog_hash="cat1",
        expected_split_manifest_hash="sp1",
        expected_base_model_artifact_hash="bm1",
        expected_score_kind=ScoreKind.RAW_LOGIT,
        expected_labels=labels,
    )
    assert loaded.params["temperature"] == 1.25
    assert loaded_labels == labels

    # Stale hash rejection
    with pytest.raises(CalibrationError, match="dataset_hash"):
        load_calibrator_artifact(art_path, expected_dataset_hash="WRONG")
    # Class ordering mismatch rejection
    with pytest.raises(CalibrationError, match="Class ordering mismatch"):
        load_calibrator_artifact(art_path, expected_labels=["b", "a", "c"])
    # Missing file never falls back silently
    with pytest.raises(CalibrationError, match="not found"):
        load_calibrator_artifact(tmp_path / "missing.json")
    # Tampered checksum rejection
    raw = json.loads(art_path.read_text(encoding="utf-8"))
    raw["calibrator"]["params"]["temperature"] = 9.99
    art_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CalibrationError, match="checksum mismatch"):
        load_calibrator_artifact(art_path)


def test_calibration_split_access_guards() -> None:
    with pytest.raises(CalibrationError, match="strictly sealed"):
        _enforce_calibration_authorization(
            "test", allow_calibration=True, authorization_reason="trying anyway"
        )
    with pytest.raises(CalibrationError, match="strictly sealed"):
        _enforce_calibration_authorization(
            "policy", allow_calibration=True, authorization_reason="trying anyway"
        )
    with pytest.raises(CalibrationError, match="explicit"):
        _enforce_calibration_authorization(
            "calibration", allow_calibration=False, authorization_reason=None
        )
    _enforce_calibration_authorization(
        "calibration", allow_calibration=True, authorization_reason="authorized Phase 8"
    )


def test_non_supported_diagnostic_and_svg_rendering() -> None:
    probs = np.array([[0.7, 0.3], [0.55, 0.45]])
    diag = summarize_non_supported_confidence(probs, ["unsupported", "no_tool"])
    assert diag["n_total"] == 2
    assert set(diag["by_label_type"].keys()) == {"no_tool", "unsupported"}

    bins = compute_ece_summary(probs, np.array([0, 1]), n_bins=5)["bins"]
    svg = render_reliability_diagram_svg(
        "Test Diagram",
        bins,
        bins,
        before_label="ref",
        after_label="cal",
        before_ece=0.1,
        after_ece=0.05,
        before_nll=0.5,
        after_nll=0.4,
    )
    assert svg.startswith("<svg ")
    assert "Test Diagram" in svg
