"""Reproducible Phase 8 confidence calibration & reliability evaluation runner.

Safety & experimental integrity invariants:
- Strictly refuses sealed splits (``policy``, ``test``, ``pilot_test``).
- Requires explicit authorization flags to read the dedicated ``calibration`` split.
- Keeps base model weights frozen; never retrains or modifies Phase 5.4 / Phase 7 artifacts.
- Uses 5-fold group-aware cross-fitting (``include_template_families=True``) inside
  the supported calibration records so every evaluation prediction is out-of-fold.
- Selects the best calibration method per model using out-of-fold NLL (proper
  scoring rule) before refitting the final calibrator on all supported calibration rows.
- Reports non-supported calibration confidence strictly as descriptive diagnostics;
  never tunes OOD thresholds or abstention policies (reserved for Phase 9).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from toolselect.calibration import (
    CalibrationError,
    CalibratorType,
    FittedCalibrator,
    bootstrap_calibration_ci,
    compute_brier_score,
    compute_confidence_distribution,
    compute_ece_summary,
    compute_macro_f1_and_topk,
    compute_nll,
    compute_per_class_calibration,
    fit_calibrator,
    load_calibrator_artifact,
    render_reliability_diagram_svg,
    save_calibrator_artifact,
    summarize_non_supported_confidence,
    transform_scores,
    verify_ranking_preservation,
)
from toolselect.catalog import load_catalog
from toolselect.dataset import DatasetRecord, compute_dataset_hash, load_and_validate_dataset
from toolselect.dense import DenseSklearnClassifier
from toolselect.embeddings import load_embedding_config
from toolselect.evaluation import ScoreKind
from toolselect.experiments import (
    _measure_process_rss_mib,
    _percentile,
    load_model_artifact,
    sha256_file,
)
from toolselect.feature_cache import load_cached_embeddings
from toolselect.neural import NeuralToolClassifier
from toolselect.splits import assign_group_kfold, load_split_manifest

PHASE8_COMPARISON_SCHEMA_VERSION: Final[str] = "1.0.0"
DEFAULT_CALIBRATION_CONFIG_PATH: Final[Path] = Path("configs/calibration_v1_3.yaml")
FORBIDDEN_PHASE8_SPLITS: Final[frozenset[str]] = frozenset({"policy", "test", "pilot_test"})
SUPPORTED_LABEL_TYPES: Final[frozenset[str]] = frozenset({"single_tool", "missing_arguments"})


class CrossFitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    n_folds: int = Field(default=5, ge=2, le=10)
    seed: int = Field(default=42, ge=0)
    include_template_families: bool = True


class MetricsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    n_bins: int = Field(default=10, ge=2, le=50)
    adaptive_n_bins: int = Field(default=10, ge=2, le=50)
    min_per_class_support: int = Field(default=10, ge=1)
    n_bootstrap: int = Field(default=500, ge=50, le=5000)
    bootstrap_seed: int = Field(default=42, ge=0)
    primary_selection_metric: str = "nll"


class CalibrationCandidateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(min_length=1)
    artifact_dir: str = Field(min_length=1)
    model_kind: str = Field(pattern="^(classical_sklearn|dense_sklearn|pytorch_neural)$")
    score_kind: str
    requires_embeddings: bool
    exploratory_seed_selected: bool = False
    selection_rationale: str = Field(min_length=1)
    methods: tuple[str, ...]


class CalibrationSuiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    suite_name: str = Field(min_length=1)
    calibration_split: str = "calibration"
    sealed_splits: tuple[str, ...] = ("policy", "test", "pilot_test")
    dataset_file: str
    catalog_file: str
    split_manifest_file: str
    embeddings_config_file: str | None = None
    calibration_cache_dir: str | None = None
    output_dir: str = "artifacts/calibration_phase8"
    cross_fit: CrossFitConfig = Field(default_factory=CrossFitConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    candidates: tuple[CalibrationCandidateConfig, ...]


def load_calibration_suite_config(path: str | Path) -> CalibrationSuiteConfig:
    p = Path(path)
    if not p.is_file():
        raise CalibrationError(f"Calibration suite config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise CalibrationError(f"Calibration suite config must be a YAML mapping: {p}")
    try:
        cfg = CalibrationSuiteConfig.model_validate(data)
    except ValidationError as exc:
        raise CalibrationError(f"Invalid calibration suite config {p}:\n{exc}") from exc
    if cfg.calibration_split in FORBIDDEN_PHASE8_SPLITS:
        raise CalibrationError(
            f"Split {cfg.calibration_split!r} is strictly sealed and forbidden in Phase 8."
        )
    return cfg


def _enforce_calibration_authorization(
    split_name: str,
    *,
    allow_calibration: bool,
    authorization_reason: str | None,
) -> None:
    if split_name in FORBIDDEN_PHASE8_SPLITS:
        raise CalibrationError(
            f"Split {split_name!r} is strictly sealed in Phase 8. Access refused."
        )
    if not allow_calibration or not (authorization_reason and authorization_reason.strip()):
        raise CalibrationError(
            f"Accessing split {split_name!r} for Phase 8 requires explicit "
            "allow_calibration=True and a non-empty authorization_reason."
        )


def _hash_sorted_strings(values: Sequence[str]) -> str:
    payload = "\n".join(sorted(str(v) for v in values)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _base_model_artifact_hash(artifact_dir: Path, model_kind: str) -> tuple[str, int]:
    if model_kind in ("classical_sklearn", "dense_sklearn"):
        model_path = artifact_dir / "model.joblib"
        if not model_path.is_file():
            raise CalibrationError(f"Base model artifact missing: {model_path}")
        return sha256_file(model_path), model_path.stat().st_size
    weights_path = artifact_dir / "model" / "weights.pt"
    meta_path = artifact_dir / "model" / "model_meta.json"
    if not weights_path.is_file() or not meta_path.is_file():
        raise CalibrationError(f"Neural base model files missing under: {artifact_dir / 'model'}")
    combined = hashlib.sha256(
        (sha256_file(weights_path) + ":" + sha256_file(meta_path)).encode("ascii")
    ).hexdigest()
    return combined, weights_path.stat().st_size + meta_path.stat().st_size


def _collect_dependency_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in ("numpy", "scipy", "scikit-learn", "joblib", "torch", "onnxruntime"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _score_base_model(
    candidate: CalibrationCandidateConfig,
    *,
    sup_records: Sequence[DatasetRecord],
    non_sup_records: Sequence[DatasetRecord],
    sup_embeddings: np.ndarray | None,
    non_sup_embeddings: np.ndarray | None,
    expected_labels: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str], ScoreKind]:
    art_dir = Path(candidate.artifact_dir)
    expected_sk = ScoreKind(candidate.score_kind)

    if candidate.model_kind == "classical_sklearn":
        model, _meta = load_model_artifact(art_dir / "model.joblib")
        if model.score_kind != expected_sk:
            raise CalibrationError(
                f"Base model {candidate.id} score_kind mismatch: "
                f"got {model.score_kind.value!r}, expected {expected_sk.value!r}."
            )
        labels = [str(x) for x in model.classes_]
        if labels != list(expected_labels):
            raise CalibrationError(f"Class ordering mismatch for {candidate.id}.")
        sup_texts = [r.text for r in sup_records]
        non_texts = [r.text for r in non_sup_records]
        if expected_sk == ScoreKind.DECISION_FUNCTION:
            sup_scores = np.asarray(model.pipeline.decision_function(sup_texts), dtype=np.float64)
            non_scores = np.asarray(model.pipeline.decision_function(non_texts), dtype=np.float64)
        elif expected_sk == ScoreKind.PROBABILITY_UNCALIBRATED:
            sup_scores = np.asarray(model.pipeline.predict_proba(sup_texts), dtype=np.float64)
            non_scores = np.asarray(model.pipeline.predict_proba(non_texts), dtype=np.float64)
        else:
            raise CalibrationError(f"Unsupported classical score kind: {expected_sk.value!r}.")
        return sup_scores, non_scores, labels, model.score_kind

    if candidate.model_kind == "dense_sklearn":
        if sup_embeddings is None or non_sup_embeddings is None:
            raise CalibrationError(f"Embeddings required for dense model {candidate.id}.")
        clf = DenseSklearnClassifier.load(art_dir / "model.joblib")
        clf_sk = clf.score_kind()
        if clf_sk != expected_sk:
            raise CalibrationError(
                f"Dense model {candidate.id} score_kind mismatch: "
                f"got {clf_sk.value!r}, expected {expected_sk.value!r}."
            )
        labels = [str(x) for x in clf.labels]
        if labels != list(expected_labels):
            raise CalibrationError(f"Class ordering mismatch for {candidate.id}.")
        sup_out = clf.score_matrix(sup_embeddings)
        non_out = clf.score_matrix(non_sup_embeddings)
        sup_raw = sup_out[0] if isinstance(sup_out, tuple) else sup_out
        non_raw = non_out[0] if isinstance(non_out, tuple) else non_out
        sup_scores = np.asarray(sup_raw, dtype=np.float64)
        non_scores = np.asarray(non_raw, dtype=np.float64)
        return sup_scores, non_scores, labels, clf_sk

    if candidate.model_kind == "pytorch_neural":
        if sup_embeddings is None or non_sup_embeddings is None:
            raise CalibrationError(f"Embeddings required for neural model {candidate.id}.")
        nn_clf = NeuralToolClassifier.load(art_dir / "model")
        if expected_sk != ScoreKind.RAW_LOGIT:
            raise CalibrationError(
                f"Expected raw_logit for neural model {candidate.id}, got {expected_sk.value!r}."
            )
        labels = [str(x) for x in nn_clf.labels]
        if labels != list(expected_labels):
            raise CalibrationError(f"Class ordering mismatch for {candidate.id}.")
        sup_scores = np.asarray(nn_clf.predict_logits(sup_embeddings), dtype=np.float64)
        non_scores = np.asarray(nn_clf.predict_logits(non_sup_embeddings), dtype=np.float64)
        return sup_scores, non_scores, labels, ScoreKind.RAW_LOGIT

    raise CalibrationError(f"Unsupported model_kind: {candidate.model_kind!r}.")


def _evaluate_oof_probabilities(
    probs: np.ndarray,
    raw_scores: np.ndarray,
    y_true_idx: np.ndarray,
    labels: Sequence[str],
    metrics_cfg: MetricsConfig,
) -> dict[str, Any]:
    nll = compute_nll(probs, y_true_idx)
    brier = compute_brier_score(probs, y_true_idx)
    ece_uniform = compute_ece_summary(
        probs, y_true_idx, n_bins=metrics_cfg.n_bins, strategy="uniform"
    )
    ece_adaptive = compute_ece_summary(
        probs, y_true_idx, n_bins=metrics_cfg.adaptive_n_bins, strategy="adaptive"
    )
    cls_metrics = compute_macro_f1_and_topk(
        probs, y_true_idx, n_classes=len(labels), k_values=(1, 3, 5)
    )
    ranking = verify_ranking_preservation(raw_scores, probs, top_k=5)
    conf_dist = compute_confidence_distribution(probs)
    per_class = compute_per_class_calibration(
        probs, y_true_idx, labels, min_support=metrics_cfg.min_per_class_support
    )
    ci = bootstrap_calibration_ci(
        probs,
        y_true_idx,
        n_bins=metrics_cfg.n_bins,
        n_bootstrap=metrics_cfg.n_bootstrap,
        seed=metrics_cfg.bootstrap_seed,
    )
    return {
        "nll": round(nll, 6),
        "brier_score": round(brier, 6),
        "ece_uniform": ece_uniform,
        "ece_adaptive": ece_adaptive,
        "classification": cls_metrics,
        "ranking_preservation": ranking,
        "confidence_distribution": conf_dist,
        "per_class_calibration": per_class,
        "bootstrap_ci95": ci,
    }


def _benchmark_transform_latency(
    scores: np.ndarray, calibrator: FittedCalibrator, *, repeats: int = 200
) -> dict[str, float]:
    single = scores[:1]
    # Warm-up
    for _ in range(10):
        transform_scores(single, calibrator)
    single_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        transform_scores(single, calibrator)
        single_ms.append((time.perf_counter_ns() - t0) / 1e6)

    batch_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter_ns()
        transform_scores(scores, calibrator)
        batch_ms.append((time.perf_counter_ns() - t0) / 1e6)

    return {
        "single_mean_ms": round(sum(single_ms) / len(single_ms), 4),
        "single_p95_ms": round(_percentile(single_ms, 0.95), 4),
        "batch_size": float(scores.shape[0]),
        "batch_mean_ms": round(sum(batch_ms) / len(batch_ms), 4),
        "batch_p95_ms": round(_percentile(batch_ms, 0.95), 4),
    }


def run_phase8_calibration_suite(
    config: CalibrationSuiteConfig,
    *,
    allow_calibration: bool = False,
    authorization_reason: str | None = None,
) -> dict[str, Any]:
    """Run the full Phase 8 group-aware cross-fitted calibration suite."""
    _enforce_calibration_authorization(
        config.calibration_split,
        allow_calibration=allow_calibration,
        authorization_reason=authorization_reason,
    )

    rss_start = _measure_process_rss_mib()
    catalog = load_catalog(config.catalog_file)
    records = load_and_validate_dataset(config.dataset_file, catalog=catalog)
    ds_hash = compute_dataset_hash(records)
    cat_hash = catalog.content_hash()
    manifest = load_split_manifest(config.split_manifest_file)
    split_hash = manifest.content_hash()

    if manifest.dataset_hash != ds_hash:
        raise CalibrationError(
            f"Dataset hash mismatch vs split manifest: {ds_hash} != {manifest.dataset_hash}."
        )
    if manifest.catalog_hash != cat_hash:
        raise CalibrationError(
            f"Catalog hash mismatch vs split manifest: {cat_hash} != {manifest.catalog_hash}."
        )

    cal_ids = set(manifest.split_example_ids[config.calibration_split])
    cal_records = sorted(
        (r for r in records if r.example_id in cal_ids),
        key=lambda r: r.example_id,
    )
    if len(cal_records) != len(cal_ids):
        raise CalibrationError("Calibration split manifest references missing dataset records.")

    needs_embeddings = any(c.requires_embeddings for c in config.candidates)
    sup_embeddings: np.ndarray | None = None
    non_sup_embeddings: np.ndarray | None = None
    cache_manifest: dict[str, Any] | None = None
    if needs_embeddings:
        if not config.embeddings_config_file or not config.calibration_cache_dir:
            raise CalibrationError(
                "embeddings_config_file and calibration_cache_dir are required when any "
                "candidate has requires_embeddings=true."
            )
        emb_cfg = load_embedding_config(config.embeddings_config_file)
        cached_ids, cached_matrix, cache_manifest = load_cached_embeddings(
            config.calibration_cache_dir,
            expected_dataset_hash=ds_hash,
            expected_catalog_hash=cat_hash,
            expected_split_manifest_hash=split_hash,
            expected_spec_hash=emb_cfg.spec_hash(),
            expected_example_ids=[r.example_id for r in cal_records],
        )
        id_to_row = {eid: idx for idx, eid in enumerate(cached_ids)}
        sup_records = [r for r in cal_records if r.label_type.value in SUPPORTED_LABEL_TYPES]
        non_sup_records = [
            r for r in cal_records if r.label_type.value not in SUPPORTED_LABEL_TYPES
        ]
        if not sup_records:
            raise CalibrationError("No supported records found in calibration split.")
        sup_embeddings = np.asarray(
            cached_matrix[[id_to_row[r.example_id] for r in sup_records]], dtype=np.float32
        )
        non_sup_embeddings = np.asarray(
            cached_matrix[[id_to_row[r.example_id] for r in non_sup_records]], dtype=np.float32
        )
    else:
        sup_records = [r for r in cal_records if r.label_type.value in SUPPORTED_LABEL_TYPES]
        non_sup_records = [
            r for r in cal_records if r.label_type.value not in SUPPORTED_LABEL_TYPES
        ]
        if not sup_records:
            raise CalibrationError("No supported records found in calibration split.")

    expected_labels = sorted(t.tool_id for t in catalog.tools)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(expected_labels)}
    y_sup_idx = np.asarray([label_to_idx[str(r.target_tool)] for r in sup_records], dtype=np.int64)
    sup_idx_by_id = {r.example_id: i for i, r in enumerate(sup_records)}

    # Identical 5-fold group-aware cross-fit splits across every candidate model.
    folds_example_ids = assign_group_kfold(
        sup_records,
        n_folds=config.cross_fit.n_folds,
        seed=config.cross_fit.seed,
        include_template_families=config.cross_fit.include_template_families,
    )
    fold_hash = _hash_sorted_strings(
        [f"{fi}:{eid}" for fi in sorted(folds_example_ids) for eid in sorted(folds_example_ids[fi])]
    )
    fold_indices: list[np.ndarray] = [
        np.asarray([sup_idx_by_id[eid] for eid in sorted(folds_example_ids[fi])], dtype=np.int64)
        for fi in sorted(folds_example_ids)
    ]

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dep_versions = _collect_dependency_versions()
    cal_sup_ids_hash = _hash_sorted_strings([r.example_id for r in sup_records])
    cal_non_sup_ids_hash = _hash_sorted_strings([r.example_id for r in non_sup_records])
    non_sup_label_types = [r.label_type.value for r in non_sup_records]

    candidate_results: list[dict[str, Any]] = []
    for cand in config.candidates:
        art_dir = Path(cand.artifact_dir)
        base_hash, base_bytes = _base_model_artifact_hash(art_dir, cand.model_kind)
        t_score0 = time.perf_counter_ns()
        sup_scores, non_sup_scores, labels, score_kind = _score_base_model(
            cand,
            sup_records=sup_records,
            non_sup_records=non_sup_records,
            sup_embeddings=sup_embeddings if cand.requires_embeddings else None,
            non_sup_embeddings=non_sup_embeddings if cand.requires_embeddings else None,
            expected_labels=expected_labels,
        )
        score_extract_ms = (time.perf_counter_ns() - t_score0) / 1e6

        cand_out_dir = output_dir / cand.id
        cand_out_dir.mkdir(parents=True, exist_ok=True)
        np.save(cand_out_dir / "calibration_supported_scores.npy", sup_scores)
        np.save(cand_out_dir / "calibration_non_supported_scores.npy", non_sup_scores)

        # Reference method is always listed first for clear before-vs-after reporting.
        method_results: dict[str, dict[str, Any]] = {}
        oof_probs_by_method: dict[str, np.ndarray] = {}
        n_sup = len(sup_records)

        for method_name in cand.methods:
            method_enum = CalibratorType(method_name)
            oof_probs = np.empty((n_sup, len(labels)), dtype=np.float64)
            fold_params: list[dict[str, Any]] = []
            fit_ms_total = 0.0

            for fi in range(config.cross_fit.n_folds):
                val_idx = fold_indices[fi]
                tr_mask = np.ones(n_sup, dtype=bool)
                tr_mask[val_idx] = False
                tr_idx = np.nonzero(tr_mask)[0]

                t0 = time.perf_counter_ns()
                fold_cal = fit_calibrator(
                    sup_scores[tr_idx],
                    y_sup_idx[tr_idx],
                    score_kind=score_kind,
                    method=method_enum,
                    n_classes=len(labels),
                )
                fit_ms_total += (time.perf_counter_ns() - t0) / 1e6
                oof_probs[val_idx] = transform_scores(sup_scores[val_idx], fold_cal)
                fold_params.append(
                    {
                        "fold": fi,
                        "n_fit": len(tr_idx),
                        "n_eval": len(val_idx),
                        "params": {k: round(v, 6) for k, v in fold_cal.params.items()},
                        "fit_nll": None if fold_cal.fit_nll is None else round(fold_cal.fit_nll, 6),
                        "converged": fold_cal.converged,
                    }
                )

            metrics = _evaluate_oof_probabilities(
                oof_probs, sup_scores, y_sup_idx, labels, config.metrics
            )
            oof_probs_by_method[method_name] = oof_probs
            method_results[method_name] = {
                "method": method_name,
                "cross_fit_total_ms": round(fit_ms_total, 4),
                "fold_params": fold_params,
                "oof_metrics": metrics,
            }

        ref_method = cand.methods[0]
        # Select best method strictly by lowest OOF NLL (proper scoring rule).
        best_method = min(
            cand.methods,
            key=lambda m: (
                method_results[m]["oof_metrics"]["nll"],
                method_results[m]["oof_metrics"]["brier_score"],
            ),
        )

        # Final refit on all 454 supported calibration records.
        t_refit0 = time.perf_counter_ns()
        final_cal = fit_calibrator(
            sup_scores,
            y_sup_idx,
            score_kind=score_kind,
            method=CalibratorType(best_method),
            n_classes=len(labels),
        )
        final_fit_ms = (time.perf_counter_ns() - t_refit0) / 1e6

        artifact_metadata = {
            "candidate_id": cand.id,
            "model_kind": cand.model_kind,
            "exploratory_seed_selected": cand.exploratory_seed_selected,
            "selection_rationale": cand.selection_rationale,
            "dataset_version": manifest.dataset_version,
            "dataset_hash": ds_hash,
            "catalog_version": catalog.catalog_version,
            "catalog_hash": cat_hash,
            "split_manifest_hash": split_hash,
            "calibration_split": config.calibration_split,
            "authorization_reason": authorization_reason,
            "base_model_artifact_dir": cand.artifact_dir,
            "base_model_artifact_hash": base_hash,
            "base_model_size_bytes": base_bytes,
            "encoder_spec_hash": cache_manifest["encoder"]["spec_hash"]
            if (cand.requires_embeddings and cache_manifest is not None)
            else None,
            "calibration_supported_count": n_sup,
            "calibration_non_supported_count": len(non_sup_records),
            "calibration_supported_ids_sha256": cal_sup_ids_hash,
            "calibration_non_supported_ids_sha256": cal_non_sup_ids_hash,
            "cross_fit": config.cross_fit.model_dump(mode="json"),
            "cross_fit_assignments_sha256": fold_hash,
            "selected_by_metric": "oof_nll",
            "reference_method": ref_method,
            "selected_method": best_method,
            "oof_nll_reference": method_results[ref_method]["oof_metrics"]["nll"],
            "oof_nll_selected": method_results[best_method]["oof_metrics"]["nll"],
            "oof_ece_uniform_reference": method_results[ref_method]["oof_metrics"]["ece_uniform"][
                "ece"
            ],
            "oof_ece_uniform_selected": method_results[best_method]["oof_metrics"]["ece_uniform"][
                "ece"
            ],
            "score_semantics_note": (
                "Closed-set P(Y=k | x, supported). Not P(supported | x) and not "
                "routing authorization. Reference SVM softmax is not an intrinsic SVM probability."
            ),
            "dependency_versions": dep_versions,
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }
        cal_artifact_path = cand_out_dir / "calibrator.json"
        saved_payload = save_calibrator_artifact(
            cal_artifact_path,
            calibrator=final_cal,
            labels=labels,
            metadata=artifact_metadata,
        )
        cal_artifact_bytes = cal_artifact_path.stat().st_size
        bench = _benchmark_transform_latency(sup_scores, final_cal)

        # Render side-by-side before/after SVG reliability diagram from out-of-fold predictions.
        ref_m = method_results[ref_method]["oof_metrics"]
        best_m = method_results[best_method]["oof_metrics"]
        svg = render_reliability_diagram_svg(
            f"{cand.id} — Out-of-Fold Reliability Diagram (n={n_sup})",
            ref_m["ece_uniform"]["bins"],
            best_m["ece_uniform"]["bins"],
            before_label=ref_method,
            after_label=best_method,
            before_ece=ref_m["ece_uniform"]["ece"],
            after_ece=best_m["ece_uniform"]["ece"],
            before_nll=ref_m["nll"],
            after_nll=best_m["nll"],
        )
        svg_path = cand_out_dir / "reliability_diagram.svg"
        svg_path.write_text(svg, encoding="utf-8")

        # Descriptive-only non-supported confidence diagnostics (NO thresholds selected).
        non_sup_ref_probs = transform_scores(
            non_sup_scores,
            fit_calibrator(
                sup_scores,
                y_sup_idx,
                score_kind=score_kind,
                method=CalibratorType(ref_method),
                n_classes=len(labels),
            ),
        )
        non_sup_cal_probs = transform_scores(non_sup_scores, final_cal)
        non_sup_diag = {
            "reference_method": ref_method,
            "selected_method": best_method,
            "warning": "Descriptive ONLY on calibration split. Do NOT select OOD thresholds here.",
            "reference": summarize_non_supported_confidence(non_sup_ref_probs, non_sup_label_types),
            "calibrated": summarize_non_supported_confidence(
                non_sup_cal_probs, non_sup_label_types
            ),
        }

        candidate_results.append(
            {
                "id": cand.id,
                "model_kind": cand.model_kind,
                "score_kind": score_kind.value,
                "requires_embeddings": cand.requires_embeddings,
                "exploratory_seed_selected": cand.exploratory_seed_selected,
                "selection_rationale": cand.selection_rationale,
                "base_model_artifact_dir": cand.artifact_dir,
                "base_model_artifact_hash": base_hash,
                "base_model_size_bytes": base_bytes,
                "calibrator_artifact_path": str(cal_artifact_path),
                "calibrator_artifact_checksum": saved_payload["artifact_checksum"],
                "calibrator_artifact_size_bytes": cal_artifact_bytes,
                "reliability_diagram_svg": str(svg_path),
                "reference_method": ref_method,
                "selected_method": best_method,
                "final_calibrator": final_cal.to_dict(),
                "score_extract_ms": round(score_extract_ms, 3),
                "final_fit_ms": round(final_fit_ms, 4),
                "transform_benchmark": bench,
                "methods": method_results,
                "non_supported_diagnostic_only": non_sup_diag,
            }
        )

    rss_end = _measure_process_rss_mib()
    rss_start_val = rss_start[0] if isinstance(rss_start, tuple) else rss_start
    rss_end_val = rss_end[0] if isinstance(rss_end, tuple) else rss_end
    report: dict[str, Any] = {
        "schema_version": PHASE8_COMPARISON_SCHEMA_VERSION,
        "suite_name": config.suite_name,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "version": manifest.dataset_version,
            "hash": ds_hash,
            "file": config.dataset_file,
        },
        "catalog": {
            "id": catalog.catalog_id,
            "version": catalog.catalog_version,
            "hash": cat_hash,
            "tool_count": len(expected_labels),
        },
        "split_manifest": {
            "file": config.split_manifest_file,
            "hash": split_hash,
            "calibration_split": config.calibration_split,
            "sealed_splits_untouched": sorted(FORBIDDEN_PHASE8_SPLITS),
        },
        "calibration_counts": {
            "total": len(cal_records),
            "supported": len(sup_records),
            "supported_by_label_type": dict(Counter(r.label_type.value for r in sup_records)),
            "non_supported": len(non_sup_records),
            "non_supported_by_label_type": dict(
                Counter(r.label_type.value for r in non_sup_records)
            ),
            "unique_supported_tools": len({r.target_tool for r in sup_records}),
            "unique_supported_groups": len({r.group_id for r in sup_records}),
            "supported_ids_sha256": cal_sup_ids_hash,
            "non_supported_ids_sha256": cal_non_sup_ids_hash,
        },
        "cross_fit_protocol": {
            **config.cross_fit.model_dump(mode="json"),
            "assignments_sha256": fold_hash,
            "fold_sizes": [len(fi) for fi in fold_indices],
        },
        "metrics_protocol": config.metrics.model_dump(mode="json"),
        "resources": {
            "rss_start_mib": rss_start_val,
            "rss_end_mib": rss_end_val,
            "rss_delta_mib": None
            if (rss_start_val is None or rss_end_val is None)
            else round(float(rss_end_val) - float(rss_start_val), 2),
        },
        "dependency_versions": dep_versions,
        "candidates": candidate_results,
        "limitations": [
            (
                "Closed-set calibration estimates P(Y=k | x, supported); it does NOT detect "
                "OOD requests or authorize tool execution."
            ),
            (
                "Out-of-fold cross-fit metrics separate fitting from evaluation inside the "
                "454-row calibration split, but final calibrators are refit on all 454 rows; "
                "policy/test remain sealed for later evaluation."
            ),
            "dataset-v1.3-draft contains zero human-authored or human-verified records.",
            (
                "pt_mlp128__seed202 is an exploratory best-dev-seed checkpoint, not an unbiased "
                "estimate of typical pt_mlp128 performance."
            ),
            (
                "7 tools have fewer than 10 supported examples in calibration and are excluded "
                "from per-tool calibration reliability claims."
            ),
        ],
    }

    summary_path = output_dir / "phase8_comparison.json"
    summary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def load_verified_calibrator_for_base(
    calibrator_path: str | Path,
    *,
    base_artifact_dir: str | Path,
    model_kind: str,
    expected_dataset_hash: str,
    expected_catalog_hash: str,
    expected_split_manifest_hash: str,
    expected_score_kind: ScoreKind,
    expected_labels: Sequence[str],
) -> tuple[FittedCalibrator, list[str], dict[str, Any]]:
    """Load and validate a calibrator bound to a specific base model artifact."""
    base_hash, _ = _base_model_artifact_hash(Path(base_artifact_dir), model_kind)
    return load_calibrator_artifact(
        calibrator_path,
        expected_dataset_hash=expected_dataset_hash,
        expected_catalog_hash=expected_catalog_hash,
        expected_split_manifest_hash=expected_split_manifest_hash,
        expected_base_model_artifact_hash=base_hash,
        expected_score_kind=expected_score_kind,
        expected_labels=expected_labels,
    )
