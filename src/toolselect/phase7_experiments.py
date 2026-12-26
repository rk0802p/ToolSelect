"""Reproducible Phase 7 experiment runner for dense & PyTorch classifiers.

Key guarantees:
- Reuses frozen ``dataset-v1.3-draft`` embedding caches (`train`: 3705x384,
  `dev`: 616x384) and strictly refuses stale/mismatched caches or sealed splits.
- Uses the exact same 5-fold template-aware group CV assignments as Phase 5.4
  classical baselines (`seed=42`, `include_template_families=True`).
- Early stopping inside each fold uses a group-safe inner validation split
  drawn ONLY from that fold's training records (never touching outer val or dev).
- Preserves raw logits, SVM margins, and uncalibrated probabilities with
  explicit `ScoreKind` labels in preparation for Phase 8 calibration.
- Measures both cached-feature classifier-only latency AND end-to-end
  encoder-plus-classifier latency (live text -> ONNX MiniLM -> classifier).
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from toolselect.catalog import ToolCatalog
from toolselect.dataset import DatasetRecord, compute_dataset_hash
from toolselect.dense import (
    DenseModelConfig,
    DenseSklearnClassifier,
    LoadedSplitFeatures,
    load_verified_split_features,
)
from toolselect.embeddings import EmbeddingConfig, FrozenMiniLMEncoder
from toolselect.evaluation import (
    ScoreKind,
    ToolPrediction,
    analyze_top_confusions,
    compute_classification_metrics,
    compute_slice_metrics,
    summarize_fold_metrics,
    summarize_non_supported_behavior,
)
from toolselect.experiments import (
    DEFAULT_BENCHMARK_QUERIES,
    _measure_process_rss_mib,
    _percentile,
    _thread_limit_context,
    build_verified_group_folds,
    collect_environment_metadata,
    sha256_canonical_json,
    sha256_file,
)
from toolselect.neural import NeuralModelConfig, NeuralToolClassifier
from toolselect.splits import SplitManifest, assign_group_kfold

PHASE7_EXPERIMENT_SCHEMA_VERSION: Final[str] = "1.0.0"
DEFAULT_PHASE7_OUTPUT_DIR: Final[Path] = Path("artifacts/experiments_phase7")
SEALED_PHASE7_SPLITS: Final[tuple[str, ...]] = ("calibration", "policy", "test", "pilot_test")


class DenseSuiteConfig(BaseModel):
    """Schema for ``configs/dense_baselines_v1_3.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suite_name: str = Field(min_length=1)
    include_splits: tuple[str, ...] = ("train",)
    eval_split: str = "dev"
    sealed_splits: tuple[str, ...] = ("calibration", "policy", "test")
    use_template_aware_kfold: bool = True
    n_folds: int = Field(default=5, ge=2, le=10)
    seed: int = Field(default=42, ge=0)
    num_threads: int = Field(default=4, ge=1, le=64)
    top_k: int = Field(default=5, ge=1, le=30)
    models: tuple[DenseModelConfig, ...] = ()


class NeuralSuiteConfig(BaseModel):
    """Schema for ``configs/neural_v1_3.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suite_name: str = Field(min_length=1)
    include_splits: tuple[str, ...] = ("train",)
    eval_split: str = "dev"
    sealed_splits: tuple[str, ...] = ("calibration", "policy", "test")
    use_template_aware_kfold: bool = True
    n_folds: int = Field(default=5, ge=2, le=10)
    seed: int = Field(default=42, ge=0)
    seeds: tuple[int, ...] = (42, 101, 202)
    num_threads: int = Field(default=4, ge=1, le=64)
    top_k: int = Field(default=5, ge=1, le=30)
    models: tuple[NeuralModelConfig, ...] = ()


def load_dense_suite_config(path: str | Path) -> DenseSuiteConfig:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Dense suite config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Dense suite config root must be a YAML mapping: {p}")
    try:
        return DenseSuiteConfig.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Invalid dense suite config {p}:\n{exc}") from exc


def load_neural_suite_config(path: str | Path) -> NeuralSuiteConfig:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Neural suite config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Neural suite config root must be a YAML mapping: {p}")
    try:
        return NeuralSuiteConfig.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Invalid neural suite config {p}:\n{exc}") from exc


def _safe_torch_version() -> str | None:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


def split_inner_validation_group_safe(
    records: Sequence[DatasetRecord],
    *,
    val_fraction: float = 0.15,
    seed: int = 42,
    include_template_families: bool = True,
) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    """Create a deterministic, group-safe inner train/val split for early stopping.

    Uses ``assign_group_kfold`` so paraphrase groups (and template families when
    enabled) never leak between inner train and inner validation, while keeping
    every supported tool present in inner train.
    """
    n_folds = max(4, min(10, round(1.0 / max(val_fraction, 0.05))))
    folds = assign_group_kfold(
        list(records),
        n_folds=n_folds,
        seed=seed,
        include_template_families=include_template_families,
    )
    all_tools = {r.target_tool for r in records if r.target_tool is not None}
    by_id = {r.example_id: r for r in records}

    # Pick the first fold whose complementary inner-train set covers every tool.
    for fidx in range(n_folds):
        val_set = set(folds[fidx])
        inner_val = [by_id[eid] for eid in sorted(val_set)]
        inner_tr = [
            r for r in sorted(records, key=lambda x: x.example_id) if r.example_id not in val_set
        ]
        tr_tools = {r.target_tool for r in inner_tr if r.target_tool is not None}
        if tr_tools == all_tools:
            return inner_tr, inner_val

    raise ValueError(
        f"Could not build a group-safe inner validation split with all {len(all_tools)} tools "
        "in inner train."
    )


def _save_jsonl_dicts(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def _summarize_scalars(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1) if len(values) > 1 else 0.0
    return {
        "mean": round(mean, 6),
        "std": round(math.sqrt(var), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def _directory_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def benchmark_cached_classifier(
    predict_fn: Any,
    features: Any,
    example_ids: Sequence[str],
    *,
    warmup_runs: int = 10,
    measure_repeats: int = 5,
    num_threads: int = 4,
    artifact_path: Path | None = None,
) -> dict[str, Any]:
    """Benchmark classifier-only inference latency over cached float32 vectors."""
    import numpy as np

    n = int(features.shape[0])
    if n == 0:
        raise ValueError("features must be non-empty.")

    rss_before, peak_before, mem_method = _measure_process_rss_mib()
    sample_count = min(30, n)
    single_samples = [
        (np.ascontiguousarray(features[i : i + 1], dtype=np.float32), [example_ids[i]])
        for i in range(sample_count)
    ]

    with _thread_limit_context(num_threads):
        for i in range(warmup_runs):
            xb, ids = single_samples[i % sample_count]
            _ = predict_fn(xb, ids)

        single_lat_ms: list[float] = []
        for _ in range(measure_repeats):
            for xb, ids in single_samples:
                t0 = time.perf_counter()
                _ = predict_fn(xb, ids)
                single_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        # Full batch throughput
        batch_lat_ms: list[float] = []
        for _ in range(measure_repeats):
            t0 = time.perf_counter()
            _ = predict_fn(features, example_ids)
            batch_lat_ms.append((time.perf_counter() - t0) * 1000.0)

    rss_after, peak_after, _ = _measure_process_rss_mib()
    mean_single = sum(single_lat_ms) / len(single_lat_ms)
    mean_batch = sum(batch_lat_ms) / len(batch_lat_ms)

    return {
        "mode": "cached_embedding_classifier_only",
        "single_calls": len(single_lat_ms),
        "batch_size": n,
        "num_threads": num_threads,
        "single_latency_ms": {
            "mean": round(mean_single, 4),
            "p50": round(_percentile(single_lat_ms, 0.50), 4),
            "p95": round(_percentile(single_lat_ms, 0.95), 4),
            "min": round(min(single_lat_ms), 4),
            "max": round(max(single_lat_ms), 4),
        },
        "batch_latency_ms": {
            "mean": round(mean_batch, 4),
            "per_example_ms": round(mean_batch / n, 4),
            "throughput_qps": round((n * 1000.0) / mean_batch, 1) if mean_batch > 0 else 0.0,
        },
        "single_throughput_qps": round(1000.0 / mean_single, 1) if mean_single > 0 else 0.0,
        "artifact_bytes": _directory_bytes(artifact_path)
        if artifact_path and artifact_path.exists()
        else None,
        "memory_mib": {
            "rss_before": rss_before,
            "rss_after": rss_after,
            "peak_wset_or_rss": peak_after if peak_after is not None else peak_before,
            "method": mem_method,
        },
    }


def benchmark_end_to_end_live(
    encoder: FrozenMiniLMEncoder,
    predict_fn: Any,
    queries: Sequence[str] = DEFAULT_BENCHMARK_QUERIES,
    *,
    warmup_runs: int = 3,
    measure_repeats: int = 2,
    num_threads: int = 4,
) -> dict[str, Any]:
    """Benchmark live text -> ONNX MiniLM encoder -> classifier latency."""
    if not queries:
        raise ValueError("queries must be non-empty.")

    rss_before, peak_before, mem_method = _measure_process_rss_mib()
    with _thread_limit_context(num_threads):
        for i in range(warmup_runs):
            q = queries[i % len(queries)]
            emb = encoder.encode_texts([q])
            _ = predict_fn(emb, [f"warm_{i}"])

        enc_ms: list[float] = []
        clf_ms: list[float] = []
        total_ms: list[float] = []
        for rep in range(measure_repeats):
            for idx, q in enumerate(queries):
                t0 = time.perf_counter()
                emb = encoder.encode_texts([q])
                t1 = time.perf_counter()
                _ = predict_fn(emb, [f"q_{rep}_{idx}"])
                t2 = time.perf_counter()
                enc_ms.append((t1 - t0) * 1000.0)
                clf_ms.append((t2 - t1) * 1000.0)
                total_ms.append((t2 - t0) * 1000.0)

    rss_after, peak_after, _ = _measure_process_rss_mib()
    mean_tot = sum(total_ms) / len(total_ms)
    return {
        "mode": "end_to_end_live_encoder_plus_classifier",
        "n_queries": len(queries),
        "measured_calls": len(total_ms),
        "num_threads": num_threads,
        "encoder_latency_ms": {
            "mean": round(sum(enc_ms) / len(enc_ms), 4),
            "p50": round(_percentile(enc_ms, 0.50), 4),
            "p95": round(_percentile(enc_ms, 0.95), 4),
        },
        "classifier_latency_ms": {
            "mean": round(sum(clf_ms) / len(clf_ms), 4),
            "p50": round(_percentile(clf_ms, 0.50), 4),
            "p95": round(_percentile(clf_ms, 0.95), 4),
        },
        "total_latency_ms": {
            "mean": round(mean_tot, 4),
            "p50": round(_percentile(total_ms, 0.50), 4),
            "p95": round(_percentile(total_ms, 0.95), 4),
            "min": round(min(total_ms), 4),
            "max": round(max(total_ms), 4),
        },
        "throughput_qps": round(1000.0 / mean_tot, 1) if mean_tot > 0 else 0.0,
        "memory_mib": {
            "rss_before": rss_before,
            "rss_after": rss_after,
            "peak_wset_or_rss": peak_after if peak_after is not None else peak_before,
            "method": mem_method,
        },
    }


def _collect_phase7_env(num_threads: int) -> dict[str, Any]:
    env = collect_environment_metadata(num_threads)
    env["dependencies"]["torch"] = _safe_torch_version()
    return env


def _build_fold_assignments_payload(
    folds: dict[int, tuple[list[DatasetRecord], list[DatasetRecord]]],
) -> dict[str, list[str]]:
    return {
        str(fidx): [r.example_id for r in val_recs] for fidx, (_, val_recs) in sorted(folds.items())
    }


def _score_summary_by_correctness(
    y_true: Sequence[str],
    predictions: Sequence[ToolPrediction],
) -> dict[str, Any]:
    correct_scores = [
        p.candidates[0].score
        for g, p in zip(y_true, predictions, strict=True)
        if p.predicted_tool == g and p.candidates
    ]
    wrong_scores = [
        p.candidates[0].score
        for g, p in zip(y_true, predictions, strict=True)
        if p.predicted_tool != g and p.candidates
    ]
    return {
        "score_kind": predictions[0].score_kind.value if predictions else None,
        "correct_mean_top1": round(sum(correct_scores) / len(correct_scores), 6)
        if correct_scores
        else None,
        "correct_median_top1": round(_percentile(correct_scores, 0.50), 6)
        if correct_scores
        else None,
        "incorrect_mean_top1": round(sum(wrong_scores) / len(wrong_scores), 6)
        if wrong_scores
        else None,
        "incorrect_median_top1": round(_percentile(wrong_scores, 0.50), 6)
        if wrong_scores
        else None,
        "n_correct": len(correct_scores),
        "n_incorrect": len(wrong_scores),
    }


def _save_score_bundle(
    out_dir: Path,
    split_tag: str,
    example_ids: Sequence[str],
    labels: Sequence[str],
    primary_scores: Any,
    primary_kind: ScoreKind,
    aux_scores: dict[str, Any],
) -> dict[str, str]:
    """Save raw scores/logits/margins/probabilities as non-pickled .npy for Phase 8."""
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}
    primary_path = out_dir / f"{split_tag}__{primary_kind.value}.npy"
    np.save(primary_path, np.asarray(primary_scores, dtype=np.float32), allow_pickle=False)
    saved[primary_kind.value] = primary_path.name
    for key, arr in aux_scores.items():
        ap = out_dir / f"{split_tag}__{key}.npy"
        np.save(ap, np.asarray(arr, dtype=np.float32), allow_pickle=False)
        saved[key] = ap.name
    meta_path = out_dir / f"{split_tag}__meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "example_ids": list(example_ids),
                "labels": list(labels),
                "primary_score_kind": primary_kind.value,
                "arrays": saved,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return saved


def _evaluate_and_record(
    *,
    y_true: Sequence[str],
    recs: Sequence[DatasetRecord],
    preds: Sequence[ToolPrediction],
    canonical_labels: Sequence[str],
    top_k: int,
) -> dict[str, Any]:
    metrics = compute_classification_metrics(
        y_true,
        preds,
        labels=canonical_labels,
        k_values=(1, 3, min(5, top_k)),
    )
    metrics["top_confusions"] = analyze_top_confusions(
        metrics["confusion_matrix"], canonical_labels, limit=15
    )
    metrics["slices"] = compute_slice_metrics(
        recs, preds, labels=canonical_labels, k_values=(1, 3, min(5, top_k))
    )
    metrics["score_diagnostics"] = _score_summary_by_correctness(y_true, preds)
    return metrics


def run_dense_experiment(
    model_config: DenseModelConfig,
    suite_config: DenseSuiteConfig,
    *,
    train_features: LoadedSplitFeatures,
    dev_features: LoadedSplitFeatures,
    catalog: ToolCatalog,
    split_manifest: SplitManifest,
    dataset_records: Sequence[DatasetRecord],
    embedding_config: EmbeddingConfig,
    output_dir: Path = DEFAULT_PHASE7_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run 5-fold template-aware group CV + full-train refit + dev eval for one dense model."""
    canonical_labels = tuple(sorted(catalog.tool_ids))
    (x_train_full, train_sup), _ = train_features.supported_and_non_supported()
    (x_dev_sup, dev_sup), (x_dev_non, dev_non) = dev_features.supported_and_non_supported()

    folds = build_verified_group_folds(
        train_sup,
        catalog,
        n_folds=suite_config.n_folds,
        seed=suite_config.seed,
        include_template_families=suite_config.use_template_aware_kfold,
    )

    fold_metrics_list: list[dict[str, Any]] = []
    oof_preds: list[ToolPrediction] = []
    oof_recs: list[DatasetRecord] = []
    oof_gold: list[str] = []
    total_cv_train_s = 0.0
    cv_warnings: list[str] = []

    with _thread_limit_context(suite_config.num_threads):
        for fidx in range(suite_config.n_folds):
            tr_recs, va_recs = folds[fidx]
            x_tr, tr_ord = train_features.subset(tr_recs)
            x_va, va_ord = train_features.subset(va_recs)
            y_tr = [r.target_tool or "" for r in tr_ord]
            y_va = [r.target_tool or "" for r in va_ord]

            clf = DenseSklearnClassifier(model_config, canonical_labels)
            clf.fit(x_tr, y_tr)
            total_cv_train_s += clf.fit_duration_s
            cv_warnings.extend([f"fold{fidx}: {w}" for w in clf.fit_warnings])

            preds = clf.predict_features(
                x_va, [r.example_id for r in va_ord], top_k=suite_config.top_k
            )
            fm = compute_classification_metrics(
                y_va, preds, labels=canonical_labels, k_values=(1, 3, min(5, suite_config.top_k))
            )
            fm["fold"] = fidx
            fm["fit_duration_s"] = clf.fit_duration_s
            fold_metrics_list.append(fm)

            oof_preds.extend(preds)
            oof_recs.extend(va_ord)
            oof_gold.extend(y_va)

        # Final refit on full train supported pool, evaluate ONCE on dev.
        full_clf = DenseSklearnClassifier(model_config, canonical_labels)
        y_train_full = [r.target_tool or "" for r in train_sup]
        full_clf.fit(x_train_full, y_train_full)

        y_dev_sup = [r.target_tool or "" for r in dev_sup]
        dev_ids_sup = [r.example_id for r in dev_sup]
        dev_preds_sup = full_clf.predict_features(x_dev_sup, dev_ids_sup, top_k=suite_config.top_k)
        dev_scores_sup, dev_skind, dev_aux_sup = full_clf.score_matrix(x_dev_sup)

        dev_ids_non = [r.example_id for r in dev_non]
        dev_preds_non = full_clf.predict_features(x_dev_non, dev_ids_non, top_k=suite_config.top_k)
        dev_scores_non, _, dev_aux_non = full_clf.score_matrix(x_dev_non)

    # Save artifacts in ignored local directory.
    run_id = f"{suite_config.suite_name}__{model_config.name}"
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = full_clf.save(run_dir / "model.joblib")
    model_sha = sha256_file(model_path)

    _save_score_bundle(
        run_dir / "scores",
        "dev_supported",
        dev_ids_sup,
        canonical_labels,
        dev_scores_sup,
        dev_skind,
        dev_aux_sup,
    )
    _save_score_bundle(
        run_dir / "scores",
        "dev_non_supported",
        dev_ids_non,
        canonical_labels,
        dev_scores_non,
        dev_skind,
        dev_aux_non,
    )
    _save_jsonl_dicts(run_dir / "oof_predictions.jsonl", [p.to_dict() for p in oof_preds])
    _save_jsonl_dicts(run_dir / "dev_predictions.jsonl", [p.to_dict() for p in dev_preds_sup])
    _save_jsonl_dicts(
        run_dir / "dev_non_supported_predictions.jsonl", [p.to_dict() for p in dev_preds_non]
    )

    cached_bench = benchmark_cached_classifier(
        lambda xb, ids: full_clf.predict_features(xb, ids, top_k=suite_config.top_k),
        x_dev_sup,
        dev_ids_sup,
        num_threads=suite_config.num_threads,
        artifact_path=model_path,
    )

    oof_metrics = _evaluate_and_record(
        y_true=oof_gold,
        recs=oof_recs,
        preds=oof_preds,
        canonical_labels=canonical_labels,
        top_k=suite_config.top_k,
    )
    dev_metrics = _evaluate_and_record(
        y_true=y_dev_sup,
        recs=dev_sup,
        preds=dev_preds_sup,
        canonical_labels=canonical_labels,
        top_k=suite_config.top_k,
    )
    non_sup_diag = summarize_non_supported_behavior(dev_non, dev_preds_non)

    payload: dict[str, Any] = {
        "schema_version": PHASE7_EXPERIMENT_SCHEMA_VERSION,
        "run_id": run_id,
        "kind": "dense_classical",
        "model_family": model_config.model_family,
        "model_name": model_config.name,
        "score_kind": dev_skind.value,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "version": train_features.manifest["dataset_version"],
            "hash": compute_dataset_hash(list(dataset_records)),
            "train_supported_count": len(train_sup),
            "dev_supported_count": len(dev_sup),
            "dev_non_supported_count": len(dev_non),
            "sealed_splits_untouched": list(suite_config.sealed_splits),
        },
        "catalog": {
            "id": catalog.catalog_id,
            "version": catalog.catalog_version,
            "hash": catalog.content_hash(),
            "tool_count": len(canonical_labels),
        },
        "split_manifest": {
            "hash": split_manifest.content_hash(),
            "n_folds": suite_config.n_folds,
            "use_template_aware_kfold": suite_config.use_template_aware_kfold,
            "seed": suite_config.seed,
            "fold_assignments_sha256": sha256_canonical_json(
                _build_fold_assignments_payload(folds)
            ),
        },
        "encoder": {
            "model_id": embedding_config.model_id,
            "revision": embedding_config.revision,
            "spec_hash": embedding_config.spec_hash(),
            "embedding_dim": embedding_config.embedding_dim,
            "normalize_embeddings": embedding_config.normalize_embeddings,
        },
        "label_mapping": list(canonical_labels),
        "hyperparameters": model_config.model_dump(mode="json"),
        "parameter_count": full_clf.parameter_count(),
        "training": {
            "cv_total_fit_duration_s": round(total_cv_train_s, 4),
            "full_fit_duration_s": full_clf.fit_duration_s,
            "warnings": cv_warnings + full_clf.fit_warnings,
        },
        "cv_summary": summarize_fold_metrics(fold_metrics_list),
        "fold_metrics": fold_metrics_list,
        "oof_metrics": oof_metrics,
        "dev_metrics": dev_metrics,
        "dev_non_supported_diagnostic_only": non_sup_diag,
        "benchmark_cached": cached_bench,
        "artifact": {
            "path": str(model_path),
            "sha256": model_sha,
            "bytes": model_path.stat().st_size,
        },
        "environment": _collect_phase7_env(suite_config.num_threads),
    }

    (run_dir / "experiment.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def run_neural_experiment(
    model_config: NeuralModelConfig,
    suite_config: NeuralSuiteConfig,
    *,
    train_features: LoadedSplitFeatures,
    dev_features: LoadedSplitFeatures,
    catalog: ToolCatalog,
    split_manifest: SplitManifest,
    dataset_records: Sequence[DatasetRecord],
    embedding_config: EmbeddingConfig,
    seed: int,
    output_dir: Path = DEFAULT_PHASE7_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run 5-fold CV (group-safe inner val) + refit + dev eval for one neural model & seed."""
    cfg = model_config.model_copy(update={"seed": seed, "num_threads": suite_config.num_threads})
    canonical_labels = tuple(sorted(catalog.tool_ids))
    (_x_train_full, train_sup), _ = train_features.supported_and_non_supported()
    (x_dev_sup, dev_sup), (x_dev_non, dev_non) = dev_features.supported_and_non_supported()

    folds = build_verified_group_folds(
        train_sup,
        catalog,
        n_folds=suite_config.n_folds,
        seed=suite_config.seed,
        include_template_families=suite_config.use_template_aware_kfold,
    )

    fold_metrics_list: list[dict[str, Any]] = []
    oof_preds: list[ToolPrediction] = []
    oof_recs: list[DatasetRecord] = []
    oof_gold: list[str] = []
    total_cv_train_s = 0.0
    fold_histories: list[dict[str, Any]] = []

    for fidx in range(suite_config.n_folds):
        tr_recs, va_recs = folds[fidx]
        inner_tr_recs, inner_va_recs = split_inner_validation_group_safe(
            tr_recs,
            val_fraction=cfg.inner_val_fraction,
            seed=seed + fidx * 17,
            include_template_families=suite_config.use_template_aware_kfold,
        )
        x_itr, itr_ord = train_features.subset(inner_tr_recs)
        x_iva, iva_ord = train_features.subset(inner_va_recs)
        x_va, va_ord = train_features.subset(va_recs)

        clf = NeuralToolClassifier(cfg, canonical_labels)
        clf.fit(
            x_itr,
            [r.target_tool or "" for r in itr_ord],
            x_val=x_iva,
            y_val=[r.target_tool or "" for r in iva_ord],
            inner_split_info={
                "fold": fidx,
                "inner_train_count": len(itr_ord),
                "inner_val_count": len(iva_ord),
                "seed": seed + fidx * 17,
            },
        )
        total_cv_train_s += clf.fit_duration_s
        fold_histories.append(
            {
                "fold": fidx,
                "best_epoch": clf.best_epoch,
                "best_val_loss": clf.best_val_loss,
                "best_val_macro_f1": clf.best_val_macro_f1,
                "stopped_early": clf.stopped_early,
                "weight_update_l2_norm": round(clf.weight_update_l2_norm, 6),
                "fit_duration_s": clf.fit_duration_s,
                "epochs_run": len(clf.history),
            }
        )

        y_va = [r.target_tool or "" for r in va_ord]
        preds = clf.predict_features(
            x_va,
            [r.example_id for r in va_ord],
            top_k=suite_config.top_k,
            score_mode="raw_logit",
        )
        fm = compute_classification_metrics(
            y_va, preds, labels=canonical_labels, k_values=(1, 3, min(5, suite_config.top_k))
        )
        fm["fold"] = fidx
        fm["fit_duration_s"] = clf.fit_duration_s
        fm["best_epoch"] = clf.best_epoch
        fold_metrics_list.append(fm)

        oof_preds.extend(preds)
        oof_recs.extend(va_ord)
        oof_gold.extend(y_va)

    # Full-train refit with its OWN group-safe inner val split (dev stays sealed).
    full_itr_recs, full_iva_recs = split_inner_validation_group_safe(
        train_sup,
        val_fraction=cfg.inner_val_fraction,
        seed=seed + 999,
        include_template_families=suite_config.use_template_aware_kfold,
    )
    x_full_itr, full_itr_ord = train_features.subset(full_itr_recs)
    x_full_iva, full_iva_ord = train_features.subset(full_iva_recs)

    full_clf = NeuralToolClassifier(cfg, canonical_labels)
    full_clf.fit(
        x_full_itr,
        [r.target_tool or "" for r in full_itr_ord],
        x_val=x_full_iva,
        y_val=[r.target_tool or "" for r in full_iva_ord],
        inner_split_info={
            "fold": "full_train_refit",
            "inner_train_count": len(full_itr_ord),
            "inner_val_count": len(full_iva_ord),
            "seed": seed + 999,
        },
    )

    y_dev_sup = [r.target_tool or "" for r in dev_sup]
    dev_ids_sup = [r.example_id for r in dev_sup]
    dev_logits_sup = full_clf.predict_logits(x_dev_sup)
    dev_probs_sup = full_clf.predict_proba(x_dev_sup)
    dev_preds_sup = full_clf.predict_features(
        x_dev_sup, dev_ids_sup, top_k=suite_config.top_k, score_mode="raw_logit"
    )

    dev_ids_non = [r.example_id for r in dev_non]
    dev_logits_non = full_clf.predict_logits(x_dev_non)
    dev_probs_non = full_clf.predict_proba(x_dev_non)
    dev_preds_non = full_clf.predict_features(
        x_dev_non, dev_ids_non, top_k=suite_config.top_k, score_mode="raw_logit"
    )

    run_id = f"{suite_config.suite_name}__{model_config.name}__seed{seed}"
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    weights_path, meta_path = full_clf.save(run_dir / "model")
    weights_sha = sha256_file(weights_path)
    meta_sha = sha256_file(meta_path)

    _save_score_bundle(
        run_dir / "scores",
        "dev_supported",
        dev_ids_sup,
        canonical_labels,
        dev_logits_sup,
        ScoreKind.RAW_LOGIT,
        {"probability_uncalibrated": dev_probs_sup},
    )
    _save_score_bundle(
        run_dir / "scores",
        "dev_non_supported",
        dev_ids_non,
        canonical_labels,
        dev_logits_non,
        ScoreKind.RAW_LOGIT,
        {"probability_uncalibrated": dev_probs_non},
    )
    _save_jsonl_dicts(run_dir / "oof_predictions.jsonl", [p.to_dict() for p in oof_preds])
    _save_jsonl_dicts(run_dir / "dev_predictions.jsonl", [p.to_dict() for p in dev_preds_sup])
    _save_jsonl_dicts(
        run_dir / "dev_non_supported_predictions.jsonl", [p.to_dict() for p in dev_preds_non]
    )

    cached_bench = benchmark_cached_classifier(
        lambda xb, ids: full_clf.predict_features(
            xb, ids, top_k=suite_config.top_k, score_mode="raw_logit"
        ),
        x_dev_sup,
        dev_ids_sup,
        num_threads=suite_config.num_threads,
        artifact_path=run_dir / "model",
    )

    oof_metrics = _evaluate_and_record(
        y_true=oof_gold,
        recs=oof_recs,
        preds=oof_preds,
        canonical_labels=canonical_labels,
        top_k=suite_config.top_k,
    )
    dev_metrics = _evaluate_and_record(
        y_true=y_dev_sup,
        recs=dev_sup,
        preds=dev_preds_sup,
        canonical_labels=canonical_labels,
        top_k=suite_config.top_k,
    )
    non_sup_diag = summarize_non_supported_behavior(dev_non, dev_preds_non)

    payload: dict[str, Any] = {
        "schema_version": PHASE7_EXPERIMENT_SCHEMA_VERSION,
        "run_id": run_id,
        "kind": "pytorch_neural",
        "model_family": f"pytorch_{cfg.architecture}",
        "model_name": cfg.name,
        "seed": seed,
        "score_kind": ScoreKind.RAW_LOGIT.value,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "version": train_features.manifest["dataset_version"],
            "hash": compute_dataset_hash(list(dataset_records)),
            "train_supported_count": len(train_sup),
            "dev_supported_count": len(dev_sup),
            "dev_non_supported_count": len(dev_non),
            "sealed_splits_untouched": list(suite_config.sealed_splits),
        },
        "catalog": {
            "id": catalog.catalog_id,
            "version": catalog.catalog_version,
            "hash": catalog.content_hash(),
            "tool_count": len(canonical_labels),
        },
        "split_manifest": {
            "hash": split_manifest.content_hash(),
            "n_folds": suite_config.n_folds,
            "use_template_aware_kfold": suite_config.use_template_aware_kfold,
            "seed": suite_config.seed,
            "fold_assignments_sha256": sha256_canonical_json(
                _build_fold_assignments_payload(folds)
            ),
        },
        "encoder": {
            "model_id": embedding_config.model_id,
            "revision": embedding_config.revision,
            "spec_hash": embedding_config.spec_hash(),
            "embedding_dim": embedding_config.embedding_dim,
            "normalize_embeddings": embedding_config.normalize_embeddings,
        },
        "label_mapping": list(canonical_labels),
        "hyperparameters": cfg.model_dump(mode="json"),
        "parameter_count": full_clf.trainable_param_count,
        "training": {
            "cv_total_fit_duration_s": round(total_cv_train_s, 4),
            "full_fit_duration_s": full_clf.fit_duration_s,
            "full_best_epoch": full_clf.best_epoch,
            "full_best_val_loss": full_clf.best_val_loss,
            "full_best_val_macro_f1": full_clf.best_val_macro_f1,
            "full_stopped_early": full_clf.stopped_early,
            "full_weight_update_l2_norm": round(full_clf.weight_update_l2_norm, 6),
            "inner_split_info": full_clf.inner_split_info,
            "fold_summaries": fold_histories,
            "full_history": full_clf.history,
        },
        "cv_summary": summarize_fold_metrics(fold_metrics_list),
        "fold_metrics": fold_metrics_list,
        "oof_metrics": oof_metrics,
        "dev_metrics": dev_metrics,
        "dev_non_supported_diagnostic_only": non_sup_diag,
        "benchmark_cached": cached_bench,
        "artifact": {
            "dir": str(run_dir / "model"),
            "weights_sha256": weights_sha,
            "meta_sha256": meta_sha,
            "bytes": _directory_bytes(run_dir / "model"),
        },
        "environment": _collect_phase7_env(suite_config.num_threads),
    }

    (run_dir / "experiment.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def load_phase7_experiments(
    experiments_dir: str | Path = DEFAULT_PHASE7_OUTPUT_DIR,
) -> list[dict[str, Any]]:
    """Load all ``experiment.json`` summaries from a Phase 7 experiments directory."""
    edir = Path(experiments_dir)
    if not edir.is_dir():
        return []
    results: list[dict[str, Any]] = []
    for p in sorted(edir.glob("*/experiment.json")):
        results.append(json.loads(p.read_text(encoding="utf-8")))
    return results


def summarize_neural_seeds(experiments: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate multi-seed variability per neural model name."""
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for exp in experiments:
        if exp.get("kind") == "pytorch_neural":
            by_name[exp["model_name"]].append(exp)
    rows: list[dict[str, Any]] = []
    for name in sorted(by_name):
        items = by_name[name]
        rows.append(
            {
                "model_name": name,
                "n_seeds": len(items),
                "seeds": [x["seed"] for x in items],
                "parameter_count": items[0]["parameter_count"],
                "oof_macro_f1": _summarize_scalars([x["oof_metrics"]["macro_f1"] for x in items]),
                "dev_macro_f1": _summarize_scalars([x["dev_metrics"]["macro_f1"] for x in items]),
                "dev_accuracy": _summarize_scalars([x["dev_metrics"]["accuracy"] for x in items]),
                "dev_mrr": _summarize_scalars([x["dev_metrics"]["mrr"] for x in items]),
                "fit_duration_s": _summarize_scalars(
                    [x["training"]["full_fit_duration_s"] for x in items]
                ),
            }
        )
    rows.sort(key=lambda r: r["dev_macro_f1"]["mean"], reverse=True)
    return rows


def load_verified_phase7_model(run_dir: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load a saved Phase 7 dense or neural model and verify its SHA-256 checksum."""
    rdir = Path(run_dir)
    meta_path = rdir / "experiment.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing experiment.json in {rdir}")
    exp = json.loads(meta_path.read_text(encoding="utf-8"))
    kind = exp.get("kind")
    if kind == "dense_classical":
        mpath = rdir / "model.joblib"
        actual_sha = sha256_file(mpath)
        expected_sha = exp["artifact"]["sha256"]
        if actual_sha != expected_sha:
            raise ValueError(
                f"Artifact checksum mismatch for {mpath}: {actual_sha} != {expected_sha}"
            )
        return DenseSklearnClassifier.load(mpath), exp
    if kind == "pytorch_neural":
        mdir = rdir / "model"
        actual_w = sha256_file(mdir / "weights.pt")
        actual_m = sha256_file(mdir / "model_meta.json")
        if actual_w != exp["artifact"]["weights_sha256"]:
            raise ValueError(f"weights.pt checksum mismatch in {mdir}")
        if actual_m != exp["artifact"]["meta_sha256"]:
            raise ValueError(f"model_meta.json checksum mismatch in {mdir}")
        return NeuralToolClassifier.load(mdir), exp
    raise ValueError(f"Unknown Phase 7 model kind: {kind!r}")


def compare_with_classical_baselines(
    phase7_experiments: Sequence[dict[str, Any]],
    classical_dir: str | Path = Path("artifacts/experiments_v1_3"),
) -> dict[str, Any]:
    """Compare Phase 7 dense/neural runs alongside preserved v1.3 classical baselines."""
    rows: list[dict[str, Any]] = []
    cdir = Path(classical_dir)
    if cdir.is_dir():
        for p in sorted(cdir.glob("*/experiment.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            rows.append(
                {
                    "suite": "classical_tfidf_v1_3",
                    "model_name": d.get("model_name", p.parent.name),
                    "model_family": d.get("model_family"),
                    "score_kind": d.get("score_kind"),
                    "seed": d.get("split_manifest", {}).get("seed", 42),
                    "cv_macro_f1_mean": d.get("cv_summary", {})
                    .get("metrics", {})
                    .get("macro_f1", {})
                    .get("mean"),
                    "oof_macro_f1": d.get("oof_metrics", {}).get("macro_f1"),
                    "dev_macro_f1": d.get("dev_metrics", {}).get("macro_f1"),
                    "dev_accuracy": d.get("dev_metrics", {}).get("accuracy"),
                    "dev_mrr": d.get("dev_metrics", {}).get("mrr"),
                    "dev_recall_at_3": d.get("dev_metrics", {})
                    .get("top_k_recall", {})
                    .get("recall_at_3"),
                    "dev_recall_at_5": d.get("dev_metrics", {})
                    .get("top_k_recall", {})
                    .get("recall_at_5"),
                    "parameter_count": None,
                    "artifact_bytes": (d.get("benchmark") or {}).get("artifact_bytes"),
                    "single_latency_ms_mean": (
                        ((d.get("benchmark") or {}).get("latency_ms") or {}).get("mean")
                    ),
                }
            )
    for d in phase7_experiments:
        rows.append(
            {
                "suite": d.get("kind"),
                "model_name": f"{d['model_name']}__seed{d['seed']}"
                if d.get("kind") == "pytorch_neural"
                else d["model_name"],
                "model_family": d.get("model_family"),
                "score_kind": d.get("score_kind"),
                "seed": d.get("seed", d.get("split_manifest", {}).get("seed", 42)),
                "cv_macro_f1_mean": d.get("cv_summary", {})
                .get("metrics", {})
                .get("macro_f1", {})
                .get("mean"),
                "oof_macro_f1": d.get("oof_metrics", {}).get("macro_f1"),
                "dev_macro_f1": d.get("dev_metrics", {}).get("macro_f1"),
                "dev_accuracy": d.get("dev_metrics", {}).get("accuracy"),
                "dev_mrr": d.get("dev_metrics", {}).get("mrr"),
                "dev_recall_at_3": d.get("dev_metrics", {})
                .get("top_k_recall", {})
                .get("recall_at_3"),
                "dev_recall_at_5": d.get("dev_metrics", {})
                .get("top_k_recall", {})
                .get("recall_at_5"),
                "parameter_count": d.get("parameter_count"),
                "artifact_bytes": d.get("artifact", {}).get("bytes"),
                "single_latency_ms_mean": d.get("benchmark_cached", {})
                .get("single_latency_ms", {})
                .get("mean"),
            }
        )
    rows.sort(key=lambda r: float(r["dev_macro_f1"] or 0.0), reverse=True)
    return {
        "n_total": len(rows),
        "models": rows,
        "neural_seed_summary": summarize_neural_seeds(phase7_experiments),
    }


def analyze_phase7_failures(
    phase7_experiments: Sequence[dict[str, Any]],
    *,
    dataset_records: Sequence[DatasetRecord],
    experiments_dir: Path = DEFAULT_PHASE7_OUTPUT_DIR,
    top_n_models: int = 3,
) -> dict[str, Any]:
    """Failure analysis on top Phase 7 runs (confusions, rare classes, non-supported)."""
    by_id = {r.example_id: r for r in dataset_records}
    ranked = sorted(
        phase7_experiments,
        key=lambda x: float(x["dev_metrics"]["macro_f1"]),
        reverse=True,
    )[:top_n_models]
    analysis: dict[str, Any] = {}
    for exp in ranked:
        run_id = exp["run_id"]
        dev_preds_path = experiments_dir / run_id / "dev_predictions.jsonl"
        errors_by_label_type: Counter[str] = Counter()
        errors_by_difficulty: Counter[str] = Counter()
        error_examples: list[dict[str, Any]] = []
        if dev_preds_path.is_file():
            for line in dev_preds_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                rec = by_id.get(row["example_id"])
                if rec is None:
                    continue
                if row["predicted_tool"] != rec.target_tool:
                    errors_by_label_type[rec.label_type.value] += 1
                    errors_by_difficulty[rec.difficulty.value] += 1
                    error_examples.append(
                        {
                            "example_id": rec.example_id,
                            "text": rec.text,
                            "true_tool": rec.target_tool,
                            "predicted_tool": row["predicted_tool"],
                            "label_type": rec.label_type.value,
                            "difficulty": rec.difficulty.value,
                            "top3": row["candidates"][:3],
                        }
                    )
        per_class = exp["dev_metrics"]["per_class"]
        worst_classes = sorted(
            ((tid, stats) for tid, stats in per_class.items()),
            key=lambda kv: (kv[1]["f1"], kv[1]["support"], kv[0]),
        )[:8]
        analysis[run_id] = {
            "dev_macro_f1": exp["dev_metrics"]["macro_f1"],
            "dev_accuracy": exp["dev_metrics"]["accuracy"],
            "dev_error_count": len(error_examples),
            "errors_by_label_type": dict(errors_by_label_type),
            "errors_by_difficulty": dict(errors_by_difficulty),
            "top_confusions": exp["dev_metrics"].get("top_confusions", [])[:10],
            "worst_8_classes": [{"tool_id": tid, **stats} for tid, stats in worst_classes],
            "non_supported_diagnostic_only": exp["dev_non_supported_diagnostic_only"],
            "sample_errors": error_examples[:15],
        }
    return analysis


def load_v1_3_phase7_inputs(
    *,
    dataset_path: Path,
    splits_path: Path,
    catalog: ToolCatalog,
    embedding_config: EmbeddingConfig,
    embeddings_dir: Path,
) -> tuple[list[DatasetRecord], SplitManifest, LoadedSplitFeatures, LoadedSplitFeatures]:
    """Load dataset, split manifest, and strictly validated train+dev embedding caches."""
    from toolselect.dataset import load_and_validate_dataset
    from toolselect.feature_cache import default_cache_dir_name
    from toolselect.splits import load_split_manifest

    records = load_and_validate_dataset(dataset_path, catalog)
    split_manifest = load_split_manifest(splits_path)
    versions = sorted({r.dataset_version for r in records})
    if len(versions) != 1:
        raise ValueError(f"Expected single dataset_version, got {versions}.")
    ds_version = versions[0]

    train_cache = embeddings_dir / default_cache_dir_name(ds_version, "minilm_l6_v2", "train")
    dev_cache = embeddings_dir / default_cache_dir_name(ds_version, "minilm_l6_v2", "dev")

    train_features = load_verified_split_features(
        train_cache,
        split_name="train",
        records=records,
        catalog=catalog,
        split_manifest=split_manifest,
        embedding_config=embedding_config,
        operation="fit_model",
    )
    dev_features = load_verified_split_features(
        dev_cache,
        split_name="dev",
        records=records,
        catalog=catalog,
        split_manifest=split_manifest,
        embedding_config=embedding_config,
        operation="model_selection",
    )
    return records, split_manifest, train_features, dev_features
