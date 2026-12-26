"""Reproducible Phase 4 experiment runner, tracking, persistence, and benchmarking.

Key guarantees:
- ``pilot_test`` is sealed during Phase 4 model selection and hyperparameter
  tuning. Cross-validation runs strictly on the ``train`` + ``dev`` supported
  pool (``single_tool`` and ``missing_arguments``).
- Group-aware K-fold assignment prevents paraphrase groups from crossing folds.
- Vectorizer fitting happens strictly inside each training fold via
  ``SklearnToolClassifier``.
- Experiment manifests record dataset/catalog/split/config/artifact SHA-256
  hashes, dependency versions, Git state, CPU thread settings, convergence
  warnings, fold variability, slice metrics, and real CPU/RAM benchmarks.
- Security note: Joblib/pickle artifacts must NEVER be loaded from untrusted
  sources. Checksum verification detects accidental corruption or drift, not
  malicious replacement when an attacker controls both file and metadata.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from toolselect import __version__
from toolselect.baselines import (
    ClassicalModelConfig,
    KeywordToolRouter,
    SklearnToolClassifier,
    prepare_text_input,
)
from toolselect.catalog import ToolCatalog
from toolselect.dataset import DatasetRecord, LabelType, compute_dataset_hash, extract_model_inputs
from toolselect.evaluation import (
    ToolPrediction,
    analyze_top_confusions,
    compute_classification_metrics,
    compute_slice_metrics,
    summarize_fold_metrics,
    summarize_non_supported_behavior,
)
from toolselect.splits import SplitManifest, assign_group_kfold, guard_split_access

SUPPORTED_LABEL_TYPES: Final[tuple[LabelType, ...]] = (
    LabelType.SINGLE_TOOL,
    LabelType.MISSING_ARGUMENTS,
)

DEFAULT_BENCHMARK_QUERIES: Final[tuple[str, ...]] = (
    "Find all overdue invoices for Acme Corp from November.",
    "Show me the itemized line items on invoice INV-2026-014.",
    "Did payment PAY-8812 settle or bounce at the processor?",
    "Create a draft invoice for cust_204 in USD due 2027-01-15 for consulting hours.",
    "Flag invoice INV-2026-089 as a duplicate charge dispute.",
    "Draft an email to billing@acme.example about the outage, do not send it yet.",
    "Send an email immediately to buyer@acme.example with shipping confirmation.",
    "Post an update in #ops-alerts that checkout latency recovered.",
    "Remind me tomorrow at 09:00 UTC to check the vendor renewal.",
    "Search past emails from alice@example.com mentioning Q4 billing.",
    "List urgent open support tickets from enterprise customers.",
    "Open a new support ticket for cust_302 about SSO login failures.",
    "Mark ticket TKT-4091 as resolved after deploying the patch.",
    "Escalate ticket TKT-7820 to security tier_3 for suspected breach.",
    "Add an internal note to ticket TKT-4091 summarizing database timeout logs.",
    "List pending commerce orders placed over the last seven days.",
    "Check whether order ORD-4821 has already shipped and get tracking.",
    "Check remaining warehouse inventory for SKU-1042.",
    "Cancel unshipped order ORD-4821 because the customer chose the wrong size.",
    "Request a $49.99 refund for order ORD-4821 because the item arrived damaged.",
    "Show all blocked tasks in project billing-v2.",
    "Create a high-priority task in billing-v2 titled 'Add export tests'.",
    "Reassign task TSK-204 to user_14.",
    "Mark task TSK-204 as done after code review approval.",
    "Give me the sprint summary for SPR-2026-12 in project platform.",
    "Search internal SOPs for the refund approval limit policy.",
    "Open document DOC-312 and display the full unmodified text.",
    "Create a new SOP document for incident escalation guidelines.",
    "Archive outdated onboarding guide DOC-104 because v2 replaced it.",
    "Summarize document DOC-312 in five bullet points.",
)


class ExperimentSuiteConfig(BaseModel):
    """Schema for a reproducible classical baseline suite YAML file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suite_name: str = Field(min_length=1)
    include_splits: tuple[str, ...] = ("train", "dev")
    eval_split: str | None = None
    sealed_splits: tuple[str, ...] = ("pilot_test",)
    include_needs_review: bool = True
    n_folds: int = Field(default=5, ge=2, le=10)
    seed: int = Field(default=42, ge=0)
    num_threads: int = Field(default=6, ge=1, le=128)
    top_k: int = Field(default=5, ge=1, le=30)
    include_keyword_baseline: bool = True
    use_template_aware_kfold: bool = False
    models: tuple[ClassicalModelConfig, ...] = ()


def load_experiment_suite_config(path: str | Path) -> ExperimentSuiteConfig:
    """Load and strictly validate a baseline suite YAML configuration."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ValueError(f"Experiment config not found: {cfg_path}")
    try:
        parsed = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Failed to read experiment config {cfg_path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Experiment config root must be a YAML mapping: {cfg_path}")
    try:
        return ExperimentSuiteConfig.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f"Invalid experiment config {cfg_path}:\n{exc}") from exc


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def _safe_pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_state() -> dict[str, Any]:
    """Read local Git commit and dirty flag safely without modifying repo."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        branch = subprocess.run(
            ["git", "branch", "--show-current"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return {
            "commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "branch": branch.stdout.strip() if branch.returncode == 0 else None,
            "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        }
    except (OSError, subprocess.TimeoutExpired):
        return {"commit": None, "branch": None, "dirty": None}


def collect_environment_metadata(num_threads: int) -> dict[str, Any]:
    """Capture actual runtime versions, hardware counts, and Git state."""
    mem_info: dict[str, Any] = {}
    try:
        import psutil

        vm = psutil.virtual_memory()
        mem_info = {
            "total_ram_mib": round(vm.total / (1024 * 1024), 1),
            "available_ram_mib": round(vm.available / (1024 * 1024), 1),
        }
    except ImportError:
        mem_info = {"total_ram_mib": None, "available_ram_mib": None}

    return {
        "toolselect_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "configured_num_threads": num_threads,
        "memory": mem_info,
        "dependencies": {
            "pydantic": _safe_pkg_version("pydantic"),
            "pyyaml": _safe_pkg_version("PyYAML"),
            "numpy": _safe_pkg_version("numpy"),
            "scipy": _safe_pkg_version("scipy"),
            "scikit-learn": _safe_pkg_version("scikit-learn"),
            "joblib": _safe_pkg_version("joblib"),
            "threadpoolctl": _safe_pkg_version("threadpoolctl"),
            "psutil": _safe_pkg_version("psutil"),
        },
        "git": _git_state(),
    }


def _thread_limit_context(num_threads: int) -> Any:
    try:
        from threadpoolctl import threadpool_limits

        return threadpool_limits(limits=num_threads)
    except ImportError:
        return nullcontext()


def select_split_records(
    records: Sequence[DatasetRecord],
    manifest: SplitManifest,
    *,
    include_splits: Sequence[str],
    sealed_splits: Sequence[str] = ("pilot_test", "calibration", "policy", "test"),
    supported_only: bool = True,
    allow_pilot_cv: bool = True,
) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    """Select pool records from approved splits while enforcing split roles.

    Returns ``(supported_pool, non_supported_pool)``.
    """
    guard_split_access(
        include_splits,
        "fit_model",
        manifest_hash=manifest.content_hash(),
        allow_pilot_cv=allow_pilot_cv,
    )
    overlap = set(include_splits) & set(sealed_splits)
    if overlap:
        raise ValueError(f"Sealed splits cannot be included in CV pool: {sorted(overlap)}.")
    missing = [s for s in include_splits if s not in manifest.split_example_ids]
    if missing:
        raise ValueError(f"Requested split(s) not found in manifest: {missing}.")

    allowed_ids = {eid for s in include_splits for eid in manifest.split_example_ids[s]}
    sealed_ids = {
        eid
        for s in sealed_splits
        if s in manifest.split_example_ids
        for eid in manifest.split_example_ids[s]
    }
    if allowed_ids & sealed_ids:
        raise RuntimeError("Split integrity violation: allowed and sealed IDs overlap.")

    selected = sorted(
        (r for r in records if r.example_id in allowed_ids),
        key=lambda r: r.example_id,
    )
    supported = [r for r in selected if r.label_type in SUPPORTED_LABEL_TYPES]
    non_supported = [r for r in selected if r.label_type not in SUPPORTED_LABEL_TYPES]
    if supported_only:
        return supported, non_supported
    return selected, non_supported


def build_verified_group_folds(
    pool: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    *,
    n_folds: int = 5,
    seed: int = 42,
    include_template_families: bool = False,
) -> dict[int, tuple[list[DatasetRecord], list[DatasetRecord]]]:
    """Create deterministic group-aware folds and assert zero group/id leakage."""
    fold_ids = assign_group_kfold(
        list(pool),
        n_folds=n_folds,
        seed=seed,
        include_template_families=include_template_families,
    )
    by_id = {r.example_id: r for r in pool}
    folds: dict[int, tuple[list[DatasetRecord], list[DatasetRecord]]] = {}
    all_tools = set(catalog.tool_ids)

    for fidx in range(n_folds):
        val_set = set(fold_ids[fidx])
        val_recs = [by_id[eid] for eid in sorted(val_set)]
        train_recs = [
            r for r in sorted(pool, key=lambda x: x.example_id) if r.example_id not in val_set
        ]

        train_groups = {r.group_id for r in train_recs}
        val_groups = {r.group_id for r in val_recs}
        if train_groups & val_groups:
            raise RuntimeError(
                f"Group leakage in fold {fidx}: {sorted(train_groups & val_groups)[:5]}"
            )
        if include_template_families:
            train_tfs = {r.template_family_id for r in train_recs if r.template_family_id}
            val_tfs = {r.template_family_id for r in val_recs if r.template_family_id}
            if train_tfs & val_tfs:
                raise RuntimeError(
                    f"Template-family leakage in fold {fidx}: {sorted(train_tfs & val_tfs)[:5]}"
                )
        train_tools = {r.target_tool for r in train_recs if r.target_tool is not None}
        val_tools = {r.target_tool for r in val_recs if r.target_tool is not None}
        missing_train = sorted(all_tools - train_tools)
        if missing_train:
            raise ValueError(
                f"Fold {fidx} training split is missing supported tool(s): {missing_train}. "
                "Reduce n_folds or inspect dataset coverage."
            )
        if len(val_tools) < len(all_tools):
            # Allowed for very small pools, explicitly reported by callers.
            pass
        folds[fidx] = (train_recs, val_recs)
    return folds


def _extract_xy(records: Sequence[DatasetRecord]) -> tuple[list[str], list[str]]:
    """Extract ONLY approved model inputs and gold tool labels (anti-leakage)."""
    texts: list[str] = []
    labels: list[str] = []
    for rec in records:
        if rec.target_tool is None:
            raise ValueError(
                f"Record {rec.example_id!r} (label_type={rec.label_type.value}) has no target_tool."
            )
        inp = extract_model_inputs(rec)
        texts.append(prepare_text_input(inp["text"] or "", inp["context"]))
        labels.append(rec.target_tool)
    return texts, labels


def _measure_process_rss_mib() -> tuple[float | None, float | None, str]:
    """Return (current_rss_mib, peak_rss_mib, measurement_method)."""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        rss = round(mi.rss / (1024 * 1024), 2)
        if hasattr(mi, "peak_wset"):
            peak = round(mi.peak_wset / (1024 * 1024), 2)
            return rss, peak, "psutil.memory_info (rss + Windows peak_wset)"
        return rss, None, "psutil.memory_info (rss only)"
    except ImportError:
        return None, None, "unavailable (psutil not installed)"


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def benchmark_router(
    router: KeywordToolRouter | SklearnToolClassifier,
    queries: Sequence[str] = DEFAULT_BENCHMARK_QUERIES,
    *,
    artifact_path: Path | None = None,
    warmup_runs: int = 20,
    measure_repeats: int = 5,
    top_k: int = 5,
    num_threads: int = 6,
) -> dict[str, Any]:
    """Benchmark warm end-to-end inference latency, artifact size, and process RSS."""
    if not queries:
        raise ValueError("queries must be non-empty.")

    cold_load_ms: float | None = None
    artifact_bytes: int | None = None
    if artifact_path is not None and artifact_path.is_file():
        artifact_bytes = artifact_path.stat().st_size
        if isinstance(router, SklearnToolClassifier):
            import joblib

            t0 = time.perf_counter()
            _ = joblib.load(artifact_path)
            cold_load_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    rss_before, peak_before, mem_method = _measure_process_rss_mib()
    with _thread_limit_context(num_threads):
        for i in range(warmup_runs):
            _ = router.predict_texts([queries[i % len(queries)]], top_k=top_k)

        latencies_ms: list[float] = []
        for _ in range(measure_repeats):
            for q in queries:
                t0 = time.perf_counter()
                _ = router.predict_texts([q], top_k=top_k)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    rss_after, peak_after, _ = _measure_process_rss_mib()
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    vocab_size = router.vocabulary_size() if isinstance(router, SklearnToolClassifier) else 0

    return {
        "n_queries": len(queries),
        "warmup_runs": warmup_runs,
        "measure_repeats": measure_repeats,
        "measured_calls": len(latencies_ms),
        "num_threads": num_threads,
        "cold_load_ms": cold_load_ms,
        "latency_ms": {
            "mean": round(mean_ms, 4),
            "p50": round(_percentile(latencies_ms, 0.50), 4),
            "p95": round(_percentile(latencies_ms, 0.95), 4),
            "min": round(min(latencies_ms), 4),
            "max": round(max(latencies_ms), 4),
        },
        "throughput_qps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
        "artifact_bytes": artifact_bytes,
        "vocabulary_size": vocab_size,
        "memory_mib": {
            "rss_before": rss_before,
            "rss_after": rss_after,
            "rss_delta": (
                round(rss_after - rss_before, 2)
                if rss_before is not None and rss_after is not None
                else None
            ),
            "peak_wset_or_rss": peak_after if peak_after is not None else peak_before,
            "method": mem_method,
            "limitation": (
                "Process RSS/peak_wset includes the Python interpreter and imported libraries; "
                "it is NOT equal to serialized model artifact size or system-wide RAM usage."
            ),
        },
    }


def _save_jsonl_dicts(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, sort_keys=True, ensure_ascii=False) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_model_artifact(
    model: SklearnToolClassifier,
    *,
    artifact_path: Path,
    catalog: ToolCatalog,
    dataset_version: str,
    dataset_hash: str,
    split_manifest_hash: str,
    experiment_id: str,
) -> dict[str, Any]:
    """Persist a fitted SklearnToolClassifier via joblib with metadata & SHA-256."""
    import joblib

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": "1.0.0",
        "experiment_id": experiment_id,
        "model_family": model.model_family,
        "score_kind": model.score_kind.value,
        "classes": list(model.classes_),
        "config": model.config.model_dump(mode="json"),
        "catalog_id": catalog.catalog_id,
        "catalog_version": catalog.catalog_version,
        "catalog_hash": catalog.content_hash(),
        "dataset_version": dataset_version,
        "dataset_hash": dataset_hash,
        "split_manifest_hash": split_manifest_hash,
        "feature_schema": ["text", "context"],
        "pipeline": model._require_fitted(),
    }
    joblib.dump(payload, artifact_path, compress=3)
    return {
        "artifact_path": str(artifact_path),
        "artifact_sha256": sha256_file(artifact_path),
        "artifact_bytes": artifact_path.stat().st_size,
        "security_warning": (
            "Serialized with joblib/pickle. NEVER load artifacts from untrusted sources."
        ),
    }


def load_model_artifact(
    artifact_path: str | Path,
    *,
    expected_catalog_hash: str | None = None,
    expected_artifact_sha256: str | None = None,
) -> tuple[SklearnToolClassifier, dict[str, Any]]:
    """Load a trusted local ToolSelect joblib artifact and verify compatibility."""
    import joblib

    path = Path(artifact_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    actual_sha = sha256_file(path)
    if expected_artifact_sha256 is not None and actual_sha != expected_artifact_sha256:
        raise ValueError(
            f"Artifact SHA-256 mismatch for {path}: expected {expected_artifact_sha256}, "
            f"got {actual_sha}."
        )

    payload = joblib.load(path)
    if not isinstance(payload, dict) or payload.get("format_version") != "1.0.0":
        raise ValueError(f"Unsupported or invalid ToolSelect model artifact format: {path}")
    if payload.get("feature_schema") != ["text", "context"]:
        raise ValueError(f"Incompatible feature_schema in artifact {path}.")
    if expected_catalog_hash is not None and payload.get("catalog_hash") != expected_catalog_hash:
        raise ValueError(
            f"Catalog hash mismatch: artifact expects {payload.get('catalog_hash')}, "
            f"loaded catalog has {expected_catalog_hash}."
        )

    cfg = ClassicalModelConfig.model_validate(payload["config"])
    model = SklearnToolClassifier(cfg)
    model.pipeline = payload["pipeline"]
    model.classes_ = tuple(str(c) for c in payload["classes"])
    meta = {k: v for k, v in payload.items() if k != "pipeline"}
    meta["artifact_sha256"] = actual_sha
    return model, meta


def run_cv_experiment(
    *,
    experiment_id: str,
    model_name: str,
    model_family: str,
    model_config: ClassicalModelConfig | None,
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    split_manifest: SplitManifest,
    include_splits: Sequence[str] = ("train", "dev"),
    eval_split: str | None = None,
    sealed_splits: Sequence[str] = ("pilot_test",),
    include_needs_review: bool = True,
    use_template_aware_kfold: bool = False,
    n_folds: int = 5,
    seed: int = 42,
    num_threads: int = 6,
    top_k: int = 5,
    output_dir: Path | None = None,
    save_artifact: bool = True,
    run_benchmark: bool = True,
) -> dict[str, Any]:
    """Run one complete, leakage-safe group-aware CV baseline experiment."""
    allow_pilot_cv = "dev" in include_splits and eval_split is None
    raw_supported_pool, non_supported_pool = select_split_records(
        records,
        split_manifest,
        include_splits=include_splits,
        sealed_splits=sealed_splits,
        allow_pilot_cv=allow_pilot_cv,
    )
    train_needs_review_total = sum(
        1 for r in raw_supported_pool if r.review_status.value == "needs_review"
    )
    if include_needs_review:
        supported_pool = raw_supported_pool
        excluded_needs_review_train = 0
    else:
        supported_pool = [r for r in raw_supported_pool if r.review_status.value != "needs_review"]
        excluded_needs_review_train = train_needs_review_total

    dev_supported: list[DatasetRecord] = []
    dev_non_supported: list[DatasetRecord] = []
    if eval_split is not None:
        if eval_split in include_splits or eval_split in sealed_splits:
            raise ValueError(
                f"eval_split {eval_split!r} must not overlap include_splits or sealed_splits."
            )
        guard_split_access(
            [eval_split],
            "model_selection",
            manifest_hash=split_manifest.content_hash(),
        )
        eval_ids = set(split_manifest.split_example_ids.get(eval_split, ()))
        if not eval_ids:
            raise ValueError(f"eval_split {eval_split!r} not found or empty in split manifest.")
        eval_all = sorted(
            (r for r in records if r.example_id in eval_ids), key=lambda r: r.example_id
        )
        dev_supported = [r for r in eval_all if r.label_type in SUPPORTED_LABEL_TYPES]
        dev_non_supported = [r for r in eval_all if r.label_type not in SUPPORTED_LABEL_TYPES]

    folds = build_verified_group_folds(
        supported_pool,
        catalog,
        n_folds=n_folds,
        seed=seed,
        include_template_families=use_template_aware_kfold,
    )
    canonical_labels = list(catalog.tool_ids)

    fold_metrics: list[dict[str, Any]] = []
    fold_timings: list[dict[str, Any]] = []
    total_conv_warnings = 0
    all_warnings: list[str] = []
    oof_pred_by_id: dict[str, ToolPrediction] = {}

    with _thread_limit_context(num_threads):
        for fidx in range(n_folds):
            train_recs, val_recs = folds[fidx]
            x_train, y_train = _extract_xy(train_recs)
            _, y_val = _extract_xy(val_recs)

            if model_family == "keyword_rules":
                router: KeywordToolRouter | SklearnToolClassifier = KeywordToolRouter(
                    allowed_tools=canonical_labels
                )
                t0 = time.perf_counter()
                preds = router.predict_records(val_recs, top_k=top_k)
                inf_ms = (time.perf_counter() - t0) * 1000.0
                fold_timings.append(
                    {
                        "fold": fidx,
                        "n_train": len(train_recs),
                        "n_val": len(val_recs),
                        "vectorizer_fit_ms": 0.0,
                        "classifier_fit_ms": 0.0,
                        "total_fit_ms": 0.0,
                        "val_predict_ms": round(inf_ms, 3),
                        "vocabulary_size": 0,
                        "convergence_warnings": 0,
                    }
                )
            else:
                assert model_config is not None
                clf = SklearnToolClassifier(model_config)
                fit_diag = clf.fit(x_train, y_train)
                t0 = time.perf_counter()
                preds = clf.predict_records(val_recs, top_k=top_k)
                inf_ms = (time.perf_counter() - t0) * 1000.0
                total_conv_warnings += fit_diag.convergence_warnings
                all_warnings.extend(fit_diag.warning_messages)
                fold_timings.append(
                    {
                        "fold": fidx,
                        "n_train": fit_diag.n_train_samples,
                        "n_val": len(val_recs),
                        "vectorizer_fit_ms": fit_diag.vectorizer_fit_ms,
                        "classifier_fit_ms": fit_diag.classifier_fit_ms,
                        "total_fit_ms": fit_diag.total_fit_ms,
                        "val_predict_ms": round(inf_ms, 3),
                        "vocabulary_size": fit_diag.vocabulary_size,
                        "convergence_warnings": fit_diag.convergence_warnings,
                    }
                )

            for p in preds:
                oof_pred_by_id[p.example_id] = p

            fm = compute_classification_metrics(
                y_val,
                preds,
                labels=canonical_labels,
                k_values=(1, 3, 5),
            )
            fm["fold"] = fidx
            fold_metrics.append(fm)

    ordered_pool = sorted(supported_pool, key=lambda r: r.example_id)
    _, oof_y_true = _extract_xy(ordered_pool)
    oof_preds = [oof_pred_by_id[r.example_id] for r in ordered_pool]

    oof_metrics = compute_classification_metrics(
        oof_y_true,
        oof_preds,
        labels=canonical_labels,
        k_values=(1, 3, 5),
    )
    fold_summary = summarize_fold_metrics(fold_metrics)
    slice_metrics = compute_slice_metrics(ordered_pool, oof_preds, labels=canonical_labels)
    top_confusions = analyze_top_confusions(
        oof_metrics["confusion_matrix"], oof_metrics["labels"], limit=15
    )

    # Fit full train+dev supported model for artifact persistence, feature inspection,
    # non-supported diagnostic, and end-to-end benchmarking (pilot_test stays SEALED!).
    dataset_hash = compute_dataset_hash(records)
    dataset_version = sorted({r.dataset_version for r in records})[0]
    full_x, full_y = _extract_xy(ordered_pool)

    artifact_info: dict[str, Any] | None = None
    model_dims: dict[str, Any] = {}
    top_features: dict[str, list[dict[str, Any]]] = {}
    non_supported_diag: dict[str, Any] = {}
    dev_metrics: dict[str, Any] | None = None
    dev_slice_metrics: dict[str, Any] | None = None
    dev_top_confusions: list[dict[str, Any]] | None = None
    dev_non_supported_diag: dict[str, Any] | None = None
    benchmark_info: dict[str, Any] | None = None

    exp_dir = output_dir / experiment_id if output_dir is not None else None
    full_fit_ms = 0.0
    with _thread_limit_context(num_threads):
        if model_family == "keyword_rules":
            full_router: KeywordToolRouter | SklearnToolClassifier = KeywordToolRouter(
                allowed_tools=canonical_labels
            )
            model_dims = full_router.fit_metadata()
            if non_supported_pool:
                ns_preds = full_router.predict_records(non_supported_pool, top_k=top_k)
                non_supported_diag = summarize_non_supported_behavior(non_supported_pool, ns_preds)
            if dev_supported:
                _, dev_y = _extract_xy(dev_supported)
                dev_preds = full_router.predict_records(dev_supported, top_k=top_k)
                dev_metrics = compute_classification_metrics(
                    dev_y, dev_preds, labels=canonical_labels, k_values=(1, 3, 5)
                )
                dev_slice_metrics = compute_slice_metrics(
                    dev_supported, dev_preds, labels=canonical_labels
                )
                dev_top_confusions = analyze_top_confusions(
                    dev_metrics["confusion_matrix"], dev_metrics["labels"], limit=15
                )
            if dev_non_supported:
                dns_preds = full_router.predict_records(dev_non_supported, top_k=top_k)
                dev_non_supported_diag = summarize_non_supported_behavior(
                    dev_non_supported, dns_preds
                )
            if run_benchmark:
                benchmark_info = benchmark_router(full_router, top_k=top_k, num_threads=num_threads)
            score_kind = full_router.score_kind.value
        else:
            assert model_config is not None
            full_clf = SklearnToolClassifier(model_config)
            full_fit = full_clf.fit(full_x, full_y)
            full_fit_ms = full_fit.total_fit_ms
            model_dims = full_clf.model_dimensions()
            model_dims["full_fit"] = {
                "vectorizer_fit_ms": full_fit.vectorizer_fit_ms,
                "classifier_fit_ms": full_fit.classifier_fit_ms,
                "total_fit_ms": full_fit.total_fit_ms,
                "convergence_warnings": full_fit.convergence_warnings,
            }
            top_features = full_clf.top_features_per_class(top_n=6)
            if non_supported_pool:
                ns_preds = full_clf.predict_records(non_supported_pool, top_k=top_k)
                non_supported_diag = summarize_non_supported_behavior(non_supported_pool, ns_preds)
            if dev_supported:
                _, dev_y = _extract_xy(dev_supported)
                dev_preds = full_clf.predict_records(dev_supported, top_k=top_k)
                dev_metrics = compute_classification_metrics(
                    dev_y, dev_preds, labels=canonical_labels, k_values=(1, 3, 5)
                )
                dev_slice_metrics = compute_slice_metrics(
                    dev_supported, dev_preds, labels=canonical_labels
                )
                dev_top_confusions = analyze_top_confusions(
                    dev_metrics["confusion_matrix"], dev_metrics["labels"], limit=15
                )
            if dev_non_supported:
                dns_preds = full_clf.predict_records(dev_non_supported, top_k=top_k)
                dev_non_supported_diag = summarize_non_supported_behavior(
                    dev_non_supported, dns_preds
                )
            model_file: Path | None = None
            if save_artifact and exp_dir is not None:
                model_file = exp_dir / "model.joblib"
                artifact_info = save_model_artifact(
                    full_clf,
                    artifact_path=model_file,
                    catalog=catalog,
                    dataset_version=dataset_version,
                    dataset_hash=dataset_hash,
                    split_manifest_hash=split_manifest.content_hash(),
                    experiment_id=experiment_id,
                )
            if run_benchmark:
                benchmark_info = benchmark_router(
                    full_clf,
                    artifact_path=model_file,
                    top_k=top_k,
                    num_threads=num_threads,
                )
            score_kind = full_clf.score_kind.value

    cfg_payload = (
        model_config.model_dump(mode="json")
        if model_config is not None
        else {"name": model_name, "model_family": "keyword_rules"}
    )
    is_pilot = dataset_version == "pilot-v0.1"
    status_label = (
        "provisional_synthetic_pilot" if is_pilot else "provisional_synthetic_draft_unreviewed"
    )
    total_cv_fit_ms = round(sum(float(t["total_fit_ms"]) for t in fold_timings), 3)
    record_data: dict[str, Any] = {
        "experiment_id": experiment_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "status": status_label,
        "model_name": model_name,
        "model_family": model_family,
        "score_kind": score_kind,
        "score_calibration_status": "uncalibrated",
        "config": cfg_payload,
        "config_hash": sha256_canonical_json(cfg_payload),
        "dataset": {
            "version": dataset_version,
            "hash": dataset_hash,
            "total_records": len(records),
            "cv_pool_supported_records": len(ordered_pool),
            "cv_pool_non_supported_records_diagnostic_only": len(non_supported_pool),
            "eval_split": eval_split,
            "eval_split_supported_records": len(dev_supported),
            "eval_split_non_supported_diagnostic_only": len(dev_non_supported),
            "include_splits": list(include_splits),
            "sealed_splits_untouched": list(sealed_splits),
            "needs_review_handling": {
                "include_needs_review": include_needs_review,
                "train_needs_review_total": train_needs_review_total,
                "train_needs_review_excluded": excluded_needs_review_train,
                "dev_needs_review_total": sum(
                    1 for r in dev_supported if r.review_status.value == "needs_review"
                ),
            },
            "class_support": dict(sorted(Counter(full_y).items())),
        },
        "catalog": {
            "id": catalog.catalog_id,
            "version": catalog.catalog_version,
            "hash": catalog.content_hash(),
            "tool_count": len(catalog.tools),
        },
        "split_manifest_hash": split_manifest.content_hash(),
        "cv_protocol": {
            "algorithm": "greedy_stratified_group_kfold_v1",
            "include_template_families": use_template_aware_kfold,
            "n_folds": n_folds,
            "seed": seed,
            "vectorizer_fit_scope": "train_fold_only",
            "total_cv_fit_ms": total_cv_fit_ms,
            "full_fit_ms": full_fit_ms,
            "pilot_test_touched": False,
            "sealed_splits_touched": False,
        },
        "environment": collect_environment_metadata(num_threads),
        "convergence_warnings_total": total_conv_warnings,
        "warnings_sample": all_warnings[:10],
        "fold_timings": fold_timings,
        "fold_summary": fold_summary,
        "fold_metrics": [
            {
                "fold": fm["fold"],
                "n_samples": fm["n_samples"],
                "accuracy": fm["accuracy"],
                "macro_precision": fm["macro_precision"],
                "macro_recall": fm["macro_recall"],
                "macro_f1": fm["macro_f1"],
                "weighted_f1": fm["weighted_f1"],
                "top_k_recall": fm["top_k_recall"],
                "mrr": fm["mrr"],
                "no_match_count": fm["no_match_count"],
                "absent_labels": fm["absent_labels"],
            }
            for fm in fold_metrics
        ],
        "oof_metrics": oof_metrics,
        "slice_metrics": slice_metrics,
        "top_confusions": top_confusions,
        "non_supported_diagnostic_only": non_supported_diag,
        "dev_metrics": dev_metrics,
        "dev_slice_metrics": dev_slice_metrics,
        "dev_top_confusions": dev_top_confusions,
        "dev_non_supported_diagnostic_only": dev_non_supported_diag,
        "model_dimensions": model_dims,
        "top_features_per_class": top_features,
        "artifact": artifact_info,
        "benchmark": benchmark_info,
        "limitations": [
            f"Provisional result on 100% synthetic, unreviewed dataset ({dataset_version}).",
            "Scores are uncalibrated; do not interpret as calibrated probabilities or OOD scores.",
            f"Sealed splits {list(sealed_splits)} were kept untouched.",
            "Non-supported diagnostic is NOT OOD detection.",
            "Metrics are NOT directly comparable across different dataset versions or protocols.",
        ],
    }

    if exp_dir is not None:
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "experiment.json").write_text(
            json.dumps(record_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        oof_rows = [
            {
                **oof_pred_by_id[r.example_id].to_dict(),
                "gold_tool": r.target_tool,
                "label_type": r.label_type.value,
                "difficulty": r.difficulty.value,
                "domain": r.domain,
            }
            for r in ordered_pool
        ]
        _save_jsonl_dicts(exp_dir / "oof_predictions.jsonl", oof_rows)

    return record_data


def load_experiments(experiments_dir: str | Path) -> list[dict[str, Any]]:
    """Load all ``experiment.json`` files directly beneath ``experiments_dir``."""
    root = Path(experiments_dir)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/experiment.json")):
        out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


def create_owner_review_sample(
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    split_manifest: SplitManifest,
    *,
    seed: int = 42,
    sample_size: int = 90,
) -> dict[str, Any]:
    """Generate a deterministic, prioritized owner review manifest (read-only).

    Never mutates the dataset or marks any item as human-reviewed.
    """
    import random

    from toolselect.dedup import normalize_text

    id_to_split = {
        eid: sname for sname, eids in split_manifest.split_example_ids.items() for eid in eids
    }
    cat_norms: set[str] = set()
    for tool in catalog.tools:
        for ex in tool.positive_examples:
            cat_norms.add(normalize_text(ex))
        for ex in tool.negative_examples:
            cat_norms.add(normalize_text(ex.text))

    rng = random.Random(seed)
    ordered = sorted(records, key=lambda r: r.example_id)

    selected: dict[str, str] = {}

    def _pick(items: list[DatasetRecord], limit: int, reason: str) -> None:
        pool = [r for r in items if r.example_id not in selected]
        rng.shuffle(pool)
        for r in pool[:limit]:
            selected[r.example_id] = reason

    # Prioritize highest-risk audit buckets first
    cat_overlap = [r for r in ordered if normalize_text(r.text) in cat_norms]
    _pick(cat_overlap, len(cat_overlap), "exact_catalog_example_overlap")
    _pick([r for r in ordered if r.contrast_group_id is not None], 10, "contrastive_pair")
    _pick([r for r in ordered if r.difficulty.value == "adversarial"], 7, "adversarial")
    _pick([r for r in ordered if r.difficulty.value == "challenge"], 7, "challenge")
    _pick([r for r in ordered if r.difficulty.value == "near_ood"], 12, "near_ood")
    _pick([r for r in ordered if r.label_type is LabelType.AMBIGUOUS], 12, "ambiguous")
    _pick([r for r in ordered if r.difficulty.value == "hard_negative"], 12, "hard_negative")
    _pick([r for r in ordered if r.label_type is LabelType.MISSING_ARGUMENTS], 10, "missing_args")
    _pick([r for r in ordered if r.label_type is LabelType.MULTI_INTENT], 6, "multi_intent")
    _pick([r for r in ordered if r.label_type is LabelType.NO_TOOL], 6, "no_tool")
    remaining = max(0, sample_size - len(selected))
    if remaining:
        _pick(
            [r for r in ordered if r.label_type is LabelType.SINGLE_TOOL],
            remaining,
            "random_single_tool",
        )

    by_id = {r.example_id: r for r in ordered}
    entries = [
        {
            "example_id": eid,
            "split": id_to_split.get(eid),
            "priority_reason": selected[eid],
            "text": by_id[eid].text,
            "label_type": by_id[eid].label_type.value,
            "target_tool": by_id[eid].target_tool,
            "candidate_tools": list(by_id[eid].candidate_tools),
            "missing_arguments": list(by_id[eid].missing_arguments),
            "difficulty": by_id[eid].difficulty.value,
            "group_id": by_id[eid].group_id,
            "current_review_status": by_id[eid].review_status.value,
            "owner_verdict": "pending",
            "owner_notes": "",
        }
        for eid in sorted(selected)
    ]

    return {
        "review_manifest_version": "1.0.0",
        "dataset_version": sorted({r.dataset_version for r in records})[0],
        "dataset_hash": compute_dataset_hash(records),
        "catalog_hash": catalog.content_hash(),
        "split_manifest_hash": split_manifest.content_hash(),
        "seed": seed,
        "sample_count": len(entries),
        "reason_counts": dict(sorted(Counter(selected.values()).items())),
        "notice": (
            "Generated for independent owner review. All entries remain unreviewed until "
            "the project owner inspects them manually."
        ),
        "items": entries,
    }
