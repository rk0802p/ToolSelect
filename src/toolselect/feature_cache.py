"""Reproducible, corruption-checked float32 embedding feature cache (Phase 6).

Each cached split directory stores:
- ``embeddings.npy``: contiguous float32 matrix ``(N, D)`` (no pickle).
- ``example_ids.json``: ordered list of ``N`` unique example IDs.
- ``manifest.json``: provenance, hashes, encoder spec, tokenizer & matrix stats,
  dependency versions, and extraction timing.

Safety & integrity invariants:
- Writes happen via temporary sibling files and atomic ``os.replace()`` with
  cleanup on interruption or error (no partial silent caches).
- Default Phase 6 split policy permits only ``train`` and ``dev``; sealed
  splits (``calibration``, ``policy``, ``test``, ``pilot_test``) require
  explicit authorization.
- Loading/validation detects missing files, leftover temp files, checksum
  drift, shape/dtype/norm violations, stale dataset/catalog/split/encoder
  hashes, and missing/duplicate/reordered example IDs.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from toolselect.catalog import ToolCatalog
from toolselect.dataset import DatasetRecord, compute_dataset_hash
from toolselect.embeddings import (
    EmbeddingConfig,
    EncoderError,
    FrozenMiniLMEncoder,
    get_embedding_dependency_versions,
    sha256_file,
    validate_embedding_matrix,
)
from toolselect.splits import SplitManifest

FEATURE_CACHE_SCHEMA_VERSION: Final[str] = "1.0.0"
EMBEDDINGS_FILENAME: Final[str] = "embeddings.npy"
EXAMPLE_IDS_FILENAME: Final[str] = "example_ids.json"
MANIFEST_FILENAME: Final[str] = "manifest.json"

ALLOWED_PHASE6_SPLITS: Final[frozenset[str]] = frozenset({"train", "dev"})
SEALED_SPLITS: Final[frozenset[str]] = frozenset({"calibration", "policy", "test", "pilot_test"})


class FeatureCacheError(RuntimeError):
    """Raised when a feature cache is missing, corrupted, stale, or disallowed."""


def default_cache_dir_name(dataset_version: str, model_tag: str, split_name: str) -> str:
    """Return a clean, portable directory slug for one cached split artifact."""
    ds_slug = dataset_version.replace(".", "_").replace("-", "_")
    return f"{model_tag}__{ds_slug}__{split_name}"


def enforce_split_policy(
    split_name: str,
    *,
    allow_sealed_splits: bool,
    authorization_reason: str | None,
) -> None:
    if split_name in ALLOWED_PHASE6_SPLITS:
        return
    if split_name in SEALED_SPLITS and (
        not allow_sealed_splits or not (authorization_reason and authorization_reason.strip())
    ):
        raise FeatureCacheError(
            f"Split {split_name!r} is sealed in Phase 6. Only {sorted(ALLOWED_PHASE6_SPLITS)} "
            "are allowed by default. Extracting sealed splits requires explicit "
            "allow_sealed_splits=True and a non-empty authorization_reason."
        )
    if split_name not in ALLOWED_PHASE6_SPLITS and split_name not in SEALED_SPLITS:
        raise FeatureCacheError(f"Unknown split name {split_name!r}.")


def _select_split_records(
    records: Sequence[DatasetRecord],
    manifest: SplitManifest,
    split_name: str,
) -> list[DatasetRecord]:
    if split_name not in manifest.split_example_ids:
        raise FeatureCacheError(
            f"Split {split_name!r} not found in split manifest. "
            f"Available: {sorted(manifest.split_example_ids)}."
        )
    target_ids = set(manifest.split_example_ids[split_name])
    selected = [rec for rec in records if rec.example_id in target_ids]
    found_ids = {rec.example_id for rec in selected}
    missing = sorted(target_ids - found_ids)
    if missing:
        raise FeatureCacheError(
            f"Split {split_name!r} references {len(missing)} missing example IDs "
            f"(first 5: {missing[:5]})."
        )
    return sorted(selected, key=lambda r: r.example_id)


def _check_no_temp_artifacts(cache_dir: Path) -> None:
    leftover = sorted(p.name for p in cache_dir.glob("*.tmp"))
    if leftover:
        raise FeatureCacheError(
            f"Partial/interrupted cache artifact(s) detected in {cache_dir}: {leftover}."
        )


def validate_feature_cache(
    cache_dir: str | Path,
    *,
    expected_dataset_hash: str | None = None,
    expected_dataset_version: str | None = None,
    expected_catalog_hash: str | None = None,
    expected_split_manifest_hash: str | None = None,
    expected_split_name: str | None = None,
    expected_spec_hash: str | None = None,
    expected_model_sha256: str | None = None,
    expected_example_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate file integrity, checksums, matrix invariants, and compatibility."""
    import numpy as np

    cdir = Path(cache_dir)
    if not cdir.is_dir():
        raise FeatureCacheError(f"Feature cache directory not found: {cdir}")

    _check_no_temp_artifacts(cdir)
    emb_path = cdir / EMBEDDINGS_FILENAME
    ids_path = cdir / EXAMPLE_IDS_FILENAME
    manifest_path = cdir / MANIFEST_FILENAME
    for p in (emb_path, ids_path, manifest_path):
        if not p.is_file():
            raise FeatureCacheError(f"Missing required cache file: {p}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FeatureCacheError(f"Corrupted cache manifest {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise FeatureCacheError(f"Cache manifest {manifest_path} must be a JSON object.")
    if manifest.get("cache_schema_version") != FEATURE_CACHE_SCHEMA_VERSION:
        raise FeatureCacheError(
            f"Unsupported cache_schema_version {manifest.get('cache_schema_version')!r}; "
            f"expected {FEATURE_CACHE_SCHEMA_VERSION!r}."
        )

    checksums = manifest.get("checksums") or {}
    actual_emb_sha = sha256_file(emb_path)
    actual_ids_sha = sha256_file(ids_path)
    if checksums.get("embeddings_npy_sha256") != actual_emb_sha:
        raise FeatureCacheError(
            f"Checksum mismatch for {emb_path}: expected "
            f"{checksums.get('embeddings_npy_sha256')}, got {actual_emb_sha}."
        )
    if checksums.get("example_ids_json_sha256") != actual_ids_sha:
        raise FeatureCacheError(
            f"Checksum mismatch for {ids_path}: expected "
            f"{checksums.get('example_ids_json_sha256')}, got {actual_ids_sha}."
        )

    try:
        example_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FeatureCacheError(f"Corrupted example_ids file {ids_path}: {exc}") from exc

    if not isinstance(example_ids, list) or not all(isinstance(x, str) for x in example_ids):
        raise FeatureCacheError(f"{ids_path} must contain a JSON array of strings.")
    if len(set(example_ids)) != len(example_ids):
        raise FeatureCacheError(f"Duplicate example IDs detected in {ids_path}.")

    try:
        matrix = np.load(emb_path, allow_pickle=False)
    except Exception as exc:
        raise FeatureCacheError(f"Failed to load {emb_path} (allow_pickle=False): {exc}") from exc

    enc = manifest.get("encoder") or {}
    expected_dim = int(enc.get("embedding_dim", -1))
    normalized = bool(enc.get("normalize_embeddings", False))
    try:
        validate_embedding_matrix(
            matrix,
            expected_dim=expected_dim,
            normalized=normalized,
            expected_rows=len(example_ids),
        )
    except EncoderError as exc:
        raise FeatureCacheError(f"Invalid cached matrix in {emb_path}: {exc}") from exc

    declared_shape = manifest.get("matrix_shape")
    if declared_shape != [int(matrix.shape[0]), int(matrix.shape[1])]:
        raise FeatureCacheError(
            f"Matrix shape mismatch vs manifest: manifest={declared_shape}, "
            f"actual={[int(matrix.shape[0]), int(matrix.shape[1])]}."
        )

    if expected_dataset_hash and manifest.get("dataset_hash") != expected_dataset_hash:
        raise FeatureCacheError(
            f"Stale dataset_hash: cache={manifest.get('dataset_hash')}, "
            f"expected={expected_dataset_hash}."
        )
    if expected_dataset_version and manifest.get("dataset_version") != expected_dataset_version:
        raise FeatureCacheError(
            f"Stale dataset_version: cache={manifest.get('dataset_version')}, "
            f"expected={expected_dataset_version}."
        )
    if expected_catalog_hash and manifest.get("catalog_hash") != expected_catalog_hash:
        raise FeatureCacheError(
            f"Stale catalog_hash: cache={manifest.get('catalog_hash')}, "
            f"expected={expected_catalog_hash}."
        )
    if (
        expected_split_manifest_hash
        and manifest.get("split_manifest_hash") != expected_split_manifest_hash
    ):
        raise FeatureCacheError(
            f"Stale split_manifest_hash: cache={manifest.get('split_manifest_hash')}, "
            f"expected={expected_split_manifest_hash}."
        )
    if expected_split_name and manifest.get("split_name") != expected_split_name:
        raise FeatureCacheError(
            f"Split name mismatch: cache={manifest.get('split_name')!r}, "
            f"expected={expected_split_name!r}."
        )
    if expected_spec_hash and enc.get("spec_hash") != expected_spec_hash:
        raise FeatureCacheError(
            f"Stale encoder spec_hash: cache={enc.get('spec_hash')}, expected={expected_spec_hash}."
        )
    if expected_model_sha256 and enc.get("model_sha256") != expected_model_sha256:
        raise FeatureCacheError(
            f"Encoder model_sha256 mismatch: cache={enc.get('model_sha256')}, "
            f"expected={expected_model_sha256}."
        )

    if expected_example_ids is not None:
        expected_list = list(expected_example_ids)
        if example_ids != expected_list:
            expected_set = set(expected_list)
            actual_set = set(example_ids)
            missing = sorted(expected_set - actual_set)
            extra = sorted(actual_set - expected_set)
            if missing or extra:
                raise FeatureCacheError(
                    f"Example-ID alignment mismatch: missing={len(missing)} "
                    f"(first 5: {missing[:5]}), extra={len(extra)} (first 5: {extra[:5]})."
                )
            raise FeatureCacheError(
                "Example-ID ordering mismatch: cached row order does not match expected order."
            )

    return manifest


def load_cached_embeddings(
    cache_dir: str | Path,
    *,
    expected_dataset_hash: str | None = None,
    expected_catalog_hash: str | None = None,
    expected_split_manifest_hash: str | None = None,
    expected_spec_hash: str | None = None,
    expected_example_ids: Sequence[str] | None = None,
) -> tuple[list[str], Any, dict[str, Any]]:
    """Validate and load a cached float32 embedding matrix and its metadata."""
    import numpy as np

    cdir = Path(cache_dir)
    manifest = validate_feature_cache(
        cdir,
        expected_dataset_hash=expected_dataset_hash,
        expected_catalog_hash=expected_catalog_hash,
        expected_split_manifest_hash=expected_split_manifest_hash,
        expected_spec_hash=expected_spec_hash,
        expected_example_ids=expected_example_ids,
    )
    example_ids = json.loads((cdir / EXAMPLE_IDS_FILENAME).read_text(encoding="utf-8"))
    matrix = np.load(cdir / EMBEDDINGS_FILENAME, allow_pickle=False)
    return example_ids, matrix, manifest


def write_feature_cache_atomic(
    cache_dir: str | Path,
    *,
    example_ids: Sequence[str],
    embeddings: Any,
    manifest_payload: dict[str, Any],
) -> dict[str, Any]:
    """Atomically write ``embeddings.npy``, ``example_ids.json``, and ``manifest.json``."""
    import numpy as np

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    emb_tmp = cdir / f"{EMBEDDINGS_FILENAME}.tmp"
    ids_tmp = cdir / f"{EXAMPLE_IDS_FILENAME}.tmp"
    man_tmp = cdir / f"{MANIFEST_FILENAME}.tmp"

    emb_final = cdir / EMBEDDINGS_FILENAME
    ids_final = cdir / EXAMPLE_IDS_FILENAME
    man_final = cdir / MANIFEST_FILENAME

    arr = np.ascontiguousarray(embeddings, dtype=np.float32)
    try:
        # Write via open file handle so NumPy never appends an extra ".npy" suffix.
        with emb_tmp.open("wb") as fh:
            np.save(fh, arr, allow_pickle=False)
        ids_bytes = (json.dumps(list(example_ids), ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
        ids_tmp.write_bytes(ids_bytes)

        emb_sha = sha256_file(emb_tmp)
        ids_sha = sha256_file(ids_tmp)
        full_manifest = dict(manifest_payload)
        full_manifest["checksums"] = {
            "embeddings_npy_sha256": emb_sha,
            "example_ids_json_sha256": ids_sha,
        }
        full_manifest["file_sizes_bytes"] = {
            EMBEDDINGS_FILENAME: emb_tmp.stat().st_size,
            EXAMPLE_IDS_FILENAME: ids_tmp.stat().st_size,
        }
        man_bytes = (
            json.dumps(full_manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        man_tmp.write_bytes(man_bytes)

        os.replace(emb_tmp, emb_final)
        os.replace(ids_tmp, ids_final)
        os.replace(man_tmp, man_final)
    except BaseException:
        for tmp in (emb_tmp, ids_tmp, man_tmp):
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        raise

    return full_manifest


def extract_and_cache_split_embeddings(
    *,
    encoder: FrozenMiniLMEncoder,
    config: EmbeddingConfig,
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    split_manifest: SplitManifest,
    split_manifest_path: str | Path,
    split_name: str,
    cache_dir: str | Path,
    overwrite: bool = False,
    allow_sealed_splits: bool = False,
    authorization_reason: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Extract (or reuse valid cached) float32 embeddings for one split.

    Returns ``(manifest, reused_existing_cache)``.
    """
    enforce_split_policy(
        split_name,
        allow_sealed_splits=allow_sealed_splits,
        authorization_reason=authorization_reason,
    )

    dataset_hash = compute_dataset_hash(list(records))
    catalog_hash = catalog.content_hash()
    split_hash = split_manifest.content_hash()
    spec_hash = config.spec_hash()

    split_records = _select_split_records(records, split_manifest, split_name)
    expected_ids = [rec.example_id for rec in split_records]
    cdir = Path(cache_dir)
    model_sha = encoder.artifacts.model_sha256 if encoder.artifacts is not None else None
    tok_sha = encoder.artifacts.tokenizer_sha256 if encoder.artifacts is not None else None

    if not overwrite and cdir.is_dir() and (cdir / MANIFEST_FILENAME).is_file():
        manifest = validate_feature_cache(
            cdir,
            expected_dataset_hash=dataset_hash,
            expected_catalog_hash=catalog_hash,
            expected_split_manifest_hash=split_hash,
            expected_split_name=split_name,
            expected_spec_hash=spec_hash,
            expected_model_sha256=model_sha,
            expected_example_ids=expected_ids,
        )
        return manifest, True

    # Measure token truncation stats strictly on approved model inputs.
    from toolselect.baselines import prepare_text_input
    from toolselect.dataset import extract_model_inputs

    approved_texts = [
        prepare_text_input(inp["text"] or "", inp["context"])
        for inp in (extract_model_inputs(r) for r in split_records)
    ]
    tok_stats = encoder.count_tokens_and_truncation(approved_texts)

    t0 = time.perf_counter()
    encoded_ids, matrix = encoder.encode_records(split_records)
    duration_ms = (time.perf_counter() - t0) * 1000.0

    if encoded_ids != expected_ids:
        raise FeatureCacheError("Internal alignment error: encoded IDs differ from expected IDs.")

    matrix_stats = validate_embedding_matrix(
        matrix,
        expected_dim=config.embedding_dim,
        normalized=config.normalize_embeddings,
        expected_rows=len(expected_ids),
    )

    dataset_versions = sorted({r.dataset_version for r in split_records})
    review_counts: dict[str, int] = {}
    for rec in split_records:
        key = rec.review_status.value
        review_counts[key] = review_counts.get(key, 0) + 1

    manifest_payload: dict[str, Any] = {
        "cache_schema_version": FEATURE_CACHE_SCHEMA_VERSION,
        "split_name": split_name,
        "split_policy": "phase6_dev_train_only"
        if split_name in ALLOWED_PHASE6_SPLITS
        else "authorized_sealed_split",
        "dataset_version": dataset_versions[0] if len(dataset_versions) == 1 else dataset_versions,
        "dataset_hash": dataset_hash,
        "catalog_id": catalog.catalog_id,
        "catalog_version": catalog.catalog_version,
        "catalog_hash": catalog_hash,
        "split_manifest_path": str(split_manifest_path).replace("\\", "/"),
        "split_manifest_hash": split_hash,
        "row_order": "sorted_example_id",
        "matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "dtype": str(matrix.dtype),
        "encoder": {
            "model_id": config.model_id,
            "revision": config.revision,
            "license": config.license,
            "runtime": config.runtime,
            "onnx_filename": config.onnx_filename,
            "tokenizer_filename": config.tokenizer_filename,
            "model_sha256": model_sha,
            "tokenizer_sha256": tok_sha,
            "model_bytes": encoder.artifacts.model_bytes if encoder.artifacts else None,
            "tokenizer_bytes": encoder.artifacts.tokenizer_bytes if encoder.artifacts else None,
            "pooling": config.pooling,
            "max_seq_length": config.max_seq_length,
            "normalize_embeddings": config.normalize_embeddings,
            "embedding_dim": config.embedding_dim,
            "dtype": config.dtype,
            "spec_hash": spec_hash,
            "config": config.model_dump(mode="json"),
        },
        "tokenizer_info": encoder.inspect_tokenizer_info(),
        "token_length_stats": tok_stats,
        "matrix_stats": matrix_stats,
        "dependencies": get_embedding_dependency_versions(),
        "extraction": {
            "created_utc": datetime.now(UTC).isoformat(),
            "duration_ms": round(duration_ms, 2),
            "throughput_rps": round(len(encoded_ids) / max(duration_ms / 1000.0, 1e-9), 2),
            "cold_load_ms": round(encoder.load_time_ms, 2),
            "input_fields": ["text", "context"],
            "batch_size": config.batch_size,
            "num_threads": config.num_threads,
            "provider": config.provider,
        },
        "review_status_counts": dict(sorted(review_counts.items())),
        "score_semantics_note": (
            "Frozen dense embeddings. Cosine similarities are uncalibrated geometric "
            "scores, NOT probabilities."
        ),
        "human_review_note": (
            "Provisional synthetic draft features; human review and independent "
            "human-authored challenge collection remain pending."
        ),
    }

    full_manifest = write_feature_cache_atomic(
        cdir,
        example_ids=encoded_ids,
        embeddings=matrix,
        manifest_payload=manifest_payload,
    )
    return full_manifest, False
