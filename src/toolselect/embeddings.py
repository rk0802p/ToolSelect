"""Frozen pretrained semantic encoder for ToolSelect (Phase 6).

Design summary:
- Runtime: CPU-only ONNX Runtime using the official upstream FP32 ONNX graph
  (``onnx/model.onnx``) and Rust-backed ``tokenizers`` WordPiece tokenizer
  (``tokenizer.json``) from ``sentence-transformers/all-MiniLM-L6-v2`` at a
  pinned 40-character Hugging Face commit revision.
- Transparency: attention-masked mean pooling and L2 normalization are
  implemented explicitly in NumPy so behavior matches ``modules.json`` and
  ``1_Pooling/config.json`` with zero hidden defaults.
- Feature hygiene: ``encode_records()`` strictly reads ``extract_model_inputs()``
  (``text`` and ``context`` only). Labels, arguments, provenance, group IDs,
  template IDs, and split metadata can never enter the encoder.
- Lightweight base package: heavy imports (``numpy``, ``onnxruntime``,
  ``tokenizers``, ``huggingface_hub``, ``psutil``) happen lazily inside runtime
  functions so base CLI commands remain fast and dependency-light.
- Inference-only: ONNX Runtime allocates no autograd graphs or optimizer state
  and never modifies model weights.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from toolselect.baselines import prepare_text_input
from toolselect.dataset import DatasetRecord, extract_model_inputs

DEFAULT_MINILM_MODEL_ID: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MINILM_REVISION: Final[str] = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DEFAULT_MINILM_LICENSE: Final[str] = "apache-2.0"
DEFAULT_EMBEDDING_CONFIG_PATH: Final[Path] = Path("configs/embeddings_minilm_l6_v2.yaml")

_COMMIT_SHA_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{40}$")
_UPSTREAM_METADATA_FILES: Final[tuple[str, ...]] = (
    "config.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "modules.json",
    "tokenizer_config.json",
)

# Illustrative sanity-check pairs (NOT a benchmark or routing evaluation).
ILLUSTRATIVE_SEMANTIC_PAIRS: Final[tuple[dict[str, str], ...]] = (
    {
        "category": "paraphrase",
        "text_a": "Pull up the latest unpaid invoices for Acme Corp.",
        "text_b": "List overdue billing statements belonging to Acme Corp.",
        "note": "Same intent (finance.search_invoices), different phrasing.",
    },
    {
        "category": "paraphrase",
        "text_a": "Did payment PAY-402 settle yet?",
        "text_b": "Check whether transaction PAY-402 cleared or bounced.",
        "note": "Same intent (finance.get_payment_status).",
    },
    {
        "category": "confusable_pair",
        "text_a": "Draft an email to billing@acme.example about the invoice delay.",
        "text_b": "Send an email right now to billing@acme.example about the invoice delay.",
        "note": "draft_email vs send_email (high lexical overlap, different risk).",
    },
    {
        "category": "negation",
        "text_a": "Send that reply email to the customer immediately.",
        "text_b": "Do not send that reply email yet; just prepare a draft.",
        "note": "Negation flips action from send_email to draft_email.",
    },
    {
        "category": "confusable_pair",
        "text_a": "Cancel order ORD-4821 before it ships.",
        "text_b": "Request a $49.99 refund for delivered order ORD-4821.",
        "note": "cancel_order vs request_refund.",
    },
    {
        "category": "hard_negative",
        "text_a": "Search existing invoices for Acme Corp.",
        "text_b": "Create a new invoice for Acme Corp.",
        "note": "search_invoices vs create_invoice (shared entity, opposite action).",
    },
    {
        "category": "ambiguous_vs_specific",
        "text_a": "Take care of the invoice.",
        "text_b": "Show line items on invoice INV-2026-014.",
        "note": "Underspecified request vs explicit single-tool request.",
    },
    {
        "category": "unrelated_ood",
        "text_a": "Find all overdue invoices for Acme Corp.",
        "text_b": "What is the weather forecast in Tokyo next weekend?",
        "note": "In-domain tool request vs far-OOD non-enterprise query.",
    },
)


class EncoderError(RuntimeError):
    """Raised when encoder configuration, model loading, or encoding fails."""


class EmbeddingConfig(BaseModel):
    """Immutable, validated configuration for a frozen sentence encoder."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(default=DEFAULT_MINILM_MODEL_ID, min_length=3)
    revision: str = Field(default=DEFAULT_MINILM_REVISION)
    license: str = Field(default=DEFAULT_MINILM_LICENSE, min_length=1)
    runtime: Literal["onnxruntime"] = "onnxruntime"
    onnx_filename: str = Field(default="onnx/model.onnx", min_length=1)
    tokenizer_filename: str = Field(default="tokenizer.json", min_length=1)
    embedding_dim: int = Field(default=384, ge=1, le=8192)
    max_seq_length: int = Field(default=256, ge=8, le=512)
    pooling: Literal["mean"] = "mean"
    normalize_embeddings: bool = True
    dtype: Literal["float32"] = "float32"
    batch_size: int = Field(default=8, ge=1, le=256)
    num_threads: int = Field(default=6, ge=1, le=128)
    provider: Literal["CPUExecutionProvider"] = "CPUExecutionProvider"
    local_files_only: bool = False
    cache_dir: str | None = "cache/huggingface"
    model_dir: str | None = None
    notes: str | None = None

    @field_validator("revision")
    @classmethod
    def _check_revision(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not _COMMIT_SHA_RE.match(cleaned):
            raise ValueError(
                f"Encoder revision {value!r} must be a pinned 40-character lowercase git SHA."
            )
        return cleaned

    def spec_dict(self) -> dict[str, Any]:
        """Return only mathematically embedding-affecting specification fields."""
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "runtime": self.runtime,
            "onnx_filename": self.onnx_filename,
            "tokenizer_filename": self.tokenizer_filename,
            "embedding_dim": self.embedding_dim,
            "max_seq_length": self.max_seq_length,
            "pooling": self.pooling,
            "normalize_embeddings": self.normalize_embeddings,
            "dtype": self.dtype,
        }

    def spec_hash(self) -> str:
        """Deterministic SHA-256 over fields that define embedding values."""
        canonical = json.dumps(
            self.spec_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_embedding_config(path: str | Path) -> EmbeddingConfig:
    """Load and validate an encoder YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise EncoderError(f"Embedding config file not found: {cfg_path}")
    try:
        parsed = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise EncoderError(f"Failed to read embedding config {cfg_path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise EncoderError(f"Embedding config root in {cfg_path} must be a YAML mapping.")
    try:
        return EmbeddingConfig.model_validate(parsed)
    except ValidationError as exc:
        raise EncoderError(f"Invalid embedding config {cfg_path}:\n{exc}") from exc


@dataclass(frozen=True)
class ModelArtifactPaths:
    """Resolved local paths, sizes, and SHA-256 hashes for encoder artifacts."""

    model_path: Path
    tokenizer_path: Path
    metadata_paths: dict[str, Path]
    model_bytes: int
    tokenizer_bytes: int
    model_sha256: str
    tokenizer_sha256: str
    resolved_revision: str
    source: str
    cache_dir: str | None = None


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 checksum of a file without loading it fully into RAM."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def get_embedding_dependency_versions() -> dict[str, str]:
    """Return actual installed versions for embedding runtime dependencies."""
    versions: dict[str, str] = {}
    for pkg in ("onnxruntime", "tokenizers", "huggingface-hub", "numpy", "psutil"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def _require_embeddings_deps() -> tuple[Any, Any, Any]:
    """Lazily import numpy, onnxruntime, and tokenizers with an actionable error."""
    try:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise EncoderError(
            "Embedding runtime dependencies are missing. Install the optional group with: "
            "uv sync --locked --extra classical --extra embeddings"
        ) from exc
    return np, ort, Tokenizer


def resolve_model_artifacts(config: EmbeddingConfig) -> ModelArtifactPaths:
    """Locate local model files or download exact pinned revision via huggingface_hub."""
    if config.model_dir is not None:
        base = Path(config.model_dir)
        model_path = base / config.onnx_filename
        tok_path = base / config.tokenizer_filename
        if not model_path.is_file():
            raise EncoderError(f"ONNX model file not found in model_dir: {model_path}")
        if not tok_path.is_file():
            raise EncoderError(f"Tokenizer file not found in model_dir: {tok_path}")
        meta_paths: dict[str, Path] = {}
        for rel in _UPSTREAM_METADATA_FILES:
            candidate = base / rel
            if candidate.is_file():
                meta_paths[rel] = candidate
        return ModelArtifactPaths(
            model_path=model_path,
            tokenizer_path=tok_path,
            metadata_paths=meta_paths,
            model_bytes=model_path.stat().st_size,
            tokenizer_bytes=tok_path.stat().st_size,
            model_sha256=sha256_file(model_path),
            tokenizer_sha256=sha256_file(tok_path),
            resolved_revision=config.revision,
            source="local_model_dir",
            cache_dir=None,
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise EncoderError(
            "huggingface-hub is required to fetch pretrained models. Install with: "
            "uv sync --locked --extra embeddings"
        ) from exc

    cache_dir_path = str(Path(config.cache_dir)) if config.cache_dir else None
    if cache_dir_path and not config.local_files_only:
        Path(cache_dir_path).mkdir(parents=True, exist_ok=True)

    try:
        model_file = Path(
            hf_hub_download(
                repo_id=config.model_id,
                filename=config.onnx_filename,
                revision=config.revision,
                cache_dir=cache_dir_path,
                local_files_only=config.local_files_only,
            )
        )
        tok_file = Path(
            hf_hub_download(
                repo_id=config.model_id,
                filename=config.tokenizer_filename,
                revision=config.revision,
                cache_dir=cache_dir_path,
                local_files_only=config.local_files_only,
            )
        )
    except Exception as exc:
        raise EncoderError(
            f"Failed to resolve {config.model_id}@{config.revision} "
            f"(local_files_only={config.local_files_only}): {exc}"
        ) from exc

    meta_paths = {}
    for rel in _UPSTREAM_METADATA_FILES:
        try:
            meta_paths[rel] = Path(
                hf_hub_download(
                    repo_id=config.model_id,
                    filename=rel,
                    revision=config.revision,
                    cache_dir=cache_dir_path,
                    local_files_only=config.local_files_only,
                )
            )
        except Exception:
            # Metadata JSONs are informational; required graph + tokenizer are already verified.
            continue

    return ModelArtifactPaths(
        model_path=model_file,
        tokenizer_path=tok_file,
        metadata_paths=meta_paths,
        model_bytes=model_file.stat().st_size,
        tokenizer_bytes=tok_file.stat().st_size,
        model_sha256=sha256_file(model_file),
        tokenizer_sha256=sha256_file(tok_file),
        resolved_revision=config.revision,
        source="huggingface_hub",
        cache_dir=cache_dir_path,
    )


def mean_pool_embeddings(token_embeddings: Any, attention_mask: Any) -> Any:
    """Compute attention-masked mean pooling over token embeddings in float32.

    Args:
        token_embeddings: Array of shape ``(batch, seq_len, hidden_dim)``.
        attention_mask: Binary mask array of shape ``(batch, seq_len)``.

    Returns:
        Pooled ``float32`` array of shape ``(batch, hidden_dim)``.
    """
    import numpy as np

    emb = np.asarray(token_embeddings, dtype=np.float32)
    mask = np.asarray(attention_mask, dtype=np.float32)
    if emb.ndim != 3:
        raise EncoderError(f"Expected 3D token_embeddings (B, T, D), got shape {emb.shape}.")
    if mask.ndim != 2 or mask.shape != emb.shape[:2]:
        raise EncoderError(
            f"Expected 2D attention_mask matching {emb.shape[:2]}, got shape {mask.shape}."
        )
    mask_expanded = np.expand_dims(mask, axis=-1)
    summed = np.sum(emb * mask_expanded, axis=1, dtype=np.float32)
    counts = np.clip(np.sum(mask_expanded, axis=1, dtype=np.float32), a_min=1e-9, a_max=None)
    return (summed / counts).astype(np.float32, copy=False)


def l2_normalize_embeddings(embeddings: Any, *, eps: float = 1e-12) -> Any:
    """L2-normalize each row of a 2D embedding matrix in float32."""
    import numpy as np

    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise EncoderError(f"Expected 2D embedding matrix, got shape {arr.shape}.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    denom = np.clip(norms, a_min=eps, a_max=None).astype(np.float32)
    return (arr / denom).astype(np.float32, copy=False)


def validate_embedding_matrix(
    matrix: Any,
    *,
    expected_dim: int,
    normalized: bool,
    expected_rows: int | None = None,
    norm_tol: float = 1e-4,
    zero_tol: float = 1e-8,
) -> dict[str, Any]:
    """Validate dtype, shape, finiteness, zero vectors, and L2 norm bounds."""
    import numpy as np

    arr = np.asarray(matrix)
    if arr.ndim != 2:
        raise EncoderError(f"Expected 2D embedding matrix, got shape {arr.shape}.")
    if arr.dtype != np.float32:
        raise EncoderError(f"Expected float32 embeddings, got dtype {arr.dtype}.")
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise EncoderError(f"Row count mismatch: expected {expected_rows}, got {arr.shape[0]}.")
    if arr.shape[1] != expected_dim:
        raise EncoderError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {arr.shape[1]}."
        )
    if arr.shape[0] == 0:
        raise EncoderError("Embedding matrix must contain at least one row.")
    if not bool(np.all(np.isfinite(arr))):
        bad = int(np.sum(~np.isfinite(arr)))
        raise EncoderError(f"Embedding matrix contains {bad} non-finite value(s).")

    norms = np.linalg.norm(arr, axis=1)
    zero_count = int(np.sum(norms <= zero_tol))
    if zero_count > 0:
        raise EncoderError(f"Embedding matrix contains {zero_count} unexpected zero vector(s).")

    min_norm = float(np.min(norms))
    max_norm = float(np.max(norms))
    mean_norm = float(np.mean(norms))
    std_norm = float(np.std(norms))

    if normalized:
        max_dev = float(np.max(np.abs(norms - 1.0)))
        if max_dev > norm_tol:
            raise EncoderError(
                f"Normalized embeddings violate unit L2 norm tolerance {norm_tol}: "
                f"max |norm - 1.0| = {max_dev:.6g} (min={min_norm:.6g}, max={max_norm:.6g})."
            )

    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "dtype": str(arr.dtype),
        "finite_count": int(arr.size),
        "zero_vector_count": zero_count,
        "l2_norm": {
            "min": round(min_norm, 6),
            "max": round(max_norm, 6),
            "mean": round(mean_norm, 6),
            "std": round(std_norm, 6),
        },
        "normalized": normalized,
    }


def _validate_texts(texts: Sequence[str]) -> list[str]:
    if not texts:
        raise EncoderError("Cannot encode an empty sequence of texts.")
    cleaned: list[str] = []
    for idx, item in enumerate(texts):
        if not isinstance(item, str):
            raise EncoderError(f"Input at index {idx} must be a str, got {type(item).__name__}.")
        stripped = item.strip()
        if not stripped:
            raise EncoderError(f"Input text at index {idx} is empty or whitespace-only.")
        cleaned.append(stripped)
    return cleaned


def _get_memory_snapshot_mib() -> dict[str, float | None]:
    try:
        import os

        import psutil

        info = psutil.Process(os.getpid()).memory_info()
        peak_wset = getattr(info, "peak_wset", None)
        return {
            "rss_mib": round(info.rss / (1024 * 1024), 2),
            "peak_wset_mib": round(peak_wset / (1024 * 1024), 2) if peak_wset is not None else None,
        }
    except Exception:
        return {"rss_mib": None, "peak_wset_mib": None}


class FrozenMiniLMEncoder:
    """CPU-only, inference-only frozen MiniLM encoder backed by ONNX Runtime."""

    def __init__(
        self,
        config: EmbeddingConfig,
        *,
        artifacts: ModelArtifactPaths | None = None,
        session: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.config = config
        self.artifacts = artifacts

        if session is not None and tokenizer is not None:
            # Dependency-injected path for fast deterministic unit tests.
            self._session = session
            self._tokenizer = tokenizer
            self._raw_tokenizer = None
            self._tokenizer_backend = "injected_test_double"
            self._input_names = tuple(inp.name for inp in session.get_inputs())
            self._pad_token_id = 0
            self._pad_token = "[PAD]"
            self._upstream_truncation_max = None
            self._upstream_padding_length = None
            self.load_time_ms = 0.0
            return

        np, ort, Tokenizer = _require_embeddings_deps()
        _ = np
        start = time.perf_counter()
        resolved = artifacts or resolve_model_artifacts(config)
        self.artifacts = resolved

        tok = Tokenizer.from_file(str(resolved.tokenizer_path))
        self._tokenizer_backend: str
        self._raw_tokenizer: Any | None = None
        if hasattr(tok, "compile"):
            # tokenizers >= 1.0 API: declarative Padding/Truncation + compile()
            from tokenizers import Padding, Truncation

            existing_pad = tok.padding
            pad_id = int(existing_pad.pad_id) if existing_pad is not None else 0
            pad_token = str(existing_pad.pad_token) if existing_pad is not None else "[PAD]"
            self._pad_token_id = pad_id
            self._pad_token = pad_token
            # Record upstream defaults before overriding baked-in length=128.
            self._upstream_truncation_max = (
                int(tok.truncation.max_length) if tok.truncation is not None else None
            )
            self._upstream_padding_length = (
                int(existing_pad.length) if existing_pad and existing_pad.length else None
            )
            tok.truncation = Truncation(max_length=config.max_seq_length)
            tok.padding = Padding(pad_id=pad_id, pad_token=pad_token, length=None)
            self._raw_tokenizer = tok
            self._tokenizer = tok.compile()
            self._tokenizer_backend = "tokenizers_v1_compiled"
        else:
            # tokenizers 0.2x legacy API compatibility
            pad_id_legacy = tok.token_to_id("[PAD]")
            self._pad_token_id = int(pad_id_legacy) if pad_id_legacy is not None else 0
            self._pad_token = "[PAD]"
            self._upstream_truncation_max = None
            self._upstream_padding_length = None
            tok.enable_truncation(max_length=config.max_seq_length)
            tok.enable_padding(pad_id=self._pad_token_id, pad_token="[PAD]")
            self._tokenizer = tok
            self._tokenizer_backend = "tokenizers_v0_legacy"

        available = ort.get_available_providers()
        if config.provider not in available:
            raise EncoderError(
                f"Requested ONNX Runtime provider {config.provider!r} unavailable. "
                f"Available: {available}."
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = config.num_threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(resolved.model_path),
            sess_options=opts,
            providers=[config.provider],
        )
        self._input_names = tuple(inp.name for inp in self._session.get_inputs())
        self.load_time_ms = (time.perf_counter() - start) * 1000.0

    def inspect_tokenizer_info(self) -> dict[str, Any]:
        """Return safe, reproducible tokenizer metadata."""
        return {
            "vocab_size": int(self._tokenizer.get_vocab_size()),
            "backend": self._tokenizer_backend,
            "pad_token": self._pad_token,
            "pad_token_id": self._pad_token_id,
            "max_seq_length": self.config.max_seq_length,
            "truncation_enabled": True,
            "padding_mode": "dynamic_longest_in_batch",
            "upstream_tokenizer_truncation_max": self._upstream_truncation_max,
            "upstream_tokenizer_padding_length": self._upstream_padding_length,
            "tokenizer_filename": self.config.tokenizer_filename,
        }

    def count_tokens_and_truncation(self, texts: Sequence[str]) -> dict[str, Any]:
        """Measure actual untruncated token length distribution against ``max_seq_length``."""
        import numpy as np

        cleaned = _validate_texts(texts)
        if self._raw_tokenizer is not None:
            from tokenizers import Padding, Truncation

            raw = self._raw_tokenizer
            raw.truncation = None
            raw.padding = None
            try:
                untrunc = raw.compile()
                encodings = untrunc.encode_batch(cleaned)
                lengths = np.asarray([len(enc.ids) for enc in encodings], dtype=np.int32)
            finally:
                raw.truncation = Truncation(max_length=self.config.max_seq_length)
                raw.padding = Padding(
                    pad_id=self._pad_token_id, pad_token=self._pad_token, length=None
                )
        else:
            self._tokenizer.no_truncation()
            self._tokenizer.no_padding()
            try:
                encodings = self._tokenizer.encode_batch(cleaned)
                lengths = np.asarray([len(enc.ids) for enc in encodings], dtype=np.int32)
            finally:
                self._tokenizer.enable_truncation(max_length=self.config.max_seq_length)
                self._tokenizer.enable_padding(pad_id=self._pad_token_id, pad_token=self._pad_token)

        truncated = int(np.sum(lengths > self.config.max_seq_length))
        return {
            "count": int(lengths.size),
            "max_seq_length": self.config.max_seq_length,
            "min_tokens": int(np.min(lengths)),
            "p50_tokens": round(float(np.percentile(lengths, 50)), 2),
            "p95_tokens": round(float(np.percentile(lengths, 95)), 2),
            "max_tokens": int(np.max(lengths)),
            "truncated_count": truncated,
            "truncated_fraction": round(truncated / int(lengths.size), 6),
        }

    def _encode_batch_raw(self, batch_texts: Sequence[str]) -> Any:
        import numpy as np

        encodings = self._tokenizer.encode_batch(list(batch_texts))
        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)

        feed: dict[str, Any] = {}
        if "input_ids" in self._input_names:
            feed["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feed["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.asarray([enc.type_ids for enc in encodings], dtype=np.int64)

        outputs = self._session.run(None, feed)
        token_embeddings = np.asarray(outputs[0], dtype=np.float32)

        if self.config.pooling == "mean":
            pooled = mean_pool_embeddings(token_embeddings, attention_mask)
        else:
            raise EncoderError(f"Unsupported pooling mode: {self.config.pooling!r}.")

        if self.config.normalize_embeddings:
            return l2_normalize_embeddings(pooled)
        return pooled.astype(np.float32, copy=False)

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> Any:
        """Encode a sequence of validated strings into contiguous float32 embeddings."""
        import numpy as np

        cleaned = _validate_texts(texts)
        effective_bs = batch_size if batch_size is not None else self.config.batch_size
        if effective_bs < 1:
            raise EncoderError(f"batch_size must be >= 1, got {effective_bs}.")

        chunks: list[Any] = []
        for start in range(0, len(cleaned), effective_bs):
            batch = cleaned[start : start + effective_bs]
            chunks.append(self._encode_batch_raw(batch))

        matrix = np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)
        validate_embedding_matrix(
            matrix,
            expected_dim=self.config.embedding_dim,
            normalized=self.config.normalize_embeddings,
            expected_rows=len(cleaned),
        )
        return matrix

    def encode_text(self, text: str) -> Any:
        """Encode a single non-empty string into a 1D float32 vector."""
        return self.encode_texts([text], batch_size=1)[0]

    def encode_records(
        self,
        records: Sequence[DatasetRecord],
        *,
        batch_size: int | None = None,
    ) -> tuple[list[str], Any]:
        """Encode dataset records using ONLY approved model-input fields.

        Returns records strictly ordered by ``example_id`` so cached matrices
        are independent of input JSONL ordering.
        """
        if not records:
            raise EncoderError("Cannot encode an empty sequence of records.")
        ordered = sorted(records, key=lambda r: r.example_id)
        example_ids = [rec.example_id for rec in ordered]
        if len(set(example_ids)) != len(example_ids):
            raise EncoderError("Duplicate example_id detected in records passed to encoder.")

        texts: list[str] = []
        for rec in ordered:
            approved = extract_model_inputs(rec)
            texts.append(prepare_text_input(approved["text"] or "", approved["context"]))

        matrix = self.encode_texts(texts, batch_size=batch_size)
        return example_ids, matrix


def compute_illustrative_similarity_checks(encoder: FrozenMiniLMEncoder) -> list[dict[str, Any]]:
    """Compute cosine similarities on small illustrative pairs (NOT an evaluation)."""
    import numpy as np

    results: list[dict[str, Any]] = []
    for pair in ILLUSTRATIVE_SEMANTIC_PAIRS:
        vecs = encoder.encode_texts([pair["text_a"], pair["text_b"]], batch_size=2)
        va = vecs[0]
        vb = vecs[1]
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        cosine = float(np.dot(va, vb) / max(denom, 1e-12))
        results.append(
            {
                "category": pair["category"],
                "text_a": pair["text_a"],
                "text_b": pair["text_b"],
                "cosine_similarity_uncalibrated": round(cosine, 4),
                "note": pair["note"],
            }
        )
    return results


def benchmark_encoder(
    config: EmbeddingConfig,
    texts: Sequence[str],
    *,
    batch_sizes: Sequence[int] = (4, 8),
    warmup: int = 3,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure cold load, warm single latency, batched throughput, and process memory."""
    import numpy as np

    cleaned = _validate_texts(texts)
    if warmup < 0 or repeats < 1:
        raise EncoderError("warmup must be >= 0 and repeats must be >= 1.")

    mem_before = _get_memory_snapshot_mib()
    cold_start = time.perf_counter()
    encoder = FrozenMiniLMEncoder(config)
    cold_load_ms = (time.perf_counter() - cold_start) * 1000.0
    mem_after_load = _get_memory_snapshot_mib()

    # Warmup passes
    for i in range(warmup):
        _ = encoder.encode_text(cleaned[i % len(cleaned)])

    # Warm single-request latency across up to 30 distinct texts
    single_sample = cleaned[: min(30, len(cleaned))]
    single_latencies_ms: list[float] = []
    for _ in range(repeats):
        for txt in single_sample:
            t0 = time.perf_counter()
            _ = encoder.encode_text(txt)
            single_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(single_latencies_ms, dtype=np.float64)
    batch_results: list[dict[str, Any]] = []
    for bs in batch_sizes:
        run_durations_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = encoder.encode_texts(cleaned, batch_size=bs)
            run_durations_ms.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(run_durations_ms))
        mean_ms = float(np.mean(run_durations_ms))
        batch_results.append(
            {
                "batch_size": int(bs),
                "n_texts": len(cleaned),
                "median_duration_ms": round(med_ms, 2),
                "mean_duration_ms": round(mean_ms, 2),
                "median_ms_per_text": round(med_ms / len(cleaned), 3),
                "throughput_rps": round(len(cleaned) / max(med_ms / 1000.0, 1e-9), 2),
            }
        )

    mem_after_bench = _get_memory_snapshot_mib()
    artifacts_info = None
    if encoder.artifacts is not None:
        artifacts_info = {
            "source": encoder.artifacts.source,
            "model_bytes": encoder.artifacts.model_bytes,
            "tokenizer_bytes": encoder.artifacts.tokenizer_bytes,
            "model_sha256": encoder.artifacts.model_sha256,
            "tokenizer_sha256": encoder.artifacts.tokenizer_sha256,
        }

    return {
        "model_id": config.model_id,
        "revision": config.revision,
        "runtime": config.runtime,
        "provider": config.provider,
        "num_threads": config.num_threads,
        "max_seq_length": config.max_seq_length,
        "normalize_embeddings": config.normalize_embeddings,
        "sample_size": len(cleaned),
        "single_sample_size": len(single_sample),
        "warmup": warmup,
        "repeats": repeats,
        "cold_load_ms": round(cold_load_ms, 2),
        "single_latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
            "p99": round(float(np.percentile(lat_arr, 99)), 3),
            "mean": round(float(np.mean(lat_arr)), 3),
            "throughput_rps": round(1000.0 / max(float(np.median(lat_arr)), 1e-9), 2),
        },
        "batch_benchmarks": batch_results,
        "memory_mib": {
            "before_load": mem_before,
            "after_load": mem_after_load,
            "after_benchmark": mem_after_bench,
        },
        "artifacts": artifacts_info,
        "dependencies": get_embedding_dependency_versions(),
    }
